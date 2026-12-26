#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-reduce.cuh"
#include "common-float.cuh"
#include "convert.cuh"
#include "mm.cuh"
#include "nvfp4-cublaslt.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 12080

#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_bf16.h>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

enum class nvfp4_lt_mode : int {
    FP4  = 0,
    FP8  = 1,
    BF16 = 2,
};

enum class nvfp4_lt_q8_policy : int {
    OFF  = 0,
    FP8  = 1,
    BF16 = 2,
};

static bool nvfp4_lt_enabled() {
    static const bool enabled = []() {
        const char * env = getenv("GGML_CUDA_NVFP4_CUBLASLT");
        if (!env || env[0] == '\0') {
            return true;
        }
        return std::strcmp(env, "0") != 0 && std::strcmp(env, "off") != 0 && std::strcmp(env, "false") != 0;
    }();
    return enabled;
}

static int64_t nvfp4_lt_min_m() {
    static const int64_t min_m = []() -> int64_t {
        const char * env = getenv("GGML_CUDA_NVFP4_CUBLASLT_MIN_M");
        if (!env || env[0] == '\0') {
            return 48;
        }
        const int64_t v = std::atoll(env);
        return v > 0 ? v : 48;
    }();
    return min_m;
}

static nvfp4_lt_q8_policy nvfp4_lt_q8_mode() {
    static const nvfp4_lt_q8_policy policy = []() {
        const char * env = getenv("GGML_CUDA_NVFP4_CUBLASLT_Q8");
        if (!env || env[0] == '\0') {
            return nvfp4_lt_q8_policy::FP8;
        }
        if (std::strcmp(env, "bf16") == 0 || std::strcmp(env, "BF16") == 0) {
            return nvfp4_lt_q8_policy::BF16;
        }
        if (std::strcmp(env, "off") == 0 || std::strcmp(env, "0") == 0) {
            return nvfp4_lt_q8_policy::OFF;
        }
        return nvfp4_lt_q8_policy::FP8;
    }();
    return policy;
}

static bool nvfp4_lt_static_scale_enabled() {
    static const bool enabled = []() {
        const char * env = getenv("GGML_CUDA_NVFP4_STATIC_SCALE");
        if (!env || env[0] == '\0') {
            return true;
        }
        return std::strcmp(env, "0") != 0 && std::strcmp(env, "off") != 0;
    }();
    return enabled;
}

static bool nvfp4_lt_fused_mlp_enabled() {
    static const bool enabled = []() {
        const char * env = getenv("GGML_CUDA_NVFP4_FUSED_MLP");
        if (!env || env[0] == '\0') {
            return true;
        }
        return std::strcmp(env, "0") != 0 && std::strcmp(env, "off") != 0;
    }();
    return enabled;
}

static inline size_t round_up_sz(size_t x, size_t m) {
    return ((x + m - 1) / m) * m;
}

static __device__ __forceinline__ size_t sf_offset_128x4(int64_t r, int64_t k_blk, int64_t padded_k_sf) {
    const int64_t tile_r = r >> 7;
    const int64_t tile_k = k_blk >> 2;
    const int64_t r_in   = r & 127;
    const int64_t group  = r_in >> 5;
    const int64_t lane   = r_in & 31;
    return ((size_t) (tile_r * (padded_k_sf >> 2) + tile_k) << 9)
         + ((size_t) lane << 4)
         + ((size_t) group << 2)
         + (size_t) (k_blk & 3);
}

static __device__ __forceinline__ float decode_e2m1_val(uint8_t q) {
    static constexpr float lut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    return lut[q & 0xF];
}

static __device__ __forceinline__ float decode_ue4m3_val(uint8_t d) {
    if (d == 0x7Fu || d == 0xFFu) {
        return 0.0f;
    }
    const __nv_fp8_e4m3 xf = *reinterpret_cast<const __nv_fp8_e4m3 *>(&d);
    return static_cast<float>(xf);
}

// ============================================================================
// Weight repacking kernels (run once per immutable weight tensor, cached)
// ============================================================================

// Repack ggml block_nvfp4 [N, K/64] -> cuBLASLt CUDA_R_4F_E2M1 [N, K/2] + 128x4 UE4M3 scales
static __global__ void k_repack_nvfp4_to_cublaslt(
        const block_nvfp4 * __restrict__ src,
        uint8_t * __restrict__ dst_fp4,
        uint8_t * __restrict__ dst_sf,
        int64_t N, int64_t K, int64_t padded_k_sf) {
    const int64_t k_sf = K >> 4; // K / 16
    const int64_t idx  = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = N * k_sf;
    if (idx >= total) {
        return;
    }

    const int64_t r     = idx / k_sf;
    const int64_t k_blk = idx - r * k_sf;
    const int64_t ib    = k_blk >> 2;
    const int64_t sub   = k_blk & 3;

    const block_nvfp4 & blk = src[r * (K >> 6) + ib];
    uint8_t sc = blk.d[sub];
    if (sc == 0x7Fu || sc == 0xFFu) {
        sc = 0;
    }
    dst_sf[sf_offset_128x4(r, k_blk, padded_k_sf)] = sc;

    // block_nvfp4 sub-block: byte j (0..7) stores elem j in low nibble, elem j+8 in high nibble.
    // cuBLASLt linear E2M1:  byte p (0..7) stores elem 2p in low nibble, elem 2p+1 in high nibble.
    uint8_t q[16];
    const uint8_t * qs = blk.qs + (sub << 3);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint8_t b = qs[j];
        q[j]     = b & 0x0Fu;
        q[j + 8] = b >> 4;
    }

    uint8_t * out = dst_fp4 + r * (K >> 1) + (k_blk << 3);
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        out[p] = (uint8_t) (q[2 * p] | (q[2 * p + 1] << 4));
    }
}

// Compute amax of dequantized block_nvfp4 weight tensor (for NVFP4 -> FP8 conversion)
static __global__ void k_nvfp4_weight_amax_partials(
        const block_nvfp4 * __restrict__ src, int64_t n_blocks, float * __restrict__ partials) {
    float amax = 0.0f;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n_blocks; i += (int64_t) blockDim.x * gridDim.x) {
        const block_nvfp4 & blk = src[i];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float d = decode_ue4m3_val(blk.d[s]);
            const uint8_t * qs = blk.qs + (s << 3);
            float sub_max = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint8_t b = qs[j];
                sub_max = fmaxf(sub_max, fabsf(decode_e2m1_val(b & 0x0Fu)));
                sub_max = fmaxf(sub_max, fabsf(decode_e2m1_val(b >> 4)));
            }
            amax = fmaxf(amax, sub_max * d);
        }
    }
    __shared__ float shared[WARP_SIZE];
    amax = block_reduce<block_reduce_method::MAX, 256>(amax, shared);
    if (threadIdx.x == 0) {
        partials[blockIdx.x] = amax;
    }
}

static __global__ void k_nvfp4_weight_amax_final(const float * __restrict__ partials, int n, float * __restrict__ out_wscale_fp8) {
    float amax = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        amax = fmaxf(amax, partials[i]);
    }
    __shared__ float shared[WARP_SIZE];
    amax = block_reduce<block_reduce_method::MAX, 256>(amax, shared);
    if (threadIdx.x == 0) {
        *out_wscale_fp8 = amax > 0.0f ? (amax / 448.0f) : 1.0f;
    }
}

static __global__ void k_dequant_nvfp4_to_fp8(
        const block_nvfp4 * __restrict__ src,
        uint8_t * __restrict__ dst_fp8,
        const float * __restrict__ wscale_fp8,
        int64_t N, int64_t K) {
    const int64_t k_sf  = K >> 4;
    const int64_t idx   = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = N * k_sf;
    if (idx >= total) {
        return;
    }

    const int64_t r     = idx / k_sf;
    const int64_t k_blk = idx - r * k_sf;
    const int64_t ib    = k_blk >> 2;
    const int64_t sub   = k_blk & 3;

    const float inv_ws = 1.0f / (*wscale_fp8);
    const block_nvfp4 & blk = src[r * (K >> 6) + ib];
    const float d = decode_ue4m3_val(blk.d[sub]) * inv_ws;
    const uint8_t * qs = blk.qs + (sub << 3);

    uint8_t * out = dst_fp8 + r * K + (k_blk << 4);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint8_t b = qs[j];
        out[j]     = __nv_fp8_e4m3(decode_e2m1_val(b & 0x0Fu) * d).__x;
        out[j + 8] = __nv_fp8_e4m3(decode_e2m1_val(b >> 4)    * d).__x;
    }
}

static __global__ void k_dequant_nvfp4_to_bf16(
        const block_nvfp4 * __restrict__ src,
        nv_bfloat16 * __restrict__ dst_bf16,
        int64_t N, int64_t K) {
    const int64_t k_sf  = K >> 4;
    const int64_t idx   = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = N * k_sf;
    if (idx >= total) {
        return;
    }

    const int64_t r     = idx / k_sf;
    const int64_t k_blk = idx - r * k_sf;
    const int64_t ib    = k_blk >> 2;
    const int64_t sub   = k_blk & 3;

    const block_nvfp4 & blk = src[r * (K >> 6) + ib];
    const float d = decode_ue4m3_val(blk.d[sub]);
    const uint8_t * qs = blk.qs + (sub << 3);

    nv_bfloat16 * out = dst_bf16 + r * K + (k_blk << 4);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint8_t b = qs[j];
        out[j]     = __float2bfloat16(decode_e2m1_val(b & 0x0Fu) * d);
        out[j + 8] = __float2bfloat16(decode_e2m1_val(b >> 4)    * d);
    }
}

// ============================================================================
// Activation quantization kernels (fast, vectorized, CUDA-graph-safe)
// ============================================================================

template <typename src_t>
static __global__ void k_src1_amax_partials(
        const src_t * __restrict__ x, int64_t K, int64_t M, int64_t s11, float * __restrict__ partials) {
    float amax = 0.0f;
    const int64_t total = K * M;
    if (s11 == K && std::is_same<src_t, float>::value && ((uintptr_t) x % 16 == 0) && (total % 4 == 0)) {
        const float4 * x4 = reinterpret_cast<const float4 *>(x);
        const int64_t total4 = total >> 2;
        for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < total4; i += (int64_t) blockDim.x * gridDim.x) {
            const float4 v = x4[i];
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    } else {
        for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (int64_t) blockDim.x * gridDim.x) {
            const int64_t col = i / K;
            const int64_t k   = i - col * K;
            const float v = fabsf(ggml_cuda_cast<float>(x[col * s11 + k]));
            if (isfinite(v)) {
                amax = fmaxf(amax, v);
            }
        }
    }
    __shared__ float shared[WARP_SIZE];
    amax = block_reduce<block_reduce_method::MAX, 256>(amax, shared);
    if (threadIdx.x == 0) {
        partials[blockIdx.x] = amax;
    }
}

// Writes alpha = w_scale * extra_wscale * act_scale, beta = 0
static __global__ void k_compute_alpha_from_act_scale(
        const float * __restrict__ act_scale_ptr,
        const float * __restrict__ weight_scale_ptr,
        const float * __restrict__ extra_wscale_ptr,
        float * __restrict__ out_alpha,
        float * __restrict__ out_beta) {
    if (threadIdx.x == 0) {
        const float w_scale = (weight_scale_ptr ? *weight_scale_ptr : 1.0f)
                            * (extra_wscale_ptr ? *extra_wscale_ptr : 1.0f);
        *out_alpha = w_scale * (*act_scale_ptr);
        *out_beta  = 0.0f;
    }
}

// Writes act_scale, inv_act_scale, alpha, beta on device for NVFP4 (divisor = 2688.0f) or FP8 (divisor = 448.0f)
static __global__ void k_src1_amax_finalize(
        const float * __restrict__ partials, int n,
        const float * __restrict__ weight_scale_ptr,
        const float * __restrict__ extra_wscale_ptr,
        float divisor,
        float * __restrict__ out_act_scale,
        float * __restrict__ out_alpha,
        float * __restrict__ out_beta,
        float * __restrict__ out_inv_act_scale) {
    float amax = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        amax = fmaxf(amax, partials[i]);
    }
    __shared__ float shared[WARP_SIZE];
    amax = block_reduce<block_reduce_method::MAX, 256>(amax, shared);
    if (threadIdx.x == 0) {
        const float act_scale = amax > 0.0f ? (amax / divisor) : 0.0f;
        const float w_scale   = (weight_scale_ptr ? *weight_scale_ptr : 1.0f)
                              * (extra_wscale_ptr ? *extra_wscale_ptr : 1.0f);
        *out_act_scale     = act_scale;
        *out_alpha         = w_scale * act_scale;
        *out_beta          = 0.0f;
        *out_inv_act_scale = act_scale > 0.0f ? (1.0f / act_scale) : 0.0f;
    }
}

static __global__ void k_write_bf16_alpha(
        const float * __restrict__ weight_scale_ptr,
        float * __restrict__ out_alpha,
        float * __restrict__ out_beta) {
    if (threadIdx.x == 0) {
        *out_alpha = weight_scale_ptr ? *weight_scale_ptr : 1.0f;
        *out_beta  = 0.0f;
    }
}

// Static input_scale setup (zero amax reduction!): act_scale = *input_scale_ptr
static __global__ void k_prepare_static_nvfp4_scales(
        const float * __restrict__ input_scale_ptr,
        const float * __restrict__ w_scale_a_ptr,
        const float * __restrict__ w_scale_b_ptr,
        float * __restrict__ out_act_scale,
        float * __restrict__ out_inv_act_scale,
        float * __restrict__ out_alpha_a,
        float * __restrict__ out_alpha_b,
        float * __restrict__ out_beta) {
    if (threadIdx.x == 0) {
        const float act_s = *input_scale_ptr;
        const float inv_s = act_s > 0.0f ? (1.0f / act_s) : 0.0f;
        const float ws_a  = w_scale_a_ptr ? *w_scale_a_ptr : 1.0f;
        *out_act_scale     = act_s;
        *out_inv_act_scale = inv_s;
        *out_alpha_a       = ws_a * act_s;
        if (out_alpha_b) {
            const float ws_b = w_scale_b_ptr ? *w_scale_b_ptr : 1.0f;
            *out_alpha_b = ws_b * act_s;
        }
        *out_beta = 0.0f;
    }
}

// Single-pass fused SwiGLU(gate_bf16, up_bf16) -> cuBLASLt NVFP4 (CUDA_R_4F_E2M1 + 128x4 UE4M3 SF)
static __global__ void k_swiglu_bf16_to_nvfp4_cublaslt(
        const nv_bfloat16 * __restrict__ gate_bf16,
        const nv_bfloat16 * __restrict__ up_bf16,
        uint8_t * __restrict__ dst_fp4,
        uint8_t * __restrict__ dst_sf,
        const float * __restrict__ inv_act_scale_ptr,
        int64_t K, int64_t M, int64_t padded_M, int64_t padded_k_sf) {
    const int64_t k_sf  = K >> 4;
    const int64_t idx   = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = padded_M * padded_k_sf;
    if (idx >= total) {
        return;
    }

    const int64_t col   = idx / padded_k_sf;
    const int64_t k_blk = idx - col * padded_k_sf;

    if (col >= M || k_blk >= k_sf) {
        dst_sf[sf_offset_128x4(col, k_blk, padded_k_sf)] = 0;
        return;
    }

    const float inv_act_scale = *inv_act_scale_ptr;
    const int64_t base = col * K + (k_blk << 4);
    const nv_bfloat162 * g2 = reinterpret_cast<const nv_bfloat162 *>(gate_bf16 + base);
    const nv_bfloat162 * u2 = reinterpret_cast<const nv_bfloat162 *>(up_bf16   + base);

    float v[16];
    float sub_amax = 0.0f;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        const float2 gf = __bfloat1622float2(g2[p]);
        const float2 uf = __bfloat1622float2(u2[p]);
        const float s0 = (gf.x / (1.0f + __expf(-gf.x))) * uf.x;
        const float s1 = (gf.y / (1.0f + __expf(-gf.y))) * uf.y;
        v[2 * p]     = s0;
        v[2 * p + 1] = s1;
        sub_amax = fmaxf(sub_amax, fmaxf(fabsf(s0), fabsf(s1)));
    }
    sub_amax *= inv_act_scale;

    uint8_t ue = 0;
    if (sub_amax > 0.0f) {
        ue = __nv_fp8_e4m3(sub_amax / 6.0f).__x;
        if (ue == 0x7Fu || ue == 0xFFu) {
            ue = 0x7Eu;
        }
    }
    dst_sf[sf_offset_128x4(col, k_blk, padded_k_sf)] = ue;

    const float sub_d = decode_ue4m3_val(ue);
    const float inv_d = sub_d > 0.0f ? (inv_act_scale / sub_d) : 0.0f;

    uint8_t packed[8];
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        packed[p] = __nv_cvt_float2_to_fp4x2(
            make_float2(v[2 * p] * inv_d, v[2 * p + 1] * inv_d),
            __NV_E2M1, cudaRoundNearest);
    }
    *reinterpret_cast<uint64_t *>(dst_fp4 + col * (K >> 1) + (k_blk << 3)) =
        *reinterpret_cast<const uint64_t *>(packed);
}

static __global__ void k_swiglu_bf16_amax_partials(
        const nv_bfloat16 * __restrict__ gate_bf16,
        const nv_bfloat16 * __restrict__ up_bf16,
        int64_t total, float * __restrict__ partials) {
    float amax = 0.0f;
    const nv_bfloat162 * g2 = reinterpret_cast<const nv_bfloat162 *>(gate_bf16);
    const nv_bfloat162 * u2 = reinterpret_cast<const nv_bfloat162 *>(up_bf16);
    const int64_t total2 = total >> 1;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < total2; i += (int64_t) blockDim.x * gridDim.x) {
        const float2 gf = __bfloat1622float2(g2[i]);
        const float2 uf = __bfloat1622float2(u2[i]);
        const float s0 = (gf.x / (1.0f + __expf(-gf.x))) * uf.x;
        const float s1 = (gf.y / (1.0f + __expf(-gf.y))) * uf.y;
        amax = fmaxf(amax, fmaxf(fabsf(s0), fabsf(s1)));
    }
    __shared__ float shared[WARP_SIZE];
    amax = block_reduce<block_reduce_method::MAX, 256>(amax, shared);
    if (threadIdx.x == 0) {
        partials[blockIdx.x] = amax;
    }
}

// Quantize src1 [K, M] -> cuBLASLt CUDA_R_4F_E2M1 [K/2, M] + 128x4 swizzled UE4M3 scales [padded_M, padded_K_sf]
template <typename src_t>
static __global__ void k_quantize_src1_nvfp4_cublaslt(
        const src_t * __restrict__ x,
        uint8_t * __restrict__ dst_fp4,
        uint8_t * __restrict__ dst_sf,
        const float * __restrict__ inv_act_scale_ptr,
        int64_t K, int64_t M, int64_t s11, int64_t padded_M, int64_t padded_k_sf) {
    const int64_t k_sf  = K >> 4;
    const int64_t idx   = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = padded_M * padded_k_sf;
    if (idx >= total) {
        return;
    }

    const int64_t col   = idx / padded_k_sf;
    const int64_t k_blk = idx - col * padded_k_sf;

    if (col >= M || k_blk >= k_sf) {
        dst_sf[sf_offset_128x4(col, k_blk, padded_k_sf)] = 0;
        return;
    }

    const float inv_act_scale = *inv_act_scale_ptr;
    const src_t * row_x = x + col * s11 + (k_blk << 4);

    float v[16];
    if (std::is_same<src_t, float>::value && ((uintptr_t) row_x % 16 == 0)) {
        const float4 * r4 = reinterpret_cast<const float4 *>(row_x);
        const float4 v0 = r4[0], v1 = r4[1], v2 = r4[2], v3 = r4[3];
        v[0]  = v0.x; v[1]  = v0.y; v[2]  = v0.z; v[3]  = v0.w;
        v[4]  = v1.x; v[5]  = v1.y; v[6]  = v1.z; v[7]  = v1.w;
        v[8]  = v2.x; v[9]  = v2.y; v[10] = v2.z; v[11] = v2.w;
        v[12] = v3.x; v[13] = v3.y; v[14] = v3.z; v[15] = v3.w;
    } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            v[j] = ggml_cuda_cast<float>(row_x[j]);
        }
    }

    float sub_amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        sub_amax = fmaxf(sub_amax, fabsf(v[j]));
    }
    sub_amax *= inv_act_scale;

    uint8_t ue = 0;
    if (sub_amax > 0.0f) {
        ue = __nv_fp8_e4m3(sub_amax / 6.0f).__x;
        if (ue == 0x7Fu || ue == 0xFFu) {
            ue = 0x7Eu;
        }
    }
    dst_sf[sf_offset_128x4(col, k_blk, padded_k_sf)] = ue;

    const float sub_d = decode_ue4m3_val(ue);
    const float inv_d = sub_d > 0.0f ? (inv_act_scale / sub_d) : 0.0f;

    uint8_t packed[8];
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        packed[p] = __nv_cvt_float2_to_fp4x2(
            make_float2(v[2 * p] * inv_d, v[2 * p + 1] * inv_d),
            __NV_E2M1, cudaRoundNearest);
    }
    *reinterpret_cast<uint64_t *>(dst_fp4 + col * (K >> 1) + (k_blk << 3)) =
        *reinterpret_cast<const uint64_t *>(packed);
}

// Quantize src1 [K, M] -> CUDA_R_8F_E4M3 [K, M]
template <typename src_t>
static __global__ void k_quantize_src1_fp8_cublaslt(
        const src_t * __restrict__ x,
        uint8_t * __restrict__ dst_fp8,
        const float * __restrict__ inv_act_scale_ptr,
        int64_t K, int64_t M, int64_t s11) {
    const float inv_s = *inv_act_scale_ptr;
    const int64_t total = K * M;
    if (s11 == K && std::is_same<src_t, float>::value && ((uintptr_t) x % 16 == 0) && (total % 4 == 0)) {
        const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
        const int64_t total4 = total >> 2;
        if (i >= total4) {
            return;
        }
        const float4 v = reinterpret_cast<const float4 *>(x)[i];
        uchar4 out;
        out.x = __nv_fp8_e4m3(v.x * inv_s).__x;
        out.y = __nv_fp8_e4m3(v.y * inv_s).__x;
        out.z = __nv_fp8_e4m3(v.z * inv_s).__x;
        out.w = __nv_fp8_e4m3(v.w * inv_s).__x;
        reinterpret_cast<uchar4 *>(dst_fp8)[i] = out;
    } else {
        const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= total) {
            return;
        }
        const int64_t col = i / K;
        const int64_t k   = i - col * K;
        dst_fp8[i] = __nv_fp8_e4m3(ggml_cuda_cast<float>(x[col * s11 + k]) * inv_s).__x;
    }
}

template <typename src_t>
static __global__ void k_cast_src1_bf16_cublaslt(
        const src_t * __restrict__ x,
        nv_bfloat16 * __restrict__ dst_bf16,
        int64_t K, int64_t M, int64_t s11) {
    const int64_t total = K * M;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) {
        return;
    }
    const int64_t col = i / K;
    const int64_t k   = i - col * K;
    dst_bf16[i] = __float2bfloat16(ggml_cuda_cast<float>(x[col * s11 + k]));
}

// ============================================================================
// Caches (Weight cache + cuBLASLt heuristic algo cache)
// ============================================================================

struct weight_cache_key {
    int           device;
    const void *  ptr;
    int64_t       K;
    int64_t       N;
    nvfp4_lt_mode mode;

    bool operator==(const weight_cache_key & o) const {
        return device == o.device && ptr == o.ptr && K == o.K && N == o.N && mode == o.mode;
    }
};

struct weight_cache_key_hash {
    size_t operator()(const weight_cache_key & k) const {
        size_t h = std::hash<const void *>()(k.ptr);
        h ^= (size_t) k.device * 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= (size_t) k.K * 0x517cc1b727220a95ULL + (h << 6) + (h >> 2);
        h ^= (size_t) k.N * 0x2545f4914f6cdd1dULL + (h << 6) + (h >> 2);
        h ^= (size_t) k.mode;
        return h;
    }
};

struct weight_cache_entry {
    void *  d_data       = nullptr;
    void *  d_sf         = nullptr; // FP4 only
    float * d_wscale_fp8 = nullptr; // FP8 only
};

struct algo_cache_key {
    int           device;
    nvfp4_lt_mode mode;
    int           dst_type;
    int64_t       M;
    int64_t       N;
    int64_t       K;

    bool operator==(const algo_cache_key & o) const {
        return device == o.device && mode == o.mode && dst_type == o.dst_type &&
               M == o.M && N == o.N && K == o.K;
    }
};

struct algo_cache_key_hash {
    size_t operator()(const algo_cache_key & k) const {
        size_t h = (size_t) k.device;
        h ^= (size_t) k.mode * 1315423911ULL + (h << 6) + (h >> 2);
        h ^= (size_t) k.dst_type * 2654435761ULL + (h << 6) + (h >> 2);
        h ^= (size_t) k.M * 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= (size_t) k.N * 0x517cc1b727220a95ULL + (h << 6) + (h >> 2);
        h ^= (size_t) k.K * 0x2545f4914f6cdd1dULL + (h << 6) + (h >> 2);
        return h;
    }
};

struct algo_cache_entry {
    bool                 valid = false;
    cublasLtMatmulAlgo_t algo  = {};
};

struct src1_quant_cache {
    const ggml_tensor * tensor      = nullptr;
    const void *        data        = nullptr;
    int64_t             K           = 0;
    int64_t             M           = 0;
    nvfp4_lt_mode       mode        = nvfp4_lt_mode::FP4;
    bool                valid       = false;

    uint8_t *           d_buf       = nullptr;
    size_t              buf_cap     = 0;
    uint8_t *           d_sf        = nullptr;
    size_t              sf_cap      = 0;
    float *             d_act_scale = nullptr;

    bool ensure(size_t need_buf, size_t need_sf) {
        if (!d_act_scale) {
            if (cudaMalloc(&d_act_scale, sizeof(float)) != cudaSuccess) {
                return false;
            }
        }
        if (!d_buf) {
            const size_t alloc_sz = std::max<size_t>(need_buf, 96ULL * 1024 * 1024);
            if (cudaMalloc(&d_buf, alloc_sz) != cudaSuccess) {
                return false;
            }
            buf_cap = alloc_sz;
        }
        if (!d_sf) {
            const size_t alloc_sz = std::max<size_t>(need_sf, 8ULL * 1024 * 1024);
            if (cudaMalloc(&d_sf, alloc_sz) != cudaSuccess) {
                return false;
            }
            sf_cap = alloc_sz;
        }
        return need_buf <= buf_cap && need_sf <= sf_cap;
    }

    void free_all() {
        if (d_buf)       { cudaFree(d_buf);       d_buf = nullptr; buf_cap = 0; }
        if (d_sf)        { cudaFree(d_sf);        d_sf = nullptr; sf_cap = 0; }
        if (d_act_scale) { cudaFree(d_act_scale); d_act_scale = nullptr; }
        valid = false;
    }
};

struct nvfp4_lt_state {
    std::mutex mutex;
    std::unordered_map<weight_cache_key, weight_cache_entry, weight_cache_key_hash> weights;
    std::unordered_map<algo_cache_key, algo_cache_entry, algo_cache_key_hash>       algos;
    cudaStream_t     repack_streams[GGML_CUDA_MAX_DEVICES] = {};
    float *          d_weight_amax_tmp[GGML_CUDA_MAX_DEVICES] = {};
    src1_quant_cache src1_cache[GGML_CUDA_MAX_DEVICES];

    cudaStream_t get_repack_stream(int device) {
        if (!repack_streams[device]) {
            CUDA_CHECK(cudaStreamCreateWithFlags(&repack_streams[device], cudaStreamNonBlocking));
        }
        return repack_streams[device];
    }

    float * get_weight_amax_tmp(int device) {
        if (!d_weight_amax_tmp[device]) {
            CUDA_CHECK(cudaMalloc(&d_weight_amax_tmp[device], 1024 * sizeof(float)));
        }
        return d_weight_amax_tmp[device];
    }

    ~nvfp4_lt_state() {
        for (auto & kv : weights) {
            if (kv.second.d_data)       { cudaFree(kv.second.d_data); }
            if (kv.second.d_sf)         { cudaFree(kv.second.d_sf); }
            if (kv.second.d_wscale_fp8) { cudaFree(kv.second.d_wscale_fp8); }
        }
        for (int i = 0; i < GGML_CUDA_MAX_DEVICES; ++i) {
            src1_cache[i].free_all();
            if (d_weight_amax_tmp[i]) {
                cudaFree(d_weight_amax_tmp[i]);
            }
            if (repack_streams[i]) {
                cudaStreamDestroy(repack_streams[i]);
            }
        }
    }
};

static nvfp4_lt_state & get_state() {
    static nvfp4_lt_state state;
    return state;
}

static bool get_or_build_weight(
        int device, const void * src_ptr, int64_t K, int64_t N, nvfp4_lt_mode mode,
        cudaStream_t caller_stream, weight_cache_entry & out) {
    nvfp4_lt_state & st = get_state();
    const weight_cache_key key = { device, src_ptr, K, N, mode };

    {
        std::lock_guard<std::mutex> lock(st.mutex);
        auto it = st.weights.find(key);
        if (it != st.weights.end()) {
            out = it->second;
            return true;
        }
    }

    // Check VRAM headroom (>= 2 GiB free after allocation)
    const size_t k_sf        = (size_t) (K >> 4);
    const size_t padded_N    = round_up_sz((size_t) N, 128);
    const size_t padded_k_sf = round_up_sz(k_sf, 4);

    size_t data_bytes = 0;
    size_t sf_bytes   = 0;
    if (mode == nvfp4_lt_mode::FP4) {
        data_bytes = (size_t) N * (size_t) (K >> 1);
        sf_bytes   = padded_N * padded_k_sf;
    } else if (mode == nvfp4_lt_mode::FP8) {
        data_bytes = (size_t) N * (size_t) K;
    } else {
        data_bytes = (size_t) N * (size_t) K * sizeof(nv_bfloat16);
    }

    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b < data_bytes + sf_bytes + (2ULL << 30)) {
        return false;
    }

    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(caller_stream, &cap_status));

    std::lock_guard<std::mutex> lock(st.mutex);
    auto it = st.weights.find(key);
    if (it != st.weights.end()) {
        out = it->second;
        return true;
    }

    cudaStream_t work_stream = (cap_status == cudaStreamCaptureStatusNone)
        ? caller_stream : st.get_repack_stream(device);

    weight_cache_entry entry;
    if (cudaMalloc(&entry.d_data, data_bytes) != cudaSuccess) {
        return false;
    }
    if (sf_bytes > 0 && cudaMalloc(&entry.d_sf, sf_bytes) != cudaSuccess) {
        cudaFree(entry.d_data);
        return false;
    }

    const block_nvfp4 * src_blk = reinterpret_cast<const block_nvfp4 *>(src_ptr);
    const int64_t total_sub = N * (K >> 4);
    const int blocks = (int) ((total_sub + 255) / 256);

    if (mode == nvfp4_lt_mode::FP4) {
        CUDA_CHECK(cudaMemsetAsync(entry.d_sf, 0, sf_bytes, work_stream));
        k_repack_nvfp4_to_cublaslt<<<blocks, 256, 0, work_stream>>>(
            src_blk, reinterpret_cast<uint8_t *>(entry.d_data),
            reinterpret_cast<uint8_t *>(entry.d_sf), N, K, (int64_t) padded_k_sf);
    } else if (mode == nvfp4_lt_mode::FP8) {
        if (cudaMalloc(&entry.d_wscale_fp8, sizeof(float)) != cudaSuccess) {
            cudaFree(entry.d_data);
            return false;
        }
        const int64_t n_blocks = N * (K >> 6);
        const int rblocks = (int) std::min<int64_t>((n_blocks + 255) / 256, 1024);
        float * d_partials = st.get_weight_amax_tmp(device);
        k_nvfp4_weight_amax_partials<<<rblocks, 256, 0, work_stream>>>(src_blk, n_blocks, d_partials);
        k_nvfp4_weight_amax_final<<<1, 256, 0, work_stream>>>(d_partials, rblocks, entry.d_wscale_fp8);
        k_dequant_nvfp4_to_fp8<<<blocks, 256, 0, work_stream>>>(
            src_blk, reinterpret_cast<uint8_t *>(entry.d_data), entry.d_wscale_fp8, N, K);
    } else {
        k_dequant_nvfp4_to_bf16<<<blocks, 256, 0, work_stream>>>(
            src_blk, reinterpret_cast<nv_bfloat16 *>(entry.d_data), N, K);
    }

    if (cap_status != cudaStreamCaptureStatusNone) {
        CUDA_CHECK(cudaStreamSynchronize(work_stream));
    }

    st.weights.emplace(key, entry);
    out = entry;
    return true;
}

static constexpr size_t NVFP4_LT_WORKSPACE_BYTES = 32ULL * 1024 * 1024;

static bool get_or_find_algo(
        cublasLtHandle_t lt, int device, nvfp4_lt_mode mode, int dst_type,
        int64_t M, int64_t N, int64_t K,
        cublasLtMatmulDesc_t op_desc, cublasLtMatrixLayout_t a_desc,
        cublasLtMatrixLayout_t b_desc, cublasLtMatrixLayout_t d_desc,
        cublasLtMatmulAlgo_t & out_algo) {
    nvfp4_lt_state & st = get_state();
    const algo_cache_key key = { device, mode, dst_type, M, N, K };

    {
        std::lock_guard<std::mutex> lock(st.mutex);
        auto it = st.algos.find(key);
        if (it != st.algos.end()) {
            if (!it->second.valid) {
                return false;
            }
            out_algo = it->second.algo;
            return true;
        }
    }

    cublasLtMatmulPreference_t pref;
    CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
    const size_t ws_sz = NVFP4_LT_WORKSPACE_BYTES;
    CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_sz, sizeof(ws_sz)));

    cublasLtMatmulHeuristicResult_t heur[8];
    int returned = 0;
    const cublasStatus_t status = cublasLtMatmulAlgoGetHeuristic(
        lt, op_desc, a_desc, b_desc, d_desc, d_desc, pref, 8, heur, &returned);
    CUBLAS_CHECK(cublasLtMatmulPreferenceDestroy(pref));

    algo_cache_entry ce;
    if (status == CUBLAS_STATUS_SUCCESS && returned > 0) {
        // On SM120 FP8 with large M and N, heuristic[0] picks older sm89_xmma (~200us)
        // whereas heuristic[1] picks the faster SM120 kernel (~152us). Zero GPU sync needed.
        int prefer_idx = 0;
        if (mode == nvfp4_lt_mode::FP8 && M >= 1024 && N >= 2048 && returned > 1) {
            prefer_idx = 1;
        }
        if (heur[prefer_idx].state == CUBLAS_STATUS_SUCCESS && heur[prefer_idx].workspaceSize <= ws_sz) {
            ce.valid = true;
            ce.algo  = heur[prefer_idx].algo;
        } else {
            for (int i = 0; i < returned; ++i) {
                if (heur[i].state == CUBLAS_STATUS_SUCCESS && heur[i].workspaceSize <= ws_sz) {
                    ce.valid = true;
                    ce.algo  = heur[i].algo;
                    break;
                }
            }
        }
    }

    {
        std::lock_guard<std::mutex> lock(st.mutex);
        st.algos[key] = ce;
    }
    if (!ce.valid) {
        static int warn_cnt = 0;
        if (warn_cnt++ < 10) {
            GGML_LOG_WARN("nvfp4-cublaslt: algo heuristic failed status=%d returned=%d mode=%d dst=%d M=%lld N=%lld K=%lld\n",
                (int) status, returned, (int) mode, dst_type, (long long) M, (long long) N, (long long) K);
        }
        return false;
    }
    out_algo = ce.algo;
    return true;
}

} // namespace

bool ggml_cuda_should_use_nvfp4_cublaslt(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst,
        ggml_prec prec_requested, int cc) {
    if (!nvfp4_lt_enabled() || !blackwell_mma_available(cc)) {
        return false;
    }
    if (!src0 || !src1 || !dst || src0->type != GGML_TYPE_NVFP4) {
        return false;
    }
    if ((src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) ||
        (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_BF16)) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    if (src1->ne[1] < nvfp4_lt_min_m()) {
        return false;
    }
    if (src0->ne[0] % QK_NVFP4 != 0 || src0->ne[1] % 16 != 0) {
        return false;
    }
    if (src0->nb[0] != sizeof(block_nvfp4) ||
        src0->nb[1] != (size_t) (src0->ne[0] / QK_NVFP4) * sizeof(block_nvfp4) ||
        src1->nb[0] != ggml_type_size(src1->type) ||
        !ggml_is_contiguous(dst) ||
        !ggml_cuda_is_aligned(dst, 16)) {
        return false;
    }
    if (!src0->buffer || ggml_backend_buffer_get_usage(src0->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        return false;
    }
    const ggml_prec prec_src1 = ggml_cuda_mmq_get_prec_src1(src0->type, prec_requested, cc);
    if (prec_src1 == GGML_PREC_Q4) {
        return true;
    }
    return nvfp4_lt_q8_mode() != nvfp4_lt_q8_policy::OFF;
}

bool ggml_cuda_mul_mat_nvfp4_cublaslt(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * dst, const ggml_tensor * weight_scale, const ggml_tensor * input_scale,
        ggml_prec prec_requested) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!ggml_cuda_should_use_nvfp4_cublaslt(src0, src1, dst, prec_requested, cc)) {
        return false;
    }

    const ggml_prec prec_src1 = ggml_cuda_mmq_get_prec_src1(src0->type, prec_requested, cc);
    nvfp4_lt_mode mode = nvfp4_lt_mode::FP4;
    if (prec_src1 != GGML_PREC_Q4) {
        mode = (nvfp4_lt_q8_mode() == nvfp4_lt_q8_policy::BF16) ? nvfp4_lt_mode::BF16 : nvfp4_lt_mode::FP8;
    }

    const int64_t K   = src0->ne[0];
    const int64_t N   = src0->ne[1];
    const int64_t M   = src1->ne[1];
    const int64_t s11 = src1->nb[1] / src1->nb[0];

    cudaStream_t stream = ctx.stream();

    weight_cache_entry wentry;
    if (!get_or_build_weight(ctx.device, src0->data, K, N, mode, stream, wentry)) {
        return false;
    }

    const float * w_scale_ptr  = weight_scale ? reinterpret_cast<const float *>(weight_scale->data) : nullptr;
    const float * in_scale_ptr = (nvfp4_lt_static_scale_enabled() && input_scale &&
                                  input_scale->type == GGML_TYPE_F32 && ggml_is_scalar(input_scale))
        ? reinterpret_cast<const float *>(input_scale->data) : nullptr;

    ggml_cuda_pool_alloc<float> d_scalars(ctx.pool(), 3); // [0]=alpha, [1]=beta, [2]=inv_act_scale
    float * d_alpha = d_scalars.ptr + 0;
    float * d_beta  = d_scalars.ptr + 1;
    float * d_inv_s = d_scalars.ptr + 2;

    ggml_cuda_pool_alloc<nv_bfloat16> src1_bf16(ctx.pool());

    const void * b_ptr   = nullptr;
    void *       b_sf    = nullptr;
    cudaDataType_t a_dtype = CUDA_R_4F_E2M1;
    cudaDataType_t b_dtype = CUDA_R_4F_E2M1;

    nvfp4_lt_state & state = get_state();
    src1_quant_cache & sc  = state.src1_cache[ctx.device];

    if (mode == nvfp4_lt_mode::FP4) {
        const size_t padded_M    = round_up_sz((size_t) M, 128);
        const size_t padded_k_sf = round_up_sz((size_t) (K >> 4), 4);
        const size_t need_buf    = (size_t) M * (size_t) (K >> 1);
        const size_t need_sf     = padded_M * padded_k_sf;

        const bool cache_hit = sc.valid && sc.tensor == src1 && sc.data == src1->data &&
                               sc.K == K && sc.M == M && sc.mode == mode;
        if (cache_hit) {
            k_compute_alpha_from_act_scale<<<1, 1, 0, stream>>>(
                sc.d_act_scale, w_scale_ptr, nullptr, d_alpha, d_beta);
        } else {
            if (!sc.ensure(need_buf, need_sf)) {
                return false;
            }
            if (in_scale_ptr) {
                k_prepare_static_nvfp4_scales<<<1, 1, 0, stream>>>(
                    in_scale_ptr, w_scale_ptr, nullptr, sc.d_act_scale, d_inv_s, d_alpha, nullptr, d_beta);
            } else {
                const int64_t total = K * M;
                const int rblocks = (int) std::min<int64_t>((total + 1023) / 1024, 1024);
                ggml_cuda_pool_alloc<float> reduce_tmp(ctx.pool(), rblocks);
                if (src1->type == GGML_TYPE_BF16) {
                    k_src1_amax_partials<<<rblocks, 256, 0, stream>>>(
                        reinterpret_cast<const nv_bfloat16 *>(src1->data), K, M, s11, reduce_tmp.ptr);
                } else {
                    k_src1_amax_partials<<<rblocks, 256, 0, stream>>>(
                        reinterpret_cast<const float *>(src1->data), K, M, s11, reduce_tmp.ptr);
                }
                k_src1_amax_finalize<<<1, 256, 0, stream>>>(
                    reduce_tmp.ptr, rblocks, w_scale_ptr, nullptr, 6.0f * 448.0f,
                    sc.d_act_scale, d_alpha, d_beta, d_inv_s);
            }

            const int qblocks = (int) ((padded_M * padded_k_sf + 255) / 256);
            if (src1->type == GGML_TYPE_BF16) {
                k_quantize_src1_nvfp4_cublaslt<<<qblocks, 256, 0, stream>>>(
                    reinterpret_cast<const nv_bfloat16 *>(src1->data), sc.d_buf, sc.d_sf, d_inv_s,
                    K, M, s11, (int64_t) padded_M, (int64_t) padded_k_sf);
            } else {
                k_quantize_src1_nvfp4_cublaslt<<<qblocks, 256, 0, stream>>>(
                    reinterpret_cast<const float *>(src1->data), sc.d_buf, sc.d_sf, d_inv_s,
                    K, M, s11, (int64_t) padded_M, (int64_t) padded_k_sf);
            }
            sc.tensor = src1;
            sc.data   = src1->data;
            sc.K      = K;
            sc.M      = M;
            sc.mode   = mode;
            sc.valid  = true;
        }
        b_ptr   = sc.d_buf;
        b_sf    = sc.d_sf;
        a_dtype = CUDA_R_4F_E2M1;
        b_dtype = CUDA_R_4F_E2M1;
    } else if (mode == nvfp4_lt_mode::FP8) {
        const size_t need_buf = (size_t) M * (size_t) K;
        const bool cache_hit = sc.valid && sc.tensor == src1 && sc.data == src1->data &&
                               sc.K == K && sc.M == M && sc.mode == mode;
        if (cache_hit) {
            k_compute_alpha_from_act_scale<<<1, 1, 0, stream>>>(
                sc.d_act_scale, w_scale_ptr, wentry.d_wscale_fp8, d_alpha, d_beta);
        } else {
            if (!sc.ensure(need_buf, 0)) {
                return false;
            }
            const int64_t total = K * M;
            const int rblocks = (int) std::min<int64_t>((total + 1023) / 1024, 1024);
            ggml_cuda_pool_alloc<float> reduce_tmp(ctx.pool(), rblocks);
            if (src1->type == GGML_TYPE_BF16) {
                k_src1_amax_partials<<<rblocks, 256, 0, stream>>>(
                    reinterpret_cast<const nv_bfloat16 *>(src1->data), K, M, s11, reduce_tmp.ptr);
            } else {
                k_src1_amax_partials<<<rblocks, 256, 0, stream>>>(
                    reinterpret_cast<const float *>(src1->data), K, M, s11, reduce_tmp.ptr);
            }
            k_src1_amax_finalize<<<1, 256, 0, stream>>>(
                reduce_tmp.ptr, rblocks, w_scale_ptr, wentry.d_wscale_fp8, 448.0f,
                sc.d_act_scale, d_alpha, d_beta, d_inv_s);

            if (src1->type == GGML_TYPE_BF16) {
                const int qblocks = (int) ((total + 255) / 256);
                k_quantize_src1_fp8_cublaslt<<<qblocks, 256, 0, stream>>>(
                    reinterpret_cast<const nv_bfloat16 *>(src1->data), sc.d_buf, d_inv_s, K, M, s11);
            } else {
                const int64_t n_work = (s11 == K && ((uintptr_t) src1->data % 16 == 0) && (total % 4 == 0)) ? (total >> 2) : total;
                const int qblocks = (int) ((n_work + 255) / 256);
                k_quantize_src1_fp8_cublaslt<<<qblocks, 256, 0, stream>>>(
                    reinterpret_cast<const float *>(src1->data), sc.d_buf, d_inv_s, K, M, s11);
            }
            sc.tensor = src1;
            sc.data   = src1->data;
            sc.K      = K;
            sc.M      = M;
            sc.mode   = mode;
            sc.valid  = true;
        }
        b_ptr   = sc.d_buf;
        a_dtype = CUDA_R_8F_E4M3;
        b_dtype = CUDA_R_8F_E4M3;
    } else {
        k_write_bf16_alpha<<<1, 1, 0, stream>>>(w_scale_ptr, d_alpha, d_beta);
        if (src1->type == GGML_TYPE_BF16 && s11 == K && ggml_cuda_is_aligned(src1, 16)) {
            b_ptr = src1->data;
        } else {
            src1_bf16.alloc((size_t) M * (size_t) K);
            const int qblocks = (int) ((K * M + 255) / 256);
            if (src1->type == GGML_TYPE_BF16) {
                k_cast_src1_bf16_cublaslt<<<qblocks, 256, 0, stream>>>(
                    reinterpret_cast<const nv_bfloat16 *>(src1->data), src1_bf16.ptr, K, M, s11);
            } else {
                k_cast_src1_bf16_cublaslt<<<qblocks, 256, 0, stream>>>(
                    reinterpret_cast<const float *>(src1->data), src1_bf16.ptr, K, M, s11);
            }
            b_ptr = src1_bf16.ptr;
        }
        a_dtype = CUDA_R_16BF;
        b_dtype = CUDA_R_16BF;
    }

    cublasLtMatmulDesc_t op_desc;
    cublasLtMatrixLayout_t a_desc, b_desc, d_desc;
    CUBLAS_CHECK(cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    const cublasOperation_t trans_a = CUBLAS_OP_T;
    const cublasOperation_t trans_b = CUBLAS_OP_N;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b)));
    const cublasLtPointerMode_t ptr_mode = CUBLASLT_POINTER_MODE_DEVICE;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_POINTER_MODE, &ptr_mode, sizeof(ptr_mode)));

    if (mode == nvfp4_lt_mode::FP4) {
        const cublasLtMatmulMatrixScale_t scale_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scale_mode, sizeof(scale_mode)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scale_mode, sizeof(scale_mode)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &wentry.d_sf, sizeof(wentry.d_sf)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sf, sizeof(b_sf)));
    }

    const cudaDataType_t d_dtype = (dst->type == GGML_TYPE_BF16) ? CUDA_R_16BF : CUDA_R_32F;
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&a_desc, a_dtype, K, N, K));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&b_desc, b_dtype, K, M, K));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&d_desc, d_dtype, N, M, N));

    ggml_cuda_pool_alloc<char> ws_raw(ctx.pool(), NVFP4_LT_WORKSPACE_BYTES + 256);
    void * ws_ptr = reinterpret_cast<void *>((reinterpret_cast<uintptr_t>(ws_raw.ptr) + 255ULL) & ~255ULL);

    cublasLtMatmulAlgo_t algo;
    const bool found = get_or_find_algo(
        ctx.cublaslt_handle(), ctx.device, mode, (int) dst->type, M, N, K,
        op_desc, a_desc, b_desc, d_desc, algo);

    if (!found) {
        CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(d_desc));
        CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(b_desc));
        CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(a_desc));
        CUBLAS_CHECK(cublasLtMatmulDescDestroy(op_desc));
        return false;
    }

    const cublasStatus_t st = cublasLtMatmul(
        ctx.cublaslt_handle(), op_desc,
        d_alpha, wentry.d_data, a_desc, b_ptr, b_desc,
        d_beta, dst->data, d_desc, dst->data, d_desc,
        &algo, ws_ptr, NVFP4_LT_WORKSPACE_BYTES, stream);

    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(d_desc));
    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(b_desc));
    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(a_desc));
    CUBLAS_CHECK(cublasLtMatmulDescDestroy(op_desc));

    if (st != CUBLAS_STATUS_SUCCESS) {
        static int err_cnt = 0;
        if (err_cnt++ < 10) {
            GGML_LOG_WARN("nvfp4-cublaslt: cublasLtMatmul failed st=%d mode=%d dst=%d M=%lld N=%lld K=%lld a=%p b=%p d=%p ws=%p\n",
                (int) st, (int) mode, (int) dst->type, (long long) M, (long long) N, (long long) K,
                wentry.d_data, b_ptr, dst->data, ws_ptr);
        }
        return false;
    }
    return true;
}

static bool run_nvfp4_gemm_lt(
        ggml_backend_cuda_context & ctx,
        const weight_cache_entry & wentry,
        const void * b_ptr, void * b_sf,
        const float * d_alpha, const float * d_beta,
        void * dst_ptr, ggml_type dst_ggml_type,
        int64_t M, int64_t N, int64_t K,
        void * ws_ptr, cudaStream_t stream) {
    cublasLtMatmulDesc_t op_desc;
    cublasLtMatrixLayout_t a_desc, b_desc, d_desc;
    CUBLAS_CHECK(cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    const cublasOperation_t trans_a = CUBLAS_OP_T;
    const cublasOperation_t trans_b = CUBLAS_OP_N;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b)));
    const cublasLtPointerMode_t ptr_mode = CUBLASLT_POINTER_MODE_DEVICE;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_POINTER_MODE, &ptr_mode, sizeof(ptr_mode)));
    const cublasLtMatmulMatrixScale_t scale_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scale_mode, sizeof(scale_mode)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scale_mode, sizeof(scale_mode)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &wentry.d_sf, sizeof(wentry.d_sf)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sf, sizeof(b_sf)));

    const cudaDataType_t d_dtype = (dst_ggml_type == GGML_TYPE_BF16) ? CUDA_R_16BF : CUDA_R_32F;
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_4F_E2M1, K, N, K));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_4F_E2M1, K, M, K));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&d_desc, d_dtype, N, M, N));

    cublasLtMatmulAlgo_t algo;
    const bool found = get_or_find_algo(
        ctx.cublaslt_handle(), ctx.device, nvfp4_lt_mode::FP4, (int) dst_ggml_type, M, N, K,
        op_desc, a_desc, b_desc, d_desc, algo);

    bool ok = false;
    if (found) {
        const cublasStatus_t st = cublasLtMatmul(
            ctx.cublaslt_handle(), op_desc,
            d_alpha, wentry.d_data, a_desc, b_ptr, b_desc,
            d_beta, dst_ptr, d_desc, dst_ptr, d_desc,
            &algo, ws_ptr, NVFP4_LT_WORKSPACE_BYTES, stream);
        ok = (st == CUBLAS_STATUS_SUCCESS);
    }

    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(d_desc));
    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(b_desc));
    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(a_desc));
    CUBLAS_CHECK(cublasLtMatmulDescDestroy(op_desc));
    return ok;
}

bool ggml_cuda_should_fuse_mlp_nvfp4_cublaslt(
        const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu,
        const ggml_tensor * down, int cc) {
    if (!nvfp4_lt_enabled() || !nvfp4_lt_fused_mlp_enabled() || !blackwell_mma_available(cc)) {
        return false;
    }
    if (!up || !gate || !glu || !down) {
        return false;
    }
    if (up->op != GGML_OP_MUL_MAT || gate->op != GGML_OP_MUL_MAT ||
        glu->op != GGML_OP_GLU || down->op != GGML_OP_MUL_MAT) {
        return false;
    }
    if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(glu, 1) != 0) {
        return false;
    }
    if (up->src[1] != gate->src[1] || down->src[1] != glu) {
        return false;
    }
    if (ggml_get_op_params_i32(up, 1) != GGML_HINT_NONE ||
        ggml_get_op_params_i32(gate, 1) != GGML_HINT_NONE ||
        ggml_get_op_params_i32(down, 1) != GGML_HINT_NONE) {
        return false;
    }
    const ggml_tensor * w_up   = up->src[0];
    const ggml_tensor * w_gate = gate->src[0];
    const ggml_tensor * w_down = down->src[0];
    const ggml_tensor * x      = up->src[1];
    if (!ggml_are_same_shape(w_up, w_gate)) {
        return false;
    }
    if (w_down->ne[0] != w_up->ne[1] || (w_up->ne[1] % QK_NVFP4 != 0)) {
        return false;
    }
    // All three projections must use native W4A4 NVFP4 precision
    if (ggml_cuda_mmq_get_prec_src1(w_up->type,   ggml_prec_get_src(up,   1), cc) != GGML_PREC_Q4 ||
        ggml_cuda_mmq_get_prec_src1(w_gate->type, ggml_prec_get_src(gate, 1), cc) != GGML_PREC_Q4 ||
        ggml_cuda_mmq_get_prec_src1(w_down->type, ggml_prec_get_src(down, 1), cc) != GGML_PREC_Q4) {
        return false;
    }
    return ggml_cuda_should_use_nvfp4_cublaslt(w_up,   x,   up,   ggml_prec_get_src(up,   1), cc) &&
           ggml_cuda_should_use_nvfp4_cublaslt(w_gate, x,   gate, ggml_prec_get_src(gate, 1), cc) &&
           ggml_cuda_should_use_nvfp4_cublaslt(w_down, glu, down, ggml_prec_get_src(down, 1), cc);
}

bool ggml_cuda_fused_mlp_nvfp4_cublaslt(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu,
        ggml_tensor * down) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!ggml_cuda_should_fuse_mlp_nvfp4_cublaslt(up, gate, glu, down, cc)) {
        return false;
    }

    const ggml_tensor * w_up   = up->src[0];
    const ggml_tensor * w_gate = gate->src[0];
    const ggml_tensor * w_down = down->src[0];
    const ggml_tensor * x      = up->src[1];

    const int64_t K     = w_up->ne[0];
    const int64_t N_ff  = w_up->ne[1];
    const int64_t K_out = w_down->ne[1];
    const int64_t M     = x->ne[1];
    const int64_t s11   = x->nb[1] / x->nb[0];

    cudaStream_t stream = ctx.stream();

    weight_cache_entry we_up, we_gate, we_down;
    if (!get_or_build_weight(ctx.device, w_up->data,   K,    N_ff,  nvfp4_lt_mode::FP4, stream, we_up) ||
        !get_or_build_weight(ctx.device, w_gate->data, K,    N_ff,  nvfp4_lt_mode::FP4, stream, we_gate) ||
        !get_or_build_weight(ctx.device, w_down->data, N_ff, K_out, nvfp4_lt_mode::FP4, stream, we_down)) {
        return false;
    }

    const ggml_tensor * ws_up_t   = ggml_get_src_scale(up,   0);
    const ggml_tensor * ws_gate_t = ggml_get_src_scale(gate, 0);
    const ggml_tensor * ws_down_t = ggml_get_src_scale(down, 0);
    const ggml_tensor * is_up_t   = ggml_get_src_scale(up,   1);
    const ggml_tensor * is_down_t = ggml_get_src_scale(down, 1);

    const float * ws_up   = (ws_up_t   && ggml_nelements(ws_up_t)   == 1) ? reinterpret_cast<const float *>(ws_up_t->data)   : nullptr;
    const float * ws_gate = (ws_gate_t && ggml_nelements(ws_gate_t) == 1) ? reinterpret_cast<const float *>(ws_gate_t->data) : nullptr;
    const float * ws_down = (ws_down_t && ggml_nelements(ws_down_t) == 1) ? reinterpret_cast<const float *>(ws_down_t->data) : nullptr;
    const float * is_up   = (nvfp4_lt_static_scale_enabled() && is_up_t   && is_up_t->type   == GGML_TYPE_F32 && ggml_is_scalar(is_up_t))
        ? reinterpret_cast<const float *>(is_up_t->data) : nullptr;
    const float * is_down = (nvfp4_lt_static_scale_enabled() && is_down_t && is_down_t->type == GGML_TYPE_F32 && ggml_is_scalar(is_down_t))
        ? reinterpret_cast<const float *>(is_down_t->data) : nullptr;

    nvfp4_lt_state & state = get_state();
    src1_quant_cache & sc  = state.src1_cache[ctx.device];

    const size_t padded_M       = round_up_sz((size_t) M, 128);
    const size_t padded_k_sf_in = round_up_sz((size_t) (K >> 4), 4);
    const size_t padded_k_sf_ff = round_up_sz((size_t) (N_ff >> 4), 4);
    const size_t need_buf       = std::max<size_t>((size_t) M * (size_t) (K >> 1), (size_t) M * (size_t) (N_ff >> 1));
    const size_t need_sf        = padded_M * std::max<size_t>(padded_k_sf_in, padded_k_sf_ff);
    if (!sc.ensure(need_buf, need_sf)) {
        return false;
    }

    // [0]=alpha_up, [1]=alpha_gate, [2]=alpha_down, [3]=beta, [4]=inv_s_in, [5]=inv_s_ff
    ggml_cuda_pool_alloc<float> d_sc(ctx.pool(), 6);
    float * d_alpha_up   = d_sc.ptr + 0;
    float * d_alpha_gate = d_sc.ptr + 1;
    float * d_alpha_down = d_sc.ptr + 2;
    float * d_beta       = d_sc.ptr + 3;
    float * d_inv_s_in   = d_sc.ptr + 4;
    float * d_inv_s_ff   = d_sc.ptr + 5;

    // 1) Quantize x -> NVFP4 once
    if (is_up) {
        k_prepare_static_nvfp4_scales<<<1, 1, 0, stream>>>(
            is_up, ws_up, ws_gate, sc.d_act_scale, d_inv_s_in, d_alpha_up, d_alpha_gate, d_beta);
    } else {
        const int64_t total = K * M;
        const int rblocks = (int) std::min<int64_t>((total + 1023) / 1024, 1024);
        ggml_cuda_pool_alloc<float> reduce_tmp(ctx.pool(), rblocks);
        if (x->type == GGML_TYPE_BF16) {
            k_src1_amax_partials<<<rblocks, 256, 0, stream>>>(
                reinterpret_cast<const nv_bfloat16 *>(x->data), K, M, s11, reduce_tmp.ptr);
        } else {
            k_src1_amax_partials<<<rblocks, 256, 0, stream>>>(
                reinterpret_cast<const float *>(x->data), K, M, s11, reduce_tmp.ptr);
        }
        k_src1_amax_finalize<<<1, 256, 0, stream>>>(
            reduce_tmp.ptr, rblocks, ws_up, nullptr, 6.0f * 448.0f,
            sc.d_act_scale, d_alpha_up, d_beta, d_inv_s_in);
        k_compute_alpha_from_act_scale<<<1, 1, 0, stream>>>(
            sc.d_act_scale, ws_gate, nullptr, d_alpha_gate, d_beta);
    }

    const int qblocks_in = (int) ((padded_M * padded_k_sf_in + 255) / 256);
    if (x->type == GGML_TYPE_BF16) {
        k_quantize_src1_nvfp4_cublaslt<<<qblocks_in, 256, 0, stream>>>(
            reinterpret_cast<const nv_bfloat16 *>(x->data), sc.d_buf, sc.d_sf, d_inv_s_in,
            K, M, s11, (int64_t) padded_M, (int64_t) padded_k_sf_in);
    } else {
        k_quantize_src1_nvfp4_cublaslt<<<qblocks_in, 256, 0, stream>>>(
            reinterpret_cast<const float *>(x->data), sc.d_buf, sc.d_sf, d_inv_s_in,
            K, M, s11, (int64_t) padded_M, (int64_t) padded_k_sf_in);
    }

    // 2) gate and up GEMMs into compact BF16 scratch buffers (2x less bandwidth than F32!)
    const size_t gu_elems = round_up_sz((size_t) N_ff * (size_t) M, 128);
    ggml_cuda_pool_alloc<nv_bfloat16> d_gu_raw(ctx.pool(), 2 * gu_elems + 128);
    nv_bfloat16 * d_gate_bf16 = reinterpret_cast<nv_bfloat16 *>(
        (reinterpret_cast<uintptr_t>(d_gu_raw.ptr) + 255ULL) & ~255ULL);
    nv_bfloat16 * d_up_bf16 = d_gate_bf16 + gu_elems;

    ggml_cuda_pool_alloc<char> ws_raw(ctx.pool(), NVFP4_LT_WORKSPACE_BYTES + 256);
    void * ws_ptr = reinterpret_cast<void *>((reinterpret_cast<uintptr_t>(ws_raw.ptr) + 255ULL) & ~255ULL);

    if (!run_nvfp4_gemm_lt(ctx, we_gate, sc.d_buf, sc.d_sf, d_alpha_gate, d_beta,
                           d_gate_bf16, GGML_TYPE_BF16, M, N_ff, K, ws_ptr, stream) ||
        !run_nvfp4_gemm_lt(ctx, we_up,   sc.d_buf, sc.d_sf, d_alpha_up,   d_beta,
                           d_up_bf16,   GGML_TYPE_BF16, M, N_ff, K, ws_ptr, stream)) {
        sc.valid = false;
        return false;
    }

    // 3) Single-pass fused SwiGLU(gate_bf16, up_bf16) -> NVFP4 (skips writing F32 glu & amax!)
    if (is_down) {
        k_prepare_static_nvfp4_scales<<<1, 1, 0, stream>>>(
            is_down, ws_down, nullptr, sc.d_act_scale, d_inv_s_ff, d_alpha_down, nullptr, d_beta);
    } else {
        const int64_t total_ff = N_ff * M;
        const int rblocks = (int) std::min<int64_t>((total_ff + 1023) / 1024, 1024);
        ggml_cuda_pool_alloc<float> reduce_tmp(ctx.pool(), rblocks);
        k_swiglu_bf16_amax_partials<<<rblocks, 256, 0, stream>>>(d_gate_bf16, d_up_bf16, total_ff, reduce_tmp.ptr);
        k_src1_amax_finalize<<<1, 256, 0, stream>>>(
            reduce_tmp.ptr, rblocks, ws_down, nullptr, 6.0f * 448.0f,
            sc.d_act_scale, d_alpha_down, d_beta, d_inv_s_ff);
    }

    const int qblocks_ff = (int) ((padded_M * padded_k_sf_ff + 255) / 256);
    k_swiglu_bf16_to_nvfp4_cublaslt<<<qblocks_ff, 256, 0, stream>>>(
        d_gate_bf16, d_up_bf16, sc.d_buf, sc.d_sf, d_inv_s_ff,
        N_ff, M, (int64_t) padded_M, (int64_t) padded_k_sf_ff);

    // 4) down_proj GEMM directly into down->data
    const bool ok = run_nvfp4_gemm_lt(
        ctx, we_down, sc.d_buf, sc.d_sf, d_alpha_down, d_beta,
        down->data, down->type, M, K_out, N_ff, ws_ptr, stream);

    sc.valid = false; // sc.d_buf was overwritten with glu's quantized activations
    return ok;
}

void ggml_cuda_nvfp4_cublaslt_free_buffer(int device, void * base_ptr, size_t size) {
    if (!base_ptr || size == 0) {
        return;
    }
    const uintptr_t lo = reinterpret_cast<uintptr_t>(base_ptr);
    const uintptr_t hi = lo + size;
    nvfp4_lt_state & st = get_state();
    std::lock_guard<std::mutex> lock(st.mutex);
    for (auto it = st.weights.begin(); it != st.weights.end(); ) {
        const uintptr_t p = reinterpret_cast<uintptr_t>(it->first.ptr);
        if (it->first.device == device && p >= lo && p < hi) {
            if (it->second.d_data)       { cudaFree(it->second.d_data); }
            if (it->second.d_sf)         { cudaFree(it->second.d_sf); }
            if (it->second.d_wscale_fp8) { cudaFree(it->second.d_wscale_fp8); }
            it = st.weights.erase(it);
        } else {
            ++it;
        }
    }
}

void ggml_cuda_nvfp4_cublaslt_clear_src1_cache(int device) {
    if (device >= 0 && device < GGML_CUDA_MAX_DEVICES) {
        get_state().src1_cache[device].valid = false;
    }
}

#else

bool ggml_cuda_should_use_nvfp4_cublaslt(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst,
        ggml_prec prec_requested, int cc) {
    GGML_UNUSED_VARS(src0, src1, dst, prec_requested, cc);
    return false;
}

bool ggml_cuda_mul_mat_nvfp4_cublaslt(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * dst, const ggml_tensor * weight_scale, const ggml_tensor * input_scale,
        ggml_prec prec_requested) {
    GGML_UNUSED_VARS(ctx, src0, src1, dst, weight_scale, input_scale, prec_requested);
    return false;
}

bool ggml_cuda_should_fuse_mlp_nvfp4_cublaslt(
        const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu,
        const ggml_tensor * down, int cc) {
    GGML_UNUSED_VARS(up, gate, glu, down, cc);
    return false;
}

bool ggml_cuda_fused_mlp_nvfp4_cublaslt(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu,
        ggml_tensor * down) {
    GGML_UNUSED_VARS(ctx, up, gate, glu, down);
    return false;
}

static bool run_nvfp4_gemm_lt(
        ggml_backend_cuda_context & ctx,
        const weight_cache_entry & wentry,
        const void * b_ptr, void * b_sf,
        const float * d_alpha, const float * d_beta,
        void * dst_ptr, ggml_type dst_ggml_type,
        int64_t M, int64_t N, int64_t K,
        void * ws_ptr, cudaStream_t stream) {
    cublasLtMatmulDesc_t op_desc;
    cublasLtMatrixLayout_t a_desc, b_desc, d_desc;
    CUBLAS_CHECK(cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    const cublasOperation_t trans_a = CUBLAS_OP_T;
    const cublasOperation_t trans_b = CUBLAS_OP_N;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b)));
    const cublasLtPointerMode_t ptr_mode = CUBLASLT_POINTER_MODE_DEVICE;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_POINTER_MODE, &ptr_mode, sizeof(ptr_mode)));
    const cublasLtMatmulMatrixScale_t scale_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scale_mode, sizeof(scale_mode)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scale_mode, sizeof(scale_mode)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &wentry.d_sf, sizeof(wentry.d_sf)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sf, sizeof(b_sf)));

    const cudaDataType_t d_dtype = (dst_ggml_type == GGML_TYPE_BF16) ? CUDA_R_16BF : CUDA_R_32F;
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_4F_E2M1, K, N, K));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_4F_E2M1, K, M, K));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&d_desc, d_dtype, N, M, N));

    cublasLtMatmulAlgo_t algo;
    const bool found = get_or_find_algo(
        ctx.cublaslt_handle(), ctx.device, nvfp4_lt_mode::FP4, (int) dst_ggml_type, M, N, K,
        op_desc, a_desc, b_desc, d_desc, algo);

    bool ok = false;
    if (found) {
        const cublasStatus_t st = cublasLtMatmul(
            ctx.cublaslt_handle(), op_desc,
            d_alpha, wentry.d_data, a_desc, b_ptr, b_desc,
            d_beta, dst_ptr, d_desc, dst_ptr, d_desc,
            &algo, ws_ptr, NVFP4_LT_WORKSPACE_BYTES, stream);
        ok = (st == CUBLAS_STATUS_SUCCESS);
    }

    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(d_desc));
    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(b_desc));
    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(a_desc));
    CUBLAS_CHECK(cublasLtMatmulDescDestroy(op_desc));
    return ok;
}

bool ggml_cuda_should_fuse_mlp_nvfp4_cublaslt(
        const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu,
        const ggml_tensor * down, int cc) {
    if (!nvfp4_lt_enabled() || !nvfp4_lt_fused_mlp_enabled() || !blackwell_mma_available(cc)) {
        return false;
    }
    if (!up || !gate || !glu || !down) {
        return false;
    }
    if (up->op != GGML_OP_MUL_MAT || gate->op != GGML_OP_MUL_MAT ||
        glu->op != GGML_OP_GLU || down->op != GGML_OP_MUL_MAT) {
        return false;
    }
    if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(glu, 1) != 0) {
        return false;
    }
    if (up->src[1] != gate->src[1] || down->src[1] != glu) {
        return false;
    }
    if (ggml_get_op_params_i32(up, 1) != GGML_HINT_NONE ||
        ggml_get_op_params_i32(gate, 1) != GGML_HINT_NONE ||
        ggml_get_op_params_i32(down, 1) != GGML_HINT_NONE) {
        return false;
    }
    const ggml_tensor * w_up   = up->src[0];
    const ggml_tensor * w_gate = gate->src[0];
    const ggml_tensor * w_down = down->src[0];
    const ggml_tensor * x      = up->src[1];
    if (!ggml_are_same_shape(w_up, w_gate)) {
        return false;
    }
    if (w_down->ne[0] != w_up->ne[1] || (w_up->ne[1] % QK_NVFP4 != 0)) {
        return false;
    }
    // All three projections must use native W4A4 NVFP4 precision
    if (ggml_cuda_mmq_get_prec_src1(w_up->type,   ggml_prec_get_src(up,   1), cc) != GGML_PREC_Q4 ||
        ggml_cuda_mmq_get_prec_src1(w_gate->type, ggml_prec_get_src(gate, 1), cc) != GGML_PREC_Q4 ||
        ggml_cuda_mmq_get_prec_src1(w_down->type, ggml_prec_get_src(down, 1), cc) != GGML_PREC_Q4) {
        return false;
    }
    return ggml_cuda_should_use_nvfp4_cublaslt(w_up,   x,   up,   ggml_prec_get_src(up,   1), cc) &&
           ggml_cuda_should_use_nvfp4_cublaslt(w_gate, x,   gate, ggml_prec_get_src(gate, 1), cc) &&
           ggml_cuda_should_use_nvfp4_cublaslt(w_down, glu, down, ggml_prec_get_src(down, 1), cc);
}

bool ggml_cuda_fused_mlp_nvfp4_cublaslt(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu,
        ggml_tensor * down) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!ggml_cuda_should_fuse_mlp_nvfp4_cublaslt(up, gate, glu, down, cc)) {
        return false;
    }

    const ggml_tensor * w_up   = up->src[0];
    const ggml_tensor * w_gate = gate->src[0];
    const ggml_tensor * w_down = down->src[0];
    const ggml_tensor * x      = up->src[1];

    const int64_t K     = w_up->ne[0];
    const int64_t N_ff  = w_up->ne[1];
    const int64_t K_out = w_down->ne[1];
    const int64_t M     = x->ne[1];
    const int64_t s11   = x->nb[1] / x->nb[0];

    cudaStream_t stream = ctx.stream();

    weight_cache_entry we_up, we_gate, we_down;
    if (!get_or_build_weight(ctx.device, w_up->data,   K,    N_ff,  nvfp4_lt_mode::FP4, stream, we_up) ||
        !get_or_build_weight(ctx.device, w_gate->data, K,    N_ff,  nvfp4_lt_mode::FP4, stream, we_gate) ||
        !get_or_build_weight(ctx.device, w_down->data, N_ff, K_out, nvfp4_lt_mode::FP4, stream, we_down)) {
        return false;
    }

    const ggml_tensor * ws_up_t   = ggml_get_src_scale(up,   0);
    const ggml_tensor * ws_gate_t = ggml_get_src_scale(gate, 0);
    const ggml_tensor * ws_down_t = ggml_get_src_scale(down, 0);
    const ggml_tensor * is_up_t   = ggml_get_src_scale(up,   1);
    const ggml_tensor * is_down_t = ggml_get_src_scale(down, 1);

    const float * ws_up   = (ws_up_t   && ggml_nelements(ws_up_t)   == 1) ? reinterpret_cast<const float *>(ws_up_t->data)   : nullptr;
    const float * ws_gate = (ws_gate_t && ggml_nelements(ws_gate_t) == 1) ? reinterpret_cast<const float *>(ws_gate_t->data) : nullptr;
    const float * ws_down = (ws_down_t && ggml_nelements(ws_down_t) == 1) ? reinterpret_cast<const float *>(ws_down_t->data) : nullptr;
    const float * is_up   = (nvfp4_lt_static_scale_enabled() && is_up_t   && is_up_t->type   == GGML_TYPE_F32 && ggml_is_scalar(is_up_t))
        ? reinterpret_cast<const float *>(is_up_t->data) : nullptr;
    const float * is_down = (nvfp4_lt_static_scale_enabled() && is_down_t && is_down_t->type == GGML_TYPE_F32 && ggml_is_scalar(is_down_t))
        ? reinterpret_cast<const float *>(is_down_t->data) : nullptr;

    nvfp4_lt_state & state = get_state();
    src1_quant_cache & sc  = state.src1_cache[ctx.device];

    const size_t padded_M       = round_up_sz((size_t) M, 128);
    const size_t padded_k_sf_in = round_up_sz((size_t) (K >> 4), 4);
    const size_t padded_k_sf_ff = round_up_sz((size_t) (N_ff >> 4), 4);
    const size_t need_buf       = std::max<size_t>((size_t) M * (size_t) (K >> 1), (size_t) M * (size_t) (N_ff >> 1));
    const size_t need_sf        = padded_M * std::max<size_t>(padded_k_sf_in, padded_k_sf_ff);
    if (!sc.ensure(need_buf, need_sf)) {
        return false;
    }

    // [0]=alpha_up, [1]=alpha_gate, [2]=alpha_down, [3]=beta, [4]=inv_s_in, [5]=inv_s_ff
    ggml_cuda_pool_alloc<float> d_sc(ctx.pool(), 6);
    float * d_alpha_up   = d_sc.ptr + 0;
    float * d_alpha_gate = d_sc.ptr + 1;
    float * d_alpha_down = d_sc.ptr + 2;
    float * d_beta       = d_sc.ptr + 3;
    float * d_inv_s_in   = d_sc.ptr + 4;
    float * d_inv_s_ff   = d_sc.ptr + 5;

    // 1) Quantize x -> NVFP4 once
    if (is_up) {
        k_prepare_static_nvfp4_scales<<<1, 1, 0, stream>>>(
            is_up, ws_up, ws_gate, sc.d_act_scale, d_inv_s_in, d_alpha_up, d_alpha_gate, d_beta);
    } else {
        const int64_t total = K * M;
        const int rblocks = (int) std::min<int64_t>((total + 1023) / 1024, 1024);
        ggml_cuda_pool_alloc<float> reduce_tmp(ctx.pool(), rblocks);
        if (x->type == GGML_TYPE_BF16) {
            k_src1_amax_partials<<<rblocks, 256, 0, stream>>>(
                reinterpret_cast<const nv_bfloat16 *>(x->data), K, M, s11, reduce_tmp.ptr);
        } else {
            k_src1_amax_partials<<<rblocks, 256, 0, stream>>>(
                reinterpret_cast<const float *>(x->data), K, M, s11, reduce_tmp.ptr);
        }
        k_src1_amax_finalize<<<1, 256, 0, stream>>>(
            reduce_tmp.ptr, rblocks, ws_up, nullptr, 6.0f * 448.0f,
            sc.d_act_scale, d_alpha_up, d_beta, d_inv_s_in);
        k_compute_alpha_from_act_scale<<<1, 1, 0, stream>>>(
            sc.d_act_scale, ws_gate, nullptr, d_alpha_gate, d_beta);
    }

    const int qblocks_in = (int) ((padded_M * padded_k_sf_in + 255) / 256);
    if (x->type == GGML_TYPE_BF16) {
        k_quantize_src1_nvfp4_cublaslt<<<qblocks_in, 256, 0, stream>>>(
            reinterpret_cast<const nv_bfloat16 *>(x->data), sc.d_buf, sc.d_sf, d_inv_s_in,
            K, M, s11, (int64_t) padded_M, (int64_t) padded_k_sf_in);
    } else {
        k_quantize_src1_nvfp4_cublaslt<<<qblocks_in, 256, 0, stream>>>(
            reinterpret_cast<const float *>(x->data), sc.d_buf, sc.d_sf, d_inv_s_in,
            K, M, s11, (int64_t) padded_M, (int64_t) padded_k_sf_in);
    }

    // 2) gate and up GEMMs into compact BF16 scratch buffers (2x less bandwidth than F32!)
    const size_t gu_elems = round_up_sz((size_t) N_ff * (size_t) M, 128);
    ggml_cuda_pool_alloc<nv_bfloat16> d_gu_raw(ctx.pool(), 2 * gu_elems + 128);
    nv_bfloat16 * d_gate_bf16 = reinterpret_cast<nv_bfloat16 *>(
        (reinterpret_cast<uintptr_t>(d_gu_raw.ptr) + 255ULL) & ~255ULL);
    nv_bfloat16 * d_up_bf16 = d_gate_bf16 + gu_elems;

    ggml_cuda_pool_alloc<char> ws_raw(ctx.pool(), NVFP4_LT_WORKSPACE_BYTES + 256);
    void * ws_ptr = reinterpret_cast<void *>((reinterpret_cast<uintptr_t>(ws_raw.ptr) + 255ULL) & ~255ULL);

    if (!run_nvfp4_gemm_lt(ctx, we_gate, sc.d_buf, sc.d_sf, d_alpha_gate, d_beta,
                           d_gate_bf16, GGML_TYPE_BF16, M, N_ff, K, ws_ptr, stream) ||
        !run_nvfp4_gemm_lt(ctx, we_up,   sc.d_buf, sc.d_sf, d_alpha_up,   d_beta,
                           d_up_bf16,   GGML_TYPE_BF16, M, N_ff, K, ws_ptr, stream)) {
        sc.valid = false;
        return false;
    }

    // 3) Single-pass fused SwiGLU(gate_bf16, up_bf16) -> NVFP4 (skips writing F32 glu & amax!)
    if (is_down) {
        k_prepare_static_nvfp4_scales<<<1, 1, 0, stream>>>(
            is_down, ws_down, nullptr, sc.d_act_scale, d_inv_s_ff, d_alpha_down, nullptr, d_beta);
    } else {
        const int64_t total_ff = N_ff * M;
        const int rblocks = (int) std::min<int64_t>((total_ff + 1023) / 1024, 1024);
        ggml_cuda_pool_alloc<float> reduce_tmp(ctx.pool(), rblocks);
        k_swiglu_bf16_amax_partials<<<rblocks, 256, 0, stream>>>(d_gate_bf16, d_up_bf16, total_ff, reduce_tmp.ptr);
        k_src1_amax_finalize<<<1, 256, 0, stream>>>(
            reduce_tmp.ptr, rblocks, ws_down, nullptr, 6.0f * 448.0f,
            sc.d_act_scale, d_alpha_down, d_beta, d_inv_s_ff);
    }

    const int qblocks_ff = (int) ((padded_M * padded_k_sf_ff + 255) / 256);
    k_swiglu_bf16_to_nvfp4_cublaslt<<<qblocks_ff, 256, 0, stream>>>(
        d_gate_bf16, d_up_bf16, sc.d_buf, sc.d_sf, d_inv_s_ff,
        N_ff, M, (int64_t) padded_M, (int64_t) padded_k_sf_ff);

    // 4) down_proj GEMM directly into down->data
    const bool ok = run_nvfp4_gemm_lt(
        ctx, we_down, sc.d_buf, sc.d_sf, d_alpha_down, d_beta,
        down->data, down->type, M, K_out, N_ff, ws_ptr, stream);

    sc.valid = false; // sc.d_buf was overwritten with glu's quantized activations
    return ok;
}

void ggml_cuda_nvfp4_cublaslt_free_buffer(int device, void * base_ptr, size_t size) {
    GGML_UNUSED_VARS(device, base_ptr, size);
}

void ggml_cuda_nvfp4_cublaslt_clear_src1_cache(int device) {
    GGML_UNUSED_VARS(device);
}

#endif
