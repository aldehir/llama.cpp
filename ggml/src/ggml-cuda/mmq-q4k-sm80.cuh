#pragma once

#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-math.cuh"
#include "common-reduce.cuh"
#include "convert.cuh"
#include "mm.cuh"
#include "quantize-types.cuh"
#include "unary.cuh"

#include <cstdint>

// Dedicated SM80/SM86/SM89 (Ampere / Ada) W4A8 INT8 Tensor Core GEMM for GGML_TYPE_Q4_K.
// Uses per-256-element INT8 activation quantization matching Q4_K's QK_K=256 super-blocks,
// multi-stage cp.async software pipelining of raw 144-byte block_q4_K tiles (zero smem bank
// conflicts), interleaved mma.m16n8k32 across 8 or 16 independent accumulators (zero RAW
// stalls), tile specialization (BM=64/2-or-4-stage for small M or 99 KiB smem GPUs like
// RTX 3090/4090, BM=128/3-stage with 4x weight reuse per warp for large M on A100), and
// warp-level uniform-scale detection:
//   - Fast path (uniform sc[0..7] & m[0..7] within a 256-group): 8 mma.m16n8k32.s8 phases
//     into a single int32 accumulator with fused FMA FP32 scaling once per 256 elements.
//   - General path (arbitrary Q4_K sub-block scales): exact per-32-block int32 IMAD
//     accumulation into super-block int32 totals, scaled once per 256 elements.

namespace ggml_cuda_q4k_sm80 {

constexpr int BN      = 128;
constexpr int BK      = 256;
constexpr int GROUP_M = 8;

template <typename src_t>
static __device__ __forceinline__ float4 load_f4(const src_t * x, const int64_t idx4) {
    if constexpr (std::is_same_v<src_t, nv_bfloat16>) {
        __align__(8) nv_bfloat162 v[2];
        ggml_cuda_memcpy_1<sizeof(v)>(v, x + 4 * idx4);
        const float2 lo = ggml_cuda_cast<float2>(v[0]);
        const float2 hi = ggml_cuda_cast<float2>(v[1]);
        return make_float4(lo.x, lo.y, hi.x, hi.y);
    } else {
        return ((const float4 *) x)[idx4];
    }
}

// Warp-only quantizer: 1 warp (32 lanes x 8 elems) = 1 full 256-element group, 4 warps/block.
// Zero __syncthreads(), zero shared memory.
template <typename src_t>
__launch_bounds__(128, 8)
static __global__ void quantize_q8_256_sm80_kernel(
        const src_t * __restrict__ src,
        int8_t      * __restrict__ qy,
        float2      * __restrict__ ds_y,
        int4        * __restrict__ sy_sub,
        const int64_t K,
        const int64_t M,
        const int64_t M_pad,
        const int64_t s11,
        const int64_t s12,
        const int64_t s13,
        const int64_t ne12) {
    const int64_t n_groups = K / BK;
    const int     warp_id  = threadIdx.x >> 5;
    const int     lane     = threadIdx.x & 31;
    const int64_t g        = (int64_t) blockIdx.x * 4 + warp_id;
    if (g >= n_groups) {
        return;
    }

    const int m  = blockIdx.y;
    const int bz = blockIdx.z;
    const int i2 = bz % (int) ne12;
    const int i3 = bz / (int) ne12;

    const int64_t base_in = i3 * s13 + i2 * s12 + (int64_t) m * s11 + g * BK + lane * 8;
    const float4 v0 = load_f4(src, base_in / 4);
    const float4 v1 = load_f4(src, base_in / 4 + 1);

    float amax = fmaxf(
        fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))),
        fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    amax = warp_reduce_max<32>(amax);

    const float d_y   = amax / 127.0f;
    const float d_inv = amax > 0.0f ? (127.0f / amax) : 0.0f;

    const int8_t q0 = (int8_t) roundf(v0.x * d_inv);
    const int8_t q1 = (int8_t) roundf(v0.y * d_inv);
    const int8_t q2 = (int8_t) roundf(v0.z * d_inv);
    const int8_t q3 = (int8_t) roundf(v0.w * d_inv);
    const int8_t q4 = (int8_t) roundf(v1.x * d_inv);
    const int8_t q5 = (int8_t) roundf(v1.y * d_inv);
    const int8_t q6 = (int8_t) roundf(v1.z * d_inv);
    const int8_t q7 = (int8_t) roundf(v1.w * d_inv);

    const uint32_t p0 =
        ( (uint32_t) (uint8_t) q0)        |
        (((uint32_t) (uint8_t) q1) <<  8) |
        (((uint32_t) (uint8_t) q2) << 16) |
        (((uint32_t) (uint8_t) q3) << 24);
    const uint32_t p1 =
        ( (uint32_t) (uint8_t) q4)        |
        (((uint32_t) (uint8_t) q5) <<  8) |
        (((uint32_t) (uint8_t) q6) << 16) |
        (((uint32_t) (uint8_t) q7) << 24);

    const int64_t qy_off = ((int64_t) bz * M + m) * K + g * BK + lane * 8;
    *(uint2 *) (qy + qy_off) = make_uint2(p0, p1);

    const int my_sum  = (int) q0 + (int) q1 + (int) q2 + (int) q3 +
                        (int) q4 + (int) q5 + (int) q6 + (int) q7;
    const int sub_sum = warp_reduce_sum<4, true>(my_sum);
    const int tot_sum = warp_reduce_sum<32, true>(my_sum);

    const int16_t s0  = (int16_t) __shfl_sync(0xFFFFFFFFu, sub_sum,  0);
    const int16_t s1v = (int16_t) __shfl_sync(0xFFFFFFFFu, sub_sum,  4);
    const int16_t s2v = (int16_t) __shfl_sync(0xFFFFFFFFu, sub_sum,  8);
    const int16_t s3v = (int16_t) __shfl_sync(0xFFFFFFFFu, sub_sum, 12);
    const int16_t s4v = (int16_t) __shfl_sync(0xFFFFFFFFu, sub_sum, 16);
    const int16_t s5v = (int16_t) __shfl_sync(0xFFFFFFFFu, sub_sum, 20);
    const int16_t s6v = (int16_t) __shfl_sync(0xFFFFFFFFu, sub_sum, 24);
    const int16_t s7v = (int16_t) __shfl_sync(0xFFFFFFFFu, sub_sum, 28);

    if (lane == 0) {
        const int64_t out_idx = ((int64_t) bz * n_groups + g) * M_pad + m;
        ds_y[out_idx] = make_float2(d_y, d_y * (float) tot_sum);
        int4 packed;
        packed.x = ((uint32_t) (uint16_t) s0)  | (((uint32_t) (uint16_t) s1v) << 16);
        packed.y = ((uint32_t) (uint16_t) s2v) | (((uint32_t) (uint16_t) s3v) << 16);
        packed.z = ((uint32_t) (uint16_t) s4v) | (((uint32_t) (uint16_t) s5v) << 16);
        packed.w = ((uint32_t) (uint16_t) s6v) | (((uint32_t) (uint16_t) s7v) << 16);
        sy_sub[out_idx] = packed;
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE

static __device__ __forceinline__ void cp_async_cg_16(void * smem_ptr, const void * gmem_ptr, const bool pred) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    const int src_size = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_size));
}

static __device__ __forceinline__ void cp_async_ca_16(void * smem_ptr, const void * gmem_ptr, const bool pred) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    const int src_size = pred ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_size));
}

static __device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
static __device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

static __device__ __forceinline__ void ldmatrix_x4(
        uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3, const void * smem_ptr) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(smem_addr));
}

static __device__ __forceinline__ void mma_m16n8k32_s8(
        int32_t & d0, int32_t & d1, int32_t & d2, int32_t & d3,
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

#endif // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE

template <int BM>
struct alignas(16) q4k_sm80_stage {
    int4     s_a[BM][16];      // BM x 256 int8, swizzled col16 ^ (row & 7)
    uint32_t s_w[BN][36];      // 128 raw block_q4_K (144 B = 36 u32 = 9 int4 each)
    float2   s_ds_a[BM];       // (d_y, sy_total) for BM tokens
};

static_assert(sizeof(block_q4_K) == 144, "unexpected block_q4_K size");
static_assert(sizeof(q4k_sm80_stage<64>)  == 35328, "unexpected stage<64> size");
static_assert(sizeof(q4k_sm80_stage<128>) == 52224, "unexpected stage<128> size");

// 256 threads (2x4 warps):
//   BM = 64,  NSTAGES = 2 ->  69 KiB smem (RTX 3090 SM86 / RTX 4090 SM89)
//   BM = 64,  NSTAGES = 4 -> 138 KiB smem (A100 SM80, small M)
//   BM = 128, NSTAGES = 3 -> 153 KiB smem (A100 SM80, large M, 4x W reuse per warp)
template <int BM, int NSTAGES, bool has_fusion, ggml_type type_dst>
__launch_bounds__(256, 1)
static __global__ void mmq_q4k_sm80_kernel(
        const char   * __restrict__ x_up,
        const char   * __restrict__ x_gate,
        const int8_t * __restrict__ qy,
        const float2 * __restrict__ ds_y,
        const int4   * __restrict__ sy_sub,
        void         * __restrict__ dst_void,
        const ggml_glu_op glu_op,
        const float       glu_limit,
        const int64_t K,
        const int64_t N_dst,
        const int64_t M,
        const int64_t M_pad,
        const int64_t stride_row_x,     // in blocks of block_q4_K
        const int64_t stride_col_dst,   // in dst_t elements
        const int64_t nchannels_x,
        const int64_t nchannels_y,
        const int64_t stride_channel_x, // in blocks of block_q4_K
        const int64_t stride_channel_dst,
        const int64_t nsamples_x,
        const int64_t nsamples_y,
        const int64_t stride_sample_x,  // in blocks of block_q4_K
        const int64_t stride_sample_dst) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    typedef ggml_cuda_float_type_t<type_dst> dst_t;

    constexpr int WM      = BM / 32; // 2 for BM=64, 4 for BM=128
    constexpr int A_ITERS = BM / 16; // 4 for BM=64, 8 for BM=128
    constexpr int BN_dst  = has_fusion ? (BN / 2) : BN;

    const int num_pid_m = (int) ((M + BM - 1) / BM);
    const int num_pid_n = (int) ((N_dst + BN_dst - 1) / BN_dst);

    const int pid              = blockIdx.x;
    const int num_pid_in_group = GROUP_M * num_pid_n;
    const int group_id         = pid / num_pid_in_group;
    const int first_pid_m      = group_id * GROUP_M;
    const int group_size_m     = min(num_pid_m - first_pid_m, GROUP_M);
    const int pid_m            = first_pid_m + ((pid % num_pid_in_group) % group_size_m);
    const int pid_n            = (pid % num_pid_in_group) / group_size_m;

    const int bz = blockIdx.z;
    const int i2 = bz % (int) nchannels_y;
    const int i3 = bz / (int) nchannels_y;
    const int x2 = i2 / (int) (nchannels_y / nchannels_x);
    const int x3 = i3 / (int) (nsamples_y  / nsamples_x);

    const int m_block = pid_m * BM;
    const int n_block = pid_n * BN_dst;

    const int n_groups = (int) (K / BK);

    const block_q4_K * bx_up   = (const block_q4_K *) x_up   + x3 * stride_sample_x + x2 * stride_channel_x;
    const block_q4_K * bx_gate = has_fusion ? ((const block_q4_K *) x_gate + x3 * stride_sample_x + x2 * stride_channel_x) : nullptr;
    const int8_t     * by_q    = qy     + (int64_t) bz * M * K;
    const float2     * by_ds   = ds_y   + (int64_t) bz * n_groups * M_pad;

    extern __shared__ char smem_raw[];
    q4k_sm80_stage<BM> * stages = reinterpret_cast<q4k_sm80_stage<BM> *>(smem_raw);

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int wy = warp >> 2;
    const int wx = warp & 3;

    const int groupID = lane >> 2;
    const int tid_g   = lane & 3;

    // Compact A address setup: row step is 16 (multiple of 8), so (row & 7) is constant for all k
    const int a_col16    = tid & 15;
    const int a_row0     = tid >> 4;
    const int s_a_col    = a_col16 ^ (a_row0 & 7);
    const bool full_m    = (m_block + BM) <= M;
    const int8_t * g_a0  = by_q + (int64_t) (m_block + a_row0) * K + a_col16 * 16;
    const int64_t a_step = (int64_t) 16 * K;

    // Precompute W global base pointers & flat shared u32 offsets (zero /9 or %9 inside K loop)
    const char * g_w_base[5];
    int          s_w_off[5];
    uint32_t     g_w_valid_mask = 0;
#pragma unroll
    for (int k = 0; k < 5; ++k) {
        const int idx = tid + k * 256;
        if (idx < BN * 9) {
            const int w_row = idx / 9;
            const int w_c16 = idx % 9;
            int gn;
            const block_q4_K * src_base;
            if constexpr (has_fusion) {
                if (w_row < 64) {
                    gn       = n_block + w_row;
                    src_base = bx_up;
                } else {
                    gn       = n_block + (w_row - 64);
                    src_base = bx_gate;
                }
            } else {
                gn       = n_block + w_row;
                src_base = bx_up;
            }
            const bool valid = gn < N_dst;
            if (valid) {
                g_w_valid_mask |= (1u << k);
            }
            g_w_base[k] = (const char *) (src_base + (int64_t) (valid ? gn : 0) * stride_row_x) + w_c16 * 16;
            s_w_off[k]  = w_row * 36 + w_c16 * 4;
        } else {
            g_w_base[k] = nullptr;
            s_w_off[k]  = 0;
        }
    }

    const int  ds_gm    = m_block + tid * 2;
    const bool ds_valid = ds_gm < M;
    const int  ds_gm_c  = ds_valid ? ds_gm : 0;

    auto load_stage = [&](const int st, const int g) {
        q4k_sm80_stage<BM> & s = stages[st];
        if (full_m) {
            const int8_t * ptr = g_a0 + (int64_t) g * BK;
#pragma unroll
            for (int k = 0; k < A_ITERS; ++k) {
                cp_async_cg_16(&s.s_a[a_row0 + k * 16][s_a_col], ptr + k * a_step, true);
            }
        } else {
#pragma unroll
            for (int k = 0; k < A_ITERS; ++k) {
                const int row   = a_row0 + k * 16;
                const int gm    = m_block + row;
                const bool ok   = gm < M;
                const int8_t *p = by_q + (int64_t) (ok ? gm : 0) * K + (int64_t) g * BK + a_col16 * 16;
                cp_async_cg_16(&s.s_a[row][s_a_col], p, ok);
            }
        }
        uint32_t * sw_flat = &s.s_w[0][0];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            cp_async_cg_16(sw_flat + s_w_off[k], g_w_base[k] + (int64_t) g * 144, (g_w_valid_mask >> k) & 1u);
        }
        if (tid < 128) {
            cp_async_cg_16(sw_flat + s_w_off[4], g_w_base[4] + (int64_t) g * 144, (g_w_valid_mask >> 4) & 1u);
        }
        if (tid < BM / 2) {
            cp_async_ca_16(&s.s_ds_a[tid * 2], by_ds + (int64_t) g * M_pad + ds_gm_c, ds_valid);
        }
    };

    auto get_w_base = [&](const int n) -> int {
        if constexpr (has_fusion) {
            return (n >= 2 ? 64 : 0) + wx * 16 + (n & 1) * 8;
        } else {
            return wx * 32 + n * 8;
        }
    };

    const int my_check_row = has_fusion
        ? ((lane >= 16 ? 64 : 0) + wx * 16 + (lane & 15))
        : (wx * 32 + lane);

    const int a_row_base = wy * (WM * 16) + (lane & 15);
    const int a_c_base   = (lane >> 4) ^ (a_row_base & 7);

    float acc[WM][4][4];
#pragma unroll
    for (int m = 0; m < WM; ++m) {
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            acc[m][n][0] = 0.0f; acc[m][n][1] = 0.0f; acc[m][n][2] = 0.0f; acc[m][n][3] = 0.0f;
        }
    }

    // Prologue: prefetch first (NSTAGES - 1) stages into pipeline
#pragma unroll
    for (int st = 0; st < NSTAGES - 1; ++st) {
        if (st < n_groups) {
            load_stage(st, st);
        }
        cp_async_commit();
    }

    int cur_st = 0;
    int pre_st = NSTAGES - 1;

    for (int g = 0; g < n_groups; ++g) {
        const int prefetch_g = g + (NSTAGES - 1);
        if (prefetch_g < n_groups) {
            load_stage(pre_st, prefetch_g);
        }
        cp_async_commit();
        cp_async_wait<NSTAGES - 1>();
        __syncthreads();

        const q4k_sm80_stage<BM> & s = stages[cur_st];

        const uint32_t chk_u0    = s.s_w[my_check_row][1];
        const uint32_t chk_u1    = s.s_w[my_check_row][2];
        const uint32_t chk_u2    = s.s_w[my_check_row][3];
        const uint32_t chk_sc_lo = chk_u0 & 0x3F3F3F3Fu;
        const uint32_t chk_m_lo  = chk_u1 & 0x3F3F3F3Fu;
        const uint32_t chk_sc_hi = (chk_u2 & 0x0F0F0F0Fu) | ((chk_u0 >> 2) & 0x30303030u);
        const uint32_t chk_m_hi  = ((chk_u2 >> 4) & 0x0F0F0F0Fu) | ((chk_u1 >> 2) & 0x30303030u);
        const uint32_t sc0_rep   = (chk_sc_lo & 0xFFu) * 0x01010101u;
        const uint32_t m0_rep    = (chk_m_lo  & 0xFFu) * 0x01010101u;
        const bool my_uniform    = (chk_sc_lo == sc0_rep) && (chk_sc_hi == sc0_rep) &&
                                   (chk_m_lo  == m0_rep)  && (chk_m_hi  == m0_rep);
        const bool warp_uniform  = __all_sync(0xFFFFFFFFu, my_uniform);

        int32_t C[WM][4][4];
#pragma unroll
        for (int m = 0; m < WM; ++m) {
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                C[m][n][0] = 0; C[m][n][1] = 0; C[m][n][2] = 0; C[m][n][3] = 0;
            }
        }

        if (__builtin_expect(warp_uniform, 1)) {
            // FAST PATH: interleaved MMA across WM x 4 independent accumulators (zero RAW stalls)
            auto run_chunk = [&](const int c) {
                uint32_t A0[WM][4];
                uint32_t p0[4], p1[4];

                const int c_hi   = (c & 2) << 2;
                const int c_xor0 = (c & 1) << 2;
                const int a_c0   = c_hi + (a_c_base ^ c_xor0);
                const int a_c1   = c_hi + (a_c_base ^ (c_xor0 | 2));

#pragma unroll
                for (int m = 0; m < WM; ++m) {
                    ldmatrix_x4(A0[m][0], A0[m][1], A0[m][2], A0[m][3], &s.s_a[a_row_base + m * 16][a_c0]);
                }
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const int w_row = get_w_base(n) + groupID;
                    p0[n] = s.s_w[w_row][4 + 8 * c + tid_g];
                    p1[n] = s.s_w[w_row][4 + 8 * c + 4 + tid_g];
                }

                // Phase 0: low nibbles across all WM x 4 accumulators (WMx weight reuse)
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const uint32_t b0 = p0[n] & 0x0F0F0F0Fu;
                    const uint32_t b1 = p1[n] & 0x0F0F0F0Fu;
#pragma unroll
                    for (int m = 0; m < WM; ++m) {
                        mma_m16n8k32_s8(C[m][n][0], C[m][n][1], C[m][n][2], C[m][n][3],
                                        A0[m][0], A0[m][1], A0[m][2], A0[m][3], b0, b1);
                    }
                }

                // Load A for high nibbles
#pragma unroll
                for (int m = 0; m < WM; ++m) {
                    ldmatrix_x4(A0[m][0], A0[m][1], A0[m][2], A0[m][3], &s.s_a[a_row_base + m * 16][a_c1]);
                }

                // Phase 1: high nibbles across all WM x 4 accumulators (WMx weight reuse)
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const uint32_t b0 = (p0[n] >> 4) & 0x0F0F0F0Fu;
                    const uint32_t b1 = (p1[n] >> 4) & 0x0F0F0F0Fu;
#pragma unroll
                    for (int m = 0; m < WM; ++m) {
                        mma_m16n8k32_s8(C[m][n][0], C[m][n][1], C[m][n][2], C[m][n][3],
                                        A0[m][0], A0[m][1], A0[m][2], A0[m][3], b0, b1);
                    }
                }
            };

            if constexpr (BM == 64) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    run_chunk(c);
                }
            } else {
#pragma unroll 1
                for (int c = 0; c < 4; ++c) {
                    run_chunk(c);
                }
            }

            // Load dsA per m (keeps register pressure <= 255 with zero spills for BM=128)
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int wr0 = get_w_base(n) + tid_g * 2 + 0;
                const int wr1 = get_w_base(n) + tid_g * 2 + 1;

                const float2 dm0 = __half22float2(*(const half2 *) &s.s_w[wr0][0]);
                const float2 dm1 = __half22float2(*(const half2 *) &s.s_w[wr1][0]);

                const float d_eff0 =  dm0.x * (float) (s.s_w[wr0][1] & 0x3Fu);
                const float nm0    = -dm0.y * (float) (s.s_w[wr0][2] & 0x3Fu);
                const float d_eff1 =  dm1.x * (float) (s.s_w[wr1][1] & 0x3Fu);
                const float nm1    = -dm1.y * (float) (s.s_w[wr1][2] & 0x3Fu);

#pragma unroll
                for (int m = 0; m < WM; ++m) {
                    const int    r0  = wy * (WM * 16) + m * 16 + groupID;
                    const float2 ds0 = s.s_ds_a[r0];
                    const float2 ds1 = s.s_ds_a[r0 + 8];
                    acc[m][n][0] = fmaf(d_eff0 * ds0.x, (float) C[m][n][0], fmaf(nm0, ds0.y, acc[m][n][0]));
                    acc[m][n][1] = fmaf(d_eff1 * ds0.x, (float) C[m][n][1], fmaf(nm1, ds0.y, acc[m][n][1]));
                    acc[m][n][2] = fmaf(d_eff0 * ds1.x, (float) C[m][n][2], fmaf(nm0, ds1.y, acc[m][n][2]));
                    acc[m][n][3] = fmaf(d_eff1 * ds1.x, (float) C[m][n][3], fmaf(nm1, ds1.y, acc[m][n][3]));
                }
            }
        } else {
            // GENERAL PATH: exact per-32-block int32 accumulation into C[WM][4][4]
#pragma unroll 1
            for (int c = 0; c < 4; ++c) {
                uint32_t A[2][4];
                const int b_even = 2 * c;
                const int b_odd  = 2 * c + 1;
                const int sh_e   = (b_even & 3) * 8;
                const int sh_o   = (b_odd  & 3) * 8;

                const int c_hi   = (c & 2) << 2;
                const int c_xor0 = (c & 1) << 2;
                const int a_c0   = c_hi + (a_c_base ^ c_xor0);
                const int a_c1   = c_hi + (a_c_base ^ (c_xor0 | 2));

#pragma unroll
                for (int mh = 0; mh < WM; mh += 2) {
                    ldmatrix_x4(A[0][0], A[0][1], A[0][2], A[0][3], &s.s_a[a_row_base + (mh + 0) * 16][a_c0]);
                    ldmatrix_x4(A[1][0], A[1][1], A[1][2], A[1][3], &s.s_a[a_row_base + (mh + 1) * 16][a_c0]);
#pragma unroll
                    for (int n = 0; n < 4; ++n) {
                        const int w_row = get_w_base(n) + groupID;
                        const uint32_t b_lo0 = s.s_w[w_row][4 + 8 * c + tid_g]     & 0x0F0F0F0Fu;
                        const uint32_t b_lo1 = s.s_w[w_row][4 + 8 * c + 4 + tid_g] & 0x0F0F0F0Fu;

                        const int wr0 = get_w_base(n) + tid_g * 2 + 0;
                        const int wr1 = get_w_base(n) + tid_g * 2 + 1;
                        const uint32_t u0_0 = s.s_w[wr0][1], u2_0 = s.s_w[wr0][3];
                        const uint32_t u0_1 = s.s_w[wr1][1], u2_1 = s.s_w[wr1][3];
                        const uint32_t sc0  = b_even < 4 ? (u0_0 & 0x3F3F3F3Fu) : ((u2_0 & 0x0F0F0F0Fu) | ((u0_0 >> 2) & 0x30303030u));
                        const uint32_t sc1  = b_even < 4 ? (u0_1 & 0x3F3F3F3Fu) : ((u2_1 & 0x0F0F0F0Fu) | ((u0_1 >> 2) & 0x30303030u));
                        const int32_t sc_e0 = (int32_t) ((sc0 >> sh_e) & 0xFFu);
                        const int32_t sc_e1 = (int32_t) ((sc1 >> sh_e) & 0xFFu);

#pragma unroll
                        for (int ml = 0; ml < 2; ++ml) {
                            const int m = mh + ml;
                            int32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                            mma_m16n8k32_s8(c0, c1, c2, c3, A[ml][0], A[ml][1], A[ml][2], A[ml][3], b_lo0, b_lo1);
                            C[m][n][0] += sc_e0 * c0;
                            C[m][n][1] += sc_e1 * c1;
                            C[m][n][2] += sc_e0 * c2;
                            C[m][n][3] += sc_e1 * c3;
                        }
                    }

                    ldmatrix_x4(A[0][0], A[0][1], A[0][2], A[0][3], &s.s_a[a_row_base + (mh + 0) * 16][a_c1]);
                    ldmatrix_x4(A[1][0], A[1][1], A[1][2], A[1][3], &s.s_a[a_row_base + (mh + 1) * 16][a_c1]);
#pragma unroll
                    for (int n = 0; n < 4; ++n) {
                        const int w_row = get_w_base(n) + groupID;
                        const uint32_t b_hi0 = (s.s_w[w_row][4 + 8 * c + tid_g]     >> 4) & 0x0F0F0F0Fu;
                        const uint32_t b_hi1 = (s.s_w[w_row][4 + 8 * c + 4 + tid_g] >> 4) & 0x0F0F0F0Fu;

                        const int wr0 = get_w_base(n) + tid_g * 2 + 0;
                        const int wr1 = get_w_base(n) + tid_g * 2 + 1;
                        const uint32_t u0_0 = s.s_w[wr0][1], u2_0 = s.s_w[wr0][3];
                        const uint32_t u0_1 = s.s_w[wr1][1], u2_1 = s.s_w[wr1][3];
                        const uint32_t sc0  = b_even < 4 ? (u0_0 & 0x3F3F3F3Fu) : ((u2_0 & 0x0F0F0F0Fu) | ((u0_0 >> 2) & 0x30303030u));
                        const uint32_t sc1  = b_even < 4 ? (u0_1 & 0x3F3F3F3Fu) : ((u2_1 & 0x0F0F0F0Fu) | ((u0_1 >> 2) & 0x30303030u));
                        const int32_t sc_o0 = (int32_t) ((sc0 >> sh_o) & 0xFFu);
                        const int32_t sc_o1 = (int32_t) ((sc1 >> sh_o) & 0xFFu);

#pragma unroll
                        for (int ml = 0; ml < 2; ++ml) {
                            const int m = mh + ml;
                            int32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                            mma_m16n8k32_s8(c0, c1, c2, c3, A[ml][0], A[ml][1], A[ml][2], A[ml][3], b_hi0, b_hi1);
                            C[m][n][0] += sc_o0 * c0;
                            C[m][n][1] += sc_o1 * c1;
                            C[m][n][2] += sc_o0 * c2;
                            C[m][n][3] += sc_o1 * c3;
                        }
                    }
                }
            }

            const int4 * by_sub_g = sy_sub + ((int64_t) bz * n_groups + g) * M_pad;

#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int wr0 = get_w_base(n) + tid_g * 2 + 0;
                const int wr1 = get_w_base(n) + tid_g * 2 + 1;

                const float2 dm0 = __half22float2(*(const half2 *) &s.s_w[wr0][0]);
                const float2 dm1 = __half22float2(*(const half2 *) &s.s_w[wr1][0]);

                const uint32_t u1_0 = s.s_w[wr0][2], u2_0 = s.s_w[wr0][3];
                const uint32_t u1_1 = s.s_w[wr1][2], u2_1 = s.s_w[wr1][3];
                const uint32_t m_lo0 = u1_0 & 0x3F3F3F3Fu;
                const uint32_t m_hi0 = ((u2_0 >> 4) & 0x0F0F0F0Fu) | ((u1_0 >> 2) & 0x30303030u);
                const uint32_t m_lo1 = u1_1 & 0x3F3F3F3Fu;
                const uint32_t m_hi1 = ((u2_1 >> 4) & 0x0F0F0F0Fu) | ((u1_1 >> 2) & 0x30303030u);

#pragma unroll
                for (int m = 0; m < WM; ++m) {
                    const int r0  = wy * (WM * 16) + m * 16 + groupID;
                    const int r1  = r0 + 8;
                    const int gm0 = m_block + r0;
                    const int gm1 = m_block + r1;
                    const float dA0 = s.s_ds_a[r0].x;
                    const float dA1 = s.s_ds_a[r1].x;
                    const int4 sub_v0 = gm0 < M ? by_sub_g[gm0] : make_int4(0, 0, 0, 0);
                    const int4 sub_v1 = gm1 < M ? by_sub_g[gm1] : make_int4(0, 0, 0, 0);
                    const int16_t * sub0 = (const int16_t *) &sub_v0;
                    const int16_t * sub1 = (const int16_t *) &sub_v1;

                    int32_t am00 = 0, am01 = 0, am10 = 0, am11 = 0;
#pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const int32_t mb0_l = (int32_t) ((m_lo0 >> (b * 8)) & 0xFFu);
                        const int32_t mb1_l = (int32_t) ((m_lo1 >> (b * 8)) & 0xFFu);
                        const int32_t mb0_h = (int32_t) ((m_hi0 >> (b * 8)) & 0xFFu);
                        const int32_t mb1_h = (int32_t) ((m_hi1 >> (b * 8)) & 0xFFu);
                        const int32_t s0_l  = (int32_t) sub0[b];
                        const int32_t s0_h  = (int32_t) sub0[b + 4];
                        const int32_t s1_l  = (int32_t) sub1[b];
                        const int32_t s1_h  = (int32_t) sub1[b + 4];
                        am00 += mb0_l * s0_l + mb0_h * s0_h;
                        am01 += mb1_l * s0_l + mb1_h * s0_h;
                        am10 += mb0_l * s1_l + mb0_h * s1_h;
                        am11 += mb1_l * s1_l + mb1_h * s1_h;
                    }
                    acc[m][n][0] = fmaf(dA0, fmaf(dm0.x, (float) C[m][n][0], -dm0.y * (float) am00), acc[m][n][0]);
                    acc[m][n][1] = fmaf(dA0, fmaf(dm1.x, (float) C[m][n][1], -dm1.y * (float) am01), acc[m][n][1]);
                    acc[m][n][2] = fmaf(dA1, fmaf(dm0.x, (float) C[m][n][2], -dm0.y * (float) am10), acc[m][n][2]);
                    acc[m][n][3] = fmaf(dA1, fmaf(dm1.x, (float) C[m][n][3], -dm1.y * (float) am11), acc[m][n][3]);
                }
            }
        }

        cur_st = (cur_st + 1 == NSTAGES) ? 0 : (cur_st + 1);
        pre_st = (pre_st + 1 == NSTAGES) ? 0 : (pre_st + 1);

        if (g + NSTAGES - 1 < n_groups) {
            __syncthreads();
        }
    }

    dst_t * dst = (dst_t *) dst_void + (int64_t) i3 * stride_sample_dst + (int64_t) i2 * stride_channel_dst;

    constexpr int n_out_tiles = has_fusion ? 2 : 4;
#pragma unroll
    for (int m = 0; m < WM; ++m) {
        const int gm0 = m_block + wy * (WM * 16) + m * 16 + groupID;
        const int gm1 = gm0 + 8;
#pragma unroll
        for (int n = 0; n < n_out_tiles; ++n) {
            const int gn0 = n_block + (has_fusion ? (wx * 16 + n * 8) : (wx * 32 + n * 8)) + tid_g * 2;
            const int gn1 = gn0 + 1;

            auto write_elem = [&](const int gm, const int gn, const int l) {
                if (gm < M && gn < N_dst) {
                    float val;
                    if constexpr (has_fusion) {
                        const float up_v   = acc[m][n][l];
                        const float gate_v = acc[m][n + 2][l];
                        val = ggml_cuda_op_glu_single(glu_op, gate_v, up_v, glu_limit);
                    } else {
                        val = acc[m][n][l];
                    }
                    dst[(int64_t) gm * stride_col_dst + gn] = ggml_cuda_cast<dst_t>(val);
                }
            };

            write_elem(gm0, gn0, 0);
            write_elem(gm0, gn1, 1);
            write_elem(gm1, gn0, 2);
            write_elem(gm1, gn1, 3);
        }
    }
#else
    GGML_UNUSED_VARS(x_up, x_gate, qy, ds_y, sy_sub, dst_void, glu_op, glu_limit,
                     K, N_dst, M, M_pad, stride_row_x, stride_col_dst,
                     nchannels_x, nchannels_y, stride_channel_x, stride_channel_dst,
                     nsamples_x, nsamples_y, stride_sample_x, stride_sample_dst);
    NO_DEVICE_CODE;
#endif // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
}

static bool can_use_q4k_sm80(
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        const ggml_tensor * dst,
        const int cc,
        const size_t smpbo) {
    if (!ampere_mma_available(cc) || cc < GGML_CUDA_CC_AMPERE || cc > GGML_CUDA_CC_ADA_LOVELACE || ids != nullptr) {
        return false;
    }
    if (src0->type != GGML_TYPE_Q4_K) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_BF16) {
        return false;
    }
    if (src0->ne[0] % BK != 0 || src1->ne[1] < 128) {
        return false;
    }
    if (src1->nb[0] != ggml_type_size(src1->type) || (src1->nb[1] % 16) != 0) {
        return false;
    }
    // Require at least 2-stage BM=64 (69 KiB) dynamic shared memory per block (fits SM80/SM86/SM89)
    if (sizeof(q4k_sm80_stage<64>) * 2 > smpbo) {
        return false;
    }
    return true;
}

static void launch_q4k_sm80(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion,
        cudaStream_t stream) {
    GGML_TENSOR_BINARY_OP_LOCALS;

    const int64_t K        = ne00;
    const int64_t N_dst    = ne01;
    const int64_t M        = ne11;
    const int64_t M_pad    = (M + 1) & ~int64_t(1);
    const int64_t n_groups = K / BK;
    const int64_t n_batch  = ne12 * ne13;

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s11 = src1->nb[1] / ts_src1;
    const int64_t s12 = src1->nb[2] / ts_src1;
    const int64_t s13 = src1->nb[3] / ts_src1;
    const int64_t s1  = dst->nb[1]  / ts_dst;
    const int64_t s2  = dst->nb[2]  / ts_dst;
    const int64_t s3  = dst->nb[3]  / ts_dst;

    ggml_cuda_pool & pool = ctx.pool();
    ggml_cuda_pool_alloc<int8_t> qy_alloc(pool, (size_t) n_batch * M * K);
    ggml_cuda_pool_alloc<float2> ds_alloc(pool, (size_t) n_batch * n_groups * M_pad);
    ggml_cuda_pool_alloc<int4>   sub_alloc(pool, (size_t) n_batch * n_groups * M_pad);

    const dim3 q_grid((unsigned) ((n_groups + 3) / 4), (unsigned) M, (unsigned) n_batch);
    const dim3 q_block(128, 1, 1);
    if (src1->type == GGML_TYPE_BF16) {
        quantize_q8_256_sm80_kernel<nv_bfloat16><<<q_grid, q_block, 0, stream>>>(
            (const nv_bfloat16 *) src1->data, qy_alloc.get(), ds_alloc.get(), sub_alloc.get(),
            K, M, M_pad, s11, s12, s13, ne12);
    } else {
        quantize_q8_256_sm80_kernel<float><<<q_grid, q_block, 0, stream>>>(
            (const float *) src1->data, qy_alloc.get(), ds_alloc.get(), sub_alloc.get(),
            K, M, M_pad, s11, s12, s13, ne12);
    }
    CUDA_CHECK(cudaGetLastError());

    const bool has_fusion = fusion != nullptr && fusion->gate != nullptr;
    const char * x_up   = (const char *) src0->data;
    const char * x_gate = has_fusion ? (const char *) fusion->gate->data : nullptr;
    const ggml_glu_op glu_op    = has_fusion ? fusion->glu_op    : GGML_GLU_OP_SWIGLU;
    const float       glu_limit = has_fusion ? fusion->glu_limit : 0.0f;

    const int BN_dst       = has_fusion ? (BN / 2) : BN;
    const int num_pid_n    = (int) ((N_dst + BN_dst - 1) / BN_dst);
    const int num_pid_m128 = (int) ((M + 127) / 128);
    const size_t smpbo     = ggml_cuda_info().devices[ctx.device].smpbo;
    const bool use_bm128   = (M >= 256) &&
                             (num_pid_m128 * num_pid_n >= 216) &&
                             (sizeof(q4k_sm80_stage<128>) * 3 <= smpbo);
    const bool use_4stage  = sizeof(q4k_sm80_stage<64>) * 4 <= smpbo;

    auto dispatch = [&](auto bm_tag, auto st_tag, auto fusion_tag, auto dst_tag) {
        constexpr int BM      = decltype(bm_tag)::value;
        constexpr int NSTAGES = decltype(st_tag)::value;
        constexpr bool F      = decltype(fusion_tag)::value;
        constexpr ggml_type T = decltype(dst_tag)::value;
        const int num_pid_m   = (int) ((M + BM - 1) / BM);
        const dim3 grid((unsigned) (num_pid_m * num_pid_n), 1, (unsigned) n_batch);
        const dim3 block(256, 1, 1);
        const size_t nbytes_shared = sizeof(q4k_sm80_stage<BM>) * NSTAGES;
        CUDA_SET_SHARED_MEMORY_LIMIT((mmq_q4k_sm80_kernel<BM, NSTAGES, F, T>), nbytes_shared);
        mmq_q4k_sm80_kernel<BM, NSTAGES, F, T><<<grid, block, nbytes_shared, stream>>>(
            x_up, x_gate, qy_alloc.get(), ds_alloc.get(), sub_alloc.get(), dst->data,
            glu_op, glu_limit, K, N_dst, M, M_pad, s01, s1,
            ne02, ne12, s02, s2, ne03, ne13, s03, s3);
    };

    auto dispatch_cfg = [&](auto bm_tag, auto st_tag) {
        if (has_fusion) {
            if (dst->type == GGML_TYPE_BF16) {
                dispatch(bm_tag, st_tag, std::true_type{}, std::integral_constant<ggml_type, GGML_TYPE_BF16>{});
            } else {
                dispatch(bm_tag, st_tag, std::true_type{}, std::integral_constant<ggml_type, GGML_TYPE_F32>{});
            }
        } else {
            if (dst->type == GGML_TYPE_BF16) {
                dispatch(bm_tag, st_tag, std::false_type{}, std::integral_constant<ggml_type, GGML_TYPE_BF16>{});
            } else {
                dispatch(bm_tag, st_tag, std::false_type{}, std::integral_constant<ggml_type, GGML_TYPE_F32>{});
            }
        }
    };

    if (use_bm128) {
        dispatch_cfg(std::integral_constant<int, 128>{}, std::integral_constant<int, 3>{});
    } else if (use_4stage) {
        dispatch_cfg(std::integral_constant<int, 64>{}, std::integral_constant<int, 4>{});
    } else {
        dispatch_cfg(std::integral_constant<int, 64>{}, std::integral_constant<int, 2>{});
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ggml_cuda_q4k_sm80
