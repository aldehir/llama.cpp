#include "common-context.cuh"
#include "common-launch.cuh"
#include "softcap.cuh"

static __global__ void softcap_f32(const float * x, float * dst, const float scale, const float softcap, const int k) {
    ggml_cuda_pdl_lc();
    const int i = blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    ggml_cuda_pdl_sync();
    dst[i] = tanhf(scale * x[i]) * softcap;
}

static __global__ void softcap_f32_vec4(const float4 * __restrict__ x, float4 * __restrict__ dst, const float scale, const float softcap, const int k4) {
    ggml_cuda_pdl_lc();
    const int i = blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k4) {
        return;
    }

    ggml_cuda_pdl_sync();
    const float4 v = x[i];
    float4 o;
    o.x = tanhf(scale * v.x) * softcap;
    o.y = tanhf(scale * v.y) * softcap;
    o.z = tanhf(scale * v.z) * softcap;
    o.w = tanhf(scale * v.w) * softcap;
    dst[i] = o;
}

static void softcap_f32_cuda(const float * x, float * dst, const float scale, const float softcap, const int k, cudaStream_t stream) {
    if ((k & 3) == 0 && (((uintptr_t) x | (uintptr_t) dst) & 15) == 0) {
        const int k4 = k >> 2;
        const int num_blocks = (k4 + CUDA_SOFTCAP_BLOCK_SIZE - 1) / CUDA_SOFTCAP_BLOCK_SIZE;
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(num_blocks, CUDA_SOFTCAP_BLOCK_SIZE, 0, stream);
        ggml_cuda_kernel_launch(softcap_f32_vec4, launch_params, (const float4 *) x, (float4 *) dst, scale, softcap, k4);
        return;
    }
    const int num_blocks = (k + CUDA_SOFTCAP_BLOCK_SIZE - 1) / CUDA_SOFTCAP_BLOCK_SIZE;
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(num_blocks, CUDA_SOFTCAP_BLOCK_SIZE, 0, stream);
    ggml_cuda_kernel_launch(softcap_f32, launch_params, x, dst, scale, softcap, k);
}

// fused [GGML_OP_SCALE +] GGML_OP_SCALE + GGML_UNARY_OP_TANH + GGML_OP_SCALE
void ggml_cuda_op_softcap(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * src, float pre_scale) {
    const ggml_tensor * src0 = src->src[0];
    const float * src0_d = (const float *)src0->data;
    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    float scale;
    float softcap;
    memcpy(&scale,   (float *) src->op_params + 0, sizeof(float));
    memcpy(&softcap, (float *) dst->op_params + 0, sizeof(float));

    softcap_f32_cuda(src0_d, dst_d, pre_scale * scale, softcap, ggml_nelements(src0), stream);
}
