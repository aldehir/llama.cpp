#pragma once

#include "common-context.cuh"

bool ggml_cuda_should_use_nvfp4_cublaslt(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst,
        ggml_prec prec_requested, int cc);

bool ggml_cuda_mul_mat_nvfp4_cublaslt(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * dst, const ggml_tensor * weight_scale, const ggml_tensor * input_scale,
        ggml_prec prec_requested);

bool ggml_cuda_should_fuse_mlp_nvfp4_cublaslt(
        const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu,
        const ggml_tensor * down, int cc);

bool ggml_cuda_fused_mlp_nvfp4_cublaslt(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu,
        ggml_tensor * down);

void ggml_cuda_nvfp4_cublaslt_free_buffer(int device, void * base_ptr, size_t size);

void ggml_cuda_nvfp4_cublaslt_clear_src1_cache(int device);
