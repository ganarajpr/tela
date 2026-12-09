#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>

namespace h3::models::kandinsky_sr::flux_ops {

std::size_t group_norm_scratch_bytes(int hw, int groups) noexcept;

void group_norm_bf16(const __nv_bfloat16* x, const float* weight, const float* bias, __nv_bfloat16* out,
                     void* scratch, int hw, int channels, int groups, float eps, bool apply_silu, cudaStream_t stream);

void f32_bias_res_to_bf16(const float* src, const float* bias, const __nv_bfloat16* residual, __nv_bfloat16* dst,
                          int rows, int cols, cudaStream_t stream);

void softmax_scaled_rows_to_bf16(const float* scores, __nv_bfloat16* probs, int rows, int cols, float scale,
                                 cudaStream_t stream);

void vae_bf16_to_unit_f32(const __nv_bfloat16* vae_out, float* unit_rgb, std::size_t count, cudaStream_t stream);

void scale_bf16_to_f32(const __nv_bfloat16* src, float* dst, float scale, std::size_t count, cudaStream_t stream);

}
