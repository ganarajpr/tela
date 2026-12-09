#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace h3::vidu_s3::kernels {

void im2col_2d_f32(const float* src_cthw, float* col, int c_in, int t_total, int t_idx, int h, int w,
                   cudaStream_t stream);

void group_norm_silu_f32(const float* x, const float* conv_bias, const float* gn_w, const float* gn_b,
                         const float* residual, float* out, int c, int t, int h, int w, int groups, float eps,
                         cudaStream_t stream);

void pixel_shuffle_2x_f32(const float* src_4chw, const float* bias, float* dst_cthw, int c_out, int t_total,
                          int t_idx, int h_in, int w_in, cudaStream_t stream);

void bilinear_2x_add_f32(const float* lr_cthw, const float* conv_bias, float* hr_cthw, int c, int t, int h_lr,
                         int w_lr, cudaStream_t stream);

void fill_normal_philox_f32(float* out, std::size_t count, std::uint64_t seed, std::uint64_t offset,
                            cudaStream_t stream);

void copy_frames_cthw_f32(const float* src, int src_t_total, int src_t_begin, float* dst, int dst_t_total,
                          int dst_t_begin, int c, int t_copy, int hw, cudaStream_t stream);

void mix_noise_frame_cthw_f32(float* state_cthw, const float* noise_cthw, int c, int state_t_total, int state_t_idx,
                              int noise_t_total, int noise_t_idx, int hw, float alpha, float beta,
                              cudaStream_t stream);

void euler_sub_cthw_f32(float* state_cthw, const float* vel_cthw, int c, int t_total, int t_begin, int hw, float dt,
                        cudaStream_t stream);

void cthw_f32_to_thwc_bf16(const float* src_cthw, __nv_bfloat16* dst_thwc, int c, int t, int hw,
                           cudaStream_t stream);

void thwc_bf16_to_cthw_f32(const __nv_bfloat16* src_thwc, float* dst_cthw, int c, int t, int hw,
                           cudaStream_t stream);

void fill_refiner_selector(std::int32_t* selector, int total_tokens, int prefix_tokens, cudaStream_t stream);

}  // namespace h3::vidu_s3::kernels
