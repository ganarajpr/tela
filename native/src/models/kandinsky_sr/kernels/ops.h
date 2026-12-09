#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <vector>

namespace h3::models::kandinsky_sr::ops {

void build_rope_3d_host(int t_dim, int h_dim, int w_dim, const int rope_axes[3], const float rope_scale[3],
                        std::vector<float2>& out);

void qk_rmsnorm_interleaved_rope_3d(__nv_bfloat16* q, __nv_bfloat16* k, int q_row_stride, int k_row_stride,
                                    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w, const float2* rope,
                                    int rows, int heads, int head_dim, cudaStream_t stream);

void add_row_f32_to_bf16(__nv_bfloat16* x, const float* row_bias, int rows, int cols, cudaStream_t stream);

void patchify_2d_hwc_to_tokens(const __nv_bfloat16* lat_hwc, __nv_bfloat16* tokens, int h, int w, int c, int ph, int pw,
                               cudaStream_t stream);

void unpatchify_2d_tokens_to_hwc(const __nv_bfloat16* tokens, __nv_bfloat16* out_hwc, int h, int w, int c, int ph,
                                 int pw, cudaStream_t stream);

void unpatchify_2d_flow_step(const __nv_bfloat16* pred_tokens, const float* lq_hwc, float timestep, float inv_vae_scale,
                             __nv_bfloat16* out_hwc, int h, int w, int c, int ph, int pw, cudaStream_t stream);

void bicubic_resize_rgb_f32(const float* src_hwc, float* dst_hwc, int src_h, int src_w, int dst_h, int dst_w,
                            bool clamp_unit, cudaStream_t stream);

void affine_f32_to_bf16(const float* src, __nv_bfloat16* dst, float scale, float bias, std::size_t count,
                        cudaStream_t stream);

}
