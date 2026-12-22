#pragma once

// Index / pointwise kernels of the fast perceiver video decoder. Every multiply-accumulate with a dense weight
// runs through nn::Linear (cuBLASLt); these only move and combine. Pixel tensors are NHWC: rows = pixels in
// (frame, y, x) order, columns = channels.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace tela::model::fastvae {

inline constexpr int k_latent_c = 24;
inline constexpr int k_anchor_c = 512;
inline constexpr int k_anchor_heads = 4;
inline constexpr int k_anchor_head_dim = 64;

// latent [24, t_src, h, w] normalised -> post_quant_conv(z * std + mean) for latent frames [t0, t0 + n_t),
// source frame clamped to t_src - 1 (a still is decoded as the same latent five times).
void embed_latent(const float* latent, int t_src, int t0, int n_t, int h, int w, const float* mean,
                  const float* stdv, const float* pq_w, const float* pq_b, __nv_bfloat16* out,
                  cudaStream_t stream);

// kk [t*hw, 256] -> softmax over t of (kk . query) / 8, per (pixel, head): out [hw*4, t].
void anchor_weights(const __nv_bfloat16* kk, const float* query, int t, int hw, float* out, cudaStream_t stream);

// x = the decoder residual stream (block-major, 5 global rows after every 5 latent frames), dim 2048.
// out [hw, 3*2048] = [mean, sqrt(var + 1e-6), attention pool] over the t latent frames.
void anchor_pool(const __nv_bfloat16* x, const float* weights, int t, int hw, __nv_bfloat16* out,
                 cudaStream_t stream);

// out [n, 2560] = [h[r], anchor[(row0 + r) % hw]]
void concat_anchor(const __nv_bfloat16* h, const __nv_bfloat16* anchor, int n, int row0, int hw,
                   __nv_bfloat16* out, cudaStream_t stream);

// g[r] = sigmoid(g[r]) * anchor[(row0 + r) % hw], g [n, 512]
void gate_anchor(__nv_bfloat16* g, const __nv_bfloat16* anchor, int n, int row0, int hw, cudaStream_t stream);

// Zero-padded 3x3 neighbourhood of rows [row0, row0 + n) of x [frames*h*w, c] -> out [n, 9c],
// column = (ky*3 + kx)*c + channel. c must be a multiple of 8.
void im2col3x3(const __nv_bfloat16* x, int h, int w, int c, int dilation, std::int64_t row0, int n,
               __nv_bfloat16* out, cudaStream_t stream);

// Causal temporal taps: out [f*hw, 3c] = [x(t-2), x(t-1), x(t)]. hist [2*hw, c] holds the two frames before x;
// is_first replicates x's first frame instead of reading hist.
void temporal_stack(const __nv_bfloat16* x, const __nv_bfloat16* hist, bool is_first, int f, int hw, int c,
                    __nv_bfloat16* out, cudaStream_t stream);

// hist <- the last two frames of [previous two, x].
void history_update(const __nv_bfloat16* x, __nv_bfloat16* hist, bool is_first, int f, int hw, int c,
                    cudaStream_t stream);

// Zero-padded depthwise 3x3 with bias; weight [9, c] indexed (tap, channel). c must be a multiple of 8.
void depthwise3x3(const __nv_bfloat16* x, int f, int h, int w, int c, const float* weight, const float* bias,
                  __nv_bfloat16* out, cudaStream_t stream);

// Causal depthwise 3-tap: out(t) = w0*x(t-2) + w1*x(t-1) + w2*x(t); weight [3, c]. Same hist rules as above.
void depthwise_temporal(const __nv_bfloat16* x, const __nv_bfloat16* hist, bool is_first, int f, int hw, int c,
                        const float* weight, __nv_bfloat16* out, cudaStream_t stream);

void silu_inplace(__nv_bfloat16* x, std::int64_t count, cudaStream_t stream);

// One latent frame of proj_out patches [h*w, 3*4*16*16] -> rgb [frames, 16h, 16w, 3] for its pixel frames
// [pf0, pf0 + frames), decoder (ImageNet-normalised) space.
void unpatchify_base(const __nv_bfloat16* patches, int h, int w, int pf0, int frames, float* out,
                     cudaStream_t stream);

// detail_in patches [h*w, 48*4*4*4] -> [frames, 4h, 4w, 48] plus rgb_q_proj(avg_pool4(base)).
void unpatchify_q(const __nv_bfloat16* patches, int h, int w, int pf0, int frames, const float* base,
                  const float* proj_w, const float* proj_b, __nv_bfloat16* out, cudaStream_t stream);

// up [frames*h*w, 4*c_out] -> pixel_shuffle(2) [frames, 2h, 2w, c_out] plus proj(avg_pool_k(base)), where base
// is [frames, 2h*k, 2w*k, 3]; k is 1 or 2.
void shuffle_inject(const __nv_bfloat16* up, int frames, int h, int w, int c_out, const float* base, int k,
                    const float* proj_w, const float* proj_b, __nv_bfloat16* out, cudaStream_t stream);

// rgb = clamp((base + delta) * std + mean, 0, 1) for n pixels; delta [n, delta_stride] may be null. Writes HWC
// RGB u8 (round half to even) and optionally the float frames.
void finalize_rgb(const float* base, const __nv_bfloat16* delta, int delta_stride, std::int64_t n,
                  std::uint8_t* out_u8, float* out_f32, cudaStream_t stream);

}
