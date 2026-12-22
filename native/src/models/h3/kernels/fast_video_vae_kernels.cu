#include "models/h3/kernels/fast_video_vae_kernels.h"

#include "core/check.h"
#include "core/math.h"

#include <cstddef>

namespace tela::model::fastvae {
namespace {

constexpr int k_block = 256;
constexpr int k_dim = 2048;
constexpr int k_time_block = 5;
constexpr int k_global_rows = 5;

__device__ __constant__ float k_pix_mean[3] = {0.485f, 0.456f, 0.406f};
__device__ __constant__ float k_pix_std[3] = {0.229f, 0.224f, 0.225f};

__device__ __forceinline__ std::size_t global_index() {
  return std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
}

__device__ __forceinline__ std::size_t stream_row(int t, int hw, int pixel) {
  return std::size_t(t) * hw + std::size_t(t / k_time_block) * k_global_rows + pixel;
}

__global__ void embed_latent_kernel(const float* __restrict__ latent, int t_src, int t0, int n_t, int h, int w,
                                    const float* __restrict__ mean, const float* __restrict__ stdv,
                                    const float* __restrict__ pq_w, const float* __restrict__ pq_b,
                                    __nv_bfloat16* __restrict__ out) {
  const std::size_t hw = std::size_t(h) * w;
  const std::size_t idx = global_index();
  if (idx >= std::size_t(n_t) * hw * k_latent_c) return;
  const int d = int(idx % k_latent_c);
  const std::size_t row = idx / k_latent_c;
  const int t = min(t0 + int(row / hw), t_src - 1);
  const std::size_t base = std::size_t(t) * hw + row % hw;
  const std::size_t channel_stride = std::size_t(t_src) * hw;
  float acc = pq_b[d];
  for (int c = 0; c < k_latent_c; ++c) {
    const float z = fmaf(latent[std::size_t(c) * channel_stride + base], stdv[c], mean[c]);
    acc = fmaf(pq_w[d * k_latent_c + c], z, acc);
  }
  out[idx] = __float2bfloat16_rn(acc);
}

__device__ __forceinline__ float anchor_logit(const __nv_bfloat16* __restrict__ kk, const float* __restrict__ query,
                                              int t, int hw, int pixel, int head) {
  const __nv_bfloat16* row =
      kk + (std::size_t(t) * hw + pixel) * (k_anchor_heads * k_anchor_head_dim) + head * k_anchor_head_dim;
  float dot = 0.f;
  for (int i = 0; i < k_anchor_head_dim; ++i)
    dot = fmaf(__bfloat162float(row[i]), query[head * k_anchor_head_dim + i], dot);
  return dot * 0.125f;
}

__global__ void anchor_weights_kernel(const __nv_bfloat16* __restrict__ kk, const float* __restrict__ query, int t,
                                      int hw, float* __restrict__ out) {
  const int idx = int(global_index());
  if (idx >= hw * k_anchor_heads) return;
  const int pixel = idx / k_anchor_heads, head = idx % k_anchor_heads;
  float* w = out + std::size_t(idx) * t;
  float peak = -3e38f;
  for (int i = 0; i < t; ++i) {
    const float l = anchor_logit(kk, query, i, hw, pixel, head);
    w[i] = l;
    peak = fmaxf(peak, l);
  }
  float sum = 0.f;
  for (int i = 0; i < t; ++i) {
    const float e = expf(w[i] - peak);
    w[i] = e;
    sum += e;
  }
  const float inv = 1.f / sum;
  for (int i = 0; i < t; ++i) w[i] *= inv;
}

__global__ void anchor_pool_kernel(const __nv_bfloat16* __restrict__ x, const float* __restrict__ weights, int t,
                                   int hw, __nv_bfloat16* __restrict__ out) {
  const std::size_t idx = global_index();
  if (idx >= std::size_t(hw) * k_dim) return;
  const int d = int(idx % k_dim);
  const int pixel = int(idx / k_dim);
  const float* w = weights + std::size_t(pixel * k_anchor_heads + d / (k_dim / k_anchor_heads)) * t;
  float s1 = 0.f, s2 = 0.f, pool = 0.f;
  for (int i = 0; i < t; ++i) {
    const float v = __bfloat162float(x[stream_row(i, hw, pixel) * k_dim + d]);
    s1 += v;
    s2 = fmaf(v, v, s2);
    pool = fmaf(w[i], v, pool);
  }
  const float mean = s1 / float(t);
  const float var = fmaxf(s2 / float(t) - mean * mean, 0.f);
  __nv_bfloat16* dst = out + std::size_t(pixel) * (3 * k_dim);
  dst[d] = __float2bfloat16_rn(mean);
  dst[k_dim + d] = __float2bfloat16_rn(sqrtf(var + 1e-6f));
  dst[2 * k_dim + d] = __float2bfloat16_rn(pool);
}

__global__ void concat_anchor_kernel(const __nv_bfloat16* __restrict__ h, const __nv_bfloat16* __restrict__ anchor,
                                     int n, int row0, int hw, __nv_bfloat16* __restrict__ out) {
  constexpr int k_cols = k_dim + k_anchor_c;
  const std::size_t idx = global_index();
  if (idx >= std::size_t(n) * k_cols) return;
  const int c = int(idx % k_cols);
  const int r = int(idx / k_cols);
  out[idx] = c < k_dim ? h[std::size_t(r) * k_dim + c]
                       : anchor[std::size_t((row0 + r) % hw) * k_anchor_c + (c - k_dim)];
}

__global__ void gate_anchor_kernel(__nv_bfloat16* __restrict__ g, const __nv_bfloat16* __restrict__ anchor, int n,
                                   int row0, int hw) {
  const std::size_t idx = global_index();
  if (idx >= std::size_t(n) * k_anchor_c) return;
  const int c = int(idx % k_anchor_c);
  const int r = int(idx / k_anchor_c);
  const float v = __bfloat162float(g[idx]);
  const float s = 1.f / (1.f + expf(-v));
  g[idx] = __float2bfloat16_rn(s * __bfloat162float(anchor[std::size_t((row0 + r) % hw) * k_anchor_c + c]));
}

__global__ void im2col3x3_kernel(const __nv_bfloat16* __restrict__ x, int h, int w, int c, int dilation,
                                 std::int64_t row0, int n, __nv_bfloat16* __restrict__ out) {
  const int vecs = c / 8;
  const std::size_t idx = global_index();
  if (idx >= std::size_t(n) * 9 * vecs) return;
  const int v = int(idx % vecs);
  const int tap = int((idx / vecs) % 9);
  const int r = int(idx / (std::size_t(vecs) * 9));
  const std::int64_t row = row0 + r;
  const std::int64_t hw = std::int64_t(h) * w;
  const std::int64_t frame = row / hw;
  const int pixel = int(row - frame * hw);
  const int y = pixel / w + (tap / 3 - 1) * dilation;
  const int xx = pixel % w + (tap % 3 - 1) * dilation;
  uint4 value = make_uint4(0u, 0u, 0u, 0u);
  if (y >= 0 && y < h && xx >= 0 && xx < w)
    value = *reinterpret_cast<const uint4*>(x + std::size_t((frame * h + y) * w + xx) * c + v * 8);
  *reinterpret_cast<uint4*>(out + (std::size_t(r) * 9 + tap) * c + v * 8) = value;
}

// Element `e` (pixel * c + channel) of frame `j` relative to the start of x; j is -2, -1 or >= 0.
__device__ __forceinline__ __nv_bfloat16 causal_frame(const __nv_bfloat16* __restrict__ x,
                                                      const __nv_bfloat16* __restrict__ hist, bool is_first, int j,
                                                      std::size_t frame_elems, std::size_t e) {
  if (j >= 0) return x[std::size_t(j) * frame_elems + e];
  return is_first ? x[e] : hist[std::size_t(2 + j) * frame_elems + e];
}

__global__ void temporal_stack_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ hist,
                                      bool is_first, int f, int hw, int c, __nv_bfloat16* __restrict__ out) {
  const std::size_t frame_elems = std::size_t(hw) * c;
  const std::size_t idx = global_index();
  if (idx >= std::size_t(f) * frame_elems) return;
  const int frame = int(idx / frame_elems);
  const std::size_t e = idx % frame_elems;
  const std::size_t pixel = e / c, ch = e % c;
  __nv_bfloat16* dst = out + (std::size_t(frame) * hw + pixel) * (3 * c) + ch;
  for (int tap = 0; tap < 3; ++tap)
    dst[std::size_t(tap) * c] = causal_frame(x, hist, is_first, frame + tap - 2, frame_elems, e);
}

__global__ void history_update_kernel(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ hist,
                                      bool is_first, int f, int hw, int c) {
  const std::size_t frame_elems = std::size_t(hw) * c;
  const std::size_t e = global_index();
  if (e >= frame_elems) return;
  // One thread owns both history slots of an element, so the in-place shift for f == 1 cannot race.
  const __nv_bfloat16 older = causal_frame(x, hist, is_first, f - 2, frame_elems, e);
  const __nv_bfloat16 newer = causal_frame(x, hist, is_first, f - 1, frame_elems, e);
  hist[e] = older;
  hist[frame_elems + e] = newer;
}

__global__ void depthwise3x3_kernel(const __nv_bfloat16* __restrict__ x, int f, int h, int w, int c,
                                    const float* __restrict__ weight, const float* __restrict__ bias,
                                    __nv_bfloat16* __restrict__ out) {
  const std::size_t idx = global_index();
  if (idx >= std::size_t(f) * h * w * c) return;
  const int ch = int(idx % c);
  std::size_t rem = idx / c;
  const int px = int(rem % w);
  rem /= w;
  const int py = int(rem % h);
  const int frame = int(rem / h);
  float acc = bias[ch];
  for (int tap = 0; tap < 9; ++tap) {
    const int y = py + tap / 3 - 1, xx = px + tap % 3 - 1;
    if (y < 0 || y >= h || xx < 0 || xx >= w) continue;
    acc = fmaf(weight[tap * c + ch], __bfloat162float(x[(std::size_t(frame * h + y) * w + xx) * c + ch]), acc);
  }
  out[idx] = __float2bfloat16_rn(acc);
}

__global__ void depthwise_temporal_kernel(const __nv_bfloat16* __restrict__ x,
                                          const __nv_bfloat16* __restrict__ hist, bool is_first, int f, int hw,
                                          int c, const float* __restrict__ weight,
                                          __nv_bfloat16* __restrict__ out) {
  const std::size_t frame_elems = std::size_t(hw) * c;
  const std::size_t idx = global_index();
  if (idx >= std::size_t(f) * frame_elems) return;
  const int frame = int(idx / frame_elems);
  const std::size_t e = idx % frame_elems;
  const int ch = int(e % c);
  float acc = 0.f;
  for (int tap = 0; tap < 3; ++tap)
    acc = fmaf(weight[tap * c + ch],
               __bfloat162float(causal_frame(x, hist, is_first, frame + tap - 2, frame_elems, e)), acc);
  out[idx] = __float2bfloat16_rn(acc);
}

__global__ void silu_kernel(__nv_bfloat16* x, std::int64_t count) {
  const std::int64_t idx = std::int64_t(global_index());
  if (idx >= count) return;
  const float v = __bfloat162float(x[idx]);
  x[idx] = __float2bfloat16_rn(v / (1.f + expf(-v)));
}

__global__ void unpatchify_base_kernel(const __nv_bfloat16* __restrict__ patches, int h, int w, int pf0, int frames,
                                       float* __restrict__ out) {
  constexpr int p = 16, pt = 4;
  const int img_h = h * p, img_w = w * p;
  const std::size_t idx = global_index();
  if (idx >= std::size_t(frames) * img_h * img_w * 3) return;
  const int ch = int(idx % 3);
  std::size_t rem = idx / 3;
  const int px = int(rem % img_w);
  rem /= img_w;
  const int py = int(rem % img_h);
  const int pf = pf0 + int(rem / img_h);
  const std::size_t row = std::size_t(py / p) * w + px / p;
  const int col = ((ch * pt + pf) * p + py % p) * p + px % p;
  out[idx] = __bfloat162float(patches[row * (3 * pt * p * p) + col]);
}

// Mean of the k x k block of base [.., img_w, 3] whose top-left pixel is (frame, y0, x0), channel ch.
__device__ __forceinline__ float pooled(const float* __restrict__ base, int img_h, int img_w, int frame, int y0,
                                        int x0, int k, int ch) {
  float sum = 0.f;
  for (int dy = 0; dy < k; ++dy)
    for (int dx = 0; dx < k; ++dx)
      sum += base[(std::size_t(frame * img_h + y0 + dy) * img_w + x0 + dx) * 3 + ch];
  return sum / float(k * k);
}

__global__ void unpatchify_q_kernel(const __nv_bfloat16* __restrict__ patches, int h, int w, int pf0, int frames,
                                    const float* __restrict__ base, const float* __restrict__ proj_w,
                                    const float* __restrict__ proj_b, __nv_bfloat16* __restrict__ out) {
  constexpr int p = 4, pt = 4, k_c = 48;
  const int qh = h * p, qw = w * p;
  const std::size_t idx = global_index();
  if (idx >= std::size_t(frames) * qh * qw * k_c) return;
  const int ch = int(idx % k_c);
  std::size_t rem = idx / k_c;
  const int x = int(rem % qw);
  rem /= qw;
  const int y = int(rem % qh);
  const int frame = int(rem / qh);
  const std::size_t row = std::size_t(y / p) * w + x / p;
  const int col = ((ch * pt + pf0 + frame) * p + y % p) * p + x % p;
  float acc = __bfloat162float(patches[row * (k_c * pt * p * p) + col]) + proj_b[ch];
  for (int j = 0; j < 3; ++j)
    acc = fmaf(proj_w[ch * 3 + j], pooled(base, qh * 4, qw * 4, frame, y * 4, x * 4, 4, j), acc);
  out[idx] = __float2bfloat16_rn(acc);
}

__global__ void shuffle_inject_kernel(const __nv_bfloat16* __restrict__ up, int frames, int h, int w, int c_out,
                                      const float* __restrict__ base, int k, const float* __restrict__ proj_w,
                                      const float* __restrict__ proj_b, __nv_bfloat16* __restrict__ out) {
  const int oh = h * 2, ow = w * 2;
  const std::size_t idx = global_index();
  if (idx >= std::size_t(frames) * oh * ow * c_out) return;
  const int ch = int(idx % c_out);
  std::size_t rem = idx / c_out;
  const int x = int(rem % ow);
  rem /= ow;
  const int y = int(rem % oh);
  const int frame = int(rem / oh);
  const std::size_t src = std::size_t(frame * h + y / 2) * w + x / 2;
  float acc = __bfloat162float(up[src * (4 * c_out) + ch * 4 + (y & 1) * 2 + (x & 1)]) + proj_b[ch];
  for (int j = 0; j < 3; ++j)
    acc = fmaf(proj_w[ch * 3 + j], pooled(base, oh * k, ow * k, frame, y * k, x * k, k, j), acc);
  out[idx] = __float2bfloat16_rn(acc);
}

__global__ void finalize_rgb_kernel(const float* __restrict__ base, const __nv_bfloat16* __restrict__ delta,
                                    int delta_stride, std::int64_t n, std::uint8_t* __restrict__ out_u8,
                                    float* __restrict__ out_f32) {
  const std::int64_t idx = std::int64_t(global_index());
  if (idx >= n) return;
  for (int ch = 0; ch < 3; ++ch) {
    float v = base[idx * 3 + ch];
    if (delta) v += __bfloat162float(delta[idx * delta_stride + ch]);
    v = fminf(fmaxf(v * k_pix_std[ch] + k_pix_mean[ch], 0.f), 1.f);
    out_u8[idx * 3 + ch] = static_cast<std::uint8_t>(rintf(v * 255.f));
    if (out_f32) out_f32[idx * 3 + ch] = v;
  }
}

}

void embed_latent(const float* latent, int t_src, int t0, int n_t, int h, int w, const float* mean,
                  const float* stdv, const float* pq_w, const float* pq_b, __nv_bfloat16* out,
                  cudaStream_t stream) {
  const std::size_t total = std::size_t(n_t) * h * w * k_latent_c;
  embed_latent_kernel<<<blocks_for(total, k_block), k_block, 0, stream>>>(latent, t_src, t0, n_t, h, w, mean, stdv,
                                                                          pq_w, pq_b, out);
  CUDA_CHECK(cudaGetLastError());
}

void anchor_weights(const __nv_bfloat16* kk, const float* query, int t, int hw, float* out, cudaStream_t stream) {
  anchor_weights_kernel<<<blocks_for(std::size_t(hw) * k_anchor_heads, k_block), k_block, 0, stream>>>(kk, query, t,
                                                                                                       hw, out);
  CUDA_CHECK(cudaGetLastError());
}

void anchor_pool(const __nv_bfloat16* x, const float* weights, int t, int hw, __nv_bfloat16* out,
                 cudaStream_t stream) {
  anchor_pool_kernel<<<blocks_for(std::size_t(hw) * k_dim, k_block), k_block, 0, stream>>>(x, weights, t, hw, out);
  CUDA_CHECK(cudaGetLastError());
}

void concat_anchor(const __nv_bfloat16* h, const __nv_bfloat16* anchor, int n, int row0, int hw,
                   __nv_bfloat16* out, cudaStream_t stream) {
  const std::size_t total = std::size_t(n) * (k_dim + k_anchor_c);
  concat_anchor_kernel<<<blocks_for(total, k_block), k_block, 0, stream>>>(h, anchor, n, row0, hw, out);
  CUDA_CHECK(cudaGetLastError());
}

void gate_anchor(__nv_bfloat16* g, const __nv_bfloat16* anchor, int n, int row0, int hw, cudaStream_t stream) {
  const std::size_t total = std::size_t(n) * k_anchor_c;
  gate_anchor_kernel<<<blocks_for(total, k_block), k_block, 0, stream>>>(g, anchor, n, row0, hw);
  CUDA_CHECK(cudaGetLastError());
}

void im2col3x3(const __nv_bfloat16* x, int h, int w, int c, int dilation, std::int64_t row0, int n,
               __nv_bfloat16* out, cudaStream_t stream) {
  TELA_CHECK(c > 0 && c % 8 == 0, "fast_video_vae: im2col channels must be a multiple of 8");
  const std::size_t total = std::size_t(n) * 9 * (c / 8);
  im2col3x3_kernel<<<blocks_for(total, k_block), k_block, 0, stream>>>(x, h, w, c, dilation, row0, n, out);
  CUDA_CHECK(cudaGetLastError());
}

void temporal_stack(const __nv_bfloat16* x, const __nv_bfloat16* hist, bool is_first, int f, int hw, int c,
                    __nv_bfloat16* out, cudaStream_t stream) {
  const std::size_t total = std::size_t(f) * hw * c;
  temporal_stack_kernel<<<blocks_for(total, k_block), k_block, 0, stream>>>(x, hist, is_first, f, hw, c, out);
  CUDA_CHECK(cudaGetLastError());
}

void history_update(const __nv_bfloat16* x, __nv_bfloat16* hist, bool is_first, int f, int hw, int c,
                    cudaStream_t stream) {
  const std::size_t total = std::size_t(hw) * c;
  history_update_kernel<<<blocks_for(total, k_block), k_block, 0, stream>>>(x, hist, is_first, f, hw, c);
  CUDA_CHECK(cudaGetLastError());
}

void depthwise3x3(const __nv_bfloat16* x, int f, int h, int w, int c, const float* weight, const float* bias,
                  __nv_bfloat16* out, cudaStream_t stream) {
  const std::size_t total = std::size_t(f) * h * w * c;
  depthwise3x3_kernel<<<blocks_for(total, k_block), k_block, 0, stream>>>(x, f, h, w, c, weight, bias, out);
  CUDA_CHECK(cudaGetLastError());
}

void depthwise_temporal(const __nv_bfloat16* x, const __nv_bfloat16* hist, bool is_first, int f, int hw, int c,
                        const float* weight, __nv_bfloat16* out, cudaStream_t stream) {
  const std::size_t total = std::size_t(f) * hw * c;
  depthwise_temporal_kernel<<<blocks_for(total, k_block), k_block, 0, stream>>>(x, hist, is_first, f, hw, c, weight,
                                                                                out);
  CUDA_CHECK(cudaGetLastError());
}

void silu_inplace(__nv_bfloat16* x, std::int64_t count, cudaStream_t stream) {
  silu_kernel<<<blocks_for(std::size_t(count), k_block), k_block, 0, stream>>>(x, count);
  CUDA_CHECK(cudaGetLastError());
}

void unpatchify_base(const __nv_bfloat16* patches, int h, int w, int pf0, int frames, float* out,
                     cudaStream_t stream) {
  const std::size_t total = std::size_t(frames) * (h * 16) * (w * 16) * 3;
  unpatchify_base_kernel<<<blocks_for(total, k_block), k_block, 0, stream>>>(patches, h, w, pf0, frames, out);
  CUDA_CHECK(cudaGetLastError());
}

void unpatchify_q(const __nv_bfloat16* patches, int h, int w, int pf0, int frames, const float* base,
                  const float* proj_w, const float* proj_b, __nv_bfloat16* out, cudaStream_t stream) {
  const std::size_t total = std::size_t(frames) * (h * 4) * (w * 4) * 48;
  unpatchify_q_kernel<<<blocks_for(total, k_block), k_block, 0, stream>>>(patches, h, w, pf0, frames, base, proj_w,
                                                                          proj_b, out);
  CUDA_CHECK(cudaGetLastError());
}

void shuffle_inject(const __nv_bfloat16* up, int frames, int h, int w, int c_out, const float* base, int k,
                    const float* proj_w, const float* proj_b, __nv_bfloat16* out, cudaStream_t stream) {
  const std::size_t total = std::size_t(frames) * (h * 2) * (w * 2) * c_out;
  shuffle_inject_kernel<<<blocks_for(total, k_block), k_block, 0, stream>>>(up, frames, h, w, c_out, base, k, proj_w,
                                                                            proj_b, out);
  CUDA_CHECK(cudaGetLastError());
}

void finalize_rgb(const float* base, const __nv_bfloat16* delta, int delta_stride, std::int64_t n,
                  std::uint8_t* out_u8, float* out_f32, cudaStream_t stream) {
  finalize_rgb_kernel<<<blocks_for(std::size_t(n), k_block), k_block, 0, stream>>>(base, delta, delta_stride, n,
                                                                                   out_u8, out_f32);
  CUDA_CHECK(cudaGetLastError());
}

}
