#include "models/kandinsky_sr/kernels/ops.h"

#include "core/cast.cuh"
#include "core/check.h"
#include "core/math.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/launch.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace h3::models::kandinsky_sr::ops {
namespace {

constexpr int k_threads = 256;
constexpr int k_warp_size = 32;

template <int HeadDim>
__global__ void qk_rmsnorm_interleaved_rope_3d_kernel(__nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ k,
                                                      int q_row_stride, int k_row_stride,
                                                      const __nv_bfloat16* __restrict__ q_norm_w,
                                                      const __nv_bfloat16* __restrict__ k_norm_w,
                                                      const float2* __restrict__ rope, int rows, int heads, float eps) {
  constexpr int k_pairs_per_lane = (HeadDim / 2) / k_warp_size;
  static_assert((HeadDim % 64) == 0 && k_pairs_per_lane >= 1);

  const int warp_global = int(blockIdx.x) * (k_threads / k_warp_size) + (int(threadIdx.x) >> 5);
  const int lane = int(threadIdx.x) & 31;
  const int total_heads = rows * heads;
  if (warp_global >= 2 * total_heads) return;

  const bool is_k = warp_global >= total_heads;
  const int pair_idx = is_k ? (warp_global - total_heads) : warp_global;
  const int row = pair_idx / heads;
  const int head = pair_idx - row * heads;

  __nv_bfloat16* vec =
      (is_k ? (k + std::size_t(row) * k_row_stride) : (q + std::size_t(row) * q_row_stride)) + head * HeadDim;
  const __nv_bfloat16* w = is_k ? k_norm_w : q_norm_w;
  const float2* rope_row = rope + std::size_t(row) * (HeadDim / 2);

  float x0[k_pairs_per_lane];
  float x1[k_pairs_per_lane];
  float sum_sq = 0.0f;

#pragma unroll
  for (int i = 0; i < k_pairs_per_lane; ++i) {
    const int p = lane + i * k_warp_size;
    const float v0 = to_f32(vec[2 * p]);
    const float v1 = to_f32(vec[2 * p + 1]);
    x0[i] = v0;
    x1[i] = v1;
    sum_sq += v0 * v0 + v1 * v1;
  }

#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, mask);
  }
  const float inv_rms = rsqrtf(sum_sq * (1.0f / float(HeadDim)) + eps);

#pragma unroll
  for (int i = 0; i < k_pairs_per_lane; ++i) {
    const int p = lane + i * k_warp_size;
    const float n0 = to_f32(from_f32<__nv_bfloat16>(x0[i] * inv_rms * to_f32(w[2 * p])));
    const float n1 = to_f32(from_f32<__nv_bfloat16>(x1[i] * inv_rms * to_f32(w[2 * p + 1])));
    const float2 cs = rope_row[p];
    const float r0 = cs.x * n0 - cs.y * n1;
    const float r1 = cs.y * n0 + cs.x * n1;
    vec[2 * p] = from_f32<__nv_bfloat16>(r0);
    vec[2 * p + 1] = from_f32<__nv_bfloat16>(r1);
  }
}

__global__ void add_row_f32_to_bf16_vec8_kernel(uint4* __restrict__ x, const float4* __restrict__ bias,
                                                std::size_t total_vecs, int col_vecs) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_vecs) return;
  const int cv = int(idx % std::size_t(col_vecs));
  float v[8];
  kernels::unpack_bf16x8(x[idx], v);
  const float4 b0 = __ldg(&bias[2 * cv]);
  const float4 b1 = __ldg(&bias[2 * cv + 1]);
  v[0] += b0.x;
  v[1] += b0.y;
  v[2] += b0.z;
  v[3] += b0.w;
  v[4] += b1.x;
  v[5] += b1.y;
  v[6] += b1.z;
  v[7] += b1.w;
  x[idx] = kernels::pack_bf16x8(v);
}

__global__ void add_row_f32_to_bf16_scalar_kernel(__nv_bfloat16* __restrict__ x, const float* __restrict__ bias,
                                                  std::size_t total, int cols) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int c = int(idx % std::size_t(cols));
  x[idx] = from_f32<__nv_bfloat16>(to_f32(x[idx]) + bias[c]);
}

__global__ void patchify_2d_kernel(const __nv_bfloat16* __restrict__ lat_hwc, __nv_bfloat16* __restrict__ tokens, int h,
                                   int w, int c, int ph, int pw) {
  const int gh = h / ph;
  const int gw = w / pw;
  const int tok_dim = ph * pw * c;
  const std::size_t total = std::size_t(gh) * gw * tok_dim;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int ch = int(idx % std::size_t(c));
  std::size_t rem = idx / std::size_t(c);
  const int px = int(rem % std::size_t(pw));
  rem /= std::size_t(pw);
  const int py = int(rem % std::size_t(ph));
  rem /= std::size_t(ph);
  const int gx = int(rem % std::size_t(gw));
  const int gy = int(rem / std::size_t(gw));

  const int y = gy * ph + py;
  const int x = gx * pw + px;
  tokens[idx] = lat_hwc[(std::size_t(y) * w + x) * c + ch];
}

__global__ void unpatchify_2d_kernel(const __nv_bfloat16* __restrict__ tokens, __nv_bfloat16* __restrict__ out_hwc,
                                     int h, int w, int c, int ph, int pw) {
  const int gw = w / pw;
  const int tok_dim = c * ph * pw;
  const std::size_t total = std::size_t(h) * w * c;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int ch = int(idx % std::size_t(c));
  std::size_t rem = idx / std::size_t(c);
  const int x = int(rem % std::size_t(w));
  const int y = int(rem / std::size_t(w));

  const int gy = y / ph;
  const int py = y - gy * ph;
  const int gx = x / pw;
  const int px = x - gx * pw;
  const std::size_t tok_idx = std::size_t(gy) * gw + gx;
  const int local_off = (ch * ph + py) * pw + px;
  out_hwc[idx] = tokens[tok_idx * tok_dim + local_off];
}

__global__ void unpatchify_2d_flow_step_kernel(const __nv_bfloat16* __restrict__ pred_tokens,
                                               const float* __restrict__ lq_hwc, float timestep, float inv_vae_scale,
                                               __nv_bfloat16* __restrict__ out_hwc, int h, int w, int c, int ph,
                                               int pw) {
  const int gw = w / pw;
  const int tok_dim = c * ph * pw;
  const std::size_t total = std::size_t(h) * w * c;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int ch = int(idx % std::size_t(c));
  std::size_t rem = idx / std::size_t(c);
  const int x = int(rem % std::size_t(w));
  const int y = int(rem / std::size_t(w));

  const int gy = y / ph;
  const int py = y - gy * ph;
  const int gx = x / pw;
  const int px = x - gx * pw;
  const std::size_t tok_idx = std::size_t(gy) * gw + gx;
  const int local_off = (ch * ph + py) * pw + px;
  const float pred = to_f32(pred_tokens[tok_idx * tok_dim + local_off]);
  const float corrected = lq_hwc[idx] - timestep * pred;
  out_hwc[idx] = from_f32<__nv_bfloat16>(corrected * inv_vae_scale);
}

__device__ __forceinline__ float cubic_conv1(float x) {
  constexpr float k_a = -0.75f;
  return ((k_a + 2.0f) * x - (k_a + 3.0f)) * x * x + 1.0f;
}

__device__ __forceinline__ float cubic_conv2(float x) {
  constexpr float k_a = -0.75f;
  return ((k_a * x - 5.0f * k_a) * x + 8.0f * k_a) * x - 4.0f * k_a;
}

__device__ __forceinline__ void cubic_weights(float t, float w[4]) {
  w[0] = cubic_conv2(t + 1.0f);
  w[1] = cubic_conv1(t);
  w[2] = cubic_conv1(1.0f - t);
  w[3] = cubic_conv2(2.0f - t);
}

__global__ void bicubic_resize_rgb_f32_kernel(const float* __restrict__ src, float* __restrict__ dst, int src_h,
                                              int src_w, int dst_h, int dst_w, bool clamp_unit) {
  const std::size_t total = std::size_t(dst_h) * dst_w;
  const std::size_t pix = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (pix >= total) return;

  const int oy = int(pix / std::size_t(dst_w));
  const int ox = int(pix - std::size_t(oy) * dst_w);

  const float scale_y = float(src_h) / float(dst_h);
  const float scale_x = float(src_w) / float(dst_w);
  const float ry = (float(oy) + 0.5f) * scale_y - 0.5f;
  const float rx = (float(ox) + 0.5f) * scale_x - 0.5f;
  const int by = int(floorf(ry));
  const int bx = int(floorf(rx));
  const float ty = ry - float(by);
  const float tx = rx - float(bx);

  float wy[4];
  float wx[4];
  cubic_weights(ty, wy);
  cubic_weights(tx, wx);

  float acc[3] = {0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int iy = min(max(by + j - 1, 0), src_h - 1);
    float row_acc[3] = {0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int ix = min(max(bx + i - 1, 0), src_w - 1);
      const std::size_t off = (std::size_t(iy) * src_w + ix) * 3;
      const float w_ij = wx[i];
      row_acc[0] += w_ij * src[off + 0];
      row_acc[1] += w_ij * src[off + 1];
      row_acc[2] += w_ij * src[off + 2];
    }
    acc[0] += wy[j] * row_acc[0];
    acc[1] += wy[j] * row_acc[1];
    acc[2] += wy[j] * row_acc[2];
  }

  const std::size_t dst_off = pix * 3;
  if (clamp_unit) {
    dst[dst_off + 0] = fminf(fmaxf(acc[0], 0.0f), 1.0f);
    dst[dst_off + 1] = fminf(fmaxf(acc[1], 0.0f), 1.0f);
    dst[dst_off + 2] = fminf(fmaxf(acc[2], 0.0f), 1.0f);
  } else {
    dst[dst_off + 0] = acc[0];
    dst[dst_off + 1] = acc[1];
    dst[dst_off + 2] = acc[2];
  }
}

__global__ void affine_f32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, float scale,
                                          float bias, std::size_t count) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < count) dst[idx] = from_f32<__nv_bfloat16>(src[idx] * scale + bias);
}

}

void build_rope_3d_host(int t_dim, int h_dim, int w_dim, const int rope_axes[3], const float rope_scale[3],
                        std::vector<float2>& out) {
  H3_CHECK(t_dim > 0 && h_dim > 0 && w_dim > 0, "build_rope_3d_host: invalid grid dims");
  H3_CHECK(rope_axes[0] >= 0 && rope_axes[1] >= 0 && rope_axes[2] >= 0 && ((rope_axes[0] & 1) == 0) &&
               ((rope_axes[1] & 1) == 0) && ((rope_axes[2] & 1) == 0),
           "build_rope_3d_host: axes dims must be non-negative even integers");
  const int p0 = rope_axes[0] / 2;
  const int p1 = rope_axes[1] / 2;
  const int p2 = rope_axes[2] / 2;
  const int half_d = p0 + p1 + p2;
  H3_CHECK(half_d > 0, "build_rope_3d_host: empty rope axes");

  auto make_freqs = [](int pairs) {
    std::vector<float> f(static_cast<std::size_t>(pairs));
    const double log_base = std::log(10000.0);
    for (int i = 0; i < pairs; ++i) {
      f[static_cast<std::size_t>(i)] = static_cast<float>(std::exp(-log_base * double(i) / double(pairs)));
    }
    return f;
  };
  const std::vector<float> f0 = make_freqs(p0);
  const std::vector<float> f1 = make_freqs(p1);
  const std::vector<float> f2 = make_freqs(p2);

  const std::size_t rows = std::size_t(t_dim) * h_dim * w_dim;
  out.resize(rows * std::size_t(half_d));
  for (int t = 0; t < t_dim; ++t) {
    const float tf = float(t) / rope_scale[0];
    for (int y = 0; y < h_dim; ++y) {
      const float yf = float(y) / rope_scale[1];
      for (int x = 0; x < w_dim; ++x) {
        const float xf = float(x) / rope_scale[2];
        const std::size_t row = (std::size_t(t) * h_dim + y) * w_dim + x;
        float2* dst = out.data() + row * std::size_t(half_d);
        int off = 0;
        for (int i = 0; i < p0; ++i, ++off) {
          const float a = tf * f0[static_cast<std::size_t>(i)];
          dst[off] = {std::cos(a), std::sin(a)};
        }
        for (int i = 0; i < p1; ++i, ++off) {
          const float a = yf * f1[static_cast<std::size_t>(i)];
          dst[off] = {std::cos(a), std::sin(a)};
        }
        for (int i = 0; i < p2; ++i, ++off) {
          const float a = xf * f2[static_cast<std::size_t>(i)];
          dst[off] = {std::cos(a), std::sin(a)};
        }
      }
    }
  }
}

void qk_rmsnorm_interleaved_rope_3d(__nv_bfloat16* q, __nv_bfloat16* k, int q_row_stride, int k_row_stride,
                                    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w, const float2* rope,
                                    int rows, int heads, int head_dim, cudaStream_t stream) {
  H3_CHECK(q && k && q_norm_w && k_norm_w && rope, "qk_rmsnorm_interleaved_rope_3d: null pointer");
  H3_CHECK(rows > 0 && heads > 0 && (head_dim == 64 || head_dim == 128),
           "qk_rmsnorm_interleaved_rope_3d: head_dim must be 64 or 128");
  H3_CHECK(q_row_stride >= heads * head_dim && k_row_stride >= heads * head_dim,
           "qk_rmsnorm_interleaved_rope_3d: row stride smaller than heads * head_dim");
  const float eps = std::numeric_limits<float>::epsilon();
  constexpr int k_warps_per_block = k_threads / k_warp_size;
  const std::size_t total_warps = std::size_t(2) * rows * heads;
  const unsigned grid = blocks_for(total_warps, k_warps_per_block);
  if (head_dim == 128) {
    qk_rmsnorm_interleaved_rope_3d_kernel<128>
        <<<grid, k_threads, 0, stream>>>(q, k, q_row_stride, k_row_stride, q_norm_w, k_norm_w, rope, rows, heads, eps);
  } else {
    qk_rmsnorm_interleaved_rope_3d_kernel<64>
        <<<grid, k_threads, 0, stream>>>(q, k, q_row_stride, k_row_stride, q_norm_w, k_norm_w, rope, rows, heads, eps);
  }
  CUDA_CHECK(cudaGetLastError());
}

void add_row_f32_to_bf16(__nv_bfloat16* x, const float* row_bias, int rows, int cols, cudaStream_t stream) {
  H3_CHECK(x && row_bias && rows > 0 && cols > 0, "add_row_f32_to_bf16: invalid args");
  if ((cols % 8) == 0 && kernels::is_aligned16(x) && kernels::is_aligned16(row_bias)) {
    const int col_vecs = cols / 8;
    const std::size_t total_vecs = std::size_t(rows) * col_vecs;
    add_row_f32_to_bf16_vec8_kernel<<<blocks_for(total_vecs, k_threads), k_threads, 0, stream>>>(
        reinterpret_cast<uint4*>(x), reinterpret_cast<const float4*>(row_bias), total_vecs, col_vecs);
  } else {
    const std::size_t total = std::size_t(rows) * cols;
    add_row_f32_to_bf16_scalar_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(x, row_bias,
                                                                                                       total, cols);
  }
  CUDA_CHECK(cudaGetLastError());
}

void patchify_2d_hwc_to_tokens(const __nv_bfloat16* lat_hwc, __nv_bfloat16* tokens, int h, int w, int c, int ph, int pw,
                               cudaStream_t stream) {
  H3_CHECK(lat_hwc && tokens && h > 0 && w > 0 && c > 0 && ph > 0 && pw > 0, "patchify_2d: invalid args");
  H3_CHECK((h % ph) == 0 && (w % pw) == 0, "patchify_2d: h/w must be divisible by ph/pw");
  const std::size_t total = std::size_t(h) * w * c;
  H3_CHECK(!overlaps(tokens, total * sizeof(__nv_bfloat16), lat_hwc, total * sizeof(__nv_bfloat16)),
           "patchify_2d: buffers overlap");
  patchify_2d_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(lat_hwc, tokens, h, w, c, ph, pw);
  CUDA_CHECK(cudaGetLastError());
}

void unpatchify_2d_tokens_to_hwc(const __nv_bfloat16* tokens, __nv_bfloat16* out_hwc, int h, int w, int c, int ph,
                                 int pw, cudaStream_t stream) {
  H3_CHECK(tokens && out_hwc && h > 0 && w > 0 && c > 0 && ph > 0 && pw > 0, "unpatchify_2d: invalid args");
  H3_CHECK((h % ph) == 0 && (w % pw) == 0, "unpatchify_2d: h/w must be divisible by ph/pw");
  const std::size_t total = std::size_t(h) * w * c;
  H3_CHECK(!overlaps(out_hwc, total * sizeof(__nv_bfloat16), tokens, total * sizeof(__nv_bfloat16)),
           "unpatchify_2d: buffers overlap");
  unpatchify_2d_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(tokens, out_hwc, h, w, c, ph,
                                                                                        pw);
  CUDA_CHECK(cudaGetLastError());
}

void unpatchify_2d_flow_step(const __nv_bfloat16* pred_tokens, const float* lq_hwc, float timestep, float inv_vae_scale,
                             __nv_bfloat16* out_hwc, int h, int w, int c, int ph, int pw, cudaStream_t stream) {
  H3_CHECK(pred_tokens && lq_hwc && out_hwc && h > 0 && w > 0 && c > 0 && ph > 0 && pw > 0,
           "unpatchify_2d_flow_step: invalid args");
  H3_CHECK((h % ph) == 0 && (w % pw) == 0, "unpatchify_2d_flow_step: h/w must be divisible by ph/pw");
  const std::size_t total = std::size_t(h) * w * c;
  unpatchify_2d_flow_step_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
      pred_tokens, lq_hwc, timestep, inv_vae_scale, out_hwc, h, w, c, ph, pw);
  CUDA_CHECK(cudaGetLastError());
}

void bicubic_resize_rgb_f32(const float* src_hwc, float* dst_hwc, int src_h, int src_w, int dst_h, int dst_w,
                            bool clamp_unit, cudaStream_t stream) {
  H3_CHECK(src_hwc && dst_hwc && src_h > 0 && src_w > 0 && dst_h > 0 && dst_w > 0,
           "bicubic_resize_rgb_f32: invalid args");
  const std::size_t in_bytes = std::size_t(src_h) * src_w * 3 * sizeof(float);
  const std::size_t out_bytes = std::size_t(dst_h) * dst_w * 3 * sizeof(float);
  H3_CHECK(!overlaps(dst_hwc, out_bytes, src_hwc, in_bytes), "bicubic_resize_rgb_f32: buffers overlap");
  const std::size_t pixels = std::size_t(dst_h) * dst_w;
  bicubic_resize_rgb_f32_kernel<<<blocks_for(pixels, k_threads), k_threads, 0, stream>>>(
      src_hwc, dst_hwc, src_h, src_w, dst_h, dst_w, clamp_unit);
  CUDA_CHECK(cudaGetLastError());
}

void affine_f32_to_bf16(const float* src, __nv_bfloat16* dst, float scale, float bias, std::size_t count,
                        cudaStream_t stream) {
  if (count == 0) return;
  H3_CHECK(src && dst, "affine_f32_to_bf16: null pointer");
  affine_f32_to_bf16_kernel<<<blocks_for(count, k_threads), k_threads, 0, stream>>>(src, dst, scale, bias,
                                                                                             count);
  CUDA_CHECK(cudaGetLastError());
}

}
