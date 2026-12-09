#include "models/kandinsky_sr/kernels/flux_vae_ops.h"

#include "core/cast.cuh"
#include "core/check.h"
#include "core/math.h"
#include "kernels/common/launch.cuh"
#include "kernels/common/reduce.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace h3::models::kandinsky_sr::flux_ops {
namespace {

constexpr int k_threads = 256;
constexpr int k_max_gn_tiles = 256;

int gn_tile_count(int hw) noexcept { return std::max(1, std::min(k_max_gn_tiles, (hw + k_threads - 1) / k_threads)); }

__global__ void gn_partial_sums_kernel(const __nv_bfloat16* __restrict__ x, float2* __restrict__ partials, int hw,
                                       int channels, int c_per_g, int tiles) {
  const int tile = int(blockIdx.x);
  const int group = int(blockIdx.y);
  const int c0 = group * c_per_g;

  const int chunk = (hw + tiles - 1) / tiles;
  const int row_begin = tile * chunk;
  const int row_end = min(hw, row_begin + chunk);

  float sum = 0.0f;
  float sum_sq = 0.0f;
  for (int r = row_begin + int(threadIdx.x); r < row_end; r += k_threads) {
    const __nv_bfloat16* row_ptr = x + std::size_t(r) * channels + c0;
    for (int i = 0; i < c_per_g; ++i) {
      const float v = to_f32(row_ptr[i]);
      sum += v;
      sum_sq += v * v;
    }
  }

  __shared__ float s_sum[k_threads / 32];
  __shared__ float s_sq[k_threads / 32];
  sum = kernels::block_reduce_sum<k_threads>(sum, s_sum);
  sum_sq = kernels::block_reduce_sum<k_threads>(sum_sq, s_sq);
  if (threadIdx.x == 0) {
    partials[std::size_t(group) * tiles + tile] = {sum, sum_sq};
  }
}

__global__ void gn_finalize_stats_kernel(const float2* __restrict__ partials, float2* __restrict__ stats, int hw,
                                         int c_per_g, int tiles, float eps) {
  const int group = int(blockIdx.x);
  const float2* src = partials + std::size_t(group) * tiles;
  float sum = 0.0f;
  float sum_sq = 0.0f;
  for (int t = int(threadIdx.x); t < tiles; t += k_threads) {
    const float2 p = src[t];
    sum += p.x;
    sum_sq += p.y;
  }
  __shared__ float s_sum[k_threads / 32];
  __shared__ float s_sq[k_threads / 32];
  sum = kernels::block_reduce_sum<k_threads>(sum, s_sum);
  sum_sq = kernels::block_reduce_sum<k_threads>(sum_sq, s_sq);
  if (threadIdx.x == 0) {
    const float inv_n = 1.0f / (float(hw) * float(c_per_g));
    const float mean = sum * inv_n;
    const float var = fmaxf(sum_sq * inv_n - mean * mean, 0.0f);
    stats[group] = {mean, rsqrtf(var + eps)};
  }
}

template <bool ApplySilu>
__global__ void gn_apply_kernel(const __nv_bfloat16* __restrict__ x, const float2* __restrict__ stats,
                                const float* __restrict__ weight, const float* __restrict__ bias,
                                __nv_bfloat16* __restrict__ out, std::size_t total, int channels, int c_per_g) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int c = int(idx % std::size_t(channels));
  const int g = c / c_per_g;
  const float2 st = __ldg(&stats[g]);
  float v = (to_f32(x[idx]) - st.x) * st.y;
  if (weight != nullptr) v *= __ldg(&weight[c]);
  if (bias != nullptr) v += __ldg(&bias[c]);
  if constexpr (ApplySilu) {
    v = v / (1.0f + expf(-v));
  }
  out[idx] = from_f32<__nv_bfloat16>(v);
}

__global__ void f32_bias_res_to_bf16_kernel(const float* __restrict__ src, const float* __restrict__ bias,
                                            const __nv_bfloat16* __restrict__ residual, __nv_bfloat16* __restrict__ dst,
                                            std::size_t total, int cols) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  float v = src[idx];
  if (bias != nullptr) v += bias[idx % std::size_t(cols)];
  if (residual != nullptr) v += to_f32(residual[idx]);
  dst[idx] = from_f32<__nv_bfloat16>(v);
}

__global__ void softmax_scaled_rows_to_bf16_kernel(const float* __restrict__ scores, __nv_bfloat16* __restrict__ probs,
                                                   int rows, int cols, float scale) {
  const int row = int(blockIdx.x);
  if (row >= rows) return;
  const float* srow = scores + std::size_t(row) * cols;
  __nv_bfloat16* prow = probs + std::size_t(row) * cols;

  float local_max = -1.0e38f;
  for (int c = int(threadIdx.x); c < cols; c += k_threads) {
    local_max = fmaxf(local_max, srow[c] * scale);
  }
  __shared__ float smem[k_threads / 32];
  const float row_max = kernels::block_reduce_max<k_threads>(local_max, smem);
  __shared__ float s_max;
  if (threadIdx.x == 0) s_max = row_max;
  __syncthreads();
  const float m = s_max;

  float local_sum = 0.0f;
  for (int c = int(threadIdx.x); c < cols; c += k_threads) {
    local_sum += expf(srow[c] * scale - m);
  }
  const float row_sum = kernels::block_reduce_sum<k_threads>(local_sum, smem);
  __shared__ float s_inv;
  if (threadIdx.x == 0) s_inv = 1.0f / fmaxf(row_sum, 1.0e-38f);
  __syncthreads();
  const float inv = s_inv;

  for (int c = int(threadIdx.x); c < cols; c += k_threads) {
    prow[c] = from_f32<__nv_bfloat16>(expf(srow[c] * scale - m) * inv);
  }
}

__global__ void vae_bf16_to_unit_f32_kernel(const __nv_bfloat16* __restrict__ vae_out, float* __restrict__ unit_rgb,
                                            std::size_t count) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < count) {
    const float v = fminf(fmaxf(to_f32(vae_out[idx]), -1.0f), 1.0f);
    unit_rgb[idx] = (v + 1.0f) * 0.5f;
  }
}

__global__ void scale_bf16_to_f32_kernel(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, float scale,
                                         std::size_t count) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < count) dst[idx] = to_f32(src[idx]) * scale;
}

}

std::size_t group_norm_scratch_bytes(int hw, int groups) noexcept {
  const int tiles = gn_tile_count(hw);
  const std::size_t partial_bytes = round_up(std::size_t(groups) * tiles * sizeof(float2), std::size_t(256));
  const std::size_t stat_bytes = round_up(std::size_t(groups) * sizeof(float2), std::size_t(256));
  return partial_bytes + stat_bytes;
}

void group_norm_bf16(const __nv_bfloat16* x, const float* weight, const float* bias, __nv_bfloat16* out, void* scratch,
                     int hw, int channels, int groups, float eps, bool apply_silu, cudaStream_t stream) {
  H3_CHECK(x && out && scratch && hw > 0 && channels > 0 && groups > 0 && (channels % groups) == 0,
           "group_norm_bf16: invalid args");
  const int tiles = gn_tile_count(hw);
  const int c_per_g = channels / groups;
  const std::size_t partial_bytes = round_up(std::size_t(groups) * tiles * sizeof(float2), std::size_t(256));
  auto* partials = static_cast<float2*>(scratch);
  auto* stats = reinterpret_cast<float2*>(static_cast<std::byte*>(scratch) + partial_bytes);

  gn_partial_sums_kernel<<<dim3(unsigned(tiles), unsigned(groups)), k_threads, 0, stream>>>(x, partials, hw, channels,
                                                                                            c_per_g, tiles);
  CUDA_CHECK(cudaGetLastError());
  gn_finalize_stats_kernel<<<unsigned(groups), k_threads, 0, stream>>>(partials, stats, hw, c_per_g, tiles, eps);
  CUDA_CHECK(cudaGetLastError());
  const std::size_t total = std::size_t(hw) * channels;
  kernels::dispatch_bool(apply_silu, [&](auto silu_tag) {
    gn_apply_kernel<decltype(silu_tag)::value>
        <<<blocks_for(total, k_threads), k_threads, 0, stream>>>(x, stats, weight, bias, out, total, channels,
                                                                          c_per_g);
  });
  CUDA_CHECK(cudaGetLastError());
}

void f32_bias_res_to_bf16(const float* src, const float* bias, const __nv_bfloat16* residual, __nv_bfloat16* dst,
                          int rows, int cols, cudaStream_t stream) {
  H3_CHECK(src && dst && rows > 0 && cols > 0, "f32_bias_res_to_bf16: invalid args");
  const std::size_t total = std::size_t(rows) * cols;
  f32_bias_res_to_bf16_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(src, bias, residual, dst,
                                                                                               total, cols);
  CUDA_CHECK(cudaGetLastError());
}

void softmax_scaled_rows_to_bf16(const float* scores, __nv_bfloat16* probs, int rows, int cols, float scale,
                                 cudaStream_t stream) {
  H3_CHECK(scores && probs && rows > 0 && cols > 0, "softmax_scaled_rows_to_bf16: invalid args");
  softmax_scaled_rows_to_bf16_kernel<<<unsigned(rows), k_threads, 0, stream>>>(scores, probs, rows, cols, scale);
  CUDA_CHECK(cudaGetLastError());
}

void vae_bf16_to_unit_f32(const __nv_bfloat16* vae_out, float* unit_rgb, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  H3_CHECK(vae_out && unit_rgb, "vae_bf16_to_unit_f32: null pointer");
  vae_bf16_to_unit_f32_kernel<<<blocks_for(count, k_threads), k_threads, 0, stream>>>(vae_out, unit_rgb, count);
  CUDA_CHECK(cudaGetLastError());
}

void scale_bf16_to_f32(const __nv_bfloat16* src, float* dst, float scale, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  H3_CHECK(src && dst, "scale_bf16_to_f32: null pointer");
  scale_bf16_to_f32_kernel<<<blocks_for(count, k_threads), k_threads, 0, stream>>>(src, dst, scale, count);
  CUDA_CHECK(cudaGetLastError());
}

}
