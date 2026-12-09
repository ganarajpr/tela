#include "models/vidu_s3/kernels/upscaler.h"

#include "core/cast.cuh"
#include "core/check.h"
#include "core/math.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/launch.cuh"
#include "kernels/common/philox.cuh"
#include "kernels/common/reduce.cuh"

#include <cooperative_groups.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

namespace h3::vidu_s3::kernels {
namespace {

constexpr int k_threads = 256;
constexpr int k_gn_threads = 1024;
constexpr int k_warp = 32;
constexpr int k_gn_max_splits = 512;

using h3::kernels::FastDiv;
using h3::kernels::is_aligned16;

__global__ void __launch_bounds__(k_threads)
im2col_2d_f32_vec4_kernel(const float* __restrict__ src_cthw, float4* __restrict__ col_f4, int t_total, int t_idx,
                          int h, int w, int w4, std::uint32_t hw4, FastDiv div_w4) {
  const std::uint32_t pos4 = blockIdx.x * static_cast<std::uint32_t>(k_threads) + threadIdx.x;
  if (pos4 >= hw4) return;

  const int ci = static_cast<int>(blockIdx.y);
  const int oy = static_cast<int>(div_w4.div(pos4));
  const int ox4 = static_cast<int>(pos4 - static_cast<std::uint32_t>(oy) * static_cast<std::uint32_t>(w4));
  const int ox = ox4 << 2;

  const std::size_t hw = static_cast<std::size_t>(h) * static_cast<std::size_t>(w);
  const float* src_frame =
      src_cthw + (static_cast<std::size_t>(ci) * static_cast<std::size_t>(t_total) + static_cast<std::size_t>(t_idx)) * hw;
  const float4* src_f4 = reinterpret_cast<const float4*>(src_frame);
  const std::size_t hw4_sz = static_cast<std::size_t>(hw4);
  float4* dst = col_f4 + static_cast<std::size_t>(ci) * 9u * hw4_sz + static_cast<std::size_t>(pos4);

#pragma unroll
  for (int ky = 0; ky < 3; ++ky) {
    const int iy = oy + ky - 1;
    if (iy >= 0 && iy < h) {
      const float4 mid = __ldg(src_f4 + static_cast<std::size_t>(iy) * static_cast<std::size_t>(w4) + ox4);
      const float* row = src_frame + static_cast<std::size_t>(iy) * static_cast<std::size_t>(w);
      const float left = (ox > 0) ? __ldg(row + ox - 1) : 0.0f;
      const float right = (ox + 4 < w) ? __ldg(row + ox + 4) : 0.0f;
      dst[(ky * 3 + 0) * hw4_sz] = make_float4(left, mid.x, mid.y, mid.z);
      dst[(ky * 3 + 1) * hw4_sz] = mid;
      dst[(ky * 3 + 2) * hw4_sz] = make_float4(mid.y, mid.z, mid.w, right);
    } else {
      const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      dst[(ky * 3 + 0) * hw4_sz] = z;
      dst[(ky * 3 + 1) * hw4_sz] = z;
      dst[(ky * 3 + 2) * hw4_sz] = z;
    }
  }
}

__global__ void __launch_bounds__(k_threads)
im2col_2d_f32_kernel(const float* __restrict__ src_cthw, float* __restrict__ col, int c_in, int t_total, int t_idx,
                     int h, int w) {
  const std::size_t hw = static_cast<std::size_t>(h) * static_cast<std::size_t>(w);
  const std::size_t total = static_cast<std::size_t>(c_in) * 9u * hw;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= total) return;

  const std::size_t col_row = idx / hw;
  const std::size_t pos = idx - col_row * hw;
  const int ox = static_cast<int>(pos % static_cast<std::size_t>(w));
  const int oy = static_cast<int>(pos / static_cast<std::size_t>(w));
  const int ci = static_cast<int>(col_row / 9u);
  const int k = static_cast<int>(col_row - static_cast<std::size_t>(ci) * 9u);
  const int ky = k / 3;
  const int kx = k - ky * 3;
  const int iy = oy + ky - 1;
  const int ix = ox + kx - 1;

  float v = 0.0f;
  if (iy >= 0 && iy < h && ix >= 0 && ix < w) {
    const std::size_t src_off =
        (static_cast<std::size_t>(ci) * static_cast<std::size_t>(t_total) + static_cast<std::size_t>(t_idx)) * hw +
        static_cast<std::size_t>(iy) * static_cast<std::size_t>(w) + static_cast<std::size_t>(ix);
    v = src_cthw[src_off];
  }
  col[idx] = v;
}

__device__ __forceinline__ float fast_silu_f32(float y) {
  return __fdividef(y, 1.0f + __expf(-y));
}

__device__ __forceinline__ void block_reduce_2xf64_256(double& v0, double& v1, double* sm0, double* sm1) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  v0 = h3::kernels::warp_reduce_sum(v0);
  v1 = h3::kernels::warp_reduce_sum(v1);
  if (lane == 0) {
    sm0[warp] = v0;
    sm1[warp] = v1;
  }
  __syncthreads();
  if (warp == 0) {
    double t0 = (lane < 8) ? sm0[lane] : 0.0;
    double t1 = (lane < 8) ? sm1[lane] : 0.0;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      t0 += __shfl_xor_sync(0xFFFFFFFFu, t0, off);
      t1 += __shfl_xor_sync(0xFFFFFFFFu, t1, off);
    }
    if (lane == 0) {
      sm0[0] = t0;
      sm1[0] = t1;
    }
  }
  __syncthreads();
  v0 = sm0[0];
  v1 = sm1[0];
}

__device__ __forceinline__ void gn_accum_f4(const float4& v, float cbs, float& sf, float& sqf) {
  const float a0 = v.x + cbs;
  const float a1 = v.y + cbs;
  const float a2 = v.z + cbs;
  const float a3 = v.w + cbs;
  sf += (a0 + a1) + (a2 + a3);
  sqf = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, sqf))));
}

template <bool HasResidual, bool FastSilu>
__device__ __forceinline__ float4 gn_apply_f4(const float4& v, const float4& r, float sh, float scale, float gb) {
  float y0 = fmaf(v.x + sh, scale, gb);
  float y1 = fmaf(v.y + sh, scale, gb);
  float y2 = fmaf(v.z + sh, scale, gb);
  float y3 = fmaf(v.w + sh, scale, gb);
  if constexpr (HasResidual) {
    y0 += r.x;
    y1 += r.y;
    y2 += r.z;
    y3 += r.w;
  }
  auto act = [](float y) {
    if constexpr (FastSilu) return fast_silu_f32(y);
    else return h3::kernels::silu_f32(y);
  };
  return make_float4(act(y0), act(y1), act(y2), act(y3));
}

template <bool HasResidual>
__global__ void __launch_bounds__(k_threads, 4)
group_norm_silu_f32_coop_kernel(const float4* __restrict__ x, const float* __restrict__ conv_bias,
                                const float* __restrict__ gn_w, const float* __restrict__ gn_b,
                                const float4* __restrict__ residual, float4* __restrict__ out, int groups,
                                int c_per_group, std::size_t thw4, int wave_g, int splits, float eps) {
  cooperative_groups::grid_group grid = cooperative_groups::this_grid();
  const int s = static_cast<int>(blockIdx.x);
  const int lg = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  __shared__ double sm0[k_threads / k_warp];
  __shared__ double sm1[k_threads / k_warp];

  const std::size_t total_f4 = static_cast<std::size_t>(groups) * static_cast<std::size_t>(c_per_group) * thw4;
  const std::size_t scratch_f4 = static_cast<std::size_t>(wave_g) * static_cast<std::size_t>(splits);
  double2* scratch = reinterpret_cast<double2*>(out + (total_f4 - scratch_f4));

  const std::size_t chunk = (thw4 + static_cast<std::size_t>(splits) - 1u) / static_cast<std::size_t>(splits);
  const std::size_t i_begin = static_cast<std::size_t>(s) * chunk;
  const std::size_t i_end = (i_begin + chunk < thw4) ? (i_begin + chunk) : thw4;
  const double inv_n = 1.0 / (static_cast<double>(c_per_group) * static_cast<double>(thw4 << 2));

  for (int g_base = 0; g_base < groups; g_base += wave_g) {
    const int g = g_base + lg;
    const bool active = (g < groups);
    float ref = 0.0f;
    if (active) {
      const int c0 = g * c_per_group;
      ref = __ldg(reinterpret_cast<const float*>(x + static_cast<std::size_t>(c0) * thw4)) +
            (conv_bias ? __ldg(conv_bias + c0) : 0.0f);
      double sum = 0.0;
      double sum_sq = 0.0;
      for (int lc = 0; lc < c_per_group; ++lc) {
        const int c = c0 + lc;
        const float cbs = (conv_bias ? __ldg(conv_bias + c) : 0.0f) - ref;
        const float4* xr = x + static_cast<std::size_t>(c) * thw4;
        float sf = 0.0f;
        float sqf = 0.0f;
        std::size_t i = i_begin + static_cast<std::size_t>(tid);
        for (; i + k_threads < i_end; i += 2u * k_threads) {
          const float4 v0 = xr[i];
          const float4 v1 = xr[i + k_threads];
          gn_accum_f4(v0, cbs, sf, sqf);
          gn_accum_f4(v1, cbs, sf, sqf);
        }
        if (i < i_end) gn_accum_f4(xr[i], cbs, sf, sqf);
        sum += static_cast<double>(sf);
        sum_sq += static_cast<double>(sqf);
      }
      block_reduce_2xf64_256(sum, sum_sq, sm0, sm1);
      if (tid == 0) {
        scratch[static_cast<std::size_t>(lg) * static_cast<std::size_t>(splits) + static_cast<std::size_t>(s)] =
            make_double2(sum, sum_sq);
      }
    }

    grid.sync();

    float mean_f = 0.0f;
    float inv_std = 1.0f;
    if (active) {
      double t0 = 0.0;
      double t1 = 0.0;
      const double2* gs = scratch + static_cast<std::size_t>(lg) * static_cast<std::size_t>(splits);
      for (int k = 0; k < splits; ++k) {
        const double2 p = gs[k];
        t0 += p.x;
        t1 += p.y;
      }
      const double md = t0 * inv_n;
      const double var = fmax(t1 * inv_n - md * md, 0.0);
      mean_f = static_cast<float>(md + static_cast<double>(ref));
      inv_std = rsqrtf(static_cast<float>(var) + eps);
    }

    if (g_base + wave_g >= groups) grid.sync();

    if (active) {
      const int c0 = g * c_per_group;
      for (int lc = 0; lc < c_per_group; ++lc) {
        const int c = c0 + lc;
        const float sh = (conv_bias ? __ldg(conv_bias + c) : 0.0f) - mean_f;
        const float scale = inv_std * (gn_w ? __ldg(gn_w + c) : 1.0f);
        const float gb = gn_b ? __ldg(gn_b + c) : 0.0f;
        const float4* xr = x + static_cast<std::size_t>(c) * thw4;
        const float4* rr = HasResidual ? (residual + static_cast<std::size_t>(c) * thw4) : nullptr;
        float4* yr = out + static_cast<std::size_t>(c) * thw4;
        std::size_t i = i_begin + static_cast<std::size_t>(tid);
        for (; i + k_threads < i_end; i += 2u * k_threads) {
          const float4 v0 = __ldcs(xr + i);
          const float4 v1 = __ldcs(xr + i + k_threads);
          const float4 r0 = HasResidual ? __ldcs(rr + i) : float4{};
          const float4 r1 = HasResidual ? __ldcs(rr + i + k_threads) : float4{};
          __stcs(yr + i, gn_apply_f4<HasResidual, true>(v0, r0, sh, scale, gb));
          __stcs(yr + i + k_threads, gn_apply_f4<HasResidual, true>(v1, r1, sh, scale, gb));
        }
        if (i < i_end) {
          const float4 v0 = __ldcs(xr + i);
          const float4 r0 = HasResidual ? __ldcs(rr + i) : float4{};
          __stcs(yr + i, gn_apply_f4<HasResidual, true>(v0, r0, sh, scale, gb));
        }
      }
    }

    if (g_base + wave_g < groups) grid.sync();
  }
}

template <bool HasResidual>
int gn_coop_max_blocks_per_sm(int dev) {
  static std::array<std::atomic<int>, 64> cache{};
  if (dev >= 0 && dev < 64) {
    if (const int hit = cache[dev].load(std::memory_order_acquire)) return hit - 1;
  }
  int max_b = 0;
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_b, group_norm_silu_f32_coop_kernel<HasResidual>,
                                                           k_threads, 0));
  if (dev >= 0 && dev < 64) cache[dev].store(max_b + 1, std::memory_order_release);
  return max_b;
}

template <bool HasResidual>
__global__ void __launch_bounds__(k_gn_threads)
group_norm_silu_f32_vec4_kernel(const float4* __restrict__ x, const float* __restrict__ conv_bias,
                                const float* __restrict__ gn_w, const float* __restrict__ gn_b,
                                const float4* __restrict__ residual, float4* __restrict__ out, int c_per_group,
                                std::size_t thw4, float eps) {
  const int g = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  __shared__ double sm_sum[k_gn_threads / k_warp];
  __shared__ double sm_sq[k_gn_threads / k_warp];

  const int c0 = g * c_per_group;
  const float ref = __ldg(reinterpret_cast<const float*>(x + static_cast<std::size_t>(c0) * thw4)) +
                    (conv_bias ? __ldg(conv_bias + c0) : 0.0f);

  double sum = 0.0;
  double sum_sq = 0.0;
  for (int lc = 0; lc < c_per_group; ++lc) {
    const int c = c0 + lc;
    const float cb_shift = (conv_bias ? __ldg(conv_bias + c) : 0.0f) - ref;
    const float4* xr = x + static_cast<std::size_t>(c) * thw4;
    float s_f = 0.0f;
    float sq_f = 0.0f;
    for (std::size_t i = static_cast<std::size_t>(tid); i < thw4; i += k_gn_threads) {
      gn_accum_f4(xr[i], cb_shift, s_f, sq_f);
    }
    sum += static_cast<double>(s_f);
    sum_sq += static_cast<double>(sq_f);
  }

  const double total_sum = h3::kernels::block_reduce_sum<k_gn_threads>(sum, sm_sum);
  const double total_sq = h3::kernels::block_reduce_sum<k_gn_threads>(sum_sq, sm_sq);
  const double inv_n = 1.0 / (static_cast<double>(c_per_group) * static_cast<double>(thw4 << 2));
  const double mean_d = total_sum * inv_n;
  const double var = fmax(total_sq * inv_n - mean_d * mean_d, 0.0);
  const float mean_f = static_cast<float>(mean_d + static_cast<double>(ref));
  const float inv_std = rsqrtf(static_cast<float>(var) + eps);

  for (int lc = 0; lc < c_per_group; ++lc) {
    const int c = c0 + lc;
    const float shift = (conv_bias ? __ldg(conv_bias + c) : 0.0f) - mean_f;
    const float scale = inv_std * (gn_w ? __ldg(gn_w + c) : 1.0f);
    const float gb = gn_b ? __ldg(gn_b + c) : 0.0f;
    const float4* xr = x + static_cast<std::size_t>(c) * thw4;
    const float4* rr = HasResidual ? (residual + static_cast<std::size_t>(c) * thw4) : nullptr;
    float4* yr = out + static_cast<std::size_t>(c) * thw4;
    for (std::size_t i = static_cast<std::size_t>(tid); i < thw4; i += k_gn_threads) {
      const float4 r = HasResidual ? rr[i] : float4{};
      yr[i] = gn_apply_f4<HasResidual, false>(xr[i], r, shift, scale, gb);
    }
  }
}

template <bool HasResidual>
__global__ void __launch_bounds__(k_threads)
group_norm_silu_f32_kernel(const float* __restrict__ x, const float* __restrict__ conv_bias,
                           const float* __restrict__ gn_w, const float* __restrict__ gn_b,
                           const float* __restrict__ residual, float* __restrict__ out, int c_per_group,
                           std::size_t thw, float eps) {
  const int g = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  __shared__ double sm_sum[k_threads / k_warp];
  __shared__ double sm_sq[k_threads / k_warp];

  double sum = 0.0;
  double sum_sq = 0.0;
  const int c0 = g * c_per_group;
  for (int lc = 0; lc < c_per_group; ++lc) {
    const int c = c0 + lc;
    const float cb = conv_bias ? conv_bias[c] : 0.0f;
    const float* xr = x + static_cast<std::size_t>(c) * thw;
    for (std::size_t i = static_cast<std::size_t>(tid); i < thw; i += k_threads) {
      const double v = static_cast<double>(xr[i] + cb);
      sum += v;
      sum_sq += v * v;
    }
  }

  const double total_sum = h3::kernels::block_reduce_sum<k_threads>(sum, sm_sum);
  const double total_sq = h3::kernels::block_reduce_sum<k_threads>(sum_sq, sm_sq);
  const double inv_n = 1.0 / (static_cast<double>(c_per_group) * static_cast<double>(thw));
  const double mean = total_sum * inv_n;
  const double var = fmax(total_sq * inv_n - mean * mean, 0.0);
  const float mean_f = static_cast<float>(mean);
  const float inv_std = rsqrtf(static_cast<float>(var) + eps);

  for (int lc = 0; lc < c_per_group; ++lc) {
    const int c = c0 + lc;
    const float cb = conv_bias ? conv_bias[c] : 0.0f;
    const float scale = inv_std * (gn_w ? gn_w[c] : 1.0f);
    const float gb = gn_b ? gn_b[c] : 0.0f;
    const float* xr = x + static_cast<std::size_t>(c) * thw;
    const float* rr = HasResidual ? (residual + static_cast<std::size_t>(c) * thw) : nullptr;
    float* yr = out + static_cast<std::size_t>(c) * thw;
    for (std::size_t i = static_cast<std::size_t>(tid); i < thw; i += k_threads) {
      float y = fmaf((xr[i] + cb) - mean_f, scale, gb);
      if constexpr (HasResidual) y += rr[i];
      yr[i] = y / (1.0f + expf(-y));
    }
  }
}

__global__ void __launch_bounds__(k_threads)
pixel_shuffle_2x_f32_vec4_kernel(const float4* __restrict__ src_4chw, const float* __restrict__ bias,
                                 float4* __restrict__ dst_cthw, int t_total, int t_idx, int h_in, int w_in4,
                                 std::uint32_t hw_in4, FastDiv div_win4) {
  const std::uint32_t pos4 = blockIdx.x * static_cast<std::uint32_t>(k_threads) + threadIdx.x;
  if (pos4 >= hw_in4) return;

  const int c = static_cast<int>(blockIdx.y);
  const int iy = static_cast<int>(div_win4.div(pos4));
  const int ix4 = static_cast<int>(pos4 - static_cast<std::uint32_t>(iy) * static_cast<std::uint32_t>(w_in4));
  const std::size_t hw_in4_sz = static_cast<std::size_t>(hw_in4);
  const std::size_t w_out4 = static_cast<std::size_t>(w_in4) << 1;
  const std::size_t hw_out4 = static_cast<std::size_t>(h_in << 1) * w_out4;

  float4* dst_frame = dst_cthw +
                      (static_cast<std::size_t>(c) * static_cast<std::size_t>(t_total) + static_cast<std::size_t>(t_idx)) *
                          hw_out4;
  const int c4 = c << 2;

  {
    const float b0 = bias ? __ldg(bias + c4 + 0) : 0.0f;
    const float b1 = bias ? __ldg(bias + c4 + 1) : 0.0f;
    const float4 a0 = __ldg(src_4chw + static_cast<std::size_t>(c4 + 0) * hw_in4_sz + pos4);
    const float4 a1 = __ldg(src_4chw + static_cast<std::size_t>(c4 + 1) * hw_in4_sz + pos4);
    const std::size_t row_off = static_cast<std::size_t>(iy << 1) * w_out4 + static_cast<std::size_t>(ix4 << 1);
    dst_frame[row_off] = make_float4(a0.x + b0, a1.x + b1, a0.y + b0, a1.y + b1);
    dst_frame[row_off + 1u] = make_float4(a0.z + b0, a1.z + b1, a0.w + b0, a1.w + b1);
  }
  {
    const float b2 = bias ? __ldg(bias + c4 + 2) : 0.0f;
    const float b3 = bias ? __ldg(bias + c4 + 3) : 0.0f;
    const float4 a2 = __ldg(src_4chw + static_cast<std::size_t>(c4 + 2) * hw_in4_sz + pos4);
    const float4 a3 = __ldg(src_4chw + static_cast<std::size_t>(c4 + 3) * hw_in4_sz + pos4);
    const std::size_t row_off = static_cast<std::size_t>((iy << 1) + 1) * w_out4 + static_cast<std::size_t>(ix4 << 1);
    dst_frame[row_off] = make_float4(a2.x + b2, a3.x + b3, a2.y + b2, a3.y + b3);
    dst_frame[row_off + 1u] = make_float4(a2.z + b2, a3.z + b3, a2.w + b2, a3.w + b3);
  }
}

__global__ void __launch_bounds__(k_threads)
pixel_shuffle_2x_f32_kernel(const float* __restrict__ src_4chw, const float* __restrict__ bias,
                            float* __restrict__ dst_cthw, int c_out, int t_total, int t_idx, int h_in, int w_in) {
  const int h_out = h_in * 2;
  const int w_out = w_in * 2;
  const std::size_t hw_in = static_cast<std::size_t>(h_in) * static_cast<std::size_t>(w_in);
  const std::size_t hw_out = static_cast<std::size_t>(h_out) * static_cast<std::size_t>(w_out);
  const std::size_t total = static_cast<std::size_t>(c_out) * hw_out;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= total) return;

  const int c = static_cast<int>(idx / hw_out);
  const std::size_t pos = idx - static_cast<std::size_t>(c) * hw_out;
  const int oy = static_cast<int>(pos / static_cast<std::size_t>(w_out));
  const int ox = static_cast<int>(pos - static_cast<std::size_t>(oy) * static_cast<std::size_t>(w_out));

  const int iy = oy >> 1;
  const int ix = ox >> 1;
  const int src_c = (c << 2) + ((oy & 1) << 1) + (ox & 1);
  const float b = bias ? bias[src_c] : 0.0f;
  const float v = src_4chw[static_cast<std::size_t>(src_c) * hw_in +
                           static_cast<std::size_t>(iy) * static_cast<std::size_t>(w_in) + static_cast<std::size_t>(ix)] +
                  b;
  const std::size_t dst_off =
      (static_cast<std::size_t>(c) * static_cast<std::size_t>(t_total) + static_cast<std::size_t>(t_idx)) * hw_out + pos;
  dst_cthw[dst_off] = v;
}

__device__ __forceinline__ void bilinear_row_add_vec4(const float4& m, float ml, float mr, const float4& nb, float nbl,
                                                      float nbr, float b, float4* hr_row, std::size_t col_off) {
  const float vl = fmaf(0.75f, ml, 0.25f * nbl);
  const float v0 = fmaf(0.75f, m.x, 0.25f * nb.x);
  const float v1 = fmaf(0.75f, m.y, 0.25f * nb.y);
  const float v2 = fmaf(0.75f, m.z, 0.25f * nb.z);
  const float v3 = fmaf(0.75f, m.w, 0.25f * nb.w);
  const float vr = fmaf(0.75f, mr, 0.25f * nbr);

  const float4 cur0 = hr_row[col_off];
  const float4 cur1 = hr_row[col_off + 1u];
  hr_row[col_off] = make_float4(cur0.x + b + fmaf(0.75f, v0, 0.25f * vl),
                                cur0.y + b + fmaf(0.75f, v0, 0.25f * v1),
                                cur0.z + b + fmaf(0.75f, v1, 0.25f * v0),
                                cur0.w + b + fmaf(0.75f, v1, 0.25f * v2));
  hr_row[col_off + 1u] = make_float4(cur1.x + b + fmaf(0.75f, v2, 0.25f * v1),
                                     cur1.y + b + fmaf(0.75f, v2, 0.25f * v3),
                                     cur1.z + b + fmaf(0.75f, v3, 0.25f * v2),
                                     cur1.w + b + fmaf(0.75f, v3, 0.25f * vr));
}

__global__ void __launch_bounds__(k_threads)
bilinear_2x_add_f32_vec4_kernel(const float* __restrict__ lr_cthw, const float* __restrict__ conv_bias,
                                float4* __restrict__ hr_cthw_f4, int t, int h_lr, int w_lr, int w_lr4,
                                std::uint32_t hw_lr4, FastDiv div_wlr4) {
  const std::uint32_t pos4 = blockIdx.x * static_cast<std::uint32_t>(k_threads) + threadIdx.x;
  if (pos4 >= hw_lr4) return;

  const int ti = static_cast<int>(blockIdx.y);
  const int ch = static_cast<int>(blockIdx.z);
  const std::size_t ct = static_cast<std::size_t>(ch) * static_cast<std::size_t>(t) + static_cast<std::size_t>(ti);
  const int iy = static_cast<int>(div_wlr4.div(pos4));
  const int ix4 = static_cast<int>(pos4 - static_cast<std::uint32_t>(iy) * static_cast<std::uint32_t>(w_lr4));
  const int ix = ix4 << 2;

  const int y_prev = (iy > 0) ? (iy - 1) : 0;
  const int y_next = (iy + 1 < h_lr) ? (iy + 1) : (h_lr - 1);
  const int x_prev = (ix > 0) ? (ix - 1) : 0;
  const int x_next = (ix + 4 < w_lr) ? (ix + 4) : (w_lr - 1);

  const std::size_t hw_lr = static_cast<std::size_t>(h_lr) * static_cast<std::size_t>(w_lr);
  const float* frame = lr_cthw + ct * hw_lr;
  const float4* frame_f4 = reinterpret_cast<const float4*>(frame);
  const float4 m = __ldg(frame_f4 + static_cast<std::size_t>(iy) * static_cast<std::size_t>(w_lr4) + ix4);
  const float ml = __ldg(frame + static_cast<std::size_t>(iy) * static_cast<std::size_t>(w_lr) + x_prev);
  const float mr = __ldg(frame + static_cast<std::size_t>(iy) * static_cast<std::size_t>(w_lr) + x_next);

  const std::size_t w_hr4 = static_cast<std::size_t>(w_lr4) << 1;
  const std::size_t hw_hr4 = static_cast<std::size_t>(h_lr << 1) * w_hr4;
  float4* hr_frame = hr_cthw_f4 + ct * hw_hr4;
  const float b = conv_bias ? __ldg(conv_bias + ch) : 0.0f;

  {
    const float4 p = __ldg(frame_f4 + static_cast<std::size_t>(y_prev) * static_cast<std::size_t>(w_lr4) + ix4);
    const float pl = __ldg(frame + static_cast<std::size_t>(y_prev) * static_cast<std::size_t>(w_lr) + x_prev);
    const float pr = __ldg(frame + static_cast<std::size_t>(y_prev) * static_cast<std::size_t>(w_lr) + x_next);
    bilinear_row_add_vec4(m, ml, mr, p, pl, pr, b, hr_frame + static_cast<std::size_t>(iy << 1) * w_hr4,
                          static_cast<std::size_t>(ix4 << 1));
  }
  {
    const float4 n = __ldg(frame_f4 + static_cast<std::size_t>(y_next) * static_cast<std::size_t>(w_lr4) + ix4);
    const float nl = __ldg(frame + static_cast<std::size_t>(y_next) * static_cast<std::size_t>(w_lr) + x_prev);
    const float nr = __ldg(frame + static_cast<std::size_t>(y_next) * static_cast<std::size_t>(w_lr) + x_next);
    bilinear_row_add_vec4(m, ml, mr, n, nl, nr, b, hr_frame + static_cast<std::size_t>((iy << 1) + 1) * w_hr4,
                          static_cast<std::size_t>(ix4 << 1));
  }
}

__global__ void __launch_bounds__(k_threads)
bilinear_2x_add_f32_kernel(const float* __restrict__ lr_cthw, const float* __restrict__ conv_bias,
                           float* __restrict__ hr_cthw, int c, int t, int h_lr, int w_lr) {
  const int h_hr = h_lr * 2;
  const int w_hr = w_lr * 2;
  const std::size_t hw_lr = static_cast<std::size_t>(h_lr) * static_cast<std::size_t>(w_lr);
  const std::size_t hw_hr = static_cast<std::size_t>(h_hr) * static_cast<std::size_t>(w_hr);
  const std::size_t total = static_cast<std::size_t>(c) * static_cast<std::size_t>(t) * hw_hr;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= total) return;

  const std::size_t ct = idx / hw_hr;
  const std::size_t pos = idx - ct * hw_hr;
  const int ch = static_cast<int>(ct / static_cast<std::size_t>(t));
  const int oy = static_cast<int>(pos / static_cast<std::size_t>(w_hr));
  const int ox = static_cast<int>(pos - static_cast<std::size_t>(oy) * static_cast<std::size_t>(w_hr));

  const float sy = fminf(fmaxf((static_cast<float>(oy) + 0.5f) * 0.5f - 0.5f, 0.0f), static_cast<float>(h_lr - 1));
  const float sx = fminf(fmaxf((static_cast<float>(ox) + 0.5f) * 0.5f - 0.5f, 0.0f), static_cast<float>(w_lr - 1));
  const int y0 = static_cast<int>(floorf(sy));
  const int x0 = static_cast<int>(floorf(sx));
  const int y1 = (y0 + 1 < h_lr) ? (y0 + 1) : y0;
  const int x1 = (x0 + 1 < w_lr) ? (x0 + 1) : x0;
  const float wy = sy - static_cast<float>(y0);
  const float wx = sx - static_cast<float>(x0);

  const float* frame = lr_cthw + ct * hw_lr;
  const float v00 = frame[static_cast<std::size_t>(y0) * static_cast<std::size_t>(w_lr) + x0];
  const float v01 = frame[static_cast<std::size_t>(y0) * static_cast<std::size_t>(w_lr) + x1];
  const float v10 = frame[static_cast<std::size_t>(y1) * static_cast<std::size_t>(w_lr) + x0];
  const float v11 = frame[static_cast<std::size_t>(y1) * static_cast<std::size_t>(w_lr) + x1];
  const float top = fmaf(wy, v10 - v00, v00);
  const float bot = fmaf(wy, v11 - v01, v01);
  const float skip = fmaf(wx, bot - top, top);
  const float b = conv_bias ? conv_bias[ch] : 0.0f;
  hr_cthw[idx] = hr_cthw[idx] + b + skip;
}

__global__ void __launch_bounds__(k_threads)
copy_frames_cthw_f32_kernel(const float* __restrict__ src, int src_t_total, int src_t_begin, float* __restrict__ dst,
                            int dst_t_total, int dst_t_begin, int c, int t_copy, std::size_t hw) {
  const std::size_t p = static_cast<std::size_t>(blockIdx.x) * k_threads + threadIdx.x;
  if (p >= hw) return;
  for (int ch = static_cast<int>(blockIdx.z); ch < c; ch += static_cast<int>(gridDim.z)) {
    for (int dt = static_cast<int>(blockIdx.y); dt < t_copy; dt += static_cast<int>(gridDim.y)) {
      const std::size_t src_off = (static_cast<std::size_t>(ch) * static_cast<std::size_t>(src_t_total) +
                                   static_cast<std::size_t>(src_t_begin + dt)) *
                                      hw +
                                  p;
      const std::size_t dst_off = (static_cast<std::size_t>(ch) * static_cast<std::size_t>(dst_t_total) +
                                   static_cast<std::size_t>(dst_t_begin + dt)) *
                                      hw +
                                  p;
      dst[dst_off] = __ldg(src + src_off);
    }
  }
}

__global__ void __launch_bounds__(k_threads)
mix_noise_frame_cthw_f32_kernel(float* __restrict__ state_cthw, const float* __restrict__ noise_cthw, int c,
                                int state_t_total, int state_t_idx, int noise_t_total, int noise_t_idx,
                                std::size_t hw, float alpha, float beta) {
  const std::size_t p = static_cast<std::size_t>(blockIdx.x) * k_threads + threadIdx.x;
  if (p >= hw) return;
  for (int ch = static_cast<int>(blockIdx.y); ch < c; ch += static_cast<int>(gridDim.y)) {
    const std::size_t s_off = (static_cast<std::size_t>(ch) * static_cast<std::size_t>(state_t_total) +
                               static_cast<std::size_t>(state_t_idx)) *
                                  hw +
                              p;
    const std::size_t n_off = (static_cast<std::size_t>(ch) * static_cast<std::size_t>(noise_t_total) +
                               static_cast<std::size_t>(noise_t_idx)) *
                                  hw +
                              p;
    state_cthw[s_off] = fmaf(alpha, state_cthw[s_off], beta * __ldg(noise_cthw + n_off));
  }
}

__global__ void __launch_bounds__(k_threads)
euler_sub_cthw_f32_kernel(float* __restrict__ state_cthw, const float* __restrict__ vel_cthw, int c, int t_total,
                          int t_begin, std::size_t hw, float dt) {
  const std::size_t p = static_cast<std::size_t>(blockIdx.x) * k_threads + threadIdx.x;
  if (p >= hw) return;
  const int t_count = t_total - t_begin;
  for (int ch = static_cast<int>(blockIdx.z); ch < c; ch += static_cast<int>(gridDim.z)) {
    for (int dt_i = static_cast<int>(blockIdx.y); dt_i < t_count; dt_i += static_cast<int>(gridDim.y)) {
      const std::size_t off = (static_cast<std::size_t>(ch) * static_cast<std::size_t>(t_total) +
                               static_cast<std::size_t>(t_begin + dt_i)) *
                                  hw +
                              p;
      state_cthw[off] -= dt * __ldg(vel_cthw + off);
    }
  }
}

__global__ void __launch_bounds__(k_threads)
cthw_f32_to_thwc_bf16_tiled_kernel(const float* __restrict__ src_cthw, __nv_bfloat16* __restrict__ dst_thwc, int c,
                                   std::size_t thw) {
  __shared__ float sm[32][33];
  const int tx = static_cast<int>(threadIdx.x);
  const int ty = static_cast<int>(threadIdx.y);
  const std::size_t t0 = static_cast<std::size_t>(blockIdx.x) * 32u;
  const int c0 = static_cast<int>(blockIdx.y) * 32;

  const std::size_t src_t = t0 + static_cast<std::size_t>(tx);
  if (src_t < thw) {
#pragma unroll
    for (int r = 0; r < 32; r += 8) {
      const int ch = c0 + ty + r;
      if (ch < c) sm[ty + r][tx] = __ldg(src_cthw + static_cast<std::size_t>(ch) * thw + src_t);
    }
  }
  __syncthreads();

  const int dst_c = c0 + tx;
  if (dst_c < c) {
#pragma unroll
    for (int r = 0; r < 32; r += 8) {
      const std::size_t tok = t0 + static_cast<std::size_t>(ty + r);
      if (tok < thw) dst_thwc[tok * static_cast<std::size_t>(c) + dst_c] = __float2bfloat16_rn(sm[tx][ty + r]);
    }
  }
}

__global__ void __launch_bounds__(k_threads)
thwc_bf16_to_cthw_f32_tiled_kernel(const __nv_bfloat16* __restrict__ src_thwc, float* __restrict__ dst_cthw, int c,
                                   std::size_t thw) {
  __shared__ float sm[32][33];
  const int tx = static_cast<int>(threadIdx.x);
  const int ty = static_cast<int>(threadIdx.y);
  const std::size_t t0 = static_cast<std::size_t>(blockIdx.x) * 32u;
  const int c0 = static_cast<int>(blockIdx.y) * 32;

  const int src_c = c0 + tx;
  if (src_c < c) {
#pragma unroll
    for (int r = 0; r < 32; r += 8) {
      const std::size_t tok = t0 + static_cast<std::size_t>(ty + r);
      if (tok < thw) sm[ty + r][tx] = __bfloat162float(__ldg(src_thwc + tok * static_cast<std::size_t>(c) + src_c));
    }
  }
  __syncthreads();

  const std::size_t dst_t = t0 + static_cast<std::size_t>(tx);
  if (dst_t < thw) {
#pragma unroll
    for (int r = 0; r < 32; r += 8) {
      const int ch = c0 + ty + r;
      if (ch < c) dst_cthw[static_cast<std::size_t>(ch) * thw + dst_t] = sm[tx][ty + r];
    }
  }
}

__global__ void __launch_bounds__(k_threads)
fill_refiner_selector_kernel(std::int32_t* __restrict__ selector, int total_tokens, int prefix_tokens) {
  const int idx = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
  if (idx >= total_tokens) return;
  selector[idx] = (idx < prefix_tokens) ? 0 : 1;
}

unsigned checked_grid(std::size_t total, const char* fn) {
  const std::size_t blocks = h3::div_up(total, static_cast<std::size_t>(k_threads));
  H3_CHECK(blocks <= std::numeric_limits<unsigned>::max(), std::string(fn) + ": grid exceeds UINT_MAX");
  return static_cast<unsigned>(blocks);
}

dim3 transpose_grid(int c, std::size_t thw, const char* fn) {
  const std::size_t gx = h3::div_up(thw, std::size_t{32});
  const std::size_t gy = h3::div_up(static_cast<std::size_t>(c), std::size_t{32});
  H3_CHECK(gx <= std::numeric_limits<unsigned>::max() && gy <= 65535u, std::string(fn) + ": grid overflow");
  return dim3(static_cast<unsigned>(gx), static_cast<unsigned>(gy));
}

}  // namespace

void im2col_2d_f32(const float* src_cthw, float* col, int c_in, int t_total, int t_idx, int h, int w,
                   cudaStream_t stream) {
  H3_CHECK(c_in > 0 && t_total > 0 && t_idx >= 0 && t_idx < t_total && h > 0 && w > 0,
             "im2col_2d_f32: invalid dims");
  H3_CHECK(src_cthw != nullptr && col != nullptr, "im2col_2d_f32: null pointer");
  const std::size_t hw = static_cast<std::size_t>(h) * static_cast<std::size_t>(w);
  const std::size_t src_bytes = static_cast<std::size_t>(c_in) * static_cast<std::size_t>(t_total) * hw * sizeof(float);
  const std::size_t col_bytes = static_cast<std::size_t>(c_in) * 9u * hw * sizeof(float);
  H3_CHECK(!h3::overlaps(src_cthw, src_bytes, col, col_bytes), "im2col_2d_f32: overlapping buffers");

  const std::size_t hw4_sz = static_cast<std::size_t>(h) * static_cast<std::size_t>(w >> 2);
  if ((w & 3) == 0 && c_in <= 65535 && hw4_sz < (std::size_t{1} << 31) && is_aligned16(src_cthw) &&
      is_aligned16(col)) {
    const int w4 = w >> 2;
    const dim3 grid(checked_grid(hw4_sz, "im2col_2d_f32"), static_cast<unsigned>(c_in));
    im2col_2d_f32_vec4_kernel<<<grid, k_threads, 0, stream>>>(
        src_cthw, reinterpret_cast<float4*>(col), t_total, t_idx, h, w, w4, static_cast<std::uint32_t>(hw4_sz),
        FastDiv::make(static_cast<std::uint32_t>(w4)));
    CUDA_CHECK(cudaGetLastError());
    return;
  }

  const std::size_t total = static_cast<std::size_t>(c_in) * 9u * hw;
  im2col_2d_f32_kernel<<<checked_grid(total, "im2col_2d_f32"), k_threads, 0, stream>>>(
      src_cthw, col, c_in, t_total, t_idx, h, w);
  CUDA_CHECK(cudaGetLastError());
}

void group_norm_silu_f32(const float* x, const float* conv_bias, const float* gn_w, const float* gn_b,
                         const float* residual, float* out, int c, int t, int h, int w, int groups, float eps,
                         cudaStream_t stream) {
  H3_CHECK(c > 0 && t > 0 && h > 0 && w > 0 && groups > 0 && (c % groups == 0),
             "group_norm_silu_f32: invalid dims");
  H3_CHECK(x != nullptr && out != nullptr, "group_norm_silu_f32: null pointer");
  const std::size_t total_bytes = static_cast<std::size_t>(c) * static_cast<std::size_t>(t) *
                                  static_cast<std::size_t>(h) * static_cast<std::size_t>(w) * sizeof(float);
  H3_CHECK(!h3::overlaps(x, total_bytes, out, total_bytes) &&
                 (residual == nullptr || !h3::overlaps(residual, total_bytes, out, total_bytes)),
             "group_norm_silu_f32: out must not overlap x or residual");
  const int c_per_group = c / groups;
  const std::size_t thw = static_cast<std::size_t>(t) * static_cast<std::size_t>(h) * static_cast<std::size_t>(w);
  const bool fast_vec4 = ((thw & 3u) == 0u) && is_aligned16(x) && is_aligned16(out) &&
                         (residual == nullptr || is_aligned16(residual));
  if (fast_vec4 && groups <= 65535) {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    if (h3::kernels::device_attr<cudaDevAttrCooperativeLaunch>(dev) != 0) {
      const std::size_t thw4 = thw >> 2;
      const int sm_count = h3::kernels::device_sm_count(dev);
      const std::size_t l2_bytes = static_cast<std::size_t>(h3::kernels::device_attr<cudaDevAttrL2CacheSize>(dev));
      const std::size_t group_bytes = static_cast<std::size_t>(c_per_group) * thw * sizeof(float);
      const int max_wave_l2 =
          (l2_bytes > 0u && group_bytes > 0u) ? std::max(1, static_cast<int>((l2_bytes / 2u) / group_bytes)) : groups;
      const int raw_waves = h3::div_up(groups, std::min(groups, max_wave_l2));
      const int waves = (raw_waves > 4) ? 1 : raw_waves;
      const int wave_g = h3::div_up(groups, waves);
      const int last_wave_g = groups - (waves - 1) * wave_g;

      bool launched = false;
      h3::kernels::dispatch_bool(residual != nullptr, [&](auto has_res) {
        constexpr bool k_res = decltype(has_res)::value;
        const int max_coop_blocks = sm_count * gn_coop_max_blocks_per_sm<k_res>(dev);
        const int max_splits_coop = (wave_g > 0) ? (max_coop_blocks / wave_g) : 0;
        const int blocks_per_sm = (raw_waves > 4) ? 4 : 2;
        const int target_splits = std::min(k_gn_max_splits, std::max(1, (sm_count * blocks_per_sm) / wave_g));
        const int max_splits_thw = static_cast<int>(
            std::min<std::size_t>(thw4 / static_cast<std::size_t>(k_threads), static_cast<std::size_t>(k_gn_max_splits)));
        const int splits = std::min({target_splits, max_splits_coop, max_splits_thw});
        const std::size_t scratch_f4 = static_cast<std::size_t>(wave_g) * static_cast<std::size_t>(splits);
        const std::size_t last_wave_f4 =
            static_cast<std::size_t>(last_wave_g) * static_cast<std::size_t>(c_per_group) * thw4;
        if (splits >= 2 && wave_g * splits <= max_coop_blocks && scratch_f4 <= last_wave_f4) {
          const auto* x4 = reinterpret_cast<const float4*>(x);
          const auto* r4 = reinterpret_cast<const float4*>(residual);
          auto* o4 = reinterpret_cast<float4*>(out);
          int g_arg = groups;
          int cpg_arg = c_per_group;
          std::size_t thw4_arg = thw4;
          int wg_arg = wave_g;
          int sp_arg = splits;
          float eps_arg = eps;
          void* kargs[] = {&x4, &conv_bias, &gn_w, &gn_b, &r4, &o4, &g_arg, &cpg_arg, &thw4_arg, &wg_arg, &sp_arg,
                           &eps_arg};
          const dim3 grid(static_cast<unsigned>(splits), static_cast<unsigned>(wave_g));
          const dim3 block(static_cast<unsigned>(k_threads));
          CUDA_CHECK(cudaLaunchCooperativeKernel(
              reinterpret_cast<const void*>(group_norm_silu_f32_coop_kernel<k_res>), grid, block, kargs, 0, stream));
          launched = true;
        }
      });
      if (launched) return;
    }
  }
  h3::kernels::dispatch_bool(residual != nullptr, [&](auto has_res) {
    if (fast_vec4) {
      group_norm_silu_f32_vec4_kernel<decltype(has_res)::value>
          <<<static_cast<unsigned>(groups), k_gn_threads, 0, stream>>>(
              reinterpret_cast<const float4*>(x), conv_bias, gn_w, gn_b, reinterpret_cast<const float4*>(residual),
              reinterpret_cast<float4*>(out), c_per_group, thw >> 2, eps);
    } else {
      group_norm_silu_f32_kernel<decltype(has_res)::value><<<static_cast<unsigned>(groups), k_threads, 0, stream>>>(
          x, conv_bias, gn_w, gn_b, residual, out, c_per_group, thw, eps);
    }
  });
  CUDA_CHECK(cudaGetLastError());
}

void pixel_shuffle_2x_f32(const float* src_4chw, const float* bias, float* dst_cthw, int c_out, int t_total,
                          int t_idx, int h_in, int w_in, cudaStream_t stream) {
  H3_CHECK(c_out > 0 && t_total > 0 && t_idx >= 0 && t_idx < t_total && h_in > 0 && w_in > 0,
             "pixel_shuffle_2x_f32: invalid dims");
  H3_CHECK(src_4chw != nullptr && dst_cthw != nullptr, "pixel_shuffle_2x_f32: null pointer");
  const std::size_t hw_in = static_cast<std::size_t>(h_in) * static_cast<std::size_t>(w_in);
  const std::size_t src_bytes = 4u * static_cast<std::size_t>(c_out) * hw_in * sizeof(float);
  const std::size_t dst_bytes =
      static_cast<std::size_t>(c_out) * static_cast<std::size_t>(t_total) * (4u * hw_in) * sizeof(float);
  H3_CHECK(!h3::overlaps(src_4chw, src_bytes, dst_cthw, dst_bytes) &&
                 (bias == nullptr || !h3::overlaps(bias, 4u * static_cast<std::size_t>(c_out) * sizeof(float),
                                                   dst_cthw, dst_bytes)),
             "pixel_shuffle_2x_f32: overlapping buffers");

  const std::size_t hw_in4 = static_cast<std::size_t>(h_in) * static_cast<std::size_t>(w_in >> 2);
  if ((w_in & 3) == 0 && c_out <= 65535 && hw_in4 < (std::size_t{1} << 31) && is_aligned16(src_4chw) &&
      is_aligned16(dst_cthw)) {
    const int w_in4 = w_in >> 2;
    const dim3 grid(checked_grid(hw_in4, "pixel_shuffle_2x_f32"), static_cast<unsigned>(c_out));
    pixel_shuffle_2x_f32_vec4_kernel<<<grid, k_threads, 0, stream>>>(
        reinterpret_cast<const float4*>(src_4chw), bias, reinterpret_cast<float4*>(dst_cthw), t_total, t_idx, h_in,
        w_in4, static_cast<std::uint32_t>(hw_in4), FastDiv::make(static_cast<std::uint32_t>(w_in4)));
    CUDA_CHECK(cudaGetLastError());
    return;
  }

  const std::size_t total = static_cast<std::size_t>(c_out) * (4u * hw_in);
  pixel_shuffle_2x_f32_kernel<<<checked_grid(total, "pixel_shuffle_2x_f32"), k_threads, 0, stream>>>(
      src_4chw, bias, dst_cthw, c_out, t_total, t_idx, h_in, w_in);
  CUDA_CHECK(cudaGetLastError());
}

void bilinear_2x_add_f32(const float* lr_cthw, const float* conv_bias, float* hr_cthw, int c, int t, int h_lr,
                         int w_lr, cudaStream_t stream) {
  H3_CHECK(c > 0 && t > 0 && h_lr > 0 && w_lr > 0, "bilinear_2x_add_f32: invalid dims");
  H3_CHECK(lr_cthw != nullptr && hr_cthw != nullptr, "bilinear_2x_add_f32: null pointer");
  const std::size_t hw_lr = static_cast<std::size_t>(h_lr) * static_cast<std::size_t>(w_lr);
  const std::size_t lr_bytes = static_cast<std::size_t>(c) * static_cast<std::size_t>(t) * hw_lr * sizeof(float);
  const std::size_t hr_bytes = 4u * lr_bytes;
  H3_CHECK(!h3::overlaps(lr_cthw, lr_bytes, hr_cthw, hr_bytes) &&
                 (conv_bias == nullptr || !h3::overlaps(conv_bias, static_cast<std::size_t>(c) * sizeof(float),
                                                        hr_cthw, hr_bytes)),
             "bilinear_2x_add_f32: overlapping buffers");

  const std::size_t hw_lr4 = static_cast<std::size_t>(h_lr) * static_cast<std::size_t>(w_lr >> 2);
  if ((w_lr & 3) == 0 && w_lr >= 4 && t <= 65535 && c <= 65535 && hw_lr4 < (std::size_t{1} << 31) &&
      is_aligned16(lr_cthw) && is_aligned16(hr_cthw)) {
    const int w_lr4 = w_lr >> 2;
    const dim3 grid(checked_grid(hw_lr4, "bilinear_2x_add_f32"), static_cast<unsigned>(t), static_cast<unsigned>(c));
    bilinear_2x_add_f32_vec4_kernel<<<grid, k_threads, 0, stream>>>(
        lr_cthw, conv_bias, reinterpret_cast<float4*>(hr_cthw), t, h_lr, w_lr, w_lr4,
        static_cast<std::uint32_t>(hw_lr4), FastDiv::make(static_cast<std::uint32_t>(w_lr4)));
    CUDA_CHECK(cudaGetLastError());
    return;
  }

  const std::size_t total = static_cast<std::size_t>(c) * static_cast<std::size_t>(t) * (4u * hw_lr);
  bilinear_2x_add_f32_kernel<<<checked_grid(total, "bilinear_2x_add_f32"), k_threads, 0, stream>>>(
      lr_cthw, conv_bias, hr_cthw, c, t, h_lr, w_lr);
  CUDA_CHECK(cudaGetLastError());
}

void fill_normal_philox_f32(float* out, std::size_t count, std::uint64_t seed, std::uint64_t offset,
                            cudaStream_t stream) {
  h3::kernels::fill_normal_philox(out, count, seed, offset, stream);
}

void copy_frames_cthw_f32(const float* src, int src_t_total, int src_t_begin, float* dst, int dst_t_total,
                          int dst_t_begin, int c, int t_copy, int hw, cudaStream_t stream) {
  if (t_copy == 0) return;
  H3_CHECK(c > 0 && t_copy > 0 && hw > 0 && src_t_begin >= 0 && src_t_begin + t_copy <= src_t_total &&
                 dst_t_begin >= 0 && dst_t_begin + t_copy <= dst_t_total,
             "copy_frames_cthw_f32: invalid dims");
  H3_CHECK(src != nullptr && dst != nullptr, "copy_frames_cthw_f32: null pointer");
  const std::size_t hw_sz = static_cast<std::size_t>(hw);
  const std::size_t src_bytes = static_cast<std::size_t>(c) * static_cast<std::size_t>(src_t_total) * hw_sz * sizeof(float);
  const std::size_t dst_bytes = static_cast<std::size_t>(c) * static_cast<std::size_t>(dst_t_total) * hw_sz * sizeof(float);
  H3_CHECK(!h3::overlaps(src, src_bytes, dst, dst_bytes), "copy_frames_cthw_f32: overlapping buffers");

  const dim3 grid(checked_grid(hw_sz, "copy_frames_cthw_f32"), static_cast<unsigned>(std::min(t_copy, 65535)),
                  static_cast<unsigned>(std::min(c, 65535)));
  copy_frames_cthw_f32_kernel<<<grid, k_threads, 0, stream>>>(src, src_t_total, src_t_begin, dst, dst_t_total,
                                                              dst_t_begin, c, t_copy, hw_sz);
  CUDA_CHECK(cudaGetLastError());
}

void mix_noise_frame_cthw_f32(float* state_cthw, const float* noise_cthw, int c, int state_t_total, int state_t_idx,
                              int noise_t_total, int noise_t_idx, int hw, float alpha, float beta,
                              cudaStream_t stream) {
  H3_CHECK(c > 0 && hw > 0 && state_t_idx >= 0 && state_t_idx < state_t_total && noise_t_idx >= 0 &&
                 noise_t_idx < noise_t_total,
             "mix_noise_frame_cthw_f32: invalid dims");
  H3_CHECK(state_cthw != nullptr && noise_cthw != nullptr, "mix_noise_frame_cthw_f32: null pointer");
  const std::size_t hw_sz = static_cast<std::size_t>(hw);
  const std::size_t s_bytes = static_cast<std::size_t>(c) * static_cast<std::size_t>(state_t_total) * hw_sz * sizeof(float);
  const std::size_t n_bytes = static_cast<std::size_t>(c) * static_cast<std::size_t>(noise_t_total) * hw_sz * sizeof(float);
  H3_CHECK(!h3::overlaps(state_cthw, s_bytes, noise_cthw, n_bytes), "mix_noise_frame_cthw_f32: overlapping buffers");

  const dim3 grid(checked_grid(hw_sz, "mix_noise_frame_cthw_f32"), static_cast<unsigned>(std::min(c, 65535)));
  mix_noise_frame_cthw_f32_kernel<<<grid, k_threads, 0, stream>>>(
      state_cthw, noise_cthw, c, state_t_total, state_t_idx, noise_t_total, noise_t_idx, hw_sz, alpha, beta);
  CUDA_CHECK(cudaGetLastError());
}

void euler_sub_cthw_f32(float* state_cthw, const float* vel_cthw, int c, int t_total, int t_begin, int hw, float dt,
                        cudaStream_t stream) {
  H3_CHECK(c > 0 && t_total > 0 && t_begin >= 0 && t_begin <= t_total && hw > 0, "euler_sub_cthw_f32: invalid dims");
  if (t_begin == t_total) return;
  H3_CHECK(state_cthw != nullptr && vel_cthw != nullptr, "euler_sub_cthw_f32: null pointer");
  const std::size_t hw_sz = static_cast<std::size_t>(hw);
  const std::size_t buf_bytes = static_cast<std::size_t>(c) * static_cast<std::size_t>(t_total) * hw_sz * sizeof(float);
  H3_CHECK(!h3::overlaps(state_cthw, buf_bytes, vel_cthw, buf_bytes), "euler_sub_cthw_f32: overlapping buffers");

  const int t_count = t_total - t_begin;
  const dim3 grid(checked_grid(hw_sz, "euler_sub_cthw_f32"), static_cast<unsigned>(std::min(t_count, 65535)),
                  static_cast<unsigned>(std::min(c, 65535)));
  euler_sub_cthw_f32_kernel<<<grid, k_threads, 0, stream>>>(state_cthw, vel_cthw, c, t_total, t_begin, hw_sz, dt);
  CUDA_CHECK(cudaGetLastError());
}

void cthw_f32_to_thwc_bf16(const float* src_cthw, __nv_bfloat16* dst_thwc, int c, int t, int hw,
                           cudaStream_t stream) {
  H3_CHECK(c > 0 && t > 0 && hw > 0, "cthw_f32_to_thwc_bf16: invalid dims");
  H3_CHECK(src_cthw != nullptr && dst_thwc != nullptr, "cthw_f32_to_thwc_bf16: null pointer");
  const std::size_t thw = static_cast<std::size_t>(t) * static_cast<std::size_t>(hw);
  const std::size_t elems = static_cast<std::size_t>(c) * thw;
  H3_CHECK(!h3::overlaps(src_cthw, elems * sizeof(float), dst_thwc, elems * sizeof(__nv_bfloat16)),
             "cthw_f32_to_thwc_bf16: overlapping buffers");
  cthw_f32_to_thwc_bf16_tiled_kernel<<<transpose_grid(c, thw, "cthw_f32_to_thwc_bf16"), dim3(32u, 8u), 0, stream>>>(
      src_cthw, dst_thwc, c, thw);
  CUDA_CHECK(cudaGetLastError());
}

void thwc_bf16_to_cthw_f32(const __nv_bfloat16* src_thwc, float* dst_cthw, int c, int t, int hw,
                           cudaStream_t stream) {
  H3_CHECK(c > 0 && t > 0 && hw > 0, "thwc_bf16_to_cthw_f32: invalid dims");
  H3_CHECK(src_thwc != nullptr && dst_cthw != nullptr, "thwc_bf16_to_cthw_f32: null pointer");
  const std::size_t thw = static_cast<std::size_t>(t) * static_cast<std::size_t>(hw);
  const std::size_t elems = static_cast<std::size_t>(c) * thw;
  H3_CHECK(!h3::overlaps(src_thwc, elems * sizeof(__nv_bfloat16), dst_cthw, elems * sizeof(float)),
             "thwc_bf16_to_cthw_f32: overlapping buffers");
  thwc_bf16_to_cthw_f32_tiled_kernel<<<transpose_grid(c, thw, "thwc_bf16_to_cthw_f32"), dim3(32u, 8u), 0, stream>>>(
      src_thwc, dst_cthw, c, thw);
  CUDA_CHECK(cudaGetLastError());
}

void fill_refiner_selector(std::int32_t* selector, int total_tokens, int prefix_tokens, cudaStream_t stream) {
  H3_CHECK(total_tokens >= 0 && prefix_tokens >= 0 && prefix_tokens <= total_tokens,
             "fill_refiner_selector: invalid counts");
  if (total_tokens == 0) return;
  H3_CHECK(selector != nullptr, "fill_refiner_selector: null selector");
  fill_refiner_selector_kernel<<<checked_grid(static_cast<std::size_t>(total_tokens), "fill_refiner_selector"),
                                 k_threads, 0, stream>>>(selector, total_tokens, prefix_tokens);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace h3::vidu_s3::kernels
