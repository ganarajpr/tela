#include "models/vidu_s3/kernels/rope_adaln.h"

#include "core/cast.cuh"
#include "core/check.h"
#include "core/math.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/launch.cuh"
#include "kernels/common/reduce.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>

namespace h3::vidu_s3::kernels {
namespace {

constexpr int k_block_threads = 256;
constexpr int k_warp_size = 32;
constexpr float k_log_256 = 5.5451774444795623f;

using h3::kernels::is_aligned16;

template <class Fn>
void dispatch_rotary_mode(RotaryMode mode, Fn&& fn) {
  switch (mode) {
    case RotaryMode::fp32: fn(std::integral_constant<RotaryMode, RotaryMode::fp32>{}); break;
    case RotaryMode::fp32_fma: fn(std::integral_constant<RotaryMode, RotaryMode::fp32_fma>{}); break;
    case RotaryMode::bf16: fn(std::integral_constant<RotaryMode, RotaryMode::bf16>{}); break;
    default: H3_CHECK(false, "apply_rotary: invalid RotaryMode");
  }
}

__device__ __forceinline__ float compute_freq(RopeMode mode, float idx, float inv_width) {
  if (mode == RopeMode::exp2) return exp2f(__fmul_rn(__fmul_rn(-16.0f, idx), inv_width));
  if (mode == RopeMode::pow) {
    const float exponent = __fmul_rn(__fmul_rn(2.0f, idx), inv_width);
    return __fdiv_rn(1.0f, exp2f(__fmul_rn(8.0f, exponent)));
  }
  const float exponent = __fmul_rn(__fmul_rn(-2.0f, idx), inv_width);
  return expf(__fmul_rn(exponent, k_log_256));
}

__device__ __forceinline__ void pair_to_channels(int pair, int w0, int w1, int w2, int axis_count,
                                                 int half_rotary, int& c0, int& c1) {
  if (pair >= half_rotary) {
    c0 = pair << 1;
    c1 = c0 + 1;
    return;
  }
  if (axis_count == 3) {
    const int h0 = w0 >> 1;
    const int h1 = w1 >> 1;
    if (pair < h0) {
      c0 = pair;
      c1 = pair + h0;
    } else if (pair < h0 + h1) {
      const int local = pair - h0;
      c0 = w0 + local;
      c1 = c0 + h1;
    } else {
      const int local = pair - (h0 + h1);
      c0 = w0 + w1 + local;
      c1 = c0 + (w2 >> 1);
    }
  } else {
    c0 = pair;
    c1 = pair + (w0 >> 1);
  }
}

template <RotaryMode Mode>
__device__ __forceinline__ void rotate_pair_values(float x0, float x1, float cs, float sn, float& y0, float& y1) {
  if constexpr (Mode == RotaryMode::bf16) {
    const float c0 = h3::kernels::round_bf16(__fmul_rn(x0, cs));
    const float s0 = h3::kernels::round_bf16(__fmul_rn(-x1, sn));
    y0 = h3::kernels::round_bf16(__fadd_rn(c0, s0));
    const float c1 = h3::kernels::round_bf16(__fmul_rn(x1, cs));
    const float s1 = h3::kernels::round_bf16(__fmul_rn(x0, sn));
    y1 = h3::kernels::round_bf16(__fadd_rn(c1, s1));
  } else if constexpr (Mode == RotaryMode::fp32_fma) {
    y0 = fmaf(x0, cs, __fmul_rn(-x1, sn));
    y1 = fmaf(x1, cs, __fmul_rn(x0, sn));
  } else {
    y0 = __fadd_rn(__fmul_rn(x0, cs), __fmul_rn(-x1, sn));
    y1 = __fadd_rn(__fmul_rn(x1, cs), __fmul_rn(x0, sn));
  }
}

template <RotaryMode Mode>
__device__ __forceinline__ void rotate_bf16x2_pair(uint32_t u0, uint32_t u1, float cs0, float sn0, float cs1,
                                                   float sn1, uint32_t& out0, uint32_t& out1) {
  float y0_lo, y1_lo, y0_hi, y1_hi;
  rotate_pair_values<Mode>(h3::kernels::bf16_lo_to_f32(u0), h3::kernels::bf16_lo_to_f32(u1), cs0, sn0, y0_lo, y1_lo);
  rotate_pair_values<Mode>(h3::kernels::bf16_hi_to_f32(u0), h3::kernels::bf16_hi_to_f32(u1), cs1, sn1, y0_hi, y1_hi);
  out0 = h3::kernels::pack_bf16x2(y0_lo, y0_hi);
  out1 = h3::kernels::pack_bf16x2(y1_lo, y1_hi);
}

__device__ __forceinline__ uint4 pack_bf16x8(const float (&y)[8]) {
  return make_uint4(h3::kernels::pack_bf16x2(y[0], y[1]), h3::kernels::pack_bf16x2(y[2], y[3]),
                    h3::kernels::pack_bf16x2(y[4], y[5]), h3::kernels::pack_bf16x2(y[6], y[7]));
}

__device__ __forceinline__ float sum_sq_bf16x8(const uint4& v) {
  float a[8];
  h3::kernels::unpack_bf16x8(v, a);
  float ss = 0.0f;
#pragma unroll
  for (int k = 0; k < 8; ++k) ss = fmaf(a[k], a[k], ss);
  return ss;
}

template <int Width>
__device__ __forceinline__ float subwarp_reduce_sum(float v) {
#pragma unroll
  for (int off = Width >> 1; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
  }
  return v;
}

template <bool WeightInBf16>
__device__ __forceinline__ uint4 norm_pack_bf16x8(const uint4& raw, const uint4* weight_u4, int lane16, float inv) {
  float a[8];
  h3::kernels::unpack_bf16x8(raw, a);
  float w[8];
  if (weight_u4 != nullptr) h3::kernels::unpack_bf16x8(__ldg(weight_u4 + lane16), w);
  float y[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    float n = __fmul_rn(a[k], inv);
    if constexpr (WeightInBf16) n = h3::kernels::round_bf16(n);
    if (weight_u4 != nullptr) n = __fmul_rn(n, w[k]);
    y[k] = n;
  }
  return pack_bf16x8(y);
}

__global__ void __launch_bounds__(k_block_threads)
build_rope_video_kernel(GridList grids, int start_frame, int total_tokens, int head_dim, RopeMode mode, bool pinned,
                        float* __restrict__ cos_out, float* __restrict__ sin_out) {
  const int w0 = head_dim >> 2;
  const int w1 = (3 * head_dim) >> 3;
  const int w2 = (3 * head_dim) >> 3;
  const int half_width = head_dim >> 1;
  const std::size_t total = static_cast<std::size_t>(total_tokens) * static_cast<std::size_t>(half_width);
  const std::size_t off = static_cast<std::size_t>(blockIdx.x) * k_block_threads + threadIdx.x;
  if (off >= total) return;

  const std::int64_t token = static_cast<std::int64_t>(off / static_cast<std::size_t>(half_width));
  const int pair = static_cast<int>(off - static_cast<std::size_t>(token) * static_cast<std::size_t>(half_width));

  const int h0 = w0 >> 1;
  const int h01 = (w0 + w1) >> 1;
  int local_pair = pair;
  float inv_width = 1.0f / static_cast<float>(w0);
  int axis = 0;
  if (pair >= h0 && pair < h01) {
    local_pair = pair - h0;
    inv_width = 1.0f / static_cast<float>(w1);
    axis = 1;
  } else if (pair >= h01) {
    local_pair = pair - h01;
    inv_width = 1.0f / static_cast<float>(w2);
    axis = 2;
  }

  std::int64_t time = 0;
  std::int64_t py = 0;
  std::int64_t px = 0;
  std::int64_t grid_off = 0;
  std::int64_t frame_start = static_cast<std::int64_t>(start_frame);
  for (int i = 0; i < grids.count; ++i) {
    const std::int64_t f = grids.items[i].frames;
    const std::int64_t h = grids.items[i].height;
    const std::int64_t w = grids.items[i].width;
    const std::int64_t hw = h * w;
    const std::int64_t span = f * hw;
    const std::int64_t local = token - grid_off;
    if (local >= 0 && local < span) {
      if (!pinned) time = local / hw + frame_start;
      py = (local / w) % h;
      px = local % w;
    }
    grid_off += span;
    frame_start += f;
  }

  const float pos = static_cast<float>(axis == 0 ? time : (axis == 1 ? py : px));
  const float freq = compute_freq(mode, static_cast<float>(local_pair), inv_width);
  const float angle = __fmul_rn(pos, freq);
  cos_out[off] = cosf(angle);
  sin_out[off] = sinf(angle);
}

__global__ void __launch_bounds__(k_block_threads)
build_rope_temporal_kernel(int start, int length, int rotary_dim, RopeMode mode, float inv_time, bool quantize_bf16,
                           float* __restrict__ cos_out, float* __restrict__ sin_out) {
  const int half_width = rotary_dim >> 1;
  const std::size_t total = static_cast<std::size_t>(length) * static_cast<std::size_t>(half_width);
  const std::size_t off = static_cast<std::size_t>(blockIdx.x) * k_block_threads + threadIdx.x;
  if (off >= total) return;

  const std::int64_t token = static_cast<std::int64_t>(off / static_cast<std::size_t>(half_width));
  const int pair = static_cast<int>(off - static_cast<std::size_t>(token) * static_cast<std::size_t>(half_width));
  const float pos = __fmul_rn(static_cast<float>(token + start), inv_time);
  const float freq = compute_freq(mode, static_cast<float>(pair), 1.0f / static_cast<float>(rotary_dim));
  const float angle = __fmul_rn(pos, freq);
  float c = cosf(angle);
  float s = sinf(angle);
  if (quantize_bf16) {
    c = h3::kernels::round_bf16(c);
    s = h3::kernels::round_bf16(s);
  }
  cos_out[off] = c;
  sin_out[off] = s;
}

template <RotaryMode Mode, bool Broadcast>
__global__ void __launch_bounds__(k_block_threads)
apply_rotary_vec8_d128_kernel(const uint4* in, uint4* out, const float4* __restrict__ cos_f4,
                              const float4* __restrict__ sin_f4, int heads, long long in_row_v, long long in_head_v,
                              long long out_row_v, long long out_head_v, int w0_v, int w1_v, int w2_v, int axis_count,
                              int half_rot_v) {
  const int token = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int head = static_cast<int>(blockIdx.y) * 32 + (tid >> 3);
  if (head >= heads) return;
  const int g = tid & 7;

  const uint4* src = in + static_cast<std::size_t>(token) * static_cast<std::size_t>(in_row_v) +
                     static_cast<std::size_t>(head) * static_cast<std::size_t>(in_head_v);
  uint4* dst = out + static_cast<std::size_t>(token) * static_cast<std::size_t>(out_row_v) +
               static_cast<std::size_t>(head) * static_cast<std::size_t>(out_head_v);

  int v0 = 0;
  int v1 = 0;
  pair_to_channels(g, w0_v, w1_v, w2_v, axis_count, half_rot_v, v0, v1);
  if (g >= half_rot_v) {
    if (dst != src) {
      dst[v0] = src[v0];
      dst[v1] = src[v1];
    }
    return;
  }

  const uint4 raw0 = src[v0];
  const uint4 raw1 = src[v1];
  const std::size_t tab_f4 =
      (Broadcast ? std::size_t{0} : (static_cast<std::size_t>(token) * static_cast<std::size_t>(half_rot_v << 1))) +
      static_cast<std::size_t>(g << 1);

  uint4 out0;
  uint4 out1;
  {
    const float4 cs = __ldg(cos_f4 + tab_f4);
    const float4 sn = __ldg(sin_f4 + tab_f4);
    rotate_bf16x2_pair<Mode>(raw0.x, raw1.x, cs.x, sn.x, cs.y, sn.y, out0.x, out1.x);
    rotate_bf16x2_pair<Mode>(raw0.y, raw1.y, cs.z, sn.z, cs.w, sn.w, out0.y, out1.y);
  }
  {
    const float4 cs = __ldg(cos_f4 + tab_f4 + 1u);
    const float4 sn = __ldg(sin_f4 + tab_f4 + 1u);
    rotate_bf16x2_pair<Mode>(raw0.z, raw1.z, cs.x, sn.x, cs.y, sn.y, out0.z, out1.z);
    rotate_bf16x2_pair<Mode>(raw0.w, raw1.w, cs.z, sn.z, cs.w, sn.w, out0.w, out1.w);
  }
  dst[v0] = out0;
  dst[v1] = out1;
}

template <RotaryMode Mode, bool Broadcast>
__global__ void __launch_bounds__(k_block_threads)
apply_rotary_kernel(const __nv_bfloat16* in, __nv_bfloat16* out, const float* __restrict__ cos_tab,
                    const float* __restrict__ sin_tab, int tokens, int heads, int head_dim, long long in_row_stride,
                    long long in_head_stride, long long out_row_stride, long long out_head_stride, int w0, int w1,
                    int w2, int axis_count, int half_rotary) {
  const int half_dim = head_dim >> 1;
  const std::size_t total_pairs =
      static_cast<std::size_t>(tokens) * static_cast<std::size_t>(heads) * static_cast<std::size_t>(half_dim);
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * k_block_threads + threadIdx.x;
  if (idx >= total_pairs) return;

  const int pair = static_cast<int>(idx % static_cast<std::size_t>(half_dim));
  const std::size_t row = idx / static_cast<std::size_t>(half_dim);
  const int head = static_cast<int>(row % static_cast<std::size_t>(heads));
  const int token = static_cast<int>(row / static_cast<std::size_t>(heads));

  const __nv_bfloat16* src = in + static_cast<std::size_t>(token) * static_cast<std::size_t>(in_row_stride) +
                             static_cast<std::size_t>(head) * static_cast<std::size_t>(in_head_stride);
  __nv_bfloat16* dst = out + static_cast<std::size_t>(token) * static_cast<std::size_t>(out_row_stride) +
                       static_cast<std::size_t>(head) * static_cast<std::size_t>(out_head_stride);

  int c0 = 0;
  int c1 = 0;
  pair_to_channels(pair, w0, w1, w2, axis_count, half_rotary, c0, c1);
  if (pair >= half_rotary) {
    if (dst != src) {
      dst[c0] = src[c0];
      dst[c1] = src[c1];
    }
    return;
  }

  const std::size_t tab_off =
      (Broadcast ? std::size_t{0} : (static_cast<std::size_t>(token) * static_cast<std::size_t>(half_rotary))) +
      static_cast<std::size_t>(pair);
  float y0 = 0.0f;
  float y1 = 0.0f;
  rotate_pair_values<Mode>(__bfloat162float(src[c0]), __bfloat162float(src[c1]), cos_tab[tab_off], sin_tab[tab_off],
                           y0, y1);
  dst[c0] = __float2bfloat16_rn(y0);
  dst[c1] = __float2bfloat16_rn(y1);
}

template <RotaryMode Mode>
__device__ __forceinline__ void norm_rotate_bf16x2_pair(uint32_t u0, uint32_t u1, uint32_t w0, uint32_t w1,
                                                        bool has_weight, float inv, bool do_rot, float cs0, float sn0,
                                                        float cs1, float sn1, uint32_t& out0, uint32_t& out1) {
  float n0_lo = __fmul_rn(h3::kernels::bf16_lo_to_f32(u0), inv);
  float n1_lo = __fmul_rn(h3::kernels::bf16_lo_to_f32(u1), inv);
  float n0_hi = __fmul_rn(h3::kernels::bf16_hi_to_f32(u0), inv);
  float n1_hi = __fmul_rn(h3::kernels::bf16_hi_to_f32(u1), inv);
  if (has_weight) {
    n0_lo = __fmul_rn(n0_lo, h3::kernels::bf16_lo_to_f32(w0));
    n1_lo = __fmul_rn(n1_lo, h3::kernels::bf16_lo_to_f32(w1));
    n0_hi = __fmul_rn(n0_hi, h3::kernels::bf16_hi_to_f32(w0));
    n1_hi = __fmul_rn(n1_hi, h3::kernels::bf16_hi_to_f32(w1));
  }
  if (do_rot) {
    float y0_lo, y1_lo, y0_hi, y1_hi;
    rotate_pair_values<Mode>(n0_lo, n1_lo, cs0, sn0, y0_lo, y1_lo);
    rotate_pair_values<Mode>(n0_hi, n1_hi, cs1, sn1, y0_hi, y1_hi);
    n0_lo = y0_lo;
    n1_lo = y1_lo;
    n0_hi = y0_hi;
    n1_hi = y1_hi;
  }
  out0 = h3::kernels::pack_bf16x2(n0_lo, n0_hi);
  out1 = h3::kernels::pack_bf16x2(n1_lo, n1_hi);
}

template <bool Fused, bool Broadcast>
__global__ void __launch_bounds__(k_block_threads)
qk_norm_rope_vec8_d128_kernel(const uint4* in, uint4* out, const uint4* __restrict__ weight_u4,
                              const float4* __restrict__ cos_f4, const float4* __restrict__ sin_f4, int heads,
                              long long in_row_v, long long in_head_v, long long out_row_v, long long out_head_v,
                              int w0_v, int w1_v, int w2_v, int axis_count, int half_rot_v, float eps) {
  const int token = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int head = static_cast<int>(blockIdx.y) * 32 + (tid >> 3);
  const int g = tid & 7;
  const bool valid = (head < heads);

  int v0 = 0;
  int v1 = 0;
  pair_to_channels(g, w0_v, w1_v, w2_v, axis_count, half_rot_v, v0, v1);

  const uint4* src = in + static_cast<std::size_t>(token) * static_cast<std::size_t>(in_row_v) +
                     static_cast<std::size_t>(head) * static_cast<std::size_t>(in_head_v);
  const uint4 raw0 = valid ? src[v0] : make_uint4(0u, 0u, 0u, 0u);
  const uint4 raw1 = valid ? src[v1] : make_uint4(0u, 0u, 0u, 0u);

  float ss = sum_sq_bf16x8(raw0) + sum_sq_bf16x8(raw1);
  ss = subwarp_reduce_sum<8>(ss);
  if (!valid) return;

  const float inv = rsqrtf(__fdiv_rn(ss, 128.0f) + eps);
  const bool has_w = (weight_u4 != nullptr);
  const uint4 w0 = has_w ? __ldg(weight_u4 + v0) : make_uint4(0u, 0u, 0u, 0u);
  const uint4 w1 = has_w ? __ldg(weight_u4 + v1) : make_uint4(0u, 0u, 0u, 0u);
  const bool do_rot = (g < half_rot_v);
  const std::size_t tab_f4 =
      (Broadcast ? std::size_t{0} : (static_cast<std::size_t>(token) * static_cast<std::size_t>(half_rot_v << 1))) +
      static_cast<std::size_t>(g << 1);

  constexpr RotaryMode k_mode = Fused ? RotaryMode::fp32_fma : RotaryMode::fp32;
  uint4 out0;
  uint4 out1;
  {
    const float4 cs = do_rot ? __ldg(cos_f4 + tab_f4) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    const float4 sn = do_rot ? __ldg(sin_f4 + tab_f4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    norm_rotate_bf16x2_pair<k_mode>(raw0.x, raw1.x, w0.x, w1.x, has_w, inv, do_rot, cs.x, sn.x, cs.y, sn.y, out0.x,
                                    out1.x);
    norm_rotate_bf16x2_pair<k_mode>(raw0.y, raw1.y, w0.y, w1.y, has_w, inv, do_rot, cs.z, sn.z, cs.w, sn.w, out0.y,
                                    out1.y);
  }
  {
    const float4 cs = do_rot ? __ldg(cos_f4 + tab_f4 + 1u) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    const float4 sn = do_rot ? __ldg(sin_f4 + tab_f4 + 1u) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    norm_rotate_bf16x2_pair<k_mode>(raw0.z, raw1.z, w0.z, w1.z, has_w, inv, do_rot, cs.x, sn.x, cs.y, sn.y, out0.z,
                                    out1.z);
    norm_rotate_bf16x2_pair<k_mode>(raw0.w, raw1.w, w0.w, w1.w, has_w, inv, do_rot, cs.z, sn.z, cs.w, sn.w, out0.w,
                                    out1.w);
  }
  uint4* dst = out + static_cast<std::size_t>(token) * static_cast<std::size_t>(out_row_v) +
               static_cast<std::size_t>(head) * static_cast<std::size_t>(out_head_v);
  dst[v0] = out0;
  dst[v1] = out1;
}

template <bool Fused, bool Broadcast>
__global__ void __launch_bounds__(k_block_threads)
qk_norm_rope_fp32_kernel(const __nv_bfloat16* in, __nv_bfloat16* out, const __nv_bfloat16* __restrict__ weight,
                         const float* __restrict__ cos_tab, const float* __restrict__ sin_tab, int tokens, int heads,
                         int head_dim, long long in_row_stride, long long in_head_stride, long long out_row_stride,
                         long long out_head_stride, int w0, int w1, int w2, int axis_count, int half_rotary,
                         float eps) {
  const int warp_in_block = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  constexpr int k_warps_per_block = k_block_threads / k_warp_size;
  const std::size_t row = static_cast<std::size_t>(blockIdx.x) * k_warps_per_block + warp_in_block;
  const std::size_t total_rows = static_cast<std::size_t>(tokens) * static_cast<std::size_t>(heads);
  if (row >= total_rows) return;

  const int head = static_cast<int>(row % static_cast<std::size_t>(heads));
  const int token = static_cast<int>(row / static_cast<std::size_t>(heads));
  const __nv_bfloat16* src = in + static_cast<std::size_t>(token) * static_cast<std::size_t>(in_row_stride) +
                             static_cast<std::size_t>(head) * static_cast<std::size_t>(in_head_stride);
  __nv_bfloat16* dst = out + static_cast<std::size_t>(token) * static_cast<std::size_t>(out_row_stride) +
                       static_cast<std::size_t>(head) * static_cast<std::size_t>(out_head_stride);

  const int half_dim = head_dim >> 1;
  float v0[4];
  float v1[4];
  int ch0[4];
  int ch1[4];
  float ss = 0.0f;

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int pair = lane + i * k_warp_size;
    if (pair < half_dim) {
      pair_to_channels(pair, w0, w1, w2, axis_count, half_rotary, ch0[i], ch1[i]);
      v0[i] = __bfloat162float(src[ch0[i]]);
      v1[i] = __bfloat162float(src[ch1[i]]);
      ss = fmaf(v0[i], v0[i], fmaf(v1[i], v1[i], ss));
    }
  }
  ss = h3::kernels::warp_reduce_sum(ss);
  const float inv = rsqrtf(__fdiv_rn(ss, static_cast<float>(head_dim)) + eps);
  const std::size_t tab_base =
      Broadcast ? std::size_t{0} : (static_cast<std::size_t>(token) * static_cast<std::size_t>(half_rotary));

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int pair = lane + i * k_warp_size;
    if (pair < half_dim) {
      const float g0 = weight ? __bfloat162float(weight[ch0[i]]) : 1.0f;
      const float g1 = weight ? __bfloat162float(weight[ch1[i]]) : 1.0f;
      float n0 = __fmul_rn(__fmul_rn(v0[i], inv), g0);
      float n1 = __fmul_rn(__fmul_rn(v1[i], inv), g1);
      if (pair < half_rotary) {
        const float cs = cos_tab[tab_base + static_cast<std::size_t>(pair)];
        const float sn = sin_tab[tab_base + static_cast<std::size_t>(pair)];
        float y0 = 0.0f;
        float y1 = 0.0f;
        rotate_pair_values<Fused ? RotaryMode::fp32_fma : RotaryMode::fp32>(n0, n1, cs, sn, y0, y1);
        n0 = y0;
        n1 = y1;
      }
      dst[ch0[i]] = __float2bfloat16_rn(n0);
      dst[ch1[i]] = __float2bfloat16_rn(n1);
    }
  }
}

template <bool WeightInBf16>
__global__ void __launch_bounds__(k_block_threads)
rms_norm_heads_kernel(const __nv_bfloat16* in, __nv_bfloat16* out, const __nv_bfloat16* __restrict__ weight,
                      int tokens, int heads, int head_dim, long long in_row_stride, long long in_head_stride,
                      long long out_row_stride, long long out_head_stride, float eps) {
  const int warp_in_block = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  constexpr int k_warps_per_block = k_block_threads / k_warp_size;
  const std::size_t row = static_cast<std::size_t>(blockIdx.x) * k_warps_per_block + warp_in_block;
  const std::size_t total_rows = static_cast<std::size_t>(tokens) * static_cast<std::size_t>(heads);
  if (row >= total_rows) return;

  const int head = static_cast<int>(row % static_cast<std::size_t>(heads));
  const int token = static_cast<int>(row / static_cast<std::size_t>(heads));
  const __nv_bfloat16* src = in + static_cast<std::size_t>(token) * static_cast<std::size_t>(in_row_stride) +
                             static_cast<std::size_t>(head) * static_cast<std::size_t>(in_head_stride);
  __nv_bfloat16* dst = out + static_cast<std::size_t>(token) * static_cast<std::size_t>(out_row_stride) +
                       static_cast<std::size_t>(head) * static_cast<std::size_t>(out_head_stride);

  float vals[8];
  float ss = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int c = lane + i * k_warp_size;
    if (c < head_dim) {
      vals[i] = __bfloat162float(src[c]);
      ss = fmaf(vals[i], vals[i], ss);
    }
  }
  ss = h3::kernels::warp_reduce_sum(ss);
  const float inv = rsqrtf(__fdiv_rn(ss, static_cast<float>(head_dim)) + eps);

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int c = lane + i * k_warp_size;
    if (c < head_dim) {
      float n = __fmul_rn(vals[i], inv);
      if constexpr (WeightInBf16) n = h3::kernels::round_bf16(n);
      if (weight) n = __fmul_rn(n, __bfloat162float(weight[c]));
      dst[c] = __float2bfloat16_rn(n);
    }
  }
}

__global__ void __launch_bounds__(k_block_threads)
add_r_embed_vec8_d128_kernel(uint4* __restrict__ x, const uint4* __restrict__ table,
                             const std::int32_t* __restrict__ token_ids, int fixed_id, int heads, long long row_v,
                             long long head_v) {
  const int token = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int head = static_cast<int>(blockIdx.y) * 16 + (tid >> 4);
  if (head >= heads) return;
  const int lane16 = tid & 15;
  const int emb_id = token_ids ? __ldg(token_ids + token) : fixed_id;

  uint4* dst = x + static_cast<std::size_t>(token) * static_cast<std::size_t>(row_v) +
               static_cast<std::size_t>(head) * static_cast<std::size_t>(head_v) + lane16;
  float xv[8];
  float ev[8];
  h3::kernels::unpack_bf16x8(*dst, xv);
  h3::kernels::unpack_bf16x8(__ldg(table + static_cast<std::size_t>(emb_id) * 16u + lane16), ev);
  float y[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) y[k] = __fadd_rn(xv[k], ev[k]);
  *dst = pack_bf16x8(y);
}

__global__ void __launch_bounds__(k_block_threads)
add_r_embed_kernel(__nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ table,
                   const std::int32_t* __restrict__ token_ids, int fixed_id, int tokens, int heads, int head_dim,
                   long long row_stride, long long head_stride) {
  const std::size_t total =
      static_cast<std::size_t>(tokens) * static_cast<std::size_t>(heads) * static_cast<std::size_t>(head_dim);
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * k_block_threads + threadIdx.x;
  if (idx >= total) return;

  const int d = static_cast<int>(idx % static_cast<std::size_t>(head_dim));
  const std::size_t row = idx / static_cast<std::size_t>(head_dim);
  const int head = static_cast<int>(row % static_cast<std::size_t>(heads));
  const int token = static_cast<int>(row / static_cast<std::size_t>(heads));
  const int emb_id = token_ids ? token_ids[token] : fixed_id;

  __nv_bfloat16* elem = x + static_cast<std::size_t>(token) * static_cast<std::size_t>(row_stride) +
                        static_cast<std::size_t>(head) * static_cast<std::size_t>(head_stride) + d;
  const float emb = __bfloat162float(table[static_cast<std::size_t>(emb_id) * static_cast<std::size_t>(head_dim) + d]);
  *elem = __float2bfloat16_rn(__fadd_rn(__bfloat162float(*elem), emb));
}

__global__ void __launch_bounds__(k_block_threads)
extract_v_interleaved_vec8_d128_kernel(const uint4* __restrict__ qkv, uint4* __restrict__ v_out, int heads) {
  const int token = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int head = static_cast<int>(blockIdx.y) * 16 + (tid >> 4);
  if (head >= heads) return;
  const int lane16 = tid & 15;
  const std::size_t h_idx =
      static_cast<std::size_t>(token) * static_cast<std::size_t>(heads) + static_cast<std::size_t>(head);
  v_out[h_idx * 16u + lane16] = __ldg(qkv + h_idx * 48u + 32u + lane16);
}

__global__ void __launch_bounds__(k_block_threads)
extract_v_interleaved_bf16_kernel(const __nv_bfloat16* __restrict__ qkv, __nv_bfloat16* __restrict__ v_out,
                                  int tokens, int heads, int head_dim) {
  const std::size_t hidden = static_cast<std::size_t>(heads) * static_cast<std::size_t>(head_dim);
  const std::size_t total = static_cast<std::size_t>(tokens) * hidden;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * k_block_threads + threadIdx.x;
  if (idx >= total) return;

  const std::size_t tok = idx / hidden;
  const std::size_t rem = idx - tok * hidden;
  const std::size_t h = rem / static_cast<std::size_t>(head_dim);
  const std::size_t d = rem - h * static_cast<std::size_t>(head_dim);
  const std::size_t src_off = tok * (3u * hidden) + h * (3u * static_cast<std::size_t>(head_dim)) +
                              2u * static_cast<std::size_t>(head_dim) + d;
  v_out[idx] = qkv[src_off];
}

template <bool WeightInBf16>
__global__ void __launch_bounds__(k_block_threads)
split_qkv_norm_vec8_d128_kernel(const uint4* __restrict__ qkv, const uint4* __restrict__ q_w,
                                const uint4* __restrict__ k_w, uint4* __restrict__ q_out, uint4* __restrict__ k_out,
                                uint4* __restrict__ v_out, int heads, float eps) {
  const int token = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int head = static_cast<int>(blockIdx.y) * 16 + (tid >> 4);
  const int lane16 = tid & 15;
  const bool valid = (head < heads);

  const std::size_t h_idx =
      static_cast<std::size_t>(token) * static_cast<std::size_t>(heads) + static_cast<std::size_t>(head);
  const uint4* qkv_h = qkv + h_idx * 48u;
  const std::size_t out_off = h_idx * 16u + lane16;

  if (valid) v_out[out_off] = __ldg(qkv_h + 32u + lane16);
  const uint4 q_raw = valid ? __ldg(qkv_h + lane16) : make_uint4(0u, 0u, 0u, 0u);
  const uint4 k_raw = valid ? __ldg(qkv_h + 16u + lane16) : make_uint4(0u, 0u, 0u, 0u);

  const float ss_q = subwarp_reduce_sum<16>(sum_sq_bf16x8(q_raw));
  const float ss_k = subwarp_reduce_sum<16>(sum_sq_bf16x8(k_raw));
  if (!valid) return;

  const float inv_q = rsqrtf(__fdiv_rn(ss_q, 128.0f) + eps);
  const float inv_k = rsqrtf(__fdiv_rn(ss_k, 128.0f) + eps);
  q_out[out_off] = norm_pack_bf16x8<WeightInBf16>(q_raw, q_w, lane16, inv_q);
  k_out[out_off] = norm_pack_bf16x8<WeightInBf16>(k_raw, k_w, lane16, inv_k);
}

int validate_rotary_widths(const int (&widths)[3], int axis_count, int head_dim, const char* caller) {
  H3_CHECK(head_dim > 0 && (head_dim % 2 == 0), std::string(caller) + ": head_dim must be positive even");
  H3_CHECK(axis_count == 1 || axis_count == 3, std::string(caller) + ": axis_count must be 1 or 3");
  int rotary_width = 0;
  for (int i = 0; i < axis_count; ++i) {
    H3_CHECK(widths[i] > 0 && (widths[i] % 2 == 0), std::string(caller) + ": rotary width must be positive even");
    rotary_width += widths[i];
  }
  H3_CHECK(rotary_width <= head_dim, std::string(caller) + ": rotary width exceeds head_dim");
  return rotary_width >> 1;
}

bool rotary_widths_vec8_ok(const int (&widths)[3], int axis_count) noexcept {
  for (int i = 0; i < axis_count; ++i) {
    if ((widths[i] & 15) != 0) return false;
  }
  return true;
}

struct HeadStrides {
  long long row;
  long long head;
};

HeadStrides resolve_head_strides(long long row_stride, long long head_stride, int heads, int head_dim,
                                 const char* caller) {
  H3_CHECK(head_stride >= 0 && row_stride >= 0, std::string(caller) + ": negative stride");
  const long long hs = head_stride > 0 ? head_stride : head_dim;
  const long long rs = row_stride > 0 ? row_stride : static_cast<long long>(heads) * hs;
  return {rs, hs};
}

unsigned checked_grid(std::size_t items, std::size_t per_block, const char* caller) {
  const std::size_t blocks = h3::div_up(items, per_block);
  H3_CHECK(blocks <= std::numeric_limits<unsigned>::max(), std::string(caller) + ": grid exceeds UINT_MAX");
  return static_cast<unsigned>(blocks);
}

bool vec8_d128_ok(int head_dim, const HeadStrides& in_s, const HeadStrides& out_s, int heads, int heads_per_block,
                  const void* in, const void* out, const void* cos_p, const void* sin_p,
                  const void* weight_p = nullptr) noexcept {
  return (head_dim == 128) && is_aligned16(in) && is_aligned16(out) && is_aligned16(cos_p) && is_aligned16(sin_p) &&
         (weight_p == nullptr || is_aligned16(weight_p)) && ((in_s.row & 7) == 0) && ((in_s.head & 7) == 0) &&
         ((out_s.row & 7) == 0) && ((out_s.head & 7) == 0) && (heads <= heads_per_block * 65535);
}

}  // namespace

void build_video_phases(const GridList& grids, int start_frame, int head_dim, RopeMode mode, bool pinned,
                        float* cos_out, float* sin_out, cudaStream_t stream) {
  H3_CHECK(grids.count >= 0 && grids.count <= k_max_rope_grids, "build_video_phases: invalid grid count");
  H3_CHECK(head_dim > 0 && head_dim % 16 == 0, "build_video_phases: head_dim must be positive multiple of 16");
  std::int64_t total_tokens = 0;
  for (int i = 0; i < grids.count; ++i) {
    const Grid3D& g = grids.items[i];
    H3_CHECK(g.frames >= 0 && g.height > 0 && g.width > 0, "build_video_phases: invalid grid dims");
    total_tokens += static_cast<std::int64_t>(g.frames) * g.height * g.width;
  }
  if (total_tokens == 0) return;
  H3_CHECK(total_tokens <= std::numeric_limits<int>::max(), "build_video_phases: token count overflow");
  H3_CHECK(cos_out != nullptr && sin_out != nullptr, "build_video_phases: null output");

  const std::size_t total = static_cast<std::size_t>(total_tokens) * static_cast<std::size_t>(head_dim >> 1);
  build_rope_video_kernel<<<checked_grid(total, k_block_threads, "build_video_phases"), k_block_threads, 0, stream>>>(
      grids, start_frame, static_cast<int>(total_tokens), head_dim, mode, pinned, cos_out, sin_out);
  CUDA_CHECK(cudaGetLastError());
}

void build_temporal_phases(int start, int length, int rotary_dim, RopeMode mode, float interpolation,
                           bool quantize_bf16, float* cos_out, float* sin_out, cudaStream_t stream) {
  H3_CHECK(length >= 0, "build_temporal_phases: negative length");
  H3_CHECK(rotary_dim > 0 && (rotary_dim % 2 == 0), "build_temporal_phases: rotary_dim must be positive even");
  H3_CHECK(interpolation > 0.0f && std::isfinite(interpolation), "build_temporal_phases: invalid interpolation");
  if (length == 0) return;
  H3_CHECK(cos_out != nullptr && sin_out != nullptr, "build_temporal_phases: null output");

  const float inv_time = static_cast<float>(1.0 / static_cast<double>(interpolation));
  const std::size_t total = static_cast<std::size_t>(length) * static_cast<std::size_t>(rotary_dim >> 1);
  build_rope_temporal_kernel<<<checked_grid(total, k_block_threads, "build_temporal_phases"), k_block_threads, 0,
                               stream>>>(start, length, rotary_dim, mode, inv_time, quantize_bf16, cos_out, sin_out);
  CUDA_CHECK(cudaGetLastError());
}

void apply_rotary(const RotaryArgs& args, cudaStream_t stream) {
  H3_CHECK(args.tokens >= 0 && args.heads > 0, "apply_rotary: invalid tokens or heads");
  const int half_rotary = validate_rotary_widths(args.widths, args.axis_count, args.head_dim, "apply_rotary");
  if (args.tokens == 0) return;
  H3_CHECK(args.in != nullptr && args.out != nullptr && args.cos != nullptr && args.sin != nullptr,
             "apply_rotary: null pointer");

  const HeadStrides in_s = resolve_head_strides(args.in_row_stride, args.in_head_stride, args.heads, args.head_dim,
                                                "apply_rotary");
  const HeadStrides out_s = resolve_head_strides(args.out_row_stride, args.out_head_stride, args.heads, args.head_dim,
                                                 "apply_rotary");

  if (rotary_widths_vec8_ok(args.widths, args.axis_count) &&
      vec8_d128_ok(args.head_dim, in_s, out_s, args.heads, 32, args.in, args.out, args.cos, args.sin)) {
    const dim3 grid(static_cast<unsigned>(args.tokens), static_cast<unsigned>(h3::div_up(args.heads, 32)));
    dispatch_rotary_mode(args.mode, [&](auto mode_tag) {
      h3::kernels::dispatch_bool(args.broadcast, [&](auto bcast_tag) {
        apply_rotary_vec8_d128_kernel<decltype(mode_tag)::value, decltype(bcast_tag)::value>
            <<<grid, k_block_threads, 0, stream>>>(
                reinterpret_cast<const uint4*>(args.in), reinterpret_cast<uint4*>(args.out),
                reinterpret_cast<const float4*>(args.cos), reinterpret_cast<const float4*>(args.sin), args.heads,
                in_s.row >> 3, in_s.head >> 3, out_s.row >> 3, out_s.head >> 3, args.widths[0] >> 3,
                args.widths[1] >> 3, args.widths[2] >> 3, args.axis_count, half_rotary >> 3);
      });
    });
    CUDA_CHECK(cudaGetLastError());
    return;
  }

  const std::size_t total = static_cast<std::size_t>(args.tokens) * static_cast<std::size_t>(args.heads) *
                            static_cast<std::size_t>(args.head_dim >> 1);
  const unsigned gx = checked_grid(total, k_block_threads, "apply_rotary");
  dispatch_rotary_mode(args.mode, [&](auto mode_tag) {
    h3::kernels::dispatch_bool(args.broadcast, [&](auto bcast_tag) {
      apply_rotary_kernel<decltype(mode_tag)::value, decltype(bcast_tag)::value><<<gx, k_block_threads, 0, stream>>>(
          args.in, args.out, args.cos, args.sin, args.tokens, args.heads, args.head_dim, in_s.row, in_s.head,
          out_s.row, out_s.head, args.widths[0], args.widths[1], args.widths[2], args.axis_count, half_rotary);
    });
  });
  CUDA_CHECK(cudaGetLastError());
}

void qk_norm_rope_fp32(const QkNormRopeArgs& args, cudaStream_t stream) {
  H3_CHECK(args.tokens >= 0 && args.heads > 0, "qk_norm_rope_fp32: invalid tokens or heads");
  H3_CHECK(args.head_dim <= 256, "qk_norm_rope_fp32: head_dim exceeds 256");
  const int half_rotary = validate_rotary_widths(args.widths, args.axis_count, args.head_dim, "qk_norm_rope_fp32");
  if (args.tokens == 0) return;
  H3_CHECK(args.in != nullptr && args.out != nullptr && args.cos != nullptr && args.sin != nullptr,
             "qk_norm_rope_fp32: null pointer");

  const HeadStrides in_s = resolve_head_strides(args.in_row_stride, args.in_head_stride, args.heads, args.head_dim,
                                                "qk_norm_rope_fp32");
  const HeadStrides out_s = resolve_head_strides(args.out_row_stride, args.out_head_stride, args.heads, args.head_dim,
                                                 "qk_norm_rope_fp32");

  if (rotary_widths_vec8_ok(args.widths, args.axis_count) &&
      vec8_d128_ok(args.head_dim, in_s, out_s, args.heads, 32, args.in, args.out, args.cos, args.sin, args.weight)) {
    const dim3 grid(static_cast<unsigned>(args.tokens), static_cast<unsigned>(h3::div_up(args.heads, 32)));
    h3::kernels::dispatch_bool(args.fused, [&](auto fused_tag) {
      h3::kernels::dispatch_bool(args.broadcast, [&](auto bcast_tag) {
        qk_norm_rope_vec8_d128_kernel<decltype(fused_tag)::value, decltype(bcast_tag)::value>
            <<<grid, k_block_threads, 0, stream>>>(
                reinterpret_cast<const uint4*>(args.in), reinterpret_cast<uint4*>(args.out),
                reinterpret_cast<const uint4*>(args.weight), reinterpret_cast<const float4*>(args.cos),
                reinterpret_cast<const float4*>(args.sin), args.heads, in_s.row >> 3, in_s.head >> 3, out_s.row >> 3,
                out_s.head >> 3, args.widths[0] >> 3, args.widths[1] >> 3, args.widths[2] >> 3, args.axis_count,
                half_rotary >> 3, args.eps);
      });
    });
    CUDA_CHECK(cudaGetLastError());
    return;
  }

  const std::size_t rows = static_cast<std::size_t>(args.tokens) * static_cast<std::size_t>(args.heads);
  const unsigned gx = checked_grid(rows, k_block_threads / k_warp_size, "qk_norm_rope_fp32");
  h3::kernels::dispatch_bool(args.fused, [&](auto fused_tag) {
    h3::kernels::dispatch_bool(args.broadcast, [&](auto bcast_tag) {
      qk_norm_rope_fp32_kernel<decltype(fused_tag)::value, decltype(bcast_tag)::value>
          <<<gx, k_block_threads, 0, stream>>>(args.in, args.out, args.weight, args.cos, args.sin, args.tokens,
                                               args.heads, args.head_dim, in_s.row, in_s.head, out_s.row, out_s.head,
                                               args.widths[0], args.widths[1], args.widths[2], args.axis_count,
                                               half_rotary, args.eps);
    });
  });
  CUDA_CHECK(cudaGetLastError());
}

void rms_norm_heads(const HeadRmsNormArgs& args, cudaStream_t stream) {
  H3_CHECK(args.tokens >= 0 && args.heads > 0 && args.head_dim > 0 && args.head_dim <= 256,
             "rms_norm_heads: invalid dims");
  if (args.tokens == 0) return;
  H3_CHECK(args.in != nullptr && args.out != nullptr, "rms_norm_heads: null pointer");

  const HeadStrides in_s = resolve_head_strides(args.in_row_stride, args.in_head_stride, args.heads, args.head_dim,
                                                "rms_norm_heads");
  const HeadStrides out_s = resolve_head_strides(args.out_row_stride, args.out_head_stride, args.heads, args.head_dim,
                                                 "rms_norm_heads");

  const std::size_t rows = static_cast<std::size_t>(args.tokens) * static_cast<std::size_t>(args.heads);
  const unsigned gx = checked_grid(rows, k_block_threads / k_warp_size, "rms_norm_heads");
  h3::kernels::dispatch_bool(args.weight_in_bf16, [&](auto w16_tag) {
    rms_norm_heads_kernel<decltype(w16_tag)::value><<<gx, k_block_threads, 0, stream>>>(
        args.in, args.out, args.weight, args.tokens, args.heads, args.head_dim, in_s.row, in_s.head, out_s.row,
        out_s.head, args.eps);
  });
  CUDA_CHECK(cudaGetLastError());
}

void extract_v_interleaved_bf16(const __nv_bfloat16* qkv, __nv_bfloat16* v_out, int tokens, int heads, int head_dim,
                                cudaStream_t stream) {
  H3_CHECK(tokens >= 0 && heads > 0 && head_dim > 0, "extract_v_interleaved_bf16: invalid dims");
  if (tokens == 0) return;
  H3_CHECK(qkv != nullptr && v_out != nullptr, "extract_v_interleaved_bf16: null pointer");
  const std::size_t out_bytes = static_cast<std::size_t>(tokens) * static_cast<std::size_t>(heads) *
                                static_cast<std::size_t>(head_dim) * sizeof(__nv_bfloat16);
  H3_CHECK(!h3::overlaps(qkv, 3u * out_bytes, v_out, out_bytes),
             "extract_v_interleaved_bf16: output overlaps input");

  if (head_dim == 128 && is_aligned16(qkv) && is_aligned16(v_out) && heads <= 16 * 65535) {
    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(h3::div_up(heads, 16)));
    extract_v_interleaved_vec8_d128_kernel<<<grid, k_block_threads, 0, stream>>>(
        reinterpret_cast<const uint4*>(qkv), reinterpret_cast<uint4*>(v_out), heads);
    CUDA_CHECK(cudaGetLastError());
    return;
  }

  const std::size_t total =
      static_cast<std::size_t>(tokens) * static_cast<std::size_t>(heads) * static_cast<std::size_t>(head_dim);
  extract_v_interleaved_bf16_kernel<<<checked_grid(total, k_block_threads, "extract_v_interleaved_bf16"),
                                      k_block_threads, 0, stream>>>(qkv, v_out, tokens, heads, head_dim);
  CUDA_CHECK(cudaGetLastError());
}

void split_qkv_norm_v_extract(const SplitQkvNormArgs& args, cudaStream_t stream) {
  H3_CHECK(args.tokens >= 0 && args.heads > 0 && args.head_dim > 0 && args.head_dim <= 256,
             "split_qkv_norm_v_extract: invalid dims");
  if (args.tokens == 0) return;
  H3_CHECK(args.qkv != nullptr && args.q_out != nullptr && args.k_out != nullptr && args.v_out != nullptr,
             "split_qkv_norm_v_extract: null pointer");
  const std::size_t out_bytes = static_cast<std::size_t>(args.tokens) * static_cast<std::size_t>(args.heads) *
                                static_cast<std::size_t>(args.head_dim) * sizeof(__nv_bfloat16);
  H3_CHECK(!h3::overlaps(args.qkv, 3u * out_bytes, args.q_out, out_bytes) &&
                 !h3::overlaps(args.qkv, 3u * out_bytes, args.k_out, out_bytes) &&
                 !h3::overlaps(args.qkv, 3u * out_bytes, args.v_out, out_bytes) &&
                 !h3::overlaps(args.q_out, out_bytes, args.k_out, out_bytes) &&
                 !h3::overlaps(args.q_out, out_bytes, args.v_out, out_bytes) &&
                 !h3::overlaps(args.k_out, out_bytes, args.v_out, out_bytes),
             "split_qkv_norm_v_extract: overlapping buffers");

  const bool fast_vec8 = (args.head_dim == 128) && is_aligned16(args.qkv) && is_aligned16(args.q_out) &&
                         is_aligned16(args.k_out) && is_aligned16(args.v_out) &&
                         (args.q_weight == nullptr || is_aligned16(args.q_weight)) &&
                         (args.k_weight == nullptr || is_aligned16(args.k_weight)) && (args.heads <= 16 * 65535);
  if (fast_vec8) {
    const dim3 grid(static_cast<unsigned>(args.tokens), static_cast<unsigned>(h3::div_up(args.heads, 16)));
    h3::kernels::dispatch_bool(args.weight_in_bf16, [&](auto w16_tag) {
      split_qkv_norm_vec8_d128_kernel<decltype(w16_tag)::value><<<grid, k_block_threads, 0, stream>>>(
          reinterpret_cast<const uint4*>(args.qkv), reinterpret_cast<const uint4*>(args.q_weight),
          reinterpret_cast<const uint4*>(args.k_weight), reinterpret_cast<uint4*>(args.q_out),
          reinterpret_cast<uint4*>(args.k_out), reinterpret_cast<uint4*>(args.v_out), args.heads, args.eps);
    });
    CUDA_CHECK(cudaGetLastError());
    return;
  }

  const int hidden = args.heads * args.head_dim;
  const long long in_rs = 3LL * hidden;
  const long long in_hs = 3LL * args.head_dim;
  rms_norm_heads({.in = args.qkv,
                  .out = args.q_out,
                  .weight = args.q_weight,
                  .tokens = args.tokens,
                  .heads = args.heads,
                  .head_dim = args.head_dim,
                  .in_row_stride = in_rs,
                  .in_head_stride = in_hs,
                  .out_row_stride = hidden,
                  .out_head_stride = args.head_dim,
                  .eps = args.eps,
                  .weight_in_bf16 = args.weight_in_bf16},
                 stream);
  rms_norm_heads({.in = args.qkv + args.head_dim,
                  .out = args.k_out,
                  .weight = args.k_weight,
                  .tokens = args.tokens,
                  .heads = args.heads,
                  .head_dim = args.head_dim,
                  .in_row_stride = in_rs,
                  .in_head_stride = in_hs,
                  .out_row_stride = hidden,
                  .out_head_stride = args.head_dim,
                  .eps = args.eps,
                  .weight_in_bf16 = args.weight_in_bf16},
                 stream);
  extract_v_interleaved_bf16(args.qkv, args.v_out, args.tokens, args.heads, args.head_dim, stream);
}

void add_r_embed(__nv_bfloat16* x, const __nv_bfloat16* table, const std::int32_t* token_ids, int fixed_id,
                 int tokens, int heads, int head_dim, long long row_stride, long long head_stride,
                 cudaStream_t stream) {
  H3_CHECK(tokens >= 0 && heads > 0 && head_dim > 0, "add_r_embed: invalid dims");
  if (tokens == 0) return;
  H3_CHECK(x != nullptr && table != nullptr, "add_r_embed: null pointer");
  H3_CHECK(token_ids != nullptr || fixed_id >= 0, "add_r_embed: negative fixed_id");

  const HeadStrides s = resolve_head_strides(row_stride, head_stride, heads, head_dim, "add_r_embed");
  if (head_dim == 128 && is_aligned16(x) && is_aligned16(table) && ((s.row & 7) == 0) && ((s.head & 7) == 0) &&
      heads <= 16 * 65535) {
    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(h3::div_up(heads, 16)));
    add_r_embed_vec8_d128_kernel<<<grid, k_block_threads, 0, stream>>>(
        reinterpret_cast<uint4*>(x), reinterpret_cast<const uint4*>(table), token_ids, fixed_id, heads, s.row >> 3,
        s.head >> 3);
    CUDA_CHECK(cudaGetLastError());
    return;
  }

  const std::size_t total =
      static_cast<std::size_t>(tokens) * static_cast<std::size_t>(heads) * static_cast<std::size_t>(head_dim);
  add_r_embed_kernel<<<checked_grid(total, k_block_threads, "add_r_embed"), k_block_threads, 0, stream>>>(
      x, table, token_ids, fixed_id, tokens, heads, head_dim, s.row, s.head);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace h3::vidu_s3::kernels
