#pragma once

#include "core/check.h"
#include "core/math.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/launch.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/linear/w4a8_signmag_common.cuh"
#include "kernels/moe/moe.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>

namespace tela::kernels::moe::detail {

enum class GemmDir : std::uint8_t { up, down };

inline constexpr int k_tn = 128;
inline constexpr int k_nt = 256;
inline constexpr int k_bf16_bk = 64;
inline constexpr int k_i8_bk = 64;
inline constexpr int k_sm_bk = 128;
inline constexpr int k_sm_wstride = 80;

__device__ __forceinline__ float gelu_exact_f32(float x) {
  constexpr float k_inv_sqrt2 = 0.70710678118654752440f;
  return 0.5f * x * (1.0f + erff(x * k_inv_sqrt2));
}

__device__ __forceinline__ std::uint32_t swizzle64_i8(int r, int c) {
  return static_cast<std::uint32_t>(r * 64 + ((c ^ ((r >> 1) & 3)) << 4));
}

template <GemmDir k_dir>
__device__ __forceinline__ void store_pair_out(__nv_bfloat16* out, int pb, int row, int r_idx, int r_count, int ne,
                                               int col0, float c0, float c1, const RouteWork& work, bool u32_ok) {
  if constexpr (k_dir == GemmDir::up) {
    const int stride = r_count * ne;
    __nv_bfloat16* dst = out + static_cast<std::size_t>(pb + row) * stride + r_idx * ne + col0;
    linear::w4a8_signmag::store_bf16_pair(dst, col0, ne, gelu_exact_f32(c0), gelu_exact_f32(c1), u32_ok);
  } else {
    const int dst_row = work.pair_dst[pb + row];
    __nv_bfloat16* dst = out + static_cast<std::size_t>(dst_row) * ne + col0;
    linear::w4a8_signmag::store_bf16_pair(dst, col0, ne, c0, c1, u32_ok);
  }
}

__device__ __forceinline__ void store_swiglu7_pair(__nv_bfloat16* out, int pb, int row, int r_idx, int r_count, int ne,
                                                   int col0, float g0, float u0, float g1, float u1, bool u32_ok) {
  const int stride = r_count * ne;
  __nv_bfloat16* dst = out + static_cast<std::size_t>(pb + row) * stride + r_idx * ne + col0;
  linear::w4a8_signmag::store_bf16_pair(dst, col0, ne, swiglu7_f32(g0, u0), swiglu7_f32(g1, u1), u32_ok);
}

struct GroupedLaunch {
  const ExpertWeight* weight = nullptr;
  const __nv_bfloat16* x = nullptr;
  std::int64_t pairs = 0;
  std::size_t x_bytes = 0;
  std::size_t out_bytes = 0;
  const RouteWork* work = nullptr;
  __nv_bfloat16* out = nullptr;
  void* workspace = nullptr;
  int tr = 0;
  int row_tiles = 0;
  int grid_x = 0;
  int r_count = 0;
  int in_row_stride = 0;
  cudaStream_t stream = nullptr;
  const char* tag = nullptr;
};

struct GateUpLaunch {
  const ExpertWeight* gate = nullptr;
  const ExpertWeight* up = nullptr;
  const __nv_bfloat16* x = nullptr;
  std::int64_t pairs = 0;
  std::size_t x_bytes = 0;
  std::size_t out_bytes = 0;
  const RouteWork* work = nullptr;
  __nv_bfloat16* act = nullptr;
  void* workspace = nullptr;
  int row_tiles = 0;
  unsigned grid_x = 0;
  unsigned grid_y = 0;
  int r_count = 0;
  int in_row_stride = 0;
  cudaStream_t stream = nullptr;
  const char* tag = nullptr;
};

void launch_bf16_grouped(GemmDir dir, const GroupedLaunch& a);
void launch_bf16_gate_up(const GateUpLaunch& a);
void launch_int8_grouped(GemmDir dir, const GroupedLaunch& a);
void launch_int8_gate_up(const GateUpLaunch& a);
void launch_signmag_grouped(GemmDir dir, const GroupedLaunch& a);
void launch_signmag_gate_up(const GateUpLaunch& a);

namespace {
template <bool k_gather, int k_group_size>
__global__ void __launch_bounds__(256)
quantize_grouped_tile_kernel(const __nv_bfloat16* __restrict__ x, const float* __restrict__ inv_smooth,
                             RouteWork work, std::int8_t* __restrict__ q_out, float* __restrict__ s_out,
                             int total_pairs, int cols, int padded_cols, int in_row_stride, int r_count,
                             bool row_sharded) {
  const int tile_idx = static_cast<int>(blockIdx.x);
  if (tile_idx >= *work.tiles_n) return;

  const TileDesc tile = work.tiles[tile_idx];
  const int r_idx = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int inv_rank = row_sharded ? r_idx : 0;
  const float* inv_e = inv_smooth
                           ? (inv_smooth + (static_cast<std::size_t>(inv_rank) * work.shape.experts + tile.expert) *
                                               padded_cols)
                           : nullptr;
  const int x_stride = k_gather ? in_row_stride : (row_sharded ? (r_count * cols) : cols);
  const int x_col_off = (!k_gather && row_sharded) ? (r_idx * cols) : 0;

  for (int row = warp; row < tile.pairs; row += 8) {
    const int p = tile.pair_begin + row;
    const int src_row = k_gather ? work.pair_token[p] : p;
    const __nv_bfloat16* x_row = x + static_cast<std::size_t>(src_row) * x_stride + x_col_off;
    const std::size_t dst_row = static_cast<std::size_t>(r_idx) * total_pairs + p;
    std::int8_t* q_row = q_out + dst_row * padded_cols;

    if constexpr (k_group_size == 0) {
      float amax = 0.0f;
      for (int col = lane; col < cols; col += 32) {
        const float v = __bfloat162float(x_row[col]) * (inv_e ? __ldg(inv_e + col) : 1.0f);
        amax = fmaxf(amax, fabsf(v));
      }
      amax = warp_reduce_max(amax);
      const float scale = fmaxf(amax, 1.0e-8f) * (1.0f / 127.0f);
      if (lane == 0) s_out[dst_row] = scale;

      for (int col = lane; col < cols; col += 32) {
        const float v = __bfloat162float(x_row[col]) * (inv_e ? __ldg(inv_e + col) : 1.0f);
        q_row[col] = linear::w4a8_signmag::quant_f32_to_i8(v, scale);
      }
      for (int col = cols + lane; col < padded_cols; col += 32) q_row[col] = 0;
    } else {
      constexpr int k_per_lane = k_group_size / 32;
      const int groups = padded_cols / k_group_size;
      float* s_row = s_out + dst_row * groups;
      for (int gr = 0; gr < groups; ++gr) {
        float vals[k_per_lane];
        float amax = 0.0f;
#pragma unroll
        for (int j = 0; j < k_per_lane; ++j) {
          const int col = gr * k_group_size + j * 32 + lane;
          const float v = (col < cols) ? (__bfloat162float(x_row[col]) * (inv_e ? __ldg(inv_e + col) : 1.0f)) : 0.0f;
          vals[j] = v;
          amax = fmaxf(amax, fabsf(v));
        }
        amax = warp_reduce_max(amax);
        const float scale = fmaxf(amax, 1.0e-6f) * (1.0f / 127.0f);
        if (lane == 0) s_row[gr] = scale;
#pragma unroll
        for (int j = 0; j < k_per_lane; ++j) {
          const int col = gr * k_group_size + j * 32 + lane;
          q_row[col] = (col < cols) ? linear::w4a8_signmag::quant_f32_to_i8(vals[j], scale) : 0;
        }
      }
    }
  }
}
}  // namespace

}  // namespace tela::kernels::moe::detail
