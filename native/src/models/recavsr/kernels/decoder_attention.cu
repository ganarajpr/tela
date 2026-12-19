#include "models/recavsr/kernels/decoder.h"

#include "core/check.h"
#include "kernels/attn/common/ptx.cuh"
#include "kernels/common/launch.cuh"
#include "models/recavsr/config.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace tela::recavsr::flash::kernels {
namespace {

using bf16 = __nv_bfloat16;

// A CTA owns a 4x8 token tile of one query frame and the four query heads of one key/value head: eight warps, each
// 16 queries (a 4x4 half of the tile) of one head. The keys of the tile's windows on a plane are one region of
// 27 rows x 31 columns, streamed as chunks of two region rows x 32 columns through double-buffered shared memory.
// S = QK^T and O += PV are bf16 mma.sync m16n8k16 with fp32 accumulators; P is rounded to bf16 before PV and the row
// sum stays fp32, as the reference. Keys outside a query's own half-open window or outside the grid are masked.
constexpr float k_neg_inf = -std::numeric_limits<float>::infinity();
constexpr int k_threads = 256;
constexpr int k_warps = k_threads / 32;
constexpr int k_group = heads / kv_heads;
constexpr int k_tile_rows = 4;
constexpr int k_tile_cols = 8;
constexpr int k_sub_cols = k_tile_cols / (k_warps / k_group);
constexpr int k_region_rows = k_tile_rows - 1 + window_rows;
constexpr int k_region_cols = 32;
constexpr int k_chunk_rows = 2;
constexpr int k_chunk = k_chunk_rows * k_region_cols;
constexpr int k_chunks_per_plane = (k_region_rows + k_chunk_rows - 1) / k_chunk_rows;
constexpr int k_row_bytes = head_dim * 2;
constexpr int k_tile_bytes = k_chunk * k_row_bytes;
constexpr int k_smem_bytes = 4 * k_tile_bytes;
constexpr int k_kv_row = kv_heads * head_dim;
constexpr float k_score_scale = float(0.125 * 1.4426950408889634);
static_assert(k_tile_cols - 1 + window_cols <= k_region_cols);
static_assert(k_sub_cols == 4 && head_dim == 64 && k_group == 4);
static_assert(k_chunk * k_row_bytes / 16 == 2 * k_threads);

using tela::attn::ptx::cp_async16_z;
using tela::attn::ptx::cp_commit;
using tela::attn::ptx::cp_wait;
using tela::attn::ptx::ex2;
using tela::attn::ptx::ldsm4;
using tela::attn::ptx::ldsm4_t;
using tela::attn::ptx::mma_bf16;
using tela::attn::ptx::pack_bf16;
using tela::attn::ptx::swizzle_xor8;
using tela::attn::ptx::to_smem;

struct Tile {
  int frame, y0, x0;
  int first_chunk, chunk_count;
};

__device__ __forceinline__ void load_chunk(const Window& window, const Tile& tile, int height, int width, int kv_head,
                                           int j, std::uint32_t k_dst, std::uint32_t v_dst) {
  const int plane = j / tile.chunk_count, chunk = tile.first_chunk + j % tile.chunk_count;
  const int group = plane / window.group_frames, in_group = plane % window.group_frames;
  const std::size_t plane_offset = std::size_t(in_group) * height * width * k_kv_row;
  const bf16* key = (group ? window.key[1] : window.key[0]) + plane_offset;
  const bf16* value = (group ? window.value[1] : window.value[0]) + plane_offset;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int seg = int(threadIdx.x) + i * k_threads;
    const int k = seg / (k_row_bytes / 16), c = seg % (k_row_bytes / 16);
    const int ky = tile.y0 - window_rows / 2 + chunk * k_chunk_rows + k / k_region_cols;
    const int kx = tile.x0 - window_cols / 2 + k % k_region_cols;
    const bool inside = ky >= 0 && ky < height && kx >= 0 && kx < width;
    const std::size_t at = (std::size_t(inside ? ky * width + kx : 0) * kv_heads + kv_head) * head_dim + c * 8;
    cp_async16_z(k_dst + swizzle_xor8(k, c, k_row_bytes), key + at, inside ? 16 : 0);
    cp_async16_z(v_dst + swizzle_xor8(k, c, k_row_bytes), value + at, inside ? 16 : 0);
  }
}

__global__ void __launch_bounds__(k_threads, 1)
attend_kernel(const bf16* __restrict__ q, Window window, int height, int width, int tiles_x, int tiles_per_frame,
              bf16* __restrict__ out) {
  extern __shared__ __align__(128) unsigned char smem[];
  const std::uint32_t base = to_smem(smem);
  const int tid = int(threadIdx.x), warp = tid / 32, lane = tid % 32;
  const int gid = lane / 4, t4 = lane % 4;
  const int kv_head = int(blockIdx.y), head = kv_head * k_group + warp % k_group, sub = warp / k_group;

  Tile tile;
  tile.frame = int(blockIdx.x) / tiles_per_frame;
  const int cell = int(blockIdx.x) % tiles_per_frame;
  tile.y0 = cell / tiles_x * k_tile_rows;
  tile.x0 = cell % tiles_x * k_tile_cols;
  const int row_lo_all = max(0, window_rows / 2 - tile.y0);
  const int row_hi_all = min(k_region_rows, height + window_rows / 2 - tile.y0);
  tile.first_chunk = row_lo_all / k_chunk_rows;
  tile.chunk_count = (row_hi_all + k_chunk_rows - 1) / k_chunk_rows - tile.first_chunk;
  const int total = window.planes * tile.chunk_count;

  load_chunk(window, tile, height, width, kv_head, 0, base, base + 2 * k_tile_bytes);
  cp_commit();

  const int dx = gid % 4, dx_abs = sub * k_sub_cols + dx;
  int dy[2], row_lo[2], row_span[2];
  std::uint32_t qa[4][4];
  bool inside[2];
  int token[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    dy[h] = 2 * h + gid / 4;
    const int qy = tile.y0 + dy[h], qx = tile.x0 + dx_abs;
    inside[h] = qy < height && qx < width;
    token[h] = tile.frame * height * width + qy * width + qx;
    row_lo[h] = max(dy[h], window_rows / 2 - tile.y0);
    row_span[h] = max(min(dy[h] + window_rows, height + window_rows / 2 - tile.y0) - row_lo[h], 0);
  }
#pragma unroll
  for (int kk = 0; kk < 4; ++kk)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int h = e % 2;
      qa[kk][e] = 0;
      if (inside[h])
        qa[kk][e] = *reinterpret_cast<const std::uint32_t*>(q + (std::size_t(token[h]) * heads + head) * head_dim + 16 * kk +
                                                             8 * (e / 2) + 2 * t4);
    }
  const int col_lo = max(dx_abs, window_cols / 2 - tile.x0);
  const int col_hi = min(dx_abs + window_cols, width + window_cols / 2 - tile.x0);
  unsigned col_mask = 0;
#pragma unroll
  for (int p = 0; p < 8; ++p) {
    const int kc = (p / 2) * 8 + 2 * t4 + p % 2;
    col_mask |= unsigned(kc >= col_lo && kc < col_hi) << p;
  }

  float o[8][4] = {};
  float m[2] = {k_neg_inf, k_neg_inf}, l[2] = {0.f, 0.f};

  for (int j = 0; j < total; ++j) {
    cp_wait<0>();
    __syncthreads();
    const int buf = j & 1;
    if (j + 1 < total) {
      const int next = (j + 1) & 1;
      load_chunk(window, tile, height, width, kv_head, j + 1, base + next * k_tile_bytes,
                 base + (2 + next) * k_tile_bytes);
    }
    cp_commit();
    const std::uint32_t sk = base + buf * k_tile_bytes, sv = base + (2 + buf) * k_tile_bytes;
    const int chunk = tile.first_chunk + j % tile.chunk_count;

#pragma unroll 1
    for (int half = 0; half < 2; ++half) {
      float s[4][4] = {};
#pragma unroll
      for (int kk = 0; kk < 4; ++kk)
#pragma unroll
        for (int nt = 0; nt < 4; nt += 2) {
          std::uint32_t b[4];
          ldsm4(b, sk + swizzle_xor8((half * 4 + nt) * 8 + (lane & 7) + ((lane >> 4) << 3), 2 * kk + ((lane >> 3) & 1),
                                     k_row_bytes));
          mma_bf16(s[nt], qa[kk], b[0], b[1]);
          mma_bf16(s[nt + 1], qa[kk], b[2], b[3]);
        }

      bool row_ok[2];
#pragma unroll
      for (int h = 0; h < 2; ++h) row_ok[h] = unsigned(chunk * k_chunk_rows + half - row_lo[h]) < unsigned(row_span[h]);
      float top[2] = {m[0], m[1]};
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const bool ok = row_ok[e / 2] && ((col_mask >> (nt * 2 + e % 2)) & 1u);
          s[nt][e] = ok ? s[nt][e] * k_score_scale : k_neg_inf;
          top[e / 2] = fmaxf(top[e / 2], s[nt][e]);
        }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        top[h] = fmaxf(top[h], __shfl_xor_sync(0xffffffffu, top[h], 1));
        top[h] = fmaxf(top[h], __shfl_xor_sync(0xffffffffu, top[h], 2));
      }
      float shift[2], correction[2], sum[2] = {0.f, 0.f};
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        shift[h] = top[h] == k_neg_inf ? 0.f : top[h];
        correction[h] = ex2(m[h] - shift[h]);
        m[h] = top[h];
      }
      std::uint32_t pa[2][4];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const float p0 = ex2(s[nt][0] - shift[0]), p1 = ex2(s[nt][1] - shift[0]);
        const float p2 = ex2(s[nt][2] - shift[1]), p3 = ex2(s[nt][3] - shift[1]);
        sum[0] += p0 + p1;
        sum[1] += p2 + p3;
        pa[nt / 2][(nt & 1) * 2 + 0] = pack_bf16(p0, p1);
        pa[nt / 2][(nt & 1) * 2 + 1] = pack_bf16(p2, p3);
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        sum[h] += __shfl_xor_sync(0xffffffffu, sum[h], 1);
        sum[h] += __shfl_xor_sync(0xffffffffu, sum[h], 2);
        l[h] = l[h] * correction[h] + sum[h];
      }
#pragma unroll
      for (int dt = 0; dt < 8; ++dt) {
        o[dt][0] *= correction[0], o[dt][1] *= correction[0];
        o[dt][2] *= correction[1], o[dt][3] *= correction[1];
      }
#pragma unroll
      for (int kk = 0; kk < 2; ++kk)
#pragma unroll
        for (int dp = 0; dp < 4; ++dp) {
          std::uint32_t b[4];
          ldsm4_t(b, sv + swizzle_xor8(16 * (half * 2 + kk) + (lane & 7) + (((lane >> 3) & 1) << 3), 2 * dp + (lane >> 4),
                                       k_row_bytes));
          mma_bf16(o[2 * dp], pa[kk], b[0], b[1]);
          mma_bf16(o[2 * dp + 1], pa[kk], b[2], b[3]);
        }
    }
  }

#pragma unroll
  for (int h = 0; h < 2; ++h) {
    if (!inside[h]) continue;
    const float inv = 1.f / fmaxf(l[h], 1e-20f);
    bf16* dst = out + (std::size_t(token[h]) * heads + head) * head_dim + 2 * t4;
#pragma unroll
    for (int dt = 0; dt < 8; ++dt)
      *reinterpret_cast<__nv_bfloat162*>(dst + dt * 8) = __floats2bfloat162_rn(o[dt][2 * h] * inv, o[dt][2 * h + 1] * inv);
  }
}

}

void attend(const bf16* q, int frames, const Window& window, int height, int width, bf16* out, cudaStream_t stream) {
  if (frames <= 0 || height <= 0 || width <= 0 || window.group_frames <= 0 || window.planes <= 0 ||
      window.planes > 2 * window.group_frames)
    throw std::invalid_argument("flash attend: bad geometry");
  require_aligned(q, "q");
  require_aligned(out, "out");
  const int groups = (window.planes + window.group_frames - 1) / window.group_frames;
  for (int g = 0; g < groups; ++g) {
    require_aligned(window.key[g], "key");
    require_aligned(window.value[g], "value");
  }
  const int tiles_x = (width + k_tile_cols - 1) / k_tile_cols, tiles_y = (height + k_tile_rows - 1) / k_tile_rows;
  const std::int64_t tiles = std::int64_t(frames) * tiles_x * tiles_y;
  if (tiles > 0x7fffffff) throw std::invalid_argument("flash attend: grid too large");
  tela::kernels::configure_smem<attend_kernel>(k_smem_bytes);
  attend_kernel<<<dim3(unsigned(tiles), kv_heads), k_threads, k_smem_bytes, stream>>>(q, window, height, width, tiles_x,
                                                                                    tiles_x * tiles_y, out);
  CUDA_CHECK(cudaGetLastError());
}

}
