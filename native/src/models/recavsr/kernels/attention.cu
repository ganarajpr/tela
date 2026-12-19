#include "models/recavsr/kernels/attention.h"

#include "core/check.h"
#include "kernels/attn/common/ptx.cuh"
#include "kernels/common/launch.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace tela::recavsr::kernels {
namespace {

using bf16 = __nv_bfloat16;

constexpr int k_threads = 256;
constexpr int k_pairs = k_head_dim / 2;
constexpr float k_score_scale = float(0.08838834764831845 * 1.4426950408889634);

// One thread per 4 pairs: a 16-byte load and store of 8 bf16 of one head row.
constexpr int k_pairs_per_thread = 4;
constexpr int k_rope_vectors = k_pairs / k_pairs_per_thread;

__global__ void __launch_bounds__(k_threads)
rope_kernel(const bf16* __restrict__ x, bf16* __restrict__ out, int heads, const __grid_constant__ Frames frames,
            Rotate rotate, Rotary rotary, std::int64_t total) {
  const std::int64_t i = std::int64_t(blockIdx.x) * k_threads + threadIdx.x;
  if (i >= total) return;
  const int vec = int(i % k_rope_vectors);
  const std::int64_t head_row = i / k_rope_vectors;
  const int row = int(head_row / heads);
  const std::size_t base = std::size_t(head_row) * k_head_dim + 2 * k_pairs_per_thread * vec;
  uint4 raw = *reinterpret_cast<const uint4*>(x + base);
  auto* pair = reinterpret_cast<__nv_bfloat162*>(&raw);
  const int frame_at = frames.position[row / rotary.span] * (rotary.temporal_dim / 2);
  const std::size_t spatial_at = std::size_t(row % rotary.span) * k_head_dim;
#pragma unroll
  for (int j = 0; j < k_pairs_per_thread; ++j) {
    const int d = 2 * (k_pairs_per_thread * vec + j);
    float c = 1.f, s = 0.f;
    bool turn = false;
    if (d < rotary.temporal_dim) {
      if (rotate != Rotate::spatial) {
        c = rotary.temporal_cos[frame_at + d / 2];
        s = rotary.temporal_sin[frame_at + d / 2];
        turn = true;
      }
    } else if (rotate != Rotate::temporal) {
      c = rotary.spatial_cos[spatial_at + d];
      s = rotary.spatial_sin[spatial_at + d];
      turn = true;
    }
    if (!turn) continue;
    const float2 v = __bfloat1622float2(pair[j]);
    pair[j] = __floats2bfloat162_rn(__fsub_rn(__fmul_rn(v.x, c), __fmul_rn(v.y, s)),
                                    __fadd_rn(__fmul_rn(v.x, s), __fmul_rn(v.y, c)));
  }
  *reinterpret_cast<uint4*>(out + base) = raw;
}

// Tensor-core attention, flash-attention style: a CTA of 4 warps owns 64 queries of one head (an 8x8 token tile
// of one frame for the window, 64 consecutive rows for the dense cross-attention) and streams 64-key chunks
// through shared memory. S = QK^T and O += PV are bf16 mma.sync m16n8k16 with fp32 accumulators; P is rounded to
// bf16 before PV, the row sum stays fp32 (as the reference). Window keys are the union of the tile's windows on
// each plane; keys outside a query's own window are masked in registers.
constexpr float k_neg_inf = -std::numeric_limits<float>::infinity();
constexpr int k_tile_warps = 4;
constexpr int k_tile_threads = k_tile_warps * 32;
constexpr int k_tile_queries = 16 * k_tile_warps;
constexpr int k_tile_side = 8;
constexpr int k_chunk = 64;
constexpr int k_row_bytes = k_head_dim * 2;
constexpr int k_tile_bytes = k_chunk * k_row_bytes;
constexpr int k_smem_bytes = 3 * k_tile_bytes + k_chunk * int(sizeof(int2));
static_assert(k_tile_queries == k_tile_side * k_tile_side);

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

struct TileGeometry {
  // Window: the tile's token origin and the key region (all planes share it).
  int frame = 0, y0 = 0, x0 = 0;
  int r0 = 0, c0 = 0, region_rows = 0, region_cols = 0;
};

struct WindowSource {
  Planes planes;
  Window window;
  int frames;

  __device__ int tiles_x() const { return (window.width + k_tile_side - 1) / k_tile_side; }
  __device__ int tiles_y() const { return (window.height + k_tile_side - 1) / k_tile_side; }
  __device__ int top_of(int y) const { return min(max(y - window.rows / 2, 0), window.height - window.rows); }
  __device__ int left_of(int x) const { return min(max(x - window.cols / 2, 0), window.width - window.cols); }

  __device__ TileGeometry geometry(int tile) const {
    TileGeometry g;
    const int per_frame = tiles_x() * tiles_y();
    g.frame = tile / per_frame;
    const int cell = tile % per_frame;
    g.y0 = cell / tiles_x() * k_tile_side;
    g.x0 = cell % tiles_x() * k_tile_side;
    const int y1 = min(g.y0 + k_tile_side, window.height) - 1, x1 = min(g.x0 + k_tile_side, window.width) - 1;
    g.r0 = top_of(g.y0);
    g.c0 = left_of(g.x0);
    g.region_rows = top_of(y1) + window.rows - g.r0;
    g.region_cols = left_of(x1) + window.cols - g.c0;
    return g;
  }
  __device__ int chunks_per_plane(const TileGeometry& g) const {
    return (g.region_rows * g.region_cols + k_chunk - 1) / k_chunk;
  }
  __device__ int chunks(const TileGeometry& g) const { return planes.count * chunks_per_plane(g); }
  // Query i of the tile -> its token row, or -1 outside the grid.
  __device__ int query_row(const TileGeometry& g, int i) const {
    const int y = g.y0 + i / k_tile_side, x = g.x0 + i % k_tile_side;
    if (y >= window.height || x >= window.width) return -1;
    return (g.frame * window.height + y) * window.width + x;
  }
  // Key k of chunk j -> plane pointers and token, plus its (y, x) for the mask; token -1 = padding.
  __device__ int key_token(const TileGeometry& g, int j, int k, int& plane, int2& pos) const {
    const int cpp = chunks_per_plane(g);
    plane = j / cpp;
    const int r = (j % cpp) * k_chunk + k;
    if (r >= g.region_rows * g.region_cols) {
      pos = make_int2(-1 << 20, -1 << 20);
      return -1;
    }
    pos = make_int2(g.r0 + r / g.region_cols, g.c0 + r % g.region_cols);
    return pos.x * window.width + pos.y;
  }
  __device__ const bf16* keys(int plane) const { return planes.key[plane]; }
  __device__ const bf16* values(int plane) const { return planes.value[plane]; }
  // Query -> the key rows [x, y) and columns [z, w) its window covers.
  __device__ int4 bounds(const TileGeometry& g, int query) const {
    const int y = min(g.y0 + query / k_tile_side, window.height - 1), x = min(g.x0 + query % k_tile_side, window.width - 1);
    const int top = top_of(y), left = left_of(x);
    return make_int4(top, top + window.rows, left, left + window.cols);
  }
};

struct DenseSource {
  const bf16* key;
  const bf16* value;
  int rows, n;

  __device__ TileGeometry geometry(int tile) const {
    TileGeometry g;
    g.frame = tile;
    return g;
  }
  __device__ int chunks(const TileGeometry&) const { return (n + k_chunk - 1) / k_chunk; }
  __device__ int query_row(const TileGeometry& g, int i) const {
    const int row = g.frame * k_tile_queries + i;
    return row < rows ? row : -1;
  }
  __device__ int key_token(const TileGeometry&, int j, int k, int& plane, int2& pos) const {
    plane = 0;
    const int t = j * k_chunk + k;
    pos = make_int2(t < n ? 0 : -1, 0);
    return t < n ? t : -1;
  }
  __device__ const bf16* keys(int) const { return key; }
  __device__ const bf16* values(int) const { return value; }
  __device__ int4 bounds(const TileGeometry&, int) const { return make_int4(0, 0x7fffffff, 0, 0x7fffffff); }
};

// Issue the cp.async loads of chunk j's K or V rows (zero-filled padding); the K pass also records key positions.
template <class Source>
__device__ void load_chunk(const Source& src, const TileGeometry& g, int j, int head, int heads, bool is_key,
                           std::uint32_t dst, int2* positions) {
  const int tid = int(threadIdx.x);
#pragma unroll
  for (int i = 0; i < k_chunk * (k_row_bytes / 16) / k_tile_threads; ++i) {
    const int linear = tid + i * k_tile_threads;
    const int k = linear / (k_row_bytes / 16), c = linear % (k_row_bytes / 16);
    int plane;
    int2 pos;
    const int token = src.key_token(g, j, k, plane, pos);
    const bf16* base = is_key ? src.keys(plane) : src.values(plane);
    const bf16* from = base + (std::size_t(token < 0 ? 0 : token) * heads + head) * k_head_dim + c * 8;
    cp_async16_z(dst + swizzle_xor8(k, c, k_row_bytes), from, token < 0 ? 0 : 16);
    if (is_key && c == 0) positions[k] = pos;
  }
}

template <class Source>
__global__ void __launch_bounds__(k_tile_threads)
tile_kernel(const bf16* __restrict__ q, Source src, int heads, bf16* __restrict__ out) {
  extern __shared__ __align__(128) unsigned char smem[];
  const std::uint32_t sq = to_smem(smem), sk = sq + k_tile_bytes, sv = sk + k_tile_bytes;
  int2* positions = reinterpret_cast<int2*>(smem + 3 * k_tile_bytes);
  const int head = int(blockIdx.y), tid = int(threadIdx.x), warp = tid / 32, lane = tid % 32;
  const int gid = lane / 4, t4 = lane % 4;
  const TileGeometry g = src.geometry(int(blockIdx.x));
  const int chunks = src.chunks(g);

#pragma unroll
  for (int i = 0; i < k_tile_queries * (k_row_bytes / 16) / k_tile_threads; ++i) {
    const int linear = tid + i * k_tile_threads;
    const int r = linear / (k_row_bytes / 16), c = linear % (k_row_bytes / 16);
    const int row = src.query_row(g, r);
    const bf16* from = q + (std::size_t(row < 0 ? 0 : row) * heads + head) * k_head_dim + c * 8;
    cp_async16_z(sq + swizzle_xor8(r, c, k_row_bytes), from, row < 0 ? 0 : 16);
  }
  load_chunk(src, g, 0, head, heads, true, sk, positions);
  load_chunk(src, g, 0, head, heads, false, sv, positions);
  cp_commit();
  cp_wait<0>();
  __syncthreads();

  std::uint32_t qa[8][4];
#pragma unroll
  for (int kk = 0; kk < 8; ++kk)
    ldsm4(qa[kk], sq + swizzle_xor8(16 * warp + (lane & 15), 2 * kk + (lane >> 4), k_row_bytes));

  float o[16][4] = {};
  float m[2] = {k_neg_inf, k_neg_inf}, l[2] = {0.f, 0.f};
  const int q_lo = 16 * warp + gid, q_hi = q_lo + 8;
  const int4 reach[2] = {src.bounds(g, q_lo), src.bounds(g, q_hi)};

  for (int j = 0; j < chunks; ++j) {
    float s[8][4] = {};
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
#pragma unroll
      for (int nt = 0; nt < 8; nt += 2) {
        std::uint32_t b[4];
        ldsm4(b, sk + swizzle_xor8(nt * 8 + (lane & 7) + ((lane >> 4) << 3), 2 * kk + ((lane >> 3) & 1), k_row_bytes));
        mma_bf16(s[nt], qa[kk], b[0], b[1]);
        mma_bf16(s[nt + 1], qa[kk], b[2], b[3]);
      }
    }
    float top[2] = {m[0], m[1]};
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int2 key = positions[nt * 8 + 2 * t4 + (e & 1)];
        const int4 w = reach[e >> 1];
        const bool ok = key.x >= w.x && key.x < w.y && key.y >= w.z && key.y < w.w;
        s[nt][e] = ok ? s[nt][e] * k_score_scale : k_neg_inf;
        top[e >> 1] = fmaxf(top[e >> 1], s[nt][e]);
      }
    }
    __syncthreads();
    if (j + 1 < chunks) load_chunk(src, g, j + 1, head, heads, true, sk, positions);
    cp_commit();

#pragma unroll
    for (int h = 0; h < 2; ++h) {
      top[h] = fmaxf(top[h], __shfl_xor_sync(0xffffffffu, top[h], 1));
      top[h] = fmaxf(top[h], __shfl_xor_sync(0xffffffffu, top[h], 2));
    }
    cp_wait<1>();
    __syncthreads();
    float base[2], correction[2], sum[2] = {0.f, 0.f};
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      base[h] = top[h] == k_neg_inf ? 0.f : top[h];
      correction[h] = ex2(m[h] - base[h]);
      m[h] = top[h];
    }
    std::uint32_t pa[4][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const float p0 = ex2(s[nt][0] - base[0]), p1 = ex2(s[nt][1] - base[0]);
      const float p2 = ex2(s[nt][2] - base[1]), p3 = ex2(s[nt][3] - base[1]);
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
    for (int dt = 0; dt < 16; ++dt) {
      o[dt][0] *= correction[0], o[dt][1] *= correction[0];
      o[dt][2] *= correction[1], o[dt][3] *= correction[1];
    }
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
      for (int dp = 0; dp < 8; ++dp) {
        std::uint32_t b[4];
        ldsm4_t(b, sv + swizzle_xor8(16 * kk + (lane & 7) + (((lane >> 3) & 1) << 3), 2 * dp + (lane >> 4), k_row_bytes));
        mma_bf16(o[2 * dp], pa[kk], b[0], b[1]);
        mma_bf16(o[2 * dp + 1], pa[kk], b[2], b[3]);
      }
    }
    __syncthreads();
    if (j + 1 < chunks) load_chunk(src, g, j + 1, head, heads, false, sv, positions);
    cp_commit();
    cp_wait<1>();
    __syncthreads();
  }

#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int row = src.query_row(g, h == 0 ? q_lo : q_hi);
    if (row < 0) continue;
    const float inv = 1.f / fmaxf(l[h], 1e-20f);
    bf16* dst = out + (std::size_t(row) * heads + head) * k_head_dim + 2 * t4;
#pragma unroll
    for (int dt = 0; dt < 16; ++dt)
      *reinterpret_cast<__nv_bfloat162*>(dst + dt * 8) =
          __floats2bfloat162_rn(o[dt][2 * h] * inv, o[dt][2 * h + 1] * inv);
  }
}

template <class Source>
void launch_tiles(const bf16* q, const Source& src, int tiles, int heads, bf16* out, cudaStream_t stream) {
  tela::kernels::configure_smem<tile_kernel<Source>>(k_smem_bytes);
  tile_kernel<Source><<<dim3(unsigned(tiles), unsigned(heads)), k_tile_threads, k_smem_bytes, stream>>>(q, src, heads, out);
  CUDA_CHECK(cudaGetLastError());
}

__global__ void __launch_bounds__(k_threads)
widen_sum_kernel(const bf16* __restrict__ a, const bf16* __restrict__ b, int count, float* __restrict__ out) {
  const int i = int(blockIdx.x) * k_threads + int(threadIdx.x);
  if (i < count) out[i] = __bfloat162float(a[i]) + __bfloat162float(b[i]);
}

unsigned blocks_for(std::int64_t items, int per_block) {
  const std::int64_t blocks = (items + per_block - 1) / per_block;
  if (blocks > 0x7fffffff) throw std::invalid_argument("recavsr kernels: grid too large");
  return unsigned(blocks);
}

void require_rows(const void* p, const char* what) {
  if (p == nullptr || reinterpret_cast<std::uintptr_t>(p) % 16 != 0)
    throw std::invalid_argument(std::string("recavsr attention: ") + what + " must be non-null and 16-byte aligned");
}

}

void rope(const bf16* x, bf16* out, int heads, const Frames& frames, Rotate rotate, const Rotary& rotary,
          cudaStream_t stream) {
  if (heads <= 0 || frames.count <= 0 || frames.count > k_max_planes || rotary.span <= 0)
    throw std::invalid_argument("recavsr rope: bad geometry");
  require_rows(x, "rope input");
  require_rows(out, "rope output");
  if (rotate != Rotate::spatial) {
    for (int f = 0; f < frames.count; ++f)
      if (frames.position[f] < 0 || frames.position[f] >= rotary.temporal_window)
        throw std::invalid_argument("recavsr rope: temporal position outside the rolling window");
  }
  const std::int64_t total = std::int64_t(frames.count) * rotary.span * heads * k_rope_vectors;
  rope_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(x, out, heads, frames, rotate, rotary, total);
  CUDA_CHECK(cudaGetLastError());
}

void attend_window(const bf16* q, int frames, const Planes& planes, const Window& window, int heads, bf16* out,
                   cudaStream_t stream) {
  if (frames <= 0 || heads <= 0 || planes.count <= 0 || planes.count > k_max_planes)
    throw std::invalid_argument("recavsr attend_window: bad plane count");
  if (window.rows <= 0 || window.cols <= 0 || window.rows > window.height || window.cols > window.width)
    throw std::invalid_argument("recavsr attend_window: window must fit the token grid");
  require_rows(q, "q");
  require_rows(out, "out");
  for (int p = 0; p < planes.count; ++p) {
    require_rows(planes.key[p], "key plane");
    require_rows(planes.value[p], "value plane");
  }
  const int tiles = frames * ((window.height + k_tile_side - 1) / k_tile_side) * ((window.width + k_tile_side - 1) / k_tile_side);
  launch_tiles(q, WindowSource{planes, window, frames}, tiles, heads, out, stream);
}

void attend_dense(const bf16* q, int rows, const bf16* key, const bf16* value, int keys, int heads, bf16* out,
                  cudaStream_t stream) {
  if (rows <= 0 || keys <= 0 || heads <= 0) throw std::invalid_argument("recavsr attend_dense: bad geometry");
  require_rows(q, "q");
  require_rows(key, "key");
  require_rows(value, "value");
  require_rows(out, "out");
  launch_tiles(q, DenseSource{key, value, rows, keys}, (rows + k_tile_queries - 1) / k_tile_queries, heads, out, stream);
}

void widen_sum(const bf16* a, const bf16* b, int count, float* out, cudaStream_t stream) {
  if (count <= 0) return;
  widen_sum_kernel<<<blocks_for(count, k_threads), k_threads, 0, stream>>>(a, b, count, out);
  CUDA_CHECK(cudaGetLastError());
}

}
