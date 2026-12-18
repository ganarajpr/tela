#include "models/recavsr/kernels/attention.h"

#include "core/check.h"
#include "kernels/common/reduce.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace h3::recavsr::kernels {
namespace {

using bf16 = __nv_bfloat16;

constexpr int k_threads = 256;
constexpr int k_warps = 4;
constexpr int k_pairs = k_head_dim / 2;
constexpr unsigned k_all_lanes = 0xffffffffu;
constexpr float k_score_scale = float(0.08838834764831845 * 1.4426950408889634);

__device__ __forceinline__ float warp_max(float v) {
  return h3::kernels::block_reduce<32>(v, static_cast<float*>(nullptr), h3::kernels::ReduceMax{});
}

__device__ __forceinline__ float warp_sum(float v) {
  return h3::kernels::block_reduce<32>(v, static_cast<float*>(nullptr), h3::kernels::ReduceSum{});
}

__global__ void __launch_bounds__(k_threads)
rope_kernel(const bf16* __restrict__ x, bf16* __restrict__ out, int heads, Frames frames, Rotate rotate,
            Rotary rotary, std::int64_t total) {
  const std::int64_t i = std::int64_t(blockIdx.x) * k_threads + threadIdx.x;
  if (i >= total) return;
  const int pair = int(i % k_pairs);
  const std::int64_t head_row = i / k_pairs;
  const int row = int(head_row / heads);
  const int d = 2 * pair;
  const std::size_t at = std::size_t(head_row) * k_head_dim + d;
  const float e = __bfloat162float(x[at]), o = __bfloat162float(x[at + 1]);
  float c = 1.f, s = 0.f;
  bool turn = false;
  if (d < rotary.temporal_dim) {
    if (rotate != Rotate::spatial) {
      const int at_t = frames.position[row / rotary.span] * (rotary.temporal_dim / 2) + pair;
      c = rotary.temporal_cos[at_t];
      s = rotary.temporal_sin[at_t];
      turn = true;
    }
  } else if (rotate != Rotate::temporal) {
    const std::size_t at_s = std::size_t(row % rotary.span) * k_head_dim + d;
    c = rotary.spatial_cos[at_s];
    s = rotary.spatial_sin[at_s];
    turn = true;
  }
  const float ne = turn ? __fsub_rn(__fmul_rn(e, c), __fmul_rn(o, s)) : e;
  const float no = turn ? __fadd_rn(__fmul_rn(e, s), __fmul_rn(o, c)) : o;
  out[at] = __float2bfloat16_rn(ne);
  out[at + 1] = __float2bfloat16_rn(no);
}

struct WindowKeys {
  const Planes* planes;
  int width, cols, per_plane, top, left, heads, head;

  __device__ int count() const { return planes->count * per_plane; }
  __device__ std::size_t offset(int idx) const {
    const int r = idx % per_plane;
    const int ky = top + r / cols, kx = left + r % cols;
    return (std::size_t(ky) * width + kx) * heads * k_head_dim + std::size_t(head) * k_head_dim;
  }
  __device__ const bf16* key(int idx) const { return planes->key[idx / per_plane] + offset(idx); }
  __device__ const bf16* value(int idx) const { return planes->value[idx / per_plane] + offset(idx); }
};

struct DenseKeys {
  const bf16* keys;
  const bf16* values;
  int n, heads, head;

  __device__ int count() const { return n; }
  __device__ std::size_t offset(int idx) const { return (std::size_t(idx) * heads + head) * k_head_dim; }
  __device__ const bf16* key(int idx) const { return keys + offset(idx); }
  __device__ const bf16* value(int idx) const { return values + offset(idx); }
};

template <class Keys>
__device__ void attend_row(const bf16* __restrict__ q, const Keys& keys, bf16* __restrict__ out, float* qs) {
  const int lane = int(threadIdx.x) & 31;
  const uint2 qu = *reinterpret_cast<const uint2*>(q + lane * 4);
  const float2 q0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu.x));
  const float2 q1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu.y));
  qs[lane * 4 + 0] = q0.x;
  qs[lane * 4 + 1] = q0.y;
  qs[lane * 4 + 2] = q1.x;
  qs[lane * 4 + 3] = q1.y;
  __syncwarp();

  float m = -INFINITY, l = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
  const int n = keys.count();
  for (int base = 0; base < n; base += 32) {
    const int idx = base + lane;
    float score = -INFINITY;
    if (idx < n) {
      const uint4* row = reinterpret_cast<const uint4*>(keys.key(idx));
      float dot = 0.f;
#pragma unroll 4
      for (int c = 0; c < k_head_dim / 8; ++c) {
        const uint4 u = row[c];
        const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 f = __bfloat1622float2(h[j]);
          dot = fmaf(f.x, qs[c * 8 + 2 * j], dot);
          dot = fmaf(f.y, qs[c * 8 + 2 * j + 1], dot);
        }
      }
      score = dot * k_score_scale;
    }
    const float next = fmaxf(m, warp_max(score));
    const float p = idx < n ? exp2f(score - next) : 0.f;
    const float correction = exp2f(m - next);
    l = l * correction + warp_sum(p);
    const float p16 = __bfloat162float(__float2bfloat16_rn(p));
#pragma unroll
    for (int k = 0; k < 4; ++k) acc[k] *= correction;
    const int valid = min(32, n - base);
    for (int j = 0; j < valid; ++j) {
      const float pj = __shfl_sync(k_all_lanes, p16, j);
      const uint2 vu = *reinterpret_cast<const uint2*>(keys.value(base + j) + lane * 4);
      const float2 v0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vu.x));
      const float2 v1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vu.y));
      acc[0] = fmaf(pj, v0.x, acc[0]);
      acc[1] = fmaf(pj, v0.y, acc[1]);
      acc[2] = fmaf(pj, v1.x, acc[2]);
      acc[3] = fmaf(pj, v1.y, acc[3]);
    }
    m = next;
  }
  const float denominator = fmaxf(l, 1e-20f);
  __nv_bfloat162 lo = __floats2bfloat162_rn(__fdiv_rn(acc[0], denominator), __fdiv_rn(acc[1], denominator));
  __nv_bfloat162 hi = __floats2bfloat162_rn(__fdiv_rn(acc[2], denominator), __fdiv_rn(acc[3], denominator));
  uint2 packed;
  packed.x = *reinterpret_cast<const unsigned*>(&lo);
  packed.y = *reinterpret_cast<const unsigned*>(&hi);
  *reinterpret_cast<uint2*>(out + lane * 4) = packed;
}

__global__ void __launch_bounds__(k_warps * 32)
window_kernel(const bf16* __restrict__ q, int frames, Planes planes, Window window, int heads, bf16* __restrict__ out) {
  __shared__ float qs[k_warps][k_head_dim];
  const int warp = int(threadIdx.x) / 32;
  const std::int64_t span = std::int64_t(window.height) * window.width;
  const std::int64_t id = std::int64_t(blockIdx.x) * k_warps + warp;
  if (id >= frames * span * heads) return;
  const int head = int(id % heads);
  const std::int64_t row = id / heads;
  const int cell = int(row % span);
  const int y = cell / window.width, x = cell % window.width;
  const int top = min(max(y - window.rows / 2, 0), window.height - window.rows);
  const int left = min(max(x - window.cols / 2, 0), window.width - window.cols);
  const WindowKeys keys{&planes, window.width, window.cols, window.rows * window.cols, top, left, heads, head};
  const std::size_t at = std::size_t(id) * k_head_dim;
  attend_row(q + at, keys, out + at, qs[warp]);
}

__global__ void __launch_bounds__(k_warps * 32)
dense_kernel(const bf16* __restrict__ q, int rows, const bf16* __restrict__ key, const bf16* __restrict__ value,
             int keys, int heads, bf16* __restrict__ out) {
  __shared__ float qs[k_warps][k_head_dim];
  const int warp = int(threadIdx.x) / 32;
  const std::int64_t id = std::int64_t(blockIdx.x) * k_warps + warp;
  if (id >= std::int64_t(rows) * heads) return;
  const DenseKeys source{key, value, keys, heads, int(id % heads)};
  const std::size_t at = std::size_t(id) * k_head_dim;
  attend_row(q + at, source, out + at, qs[warp]);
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
  if (rotate != Rotate::spatial) {
    for (int f = 0; f < frames.count; ++f)
      if (frames.position[f] < 0 || frames.position[f] >= rotary.temporal_window)
        throw std::invalid_argument("recavsr rope: temporal position outside the rolling window");
  }
  const std::int64_t total = std::int64_t(frames.count) * rotary.span * heads * k_pairs;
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
  const std::int64_t warps = std::int64_t(frames) * window.height * window.width * heads;
  window_kernel<<<blocks_for(warps, k_warps), k_warps * 32, 0, stream>>>(q, frames, planes, window, heads, out);
  CUDA_CHECK(cudaGetLastError());
}

void attend_dense(const bf16* q, int rows, const bf16* key, const bf16* value, int keys, int heads, bf16* out,
                  cudaStream_t stream) {
  if (rows <= 0 || keys <= 0 || heads <= 0) throw std::invalid_argument("recavsr attend_dense: bad geometry");
  require_rows(q, "q");
  require_rows(key, "key");
  require_rows(value, "value");
  require_rows(out, "out");
  const std::int64_t warps = std::int64_t(rows) * heads;
  dense_kernel<<<blocks_for(warps, k_warps), k_warps * 32, 0, stream>>>(q, rows, key, value, keys, heads, out);
  CUDA_CHECK(cudaGetLastError());
}

void widen_sum(const bf16* a, const bf16* b, int count, float* out, cudaStream_t stream) {
  if (count <= 0) return;
  widen_sum_kernel<<<blocks_for(count, k_threads), k_threads, 0, stream>>>(a, b, count, out);
  CUDA_CHECK(cudaGetLastError());
}

}
