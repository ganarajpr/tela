#include "models/recavsr/kernels/decoder.h"

#include "core/check.h"
#include "core/math.h"
#include "models/recavsr/config.h"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace tela::recavsr::flash::kernels {
namespace {

using bf16 = __nv_bfloat16;

constexpr int k_threads = 256;
constexpr int k_pairs = head_dim / 2;
constexpr int k_qkv_cols = dim + 2 * kv_heads * head_dim;
constexpr int k_gate_up_cols = 2 * ffn;
constexpr int k_group_cols = temporal_factor * stem_out;
constexpr int k_row_vecs = dim / 8;
constexpr int k_row_pixels = spatial_factor * pixel_channels / 8;

__device__ __forceinline__ float2 unpack2(std::uint32_t bits) {
  return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bits));
}

__device__ __forceinline__ std::uint32_t pack2(float lo, float hi) {
  const __nv_bfloat162 pair = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const std::uint32_t*>(&pair);
}

__device__ __forceinline__ float2 rotate_pair(const Rotary& rotary, int pair, int t, int y, int x, float even,
                                              float odd) {
  const float *cosine, *sine;
  int at;
  if (pair < rope_temporal_pairs) {
    cosine = rotary.temporal_cos, sine = rotary.temporal_sin;
    at = t * rope_temporal_pairs + pair;
  } else if (pair < rope_temporal_pairs + rope_height_pairs) {
    cosine = rotary.height_cos, sine = rotary.height_sin;
    at = y * rope_height_pairs + pair - rope_temporal_pairs;
  } else {
    cosine = rotary.width_cos, sine = rotary.width_sin;
    at = x * rope_width_pairs + pair - rope_temporal_pairs - rope_height_pairs;
  }
  const float c = cosine[at], s = sine[at];
  return make_float2(__fsub_rn(__fmul_rn(even, c), __fmul_rn(odd, s)),
                     __fadd_rn(__fmul_rn(even, s), __fmul_rn(odd, c)));
}

template <class T>
__global__ void __launch_bounds__(k_threads)
normalize_kernel(const T* __restrict__ in, int frame, int frames, int tokens, const bf16* __restrict__ mean,
                 const bf16* __restrict__ std, bf16* __restrict__ out) {
  const std::int64_t i = std::int64_t(blockIdx.x) * k_threads + threadIdx.x;
  if (i >= std::int64_t(latent_channels) * tokens) return;
  const int c = int(i / tokens), token = int(i % tokens);
  const float x = float(in[(std::int64_t(c) * frames + frame) * tokens + token]);
  const float scaled = __bfloat162float(__float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(x)) * __bfloat162float(std[c])));
  out[std::size_t(token) * latent_channels + c] = __float2bfloat16_rn(scaled + __bfloat162float(mean[c]));
}

__global__ void __launch_bounds__(k_threads)
unshuffle_kernel(const uint4* __restrict__ lq, int frames, int height, int width, uint4* __restrict__ out) {
  const int tokens = height * width;
  const std::int64_t i = std::int64_t(blockIdx.x) * k_threads + threadIdx.x;
  if (i >= std::int64_t(frames) * tokens * pixel_channels * spatial_factor) return;
  const int token = int(i % tokens);
  const std::int64_t rest = i / tokens;
  const int ci = int(rest % (pixel_channels * spatial_factor)), f = int(rest / (pixel_channels * spatial_factor));
  const int c = ci / spatial_factor, row = ci % spatial_factor, y = token / width, x = token % width;
  const std::int64_t plane_rows = std::int64_t(height) * spatial_factor;
  const std::int64_t src =
      (((std::int64_t(c) * frames + f) * plane_rows + y * spatial_factor + row) * width + x) * 2;
  const std::int64_t dst = (std::int64_t(f) * tokens + token) * (stem_in / 8) + (c * spatial_factor + row) * 2;
  out[dst] = lq[src];
  out[dst + 1] = lq[src + 1];
}

__global__ void __launch_bounds__(k_threads)
group_kernel(const uint4* __restrict__ features, int pad, int groups, int tokens, uint4* __restrict__ out) {
  const std::int64_t i = std::int64_t(blockIdx.x) * k_threads + threadIdx.x;
  if (i >= std::int64_t(groups) * tokens * temporal_factor) return;
  const int fr = int(i % temporal_factor);
  const std::int64_t gt = i / temporal_factor;
  const int token = int(gt % tokens), g = int(gt / tokens);
  const int src_frame = max(g * temporal_factor + fr - pad, 0);
  const std::int64_t src = (std::int64_t(src_frame) * tokens + token) * (stem_out / 8);
  const std::int64_t dst = gt * (k_group_cols / 8) + fr * (stem_out / 8);
#pragma unroll
  for (int v = 0; v < stem_out / 8; ++v) out[dst + v] = features[src + v];
}

__global__ void __launch_bounds__(k_threads)
rope_query_kernel(const bf16* __restrict__ qkv, int rows, int tokens, int first_position, Rotary rotary,
                  bf16* __restrict__ out) {
  const std::int64_t i = std::int64_t(blockIdx.x) * k_threads + threadIdx.x;
  if (i >= std::int64_t(rows) * heads * k_pairs) return;
  const int pair = int(i % k_pairs);
  const std::int64_t row_head = i / k_pairs;
  const int head = int(row_head % heads);
  const int row = int(row_head / heads);
  const int token = row % tokens;
  const int t = first_position + row / tokens;
  const std::size_t from = std::size_t(row) * k_qkv_cols + head * head_dim + 2 * pair;
  const float2 qv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qkv + from));
  const float2 r = rotate_pair(rotary, pair, t, token / rotary.width, token % rotary.width, qv.x, qv.y);
  *reinterpret_cast<__nv_bfloat162*>(out + std::size_t(row) * dim + head * head_dim + 2 * pair) =
      __floats2bfloat162_rn(r.x, r.y);
}

__global__ void __launch_bounds__(k_threads)
norm_kv_kernel(const bf16* __restrict__ qkv, int rows, const float* __restrict__ key_norm,
               const float* __restrict__ value_norm, float* __restrict__ key, bf16* __restrict__ value) {
  const std::int64_t warp = (std::int64_t(blockIdx.x) * k_threads + threadIdx.x) / 32;
  if (warp >= std::int64_t(rows) * kv_heads) return;
  const int lane = int(threadIdx.x) % 32, kv_head = int(warp % kv_heads);
  const std::size_t row = std::size_t(warp / kv_heads);
  const std::size_t base = row * k_qkv_cols + dim + kv_head * head_dim + 2 * lane;
  const float2 k = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qkv + base));
  const float2 v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qkv + base + kv_heads * head_dim));
  float ks = k.x * k.x + k.y * k.y, vs = v.x * v.x + v.y * v.y;
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    ks += __shfl_xor_sync(0xffffffffu, ks, d);
    vs += __shfl_xor_sync(0xffffffffu, vs, d);
  }
  const float ki = rsqrtf(ks / float(head_dim) + eps), vi = rsqrtf(vs / float(head_dim) + eps);
  const std::size_t at = std::size_t(warp) * head_dim + 2 * lane;
  *reinterpret_cast<float2*>(key + at) = make_float2(k.x * ki * key_norm[2 * lane], k.y * ki * key_norm[2 * lane + 1]);
  *reinterpret_cast<__nv_bfloat162*>(value + at) =
      __floats2bfloat162_rn(v.x * vi * value_norm[2 * lane], v.y * vi * value_norm[2 * lane + 1]);
}

__global__ void __launch_bounds__(k_threads)
rotate_keys_kernel(const float* __restrict__ key, int rows, int tokens, int first_position, Rotary rotary,
                   bf16* __restrict__ out) {
  const std::int64_t i = std::int64_t(blockIdx.x) * k_threads + threadIdx.x;
  if (i >= std::int64_t(rows) * kv_heads * k_pairs) return;
  const int pair = int(i % k_pairs);
  const std::int64_t row_head = i / k_pairs;
  const int row = int(row_head / kv_heads);
  const int token = row % tokens;
  const int t = first_position + row / tokens;
  const float2 kv = *reinterpret_cast<const float2*>(key + std::size_t(row_head) * head_dim + 2 * pair);
  const float2 r = rotate_pair(rotary, pair, t, token / rotary.width, token % rotary.width, kv.x, kv.y);
  *reinterpret_cast<__nv_bfloat162*>(out + std::size_t(row_head) * head_dim + 2 * pair) =
      __floats2bfloat162_rn(r.x, r.y);
}

__global__ void __launch_bounds__(k_threads)
swiglu_kernel(const uint4* __restrict__ gate_up, int rows, uint4* __restrict__ out) {
  constexpr int vecs = ffn / 8;
  const std::int64_t i = std::int64_t(blockIdx.x) * k_threads + threadIdx.x;
  if (i >= std::int64_t(rows) * vecs) return;
  const std::int64_t row = i / vecs;
  const int c = int(i % vecs);
  const uint4 g = gate_up[row * (k_gate_up_cols / 8) + c], u = gate_up[row * (k_gate_up_cols / 8) + vecs + c];
  const std::uint32_t gw[4] = {g.x, g.y, g.z, g.w}, uw[4] = {u.x, u.y, u.z, u.w};
  std::uint32_t o[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float2 gv = unpack2(gw[k]), uv = unpack2(uw[k]);
    const float a = __bfloat162float(__float2bfloat16_rn(gv.x / (1.f + expf(-gv.x))));
    const float b = __bfloat162float(__float2bfloat16_rn(gv.y / (1.f + expf(-gv.y))));
    o[k] = pack2(a * uv.x, b * uv.y);
  }
  out[i] = make_uint4(o[0], o[1], o[2], o[3]);
}

__global__ void __launch_bounds__(k_threads)
merge_kernel(const uint4* __restrict__ projected, const uint4* __restrict__ late, int tokens, uint4* __restrict__ out) {
  const std::int64_t i = std::int64_t(blockIdx.x) * k_threads + threadIdx.x;
  if (i >= std::int64_t(temporal_factor) * tokens * k_row_vecs) return;
  const int c = int(i % k_row_vecs);
  const std::int64_t row = i / k_row_vecs;
  const int token = int(row % tokens), f = int(row / tokens);
  const uint4 a = projected[std::int64_t(token) * (temporal_factor * k_row_vecs) + f * k_row_vecs + c], b = late[i];
  const std::uint32_t aw[4] = {a.x, a.y, a.z, a.w}, bw[4] = {b.x, b.y, b.z, b.w};
  std::uint32_t o[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float2 av = unpack2(aw[k]), bv = unpack2(bw[k]);
    o[k] = pack2(av.x + bv.x, av.y + bv.y);
  }
  out[i] = make_uint4(o[0], o[1], o[2], o[3]);
}

__global__ void __launch_bounds__(k_threads)
shuffle_kernel(const uint4* __restrict__ pixels, int frames, int height, int width, bf16* __restrict__ out) {
  const int tokens = height * width;
  const std::int64_t i = std::int64_t(blockIdx.x) * k_threads + threadIdx.x;
  if (i >= std::int64_t(frames) * tokens * spatial_factor) return;
  const int token = int(i % tokens);
  const std::int64_t rest = i / tokens;
  const int row = int(rest % spatial_factor), f = int(rest / spatial_factor);
  const int y = token / width, x = token % width;
  const std::int64_t src = (std::int64_t(f) * tokens + token) * (spatial_out / 8);
  alignas(16) bf16 pixel[spatial_factor * pixel_channels];
#pragma unroll
  for (int c = 0; c < pixel_channels; ++c)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint4 v = pixels[src + (c * spatial_factor + row) * 2 + h];
      const bf16* lane = reinterpret_cast<const bf16*>(&v);
#pragma unroll
      for (int e = 0; e < 8; ++e)
        pixel[(h * 8 + e) * pixel_channels + c] = __float2bfloat16_rn(fminf(fmaxf(__bfloat162float(lane[e]), -1.f), 1.f));
    }
  const std::int64_t dst =
      ((std::int64_t(f) * height * spatial_factor + y * spatial_factor + row) * width * spatial_factor +
       std::int64_t(x) * spatial_factor) * pixel_channels / 8;
  uint4* out_vec = reinterpret_cast<uint4*>(out);
#pragma unroll
  for (int v = 0; v < k_row_pixels; ++v) out_vec[dst + v] = reinterpret_cast<const uint4*>(pixel)[v];
}

}

void require_aligned(const void* p, const char* what) {
  if (p == nullptr || reinterpret_cast<std::uintptr_t>(p) % 16 != 0)
    throw std::invalid_argument(std::string("flash decoder: ") + what + " must be non-null and 16-byte aligned");
}

void normalize_latent(const void* latents, Latent type, int frame, int frames, int tokens, const bf16* mean,
                      const bf16* std, bf16* out, cudaStream_t stream) {
  if (frame < 0 || frame >= frames || tokens <= 0) throw std::invalid_argument("flash normalize_latent: bad geometry");
  const std::int64_t items = std::int64_t(latent_channels) * tokens;
  if (type == Latent::f32)
    normalize_kernel<float><<<blocks_for(items, k_threads), k_threads, 0, stream>>>(static_cast<const float*>(latents), frame,
                                                                         frames, tokens, mean, std, out);
  else
    normalize_kernel<bf16><<<blocks_for(items, k_threads), k_threads, 0, stream>>>(static_cast<const bf16*>(latents), frame,
                                                                        frames, tokens, mean, std, out);
  CUDA_CHECK(cudaGetLastError());
}

void unshuffle_pixels(const bf16* lq, int frames, int height, int width, bf16* out, cudaStream_t stream) {
  if (frames <= 0 || height <= 0 || width <= 0) throw std::invalid_argument("flash unshuffle_pixels: bad geometry");
  require_aligned(lq, "lq");
  require_aligned(out, "packed pixels");
  const std::int64_t items = std::int64_t(frames) * height * width * pixel_channels * spatial_factor;
  unshuffle_kernel<<<blocks_for(items, k_threads), k_threads, 0, stream>>>(reinterpret_cast<const uint4*>(lq), frames, height,
                                                                width, reinterpret_cast<uint4*>(out));
  CUDA_CHECK(cudaGetLastError());
}

void group_frames(const bf16* features, int frames, int pad, int groups, int tokens, bf16* out, cudaStream_t stream) {
  if (groups <= 0 || tokens <= 0 || pad < 0 || groups * temporal_factor != frames + pad)
    throw std::invalid_argument("flash group_frames: bad geometry");
  require_aligned(features, "features");
  require_aligned(out, "grouped features");
  const std::int64_t items = std::int64_t(groups) * tokens * temporal_factor;
  group_kernel<<<blocks_for(items, k_threads), k_threads, 0, stream>>>(reinterpret_cast<const uint4*>(features), pad, groups,
                                                            tokens, reinterpret_cast<uint4*>(out));
  CUDA_CHECK(cudaGetLastError());
}

void rope_query(const bf16* qkv, int frames, int first_position, const Rotary& rotary, bf16* out, cudaStream_t stream) {
  if (frames <= 0 || first_position < 0 || rotary.width <= 0) throw std::invalid_argument("flash rope_query: bad geometry");
  const int tokens = rotary.height * rotary.width;
  const int rows = frames * tokens;
  rope_query_kernel<<<blocks_for(std::int64_t(rows) * heads * k_pairs, k_threads), k_threads, 0, stream>>>(qkv, rows, tokens,
                                                                                               first_position, rotary, out);
  CUDA_CHECK(cudaGetLastError());
}

void norm_keys_values(const bf16* qkv, int rows, const float* key_norm, const float* value_norm, float* key, bf16* value,
                      cudaStream_t stream) {
  if (rows <= 0) throw std::invalid_argument("flash norm_keys_values: bad geometry");
  norm_kv_kernel<<<blocks_for(std::int64_t(rows) * kv_heads * 32, k_threads), k_threads, 0, stream>>>(qkv, rows, key_norm,
                                                                                         value_norm, key, value);
  CUDA_CHECK(cudaGetLastError());
}

void rotate_keys(const float* key, int frames, int first_position, const Rotary& rotary, bf16* out, cudaStream_t stream) {
  if (frames <= 0 || first_position < 0 || rotary.width <= 0) throw std::invalid_argument("flash rotate_keys: bad geometry");
  const int tokens = rotary.height * rotary.width;
  const int rows = frames * tokens;
  rotate_keys_kernel<<<blocks_for(std::int64_t(rows) * kv_heads * k_pairs, k_threads), k_threads, 0, stream>>>(
      key, rows, tokens, first_position, rotary, out);
  CUDA_CHECK(cudaGetLastError());
}

void swiglu(const bf16* gate_up, int rows, bf16* out, cudaStream_t stream) {
  if (rows <= 0) throw std::invalid_argument("flash swiglu: bad geometry");
  require_aligned(gate_up, "gate_up");
  require_aligned(out, "swiglu out");
  swiglu_kernel<<<blocks_for(std::int64_t(rows) * (ffn / 8), k_threads), k_threads, 0, stream>>>(
      reinterpret_cast<const uint4*>(gate_up), rows, reinterpret_cast<uint4*>(out));
  CUDA_CHECK(cudaGetLastError());
}

void merge_temporal(const bf16* projected, const bf16* late, int tokens, bf16* out, cudaStream_t stream) {
  if (tokens <= 0) throw std::invalid_argument("flash merge_temporal: bad geometry");
  require_aligned(projected, "projected");
  require_aligned(late, "late");
  require_aligned(out, "merged");
  merge_kernel<<<blocks_for(std::int64_t(temporal_factor) * tokens * k_row_vecs, k_threads), k_threads, 0, stream>>>(
      reinterpret_cast<const uint4*>(projected), reinterpret_cast<const uint4*>(late), tokens,
      reinterpret_cast<uint4*>(out));
  CUDA_CHECK(cudaGetLastError());
}

void shuffle_pixels(const bf16* pixels, int frames, int height, int width, bf16* out, cudaStream_t stream) {
  if (frames <= 0 || height <= 0 || width <= 0) throw std::invalid_argument("flash shuffle_pixels: bad geometry");
  require_aligned(pixels, "pixels");
  require_aligned(out, "frames");
  const std::int64_t items = std::int64_t(frames) * height * width * spatial_factor;
  shuffle_kernel<<<blocks_for(items, k_threads), k_threads, 0, stream>>>(reinterpret_cast<const uint4*>(pixels), frames, height,
                                                              width, out);
  CUDA_CHECK(cudaGetLastError());
}

}
