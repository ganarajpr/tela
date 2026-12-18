#include "models/recavsr/kernels/stem.h"

#include "core/check.h"
#include "kernels/common/reduce.cuh"

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace h3::recavsr::kernels {
namespace {

using bf16 = __nv_bfloat16;

constexpr int k_threads = 256;
constexpr int k_unshuffle = 16;
constexpr int k_latent_channels = 48;
constexpr int k_patch = 192;

unsigned blocks_for(std::int64_t items, int per_block) {
  const std::int64_t blocks = (items + per_block - 1) / per_block;
  if (blocks <= 0 || blocks > 0x7fffffff) throw std::invalid_argument("recavsr stem: bad grid");
  return unsigned(blocks);
}

__device__ __forceinline__ float round_bf16(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

__global__ void __launch_bounds__(k_threads)
repack_kernel(const bf16* __restrict__ raw, int out_ch, int in_ch, int taps, bf16* __restrict__ out, std::int64_t n) {
  const std::int64_t i = std::int64_t(blockIdx.x) * k_threads + threadIdx.x;
  if (i >= n) return;
  const int tap = int(i % taps);
  const std::int64_t oc_ic = i / taps;
  out[std::int64_t(tap) * out_ch * in_ch + oc_ic] = raw[i];
}

// One thread per (padded cell, channel group of 16 consecutive pw).
__global__ void __launch_bounds__(k_threads)
unshuffle_kernel(const bf16* __restrict__ lq, int frames, int frame, int height, int width, bf16* __restrict__ out,
                 std::int64_t n) {
  const std::int64_t i = std::int64_t(blockIdx.x) * k_threads + threadIdx.x;
  if (i >= n) return;
  const int gw = width / k_unshuffle + 2;
  const int group = int(i % 48);  // c * 16 + ph
  const std::int64_t cell = i / 48;
  const int py = int(cell / gw), px = int(cell % gw);
  const int y = py - 1, x = px - 1;
  bf16* dst = out + cell * 768 + group * 16;
  const bool inside = y >= 0 && x >= 0 && y < height / k_unshuffle && x < width / k_unshuffle;
  if (!inside) {
    const uint4 zero = make_uint4(0, 0, 0, 0);
    reinterpret_cast<uint4*>(dst)[0] = zero;
    reinterpret_cast<uint4*>(dst)[1] = zero;
    return;
  }
  const int c = group / 16, ph = group % 16;
  const bf16* src = lq + ((std::size_t(c) * frames + frame) * height + (y * k_unshuffle + ph)) * width + x * k_unshuffle;
  reinterpret_cast<uint4*>(dst)[0] = reinterpret_cast<const uint4*>(src)[0];
  reinterpret_cast<uint4*>(dst)[1] = reinterpret_cast<const uint4*>(src)[1];
}

// One block per output pixel.
__global__ void __launch_bounds__(k_threads)
conv_finish_kernel(const float* __restrict__ acc, int cols, int pitch, int channels, const bf16* __restrict__ bias,
                   const bf16* __restrict__ norm, float eps, Layout layout, int rows, bf16* __restrict__ out) {
  __shared__ float partial[k_threads / 32];
  const int pixel = int(blockIdx.x), y = pixel / cols, x = pixel % cols;
  const float* a = acc + (std::size_t(y) * pitch + x) * channels;
  constexpr int k_max = 12;
  float v[k_max];
  float sum = 0.f;
#pragma unroll
  for (int j = 0; j < k_max; ++j) {
    const int ch = int(threadIdx.x) + j * k_threads;
    v[j] = ch < channels ? round_bf16(a[ch] + __bfloat162float(bias[ch])) : 0.f;
    sum += v[j] * v[j];
  }
  sum = h3::kernels::block_reduce<k_threads>(sum, partial, h3::kernels::ReduceSum{});
  const float inv = rsqrtf(sum / float(channels) + eps);
  bf16* dst;
  if (layout == Layout::tokens) {
    dst = out + std::size_t(pixel) * channels;
  } else {
    const int phase = (y & 1) * 2 + (x & 1);
    const int prow = rows / 2 + 2, pcol = cols / 2 + 1;
    dst = out + ((std::size_t(phase) * prow + (y >> 1) + 1) * pcol + (x >> 1) + 1) * channels;
  }
#pragma unroll
  for (int j = 0; j < k_max; ++j) {
    const int ch = int(threadIdx.x) + j * k_threads;
    if (ch >= channels) continue;
    const float n = round_bf16(v[j] * inv * __bfloat162float(norm[ch]));
    dst[ch] = __float2bfloat16_rn(n / (1.f + __expf(-n)));
  }
}

__global__ void __launch_bounds__(k_threads)
patchify_kernel(const void* __restrict__ latents, bool is_fp32, int frames, int height, int width, bf16* __restrict__ out,
                std::int64_t n) {
  const std::int64_t i = std::int64_t(blockIdx.x) * k_threads + threadIdx.x;
  if (i >= n) return;
  const int k = int(i % k_patch);
  const std::int64_t token = i / k_patch;
  const int hw = (height / 2) * (width / 2);
  const int f = int(token / hw), cell = int(token % hw);
  const int ty = cell / (width / 2), tx = cell % (width / 2);
  const int c = k / 4, ph = (k / 2) % 2, pw = k % 2;
  const std::size_t at = ((std::size_t(c) * frames + f) * height + 2 * ty + ph) * width + 2 * tx + pw;
  out[i] = is_fp32 ? __float2bfloat16_rn(static_cast<const float*>(latents)[at]) : static_cast<const bf16*>(latents)[at];
}

__global__ void __launch_bounds__(k_threads)
head_modulation_kernel(const bf16* __restrict__ table, const bf16* __restrict__ temb, int hidden, float* __restrict__ shift,
                       float* __restrict__ scale) {
  const int i = int(blockIdx.x) * k_threads + int(threadIdx.x);
  if (i >= hidden) return;
  const float t = __bfloat162float(temb[i]);
  shift[i] = round_bf16(__bfloat162float(table[i]) + t);
  scale[i] = round_bf16(1.f + round_bf16(__bfloat162float(table[hidden + i]) + t)) - 1.f;
}

__global__ void __launch_bounds__(k_threads)
residual_kernel(const bf16* __restrict__ prediction, const float* __restrict__ noise, int frames, int height, int width,
                float* __restrict__ result, int keep, bf16* __restrict__ recycle, std::int64_t n) {
  const std::int64_t i = std::int64_t(blockIdx.x) * k_threads + threadIdx.x;
  if (i >= n) return;
  const int x = int(i % width);
  const std::int64_t r = i / width;
  const int y = int(r % height);
  const std::int64_t r2 = r / height;
  const int f = int(r2 % frames), c = int(r2 / frames);
  const std::size_t token = (std::size_t(f) * (height / 2) + y / 2) * (width / 2) + x / 2;
  const float p = __bfloat162float(prediction[token * k_patch + ((y % 2) * 2 + x % 2) * k_latent_channels + c]);
  const float v = noise[i] - p;
  result[i] = v;
  const int kf = f - (frames - keep);
  if (kf >= 0) recycle[((std::size_t(c) * keep + kf) * height + y) * width + x] = __float2bfloat16_rn(v);
}

}

void repack_taps(const bf16* raw, int out_channels, int in_channels, int taps, bf16* out, cudaStream_t stream) {
  const std::int64_t n = std::int64_t(out_channels) * in_channels * taps;
  repack_kernel<<<blocks_for(n, k_threads), k_threads, 0, stream>>>(raw, out_channels, in_channels, taps, out, n);
  CUDA_CHECK(cudaGetLastError());
}

void unshuffle_pad(const bf16* lq, int frames, int frame, int height, int width, bf16* out, cudaStream_t stream) {
  if (height % (2 * k_unshuffle) || width % (2 * k_unshuffle) || frame < 0 || frame >= frames)
    throw std::invalid_argument("recavsr unshuffle: bad geometry");
  const std::int64_t cells = std::int64_t(height / k_unshuffle + 3) * (width / k_unshuffle + 2);
  unshuffle_kernel<<<blocks_for(cells * 48, k_threads), k_threads, 0, stream>>>(lq, frames, frame, height, width, out,
                                                                                cells * 48);
  CUDA_CHECK(cudaGetLastError());
}

void conv_finish(const float* acc, int rows, int cols, int pitch, int channels, const bf16* bias, const bf16* norm,
                 float eps, Layout layout, bf16* out, cudaStream_t stream) {
  if (channels > 12 * k_threads || rows <= 0 || cols <= 0 || pitch < cols)
    throw std::invalid_argument("recavsr conv_finish: bad geometry");
  if (layout == Layout::stride2_phases && (rows % 2 || cols % 2))
    throw std::invalid_argument("recavsr conv_finish: stride-2 phases need an even grid");
  conv_finish_kernel<<<unsigned(rows * cols), k_threads, 0, stream>>>(acc, cols, pitch, channels, bias, norm, eps, layout,
                                                                      rows, out);
  CUDA_CHECK(cudaGetLastError());
}

void patchify(const void* latents, bool is_fp32, int frames, int height, int width, bf16* out, cudaStream_t stream) {
  const std::int64_t n = std::int64_t(frames) * (height / 2) * (width / 2) * k_patch;
  patchify_kernel<<<blocks_for(n, k_threads), k_threads, 0, stream>>>(latents, is_fp32, frames, height, width, out, n);
  CUDA_CHECK(cudaGetLastError());
}

void head_modulation(const bf16* table, const bf16* temb, int hidden, float* shift, float* scale, cudaStream_t stream) {
  head_modulation_kernel<<<blocks_for(hidden, k_threads), k_threads, 0, stream>>>(table, temb, hidden, shift, scale);
  CUDA_CHECK(cudaGetLastError());
}

void residual(const bf16* prediction, const float* noise, int frames, int height, int width, float* result, int keep,
              bf16* recycle, cudaStream_t stream) {
  if (keep < 0 || keep > frames) throw std::invalid_argument("recavsr residual: bad keep");
  const std::int64_t n = std::int64_t(k_latent_channels) * frames * height * width;
  residual_kernel<<<blocks_for(n, k_threads), k_threads, 0, stream>>>(prediction, noise, frames, height, width, result,
                                                                      keep, recycle, n);
  CUDA_CHECK(cudaGetLastError());
}

}
