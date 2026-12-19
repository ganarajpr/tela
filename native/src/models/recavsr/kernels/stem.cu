#include "models/recavsr/kernels/stem.h"

#include "core/check.h"
#include "kernels/common/reduce.cuh"
#include "kernels/linear/convrot.cuh"

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace tela::recavsr::kernels {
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

__global__ void __launch_bounds__(k_threads)
taps_rows_kernel(const bf16* __restrict__ taps, int first, int count, int out_ch, int in_ch, float* __restrict__ dst, std::int64_t n) {
  const std::int64_t i = std::int64_t(blockIdx.x) * k_threads + threadIdx.x;
  if (i >= n) return;
  const int c = int(i % in_ch);
  const std::int64_t r = i / in_ch;
  const int j = int(r % count), o = int(r / count);
  dst[i] = __bfloat162float(taps[((std::size_t(first) + j) * out_ch + o) * in_ch + c]);
}

struct TapLoad {
  const bf16* at[36];
  int channels;
  __device__ void operator()(int row, int col, float (&v)[16]) const {
    const int tap = col / channels;
    const bf16* p = at[tap] + std::size_t(row) * channels + (col - tap * channels);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint4 raw = reinterpret_cast<const uint4*>(p)[h];
      const auto* pair = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(pair[i]);
        v[8 * h + 2 * i] = f.x;
        v[8 * h + 2 * i + 1] = f.y;
      }
    }
  }
};

struct RowLoad {
  const float* w;
  int cols;
  __device__ void operator()(int row, int col, float (&v)[16]) const {
    const float4* p = reinterpret_cast<const float4*>(w + std::size_t(row) * cols + col);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float4 f = p[i];
      v[4 * i] = f.x, v[4 * i + 1] = f.y, v[4 * i + 2] = f.z, v[4 * i + 3] = f.w;
    }
  }
};

constexpr int k_quant_warps = 7;
constexpr int k_group = 256;

// One block per row: the row's 256-groups through the 16x16 Hadamard rotation (tela's int8 ConvRot), one absmax scale for
// the whole row, int8 codes. Two passes recompute the rotation instead of holding the row, so any length works.
template <class Load>
__global__ void __launch_bounds__(k_quant_warps * 32)
quantize_rotated_kernel(Load load, int cols, std::int8_t* __restrict__ codes, float* __restrict__ scale) {
  constexpr int half_warps = k_quant_warps * 2;
  __shared__ float warp_peak[k_quant_warps];
  __shared__ float scratch[half_warps * tela::linear::k_convrot_group16_smem_stride];
  const int row = int(blockIdx.x), warp = int(threadIdx.x) / 32, lane = int(threadIdx.x) % 32;
  const int sub = lane >> 4, t = lane & 15, hw = warp * 2 + sub, groups = cols / k_group;
  const unsigned half_mask = sub == 0 ? 0x0000ffffu : 0xffff0000u;
  float* sm = scratch + hw * tela::linear::k_convrot_group16_smem_stride;
  float peak = 0.f;
  for (int g = hw; g < groups; g += half_warps) {
    float v[16];
    load(row, g * k_group + 16 * t, v);
    tela::linear::rotate_group16(v, sm, t, half_mask);
#pragma unroll
    for (int j = 0; j < 16; ++j) peak = fmaxf(peak, fabsf(v[j]));
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, offset));
  if (lane == 0) warp_peak[warp] = peak;
  __syncthreads();
  for (int w = 0; w < k_quant_warps; ++w) peak = fmaxf(peak, warp_peak[w]);
  const float top = fmaxf(peak, 1e-30f), inverse = 127.f / top;
  if (threadIdx.x == 0) scale[row] = top / 127.f;
  for (int g = hw; g < groups; g += half_warps) {
    float v[16];
    load(row, g * k_group + 16 * t, v);
    tela::linear::rotate_group16(v, sm, t, half_mask);
    std::int8_t q[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) q[j] = static_cast<std::int8_t>(__float2int_rn(v[j] * inverse));
    *reinterpret_cast<uint4*>(codes + std::size_t(row) * cols + g * k_group + 16 * t) = *reinterpret_cast<const uint4*>(q);
  }
}

// One block per output pixel.
__global__ void __launch_bounds__(k_threads)
conv_finish_kernel(const float* __restrict__ acc, const bf16* __restrict__ product, int cols, int pitch, int channels, const bf16* __restrict__ bias,
                   const bf16* __restrict__ norm, float eps, Layout layout, int rows, bf16* __restrict__ out) {
  __shared__ float partial[k_threads / 32];
  const int pixel = int(blockIdx.x), y = pixel / cols, x = pixel % cols;
  const std::size_t cell = (std::size_t(y) * pitch + x) * channels;
  constexpr int k_max = 12;
  float v[k_max];
  float sum = 0.f;
#pragma unroll
  for (int j = 0; j < k_max; ++j) {
    const int ch = int(threadIdx.x) + j * k_threads;
    float sum_in = 0.f;
    if (ch < channels) {
      sum_in = (acc ? acc[cell + ch] : 0.f) + (product ? __bfloat162float(product[cell + ch]) : 0.f);
    }
    v[j] = ch < channels ? round_bf16(sum_in + __bfloat162float(bias[ch])) : 0.f;
    sum += v[j] * v[j];
  }
  sum = tela::kernels::block_reduce<k_threads>(sum, partial, tela::kernels::ReduceSum{});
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

// cv::resize INTER_LINEAR's source index and 11-bit weight for one output coordinate.
struct Tap {
  int at, next, weight;
};

__device__ __forceinline__ Tap linear_tap(int dst, double scale, int size) {
  const float f = float((dst + 0.5) * scale - 0.5);
  int at = int(floorf(f));
  float frac = f - float(at);
  if (at < 0) at = 0, frac = 0.f;
  if (at >= size - 1) at = size - 1, frac = 0.f;
  const int weight = __float2int_rn(frac * 2048.f);
  return {at, min(at + 1, size - 1), weight};
}

__device__ __forceinline__ int reflect(int i, int size) { return i < size ? i : 2 * (size - 1) - i; }

__global__ void __launch_bounds__(k_threads)
prepare_lq_kernel(const unsigned char* __restrict__ rgb, int valid, int in_h, int in_w, int out_h, int out_w,
                  int block, int height, int width, double scale_y, double scale_x, bf16* __restrict__ out,
                  std::int64_t n) {
  const std::int64_t i = std::int64_t(blockIdx.x) * k_threads + threadIdx.x;
  if (i >= n) return;
  const int x = int(i % width);
  const std::int64_t r = i / width;
  const int y = int(r % height);
  const int f = int(r / height);
  const int sy = reflect(y, out_h), sx = reflect(x, out_w);
  const Tap ty = linear_tap(sy, scale_y, in_h), tx = linear_tap(sx, scale_x, in_w);
  const unsigned char* frame = rgb + std::size_t(min(f, valid - 1)) * in_h * in_w * 3;
  const std::size_t plane = std::size_t(block) * height * width;
  for (int c = 0; c < 3; ++c) {
    const auto px = [&](int yy, int xx) { return int(frame[(std::size_t(yy) * in_w + xx) * 3 + c]); };
    const int top = px(ty.at, tx.at) * (2048 - tx.weight) + px(ty.at, tx.next) * tx.weight;
    const int bottom = px(ty.next, tx.at) * (2048 - tx.weight) + px(ty.next, tx.next) * tx.weight;
    const int v = int((std::int64_t(top) * (2048 - ty.weight) + std::int64_t(bottom) * ty.weight + (1 << 21)) >> 22);
    out[std::size_t(c) * plane + (std::size_t(f) * height + y) * width + x] = __float2bfloat16_rn(float(v) / 127.5f - 1.f);
  }
}

__device__ __forceinline__ uint4 philox(uint4 counter, uint2 key) {
#pragma unroll
  for (int round = 0; round < 10; ++round) {
    const unsigned hi0 = __umulhi(0xD2511F53u, counter.x), lo0 = 0xD2511F53u * counter.x;
    const unsigned hi1 = __umulhi(0xCD9E8D57u, counter.z), lo1 = 0xCD9E8D57u * counter.z;
    counter = make_uint4(hi1 ^ counter.y ^ key.x, lo1, hi0 ^ counter.w ^ key.y, lo0);
    key.x += 0x9E3779B9u;
    key.y += 0xBB67AE85u;
  }
  return counter;
}

__device__ __forceinline__ float2 box_muller(unsigned a, unsigned b) {
  const float u = (float(a >> 8) + 0.5f) * (1.f / 16777216.f);
  const float v = float(b >> 8) * (1.f / 16777216.f);
  const float radius = sqrtf(-2.f * logf(u));
  float s, c;
  sincospif(2.f * v, &s, &c);
  return make_float2(radius * c, radius * s);
}

__global__ void __launch_bounds__(k_threads)
gaussian_kernel(float* __restrict__ out, std::size_t count, unsigned long long seed, unsigned long long offset) {
  const std::size_t quad = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  const std::size_t base = quad * 4;
  if (base >= count) return;
  const unsigned long long ctr = offset / 4 + quad;
  const uint4 w = philox(make_uint4(unsigned(ctr), unsigned(ctr >> 32), 0u, 0u),
                         make_uint2(unsigned(seed), unsigned(seed >> 32)));
  const float2 a = box_muller(w.x, w.y), b = box_muller(w.z, w.w);
  const float z[4] = {a.x, a.y, b.x, b.y};
  for (int j = 0; j < 4 && base + j < count; ++j) out[base + j] = z[j];
}

__global__ void __launch_bounds__(k_threads)
to_rgb8_kernel(const bf16* __restrict__ frames, int height, int width, int out_h, int out_w,
               unsigned char* __restrict__ out, std::int64_t n) {
  const std::int64_t i = std::int64_t(blockIdx.x) * k_threads + threadIdx.x;
  if (i >= n) return;
  const int c = int(i % 3);
  const std::int64_t px = i / 3;
  const int x = int(px % out_w);
  const std::int64_t r = px / out_w;
  const int y = int(r % out_h), f = int(r / out_h);
  const float v = fminf(fmaxf(__bfloat162float(frames[((std::size_t(f) * height + y) * width + x) * 3 + c]), -1.f), 1.f);
  out[i] = static_cast<unsigned char>(rintf((v + 1.f) * 127.5f));
}

}

void prepare_lq(const unsigned char* rgb, int valid, int in_h, int in_w, int out_h, int out_w, int block, int height,
                int width, bf16* out, cudaStream_t stream) {
  if (valid < 1 || valid > block || out_h > height || out_w > width || 2 * out_h <= height || 2 * out_w <= width)
    throw std::invalid_argument("recavsr prepare_lq: bad geometry");
  const std::int64_t n = std::int64_t(block) * height * width;
  prepare_lq_kernel<<<blocks_for(n, k_threads), k_threads, 0, stream>>>(
      rgb, valid, in_h, in_w, out_h, out_w, block, height, width, double(in_h) / out_h, double(in_w) / out_w, out, n);
  CUDA_CHECK(cudaGetLastError());
}

void to_rgb8(const bf16* frames, int count, int height, int width, int out_h, int out_w, unsigned char* out,
             cudaStream_t stream) {
  if (out_h > height || out_w > width) throw std::invalid_argument("recavsr to_rgb8: crop larger than the frame");
  const std::int64_t n = std::int64_t(count) * out_h * out_w * 3;
  if (n == 0) return;
  to_rgb8_kernel<<<blocks_for(n, k_threads), k_threads, 0, stream>>>(frames, height, width, out_h, out_w, out, n);
  CUDA_CHECK(cudaGetLastError());
}

void gaussian(float* out, std::size_t count, unsigned long long seed, unsigned long long offset, cudaStream_t stream) {
  if (offset % 4) throw std::invalid_argument("recavsr gaussian: offset must be a multiple of 4");
  gaussian_kernel<<<blocks_for(std::int64_t((count + 3) / 4), k_threads), k_threads, 0, stream>>>(out, count, seed,
                                                                                                  offset);
  CUDA_CHECK(cudaGetLastError());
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
  conv_finish_kernel<<<unsigned(rows * cols), k_threads, 0, stream>>>(acc, nullptr, cols, pitch, channels, bias, norm, eps,
                                                                      layout, rows, out);
  CUDA_CHECK(cudaGetLastError());
}

void conv_finish_bf16(const bf16* product, int rows, int cols, int pitch, int channels, const bf16* bias,
                      const bf16* norm, float eps, Layout layout, bf16* out, cudaStream_t stream) {
  if (channels > 12 * k_threads || rows <= 0 || cols <= 0 || pitch < cols)
    throw std::invalid_argument("recavsr conv_finish: bad geometry");
  if (layout == Layout::stride2_phases && (rows % 2 || cols % 2))
    throw std::invalid_argument("recavsr conv_finish: stride-2 phases need an even grid");
  conv_finish_kernel<<<unsigned(rows * cols), k_threads, 0, stream>>>(nullptr, product, cols, pitch, channels, bias, norm,
                                                                      eps, layout, rows, out);
  CUDA_CHECK(cudaGetLastError());
}

void conv_finish_mixed(const float* acc, const bf16* product, int rows, int cols, int pitch, int channels, const bf16* bias,
                       const bf16* norm, float eps, Layout layout, bf16* out, cudaStream_t stream) {
  conv_finish_kernel<<<unsigned(rows * cols), k_threads, 0, stream>>>(acc, product, cols, pitch, channels, bias, norm, eps,
                                                                      layout, rows, out);
  CUDA_CHECK(cudaGetLastError());
}

void quantize_taps(const bf16* const* taps, int count, int channels, int rows, std::int8_t* codes, float* scale,
                   cudaStream_t stream) {
  if (channels % 16 != 0 || count < 1 || count > 36 || rows <= 0)
    throw std::invalid_argument("recavsr quantize_taps: bad geometry");
  TapLoad load{};
  for (int i = 0; i < count; ++i) load.at[i] = taps[i];
  load.channels = channels;
  quantize_rotated_kernel<<<unsigned(rows), k_quant_warps * 32, 0, stream>>>(load, count * channels, codes, scale);
  CUDA_CHECK(cudaGetLastError());
}

void quantize_rows(const float* w, int rows, int cols, std::int8_t* codes, float* scale, cudaStream_t stream) {
  if (cols % k_group != 0 || rows <= 0) throw std::invalid_argument("recavsr quantize_rows: bad geometry");
  quantize_rotated_kernel<<<unsigned(rows), k_quant_warps * 32, 0, stream>>>(RowLoad{w, cols}, cols, codes, scale);
  CUDA_CHECK(cudaGetLastError());
}

void taps_rows(const bf16* taps, int first, int count, int out_channels, int in_channels, float* dst,
               cudaStream_t stream) {
  const std::int64_t n = std::int64_t(out_channels) * count * in_channels;
  taps_rows_kernel<<<blocks_for(n, k_threads), k_threads, 0, stream>>>(taps, first, count, out_channels, in_channels, dst, n);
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
