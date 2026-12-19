#include "models/recavsr/finish/kernels.h"

#include "core/check.h"

#include <cuda_bf16.h>

namespace recavsr::finish {

namespace {

constexpr int k_block = 16;

__device__ inline std::uint8_t to_u8(float v) { return static_cast<std::uint8_t>(rintf(fminf(fmaxf(v, 0.f), 1.f) * 255.f)); }

template <class T>
__device__ inline float plane_value(const char* plane, std::size_t pitch, int x, int y) {
  return static_cast<float>(*reinterpret_cast<const T*>(plane + std::size_t(y) * pitch + std::size_t(x) * sizeof(T)));
}

template <>
__device__ inline float plane_value<__nv_bfloat16>(const char* plane, std::size_t pitch, int x, int y) {
  return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(plane + std::size_t(y) * pitch + std::size_t(x) * 2));
}

__global__ void to_rgba8_kernel(const char* src, PixelLayout layout, int src_height, std::size_t src_pitch, CropOrigin crop,
                                std::uint8_t* dst, int dst_width, int dst_height, std::size_t dst_pitch) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= dst_width || y >= dst_height) return;
  const int sx = x + crop.x;
  const int sy = y + crop.y;
  std::uint8_t rgb[3];
  if (layout == PixelLayout::rgb_u8_packed) {
    const char* p = src + std::size_t(sy) * src_pitch + std::size_t(sx) * 3;
    for (int c = 0; c < 3; ++c) rgb[c] = static_cast<std::uint8_t>(p[c]);
  } else if (layout == PixelLayout::rgb_bf16_nhwc_signed) {
    const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(src + std::size_t(sy) * src_pitch) + std::size_t(sx) * 3;
    for (int c = 0; c < 3; ++c) rgb[c] = to_u8(__bfloat162float(p[c]) * 0.5f + 0.5f);
  } else {
    const std::size_t plane_stride = src_pitch * std::size_t(src_height);
    for (int c = 0; c < 3; ++c) {
      const char* plane = src + std::size_t(c) * plane_stride;
      rgb[c] = to_u8(layout == PixelLayout::rgb_f32_planar ? plane_value<float>(plane, src_pitch, sx, sy)
                                                           : plane_value<__nv_bfloat16>(plane, src_pitch, sx, sy));
    }
  }
  const std::uint32_t word = std::uint32_t(rgb[0]) | (std::uint32_t(rgb[1]) << 8) | (std::uint32_t(rgb[2]) << 16) | 0xFF000000u;
  *reinterpret_cast<std::uint32_t*>(dst + std::size_t(y) * dst_pitch + std::size_t(x) * 4) = word;
}

__device__ inline float rounded(float v, float lo, float hi) { return fminf(fmaxf(rintf(v), lo), hi); }

__global__ void pq_to_p010_kernel(const char* src, std::size_t src_pitch, char* dst, std::size_t dst_pitch, int width, int height) {
  const int bx = blockIdx.x * blockDim.x + threadIdx.x;
  const int by = blockIdx.y * blockDim.y + threadIdx.y;
  if (bx >= width / 2 || by >= height / 2) return;
  constexpr float k_y_scale = static_cast<float>(876.0 / 1023.0);
  float sum[3] = {0.f, 0.f, 0.f};
  for (int dy = 0; dy < 2; ++dy) {
    const std::uint32_t* row = reinterpret_cast<const std::uint32_t*>(src + std::size_t(2 * by + dy) * src_pitch);
    std::uint16_t* y_row = reinterpret_cast<std::uint16_t*>(dst + std::size_t(2 * by + dy) * dst_pitch);
    for (int dx = 0; dx < 2; ++dx) {
      const std::uint32_t p = row[2 * bx + dx];
      const float r = float(p & 0x3FF);
      const float g = float((p >> 10) & 0x3FF);
      const float b = float((p >> 20) & 0x3FF);
      sum[0] += r;
      sum[1] += g;
      sum[2] += b;
      float y = fmaf(b, 0.0593f, fmaf(g, 0.6780f, __fmul_rn(r, 0.2627f)));
      y = rounded(__fadd_rn(__fmul_rn(y, k_y_scale), 64.f), 64.f, 940.f);
      y_row[2 * bx + dx] = static_cast<std::uint16_t>(int(y) << 6);
    }
  }
  const float rr = sum[0] * 0.25f;
  const float gg = sum[1] * 0.25f;
  const float bb = sum[2] * 0.25f;
  const float yy = __fadd_rn(__fadd_rn(__fmul_rn(0.2627f, rr), __fmul_rn(0.6780f, gg)), __fmul_rn(0.0593f, bb));
  const float u = rounded(__fadd_rn(__fmul_rn(__fadd_rn(bb, -yy), static_cast<float>(896.0 / 1023.0 / 1.8814)), 512.f), 64.f, 960.f);
  const float v = rounded(__fadd_rn(__fmul_rn(__fadd_rn(rr, -yy), static_cast<float>(896.0 / 1023.0 / 1.4746)), 512.f), 64.f, 960.f);
  std::uint16_t* uv = reinterpret_cast<std::uint16_t*>(dst + (std::size_t(height) + std::size_t(by)) * dst_pitch) + 2 * bx;
  uv[0] = static_cast<std::uint16_t>(int(u) << 6);
  uv[1] = static_cast<std::uint16_t>(int(v) << 6);
}

__global__ void rgba8_to_nv12_kernel(const char* src, std::size_t src_pitch, char* dst, std::size_t dst_pitch, int width, int height) {
  const int bx = blockIdx.x * blockDim.x + threadIdx.x;
  const int by = blockIdx.y * blockDim.y + threadIdx.y;
  if (bx >= width / 2 || by >= height / 2) return;
  float sum[3] = {0.f, 0.f, 0.f};
  for (int dy = 0; dy < 2; ++dy) {
    const std::uint8_t* row = reinterpret_cast<const std::uint8_t*>(src + std::size_t(2 * by + dy) * src_pitch);
    std::uint8_t* y_row = reinterpret_cast<std::uint8_t*>(dst + std::size_t(2 * by + dy) * dst_pitch);
    for (int dx = 0; dx < 2; ++dx) {
      const float r = row[4 * (2 * bx + dx)];
      const float g = row[4 * (2 * bx + dx) + 1];
      const float b = row[4 * (2 * bx + dx) + 2];
      sum[0] += r;
      sum[1] += g;
      sum[2] += b;
      y_row[2 * bx + dx] = static_cast<std::uint8_t>(rounded(16.f + (0.2126f * r + 0.7152f * g + 0.0722f * b) * (219.f / 255.f), 16.f, 235.f));
    }
  }
  const float rr = sum[0] * 0.25f;
  const float gg = sum[1] * 0.25f;
  const float bb = sum[2] * 0.25f;
  const float yy = 0.2126f * rr + 0.7152f * gg + 0.0722f * bb;
  const float u = rounded(128.f + (bb - yy) * (224.f / 255.f / 1.8556f), 16.f, 240.f);
  const float v = rounded(128.f + (rr - yy) * (224.f / 255.f / 1.5748f), 16.f, 240.f);
  std::uint8_t* uv = reinterpret_cast<std::uint8_t*>(dst + (std::size_t(height) + std::size_t(by)) * dst_pitch) + 2 * bx;
  uv[0] = static_cast<std::uint8_t>(u);
  uv[1] = static_cast<std::uint8_t>(v);
}

dim3 grid_for(int width, int height) { return dim3((width + k_block - 1) / k_block, (height + k_block - 1) / k_block); }

}  // namespace

void launch_to_rgba8(const void* src, PixelLayout layout, int src_height, std::size_t src_pitch_bytes, CropOrigin crop,
                     std::uint8_t* dst, int dst_width, int dst_height, std::size_t dst_pitch_bytes, cudaStream_t stream) {
  to_rgba8_kernel<<<grid_for(dst_width, dst_height), dim3(k_block, k_block), 0, stream>>>(
      static_cast<const char*>(src), layout, src_height, src_pitch_bytes, crop, dst, dst_width, dst_height, dst_pitch_bytes);
  CUDA_CHECK(cudaGetLastError());
}

void launch_pq_to_p010(const std::uint32_t* rgb10a2, std::size_t src_pitch_bytes, std::uint16_t* p010, std::size_t dst_pitch_bytes,
                       int width, int height, cudaStream_t stream) {
  pq_to_p010_kernel<<<grid_for(width / 2, height / 2), dim3(k_block, k_block), 0, stream>>>(
      reinterpret_cast<const char*>(rgb10a2), src_pitch_bytes, reinterpret_cast<char*>(p010), dst_pitch_bytes, width, height);
  CUDA_CHECK(cudaGetLastError());
}

void launch_rgba8_to_nv12(const std::uint8_t* rgba, std::size_t src_pitch_bytes, std::uint8_t* nv12, std::size_t dst_pitch_bytes, int width, int height,
                          cudaStream_t stream) {
  rgba8_to_nv12_kernel<<<grid_for(width / 2, height / 2), dim3(k_block, k_block), 0, stream>>>(reinterpret_cast<const char*>(rgba), src_pitch_bytes,
                                                                                               reinterpret_cast<char*>(nv12), dst_pitch_bytes, width, height);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace recavsr::finish
