#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace recavsr::finish {

enum class PixelLayout { rgb_u8_packed, rgb_f32_planar, rgb_bf16_planar, rgb_bf16_nhwc_signed };

struct CropOrigin {
  int x = 0;
  int y = 0;
};

// rgb_bf16_nhwc_signed is H x W x 3 interleaved bf16 in [-1,1] (the FlashDecoder output); the other float layouts hold [0,1] values, planar rows are `src_pitch_bytes` apart and planes `src_pitch_bytes * src_height`.
void launch_to_rgba8(const void* src, PixelLayout layout, int src_height, std::size_t src_pitch_bytes, CropOrigin crop,
                     std::uint8_t* dst, int dst_width, int dst_height, std::size_t dst_pitch_bytes,
                     cudaStream_t stream);

// Packed R10G10B10A2 PQ (BT.2020) to P010 BT.2020nc limited range, chroma averaged 2x2 before the matrix.
// The chroma plane starts at `p010 + dst_pitch_bytes * height`.
void launch_pq_to_p010(const std::uint32_t* rgb10a2, std::size_t src_pitch_bytes, std::uint16_t* p010,
                       std::size_t dst_pitch_bytes, int width, int height, cudaStream_t stream);

// 8-bit RGBA to NV12, BT.709 limited range, chroma averaged 2x2 before the matrix.
// The chroma plane starts at `nv12 + dst_pitch_bytes * height`.
void launch_rgba8_to_nv12(const std::uint8_t* rgba, std::size_t src_pitch_bytes, std::uint8_t* nv12, std::size_t dst_pitch_bytes, int width,
                          int height, cudaStream_t stream);

}  // namespace recavsr::finish
