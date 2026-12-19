#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace tela::recavsr::kernels {

// The DiT's input side (LQ causal convolutions, patch embedding) and output head, as layout and epilogue kernels;
// the convolutions themselves are per-tap GEMMs over a zero-padded channel-last grid (see lq.cpp).

// Layout: [Cout, Cin, taps] -> [taps, Cout, Cin].
void repack_taps(const __nv_bfloat16* raw, int out_channels, int in_channels, int taps, __nv_bfloat16* out,
                 cudaStream_t stream);

// Layout: one RGB frame of the LQ block ([3, frames, height, width], frame `frame`) -> a 16x16 pixel unshuffle, channel
// c * 256 + ph * 16 + pw, on a grid padded by one zero cell all round: [(height/16 + 3) * (width/16 + 2), 768].
// The extra bottom row keeps the last tap's GEMM rows in bounds.
void unshuffle_pad(const __nv_bfloat16* lq, int frames, int frame, int height, int width, __nv_bfloat16* out,
                   cudaStream_t stream);

// LQ frames, uint8 RGB [valid, in_h, in_w, 3] -> the model's input [3, block, height, width] bf16 in [-1, 1]:
// bilinear resize to out_h x out_w with OpenCV INTER_LINEAR's rule (half-pixel centres, 11-bit fixed-point weights,
// uint8 result), the last frame repeated up to `block`, then reflect-padded right and bottom to height x width.
void prepare_lq(const unsigned char* rgb, int valid, int in_h, int in_w, int out_h, int out_w, int block, int height,
                int width, __nv_bfloat16* out, cudaStream_t stream);

// Standard normal fp32 values from counter-based Philox4x32-10 (Box-Muller): element i depends on (seed, i) only.
void gaussian(float* out, std::size_t count, unsigned long long seed, unsigned long long offset, cudaStream_t stream);

// Layout: decoded NHWC bf16 [count, height, width, 3] in [-1, 1] -> packed uint8 RGB [count, out_h, out_w, 3], the
// top-left out_h x out_w crop, round((v + 1) * 127.5) half to even like the reference's torch.round.
void to_rgb8(const __nv_bfloat16* frames, int count, int height, int width, int out_h, int out_w, unsigned char* out,
             cudaStream_t stream);

enum class Layout : unsigned char {
  stride2_phases,  // the next stride-2 conv's input: 4 phase grids, each [(rows/2 + 2) * (cols/2 + 1), C]
  tokens,          // plain [rows * cols, C]
};

// Layout: [taps, Cout, Cin] bf16 -> fp32 [Cout, count * Cin] for taps first..first+count-1, column j * Cin + c: the int8
// quantizer's input.
void taps_rows(const __nv_bfloat16* taps, int first, int count, int out_channels, int in_channels, float* dst,
               cudaStream_t stream);

// int8 ConvRot rows: 256-groups rotated, one absmax scale per row, any length that is a multiple of 256. The first
// gathers `count` (<= 36) taps of `channels` ([rows, channels] each) into each row, a convolution's im2col; the second is
// the same quantizer for fp32 weight rows.
void quantize_taps(const __nv_bfloat16* const* taps, int count, int channels, int rows, std::int8_t* codes, float* scale,
                   cudaStream_t stream);
void quantize_rows(const float* w, int rows, int cols, std::int8_t* codes, float* scale, cudaStream_t stream);

// conv_finish over a bf16 product (an int8 GEMM output) instead of the fp32 accumulator.
void conv_finish_bf16(const __nv_bfloat16* product, int rows, int cols, int pitch, int channels,
                      const __nv_bfloat16* bias, const __nv_bfloat16* norm, float eps, Layout layout,
                      __nv_bfloat16* out, cudaStream_t stream);

void conv_finish_mixed(const float* acc, const __nv_bfloat16* product, int rows, int cols, int pitch, int channels,
                       const __nv_bfloat16* bias, const __nv_bfloat16* norm, float eps, Layout layout,
                       __nv_bfloat16* out, cudaStream_t stream);

// Layout: a conv's fp32 accumulator on its padded output grid ([rows * pitch, C]) -> bf16(acc + bias), RMS over channels,
// * weight, bf16, SiLU, bf16: the reference's conv -> ChannelRMSNorm3d -> SiLU.
void conv_finish(const float* acc, int rows, int cols, int pitch, int channels, const __nv_bfloat16* bias,
                 const __nv_bfloat16* norm, float eps, Layout layout, __nv_bfloat16* out, cudaStream_t stream);

// Layout: latents [48, frames, h, w] (fp32 or bf16) -> 1x2x2 patches [frames * h/2 * w/2, 192], index c * 4 + ph * 2 + pw.
void patchify(const void* latents, bool is_fp32, int frames, int height, int width, __nv_bfloat16* out,
              cudaStream_t stream);

// Head modulation: shift = bf16(table[0] + temb), scale = bf16(1 + bf16(table[1] + temb)) - 1, as fp32 rows.
void head_modulation(const __nv_bfloat16* table, const __nv_bfloat16* temb, int hidden, float* shift, float* scale,
                     cudaStream_t stream);

// Layout: prediction [frames * h/2 * w/2, 192] -> result = noise - unpatchify(prediction) (fp32 [48, frames, h, w]); the last
// `keep` frames of the result are also written to `recycle` as bf16 [48, keep, h, w].
void residual(const __nv_bfloat16* prediction, const float* noise, int frames, int height, int width, float* result,
              int keep, __nv_bfloat16* recycle, cudaStream_t stream);

}
