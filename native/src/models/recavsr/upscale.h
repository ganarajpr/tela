#pragma once

#include "kernels/linear/linear.h"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <filesystem>
#include <functional>

namespace tela::recavsr {

struct UpscaleSpec {
  std::filesystem::path input;
  std::filesystem::path models;  // the folder holding recavsr/transformer.safetensors and recavsr/prompt.safetensors
  int scale = 3;
  std::uint64_t seed = 42;
  linear::Format format = linear::Format::int8;
  int max_frames = 0;  // 0 = the whole clip
  double fps = 24.0;   // frames are resampled to this rate on read (H3 clips are 24 fps)
};

// One DiT block's output, live on `stream` until the callback returns: latents [48, latent_frames, h/16, w/16] fp32,
// the block's model input [3, rgb_frames, height, width] bf16 in [-1, 1] (height x width padded to multiples of 32),
// and how many of its RGB frames are real (the rest repeat the clip's last frame).
struct Chunk {
  const float* latents = nullptr;
  int latent_frames = 0;
  const __nv_bfloat16* lq = nullptr;
  int rgb_frames = 0, valid = 0;
  int first_frame = 0;  // absolute index of the block's first RGB frame
};

struct Geometry {
  int frames = 0;
  double fps = 0;
  int out_h = 0, out_w = 0;  // the upscaled size (input x scale, rounded half up)
  int height = 0, width = 0;  // the model's padded size
};

// Streams the clip through the ReCaVSR DiT block by block; `ready` runs once with the geometry before the first block.
void upscale(const UpscaleSpec& spec, const std::function<void(const Geometry&, cudaStream_t)>& ready,
             const std::function<void(const Chunk&, cudaStream_t)>& on_block);

}
