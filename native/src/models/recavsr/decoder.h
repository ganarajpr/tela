#pragma once

#include "core/arena.h"
#include "core/safetensors.h"
#include "models/recavsr/config.h"
#include "models/recavsr/kernels/decoder.h"
#include "nn/linear.h"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <array>
#include <memory>
#include <vector>

namespace tela::recavsr::flash {

// vae_config.json's latents_mean / latents_std: the DiT's latents are normalized, the decoder wants raw Wan2.2 ones (a
// per-channel layout of 48 each).
struct Normalization {
  std::array<float, latent_channels> mean{}, std{};
};

struct Layer {
  nn::Linear qkv{}, out{}, gate_up{}, down{};
  const float* attention_norm = nullptr;
  const float* ffn_norm = nullptr;
  const float* key_norm = nullptr;
  const float* value_norm = nullptr;
};

struct Weights {
  nn::Linear latent_in{}, temporal_out{}, spatial_hidden{}, spatial_out{}, stem{}, early{}, late{};
  std::vector<Layer> backbone, refinement;
  const __nv_bfloat16* mean = nullptr;
  const __nv_bfloat16* std = nullptr;
  Arena arena;

  // flashdecoder.safetensors: fp32 master bits, rounded to bf16 on the GPU because the reference runs bf16 autocast.
  static Weights load(const Safetensors& file, const Normalization& normalization, cudaStream_t stream);
};

// A block of DiT latents [48, frames, height, width] (channel-major layout, the DiT driver's output) and the LQ video the
// DiT saw for it: normalized RGB [3, lq_frames, 16 * height, 16 * width] bf16. The first block of a video has
// lq_frames = 4 * frames - 3, later ones 4 * frames.
struct Block {
  const void* latents = nullptr;
  kernels::Latent type = kernels::Latent::f32;
  int frames = 0;
  const __nv_bfloat16* lq = nullptr;
  int lq_frames = 0;
};

// Decoded RGB, NHWC layout bf16 [count, height, width, 3], values clamped to [-1, 1]. Owned by the Decoder; valid until
// its next decode().
struct Frames {
  const __nv_bfloat16* data = nullptr;
  int count = 0;
  int height = 0, width = 0;
};

// One video's streaming decode: the first latent emits 1 RGB frame, every later one 4, and the attention history (a
// register of the previous group's keys) carries over from block to block, so blocks must be decoded in order.
class Decoder {
 public:
  Decoder(const Weights& weights, int height, int width, int max_latents, cudaStream_t stream);
  ~Decoder();
  Decoder(const Decoder&) = delete;
  Decoder& operator=(const Decoder&) = delete;
  Decoder(Decoder&&) noexcept;
  Decoder& operator=(Decoder&&) noexcept;

  Frames decode(const Block& block);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}
