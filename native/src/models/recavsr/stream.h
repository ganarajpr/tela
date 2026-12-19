#pragma once

#include "core/arena.h"
#include "models/recavsr/cache.h"
#include "models/recavsr/conditioning.h"
#include "models/recavsr/dit.h"
#include "models/recavsr/weights.h"
#include "nn/ctx.h"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <array>
#include <span>

namespace tela::recavsr {

// The LQ projection's causal-conv state: the last 4 inputs of each strided conv (indexed by absolute frame % 4),
// fp32 accumulators and a cuBLASLt workspace. Stride alignment and history carry across blocks.
struct LqState {
  int height = 0, width = 0;     // RGB model geometry
  int rgb_seen = 0, mid_seen = 0;  // frames consumed by conv1 and conv2
  std::array<__nv_bfloat16*, 4> rgb{}, mid{};
  float* acc = nullptr;
  void* workspace = nullptr;
  // int8 mode (conv1 only): each output's whole 4x3x3 im2col quantized (one row per padded grid cell); the product lands in
  // `product`.
  linear::int8::CodedBuf q_conv1{};
  linear::int8::CodedBuf q_conv2{};
  __nv_bfloat16* product = nullptr;
  Arena arena;
};

// One video's streaming state: conditioning, RoPE tables, routed KV history, LQ conv history and the recycled latents.
struct Session {
  const Weights* weights = nullptr;
  Conditioning cond;
  Rope rope;
  Caches caches;
  LqState lq;
  int height = 0, width = 0;  // RGB model geometry, multiples of 32
  int latent_offset = 0;
  __nv_bfloat16* recycle = nullptr;  // [48, 2, h/16, w/16]: the previous block's last latents (zero before the first)
  __nv_bfloat16* zeros = nullptr;    // [48, 6, h/16, w/16] of zero: the first block's recycle input
  float* head_shift = nullptr;
  float* head_scale = nullptr;
  Arena arena;

  static Session create(const Weights& weights, std::span<const __nv_bfloat16> prompt, int height, int width,
                        cudaStream_t stream);
};

// Latent frames the next block produces (6 first, then 2) and the RGB frames it consumes (21, then 8).
int next_latents(const Session& s);
int next_rgb(const Session& s);

// One block: LQ RGB [3, next_rgb, height, width] bf16 in [-1, 1] and noise [48, next_latents, h/16, w/16] fp32 ->
// the block's latents, same layout as the noise. Measure with an untouched session; a live call advances it.
void step(nn::Ctx& c, Session& s, const __nv_bfloat16* lq, const float* noise, float* latents);

}
