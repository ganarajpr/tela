#pragma once

#include "core/arena.h"
#include "core/safetensors.h"
#include "nn/linear.h"
#include "nn/mlp.h"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <span>
#include <vector>

namespace tela::recavsr {

struct Embedder {
  nn::Linear time_in{}, time_out{}, time_proj{};
  nn::Linear text_in{}, text_out{};
};

struct SelfAttention {
  nn::Linear q{}, k{}, v{}, out{};
  const __nv_bfloat16* q_norm = nullptr;
  const __nv_bfloat16* k_norm = nullptr;
};

struct Block {
  SelfAttention self{};
  SelfAttention cross{};
  const __nv_bfloat16* cross_norm_weight = nullptr;
  const __nv_bfloat16* cross_norm_bias = nullptr;
  nn::Mlp ffn{};
  const __nv_bfloat16* modulation = nullptr;
  int layer = 0;
};

// Layout: a causal 4x3x3 conv of the LQ projection, its weight repacked per tap: [36][out][in] (tap = t * 9 + y * 3 + x).
struct Conv {
  const __nv_bfloat16* taps = nullptr;
  const __nv_bfloat16* bias = nullptr;
  const __nv_bfloat16* norm = nullptr;  // ChannelRMSNorm3d weight
  int out = 0, in = 0;
  // int8 mode: all 36 taps as one [out, 36 * in] weight (rotated rows, one scale per row), so one product and one rounding.
  linear::Weight q{};
  bool quantized = false;
  int q_taps = 0;
};

// The DiT's input side and head: latent patch embedding, the LQ projection, the recycled-latent projection, and the
// output norm + projection.
struct Stem {
  nn::Linear patch{}, recycle{};
  Conv conv1{}, conv2{};
  nn::Linear lq_out{};
  nn::Linear head{};
  const __nv_bfloat16* head_table = nullptr;  // [2, hidden]: shift, scale
};

struct Weights {
  Embedder embedder{};
  Stem stem{};
  std::vector<Block> blocks;
  Arena arena;
  Arena conv_arena;

  // Block linears load as `format` (bf16, or int8 quantized here from the bf16 checkpoint).
  static Weights load(const Safetensors& file, std::span<const int> layers, linear::Format format,
                      cudaStream_t stream);
};

}
