#pragma once

#include "core/arena.h"
#include "core/safetensors.h"
#include "nn/linear.h"
#include "nn/mlp.h"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <span>
#include <vector>

namespace h3::recavsr {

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

struct Weights {
  Embedder embedder{};
  std::vector<Block> blocks;
  Arena arena;

  // Block linears load as `format` (bf16, or int8 quantized here from the bf16 checkpoint).
  static Weights load(const Safetensors& file, std::span<const int> layers, linear::Format format,
                      cudaStream_t stream);
};

}
