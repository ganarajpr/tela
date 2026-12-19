#pragma once

#include "core/arena.h"
#include "models/recavsr/cache.h"
#include "models/recavsr/conditioning.h"
#include "models/recavsr/kernels/attention.h"
#include "models/recavsr/weights.h"
#include "nn/ctx.h"
#include "nn/tensor.h"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <span>

namespace tela::recavsr {

struct Rope {
  kernels::Rotary rotary{};
  int height = 0, width = 0;
  Arena arena;

  static Rope build(int height, int width, cudaStream_t stream);
};

struct History {
  const __nv_bfloat16* key = nullptr;
  const __nv_bfloat16* value = nullptr;
  std::span<const int> slots{};
  std::span<const int> positions{};
  int capacity = 0;  // planes to reserve scratch for: the layer's cache capacity, so one measure fits every block
};

struct Step {
  std::span<const int> query_positions{};
  History history{};
};

// Layout: the rolling RoPE origin of latent frames [start, start + frames) and their positions in the 22-frame window.
int rolling_origin(int start, int frames);

// Loaded layers [begin, end) (end -1 = all) on one latent block (6 prefix frames, then 2 per body block), in place
// on `state` ([frames * height * width, hidden]); reads each layer's routed history and commits the new K/V to it.
void forward_layers(nn::Ctx& c, const Weights& weights, const Conditioning& cond, const Rope& rope, Caches& caches,
                    int start, nn::Tensor<__nv_bfloat16> state, int begin = 0, int end = -1);

void forward(nn::Ctx& c, const Block& block, const LayerConditioning& cond, const Rope& rope, const Step& step,
             nn::Tensor<__nv_bfloat16> state, nn::Tensor<__nv_bfloat16> key, nn::Tensor<__nv_bfloat16> value);

}
