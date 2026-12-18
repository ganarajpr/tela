#pragma once

#include "core/arena.h"
#include "models/recavsr/conditioning.h"
#include "models/recavsr/kernels/attention.h"
#include "models/recavsr/weights.h"
#include "nn/ctx.h"
#include "nn/tensor.h"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <span>

namespace h3::recavsr {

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
};

struct Step {
  std::span<const int> query_positions{};
  History history{};
};

void forward(nn::Ctx& c, const Block& block, const LayerConditioning& cond, const Rope& rope, const Step& step,
             nn::Tensor<__nv_bfloat16> state, nn::Tensor<__nv_bfloat16> key, nn::Tensor<__nv_bfloat16> value);

}
