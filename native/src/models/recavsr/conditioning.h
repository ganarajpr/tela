#pragma once

#include "core/arena.h"
#include "models/recavsr/weights.h"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <span>
#include <vector>

namespace tela::recavsr {

struct LayerConditioning {
  const float* modulation = nullptr;
  const __nv_bfloat16* cross_key = nullptr;
  const __nv_bfloat16* cross_value = nullptr;
  int tokens = 0;
};

struct Conditioning {
  const __nv_bfloat16* temb = nullptr;
  const __nv_bfloat16* timestep_proj = nullptr;
  const __nv_bfloat16* context = nullptr;
  std::vector<LayerConditioning> layers;
  int tokens = 0;
  Arena arena;

  static Conditioning prepare(const Weights& weights, std::span<const __nv_bfloat16> prompt, float timestep,
                              cudaStream_t stream);
};

}
