#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstdint>

namespace tela::recavsr::kernels {

inline constexpr int k_head_dim = 128;
inline constexpr int k_max_planes = 12;

struct Rotary {
  const float* spatial_cos = nullptr;
  const float* spatial_sin = nullptr;
  const float* temporal_cos = nullptr;
  const float* temporal_sin = nullptr;
  int span = 0;
  int temporal_dim = 0;
  int temporal_window = 0;
};

enum class Rotate : std::uint8_t { spatial, temporal, both };

struct Frames {
  int count = 0;
  int position[k_max_planes] = {};
};

struct Planes {
  int count = 0;
  const __nv_bfloat16* key[k_max_planes] = {};
  const __nv_bfloat16* value[k_max_planes] = {};
};

struct Window {
  int height = 0, width = 0;
  int rows = 0, cols = 0;
};

void rope(const __nv_bfloat16* x, __nv_bfloat16* out, int heads, const Frames& frames, Rotate rotate,
          const Rotary& rotary, cudaStream_t stream);

void attend_window(const __nv_bfloat16* q, int frames, const Planes& planes, const Window& window, int heads,
                   __nv_bfloat16* out, cudaStream_t stream);

void attend_dense(const __nv_bfloat16* q, int rows, const __nv_bfloat16* key, const __nv_bfloat16* value, int keys,
                  int heads, __nv_bfloat16* out, cudaStream_t stream);

void widen_sum(const __nv_bfloat16* a, const __nv_bfloat16* b, int count, float* out, cudaStream_t stream);

}
