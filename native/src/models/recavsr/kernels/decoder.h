#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>

namespace tela::recavsr::flash::kernels {

enum class Latent : unsigned char { f32, bf16 };

struct Rotary {
  const float* temporal_cos = nullptr;
  const float* temporal_sin = nullptr;
  const float* height_cos = nullptr;
  const float* height_sin = nullptr;
  const float* width_cos = nullptr;
  const float* width_sin = nullptr;
  int height = 0, width = 0;
};

// One attention group's keys and values in two buffers: planes [0, group_frames) of `key[0]` / `value[0]`, then
// `key[1]` / `value[1]`. Each plane's layout is `height * width` rows of `kv_heads * head_dim`.
struct Window {
  const __nv_bfloat16* key[2] = {};
  const __nv_bfloat16* value[2] = {};
  int group_frames = 0;
  int planes = 0;
};

void require_aligned(const void* p, const char* what);

void normalize_latent(const void* latents, Latent type, int frame, int frames, int tokens, const __nv_bfloat16* mean,
                      const __nv_bfloat16* std, __nv_bfloat16* out, cudaStream_t stream);

void unshuffle_pixels(const __nv_bfloat16* lq, int frames, int height, int width, __nv_bfloat16* out,
                      cudaStream_t stream);

void group_frames(const __nv_bfloat16* features, int frames, int pad, int groups, int tokens, __nv_bfloat16* out,
                  cudaStream_t stream);

void rope_query(const __nv_bfloat16* qkv, int frames, int first_position, const Rotary& rotary, __nv_bfloat16* out,
                cudaStream_t stream);

void norm_keys_values(const __nv_bfloat16* qkv, int rows, const float* key_norm, const float* value_norm, float* key,
                      __nv_bfloat16* value, cudaStream_t stream);

void rotate_keys(const float* key, int frames, int first_position, const Rotary& rotary, __nv_bfloat16* out,
                 cudaStream_t stream);

void swiglu(const __nv_bfloat16* gate_up, int rows, __nv_bfloat16* out, cudaStream_t stream);

void merge_temporal(const __nv_bfloat16* projected, const __nv_bfloat16* late, int tokens, __nv_bfloat16* out,
                    cudaStream_t stream);

void shuffle_pixels(const __nv_bfloat16* pixels, int frames, int height, int width, __nv_bfloat16* out,
                    cudaStream_t stream);

void attend(const __nv_bfloat16* q, int frames, const Window& window, int height, int width, __nv_bfloat16* out,
            cudaStream_t stream);

}
