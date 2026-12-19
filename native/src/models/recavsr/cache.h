#pragma once

#include "core/arena.h"
#include "models/recavsr/config.h"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <span>
#include <utility>
#include <vector>

namespace tela::recavsr {

// One layer's routed KV history: spatially rotated K and V planes of past latent frames in fixed slots, chosen by the
// layer's Retain rule (the reference's FixedKVCache). Frames are absolute latent indices; a slot keeps its plane
// until the rule drops that frame, so nothing is recomputed when the rolling RoPE origin moves.
struct KvCache {
  Retain rule = Retain::none;
  int capacity = 0;
  std::size_t plane = 0;  // elements per plane: span * hidden
  __nv_bfloat16* key = nullptr;
  __nv_bfloat16* value = nullptr;
  std::vector<std::pair<int, int>> frames;  // (latent frame, slot), ascending by frame
  int next_frame = 0;
};

struct Caches {
  std::vector<KvCache> layers;
  Arena arena;

  // One cache per layer in `layers` (absolute DiT layer indices), for a token grid of `span` per latent frame.
  static Caches create(std::span<const int> layers, int span);
};

// Which of `candidates` (ascending latent frames) a rule keeps, ascending.
std::vector<int> retained(std::span<const int> candidates, Retain rule);
int capacity_of(Retain rule);

// Layout: the history visible to a block whose rolling RoPE origin is `origin`: slots and positions (frame - origin).
void history(const KvCache& cache, int origin, std::vector<int>& slots, std::vector<int>& positions);

// After the layer ran on latent frames [start, start + frames): keep what the rule retains, copying new planes from
// the layer's emitted K/V ([frames * span, hidden]).
void commit(KvCache& cache, const __nv_bfloat16* key, const __nv_bfloat16* value, int start, int frames,
            cudaStream_t stream);

}
