#include "models/recavsr/cache.h"

#include "core/check.h"
#include "core/math.h"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace tela::recavsr {
namespace {

using bf16 = __nv_bfloat16;

struct Rule {
  int recent = 0;
  bool anchor = false;
};

Rule rule_of(Retain r) {
  switch (r) {
    case Retain::none: return {0, false};
    case Retain::recent_1: return {1, false};
    case Retain::recent_2: return {2, false};
    case Retain::recent_4: return {4, false};
    case Retain::anchor: return {0, true};
    case Retain::recent_2_anchor: return {2, true};
    case Retain::recent_4_anchor: return {4, true};
  }
  throw std::logic_error("recavsr cache: unknown retain rule");
}

}

int capacity_of(Retain rule) {
  const Rule r = rule_of(rule);
  return r.recent + (r.anchor ? anchor_capacity : 0);
}

std::vector<int> retained(std::span<const int> candidates, Retain rule) {
  const Rule r = rule_of(rule);
  std::vector<bool> keep(candidates.size(), false);
  const std::size_t n = candidates.size();
  for (std::size_t i = n - std::min<std::size_t>(n, std::size_t(r.recent)); i < n; ++i) keep[i] = true;
  if (r.anchor) {
    int left = anchor_capacity;
    for (std::size_t i = n; i-- > 0 && left > 0;) {
      const int f = candidates[i];
      if (f >= anchor_initial && (f - anchor_initial) % anchor_stride == 0) {
        keep[i] = true;
        --left;
      }
    }
  }
  std::vector<int> out;
  for (std::size_t i = 0; i < n; ++i)
    if (keep[i]) out.push_back(candidates[i]);
  return out;
}

Caches Caches::create(std::span<const int> layers, int span) {
  if (span <= 0) throw std::invalid_argument("recavsr cache: span must be positive");
  const std::size_t plane = std::size_t(span) * hidden;
  const std::size_t plane_bytes = round_up(plane * sizeof(bf16), 256);
  Caches c;
  std::size_t bytes = 0;
  for (const int layer : layers) {
    if (layer < 0 || layer >= block_count) throw std::invalid_argument("recavsr cache: layer out of range");
    KvCache k;
    k.rule = router[layer];
    k.capacity = capacity_of(k.rule);
    k.plane = plane;
    c.layers.push_back(k);
    bytes += 2 * std::size_t(k.capacity) * plane_bytes;
  }
  if (bytes) c.arena.resize(bytes);
  std::size_t at = 0;
  for (KvCache& k : c.layers) {
    if (!k.capacity) continue;
    k.key = reinterpret_cast<bf16*>(c.arena.at(at));
    at += std::size_t(k.capacity) * plane_bytes;
    k.value = reinterpret_cast<bf16*>(c.arena.at(at));
    at += std::size_t(k.capacity) * plane_bytes;
  }
  return c;
}

void history(const KvCache& cache, int origin, std::vector<int>& slots, std::vector<int>& positions) {
  slots.clear();
  positions.clear();
  for (const auto& [frame, slot] : cache.frames) {
    const int position = frame - origin;
    if (position < 0 || position >= rope_window_latents)
      throw std::logic_error("recavsr cache: kept frame " + std::to_string(frame) + " left the rolling RoPE window");
    slots.push_back(slot);
    positions.push_back(position);
  }
}

void commit(KvCache& cache, const bf16* key, const bf16* value, int start, int frames, cudaStream_t stream) {
  if (start != cache.next_frame || frames <= 0)
    throw std::logic_error("recavsr cache: commits must be consecutive latent blocks");
  std::vector<int> candidates;
  for (const auto& kept : cache.frames) candidates.push_back(kept.first);
  for (int f = start; f < start + frames; ++f) candidates.push_back(f);
  const std::vector<int> keep = retained(candidates, cache.rule);
  cache.next_frame += frames;
  if (!cache.capacity) return;

  std::erase_if(cache.frames, [&](const auto& kept) { return !std::ranges::binary_search(keep, kept.first); });
  std::vector<bool> used(std::size_t(cache.capacity), false);
  for (const auto& kept : cache.frames) used[std::size_t(kept.second)] = true;
  const std::size_t bytes = cache.plane * sizeof(bf16);
  for (const int f : keep) {
    if (std::ranges::any_of(cache.frames, [f](const auto& kept) { return kept.first == f; })) continue;
    if (f < start) throw std::logic_error("recavsr cache: retention tried to revive a dropped frame");
    const auto free = std::ranges::find(used, false);
    if (free == used.end()) throw std::logic_error("recavsr cache: rule keeps more frames than its capacity");
    const int slot = int(free - used.begin());
    *free = true;
    const std::size_t from = std::size_t(f - start) * cache.plane, to = std::size_t(slot) * cache.plane;
    CUDA_CHECK(cudaMemcpyAsync(cache.key + to, key + from, bytes, cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(cache.value + to, value + from, bytes, cudaMemcpyDeviceToDevice, stream));
    cache.frames.emplace_back(f, slot);
  }
  std::ranges::sort(cache.frames);
}

}
