#include "models/recavsr/weights.h"

#include "core/math.h"
#include "core/check.h"
#include "core/pinned_uploader.h"
#include "models/recavsr/config.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

namespace h3::recavsr {
namespace {

using bf16 = __nv_bfloat16;

struct Entry {
  std::string name;
  std::vector<std::int64_t> shape;
  std::size_t offset_bytes = 0;
};

struct Plan {
  std::vector<Entry> entries;
  std::unordered_map<std::string, std::size_t> index;
  std::size_t bytes = 0;

  void add(std::string name, std::vector<std::int64_t> shape) {
    std::size_t count = 1;
    for (std::int64_t d : shape) count *= std::size_t(d);
    index.emplace(name, entries.size());
    entries.push_back({std::move(name), std::move(shape), bytes});
    bytes = round_up(bytes + count * sizeof(bf16), 256);
  }
  void add_linear(const std::string& prefix, int rows, int cols) {
    add(prefix + ".weight", {rows, cols});
    add(prefix + ".bias", {rows});
  }
  bf16* at(const Arena& arena, const std::string& name) const {
    const auto it = index.find(name);
    if (it == index.end()) throw std::logic_error("recavsr weights: undeclared tensor " + name);
    return reinterpret_cast<bf16*>(arena.at(entries[it->second].offset_bytes));
  }
  nn::Linear linear(const Arena& arena, const std::string& prefix, int rows, int cols) const {
    linear::Weight w{};
    w.codes = at(arena, prefix + ".weight");
    w.bias = at(arena, prefix + ".bias");
    w.rows = rows;
    w.cols = cols;
    return {.w = w, .format = linear::Format::bf16};
  }
};

std::string block_prefix(int layer) { return "blocks." + std::to_string(layer); }

void declare_attention(Plan& plan, const std::string& prefix) {
  for (const char* proj : {".to_q", ".to_k", ".to_v", ".to_out.0"}) plan.add_linear(prefix + proj, hidden, hidden);
  plan.add(prefix + ".norm_q.weight", {hidden});
  plan.add(prefix + ".norm_k.weight", {hidden});
}

Plan declare(std::span<const int> layers) {
  Plan plan;
  plan.add_linear("condition_embedder.time_embedder.linear_1", hidden, freq_dim);
  plan.add_linear("condition_embedder.time_embedder.linear_2", hidden, hidden);
  plan.add_linear("condition_embedder.time_proj", modulations * hidden, hidden);
  plan.add_linear("condition_embedder.text_embedder.linear_1", hidden, text_dim);
  plan.add_linear("condition_embedder.text_embedder.linear_2", hidden, hidden);
  for (const int layer : layers) {
    if (layer < 0 || layer >= block_count) throw std::invalid_argument("recavsr weights: layer out of range");
    const std::string b = block_prefix(layer);
    declare_attention(plan, b + ".attn1");
    declare_attention(plan, b + ".attn2");
    plan.add(b + ".norm2.weight", {hidden});
    plan.add(b + ".norm2.bias", {hidden});
    plan.add_linear(b + ".ffn.net.0.proj", ffn, hidden);
    plan.add_linear(b + ".ffn.net.2", hidden, ffn);
    plan.add(b + ".scale_shift_table", {1, modulations, hidden});
  }
  return plan;
}

SelfAttention bind_attention(const Plan& plan, const Arena& arena, const std::string& prefix) {
  return {.q = plan.linear(arena, prefix + ".to_q", hidden, hidden),
          .k = plan.linear(arena, prefix + ".to_k", hidden, hidden),
          .v = plan.linear(arena, prefix + ".to_v", hidden, hidden),
          .out = plan.linear(arena, prefix + ".to_out.0", hidden, hidden),
          .q_norm = plan.at(arena, prefix + ".norm_q.weight"),
          .k_norm = plan.at(arena, prefix + ".norm_k.weight")};
}

Block bind_block(const Plan& plan, const Arena& arena, int layer) {
  const std::string b = block_prefix(layer);
  return {.self = bind_attention(plan, arena, b + ".attn1"),
          .cross = bind_attention(plan, arena, b + ".attn2"),
          .cross_norm_weight = plan.at(arena, b + ".norm2.weight"),
          .cross_norm_bias = plan.at(arena, b + ".norm2.bias"),
          .ffn = {.fc1 = plan.linear(arena, b + ".ffn.net.0.proj", ffn, hidden),
                  .fc2 = plan.linear(arena, b + ".ffn.net.2", hidden, ffn),
                  .act = nn::Activation::gelu_tanh},
          .modulation = plan.at(arena, b + ".scale_shift_table"),
          .layer = layer};
}

}

Weights Weights::load(const Safetensors& file, std::span<const int> layers, cudaStream_t stream) {
  const Plan plan = declare(layers);
  std::vector<const TensorView*> views;
  views.reserve(plan.entries.size());
  for (const Entry& e : plan.entries) views.push_back(&expect_tensor(file, e.name, Dtype::bf16, e.shape));

  Weights w;
  w.arena.resize(plan.bytes);
  {
    PinnedUploader uploader("recavsr_weights");
    PinnedUploader::DrainGuard drain(uploader);
    for (std::size_t i = 0; i < plan.entries.size(); ++i)
      uploader.upload(w.arena.at(plan.entries[i].offset_bytes), file.slice(*views[i]), stream);
  }
  gpu::sync_setup(stream);

  w.embedder = {.time_in = plan.linear(w.arena, "condition_embedder.time_embedder.linear_1", hidden, freq_dim),
                .time_out = plan.linear(w.arena, "condition_embedder.time_embedder.linear_2", hidden, hidden),
                .time_proj = plan.linear(w.arena, "condition_embedder.time_proj", modulations * hidden, hidden),
                .text_in = plan.linear(w.arena, "condition_embedder.text_embedder.linear_1", hidden, text_dim),
                .text_out = plan.linear(w.arena, "condition_embedder.text_embedder.linear_2", hidden, hidden)};
  for (const int layer : layers) w.blocks.push_back(bind_block(plan, w.arena, layer));
  return w;
}

}
