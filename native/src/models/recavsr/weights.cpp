#include "models/recavsr/weights.h"

#include "core/math.h"
#include "core/check.h"
#include "core/pinned_uploader.h"
#include "models/recavsr/config.h"

#include <cstddef>
#include <optional>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

namespace h3::recavsr {
namespace {

using bf16 = __nv_bfloat16;

// Codes first, then the per-row scales: the layout linear::weight_bytes sizes.
linear::Weight weight_at(void* memory, linear::Format format, int rows, int cols, const bf16* bias) {
  auto* bytes = static_cast<std::byte*>(memory);
  const std::size_t scales = linear::weight_bytes(format, rows, 0);
  const std::size_t codes = linear::weight_bytes(format, rows, cols) - scales;
  return {.codes = bytes, .scale = scales ? reinterpret_cast<float*>(bytes + codes) : nullptr, .bias = bias,
          .rows = rows, .cols = cols};
}

// A tensor of the checkpoint (always bf16 on disk) and where it lives on the GPU. Linears stored as int8 are
// quantized at load (tela's int8 ConvRot: rotated rows, one fp32 scale per row) from the bf16 weights.
struct Entry {
  std::string name;
  std::vector<std::int64_t> shape;
  std::size_t offset_bytes = 0;
  linear::Format format = linear::Format::bf16;
  int layer = -1;
};

struct Plan {
  std::vector<Entry> entries;
  std::unordered_map<std::string, std::size_t> index;
  std::size_t bytes = 0;

  void add(std::string name, std::vector<std::int64_t> shape, linear::Format format = linear::Format::bf16,
           int layer = -1) {
    std::size_t count = 1;
    for (std::int64_t d : shape) count *= std::size_t(d);
    const std::size_t size = format == linear::Format::bf16
                                 ? count * sizeof(bf16)
                                 : linear::weight_bytes(format, int(shape[0]), int(shape[1]));
    index.emplace(name, entries.size());
    entries.push_back({std::move(name), std::move(shape), bytes, format, layer});
    bytes = round_up(bytes + size, 256);
  }
  void add_linear(const std::string& prefix, int rows, int cols, linear::Format format = linear::Format::bf16,
                  int layer = -1) {
    add(prefix + ".weight", {rows, cols}, format, layer);
    add(prefix + ".bias", {rows});
  }
  const Entry& entry(const std::string& name) const {
    const auto it = index.find(name);
    if (it == index.end()) throw std::logic_error("recavsr weights: undeclared tensor " + name);
    return entries[it->second];
  }
  bf16* at(const Arena& arena, const std::string& name) const {
    return reinterpret_cast<bf16*>(arena.at(entry(name).offset_bytes));
  }
  nn::Linear linear(const Arena& arena, const std::string& prefix, int rows, int cols) const {
    const Entry& e = entry(prefix + ".weight");
    return {.w = weight_at(arena.at(e.offset_bytes), e.format, rows, cols, at(arena, prefix + ".bias")),
            .format = e.format};
  }
};

std::string block_prefix(int layer) { return "blocks." + std::to_string(layer); }

// Per-token projections take the block format; the cross-attention K/V run once per video on the prompt and stay bf16.
void declare_attention(Plan& plan, const std::string& prefix, linear::Format kv_format, linear::Format format,
                       int layer) {
  plan.add_linear(prefix + ".to_q", hidden, hidden, format, layer);
  plan.add_linear(prefix + ".to_k", hidden, hidden, kv_format, layer);
  plan.add_linear(prefix + ".to_v", hidden, hidden, kv_format, layer);
  plan.add_linear(prefix + ".to_out.0", hidden, hidden, format, layer);
  plan.add(prefix + ".norm_q.weight", {hidden});
  plan.add(prefix + ".norm_k.weight", {hidden});
}

Plan declare(std::span<const int> layers, linear::Format format) {
  Plan plan;
  plan.add_linear("condition_embedder.time_embedder.linear_1", hidden, freq_dim);
  plan.add_linear("condition_embedder.time_embedder.linear_2", hidden, hidden);
  plan.add_linear("condition_embedder.time_proj", modulations * hidden, hidden);
  plan.add_linear("condition_embedder.text_embedder.linear_1", hidden, text_dim);
  plan.add_linear("condition_embedder.text_embedder.linear_2", hidden, hidden);
  for (const int layer : layers) {
    if (layer < 0 || layer >= block_count) throw std::invalid_argument("recavsr weights: layer out of range");
    const std::string b = block_prefix(layer);
    declare_attention(plan, b + ".attn1", format, format, layer);
    declare_attention(plan, b + ".attn2", linear::Format::bf16, format, layer);
    plan.add(b + ".norm2.weight", {hidden});
    plan.add(b + ".norm2.bias", {hidden});
    plan.add_linear(b + ".ffn.net.0.proj", ffn, hidden, format, layer);
    plan.add_linear(b + ".ffn.net.2", hidden, ffn, format, layer);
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

// Stages one layer's bf16 linears that load quantized, then quantizes each into its slot.
void quantize_layer(std::span<const Entry* const> entries, const Safetensors& file, Arena& stage,
                    float* values, const Arena& arena, cudaStream_t stream) {
  std::vector<std::size_t> at;
  std::size_t bytes = 0;
  for (const Entry* e : entries) {
    at.push_back(bytes);
    bytes = round_up(bytes + std::size_t(e->shape[0]) * std::size_t(e->shape[1]) * sizeof(bf16), 256);
  }
  if (stage.capacity() < bytes) stage.resize(bytes);
  {
    PinnedUploader uploader("recavsr_quantize");
    PinnedUploader::DrainGuard drain(uploader);
    for (std::size_t i = 0; i < entries.size(); ++i)
      uploader.upload(stage.at(at[i]), file.slice(file.at(entries[i]->name)), stream);
  }
  gpu::sync_setup(stream);
  for (std::size_t i = 0; i < entries.size(); ++i) {
    const Entry& e = *entries[i];
    const int rows = int(e.shape[0]), cols = int(e.shape[1]);
    linear::bf16::dequantize_weight(weight_at(stage.at(at[i]), linear::Format::bf16, rows, cols, nullptr), values,
                                    stream);
    linear::quantize_weight(e.format, values, std::nullopt,
                            weight_at(arena.at(e.offset_bytes), e.format, rows, cols, nullptr), stream);
  }
  gpu::sync_setup(stream);
}

}

Weights Weights::load(const Safetensors& file, std::span<const int> layers, linear::Format format,
                      cudaStream_t stream) {
  if (format != linear::Format::bf16 && format != linear::Format::int8)
    throw std::invalid_argument("recavsr weights: block linears must be bf16 or int8");
  const Plan plan = declare(layers, format);
  std::vector<const TensorView*> views;
  views.reserve(plan.entries.size());
  for (const Entry& e : plan.entries) views.push_back(&expect_tensor(file, e.name, Dtype::bf16, e.shape));

  Weights w;
  w.arena.resize(plan.bytes);
  {
    PinnedUploader uploader("recavsr_weights");
    PinnedUploader::DrainGuard drain(uploader);
    for (std::size_t i = 0; i < plan.entries.size(); ++i)
      if (plan.entries[i].format == linear::Format::bf16)
        uploader.upload(w.arena.at(plan.entries[i].offset_bytes), file.slice(*views[i]), stream);
  }
  gpu::sync_setup(stream);
  if (format != linear::Format::bf16) {
    Arena stage, values;
    values.resize(std::size_t(ffn) * hidden * sizeof(float));
    for (const int layer : layers) {
      std::vector<const Entry*> quantized;
      for (const Entry& e : plan.entries)
        if (e.layer == layer && e.format != linear::Format::bf16) quantized.push_back(&e);
      quantize_layer(quantized, file, stage, reinterpret_cast<float*>(values.at(0)), w.arena, stream);
    }
  }

  w.embedder = {.time_in = plan.linear(w.arena, "condition_embedder.time_embedder.linear_1", hidden, freq_dim),
                .time_out = plan.linear(w.arena, "condition_embedder.time_embedder.linear_2", hidden, hidden),
                .time_proj = plan.linear(w.arena, "condition_embedder.time_proj", modulations * hidden, hidden),
                .text_in = plan.linear(w.arena, "condition_embedder.text_embedder.linear_1", hidden, text_dim),
                .text_out = plan.linear(w.arena, "condition_embedder.text_embedder.linear_2", hidden, hidden)};
  for (const int layer : layers) w.blocks.push_back(bind_block(plan, w.arena, layer));
  return w;
}

}
