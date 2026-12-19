#include "models/recavsr/weights.h"

#include "core/math.h"
#include "core/check.h"
#include "core/pinned_uploader.h"
#include "models/recavsr/config.h"
#include "models/recavsr/kernels/stem.h"

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <optional>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <tuple>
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
  bool repack = false;  // a conv weight: staged, then repacked per tap into its slot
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
    if (prefix == "patch_embedding") {  // a 1x2x2 Conv3d: [out, 48, 1, 2, 2], the same bytes as [out, 192]
      add(prefix + ".weight", {rows, latent_channels, 1, 2, 2}, format, layer);
      add(prefix + ".bias", {rows});
      return;
    }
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
  plan.add_linear("patch_embedding", hidden, latent_channels * 4);
  plan.add_linear("sr_proj", hidden, hidden);
  plan.add_linear("lq_proj.out_proj", hidden, hidden);
  plan.add_linear("proj_out", latent_channels * 4, hidden);
  plan.add("scale_shift_table", {1, 2, hidden});
  for (const auto& [name, out, in] : {std::tuple{"lq_proj.conv1", lq_hidden1, lq_unshuffled},
                                      std::tuple{"lq_proj.conv2", lq_hidden2, lq_hidden1}}) {
    plan.add(std::string(name) + ".weight", {out, in, lq_taps_t, 3, 3});
    plan.entries.back().repack = true;
    plan.add(std::string(name) + ".bias", {out});
  }
  plan.add("lq_proj.norm1.weight", {lq_hidden1, 1, 1, 1});
  plan.add("lq_proj.norm2.weight", {lq_hidden2, 1, 1, 1});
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

// Layout: conv weights arrive [out, in, 4, 3, 3]; the per-tap GEMMs want [36][out][in].
void repack_convs(const Plan& plan, const Safetensors& file, const Arena& arena, cudaStream_t stream) {
  Arena stage;
  for (const Entry& e : plan.entries) {
    if (!e.repack) continue;
    const std::size_t bytes = file.at(e.name).bytes;
    if (stage.capacity() < bytes) stage.resize(bytes);
    {
      PinnedUploader uploader("recavsr_conv");
      PinnedUploader::DrainGuard drain(uploader);
      uploader.upload(stage.at(0), file.slice(file.at(e.name)), stream);
    }
    gpu::sync_setup(stream);
    kernels::repack_taps(reinterpret_cast<const bf16*>(stage.at(0)), int(e.shape[0]), int(e.shape[1]),
                         int(e.shape[2] * e.shape[3] * e.shape[4]), reinterpret_cast<bf16*>(arena.at(e.offset_bytes)),
                         stream);
    gpu::sync_setup(stream);
  }
}

// conv2's oldest 3 time-frames (27 of 36 taps) run as one int8 product; the newest frame stays bf16, since with all 36
// the 8-bit SiLU activations of the newest frame cost 0.6 dB on the last latent block.
constexpr int conv2_int8_taps = 18;  // oldest 2 time-frames int8: latents 46.6/43.5/42.8 dB (27 taps left 0.1 dB of margin on block 3)

// int8 conv weights quantized from the repacked bf16 taps.
void quantize_conv(Conv& conv, int taps, Arena& arena, std::size_t& offset, Arena& values, cudaStream_t stream) {
  const int cols = taps * conv.in;
  conv.q_taps = taps;
  conv.q = weight_at(arena.at(offset), linear::Format::int8, conv.out, cols, nullptr);
  offset = round_up(offset + linear::weight_bytes(linear::Format::int8, conv.out, cols), 256);
  auto* rows = reinterpret_cast<float*>(values.at(0));
  kernels::taps_rows(conv.taps, 0, taps, conv.out, conv.in, rows, stream);
  kernels::quantize_rows(rows, conv.out, cols, static_cast<std::int8_t*>(conv.q.codes), conv.q.scale, stream);
  gpu::sync_setup(stream);
  conv.quantized = true;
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
      if (plan.entries[i].format == linear::Format::bf16 && !plan.entries[i].repack)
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

  repack_convs(plan, file, w.arena, stream);
  const auto conv = [&](const std::string& name, const std::string& norm, int out, int in) {
    return Conv{.taps = plan.at(w.arena, name + ".weight"), .bias = plan.at(w.arena, name + ".bias"),
                .norm = plan.at(w.arena, norm), .out = out, .in = in};
  };
  w.stem = {.patch = plan.linear(w.arena, "patch_embedding", hidden, latent_channels * 4),
            .recycle = plan.linear(w.arena, "sr_proj", hidden, hidden),
            .conv1 = conv("lq_proj.conv1", "lq_proj.norm1.weight", lq_hidden1, lq_unshuffled),
            .conv2 = conv("lq_proj.conv2", "lq_proj.norm2.weight", lq_hidden2, lq_hidden1),
            .lq_out = plan.linear(w.arena, "lq_proj.out_proj", hidden, hidden),
            .head = plan.linear(w.arena, "proj_out", latent_channels * 4, hidden),
            .head_table = plan.at(w.arena, "scale_shift_table")};
  if (format == linear::Format::int8) {
    const char* env = std::getenv("TELA_RECAVSR_CONV2_INT8_TAPS");
    const int c2 = env ? std::atoi(env) : conv2_int8_taps;
    w.conv_arena.resize(round_up(linear::weight_bytes(linear::Format::int8, w.stem.conv1.out, lq_taps * w.stem.conv1.in), 256) +
                        (c2 ? round_up(linear::weight_bytes(linear::Format::int8, w.stem.conv2.out, c2 * w.stem.conv2.in), 256) : 0));
    Arena values;
    values.resize(std::max(std::size_t(w.stem.conv1.out) * lq_taps * w.stem.conv1.in,
                           std::size_t(w.stem.conv2.out) * c2 * w.stem.conv2.in) * sizeof(float));
    std::size_t offset = 0;
    quantize_conv(w.stem.conv1, lq_taps, w.conv_arena, offset, values, stream);
    if (c2) quantize_conv(w.stem.conv2, c2, w.conv_arena, offset, values, stream);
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
