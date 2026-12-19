#include "models/recavsr/decoder.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/math.h"
#include "core/pinned_uploader.h"
#include "kernels/linear/linear.h"
#include "kernels/norm/norm.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tela::recavsr::flash {
namespace {

using bf16 = __nv_bfloat16;

struct Part {
  std::string name;
  int rows = 0;
};

struct Item {
  std::vector<Part> parts, biases;
  int rows = 0, cols = 0;
  std::size_t at = 0, bias_at = 0;
};

struct Plan {
  std::vector<Item> items;
  std::size_t bytes = 0;

  int linear(std::vector<Part> parts, std::vector<Part> biases, int cols) {
    Item item{std::move(parts), std::move(biases), 0, cols, 0, 0};
    for (const Part& p : item.parts) item.rows += p.rows;
    item.at = bytes;
    bytes = round_up(bytes + std::size_t(item.rows) * cols * sizeof(bf16), 256);
    if (!item.biases.empty()) {
      item.bias_at = bytes;
      bytes = round_up(bytes + std::size_t(item.rows) * sizeof(bf16), 256);
    }
    items.push_back(std::move(item));
    return int(items.size()) - 1;
  }
  int norm(std::string name, int count) {
    Item item{{{std::move(name), count}}, {}, count, 0, bytes, 0};
    bytes = round_up(bytes + std::size_t(count) * sizeof(float), 256);
    items.push_back(std::move(item));
    return int(items.size()) - 1;
  }
  std::size_t reserve(std::size_t size) {
    const std::size_t at = bytes;
    bytes = round_up(bytes + size, 256);
    return at;
  }
};

struct LayerIndex {
  int qkv, out, gate_up, down, attention_norm, ffn_norm, key_norm, value_norm;
};

struct Index {
  int latent_in, temporal_out, spatial_hidden, spatial_out, stem, early, late;
  std::vector<LayerIndex> backbone, refinement;
  std::size_t mean_at, std_at;
};

std::vector<Part> parts(const std::string& prefix, std::initializer_list<std::pair<const char*, int>> tensors,
                        const char* suffix) {
  std::vector<Part> out;
  for (const auto& [name, rows] : tensors) out.push_back({prefix + name + suffix, rows});
  return out;
}

LayerIndex declare_layer(Plan& plan, const std::string& prefix) {
  const std::string attention = prefix + ".attention.", feed = prefix + ".feed_forward.";
  const auto pair = [&](const std::string& base, std::initializer_list<std::pair<const char*, int>> tensors) {
    return std::pair{parts(base, tensors, ".weight"), parts(base, tensors, ".bias")};
  };
  const auto [qkv_w, qkv_b] = pair(attention, {{"query", dim}, {"key", kv_heads * head_dim}, {"value", kv_heads * head_dim}});
  const auto [out_w, out_b] = pair(attention, {{"output", dim}});
  const auto [gu_w, gu_b] = pair(feed, {{"gate", ffn}, {"up", ffn}});
  const auto [down_w, down_b] = pair(feed, {{"down", dim}});
  return {.qkv = plan.linear(qkv_w, qkv_b, dim),
          .out = plan.linear(out_w, out_b, dim),
          .gate_up = plan.linear(gu_w, gu_b, dim),
          .down = plan.linear(down_w, down_b, ffn),
          .attention_norm = plan.norm(prefix + ".attention_norm.weight", dim),
          .ffn_norm = plan.norm(prefix + ".feed_forward_norm.weight", dim),
          .key_norm = plan.norm(attention + "key_norm.weight", head_dim),
          .value_norm = plan.norm(attention + "value_norm.weight", head_dim)};
}

Index declare_linear(Plan& plan) {
  Index x{};
  const auto biased = [&](const std::string& name, int rows, int cols) {
    return plan.linear({{name + ".weight", rows}}, {{name + ".bias", rows}}, cols);
  };
  x.latent_in = biased("latent_projection", dim, latent_channels);
  x.temporal_out = biased("temporal_projection", temporal_factor * dim, dim);
  x.spatial_hidden = biased("spatial_projection.0", ffn, dim);
  x.spatial_out = biased("spatial_projection.2", spatial_out, ffn);
  x.stem = biased("lr_stem", stem_out, stem_in);
  x.early = plan.linear({{"lr_early_projection.weight", dim}}, {}, temporal_factor * stem_out);
  x.late = plan.linear({{"lr_late_projection.weight", dim}}, {}, stem_out);
  for (int i = 0; i < backbone_depth; ++i) x.backbone.push_back(declare_layer(plan, "backbone.blocks." + std::to_string(i)));
  for (int i = 0; i < refinement_depth; ++i)
    x.refinement.push_back(declare_layer(plan, "temporal_refinement.blocks." + std::to_string(i)));
  x.mean_at = plan.reserve(latent_channels * sizeof(bf16));
  x.std_at = plan.reserve(latent_channels * sizeof(bf16));
  return x;
}

nn::Linear bound(const Plan& plan, const Arena& arena, int index) {
  const Item& it = plan.items[std::size_t(index)];
  return {.w = {.codes = arena.at(it.at),
                .scale = nullptr,
                .bias = it.biases.empty() ? nullptr : reinterpret_cast<const bf16*>(arena.at(it.bias_at)),
                .rows = it.rows,
                .cols = it.cols},
          .format = linear::Format::bf16};
}

const float* bound_norm(const Plan& plan, const Arena& arena, int index) {
  return reinterpret_cast<const float*>(arena.at(plan.items[std::size_t(index)].at));
}

Layer bound_layer(const Plan& plan, const Arena& arena, const LayerIndex& i) {
  return {.qkv = bound(plan, arena, i.qkv),
          .out = bound(plan, arena, i.out),
          .gate_up = bound(plan, arena, i.gate_up),
          .down = bound(plan, arena, i.down),
          .attention_norm = bound_norm(plan, arena, i.attention_norm),
          .ffn_norm = bound_norm(plan, arena, i.ffn_norm),
          .key_norm = bound_norm(plan, arena, i.key_norm),
          .value_norm = bound_norm(plan, arena, i.value_norm)};
}

std::size_t stage_bytes(const Plan& plan) {
  std::size_t most = 0;
  for (const Item& it : plan.items) most = std::max(most, (std::size_t(it.rows) * std::max(it.cols, 1) + it.rows) * sizeof(float));
  return round_up(most, 256);
}

void upload_item(const Item& item, const Safetensors& file, PinnedUploader& uploader, Arena& stage, Arena& arena,
                 cudaStream_t stream) {
  auto* floats = reinterpret_cast<float*>(stage.at(0));
  const auto put = [&](float* dst, const Part& part, std::initializer_list<std::int64_t> shape) {
    uploader.upload(dst, file.slice(expect_tensor(file, part.name, Dtype::f32, shape)), stream);
  };
  if (item.cols == 0) {
    put(reinterpret_cast<float*>(arena.at(item.at)), item.parts[0], {item.rows});
    return;
  }
  std::size_t row = 0;
  for (const Part& p : item.parts) {
    put(floats + row * item.cols, p, {p.rows, item.cols});
    row += std::size_t(p.rows);
  }
  linear::bf16::quantize_weight(floats, {.codes = arena.at(item.at), .rows = item.rows, .cols = item.cols}, stream);
  if (item.biases.empty()) return;
  float* bias = floats + std::size_t(item.rows) * item.cols;
  row = 0;
  for (const Part& p : item.biases) {
    put(bias + row, p, {p.rows});
    row += std::size_t(p.rows);
  }
  linear::bf16::quantize_weight(bias, {.codes = arena.at(item.bias_at), .rows = 1, .cols = item.rows}, stream);
}

std::vector<bf16> rounded(const std::array<float, latent_channels>& values) {
  std::vector<bf16> out;
  for (const float v : values) out.push_back(__float2bfloat16_rn(v));
  return out;
}

}

Weights Weights::load(const Safetensors& file, const Normalization& normalization, cudaStream_t stream) {
  Plan plan;
  const Index x = declare_linear(plan);
  Weights w;
  w.arena.resize(plan.bytes);
  {
    Arena stage;
    stage.resize(stage_bytes(plan));
    PinnedUploader uploader("recavsr_flash_weights");
    PinnedUploader::DrainGuard drain(uploader);
    for (const Item& item : plan.items) {
      upload_item(item, file, uploader, stage, w.arena, stream);
      gpu::sync_setup(stream);
    }
  }
  const std::vector<bf16> mean = rounded(normalization.mean), std = rounded(normalization.std);
  CUDA_CHECK(cudaMemcpyAsync(w.arena.at(x.mean_at), mean.data(), mean.size() * sizeof(bf16), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(w.arena.at(x.std_at), std.data(), std.size() * sizeof(bf16), cudaMemcpyHostToDevice, stream));
  gpu::sync_setup(stream);

  w.latent_in = bound(plan, w.arena, x.latent_in);
  w.temporal_out = bound(plan, w.arena, x.temporal_out);
  w.spatial_hidden = bound(plan, w.arena, x.spatial_hidden);
  w.spatial_out = bound(plan, w.arena, x.spatial_out);
  w.stem = bound(plan, w.arena, x.stem);
  w.early = bound(plan, w.arena, x.early);
  w.late = bound(plan, w.arena, x.late);
  for (const LayerIndex& i : x.backbone) w.backbone.push_back(bound_layer(plan, w.arena, i));
  for (const LayerIndex& i : x.refinement) w.refinement.push_back(bound_layer(plan, w.arena, i));
  w.mean = reinterpret_cast<const bf16*>(w.arena.at(x.mean_at));
  w.std = reinterpret_cast<const bf16*>(w.arena.at(x.std_at));
  return w;
}

namespace {

constexpr int k_first_pad = temporal_factor - 1;

struct Dims {
  int height, width, tokens, max_latents;
  int max_lq_frames() const { return temporal_factor * max_latents; }
};

// Keys and values of one attention group, two slots: this step's group and the previous step's. Keys are kept
// unrotated in fp32 (the reference caches them that way) and rotated into bf16 per step; the layout is slot-major.
struct LayerState {
  float* key[2];
  bf16* value[2];
  bf16* key_rotated[2];
};

struct Buffers {
  bf16 *latent, *hidden, *normed, *qkv, *query, *attended, *projected, *wide, *narrow;
  bf16 *features, *grouped, *early, *late;
  std::vector<LayerState> backbone, refinement;
};

LayerState carve_state(Bump& bump, int group_frames, int tokens) {
  const std::size_t rows = std::size_t(group_frames) * tokens * kv_heads * head_dim;
  LayerState s{};
  for (int slot = 0; slot < 2; ++slot) {
    s.key[slot] = bump.alloc<float>(rows);
    s.value[slot] = bump.alloc<bf16>(rows);
    s.key_rotated[slot] = bump.alloc<bf16>(rows);
  }
  return s;
}

Buffers carve(Bump& bump, const Dims& d) {
  const std::size_t n = std::size_t(d.tokens), group_rows = temporal_factor * n;
  const std::size_t qkv_cols = dim + 2 * kv_heads * head_dim;
  Buffers b{};
  b.latent = bump.alloc<bf16>(n * latent_channels);
  b.hidden = bump.alloc<bf16>(group_rows * dim);
  b.normed = bump.alloc<bf16>(group_rows * dim);
  b.qkv = bump.alloc<bf16>(group_rows * qkv_cols);
  b.query = bump.alloc<bf16>(group_rows * dim);
  b.attended = bump.alloc<bf16>(group_rows * dim);
  b.projected = bump.alloc<bf16>(group_rows * dim);
  const std::size_t packed = n * std::size_t(d.max_lq_frames()) * stem_in;
  b.wide = bump.alloc<bf16>(std::max(group_rows * 2 * ffn, packed));
  b.narrow = bump.alloc<bf16>(group_rows * ffn);
  b.features = bump.alloc<bf16>(n * d.max_lq_frames() * stem_out);
  b.grouped = bump.alloc<bf16>(n * d.max_latents * temporal_factor * stem_out);
  b.early = bump.alloc<bf16>(n * d.max_latents * dim);
  b.late = bump.alloc<bf16>(group_rows * d.max_latents * dim);
  for (int i = 0; i < backbone_depth; ++i) b.backbone.push_back(carve_state(bump, 1, d.tokens));
  for (int i = 0; i < refinement_depth; ++i) b.refinement.push_back(carve_state(bump, temporal_factor, d.tokens));
  return b;
}

std::vector<float> inverse_frequencies(int pairs, int width) {
  std::vector<float> out;
  for (int i = 0; i < pairs; ++i) out.push_back(1.0f / std::pow(rope_theta, float(2 * i) / float(width)));
  return out;
}

void angle_tables(int positions, int pairs, int width, std::vector<float>& cosine, std::vector<float>& sine) {
  const std::vector<float> inverse = inverse_frequencies(pairs, width);
  for (int p = 0; p < positions; ++p)
    for (int i = 0; i < pairs; ++i) {
      const double angle = double(float(p) * inverse[std::size_t(i)]);
      cosine.push_back(float(std::cos(angle)));
      sine.push_back(float(std::sin(angle)));
    }
}

kernels::Rotary build_rotary(Arena& arena, int height, int width, cudaStream_t stream) {
  constexpr int temporal_positions = 2 * temporal_factor;
  std::vector<float> tables[6];
  angle_tables(temporal_positions, rope_temporal_pairs, 2 * rope_temporal_pairs, tables[0], tables[1]);
  angle_tables(height, rope_height_pairs, 2 * rope_height_pairs, tables[2], tables[3]);
  angle_tables(width, rope_width_pairs, 2 * rope_width_pairs, tables[4], tables[5]);
  std::size_t total = 0;
  for (const auto& t : tables) total += round_up(t.size() * sizeof(float), 256);
  arena.resize(total);
  const float* device[6];
  std::size_t at = 0;
  for (int i = 0; i < 6; ++i) {
    CUDA_CHECK(cudaMemcpyAsync(arena.at(at), tables[i].data(), tables[i].size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    device[i] = reinterpret_cast<const float*>(arena.at(at));
    at += round_up(tables[i].size() * sizeof(float), 256);
  }
  gpu::sync_setup(stream);
  return {device[0], device[1], device[2], device[3], device[4], device[5], height, width};
}

linear::Coded plain(const bf16* x, int rows, int cols) { return {x, nullptr, rows, cols}; }

}

struct Decoder::Impl {
  const Weights* weights;
  Dims dims;
  cudaStream_t stream;
  int device = 0;
  Arena scratch, rope_arena, output;
  Buffers buf{};
  kernels::Rotary rotary{};
  int steps = 0;

  Impl(const Weights& w, int height, int width, int max_latents, cudaStream_t s)
      : weights(&w), dims{height, width, height * width, max_latents}, stream(s) {
    if (height <= 0 || width <= 0 || max_latents <= 0) throw std::invalid_argument("flash decoder: bad geometry");
    CUDA_CHECK(cudaGetDevice(&device));
    Bump measure = Bump::measure();
    carve(measure, dims);
    scratch.resize(measure.bytes());
    Bump bump = Bump::over(scratch.at(0), scratch.capacity());
    buf = carve(bump, dims);
    rotary = build_rotary(rope_arena, height, width, stream);
    output.resize(output_bytes(temporal_factor * max_latents - k_first_pad));
  }

  std::size_t frame_elems() const {
    return std::size_t(dims.tokens) * spatial_factor * spatial_factor * pixel_channels;
  }
  std::size_t output_bytes(int frames) const { return std::size_t(frames) * frame_elems() * sizeof(bf16); }

  void validate(const Block& b) const;
  void prepare_lr(const Block& b, bool first);
  void run_layer(const Layer& layer, const LayerState& state, int group_frames, bool has_prev);
  int run_step(const Block& b, int index, bool first, bf16* frames_out);
};

void Decoder::Impl::validate(const Block& b) const {
  const bool first = steps == 0;
  if (b.latents == nullptr || b.lq == nullptr) throw std::invalid_argument("flash decoder: null input");
  if (b.frames < 1 || b.frames > dims.max_latents) throw std::invalid_argument("flash decoder: latent count out of range");
  const int expected = temporal_factor * b.frames - (first ? k_first_pad : 0);
  if (b.lq_frames != expected)
    throw std::invalid_argument("flash decoder: " + std::to_string(b.frames) + " latents need " + std::to_string(expected) +
                                " LQ frames, got " + std::to_string(b.lq_frames));
  if (reinterpret_cast<std::uintptr_t>(b.lq) % 16 != 0) throw std::invalid_argument("flash decoder: lq must be 16-byte aligned");
}

void Decoder::Impl::prepare_lr(const Block& b, bool first) {
  const int n = dims.tokens, pad = first ? k_first_pad : 0, groups = b.frames;
  const Weights& w = *weights;
  kernels::unshuffle_pixels(b.lq, b.lq_frames, dims.height, dims.width, buf.wide, stream);
  linear::bf16::multiply(plain(buf.wide, b.lq_frames * n, stem_in), w.stem.w, buf.features, stream);
  kernels::group_frames(buf.features, b.lq_frames, pad, groups, n, buf.grouped, stream);
  linear::bf16::multiply(plain(buf.grouped, groups * n, temporal_factor * stem_out), w.early.w, buf.early, stream);
  const std::size_t frame_elems = std::size_t(n) * dim;
  bf16* real_late = buf.late + pad * frame_elems;
  linear::bf16::multiply(plain(buf.features, b.lq_frames * n, stem_out), w.late.w, real_late, stream);
  for (int i = 0; i < pad; ++i)
    CUDA_CHECK(cudaMemcpyAsync(buf.late + i * frame_elems, real_late, frame_elems * sizeof(bf16), cudaMemcpyDeviceToDevice, stream));
}

void Decoder::Impl::run_layer(const Layer& layer, const LayerState& state, int group_frames, bool has_prev) {
  const int n = dims.tokens, rows = group_frames * n, cur = steps % 2, prev = 1 - cur;
  const int first_position = has_prev ? group_frames : 0;
  norm::rms_norm(buf.hidden, layer.attention_norm, rows, dim, eps, buf.normed, stream);
  linear::bf16::multiply(plain(buf.normed, rows, dim), layer.qkv.w, buf.qkv, stream);
  kernels::rope_query(buf.qkv, group_frames, first_position, rotary, buf.query, stream);
  kernels::norm_keys_values(buf.qkv, rows, layer.key_norm, layer.value_norm, state.key[cur], state.value[cur], stream);
  kernels::rotate_keys(state.key[cur], group_frames, first_position, rotary, state.key_rotated[cur], stream);
  if (has_prev) kernels::rotate_keys(state.key[prev], group_frames, 0, rotary, state.key_rotated[prev], stream);
  kernels::Window window;
  window.key[0] = state.key_rotated[has_prev ? prev : cur];
  window.key[1] = state.key_rotated[cur];
  window.value[0] = state.value[has_prev ? prev : cur];
  window.value[1] = state.value[cur];
  window.group_frames = group_frames;
  window.planes = has_prev ? 2 * group_frames : group_frames;
  kernels::attend(buf.query, group_frames, window, dims.height, dims.width, buf.attended, stream);
  linear::bf16::multiply(plain(buf.attended, rows, dim), layer.out.w, buf.projected, stream);
  norm::add_inplace(buf.hidden, buf.projected, std::size_t(rows) * dim, stream);
  norm::rms_norm(buf.hidden, layer.ffn_norm, rows, dim, eps, buf.normed, stream);
  linear::bf16::multiply(plain(buf.normed, rows, dim), layer.gate_up.w, buf.wide, stream);
  kernels::swiglu(buf.wide, rows, buf.narrow, stream);
  linear::bf16::multiply(plain(buf.narrow, rows, ffn), layer.down.w, buf.projected, stream);
  norm::add_inplace(buf.hidden, buf.projected, std::size_t(rows) * dim, stream);
}

int Decoder::Impl::run_step(const Block& b, int index, bool first, bf16* frames_out) {
  const int n = dims.tokens;
  const Weights& w = *weights;
  const bool has_prev = steps > 0;
  kernels::normalize_latent(b.latents, b.type, index, b.frames, n, w.mean, w.std, buf.latent, stream);
  linear::bf16::multiply(plain(buf.latent, n, latent_channels), w.latent_in.w, buf.hidden, stream);
  norm::add_inplace(buf.hidden, buf.early + std::size_t(index) * n * dim, std::size_t(n) * dim, stream);
  for (int i = 0; i < backbone_depth; ++i) run_layer(w.backbone[std::size_t(i)], buf.backbone[std::size_t(i)], 1, has_prev);
  linear::bf16::multiply(plain(buf.hidden, n, dim), w.temporal_out.w, buf.wide, stream);
  kernels::merge_temporal(buf.wide, buf.late + std::size_t(index) * temporal_factor * n * dim, n, buf.hidden, stream);
  for (int i = 0; i < refinement_depth; ++i)
    run_layer(w.refinement[std::size_t(i)], buf.refinement[std::size_t(i)], temporal_factor, has_prev);

  const int skip = first && index == 0 ? k_first_pad : 0, frames = temporal_factor - skip, rows = frames * n;
  const bf16* kept = buf.hidden + std::size_t(skip) * n * dim;
  linear::bf16::multiply(plain(kept, rows, dim), w.spatial_hidden.w, buf.wide, stream);
  norm::silu(buf.wide, std::size_t(rows) * ffn, stream);
  linear::bf16::multiply(plain(buf.wide, rows, ffn), w.spatial_out.w, buf.narrow, stream);
  kernels::shuffle_pixels(buf.narrow, frames, dims.height, dims.width, frames_out, stream);
  ++steps;
  return frames;
}

Decoder::Decoder(const Weights& weights, int height, int width, int max_latents, cudaStream_t stream)
    : impl_(std::make_unique<Impl>(weights, height, width, max_latents, stream)) {}
Decoder::~Decoder() = default;
Decoder::Decoder(Decoder&&) noexcept = default;
Decoder& Decoder::operator=(Decoder&&) noexcept = default;

Frames Decoder::decode(const Block& block) {
  Impl& d = *impl_;
  gpu::DeviceGuard guard(d.device);
  d.validate(block);
  const bool first = d.steps == 0;
  d.prepare_lr(block, first);
  auto* out = reinterpret_cast<bf16*>(d.output.at(0));
  int written = 0;
  for (int i = 0; i < block.frames; ++i) written += d.run_step(block, i, first, out + std::size_t(written) * d.frame_elems());
  return {out, written, d.dims.height * spatial_factor, d.dims.width * spatial_factor};
}

}
