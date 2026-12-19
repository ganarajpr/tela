#include "models/recavsr/dit.h"

#include "core/check.h"
#include "core/math.h"
#include "kernels/norm/norm.h"
#include "models/recavsr/config.h"
#include "nn/norm.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace tela::recavsr {
namespace {

using bf16 = __nv_bfloat16;

std::vector<double> rope_angles(int positions, int dim) {
  std::vector<double> out(std::size_t(positions) * (dim / 2));
  for (int p = 0; p < positions; ++p)
    for (int i = 0; i < dim / 2; ++i)
      out[std::size_t(p) * (dim / 2) + i] = double(p) / std::pow(double(rope_theta), double(2 * i) / double(dim));
  return out;
}

kernels::Frames frames_of(std::span<const int> positions) {
  if (positions.empty() || positions.size() > std::size_t(kernels::k_max_planes))
    throw std::invalid_argument("recavsr forward: bad frame count");
  kernels::Frames f{};
  f.count = int(positions.size());
  std::copy(positions.begin(), positions.end(), f.position);
  return f;
}

kernels::Frames one_frame(int position) {
  kernels::Frames f{};
  f.count = 1;
  f.position[0] = position;
  return f;
}

struct Plan {
  int rows, span, frames;
  kernels::Window window;
};

Plan plan_of(const Rope& rope, const Step& step, nn::Tensor<bf16> state, nn::Tensor<bf16> key,
             nn::Tensor<bf16> value) {
  const int span = rope.height * rope.width;
  const int frames = int(step.query_positions.size());
  if (span <= 0 || state.cols != recavsr::hidden || state.rows != frames * span)
    throw std::invalid_argument("recavsr forward: hidden state must be [frames * height * width, hidden]");
  if (key.rows != state.rows || value.rows != state.rows || key.cols != state.cols || value.cols != state.cols)
    throw std::invalid_argument("recavsr forward: key/value outputs must match the hidden state");
  const History& h = step.history;
  if (h.slots.size() != h.positions.size() || (!h.slots.empty() && (!h.key || !h.value)))
    throw std::invalid_argument("recavsr forward: history slots, positions and buffers disagree");
  if (std::max(int(h.slots.size()), h.capacity) + frames > kernels::k_max_planes)
    throw std::invalid_argument("recavsr forward: too many attention planes");
  return {state.rows, span, frames,
          {rope.height, rope.width, std::min(rope.height, window_rows), std::min(rope.width, window_cols)}};
}

void self_attention(nn::Ctx& c, const Block& block, const float* modulation, const Rope& rope, const Step& step,
                    const Plan& plan, nn::Tensor<bf16> state, nn::Tensor<bf16> key, nn::Tensor<bf16> value) {
  const bool live = !c.is_measuring();
  const SelfAttention& a = block.self;
  const std::size_t plane = std::size_t(plan.span) * recavsr::hidden;
  auto scope = c.scope();
  auto normed = c.alloc<bf16>(plan.rows, recavsr::hidden);
  if (live)
    norm::layer_ada_broadcast(state.data, nullptr, eps, modulation, modulation + recavsr::hidden, plan.rows,
                              recavsr::hidden, normed.data, c.stream);
  auto q = a.q(c, normed);
  auto k = a.k(c, normed);
  a.v.forward(c, normed, value);
  auto qn = nn::RmsNorm<bf16>{a.q_norm, eps}(c, q);
  auto kn = nn::RmsNorm<bf16>{a.k_norm, eps}(c, k);

  const History& h = step.history;
  kernels::Planes planes{};
  std::array<nn::Tensor<bf16>, kernels::k_max_planes> past{};
  const std::size_t reserve = std::max(h.slots.size(), std::size_t(h.capacity));
  for (std::size_t i = 0; i < reserve; ++i) past[i] = c.alloc<bf16>(plan.span, recavsr::hidden);
  auto current = c.alloc<bf16>(plan.rows, recavsr::hidden);
  auto out = c.alloc<bf16>(plan.rows, recavsr::hidden);
  if (live) {
    const kernels::Frames frames = frames_of(step.query_positions);
    kernels::rope(kn.data, key.data, heads, frames, kernels::Rotate::spatial, rope.rotary, c.stream);
    kernels::rope(qn.data, q.data, heads, frames, kernels::Rotate::both, rope.rotary, c.stream);
    kernels::rope(key.data, current.data, heads, frames, kernels::Rotate::temporal, rope.rotary, c.stream);
    for (std::size_t i = 0; i < h.slots.size(); ++i) {
      const std::size_t at = std::size_t(h.slots[i]) * plane;
      kernels::rope(h.key + at, past[i].data, heads, one_frame(h.positions[i]), kernels::Rotate::temporal,
                    rope.rotary, c.stream);
      planes.key[planes.count] = past[i].data;
      planes.value[planes.count++] = h.value + at;
    }
    for (int f = 0; f < plan.frames; ++f) {
      planes.key[planes.count] = current.data + std::size_t(f) * plane;
      planes.value[planes.count++] = value.data + std::size_t(f) * plane;
    }
    kernels::attend_window(q.data, plan.frames, planes, plan.window, heads, out.data, c.stream);
  }
  auto y = a.out(c, out);
  if (live) norm::gate_broadcast(state.data, y.data, modulation + 2 * recavsr::hidden, plan.rows, recavsr::hidden, c.stream);
}

void cross_attention(nn::Ctx& c, const Block& block, const LayerConditioning& cond, const Plan& plan,
                     nn::Tensor<bf16> state) {
  const bool live = !c.is_measuring();
  const SelfAttention& a = block.cross;
  auto scope = c.scope();
  auto normed = c.alloc<bf16>(plan.rows, recavsr::hidden);
  if (live)
    norm::layer_norm(state.data, block.cross_norm_weight, block.cross_norm_bias, plan.rows, recavsr::hidden, eps,
                     normed.data, c.stream);
  auto q = a.q(c, normed);
  auto qn = nn::RmsNorm<bf16>{a.q_norm, eps}(c, q);
  auto out = c.alloc<bf16>(plan.rows, recavsr::hidden);
  if (live) kernels::attend_dense(qn.data, plan.rows, cond.cross_key, cond.cross_value, cond.tokens, heads, out.data, c.stream);
  auto y = a.out(c, out);
  if (live) norm::add_inplace(state.data, y.data, y.numel(), c.stream);
}

void feed_forward(nn::Ctx& c, const Block& block, const float* modulation, const Plan& plan, nn::Tensor<bf16> state) {
  const bool live = !c.is_measuring();
  auto scope = c.scope();
  auto normed = c.alloc<bf16>(plan.rows, recavsr::hidden);
  if (live)
    norm::layer_ada_broadcast(state.data, nullptr, eps, modulation + 3 * recavsr::hidden,
                              modulation + 4 * recavsr::hidden, plan.rows, recavsr::hidden, normed.data, c.stream);
  auto y = block.ffn(c, normed);
  if (live) norm::gate_broadcast(state.data, y.data, modulation + 5 * recavsr::hidden, plan.rows, recavsr::hidden, c.stream);
}

}

Rope Rope::build(int height, int width, cudaStream_t stream) {
  if (height <= 0 || width <= 0) throw std::invalid_argument("recavsr rope: grid must be positive");
  const int span = height * width;
  const std::vector<double> ah = rope_angles(height, spatial_rope_dim);
  const std::vector<double> aw = rope_angles(width, spatial_rope_dim);
  const std::vector<double> at = rope_angles(rope_window_latents, temporal_rope_dim);
  constexpr int half_s = spatial_rope_dim / 2;
  std::vector<float> scos(std::size_t(span) * head_dim, 1.f), ssin(std::size_t(span) * head_dim, 0.f);
  for (int y = 0; y < height; ++y)
    for (int x = 0; x < width; ++x)
      for (int d = temporal_rope_dim; d < head_dim; ++d) {
        const int j = d - temporal_rope_dim;
        const double angle = j < spatial_rope_dim ? ah[std::size_t(y) * half_s + j / 2]
                                                  : aw[std::size_t(x) * half_s + (j - spatial_rope_dim) / 2];
        const std::size_t i = (std::size_t(y) * width + x) * head_dim + d;
        scos[i] = float(std::cos(angle));
        ssin[i] = float(std::sin(angle));
      }
  std::vector<float> tcos(at.size()), tsin(at.size());
  for (std::size_t i = 0; i < at.size(); ++i) {
    tcos[i] = float(std::cos(at[i]));
    tsin[i] = float(std::sin(at[i]));
  }

  Rope r;
  r.height = height;
  r.width = width;
  const std::size_t sbytes = round_up(scos.size() * sizeof(float), 256), tbytes = round_up(tcos.size() * sizeof(float), 256);
  r.arena.resize(2 * sbytes + 2 * tbytes);
  float* d_scos = reinterpret_cast<float*>(r.arena.at(0));
  float* d_ssin = reinterpret_cast<float*>(r.arena.at(sbytes));
  float* d_tcos = reinterpret_cast<float*>(r.arena.at(2 * sbytes));
  float* d_tsin = reinterpret_cast<float*>(r.arena.at(2 * sbytes + tbytes));
  CUDA_CHECK(cudaMemcpyAsync(d_scos, scos.data(), scos.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_ssin, ssin.data(), ssin.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_tcos, tcos.data(), tcos.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_tsin, tsin.data(), tsin.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  gpu::sync_setup(stream);
  r.rotary = {d_scos, d_ssin, d_tcos, d_tsin, span, temporal_rope_dim, rope_window_latents};
  return r;
}

int rolling_origin(int start, int frames) {
  if (start < 0 || frames <= 0 || frames > rope_window_latents)
    throw std::invalid_argument("recavsr: bad latent block");
  return std::max(0, start + frames - rope_window_latents);
}

void forward_layers(nn::Ctx& c, const Weights& weights, const Conditioning& cond, const Rope& rope, Caches& caches,
                    int start, nn::Tensor<bf16> state, int begin, int end) {
  const int span = rope.height * rope.width;
  if (span <= 0 || state.rows % span) throw std::invalid_argument("recavsr forward_layers: state is not whole frames");
  if (caches.layers.size() != weights.blocks.size() || cond.layers.size() != weights.blocks.size())
    throw std::invalid_argument("recavsr forward_layers: weights, conditioning and caches disagree");
  const int frames = state.rows / span;
  const int origin = rolling_origin(start, frames);
  std::vector<int> query(static_cast<std::size_t>(frames)), slots, positions;
  for (int f = 0; f < frames; ++f) query[std::size_t(f)] = start + f - origin;
  const std::size_t last = end < 0 ? weights.blocks.size() : std::size_t(end);
  if (begin < 0 || std::size_t(begin) > last || last > weights.blocks.size())
    throw std::invalid_argument("recavsr forward_layers: bad layer range");
  for (std::size_t i = std::size_t(begin); i < last; ++i) {
    KvCache& cache = caches.layers[i];
    history(cache, origin, slots, positions);
    const Step step{.query_positions = query,
                    .history = {.key = cache.key, .value = cache.value, .slots = slots, .positions = positions,
                                .capacity = cache.capacity}};
    auto scope = c.scope();
    auto key = c.alloc<bf16>(state.rows, recavsr::hidden);
    auto value = c.alloc<bf16>(state.rows, recavsr::hidden);
    forward(c, weights.blocks[i], cond.layers[i], rope, step, state, key, value);
    if (!c.is_measuring()) commit(cache, key.data, value.data, start, frames, c.stream);
  }
}

void forward(nn::Ctx& c, const Block& block, const LayerConditioning& cond, const Rope& rope, const Step& step,
             nn::Tensor<bf16> state, nn::Tensor<bf16> key, nn::Tensor<bf16> value) {
  const Plan plan = plan_of(rope, step, state, key, value);
  self_attention(c, block, cond.modulation, rope, step, plan, state, key, value);
  cross_attention(c, block, cond, plan, state);
  feed_forward(c, block, cond.modulation, plan, state);
}

}
