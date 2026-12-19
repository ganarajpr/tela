#include "models/recavsr/conditioning.h"

#include "core/check.h"
#include "core/math.h"
#include "kernels/norm/norm.h"
#include "models/recavsr/config.h"
#include "models/recavsr/kernels/attention.h"
#include "nn/ctx.h"
#include "nn/norm.h"

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace tela::recavsr {
namespace {

using bf16 = __nv_bfloat16;

std::vector<bf16> sinusoid(float timestep) {
  constexpr int half = freq_dim / 2;
  const float log_period = -float(std::log(10000.0));
  std::vector<bf16> out(freq_dim);
  for (int i = 0; i < half; ++i) {
    const float arg = timestep * std::exp(float(i) * log_period / float(half));
    out[i] = __float2bfloat16_rn(float(std::cos(double(arg))));
    out[half + i] = __float2bfloat16_rn(float(std::sin(double(arg))));
  }
  return out;
}

struct Outputs {
  nn::Tensor<bf16> temb, timestep_proj, context;
  std::vector<nn::Tensor<float>> modulation;
  std::vector<nn::Tensor<bf16>> cross_key, cross_value;
};

Outputs carve(Bump& bump, int blocks, int tokens) {
  const auto bf = [&](int rows, int cols) { return nn::Tensor<bf16>{bump.alloc<bf16>(std::size_t(rows) * cols), rows, cols}; };
  Outputs o{bf(1, hidden), bf(1, modulations * hidden), bf(tokens, hidden), {}, {}, {}};
  for (int b = 0; b < blocks; ++b) {
    o.modulation.push_back({bump.alloc<float>(std::size_t(modulations) * hidden), modulations, hidden});
    o.cross_key.push_back(bf(tokens, hidden));
    o.cross_value.push_back(bf(tokens, hidden));
  }
  return o;
}

void run(nn::Ctx& c, const Weights& w, const std::vector<bf16>& sinus, std::span<const bf16> prompt, int tokens,
         const Outputs& out) {
  const bool live = !c.is_measuring();
  auto t = c.alloc<bf16>(1, freq_dim);
  auto p = c.alloc<bf16>(tokens, text_dim);
  if (live) {
    CUDA_CHECK(cudaMemcpyAsync(t.data, sinus.data(), t.bytes(), cudaMemcpyHostToDevice, c.stream));
    CUDA_CHECK(cudaMemcpyAsync(p.data, prompt.data(), p.bytes(), cudaMemcpyHostToDevice, c.stream));
  }
  auto h = w.embedder.time_in(c, t);
  if (live) norm::silu(h.data, h.numel(), c.stream);
  w.embedder.time_out.forward(c, h, out.temb);
  auto s = c.alloc<bf16>(1, hidden);
  if (live) {
    CUDA_CHECK(cudaMemcpyAsync(s.data, out.temb.data, s.bytes(), cudaMemcpyDeviceToDevice, c.stream));
    norm::silu(s.data, s.numel(), c.stream);
  }
  w.embedder.time_proj.forward(c, s, out.timestep_proj);

  auto x = w.embedder.text_in(c, p);
  if (live) norm::gelu_tanh(x.data, x.numel(), c.stream);
  w.embedder.text_out.forward(c, x, out.context);

  for (std::size_t b = 0; b < w.blocks.size(); ++b) {
    const Block& blk = w.blocks[b];
    if (live) kernels::widen_sum(blk.modulation, out.timestep_proj.data, modulations * hidden, out.modulation[b].data, c.stream);
    auto scope = c.scope();
    auto k = blk.cross.k(c, out.context);
    nn::RmsNorm<bf16>{blk.cross.k_norm, eps}.forward(c, k, out.cross_key[b]);
    blk.cross.v.forward(c, out.context, out.cross_value[b]);
  }
}

}

Conditioning Conditioning::prepare(const Weights& weights, std::span<const bf16> prompt, float timestep,
                                   cudaStream_t stream) {
  if (prompt.empty() || prompt.size() % text_dim != 0)
    throw std::invalid_argument("recavsr conditioning: prompt must be [tokens, text_dim] bf16");
  const int tokens = int(prompt.size() / text_dim);
  const int blocks = int(weights.blocks.size());
  const std::vector<bf16> sinus = sinusoid(timestep);

  Bump sizing = Bump::measure();
  carve(sizing, blocks, tokens);
  Conditioning cond;
  cond.arena.resize(round_up(sizing.offset, 256));
  Bump bump = Bump::over(cond.arena.at(0), cond.arena.capacity());
  const Outputs out = carve(bump, blocks, tokens);

  nn::Ctx measure = nn::Ctx::measure();
  run(measure, weights, sinus, prompt, tokens, out);
  Arena scratch;
  scratch.resize(measure.total_bytes());
  nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity(), stream);
  run(c, weights, sinus, prompt, tokens, out);
  gpu::sync_setup(stream);

  cond.temb = out.temb.data;
  cond.timestep_proj = out.timestep_proj.data;
  cond.context = out.context.data;
  cond.tokens = tokens;
  for (int b = 0; b < blocks; ++b) cond.layers.push_back({out.modulation[b].data, out.cross_key[b].data, out.cross_value[b].data, tokens});
  return cond;
}

}
