#include "models/recavsr/stream.h"

#include "core/check.h"
#include "core/math.h"
#include "kernels/linear/blas.h"
#include "kernels/linear/linear.h"
#include "kernels/norm/norm.h"
#include "models/recavsr/config.h"
#include "models/recavsr/kernels/stem.h"

#include <algorithm>
#include <cstddef>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tela::recavsr {
namespace {

using bf16 = __nv_bfloat16;

constexpr std::size_t k_workspace = std::size_t(64) << 20;

// Layout: geometry of the two convs on their zero-padded channel-last grids. conv1 (stride 1) reads the unshuffled frame on
// a [rows + 3, cols + 2] grid; output row y * pitch + x, tap (dy, dx) is a row offset dy * pitch + dx. conv2 (stride
// 2) reads four phase grids [rows/2 + 2, cols/2 + 1] padded top/left; kernel row ky maps to phase (ky != 1) and row
// offset (ky != 0), and likewise for columns.
struct Grid {
  int rows, cols, pitch, cells;
};

Grid conv1_grid(const LqState& s) {
  const int rows = s.height / vae_stride, cols = s.width / vae_stride;
  return {rows, cols, cols + 2, (rows + 3) * (cols + 2)};
}

Grid conv2_grid(const LqState& s) {
  const int rows = s.height / token_stride, cols = s.width / token_stride;
  return {rows, cols, cols + 1, (rows + 2) * (cols + 1)};
}

// conv1's 36 taps as a single int8 product over their im2col: the per-time-tap partial sums cancel too much to be
// rounded to bf16 separately.
void quantized_conv1(const Conv& conv, const Grid& g, LqState& s, int endpoint, cudaStream_t stream) {
  const bf16* taps[lq_taps];
  for (int dt = 0; dt < lq_taps_t; ++dt) {
    const bf16* frame = s.rgb[std::size_t(std::max(endpoint - 3 + dt, 0) % 4)];
    for (int dy = 0; dy < 3; ++dy)
      for (int dx = 0; dx < 3; ++dx) taps[dt * 9 + dy * 3 + dx] = frame + std::size_t(dy * g.pitch + dx) * conv.in;
  }
  kernels::quantize_taps(taps, lq_taps, conv.in, g.rows * g.pitch, s.q_conv1.codes, s.q_conv1.scale, stream);
  linear::int8::multiply(s.q_conv1.view(), conv.q, s.product, stream);
}

void tap_gemm(const Conv& conv, int tap, const bf16* x, int m, float* acc, bool first, void* workspace,
              cudaStream_t stream) {
  linear::dense_gemm({.w = conv.taps + std::size_t(tap) * conv.out * conv.in,
                      .x = x,
                      .y = acc,
                      .m = m,
                      .n = conv.out,
                      .k = conv.in,
                      .ab_type = CUDA_R_16BF,
                      .cd_type = CUDA_R_32F,
                      .compute = CUBLAS_COMPUTE_32F,
                      .beta = first ? 0.f : 1.f,
                      .workspace = workspace,
                      .workspace_bytes = k_workspace},
                     stream);
}

// conv1 output at RGB endpoint e (inputs e-3..e, the first frame repeated before the start) -> conv2's input ring.
void run_conv1(const Stem& stem, LqState& s, int endpoint, cudaStream_t stream) {
  const Grid g = conv1_grid(s);
  const int mid = endpoint / 2;
  if (stem.conv1.quantized) {
    quantized_conv1(stem.conv1, g, s, endpoint, stream);
    kernels::conv_finish_bf16(s.product, g.rows, g.cols, g.pitch, stem.conv1.out, stem.conv1.bias, stem.conv1.norm, eps,
                               kernels::Layout::stride2_phases, s.mid[std::size_t(mid % 4)], stream);
    return;
  }
  for (int dt = 0; dt < lq_taps_t; ++dt) {
    const bf16* frame = s.rgb[std::size_t(std::max(endpoint - 3 + dt, 0) % 4)];
    for (int dy = 0; dy < 3; ++dy)
      for (int dx = 0; dx < 3; ++dx) {
        const int tap = dt * 9 + dy * 3 + dx;
        tap_gemm(stem.conv1, tap, frame + std::size_t(dy * g.pitch + dx) * stem.conv1.in, g.rows * g.pitch, s.acc,
                 tap == 0, s.workspace, stream);
      }
  }
  kernels::conv_finish(s.acc, g.rows, g.cols, g.pitch, stem.conv1.out, stem.conv1.bias, stem.conv1.norm, eps,
                       kernels::Layout::stride2_phases, s.mid[std::size_t(mid % 4)], stream);
}

// conv2 output at mid endpoint j -> one latent frame of LQ tokens.
void run_conv2(const Stem& stem, LqState& s, int endpoint, bf16* tokens, cudaStream_t stream) {
  const Grid g = conv2_grid(s);
  const std::size_t phase = std::size_t(g.cells) * stem.conv2.in;
  const int q = stem.conv2.q_taps;
  const bf16* taps[lq_taps];
  for (int dt = 0; dt < lq_taps_t; ++dt) {
    const bf16* frame = s.mid[std::size_t(std::max(endpoint - 3 + dt, 0) % 4)];
    for (int ky = 0; ky < 3; ++ky)
      for (int kx = 0; kx < 3; ++kx) {
        const int tap = dt * 9 + ky * 3 + kx;
        const int p = (ky != 1) * 2 + (kx != 1);
        const std::size_t offset = std::size_t((ky != 0) * g.pitch + (kx != 0)) * stem.conv2.in;
        taps[tap] = frame + p * phase + offset;
      }
  }
  if (q) {
    kernels::quantize_taps(taps, q, stem.conv2.in, g.rows * g.pitch, s.q_conv2.codes, s.q_conv2.scale, stream);
    linear::int8::multiply(s.q_conv2.view(), stem.conv2.q, s.product, stream);
  }
  for (int tap = q; tap < lq_taps; ++tap)
    tap_gemm(stem.conv2, tap, taps[tap], g.rows * g.pitch, s.acc, tap == q, s.workspace, stream);
  if (q) {
    kernels::conv_finish_mixed(q < lq_taps ? s.acc : nullptr, s.product, g.rows, g.cols, g.pitch, stem.conv2.out,
                               stem.conv2.bias, stem.conv2.norm, eps, kernels::Layout::tokens, tokens, stream);
    return;
  }
  kernels::conv_finish(s.acc, g.rows, g.cols, g.pitch, stem.conv2.out, stem.conv2.bias, stem.conv2.norm, eps,
                       kernels::Layout::tokens, tokens, stream);
}

// The block's LQ frames through both causal convs: writes one token frame per conv2 output into `tokens`.
void lq_convs(const Stem& stem, LqState& s, const bf16* lq, int rgb_frames, bf16* tokens, cudaStream_t stream) {
  const std::size_t token_frame = std::size_t(s.height / token_stride) * (s.width / token_stride) * lq_hidden2;
  int emitted = 0;
  for (int i = 0; i < rgb_frames; ++i) {
    const int f = s.rgb_seen + i;
    kernels::unshuffle_pad(lq, rgb_frames, i, s.height, s.width, s.rgb[std::size_t(f % 4)], stream);
    if (f % 2) continue;
    run_conv1(stem, s, f, stream);
    const int mid = f / 2;
    if (mid % 2) continue;
    run_conv2(stem, s, mid, tokens + std::size_t(emitted++) * token_frame, stream);
  }
  s.rgb_seen += rgb_frames;
}

}

int next_latents(const Session& s) { return s.latent_offset == 0 ? prefix_latents : body_latents; }
int next_rgb(const Session& s) { return s.latent_offset == 0 ? prefix_rgb : body_rgb; }

Session Session::create(const Weights& weights, std::span<const bf16> prompt, int height, int width,
                        cudaStream_t stream) {
  if (height <= 0 || width <= 0 || height % token_stride || width % token_stride)
    throw std::invalid_argument("recavsr session: geometry must be positive multiples of 32");
  if (weights.blocks.size() != std::size_t(block_count))
    throw std::invalid_argument("recavsr session: needs all DiT layers");
  std::vector<int> layers(block_count);
  std::iota(layers.begin(), layers.end(), 0);
  Session s{.weights = &weights,
            .cond = Conditioning::prepare(weights, prompt, inference_timestep, stream),
            .rope = Rope::build(height / token_stride, width / token_stride, stream),
            .caches = Caches::create(layers, (height / token_stride) * (width / token_stride)),
            .height = height,
            .width = width};
  s.lq.height = height;
  s.lq.width = width;

  const std::size_t latent_plane = std::size_t(height / vae_stride) * (width / vae_stride);
  const Grid g1 = conv1_grid(s.lq), g2 = conv2_grid(s.lq);
  const std::size_t rgb_bytes = round_up(std::size_t(g1.cells) * lq_unshuffled * sizeof(bf16), 256);
  const std::size_t mid_bytes = round_up(4 * std::size_t(g2.cells) * lq_hidden1 * sizeof(bf16), 256);
  const std::size_t acc_bytes = round_up(std::max(std::size_t(g1.rows) * g1.pitch * lq_hidden1,
                                                  std::size_t(g2.rows) * g2.pitch * lq_hidden2) * sizeof(float), 256);
  const bool quantized = weights.stem.conv1.quantized;
  const std::size_t q_bytes = quantized ? linear::int8::coded_bytes(linear::Input::plain, g1.rows * g1.pitch, lq_taps * lq_unshuffled) : 0;
  const int c2 = weights.stem.conv2.q_taps;
  const std::size_t q2_bytes = c2 ? linear::int8::coded_bytes(linear::Input::plain, g2.rows * g2.pitch, c2 * lq_hidden1) : 0;
  const std::size_t product_bytes = quantized ? round_up(std::size_t(g1.rows) * g1.pitch * lq_hidden1 * sizeof(bf16), 256) : 0;
  s.lq.arena.resize(4 * rgb_bytes + 4 * mid_bytes + acc_bytes + k_workspace + q_bytes + q2_bytes + product_bytes);
  std::size_t at = 0;
  for (auto& p : s.lq.rgb) p = reinterpret_cast<bf16*>(s.lq.arena.at(std::exchange(at, at + rgb_bytes)));
  for (auto& p : s.lq.mid) p = reinterpret_cast<bf16*>(s.lq.arena.at(std::exchange(at, at + mid_bytes)));
  if (quantized) {
    s.lq.q_conv1 = linear::int8::coded_at(s.lq.arena.at(std::exchange(at, at + q_bytes)), g1.rows * g1.pitch, lq_taps * lq_unshuffled);
    if (c2) s.lq.q_conv2 = linear::int8::coded_at(s.lq.arena.at(std::exchange(at, at + q2_bytes)), g2.rows * g2.pitch, c2 * lq_hidden1);
    s.lq.product = reinterpret_cast<bf16*>(s.lq.arena.at(std::exchange(at, at + product_bytes)));
  }
  s.lq.acc = reinterpret_cast<float*>(s.lq.arena.at(std::exchange(at, at + acc_bytes)));
  s.lq.workspace = s.lq.arena.at(at);
  // Layout: phase-grid borders are never written: zero them once.
  CUDA_CHECK(cudaMemsetAsync(s.lq.mid[0], 0, 4 * mid_bytes, stream));

  const std::size_t recycle_bytes = round_up(latent_channels * body_latents * latent_plane * sizeof(bf16), 256);
  const std::size_t zero_bytes = round_up(latent_channels * prefix_latents * latent_plane * sizeof(bf16), 256);
  const std::size_t head_bytes = round_up(hidden * sizeof(float), 256);
  s.arena.resize(recycle_bytes + zero_bytes + 2 * head_bytes);
  s.recycle = reinterpret_cast<bf16*>(s.arena.at(0));
  s.zeros = reinterpret_cast<bf16*>(s.arena.at(recycle_bytes));
  s.head_shift = reinterpret_cast<float*>(s.arena.at(recycle_bytes + zero_bytes));
  s.head_scale = reinterpret_cast<float*>(s.arena.at(recycle_bytes + zero_bytes + head_bytes));
  CUDA_CHECK(cudaMemsetAsync(s.zeros, 0, zero_bytes, stream));
  kernels::head_modulation(weights.stem.head_table, s.cond.temb, hidden, s.head_shift, s.head_scale, stream);
  gpu::sync_setup(stream);
  return s;
}

void step(nn::Ctx& c, Session& s, const bf16* lq, const float* noise, float* latents) {
  const bool live = !c.is_measuring();
  const Stem& stem = s.weights->stem;
  const int frames = next_latents(s), rgb = next_rgb(s);
  const int lh = s.height / vae_stride, lw = s.width / vae_stride;
  const int rows = frames * (s.height / token_stride) * (s.width / token_stride);
  auto scope = c.scope();

  auto patches = c.alloc<bf16>(rows, latent_channels * 4);
  if (live) kernels::patchify(noise, true, frames, lh, lw, patches.data, c.stream);
  auto state = stem.patch(c, patches);

  auto lq_mid = c.alloc<bf16>(rows, lq_hidden2);
  if (live) lq_convs(stem, s.lq, lq, rgb, lq_mid.data, c.stream);
  auto lq_tokens = stem.lq_out(c, lq_mid);
  if (live) norm::add_inplace(state.data, lq_tokens.data, state.numel(), c.stream);

  if (live) kernels::patchify(s.latent_offset == 0 ? s.zeros : s.recycle, false, frames, lh, lw, patches.data, c.stream);
  auto recycled = stem.patch(c, patches);
  auto recycle_tokens = stem.recycle(c, recycled);
  if (live) norm::add_inplace(state.data, recycle_tokens.data, state.numel(), c.stream);

  forward_layers(c, *s.weights, s.cond, s.rope, s.caches, s.latent_offset, state);

  auto normed = c.alloc<bf16>(rows, hidden);
  if (live)
    norm::layer_ada_broadcast(state.data, nullptr, eps, s.head_shift, s.head_scale, rows, hidden, normed.data, c.stream);
  auto prediction = stem.head(c, normed);
  if (!live) return;
  kernels::residual(prediction.data, noise, frames, lh, lw, latents, body_latents, s.recycle, c.stream);
  s.latent_offset += frames;
}

}
