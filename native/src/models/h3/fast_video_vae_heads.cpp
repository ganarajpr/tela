#include "models/h3/fast_video_vae_internal.h"

#include "core/check.h"
#include "kernels/norm/norm.h"
#include "models/h3/kernels/fast_video_vae_kernels.h"

#include <algorithm>
#include <cstdint>

namespace tela::model::fastvae {
namespace {

using Act = __nv_bfloat16;

constexpr std::size_t k_im2col_bytes = std::size_t(64) << 20;
constexpr int k_tap_rows = 8192;
constexpr int k_pointwise_rows = 1 << 18;

// lin is [co, 9*c]; the neighbourhood buffer is built for a bounded run of rows at a time.
void conv3x3(nn::Ctx& c, const nn::Linear& lin, nn::Tensor<const Act> x, int h, int w, int dilation,
             nn::Tensor<Act> out) {
  const int cols = 9 * x.cols;
  const int step = int(std::max<std::size_t>(1024, k_im2col_bytes / (std::size_t(cols) * sizeof(Act))));
  for (int r0 = 0; r0 < x.rows; r0 += step) {
    auto scope = c.scope();
    const int n = std::min(step, x.rows - r0);
    auto neighbourhood = c.alloc<Act>(n, cols);
    if (!c.is_measuring()) im2col3x3(x.data, h, w, x.cols, dilation, r0, n, neighbourhood.data, c.stream);
    lin.forward(c, neighbourhood, out.slice(r0, n));
  }
}

// y <- silu(group_norm(y)), x <- x + y
void norm_silu_add(nn::Ctx& c, const GroupNormW& gn, nn::Tensor<Act> x, nn::Tensor<Act> y, int frames, int hw,
                   int groups) {
  auto ws = c.alloc_ws(norm::group_norm_workspace_bytes(frames, hw, groups));
  if (!c.is_measuring())
    norm::group_norm_bf16(y.data, gn.w, gn.b, y.data, ws.data, frames, hw, y.cols, groups, k_eps, true, c.stream);
  nn::add_inplace(c, x, y);
}

void dense_block(nn::Ctx& c, const DenseBlock& blk, int groups, int dilation, nn::Tensor<Act> x, Act* hist,
                 bool is_first, int frames, int h, int w) {
  auto scope = c.scope();
  const int hw = h * w;
  auto spatial = c.alloc<Act>(x.rows, x.cols);
  conv3x3(c, blk.conv, x, h, w, dilation, spatial);
  auto taps = c.alloc<Act>(x.rows, 3 * x.cols);
  if (!c.is_measuring()) {
    temporal_stack(spatial.data, hist, is_first, frames, hw, x.cols, taps.data, c.stream);
    history_update(spatial.data, hist, is_first, frames, hw, x.cols, c.stream);
  }
  blk.mix.forward(c, taps, spatial);
  norm_silu_add(c, blk.norm, x, spatial, frames, hw, groups);
}

void depthwise_block(nn::Ctx& c, const DwBlock& blk, nn::Tensor<Act> x, Act* hist, bool is_first, int frames, int h,
                     int w) {
  auto scope = c.scope();
  const int hw = h * w;
  auto spatial = c.alloc<Act>(x.rows, x.cols);
  auto mixed = c.alloc<Act>(x.rows, x.cols);
  if (!c.is_measuring()) {
    depthwise3x3(x.data, frames, h, w, x.cols, blk.dw_w, blk.dw_b, spatial.data, c.stream);
    depthwise_temporal(spatial.data, hist, is_first, frames, hw, x.cols, blk.tdw_w, mixed.data, c.stream);
    history_update(spatial.data, hist, is_first, frames, hw, x.cols, c.stream);
  }
  for (int r0 = 0; r0 < x.rows; r0 += k_pointwise_rows) {
    auto piece = c.scope();
    const int n = std::min(k_pointwise_rows, x.rows - r0);
    auto wide = blk.pw1(c, mixed.slice(r0, n));
    if (!c.is_measuring()) silu_inplace(wide.data, std::int64_t(wide.numel()), c.stream);
    auto back = blk.pw2(c, wide);
    nn::add_inplace(c, x.slice(r0, n), back);
  }
}

}

void run_anchor(nn::Ctx& c, const Weights& w, const dwd::DwdGeometry& geo, nn::Tensor<const Act> x,
                nn::Tensor<Act> out) {
  auto scope = c.scope();
  const int hw = geo.h * geo.w;
  auto keys = c.alloc<Act>(geo.t * hw, k_anchor_heads * k_anchor_head_dim);
  for (int b = 0; b < geo.nb; ++b) {
    const int rows = geo.row_start[b + 1] - geo.row_start[b] - dwd::k_global;
    w.k_proj.forward(c, x.slice(geo.row_start[b], rows), keys.slice(b * dwd::k_block_t * hw, rows));
  }
  auto weights = c.alloc<float>(hw * k_anchor_heads, geo.t);
  auto summary = c.alloc<Act>(hw, 3 * dwd::k_dim);
  if (!c.is_measuring()) {
    anchor_weights(keys.data, w.query, geo.t, hw, weights.data, c.stream);
    anchor_pool(x.data, weights.data, geo.t, hw, summary.data, c.stream);
  }
  w.anchor_proj.forward(c, summary, out);
  for (int i = 0; i < k_anchor_convs; ++i) {
    auto step = c.scope();
    auto y = c.alloc<Act>(hw, k_anchor_c);
    conv3x3(c, w.anchor_conv[std::size_t(i)], out, geo.h, geo.w, 1, y);
    norm_silu_add(c, w.anchor_norm[std::size_t(i)], out, y, 1, hw, k_anchor_groups);
  }
}

void run_tap(nn::Ctx& c, const Weights& w, int tap, const dwd::DwdGeometry& geo, nn::Tensor<Act> x,
             nn::Tensor<const Act> anchor) {
  const int hw = geo.h * geo.w;
  for (int b = 0; b < geo.nb; ++b) {
    const int r0 = geo.row_start[b];
    const int rows = geo.row_start[b + 1] - r0 - dwd::k_global;
    for (int off = 0; off < rows; off += k_tap_rows) {
      auto scope = c.scope();
      const int n = std::min(k_tap_rows, rows - off);
      auto h = x.slice(r0 + off, n);
      auto joined = c.alloc<Act>(n, dwd::k_dim + k_anchor_c);
      if (!c.is_measuring()) concat_anchor(h.data, anchor.data, n, off, hw, joined.data, c.stream);
      auto gate = w.tap_gate[std::size_t(tap)](c, joined);
      if (!c.is_measuring()) gate_anchor(gate.data, anchor.data, n, off, hw, c.stream);
      auto up = w.tap_up[std::size_t(tap)](c, gate);
      nn::add_inplace(c, h, up);
    }
  }
}

DetailState alloc_detail_state(nn::Ctx& c, const Config& cfg, int h_lat, int w_lat) {
  DetailState s;
  if (!cfg.use_detail) return s;
  const int quarter = h_lat * 4 * w_lat * 4;
  for (std::size_t i = 0; i < cfg.q_dil.size(); ++i) s.q.push_back(c.alloc<Act>(2 * quarter, k_q_c));
  for (int i = 0; i < k_h_blocks; ++i) s.h.push_back(c.alloc<Act>(2 * quarter * 4, k_h_c));
  for (int i = 0; i < cfg.f_depth; ++i) s.f.push_back(c.alloc<Act>(2 * quarter * 16, k_f_c));
  return s;
}

void run_detail(nn::Ctx& c, const Weights& w, const Config& cfg, DetailState& state, bool is_first,
                const Act* patches, const float* base, int pf0, int frames, int h_lat, int w_lat,
                nn::Tensor<Act> delta) {
  auto scope = c.scope();
  const int qh = h_lat * 4, qw = w_lat * 4;

  auto quarter = c.alloc<Act>(frames * qh * qw, k_q_c);
  if (!c.is_measuring())
    unpatchify_q(patches, h_lat, w_lat, pf0, frames, base, w.rgb_q.w, w.rgb_q.b, quarter.data, c.stream);
  for (std::size_t i = 0; i < w.q_blocks.size(); ++i)
    dense_block(c, w.q_blocks[i], k_q_groups, cfg.q_dil[i], quarter, state.q[i].data, is_first, frames, qh, qw);

  auto half = c.alloc<Act>(frames * qh * qw * 4, k_h_c);
  {
    auto up_scope = c.scope();
    auto up = w.up_h(c, quarter);
    if (!c.is_measuring())
      shuffle_inject(up.data, frames, qh, qw, k_h_c, base, 2, w.rgb_h.w, w.rgb_h.b, half.data, c.stream);
  }
  for (std::size_t i = 0; i < w.h_blocks.size(); ++i)
    dense_block(c, w.h_blocks[i], k_h_groups, 1, half, state.h[i].data, is_first, frames, qh * 2, qw * 2);

  auto full = c.alloc<Act>(frames * qh * qw * 16, k_f_c);
  {
    auto up_scope = c.scope();
    auto up = w.up_f(c, half);
    if (!c.is_measuring())
      shuffle_inject(up.data, frames, qh * 2, qw * 2, k_f_c, base, 1, w.rgb_f.w, w.rgb_f.b, full.data, c.stream);
  }
  for (std::size_t i = 0; i < w.f_blocks.size(); ++i)
    depthwise_block(c, w.f_blocks[i], full, state.f[i].data, is_first, frames, qh * 4, qw * 4);

  conv3x3(c, w.out_conv, full, qh * 4, qw * 4, 1, delta);
}

}
