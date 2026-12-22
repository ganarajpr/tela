#pragma once

// Shifted-window schedule shared by SolH3DWDHead and FastVideoDecoder (the Sol NonCausalViT3D layout):
// 16x16 spatial windows over 5-latent temporal windows, odd layers shifted by (8, 2), 4 registers + 1 zero
// token at the end of every block, q/k/v kept in a 2-block ring.

#include "models/h3/kernels/dwd_kernels.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <utility>
#include <vector>

namespace tela::model::dwd {

struct ShiftSchedule {
  int shift_s = 0;
  int shift_t = 0;
  struct BlockStep {
    std::vector<int> q_idx;
    std::vector<int> k_idx;
    std::vector<int> tile_win;
    std::vector<int> tile_q0;
    std::vector<int> blocks_done;
    std::vector<WindowDesc> descs;
  };
  std::vector<BlockStep> steps;
};

struct DwdGeometry {
  int t = 0;
  int h = 0;
  int w = 0;
  int nb = 0;
  int slot_rows = 0;
  int total_rows = 0;
  std::vector<int> row_start;
  std::array<ShiftSchedule, 2> shifts;
};

inline std::vector<std::pair<int, int>> axis_spans(int n, int shift, int size) {
  std::vector<std::pair<int, int>> out;
  const int count = (n + shift + size - 1) / size;
  for (int i = 0; i < count; ++i) {
    const int lo = std::max(i * size - shift, 0);
    const int hi = std::min((i + 1) * size - shift, n);
    if (hi > lo) out.emplace_back(lo, hi);
  }
  return out;
}

inline DwdGeometry build_geometry(int t_dim, int h_dim, int w_dim) {
  DwdGeometry g;
  g.t = t_dim;
  g.h = h_dim;
  g.w = w_dim;
  const int hw = h_dim * w_dim;
  g.nb = (t_dim + k_block_t - 1) / k_block_t;
  g.slot_rows = k_block_t * hw + k_global;
  g.row_start.resize(g.nb + 1);
  for (int b = 0; b <= g.nb; ++b) g.row_start[b] = std::min(b * k_block_t, t_dim) * hw + b * k_global;
  g.total_rows = g.row_start[g.nb];

  auto slot_of = [&](int t, int y, int x) {
    const int b = t / k_block_t;
    return (b % k_ring) * g.slot_rows + (t - b * k_block_t) * hw + y * w_dim + x;
  };
  auto gslot_of = [&](int b, int s) {
    return (b % k_ring) * g.slot_rows + (g.row_start[b + 1] - g.row_start[b] - k_global) + s;
  };

  constexpr std::array<std::pair<int, int>, 2> k_shift_cfg = {{{0, 0}, {k_window / 2, k_time_shift}}};
  for (int si = 0; si < 2; ++si) {
    ShiftSchedule& sched = g.shifts[si];
    sched.shift_s = k_shift_cfg[si].first;
    sched.shift_t = k_shift_cfg[si].second;
    sched.steps.resize(g.nb);
    std::vector<int> done_at(g.nb, 0);

    for (auto [t_lo, t_hi] : axis_spans(t_dim, sched.shift_t, k_block_t)) {
      const int b0 = t_lo / k_block_t;
      const int b1 = (t_hi - 1) / k_block_t;
      auto& step = sched.steps[b1];

      std::vector<int> gk;
      gk.reserve(std::size_t(b1 - b0 + 1) * k_global);
      for (int b = b0; b <= b1; ++b)
        for (int s = 0; s < k_global; ++s) gk.push_back(gslot_of(b, s));

      for (auto [y_lo, y_hi] : axis_spans(h_dim, sched.shift_s, k_window)) {
        for (auto [x_lo, x_hi] : axis_spans(w_dim, sched.shift_s, k_window)) {
          const int q_off = int(step.q_idx.size());
          const int k_off = int(step.k_idx.size());
          for (int t = t_lo; t < t_hi; ++t)
            for (int y = y_lo; y < y_hi; ++y)
              for (int x = x_lo; x < x_hi; ++x) {
                const int sl = slot_of(t, y, x);
                step.q_idx.push_back(sl);
                step.k_idx.push_back(sl);
              }
          const int q_len = int(step.q_idx.size()) - q_off;
          step.k_idx.insert(step.k_idx.end(), gk.begin(), gk.end());
          const int win_id = int(step.descs.size());
          step.descs.push_back({q_off, q_len, k_off, int(step.k_idx.size()) - k_off});
          for (int q0 = 0; q0 < q_len; q0 += 64) {
            step.tile_win.push_back(win_id);
            step.tile_q0.push_back(q0);
          }
        }
      }
      for (int b = b0; b <= b1; ++b) done_at[b] = std::max(done_at[b], b1);
    }

    for (int b = 0; b < g.nb; ++b) {
      auto& step = sched.steps[b];
      const int len_b = g.row_start[b + 1] - g.row_start[b];
      const int s0 = (b % k_ring) * g.slot_rows;
      const int q_off = int(step.q_idx.size());
      const int k_off = int(step.k_idx.size());
      for (int s = 0; s < k_global; ++s) step.q_idx.push_back(gslot_of(b, s));
      for (int r = 0; r < len_b; ++r) step.k_idx.push_back(s0 + r);
      const int win_id = int(step.descs.size());
      step.descs.push_back({q_off, k_global, k_off, len_b});
      for (int q0 = 0; q0 < k_global; q0 += 64) {
        step.tile_win.push_back(win_id);
        step.tile_q0.push_back(q0);
      }
      for (int c = 0; c < g.nb; ++c)
        if (done_at[c] == b) step.blocks_done.push_back(c);
    }
  }
  return g;
}

}
