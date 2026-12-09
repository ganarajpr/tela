#include "check.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/math.h"
#include "l1/vidu_backbone_oracle.h"
#include "models/vidu_s3/dit.h"
#include "synth_safetensors.h"
#include "test_gpu_utils.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <numeric>
#include <string>
#include <vector>

namespace {

using namespace h3;
namespace v3 = h3::vidu_s3;
namespace fs = std::filesystem;
using check::require;
using test_gpu::sz;
using vidu_oracle::bf16_round;
using vidu_oracle::gelu_exact_f64;

std::int8_t decode_planar_w4a8(const std::uint8_t* packed_row, const std::uint8_t* gs_row, int k) noexcept {
  const int byte_idx = (k / 128) * 64 + (k % 64);
  const int shift = ((k % 128) / 64) * 4;
  const int nib = (packed_row[byte_idx] >> shift) & 0x0F;
  const int mag = (nib & 7) * static_cast<int>(gs_row[k / 16]);
  return static_cast<std::int8_t>((nib & 8) ? -mag : mag);
}

void quantize_w4a8_row(const double* x_row, const float* inv_smooth, int cols, int padded_cols,
                       std::vector<std::int8_t>& q_row, float& row_scale) {
  q_row.assign(static_cast<std::size_t>(padded_cols), 0);
  float amax = 0.0f;
  for (int c = 0; c < cols; ++c) {
    amax = std::max(amax, std::fabs(static_cast<float>(bf16_round(x_row[c])) * inv_smooth[c]));
  }
  row_scale = std::max(amax, 1.0e-8f) * (1.0f / 127.0f);
  for (int c = 0; c < cols; ++c) {
    const float v = static_cast<float>(bf16_round(x_row[c])) * inv_smooth[c];
    q_row[static_cast<std::size_t>(c)] =
        static_cast<std::int8_t>(static_cast<int>(std::clamp(std::nearbyintf(v / row_scale), -127.0f, 127.0f)));
  }
}

struct ProLinearData {
  int rows = 0, cols = 0, padded_cols = 0, num_ranks = 1;
  bool row_sharded = false, is_w4a8 = false;
  std::vector<__nv_bfloat16> bf16_w, bias;
  std::vector<std::uint8_t> packed, group_scale;
  std::vector<float> channel_scale, inv_smooth;

  std::vector<double> forward(const std::vector<double>& x, int m) const {
    std::vector<double> y(sz(m, rows), 0.0);
    if (!is_w4a8) {
      const int r_cols = (num_ranks == 1 || !row_sharded) ? cols : (cols / num_ranks);
      const int nr = (num_ranks == 1 || !row_sharded) ? 1 : num_ranks;
      for (int r = 0; r < m; ++r) {
        for (int n = 0; n < rows; ++n) {
          double acc = bias.empty() ? 0.0 : test_gpu::scalar_f64(bias[sz(n)]);
          for (int rk = 0; rk < nr; ++rk) {
            const std::size_t w_base = (sz(rk, rows) + sz(n)) * sz(r_cols);
            for (int k = 0; k < r_cols; ++k)
              acc += x[sz(r, cols) + sz(rk * r_cols + k)] * test_gpu::scalar_f64(bf16_w[w_base + sz(k)]);
          }
          y[sz(r, rows) + sz(n)] = acc;
        }
      }
      return y;
    }

    const int w_rows = row_sharded ? rows : (rows / num_ranks);
    const int w_cols = row_sharded ? (cols / num_ranks) : cols;
    const std::size_t cb = static_cast<std::size_t>(padded_cols / 2);
    const std::size_t gb = static_cast<std::size_t>(padded_cols / 16);
    std::vector<std::int8_t> q_row;
    for (int r = 0; r < m; ++r) {
      float rs = 0.0f;
      if (!row_sharded) quantize_w4a8_row(x.data() + sz(r, cols), inv_smooth.data(), w_cols, padded_cols, q_row, rs);
      for (int rk = 0; rk < num_ranks; ++rk) {
        if (row_sharded) {
          quantize_w4a8_row(x.data() + sz(r, cols) + sz(rk * w_cols), inv_smooth.data() + sz(rk, padded_cols), w_cols,
                            padded_cols, q_row, rs);
        }
        const std::uint8_t* p_base = packed.data() + sz(rk, w_rows) * cb;
        const std::uint8_t* g_base = group_scale.data() + sz(rk, w_rows) * gb;
        const float* c_base = channel_scale.data() + sz(rk, w_rows);
        for (int n = 0; n < w_rows; ++n) {
          std::int32_t acc = 0;
          for (int k = 0; k < padded_cols; ++k) {
            acc += static_cast<std::int32_t>(q_row[sz(k)]) *
                   static_cast<std::int32_t>(decode_planar_w4a8(p_base + sz(n) * cb, g_base + sz(n) * gb, k));
          }
          const double val = static_cast<double>((static_cast<float>(acc) * rs) * c_base[n]);
          if (row_sharded) y[sz(r, rows) + sz(n)] += val;
          else y[sz(r, rows) + sz(rk * w_rows + n)] = val;
        }
      }
      if (!bias.empty()) {
        for (int n = 0; n < rows; ++n) y[sz(r, rows) + sz(n)] += test_gpu::scalar_f64(bias[sz(n)]);
      }
    }
    return y;
  }
};

void fill_w4a8_arrays(test_gpu::Rng& rng, std::vector<std::uint8_t>& p, std::vector<std::uint8_t>& g,
                      std::vector<float>& c, std::vector<float>& s, double cs_scale) {
  for (auto& b : p) b = static_cast<std::uint8_t>(static_cast<std::uint32_t>(rng.uniform() * 256.0) & 0xFFu);
  for (auto& b : g) b = static_cast<std::uint8_t>(1 + static_cast<int>(rng.uniform() * 9.0));
  for (auto& v : c) v = static_cast<float>((0.3 + 0.7 * rng.uniform()) * cs_scale);
  for (auto& v : s) v = static_cast<float>(0.6 + 0.8 * rng.uniform());
}

ProLinearData make_pro_linear(test_gpu::Rng& rng, int rows, int cols, double scale, bool with_bias, bool is_w4a8,
                              int num_ranks, bool row_sharded) {
  ProLinearData d{rows, cols, 0, num_ranks, row_sharded, is_w4a8, {}, {}, {}, {}, {}, {}};
  if (with_bias) d.bias = test_gpu::rand_bf16(rng, sz(rows), scale * 0.2);
  if (!is_w4a8) {
    d.bf16_w = test_gpu::rand_bf16(rng, sz(rows, cols), scale);
    return d;
  }
  const int w_rows = row_sharded ? rows : (rows / num_ranks);
  const int w_cols = row_sharded ? (cols / num_ranks) : cols;
  d.padded_cols = h3::round_up(w_cols, 128);
  const std::size_t slices = sz(num_ranks, w_rows);
  d.packed.resize(slices * sz(d.padded_cols / 2));
  d.group_scale.resize(slices * sz(d.padded_cols / 16));
  d.channel_scale.resize(slices);
  d.inv_smooth.resize(sz(row_sharded ? num_ranks : 1, d.padded_cols));
  fill_w4a8_arrays(rng, d.packed, d.group_scale, d.channel_scale, d.inv_smooth, scale * 0.04);
  return d;
}

void add_pro_linear(test_synth::StBuilder& st, const std::string& base, const ProLinearData& d) {
  if (!d.is_w4a8) {
    std::vector<std::int64_t> shape =
        (d.num_ranks == 1) ? std::vector<std::int64_t>{d.rows, d.cols}
                           : (!d.row_sharded ? std::vector<std::int64_t>{d.num_ranks, d.rows / d.num_ranks, d.cols}
                                             : std::vector<std::int64_t>{d.num_ranks, d.rows, d.cols / d.num_ranks});
    st.add_bf16(base + ".weight", std::move(shape), d.bf16_w);
  } else {
    const int w_rows = d.row_sharded ? d.rows : (d.rows / d.num_ranks);
    if (d.num_ranks > 1) {
      st.add_u8(base + ".weight", {d.num_ranks, w_rows, d.padded_cols / 2}, d.packed);
      st.add_u8(base + ".group_scale", {d.num_ranks, w_rows, d.padded_cols / 16}, d.group_scale);
      st.add_f32(base + ".channel_scale", {d.num_ranks, w_rows}, d.channel_scale);
      st.add_f32(base + ".inv_smooth",
                 d.row_sharded ? std::vector<std::int64_t>{d.num_ranks, d.padded_cols}
                               : std::vector<std::int64_t>{d.padded_cols},
                 d.inv_smooth);
    } else {
      st.add_u8(base + ".weight", {w_rows, d.padded_cols / 2}, d.packed);
      st.add_u8(base + ".group_scale", {w_rows, d.padded_cols / 16}, d.group_scale);
      st.add_f32(base + ".channel_scale", {w_rows}, d.channel_scale);
      st.add_f32(base + ".inv_smooth", {d.padded_cols}, d.inv_smooth);
    }
  }
  if (!d.bias.empty()) st.add_bf16(base + ".bias", {d.rows}, d.bias);
}

struct ProMoeData {
  int hidden = 0, inter = 0, experts = 0, top_k = 0, num_ranks = 4, fc1_pad_k = 0, fc2_pad_k = 0;
  bool is_w4a8 = false;
  ProLinearData router_proj, router_gate;
  std::vector<float> expert_bias, fc1_cs, fc1_sm, fc2_cs, fc2_sm;
  std::vector<std::uint8_t> fc1_packed, fc1_gs, fc2_packed, fc2_gs;
  std::vector<__nv_bfloat16> fc1_bf16, fc2_bf16;

  std::vector<double> forward(const std::vector<double>& x, int m) const {
    auto feat = router_proj.forward(x, m);
    for (double& v : feat) v = bf16_round(gelu_exact_f64(bf16_round(v)));
    const auto logits = router_gate.forward(feat, m);

    std::vector<double> out(sz(m, hidden), 0.0);
    std::vector<std::int8_t> q_row;
    const int inter_r = inter / num_ranks;
    for (int t = 0; t < m; ++t) {
      std::vector<int> order(static_cast<std::size_t>(experts));
      std::iota(order.begin(), order.end(), 0);
      std::vector<double> sig(static_cast<std::size_t>(experts)), sc(static_cast<std::size_t>(experts));
      for (int e = 0; e < experts; ++e) {
        sig[sz(e)] = 1.0 / (1.0 + std::exp(-logits[sz(t, experts) + sz(e)]));
        sc[sz(e)] = sig[sz(e)] + static_cast<double>(expert_bias[sz(e)]);
      }
      std::partial_sort(order.begin(), order.begin() + top_k, order.end(), [&](int a, int b) {
        return sc[sz(a)] != sc[sz(b)] ? sc[sz(a)] > sc[sz(b)] : a < b;
      });
      double w_sum = 0.0;
      for (int k = 0; k < top_k; ++k) w_sum += sig[sz(order[sz(k)])];

      for (int slot = 0; slot < top_k; ++slot) {
        const int e = order[sz(slot)];
        const double wt = sig[sz(e)] / w_sum;
        std::vector<double> act(sz(inter), 0.0), down(sz(hidden), 0.0);
        if (is_w4a8) {
          const std::size_t cb1 = static_cast<std::size_t>(fc1_pad_k / 2), gb1 = static_cast<std::size_t>(fc1_pad_k / 16);
          const std::size_t cb2 = static_cast<std::size_t>(fc2_pad_k / 2), gb2 = static_cast<std::size_t>(fc2_pad_k / 16);
          float rs1 = 0.0f;
          quantize_w4a8_row(x.data() + sz(t, hidden), fc1_sm.data() + sz(e, fc1_pad_k), hidden, fc1_pad_k, q_row, rs1);
          for (int r = 0; r < num_ranks; ++r) {
            const std::size_t re = sz(r, experts) + sz(e);
            const std::uint8_t *p1 = fc1_packed.data() + re * sz(inter_r) * cb1, *g1 = fc1_gs.data() + re * sz(inter_r) * gb1;
            const float* c1 = fc1_cs.data() + re * sz(inter_r);
            for (int n = 0; n < inter_r; ++n) {
              std::int32_t acc = 0;
              for (int k = 0; k < fc1_pad_k; ++k)
                acc += static_cast<std::int32_t>(q_row[sz(k)]) *
                       static_cast<std::int32_t>(decode_planar_w4a8(p1 + sz(n) * cb1, g1 + sz(n) * gb1, k));
              act[sz(r * inter_r + n)] = bf16_round(gelu_exact_f64((static_cast<float>(acc) * rs1) * c1[n]));
            }
          }
          for (int r = 0; r < num_ranks; ++r) {
            const std::size_t re = sz(r, experts) + sz(e);
            float rs2 = 0.0f;
            quantize_w4a8_row(act.data() + sz(r * inter_r), fc2_sm.data() + re * sz(fc2_pad_k), inter_r, fc2_pad_k, q_row, rs2);
            const std::uint8_t *p2 = fc2_packed.data() + re * sz(hidden) * cb2, *g2 = fc2_gs.data() + re * sz(hidden) * gb2;
            const float* c2 = fc2_cs.data() + re * sz(hidden);
            for (int n = 0; n < hidden; ++n) {
              std::int32_t acc = 0;
              for (int k = 0; k < fc2_pad_k; ++k)
                acc += static_cast<std::int32_t>(q_row[sz(k)]) *
                       static_cast<std::int32_t>(decode_planar_w4a8(p2 + sz(n) * cb2, g2 + sz(n) * gb2, k));
              down[sz(n)] += static_cast<double>((static_cast<float>(acc) * rs2) * c2[n]);
            }
          }
        } else {
          for (int r = 0; r < num_ranks; ++r) {
            const std::size_t base = (sz(r, experts) + sz(e)) * sz(hidden, inter_r);
            for (int n = 0; n < inter_r; ++n) {
              double acc = 0.0;
              for (int k = 0; k < hidden; ++k)
                acc += x[sz(t, hidden) + sz(k)] * test_gpu::scalar_f64(fc1_bf16[base + sz(k, inter_r) + sz(n)]);
              act[sz(r * inter_r + n)] = bf16_round(gelu_exact_f64(acc));
            }
          }
          for (int r = 0; r < num_ranks; ++r) {
            const std::size_t base = (sz(r, experts) + sz(e)) * sz(inter_r, hidden);
            for (int n = 0; n < hidden; ++n) {
              double acc = 0.0;
              for (int k = 0; k < inter_r; ++k)
                acc += act[sz(r * inter_r + k)] * test_gpu::scalar_f64(fc2_bf16[base + sz(k, hidden) + sz(n)]);
              down[sz(n)] += acc;
            }
          }
        }
        for (int n = 0; n < hidden; ++n) out[sz(t, hidden) + sz(n)] += bf16_round(down[sz(n)]) * wt;
      }
    }
    return out;
  }
};

ProMoeData make_pro_moe(test_gpu::Rng& rng, int hidden, int inter, int experts, int top_k, int num_ranks, bool is_w4a8) {
  ProMoeData m;
  m.hidden = hidden; m.inter = inter; m.experts = experts; m.top_k = top_k; m.num_ranks = num_ranks; m.is_w4a8 = is_w4a8;
  const double s_hid = 0.35 / std::sqrt(static_cast<double>(hidden)), s_int = 0.35 / std::sqrt(static_cast<double>(inter));
  m.router_proj = make_pro_linear(rng, hidden, hidden, s_hid, false, false, num_ranks, false);
  m.router_gate = make_pro_linear(rng, experts, hidden, s_hid * 0.5, false, false, num_ranks, true);
  m.expert_bias.resize(static_cast<std::size_t>(experts));
  for (int e = 0; e < experts; ++e) m.expert_bias[sz(e)] = static_cast<float>(0.35 * (static_cast<double>(e) - 0.5 * experts) / experts);
  const int inter_r = inter / num_ranks;
  if (!is_w4a8) {
    m.fc1_bf16 = test_gpu::rand_bf16(rng, sz(num_ranks, experts) * sz(hidden, inter_r), s_hid);
    m.fc2_bf16 = test_gpu::rand_bf16(rng, sz(num_ranks, experts) * sz(inter_r, hidden), s_int);
    return m;
  }
  m.fc1_pad_k = h3::round_up(hidden, 128);
  m.fc2_pad_k = h3::round_up(inter_r, 128);
  const std::size_t re = sz(num_ranks, experts);
  m.fc1_packed.resize(re * sz(inter_r, m.fc1_pad_k / 2)); m.fc1_gs.resize(re * sz(inter_r, m.fc1_pad_k / 16));
  m.fc1_cs.resize(re * sz(inter_r)); m.fc1_sm.resize(sz(experts, m.fc1_pad_k));
  m.fc2_packed.resize(re * sz(hidden, m.fc2_pad_k / 2)); m.fc2_gs.resize(re * sz(hidden, m.fc2_pad_k / 16));
  m.fc2_cs.resize(re * sz(hidden)); m.fc2_sm.resize(re * sz(m.fc2_pad_k));
  fill_w4a8_arrays(rng, m.fc1_packed, m.fc1_gs, m.fc1_cs, m.fc1_sm, s_hid * 0.04);
  fill_w4a8_arrays(rng, m.fc2_packed, m.fc2_gs, m.fc2_cs, m.fc2_sm, s_int * 0.04);
  return m;
}

void add_pro_moe(test_synth::StBuilder& st, const std::string& pfx, const ProMoeData& m) {
  add_pro_linear(st, pfx + ".router.proj", m.router_proj);
  add_pro_linear(st, pfx + ".router.gate", m.router_gate);
  st.add_f32(pfx + ".router.expert_bias", {m.experts}, m.expert_bias);
  const int inter_r = m.inter / m.num_ranks;
  if (!m.is_w4a8) {
    st.add_bf16(pfx + ".experts.linear_fc1.weight", {m.num_ranks, m.experts, m.hidden, inter_r}, m.fc1_bf16);
    st.add_bf16(pfx + ".experts.linear_fc2.weight", {m.num_ranks, m.experts, inter_r, m.hidden}, m.fc2_bf16);
    return;
  }
  st.add_u8(pfx + ".experts.linear_fc1.weight", {m.num_ranks, m.experts, inter_r, m.fc1_pad_k / 2}, m.fc1_packed);
  st.add_u8(pfx + ".experts.linear_fc1.group_scale", {m.num_ranks, m.experts, inter_r, m.fc1_pad_k / 16}, m.fc1_gs);
  st.add_f32(pfx + ".experts.linear_fc1.channel_scale", {m.num_ranks, m.experts, inter_r}, m.fc1_cs);
  st.add_f32(pfx + ".experts.linear_fc1.inv_smooth", {m.experts, m.fc1_pad_k}, m.fc1_sm);
  st.add_u8(pfx + ".experts.linear_fc2.weight", {m.num_ranks, m.experts, m.hidden, m.fc2_pad_k / 2}, m.fc2_packed);
  st.add_u8(pfx + ".experts.linear_fc2.group_scale", {m.num_ranks, m.experts, m.hidden, m.fc2_pad_k / 16}, m.fc2_gs);
  st.add_f32(pfx + ".experts.linear_fc2.channel_scale", {m.num_ranks, m.experts, m.hidden}, m.fc2_cs);
  st.add_f32(pfx + ".experts.linear_fc2.inv_smooth", {m.num_ranks, m.experts, m.fc2_pad_k}, m.fc2_sm);
}

struct SynthProLayer {
  bool is_moe = false;
  ProLinearData x_adamod, c_adamod, a_adamod;
  ProLinearData x_qkv, x_proj, c_qkv, c_proj, a_qkv, a_proj;
  ProLinearData x_fc1, x_fc2, c_fc1, c_fc2, a_fc1, a_fc2;
  ProMoeData x_moe;
  std::vector<__nv_bfloat16> q_norm, k_norm, c_q_norm, c_k_norm, a_q_norm, a_k_norm, r_embed;
};

struct SynthProBackbone {
  static constexpr bool k_is_pro = true;
  v3::Task task = v3::Task::editing;
  bool is_w4a8 = true;
  int tp_ranks = 4, hidden = 256, heads = 4, head_dim = 64, layers = 2, ffn = 512, cond_ffn = 512;
  int num_experts = 8, expert_hidden = 512, top_k = 2, video_channels = 48, text_dim = 128, caption_length = 64;
  int dac_channels = 64, speech_channels = 128, ref_embs = 0;
  float rope_interp = 25.0f / 3.0f;

  ProLinearData patch_0, c_proj, a_0, t_lin1, t_lin2, final_mod, final_lin;
  std::vector<__nv_bfloat16> patch_1, a_1, y_emb;
  std::vector<SynthProLayer> blocks;
  fs::path dir;

  void build_and_write(const fs::path& root, std::uint64_t seed) {
    dir = root;
    fs::create_directories(dir);
    test_gpu::Rng rng(seed);
    const bool avatar = (task == v3::Task::avatar);
    const double s_hid = 0.4 / std::sqrt(static_cast<double>(hidden));
    const double s_ffn = 0.4 / std::sqrt(static_cast<double>(ffn));
    const double s_cffn = 0.4 / std::sqrt(static_cast<double>(cond_ffn));

    patch_0 = make_pro_linear(rng, hidden, video_channels, 0.25, true, false, 1, false);
    patch_1 = test_gpu::rand_bf16(rng, sz(hidden), 0.15, 1.0);
    y_emb = test_gpu::rand_bf16(rng, sz(caption_length, text_dim), 0.1);
    c_proj = make_pro_linear(rng, hidden, text_dim, 0.2, true, false, 1, false);
    if (avatar) {
      a_0 = make_pro_linear(rng, hidden, dac_channels + speech_channels, 0.2, true, false, 1, false);
      a_1 = test_gpu::rand_bf16(rng, sz(hidden), 0.15, 1.0);
    }
    t_lin1 = make_pro_linear(rng, hidden, 256, 0.1, true, false, 1, false);
    t_lin2 = make_pro_linear(rng, hidden, hidden, s_hid, true, false, 1, false);
    final_mod = make_pro_linear(rng, hidden, hidden, s_hid * 0.5, true, false, 1, false);
    final_lin = make_pro_linear(rng, video_channels, hidden, s_hid, true, false, 1, false);

    blocks.resize(sz(layers));
    for (int i = 0; i < layers; ++i) {
      SynthProLayer& b = blocks[sz(i)];
      const bool is_last = (i == layers - 1);
      b.is_moe = (i > 0);
      b.x_adamod = make_pro_linear(rng, 4 * hidden, hidden, s_hid * 0.4, true, false, 1, false);
      b.c_adamod = make_pro_linear(rng, 4 * hidden, hidden, s_hid * 0.4, true, false, 1, false);
      b.q_norm = test_gpu::rand_bf16(rng, sz(head_dim), 0.15, 1.0);
      b.k_norm = test_gpu::rand_bf16(rng, sz(head_dim), 0.15, 1.0);
      b.c_q_norm = test_gpu::rand_bf16(rng, sz(head_dim), 0.15, 1.0);
      b.c_k_norm = test_gpu::rand_bf16(rng, sz(head_dim), 0.15, 1.0);
      b.x_qkv = make_pro_linear(rng, 3 * hidden, hidden, s_hid, false, is_w4a8, tp_ranks, false);
      b.x_proj = make_pro_linear(rng, hidden, hidden, s_hid, false, is_w4a8, 1, false);
      b.c_qkv = make_pro_linear(rng, 3 * hidden, hidden, s_hid, false, is_w4a8, tp_ranks, false);
      if (!is_last) b.c_proj = make_pro_linear(rng, hidden, hidden, s_hid, false, is_w4a8, avatar ? tp_ranks : 1, avatar);
      if (b.is_moe) {
        b.x_moe = make_pro_moe(rng, hidden, expert_hidden, num_experts, top_k, tp_ranks, is_w4a8);
      } else {
        const int l0_ranks = avatar ? tp_ranks : 1;
        b.x_fc1 = make_pro_linear(rng, ffn, hidden, s_hid, false, is_w4a8, l0_ranks, false);
        b.x_fc2 = make_pro_linear(rng, hidden, ffn, s_ffn, false, is_w4a8, l0_ranks, avatar);
      }
      if (!is_last) {
        b.c_fc1 = make_pro_linear(rng, cond_ffn, hidden, s_hid, false, is_w4a8, tp_ranks, false);
        b.c_fc2 = make_pro_linear(rng, hidden, cond_ffn, s_cffn, false, is_w4a8, tp_ranks, true);
      }
      if (avatar) {
        b.a_adamod = make_pro_linear(rng, 4 * hidden, hidden, s_hid * 0.4, true, false, 1, false);
        b.a_q_norm = test_gpu::rand_bf16(rng, sz(head_dim), 0.15, 1.0);
        b.a_k_norm = test_gpu::rand_bf16(rng, sz(head_dim), 0.15, 1.0);
        b.a_qkv = make_pro_linear(rng, 3 * hidden, hidden, s_hid, false, is_w4a8, tp_ranks, false);
        b.a_proj = make_pro_linear(rng, hidden, hidden, s_hid, false, is_w4a8, tp_ranks, true);
        b.a_fc1 = make_pro_linear(rng, cond_ffn, hidden, s_hid, false, is_w4a8, tp_ranks, false);
        b.a_fc2 = make_pro_linear(rng, hidden, cond_ffn, s_cffn, false, is_w4a8, tp_ranks, true);
        if (ref_embs > 0) b.r_embed = test_gpu::rand_bf16(rng, sz(ref_embs, head_dim), 0.1);
      }
    }

    test_synth::StBuilder st;
    add_pro_linear(st, "patch_embed.0", patch_0);
    st.add_bf16("patch_embed.1.weight", {hidden}, patch_1);
    st.add_bf16("c_embed.y_embedding", {caption_length, text_dim}, y_emb);
    add_pro_linear(st, "c_embed.y_proj", c_proj);
    if (avatar) {
      add_pro_linear(st, "a_embed.0", a_0);
      st.add_bf16("a_embed.1.weight", {hidden}, a_1);
    }
    add_pro_linear(st, "timestep_embed.linear1", t_lin1);
    add_pro_linear(st, "timestep_embed.linear2", t_lin2);
    add_pro_linear(st, "final_layer.adaln_modulation.1", final_mod);
    add_pro_linear(st, "final_layer.linear", final_lin);

    for (int i = 0; i < layers; ++i) {
      const SynthProLayer& b = blocks[sz(i)];
      const bool is_last = (i == layers - 1);
      const std::string p = "vidu_blocks." + std::to_string(i) + ".";
      add_pro_linear(st, p + "x_adamod.modulate_proj", b.x_adamod);
      add_pro_linear(st, p + "c_adamod.modulate_proj", b.c_adamod);
      st.add_bf16(p + "self_attention.q_layernorm.weight", {head_dim}, b.q_norm);
      st.add_bf16(p + "self_attention.k_layernorm.weight", {head_dim}, b.k_norm);
      st.add_bf16(p + "self_attention.c_q_layernorm.weight", {head_dim}, b.c_q_norm);
      st.add_bf16(p + "self_attention.c_k_layernorm.weight", {head_dim}, b.c_k_norm);
      add_pro_linear(st, p + "self_attention.x_qkv", b.x_qkv);
      add_pro_linear(st, p + "self_attention.x_proj", b.x_proj);
      add_pro_linear(st, p + "self_attention.c_qkv", b.c_qkv);
      if (!is_last) add_pro_linear(st, p + "self_attention.c_proj", b.c_proj);
      if (b.is_moe) {
        add_pro_moe(st, p + "x_mlp", b.x_moe);
      } else {
        add_pro_linear(st, p + "x_mlp.linear_fc1", b.x_fc1);
        add_pro_linear(st, p + "x_mlp.linear_fc2", b.x_fc2);
      }
      if (!is_last) {
        add_pro_linear(st, p + "c_mlp.linear_fc1", b.c_fc1);
        add_pro_linear(st, p + "c_mlp.linear_fc2", b.c_fc2);
      }
      if (avatar) {
        add_pro_linear(st, p + "a_adamod.modulate_proj", b.a_adamod);
        st.add_bf16(p + "self_attention.a_q_layernorm.weight", {head_dim}, b.a_q_norm);
        st.add_bf16(p + "self_attention.a_k_layernorm.weight", {head_dim}, b.a_k_norm);
        add_pro_linear(st, p + "self_attention.a_qkv", b.a_qkv);
        add_pro_linear(st, p + "self_attention.a_proj", b.a_proj);
        add_pro_linear(st, p + "a_mlp.linear_fc1", b.a_fc1);
        add_pro_linear(st, p + "a_mlp.linear_fc2", b.a_fc2);
        if (ref_embs > 0) st.add_bf16(p + "self_attention.r_embed.weight", {ref_embs, head_dim}, b.r_embed);
      }
    }

    st.write(dir / "model.safetensors");
    nlohmann::json cfg_json = {
        {"hidden_size", hidden}, {"video_channels", video_channels}, {"num_attention_heads", heads},
        {"num_layers", layers}, {"ffn_hidden_size", ffn}, {"condition_ffn_hidden_size", cond_ffn},
        {"num_experts", num_experts}, {"expert_hidden_size", expert_hidden}, {"top_k", top_k},
        {"gemm_backend", is_w4a8 ? "w4a8" : "bf16"}, {"task", avatar ? "avatar" : "editing"},
        {"text_dim", text_dim}, {"caption_length", caption_length},
    };
    if (avatar) {
      cfg_json["dac_channels"] = dac_channels;
      cfg_json["speech_channels"] = speech_channels;
      cfg_json["rope_interpolate_factor"] = rope_interp;
      cfg_json["reference_embeddings"] = ref_embs;
    }
    check::write_text(dir / "config.json", cfg_json.dump(2));
  }

  static std::vector<double> gelu_mlp_cpu(const ProLinearData& fc1, const ProLinearData& fc2,
                                          const std::vector<double>& x, int rows) {
    auto hid = fc1.forward(x, rows);
    for (double& v : hid) v = bf16_round(gelu_exact_f64(bf16_round(v)));
    return fc2.forward(hid, rows);
  }
  std::vector<double> x_mlp_cpu(const SynthProLayer& b, const std::vector<double>& x, int rows) const {
    return b.is_moe ? b.x_moe.forward(x, rows) : gelu_mlp_cpu(b.x_fc1, b.x_fc2, x, rows);
  }
  std::vector<double> c_mlp_cpu(const SynthProLayer& b, const std::vector<double>& x, int rows) const {
    return gelu_mlp_cpu(b.c_fc1, b.c_fc2, x, rows);
  }
  std::vector<double> a_mlp_cpu(const SynthProLayer& b, const std::vector<double>& x, int rows) const {
    return gelu_mlp_cpu(b.a_fc1, b.a_fc2, x, rows);
  }
};

void test_editing_pro_parity(bool is_w4a8, int layers, int sink_frames, int max_frames, int total_chunks,
                             std::uint64_t seed) {
  check::ScratchDir tmp(is_w4a8 ? "vidu_edit_pro_w4a8" : "vidu_edit_pro_bf16");
  SynthProBackbone m;
  m.task = v3::Task::editing;
  m.is_w4a8 = is_w4a8;
  m.layers = layers;
  m.build_and_write(tmp.dir, seed);

  auto stream = gpu::Stream::create();
  v3::DitLoadOptions opts{};
  opts.sink_frames = sink_frames;
  opts.kv_cache_frames = max_frames;
  opts.attn_backend = v3::AttnBackend::flash;
  opts.cuda_graph = false;

  v3::Dit dit;
  dit.load(tmp.dir, opts, stream);
  const auto& cfg = dit.config();
  require(dit.loaded() && cfg.is_pro() && !cfg.is_avatar() && cfg.layers == layers && cfg.num_experts == 8 &&
              cfg.top_k == 2 && cfg.expert_hidden == 512 && cfg.rms_weight_in_bf16 && cfg.source_step0_only &&
              cfg.spatial_rotary == v3::kernels::RotaryMode::fp32_fma,
          "editing pro config flags mismatch");
  require(dit.make_kv_cache_spec(4, 4, 18, 10).cache_source_kv, "editing pro KvCacheSpec must enable cache_source_kv");

  const double worst_rel = vidu_oracle::run_editing_parity(
      m, dit, stream,
      {.sink_frames = sink_frames, .max_frames = max_frames, .total_chunks = total_chunks,
       .tol = is_w4a8 ? 0.025 : 0.02, .seed = seed, .cuda_graph = false,
       .mode = vidu_oracle::EditingMode::alternating, .tag = is_w4a8 ? "editing pro W4A8" : "editing pro BF16"});
  std::printf("  [PASS] editing pro %s L=%d E=%d K=%d chunks=%d -> worst_rel_l2=%.5f\n",
              is_w4a8 ? "W4A8-TP4" : "BF16-TP4", layers, m.num_experts, m.top_k, total_chunks, worst_rel);
  dit.free_vram(stream);
}

void test_avatar_pro_parity(bool is_w4a8, int layers, int head_dim, v3::AttnBackend backend, std::uint64_t seed) {
  check::ScratchDir tmp(is_w4a8 ? "vidu_avatar_pro_w4a8" : "vidu_avatar_pro_bf16");
  SynthProBackbone m;
  m.task = v3::Task::avatar;
  m.is_w4a8 = is_w4a8;
  m.layers = layers;
  m.head_dim = head_dim;
  m.heads = m.hidden / head_dim;
  m.ref_embs = 8;
  m.build_and_write(tmp.dir, seed);

  auto stream = gpu::Stream::create();
  v3::DitLoadOptions opts{};
  opts.sink_frames = 4;
  opts.kv_cache_frames = 7;
  opts.i0_renoise_t = 0.25f;
  opts.attn_backend = backend;
  opts.cuda_graph = false;

  v3::Dit dit;
  dit.load(tmp.dir, opts, stream);
  const auto& cfg = dit.config();
  require(dit.loaded() && cfg.is_pro() && cfg.is_avatar() && cfg.layers == layers && cfg.video_attends_hist_audio &&
              cfg.rms_weight_in_bf16 && !cfg.source_step0_only && cfg.rope_mode == v3::kernels::RopeMode::exp &&
              cfg.spatial_rotary == v3::kernels::RotaryMode::fp32,
          "avatar pro config flags mismatch");

  const double tol = (backend == v3::AttnBackend::sage) ? 0.045 : (is_w4a8 ? 0.025 : 0.02);
  const double worst_rel = vidu_oracle::run_avatar_parity(
      m, dit, stream,
      {.tol = tol, .seed = seed, .cuda_graph = false, .tag = is_w4a8 ? "avatar pro W4A8" : "avatar pro BF16"});
  std::printf("  [PASS] avatar pro %s L=%d D=%d attn=%s -> worst_rel_l2=%.5f\n", is_w4a8 ? "W4A8-TP4" : "BF16-TP4",
              layers, head_dim, backend == v3::AttnBackend::sage ? "sage" : "flash", worst_rel);
  dit.free_vram(stream);
}

}  // namespace

int main() {
  return test_gpu::run("vidu_moe_backbone", [] {
    test_gpu::VramScope vram;
    test_editing_pro_parity(true, 2, 1, 4, 6, 1101);
    test_editing_pro_parity(false, 3, 1, 4, 5, 1202);
    test_avatar_pro_parity(true, 2, 128, v3::AttnBackend::flash, 1303);
    test_avatar_pro_parity(true, 2, 128, v3::AttnBackend::sage, 1404);
    test_avatar_pro_parity(false, 3, 64, v3::AttnBackend::flash, 1505);
    {
      check::ScratchDir tmp("vidu_pro_ring");
      SynthProBackbone m;
      m.task = v3::Task::editing;
      m.is_w4a8 = true;
      m.layers = 2;
      m.build_and_write(tmp.dir, 888);
      vidu_oracle::run_ring_streaming_parity(m, tmp.dir, true);
      std::printf("  [PASS] pro moe ring streaming bit-identical\n");
    }
    vram.check_clean("vidu_moe_backbone");
  });
}
