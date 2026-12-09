#pragma once

#include "check.h"
#include "core/arena.h"
#include "core/cuda_raii.h"
#include "core/perf.h"
#include "models/vidu_s3/dit.h"
#include "models/vidu_s3/kernels/rope_adaln.h"
#include "models/vidu_s3/kv_cache.h"
#include "nn/ctx.h"
#include "synth_safetensors.h"
#include "test_gpu_utils.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <span>
#include <string>
#include <vector>

namespace vidu_oracle {

namespace v3 = h3::vidu_s3;
using check::require;
using test_gpu::sz;

inline double bf16_round(double x) noexcept {
  return static_cast<double>(__bfloat162float(__float2bfloat16_rn(static_cast<float>(x))));
}

inline double silu_f64(double x) noexcept { return x / (1.0 + std::exp(-x)); }

inline double gelu_exact_f64(double x) noexcept {
  constexpr double k_inv_sqrt2 = 0.70710678118654752440;
  return 0.5 * x * (1.0 + std::erf(x * k_inv_sqrt2));
}

inline void append_vec(std::vector<double>& dst, const std::vector<double>& src) {
  dst.insert(dst.end(), src.begin(), src.end());
}

inline void append_kv(std::vector<double>& dk, std::vector<double>& dv, const std::vector<double>& k,
                      const std::vector<double>& v) {
  append_vec(dk, k);
  append_vec(dv, v);
}

inline void push_ring_kv(std::vector<std::vector<double>>& ks, std::vector<std::vector<double>>& vs,
                         const std::vector<double>& k, const std::vector<double>& v, int sink, int cap) {
  ks.push_back(k);
  vs.push_back(v);
  if (static_cast<int>(ks.size()) > cap) {
    ks.erase(ks.begin() + sink);
    vs.erase(vs.begin() + sink);
  }
}

inline std::vector<__nv_bfloat16> to_bf16_vec(const std::vector<double>& src) {
  std::vector<__nv_bfloat16> out(src.size());
  for (std::size_t i = 0; i < src.size(); ++i) out[i] = __float2bfloat16_rn(static_cast<float>(src[i]));
  return out;
}

inline h3::nn::Ctx make_ctx(h3::Arena& scratch, cudaStream_t stream) {
  return h3::nn::Ctx::over(scratch.at(0), scratch.capacity(), stream);
}

struct LinearData {
  int rows = 0;
  int cols = 0;
  int group_size = 0;
  bool quantized = false;
  std::vector<__nv_bfloat16> bf16_w;
  std::vector<std::int8_t> i8_w;
  std::vector<float> w_scale;
  std::vector<__nv_bfloat16> bias;

  std::vector<double> forward(const std::vector<double>& x, int m, bool quantize_x = false,
                              bool round_out = false) const {
    std::vector<double> y(sz(m, rows), 0.0);
    if (!quantized) {
      for (int r = 0; r < m; ++r) {
        for (int n = 0; n < rows; ++n) {
          double acc = bias.empty() ? 0.0 : test_gpu::scalar_f64(bias[sz(n)]);
          for (int k = 0; k < cols; ++k) {
            acc += x[sz(r, cols) + sz(k)] * test_gpu::scalar_f64(bf16_w[sz(n, cols) + sz(k)]);
          }
          y[sz(r, rows) + sz(n)] = round_out ? bf16_round(acc) : acc;
        }
      }
      return y;
    }
    const int gs = group_size;
    const int groups = cols / gs;
    std::vector<std::int8_t> qx;
    std::vector<float> sx;
    if (quantize_x) {
      qx.resize(sz(m, cols));
      sx.resize(sz(m, groups));
      for (int r = 0; r < m; ++r) {
        for (int g = 0; g < groups; ++g) {
          float amax = 0.0f;
          for (int j = 0; j < gs; ++j) amax = std::max(amax, std::fabs(static_cast<float>(x[sz(r, cols) + sz(g * gs + j)])));
          const float s = std::max(amax, 1e-6f) / 127.0f;
          sx[sz(r, groups) + sz(g)] = s;
          for (int j = 0; j < gs; ++j) {
            const float v = static_cast<float>(x[sz(r, cols) + sz(g * gs + j)]);
            qx[sz(r, cols) + sz(g * gs + j)] = static_cast<std::int8_t>(std::clamp(std::lrintf(v / s), -127L, 127L));
          }
        }
      }
    }
    for (int r = 0; r < m; ++r) {
      for (int n = 0; n < rows; ++n) {
        double acc = bias.empty() ? 0.0 : test_gpu::scalar_f64(bias[sz(n)]);
        for (int g = 0; g < groups; ++g) {
          const double ws = static_cast<double>(w_scale[sz(n, groups) + sz(g)]);
          if (quantize_x) {
            std::int32_t dot = 0;
            for (int j = 0; j < gs; ++j) {
              const int k = g * gs + j;
              dot += static_cast<std::int32_t>(qx[sz(r, cols) + sz(k)]) *
                     static_cast<std::int32_t>(i8_w[sz(n, cols) + sz(k)]);
            }
            acc += static_cast<double>(dot) * static_cast<double>(sx[sz(r, groups) + sz(g)]) * ws;
          } else {
            for (int j = 0; j < gs; ++j) {
              const int k = g * gs + j;
              acc += x[sz(r, cols) + sz(k)] * (static_cast<double>(i8_w[sz(n, cols) + sz(k)]) * ws);
            }
          }
        }
        y[sz(r, rows) + sz(n)] = round_out ? bf16_round(acc) : acc;
      }
    }
    return y;
  }
};

inline LinearData make_linear(test_gpu::Rng& rng, int rows, int cols, double scale, bool with_bias, bool quantized,
                              int group_size) {
  LinearData d{rows, cols, group_size, quantized, {}, {}, {}, {}};
  if (with_bias) d.bias = test_gpu::rand_bf16(rng, sz(rows), scale * 0.25);
  if (!quantized) {
    d.bf16_w = test_gpu::rand_bf16(rng, sz(rows, cols), scale);
    return d;
  }
  const int groups = cols / group_size;
  d.i8_w.resize(sz(rows, cols));
  d.w_scale.resize(sz(rows, groups));
  std::vector<double> vals(sz(group_size));
  for (int n = 0; n < rows; ++n) {
    for (int g = 0; g < groups; ++g) {
      double amax = 0.0;
      for (int j = 0; j < group_size; ++j) {
        vals[sz(j)] = rng.gaussian() * scale;
        amax = std::max(amax, std::fabs(vals[sz(j)]));
      }
      const float s = static_cast<float>(std::max(amax, 1e-6) / 127.0);
      d.w_scale[sz(n, groups) + sz(g)] = s;
      for (int j = 0; j < group_size; ++j) {
        d.i8_w[sz(n, cols) + sz(g * group_size + j)] =
            static_cast<std::int8_t>(std::clamp(std::lrint(vals[sz(j)] / static_cast<double>(s)), -127L, 127L));
      }
    }
  }
  return d;
}

inline void add_linear(test_synth::StBuilder& st, const std::string& base, const LinearData& d) {
  if (!d.quantized) {
    st.add_bf16(base + ".weight", {d.rows, d.cols}, d.bf16_w);
  } else {
    st.add_i8(base + ".weight", {d.rows, d.cols}, d.i8_w);
    st.add_f32(base + ".weight_scale", {d.rows, d.cols / d.group_size}, d.w_scale);
  }
  if (!d.bias.empty()) st.add_bf16(base + ".bias", {d.rows}, d.bias);
}

inline std::vector<double> gated_mlp_cpu(const LinearData& fc1, const LinearData& fc2, const std::vector<double>& x,
                                         int rows, bool quantize_x = false, bool round_out = false) {
  const int inter = fc1.rows / 2;
  const std::vector<double> gu = fc1.forward(x, rows, quantize_x, round_out);
  std::vector<double> act(sz(rows, inter));
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < inter; ++c) {
      const double g = gu[sz(r, 2 * inter) + sz(c)];
      const double u = gu[sz(r, 2 * inter) + sz(inter + c)];
      const double v = silu_f64(g) * u;
      act[sz(r, inter) + sz(c)] = round_out ? bf16_round(v) : v;
    }
  }
  return fc2.forward(act, rows, quantize_x, round_out);
}

inline std::vector<double> rms_norm_cpu(const std::vector<double>& x, const std::vector<__nv_bfloat16>* w, int rows,
                                        int cols, bool weight_in_bf16 = false) {
  std::vector<double> out(sz(rows, cols));
  for (int r = 0; r < rows; ++r) {
    double ss = 0.0;
    for (int c = 0; c < cols; ++c) {
      const double v = x[sz(r, cols) + sz(c)];
      ss += v * v;
    }
    const double inv = 1.0 / std::sqrt(ss / static_cast<double>(cols) + 1e-6);
    for (int c = 0; c < cols; ++c) {
      double v = x[sz(r, cols) + sz(c)] * inv;
      if (weight_in_bf16) v = bf16_round(v);
      if (w) v *= test_gpu::scalar_f64((*w)[sz(c)]);
      out[sz(r, cols) + sz(c)] = v;
    }
  }
  return out;
}

inline std::vector<double> adaln_mod_cpu(const std::vector<double>& x, const std::vector<double>& scale, int rows,
                                         int hidden) {
  std::vector<double> out = rms_norm_cpu(x, nullptr, rows, hidden);
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < hidden; ++c) out[sz(r, hidden) + sz(c)] *= scale[sz(c)];
  return out;
}

inline void adaln_res_cpu(std::vector<double>& res, const std::vector<double>& x, const std::vector<double>& gate,
                          int rows, int hidden) {
  const std::vector<double> n = rms_norm_cpu(x, nullptr, rows, hidden);
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < hidden; ++c) res[sz(r, hidden) + sz(c)] += n[sz(r, hidden) + sz(c)] * gate[sz(c)];
}

inline void split_qkv_cpu(const std::vector<double>& qkv, const std::vector<__nv_bfloat16>& qw,
                          const std::vector<__nv_bfloat16>& kw, int tokens, int heads, int head_dim,
                          bool weight_in_bf16, std::vector<double>& q, std::vector<double>& k,
                          std::vector<double>& v) {
  const int hidden = heads * head_dim;
  q.resize(sz(tokens, hidden));
  k.resize(sz(tokens, hidden));
  v.resize(sz(tokens, hidden));
  for (int t = 0; t < tokens; ++t) {
    for (int h = 0; h < heads; ++h) {
      const std::size_t qkv_base = sz(t, 3 * hidden) + sz(h, 3 * head_dim);
      const std::size_t dst_base = sz(t, hidden) + sz(h * head_dim);
      double qss = 0.0, kss = 0.0;
      for (int d = 0; d < head_dim; ++d) {
        const double qv = qkv[qkv_base + sz(d)], kv = qkv[qkv_base + sz(head_dim + d)];
        qss += qv * qv;
        kss += kv * kv;
        v[dst_base + sz(d)] = qkv[qkv_base + sz(2 * head_dim + d)];
      }
      const double qinv = 1.0 / std::sqrt(qss / static_cast<double>(head_dim) + 1e-6);
      const double kinv = 1.0 / std::sqrt(kss / static_cast<double>(head_dim) + 1e-6);
      for (int d = 0; d < head_dim; ++d) {
        double qn = qkv[qkv_base + sz(d)] * qinv, kn = qkv[qkv_base + sz(head_dim + d)] * kinv;
        if (weight_in_bf16) {
          qn = bf16_round(qn);
          kn = bf16_round(kn);
        }
        q[dst_base + sz(d)] = qn * test_gpu::scalar_f64(qw[sz(d)]);
        k[dst_base + sz(d)] = kn * test_gpu::scalar_f64(kw[sz(d)]);
      }
    }
  }
}

inline void apply_video_rope_cpu(std::vector<double>& x, std::span<const v3::kernels::Grid3D> grids, int start_frame,
                                 int heads, int head_dim, bool pinned) {
  const int w0 = head_dim / 4, w1 = (3 * head_dim) / 8, w2 = (3 * head_dim) / 8;
  const int widths[3] = {w0, w1, w2}, starts[3] = {0, w0, w0 + w1};
  const int hidden = heads * head_dim;
  int tok = 0, f_start = start_frame;
  for (const auto& g : grids) {
    for (int f = 0; f < g.frames; ++f) {
      for (int y = 0; y < g.height; ++y) {
        for (int px = 0; px < g.width; ++px) {
          const double pos[3] = {static_cast<double>(pinned ? 0 : (f_start + f)), static_cast<double>(y),
                                 static_cast<double>(px)};
          for (int h = 0; h < heads; ++h) {
            double* row = x.data() + sz(tok, hidden) + sz(h * head_dim);
            for (int ax = 0; ax < 3; ++ax) {
              const int half = widths[ax] / 2;
              for (int p = 0; p < half; ++p) {
                const double ang = pos[ax] * std::pow(256.0, -2.0 * static_cast<double>(p) / static_cast<double>(widths[ax]));
                const double c = std::cos(ang), s = std::sin(ang);
                const double x0 = row[starts[ax] + p], x1 = row[starts[ax] + p + half];
                row[starts[ax] + p] = x0 * c - x1 * s;
                row[starts[ax] + p + half] = x1 * c + x0 * s;
              }
            }
          }
          ++tok;
        }
      }
    }
    f_start += g.frames;
  }
}

inline void apply_temporal_rope_cpu(std::vector<double>& x, int start, int tokens, int heads, int head_dim, int rot_dim,
                                    double interp, bool broadcast) {
  const int hidden = heads * head_dim, half = rot_dim / 2;
  for (int t = 0; t < tokens; ++t) {
    const double pos = static_cast<double>(broadcast ? start : (start + t)) / interp;
    for (int h = 0; h < heads; ++h) {
      double* row = x.data() + sz(t, hidden) + sz(h * head_dim);
      for (int p = 0; p < half; ++p) {
        const double ang = pos * std::pow(256.0, -2.0 * static_cast<double>(p) / static_cast<double>(rot_dim));
        const double c = std::cos(ang), s = std::sin(ang);
        const double x0 = row[p], x1 = row[p + half];
        row[p] = x0 * c - x1 * s;
        row[p + half] = x1 * c + x0 * s;
      }
    }
  }
}

inline std::vector<double> attend_cpu(const std::vector<double>& q, const std::vector<double>& k,
                                      const std::vector<double>& v, int q_rows, int kv_rows, int heads, int head_dim) {
  const int hidden = heads * head_dim;
  const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));
  std::vector<double> out(sz(q_rows, hidden), 0.0);
  std::vector<double> scores(sz(kv_rows));
  for (int h = 0; h < heads; ++h) {
    for (int qi = 0; qi < q_rows; ++qi) {
      const double* qp = q.data() + sz(qi, hidden) + sz(h * head_dim);
      double max_s = -1e300;
      for (int ki = 0; ki < kv_rows; ++ki) {
        const double* kp = k.data() + sz(ki, hidden) + sz(h * head_dim);
        double dot = 0.0;
        for (int d = 0; d < head_dim; ++d) dot += qp[d] * kp[d];
        scores[sz(ki)] = dot * scale;
        max_s = std::max(max_s, scores[sz(ki)]);
      }
      double sum = 0.0;
      for (int ki = 0; ki < kv_rows; ++ki) {
        scores[sz(ki)] = std::exp(scores[sz(ki)] - max_s);
        sum += scores[sz(ki)];
      }
      double* op = out.data() + sz(qi, hidden) + sz(h * head_dim);
      for (int ki = 0; ki < kv_rows; ++ki) {
        const double w = scores[sz(ki)] / sum;
        const double* vp = v.data() + sz(ki, hidden) + sz(h * head_dim);
        for (int d = 0; d < head_dim; ++d) op[d] += w * vp[d];
      }
    }
  }
  return out;
}

inline void add_r_embed_cpu(std::vector<double>& x, const std::vector<__nv_bfloat16>& table, int emb_id, int tok_begin,
                            int tok_count, int heads, int head_dim) {
  const int hidden = heads * head_dim;
  for (int t = 0; t < tok_count; ++t)
    for (int h = 0; h < heads; ++h) {
      double* row = x.data() + sz(tok_begin + t, hidden) + sz(h * head_dim);
      for (int d = 0; d < head_dim; ++d) row[d] += test_gpu::scalar_f64(table[sz(emb_id, head_dim) + sz(d)]);
    }
}

struct CpuMod4 {
  std::vector<double> s, g, ms, mg;
};

template <class Model>
std::vector<double> timestep_embed_cpu(const Model& m, float t) {
  std::vector<double> feat(256);
  const double log_max = std::log(10000.0);
  const double t_scaled = bf16_round(bf16_round(static_cast<double>(t)) * 1000.0);
  for (int i = 0; i < 128; ++i) {
    const double phase = t_scaled * std::exp(-log_max * i / 128.0);
    feat[sz(i)] = std::cos(phase);
    feat[sz(128 + i)] = std::sin(phase);
  }
  auto h1 = m.t_lin1.forward(feat, 1);
  for (double& v : h1) v = silu_f64(v);
  return m.t_lin2.forward(h1, 1);
}

template <class Linear>
CpuMod4 adamod_cpu(const Linear& lin, const std::vector<double>& t_emb, int hidden) {
  std::vector<double> act(sz(hidden));
  for (int i = 0; i < hidden; ++i) act[sz(i)] = silu_f64(t_emb[sz(i)]);
  const auto p = lin.forward(act, 1);
  CpuMod4 out{std::vector<double>(sz(hidden)), std::vector<double>(sz(hidden)), std::vector<double>(sz(hidden)),
              std::vector<double>(sz(hidden))};
  for (int i = 0; i < hidden; ++i) {
    out.s[sz(i)] = 1.0 + p[sz(i)];
    out.g[sz(i)] = std::tanh(p[sz(hidden + i)]);
    out.ms[sz(i)] = 1.0 + p[sz(2 * hidden + i)];
    out.mg[sz(i)] = std::tanh(p[sz(3 * hidden + i)]);
  }
  return out;
}

template <class Model>
std::vector<double> final_scale_cpu(const Model& m, const std::vector<double>& t_emb) {
  std::vector<double> act(sz(m.hidden));
  for (int i = 0; i < m.hidden; ++i) act[sz(i)] = silu_f64(t_emb[sz(i)]);
  auto p = m.final_mod.forward(act, 1);
  for (double& v : p) v = 1.0 + v;
  return p;
}

struct CpuEditingState {
  struct LayerKv {
    std::vector<double> ref_k, ref_v, cap_k, cap_v, src_k, src_v;
    std::vector<std::vector<double>> hist_k, hist_v;
  };
  int sink_frames = 1, max_frames = 4, ref_tok = 0, cap_tok = 0;
  std::vector<LayerKv> layers;
  std::vector<std::vector<double>> t_embs;
};

template <class Model>
CpuEditingState cpu_prefill_editing(const Model& m, const std::vector<std::vector<__nv_bfloat16>>& refs,
                                    const std::vector<v3::kernels::Grid3D>& ref_grids,
                                    const std::vector<__nv_bfloat16>& cap, int cap_len, int sink_frames, int max_frames,
                                    std::span<const float> schedule) {
  CpuEditingState st;
  st.sink_frames = sink_frames;
  st.max_frames = max_frames;
  st.cap_tok = cap_len;
  st.layers.resize(sz(m.layers));
  for (float t : schedule) st.t_embs.push_back(timestep_embed_cpu(m, t));

  std::vector<double> ref_in;
  for (const auto& r : refs) append_vec(ref_in, test_gpu::to_f64(r.data(), r.size()));
  st.ref_tok = static_cast<int>(ref_in.size()) / m.video_channels;
  auto ref_h = rms_norm_cpu(m.patch_0.forward(ref_in, st.ref_tok), &m.patch_1, st.ref_tok, m.hidden);
  auto cap_h = m.c_proj.forward(test_gpu::to_f64(cap.data(), cap.size()), cap_len);

  for (int i = 0; i < m.layers; ++i) {
    const auto& b = m.blocks[sz(i)];
    const bool is_last = (i == m.layers - 1);
    const CpuMod4 xm = adamod_cpu(b.x_adamod, st.t_embs[0], m.hidden);
    const CpuMod4 cm = adamod_cpu(b.c_adamod, st.t_embs[0], m.hidden);

    std::vector<double> rq, rk, rv, cq, ck, cv;
    split_qkv_cpu(b.x_qkv.forward(adaln_mod_cpu(ref_h, xm.s, st.ref_tok, m.hidden), st.ref_tok), b.q_norm, b.k_norm,
                  st.ref_tok, m.heads, m.head_dim, Model::k_is_pro, rq, rk, rv);
    apply_video_rope_cpu(rq, ref_grids, 0, m.heads, m.head_dim, refs.size() > 1);
    apply_video_rope_cpu(rk, ref_grids, 0, m.heads, m.head_dim, refs.size() > 1);
    apply_temporal_rope_cpu(rq, 2, st.ref_tok, m.heads, m.head_dim, m.head_dim, 1.0, true);
    apply_temporal_rope_cpu(rk, 2, st.ref_tok, m.heads, m.head_dim, m.head_dim, 1.0, true);

    split_qkv_cpu(b.c_qkv.forward(adaln_mod_cpu(cap_h, cm.s, cap_len, m.hidden), cap_len), b.c_q_norm, b.c_k_norm,
                  cap_len, m.heads, m.head_dim, Model::k_is_pro, cq, ck, cv);
    st.layers[sz(i)].ref_k = rk;
    st.layers[sz(i)].ref_v = rv;
    st.layers[sz(i)].cap_k = ck;
    st.layers[sz(i)].cap_v = cv;

    if (!is_last) {
      std::vector<double> cat_k = rk, cat_v = rv;
      append_kv(cat_k, cat_v, ck, cv);
      const auto ra = attend_cpu(rq, cat_k, cat_v, st.ref_tok, st.ref_tok + cap_len, m.heads, m.head_dim);
      adaln_res_cpu(ref_h, b.x_proj.forward(ra, st.ref_tok), xm.g, st.ref_tok, m.hidden);
      adaln_res_cpu(ref_h, m.x_mlp_cpu(b, adaln_mod_cpu(ref_h, xm.ms, st.ref_tok, m.hidden), st.ref_tok), xm.mg,
                    st.ref_tok, m.hidden);

      const auto ca = attend_cpu(cq, ck, cv, cap_len, cap_len, m.heads, m.head_dim);
      adaln_res_cpu(cap_h, b.c_proj.forward(ca, cap_len), cm.g, cap_len, m.hidden);
      adaln_res_cpu(cap_h, m.c_mlp_cpu(b, adaln_mod_cpu(cap_h, cm.ms, cap_len, m.hidden), cap_len), cm.mg, cap_len,
                    m.hidden);
    }
  }
  return st;
}

template <class Model>
std::vector<double> cpu_step_editing(const Model& m, CpuEditingState& st, const std::vector<__nv_bfloat16>& tgt,
                                     const std::vector<__nv_bfloat16>* src, int t_idx, int frame_idx, int h_lat,
                                     int w_lat, bool update_cache) {
  const int n_tok = h_lat * w_lat;
  const int hist_f = static_cast<int>(st.layers[0].hist_k.size());
  const int sink_f = std::min(st.sink_frames, hist_f), win_f = hist_f - sink_f;
  const v3::kernels::Grid3D cur_g[1] = {{1, h_lat, w_lat}}, win_g[1] = {{win_f, h_lat, w_lat}};
  const bool cache_sink = (frame_idx < st.sink_frames);

  auto tgt_h = rms_norm_cpu(m.patch_0.forward(test_gpu::to_f64(tgt.data(), tgt.size()), n_tok), &m.patch_1, n_tok, m.hidden);
  std::vector<double> src_h;
  if (src) src_h = rms_norm_cpu(m.patch_0.forward(test_gpu::to_f64(src->data(), src->size()), n_tok), &m.patch_1, n_tok, m.hidden);

  for (int i = 0; i < m.layers; ++i) {
    const auto& b = m.blocks[sz(i)];
    const bool is_last = (i == m.layers - 1);
    const CpuMod4 xm = adamod_cpu(b.x_adamod, st.t_embs[sz(t_idx)], m.hidden);
    const CpuMod4 nm = adamod_cpu(b.x_adamod, st.t_embs[0], m.hidden);
    auto& lk = st.layers[sz(i)];

    std::vector<double> xq, xk_raw, xv, nq, nk, nv;
    split_qkv_cpu(b.x_qkv.forward(adaln_mod_cpu(tgt_h, xm.s, n_tok, m.hidden), n_tok), b.q_norm, b.k_norm, n_tok,
                  m.heads, m.head_dim, Model::k_is_pro, xq, xk_raw, xv);
    std::vector<double> xk = xk_raw;
    apply_video_rope_cpu(xq, cur_g, hist_f, m.heads, m.head_dim, false);
    apply_video_rope_cpu(xk, cur_g, hist_f, m.heads, m.head_dim, false);

    if (src) {
      split_qkv_cpu(b.x_qkv.forward(adaln_mod_cpu(src_h, nm.s, n_tok, m.hidden), n_tok), b.q_norm, b.k_norm, n_tok,
                    m.heads, m.head_dim, Model::k_is_pro, nq, nk, nv);
      apply_video_rope_cpu(nq, cur_g, hist_f, m.heads, m.head_dim, false);
      apply_video_rope_cpu(nk, cur_g, hist_f, m.heads, m.head_dim, false);
      apply_temporal_rope_cpu(nq, 1, n_tok, m.heads, m.head_dim, m.head_dim, 1.0, true);
      apply_temporal_rope_cpu(nk, 1, n_tok, m.heads, m.head_dim, m.head_dim, 1.0, true);
      lk.src_k = nk;
      lk.src_v = nv;
    } else {
      nk = lk.src_k;
      nv = lk.src_v;
    }

    std::vector<double> ak, av;
    for (int f = 0; f < sink_f; ++f) append_kv(ak, av, lk.hist_k[sz(f)], lk.hist_v[sz(f)]);
    if (win_f > 0) {
      std::vector<double> wk;
      for (int f = sink_f; f < hist_f; ++f) append_kv(wk, av, lk.hist_k[sz(f)], lk.hist_v[sz(f)]);
      apply_video_rope_cpu(wk, win_g, sink_f, m.heads, m.head_dim, false);
      append_vec(ak, wk);
    }
    if constexpr (Model::k_is_pro) { append_kv(ak, av, xk, xv); append_kv(ak, av, nk, nv); }
    append_kv(ak, av, lk.ref_k, lk.ref_v);
    append_kv(ak, av, lk.cap_k, lk.cap_v);
    if constexpr (!Model::k_is_pro) { append_kv(ak, av, xk, xv); append_kv(ak, av, nk, nv); }

    const auto ta = attend_cpu(xq, ak, av, n_tok, static_cast<int>(ak.size()) / m.hidden, m.heads, m.head_dim);
    adaln_res_cpu(tgt_h, b.x_proj.forward(ta, n_tok), xm.g, n_tok, m.hidden);
    adaln_res_cpu(tgt_h, m.x_mlp_cpu(b, adaln_mod_cpu(tgt_h, xm.ms, n_tok, m.hidden), n_tok), xm.mg, n_tok, m.hidden);

    if (!is_last && src) {
      const auto sa = attend_cpu(nq, nk, nv, n_tok, n_tok, m.heads, m.head_dim);
      adaln_res_cpu(src_h, b.x_proj.forward(sa, n_tok), nm.g, n_tok, m.hidden);
      adaln_res_cpu(src_h, m.x_mlp_cpu(b, adaln_mod_cpu(src_h, nm.ms, n_tok, m.hidden), n_tok), nm.mg, n_tok, m.hidden);
    }
    if (update_cache) push_ring_kv(lk.hist_k, lk.hist_v, cache_sink ? xk : xk_raw, xv, st.sink_frames, st.max_frames);
  }
  return m.final_lin.forward(adaln_mod_cpu(tgt_h, final_scale_cpu(m, st.t_embs[sz(t_idx)]), n_tok, m.hidden), n_tok);
}

struct CpuAvatarState {
  struct LayerKv {
    std::vector<double> ref_k, ref_v, cap_k, cap_v, cur_ak, cur_av, raw_ak, pend_i0_k, pend_i0_v;
    std::vector<std::vector<double>> vid_k, vid_v, aud_k, aud_v;
  };
  int sink_chunks = 2, window_chunks = 1, chunk_index = 0;
  bool has_pend_i0 = false;
  std::vector<LayerKv> layers;
  std::vector<std::vector<double>> t_embs;
};

template <class Model>
void cpu_prepare_avatar(const Model& m, CpuAvatarState& st, const std::vector<std::vector<__nv_bfloat16>>& refs,
                        const std::vector<v3::kernels::Grid3D>& ref_grids, const std::vector<__nv_bfloat16>& cap,
                        int cap_len, const std::vector<__nv_bfloat16>& aud, int aud_len) {
  std::vector<double> ref_in;
  for (const auto& r : refs) append_vec(ref_in, test_gpu::to_f64(r.data(), r.size()));
  const int n_ref = static_cast<int>(ref_in.size()) / m.video_channels;
  int hist_a = 0;
  for (const auto& ak : st.layers[0].aud_k) hist_a += static_cast<int>(ak.size()) / m.hidden;

  auto cap_h = m.c_proj.forward(test_gpu::to_f64(cap.data(), cap.size()), cap_len);
  auto aud_h = rms_norm_cpu(m.a_0.forward(test_gpu::to_f64(aud.data(), aud.size()), aud_len), &m.a_1, aud_len, m.hidden);
  auto ref_h = n_ref > 0 ? rms_norm_cpu(m.patch_0.forward(ref_in, n_ref), &m.patch_1, n_ref, m.hidden) : std::vector<double>{};

  for (int i = 0; i < m.layers; ++i) {
    const auto& b = m.blocks[sz(i)];
    const bool is_last = (i == m.layers - 1);
    const CpuMod4 cm = adamod_cpu(b.c_adamod, st.t_embs[0], m.hidden);
    const CpuMod4 am = adamod_cpu(b.a_adamod, st.t_embs[0], m.hidden);
    const CpuMod4 xm = adamod_cpu(b.x_adamod, st.t_embs[0], m.hidden);
    auto& lk = st.layers[sz(i)];

    std::vector<double> cq, ck, cv, aq, ak_raw, av;
    split_qkv_cpu(b.c_qkv.forward(adaln_mod_cpu(cap_h, cm.s, cap_len, m.hidden), cap_len), b.c_q_norm, b.c_k_norm,
                  cap_len, m.heads, m.head_dim, Model::k_is_pro, cq, ck, cv);
    lk.cap_k = ck; lk.cap_v = cv;
    if (!is_last) {
      adaln_res_cpu(cap_h, b.c_proj.forward(attend_cpu(cq, ck, cv, cap_len, cap_len, m.heads, m.head_dim), cap_len),
                    cm.g, cap_len, m.hidden);
      adaln_res_cpu(cap_h, m.c_mlp_cpu(b, adaln_mod_cpu(cap_h, cm.ms, cap_len, m.hidden), cap_len), cm.mg, cap_len, m.hidden);
    }

    split_qkv_cpu(b.a_qkv.forward(adaln_mod_cpu(aud_h, am.s, aud_len, m.hidden), aud_len), b.a_q_norm, b.a_k_norm,
                  aud_len, m.heads, m.head_dim, Model::k_is_pro, aq, ak_raw, av);
    lk.raw_ak = ak_raw;
    auto ak = ak_raw;
    apply_temporal_rope_cpu(aq, hist_a, aud_len, m.heads, m.head_dim, m.head_dim / 4, m.rope_interp, false);
    apply_temporal_rope_cpu(ak, hist_a, aud_len, m.heads, m.head_dim, m.head_dim / 4, m.rope_interp, false);
    lk.cur_ak = ak; lk.cur_av = av;
    if (!is_last) {
      std::vector<double> ak_cat, av_cat;
      if (hist_a > 0) {
        for (std::size_t c = 0; c < lk.aud_k.size(); ++c) append_kv(ak_cat, av_cat, lk.aud_k[c], lk.aud_v[c]);
        apply_temporal_rope_cpu(ak_cat, 0, hist_a, m.heads, m.head_dim, m.head_dim / 4, m.rope_interp, false);
      }
      append_kv(ak_cat, av_cat, ak, av);
      append_kv(ak_cat, av_cat, ck, cv);
      const auto aa = attend_cpu(aq, ak_cat, av_cat, aud_len, hist_a + aud_len + cap_len, m.heads, m.head_dim);
      adaln_res_cpu(aud_h, b.a_proj.forward(aa, aud_len), am.g, aud_len, m.hidden);
      adaln_res_cpu(aud_h, m.a_mlp_cpu(b, adaln_mod_cpu(aud_h, am.ms, aud_len, m.hidden), aud_len), am.mg, aud_len, m.hidden);
    }

    if (n_ref > 0) {
      std::vector<double> rq, rk, rv;
      split_qkv_cpu(b.x_qkv.forward(adaln_mod_cpu(ref_h, xm.s, n_ref, m.hidden), n_ref), b.q_norm, b.k_norm, n_ref,
                    m.heads, m.head_dim, Model::k_is_pro, rq, rk, rv);
      apply_video_rope_cpu(rq, ref_grids, 0, m.heads, m.head_dim, true);
      apply_video_rope_cpu(rk, ref_grids, 0, m.heads, m.head_dim, true);
      if (m.ref_embs > 0) {
        int off = 0;
        for (int r = 0; r < static_cast<int>(ref_grids.size()); ++r) {
          const int rt = ref_grids[sz(r)].height * ref_grids[sz(r)].width;
          add_r_embed_cpu(rq, b.r_embed, r + 1, off, rt, m.heads, m.head_dim);
          add_r_embed_cpu(rk, b.r_embed, r + 1, off, rt, m.heads, m.head_dim);
          off += rt;
        }
      }
      lk.ref_k = rk; lk.ref_v = rv;
      if (!is_last) {
        adaln_res_cpu(ref_h, b.x_proj.forward(attend_cpu(rq, rk, rv, n_ref, n_ref, m.heads, m.head_dim), n_ref),
                      xm.g, n_ref, m.hidden);
        adaln_res_cpu(ref_h, m.x_mlp_cpu(b, adaln_mod_cpu(ref_h, xm.ms, n_ref, m.hidden), n_ref), xm.mg, n_ref, m.hidden);
      }
    }
  }
}

template <class Model>
std::vector<double> cpu_step_avatar(const Model& m, CpuAvatarState& st, const std::vector<__nv_bfloat16>& vid,
                                    int t_idx, int frames, int h_lat, int w_lat, bool write_vid, bool write_i0) {
  const int ft = h_lat * w_lat, n_tok = frames * ft;
  int hist_tok = 0, hist_a = 0;
  for (const auto& vk : st.layers[0].vid_k) hist_tok += static_cast<int>(vk.size()) / m.hidden;
  for (const auto& ak : st.layers[0].aud_k) hist_a += static_cast<int>(ak.size()) / m.hidden;
  const int hist_f = hist_tok / ft;
  const v3::kernels::Grid3D cur_g[1] = {{frames, h_lat, w_lat}}, hist_g[1] = {{hist_f, h_lat, w_lat}};

  auto h = rms_norm_cpu(m.patch_0.forward(test_gpu::to_f64(vid.data(), vid.size()), n_tok), &m.patch_1, n_tok, m.hidden);
  for (int i = 0; i < m.layers; ++i) {
    const auto& b = m.blocks[sz(i)];
    const CpuMod4 xm = adamod_cpu(b.x_adamod, st.t_embs[sz(t_idx)], m.hidden);
    auto& lk = st.layers[sz(i)];

    std::vector<double> q, k_raw, v;
    split_qkv_cpu(b.x_qkv.forward(adaln_mod_cpu(h, xm.s, n_tok, m.hidden), n_tok), b.q_norm, b.k_norm, n_tok, m.heads,
                  m.head_dim, Model::k_is_pro, q, k_raw, v);
    auto k = k_raw;
    apply_video_rope_cpu(q, cur_g, hist_f, m.heads, m.head_dim, false);
    apply_video_rope_cpu(k, cur_g, hist_f, m.heads, m.head_dim, false);
    if (m.ref_embs > 0) {
      add_r_embed_cpu(q, b.r_embed, 0, 0, n_tok, m.heads, m.head_dim);
      add_r_embed_cpu(k, b.r_embed, 0, 0, n_tok, m.heads, m.head_dim);
    }

    std::vector<double> ak, av;
    auto append_hist_video = [&] {
      if (hist_f <= 0) return;
      std::vector<double> hk;
      for (std::size_t c = 0; c < lk.vid_k.size(); ++c) append_kv(hk, av, lk.vid_k[c], lk.vid_v[c]);
      apply_video_rope_cpu(hk, hist_g, 0, m.heads, m.head_dim, false);
      if (m.ref_embs > 0) add_r_embed_cpu(hk, b.r_embed, 0, 0, hist_tok, m.heads, m.head_dim);
      append_vec(ak, hk);
    };
    if constexpr (Model::k_is_pro) {
      append_hist_video();
      if (hist_a > 0) {
        std::vector<double> hak;
        for (std::size_t c = 0; c < lk.aud_k.size(); ++c) append_kv(hak, av, lk.aud_k[c], lk.aud_v[c]);
        apply_temporal_rope_cpu(hak, 0, hist_a, m.heads, m.head_dim, m.head_dim / 4, m.rope_interp, false);
        append_vec(ak, hak);
      }
      if (!lk.ref_k.empty()) append_kv(ak, av, lk.ref_k, lk.ref_v);
    } else {
      if (!lk.ref_k.empty()) append_kv(ak, av, lk.ref_k, lk.ref_v);
      append_hist_video();
    }
    append_kv(ak, av, k, v);
    append_kv(ak, av, lk.cur_ak, lk.cur_av);
    append_kv(ak, av, lk.cap_k, lk.cap_v);

    const auto oa = attend_cpu(q, ak, av, n_tok, static_cast<int>(ak.size()) / m.hidden, m.heads, m.head_dim);
    adaln_res_cpu(h, b.x_proj.forward(oa, n_tok), xm.g, n_tok, m.hidden);
    adaln_res_cpu(h, m.x_mlp_cpu(b, adaln_mod_cpu(h, xm.ms, n_tok, m.hidden), n_tok), xm.mg, n_tok, m.hidden);

    if (write_i0) {
      lk.pend_i0_k = k_raw; lk.pend_i0_v = v;
    } else if (write_vid) {
      push_ring_kv(lk.vid_k, lk.vid_v, k_raw, v, st.sink_chunks, st.sink_chunks + st.window_chunks);
    }
  }
  if (write_i0) st.has_pend_i0 = true;
  if (write_vid) ++st.chunk_index;
  return m.final_lin.forward(adaln_mod_cpu(h, final_scale_cpu(m, st.t_embs[sz(t_idx)]), n_tok, m.hidden), n_tok);
}

inline void cpu_commit_avatar_audio(CpuAvatarState& st) {
  for (auto& lk : st.layers)
    push_ring_kv(lk.aud_k, lk.aud_v, lk.raw_ak, lk.cur_av, st.sink_chunks, st.sink_chunks + st.window_chunks);
}

enum class EditingMode { steps_only, denoise_only, alternating };

struct EditingParityOpts {
  int sink_frames = 1;
  int max_frames = 4;
  int total_chunks = 6;
  double tol = 0.03;
  std::uint64_t seed = 100;
  bool cuda_graph = false;
  EditingMode mode = EditingMode::steps_only;
  bool check_measure = false;
  const char* tag = "editing";
};

template <class Model>
double run_editing_parity(const Model& m, v3::Dit& dit, cudaStream_t stream, const EditingParityOpts& opt) {
  test_gpu::Rng rng(opt.seed + 100);
  const int h_lat = 4, w_lat = 4, n_tok = h_lat * w_lat;
  const std::vector<v3::kernels::Grid3D> ref_grids = {{1, 3, 4}, {1, 2, 3}};
  const int r0_tok = 12, r1_tok = 6, ref_tok = r0_tok + r1_tok, cap_len = 10;

  const auto ref0_h = test_gpu::rand_bf16(rng, sz(r0_tok, m.video_channels), 0.4);
  const auto ref1_h = test_gpu::rand_bf16(rng, sz(r1_tok, m.video_channels), 0.4);
  const auto cap_h = test_gpu::rand_bf16(rng, sz(cap_len, m.text_dim), 0.4);
  test_gpu::DeviceBuf<__nv_bfloat16> ref0_d(ref0_h), ref1_d(ref1_h), cap_d(cap_h);
  const v3::RefLatentView ref_views[2] = {{ref0_d.ptr, 3, 4}, {ref1_d.ptr, 2, 3}};

  const v3::KvCacheSpec kv_spec = dit.make_kv_cache_spec(h_lat, w_lat, ref_tok, cap_len);
  require(v3::KvCache::vram_bytes(kv_spec) > 0, "kv_cache vram_bytes must be positive");
  v3::KvCache kv;
  kv.allocate(kv_spec, dit.device());
  require(kv.bytes() == v3::KvCache::vram_bytes(kv_spec), "kv_cache allocated bytes mismatch vram_bytes()");

  h3::Arena scratch;
  scratch.resize(std::max(dit.prefill_editing_scratch_bytes(ref_grids, cap_len),
                          dit.step_editing_scratch_bytes(h_lat, w_lat, ref_tok, cap_len)));
  h3::perf::state().reset();
  auto c_pre = make_ctx(scratch, stream);
  dit.prefill_editing(c_pre, ref_views, cap_d.ptr, cap_len, kv, stream);
  CpuEditingState cpu_st =
      cpu_prefill_editing(m, {ref0_h, ref1_h}, ref_grids, cap_h, cap_len, opt.sink_frames, opt.max_frames, dit.timesteps());

  test_gpu::DeviceBuf<__nv_bfloat16> tgt_d(sz(n_tok, m.video_channels)), src_d(sz(n_tok, m.video_channels)),
      vel_d(sz(n_tok, m.video_channels)), out_d(sz(n_tok, m.video_channels));
  test_gpu::DeviceBuf<float> tgt_f32_d(sz(n_tok, m.video_channels));

  if (opt.check_measure) {
    const int vf0 = kv.video_frames();
    auto meas = h3::nn::Ctx::measure();
    dit.step_editing(meas, tgt_d.ptr, src_d.ptr, 2, 0, h_lat, w_lat, kv, vel_d.ptr, true, stream);
    require(meas.total_bytes() > 0 && kv.video_frames() == vf0,
            "step_editing(Ctx::measure()) must return >0 scratch without mutating KvCache");
  }
  if constexpr (Model::k_is_pro) {
    auto ctx = make_ctx(scratch, stream);
    require(!check::error_of([&] {
              dit.step_editing(ctx, tgt_d.ptr, nullptr, 1, 0, h_lat, w_lat, kv, vel_d.ptr, false, stream);
            }).empty(),
            "step_editing with null source before step 0 must throw");
  }

  double worst_rel = 0.0;
  const auto ts = dit.timesteps();
  for (int chunk = 0; chunk < opt.total_chunks; ++chunk) {
    const auto src_h = test_gpu::rand_bf16(rng, sz(n_tok, m.video_channels), 0.4);
    src_d.upload(src_h, stream);
    const bool run_denoise =
        (opt.mode == EditingMode::denoise_only) || (opt.mode == EditingMode::alternating && (chunk % 2 == 1));
    if (!run_denoise) {
      for (int step = 2; step >= 1; --step) {
        const auto tgt_h = test_gpu::rand_bf16(rng, sz(n_tok, m.video_channels), 0.4);
        tgt_d.upload(tgt_h, stream);
        const bool write = (step == 1), pass_src = (!Model::k_is_pro) || (step == 2);
        auto ctx = make_ctx(scratch, stream);
        dit.step_editing(ctx, tgt_d.ptr, pass_src ? src_d.ptr : nullptr, step, chunk, h_lat, w_lat, kv, vel_d.ptr,
                         write, stream);
        const auto got = vel_d.download(stream);
        const auto ref = cpu_step_editing(m, cpu_st, tgt_h, pass_src ? &src_h : nullptr, step, chunk, h_lat, w_lat, write);
        const auto p = test_gpu::compare_parity(got.data(), ref.data(), ref.size(), true);
        worst_rel = std::max(worst_rel, p.rel_l2);
        require(p.rel_l2 < opt.tol, std::string(opt.tag) + " chunk " + std::to_string(chunk) + " step " +
                                        std::to_string(step) + " rel_l2=" + std::to_string(p.rel_l2));
      }
    } else {
      const auto noise_f32 = test_gpu::rand_f32(rng, sz(n_tok, m.video_channels), 0.4);
      tgt_f32_d.upload(noise_f32, stream);
      auto ctx = make_ctx(scratch, stream);
      dit.denoise_editing_chunk(ctx, tgt_f32_d.ptr, src_d.ptr, chunk, h_lat, w_lat, kv, out_d.ptr, stream);
      const auto got = out_d.download(stream);
      std::vector<double> x_cur(noise_f32.begin(), noise_f32.end());
      for (int step = static_cast<int>(ts.size()) - 1; step >= 1; --step) {
        const bool pass_src = (!Model::k_is_pro) || (step == static_cast<int>(ts.size()) - 1);
        const auto vel = cpu_step_editing(m, cpu_st, to_bf16_vec(x_cur), pass_src ? &src_h : nullptr, step, chunk,
                                          h_lat, w_lat, step == 1);
        const double dt = static_cast<double>(ts[sz(step - 1)] - ts[sz(step)]);
        for (std::size_t i = 0; i < x_cur.size(); ++i) x_cur[i] += bf16_round(vel[i]) * dt;
      }
      const auto p = test_gpu::compare_parity(got.data(), x_cur.data(), x_cur.size(), true);
      worst_rel = std::max(worst_rel, p.rel_l2);
      require(p.rel_l2 < opt.tol, std::string(opt.tag) + " denoise chunk " + std::to_string(chunk) +
                                      " rel_l2=" + std::to_string(p.rel_l2));
    }
    require(kv.video_frames() == std::min(chunk + 1, opt.max_frames), "editing kv video_frames count mismatch");
  }
  if (opt.cuda_graph && opt.total_chunks > opt.max_frames + 1)
    require(h3::perf::state().cuda_graph.replays.load() > 0, "expected steady-state editing CUDA graph replays");
  kv.free_vram();
  return worst_rel;
}

struct AvatarParityOpts {
  double tol = 0.035;
  std::uint64_t seed = 300;
  bool cuda_graph = false;
  bool check_measure = false;
  const char* tag = "avatar";
};

template <class Model>
double run_avatar_parity(const Model& m, v3::Dit& dit, cudaStream_t stream, const AvatarParityOpts& opt) {
  test_gpu::Rng rng(opt.seed + 200);
  const int h_lat = 3, w_lat = 3, ft = h_lat * w_lat;
  const std::vector<v3::kernels::Grid3D> ref_grids = {{1, 2, 2}, {1, 2, 3}};
  const int r0_tok = 4, r1_tok = 6, ref_tok = r0_tok + r1_tok, cap_len = 8;
  const int a_dim = m.dac_channels + m.speech_channels;

  const auto ref0_h = test_gpu::rand_bf16(rng, sz(r0_tok, m.video_channels), 0.35);
  const auto ref1_h = test_gpu::rand_bf16(rng, sz(r1_tok, m.video_channels), 0.35);
  const auto cap_h = test_gpu::rand_bf16(rng, sz(cap_len, m.text_dim), 0.35);
  const auto head_h = test_gpu::rand_bf16(rng, sz(ft, m.video_channels), 0.35);
  const auto head_rn_h = test_gpu::rand_bf16(rng, sz(ft, m.video_channels), 0.35);
  const auto aud0_h = test_gpu::rand_bf16(rng, sz(v3::k_head_audio_tokens, a_dim), 0.35);

  test_gpu::DeviceBuf<__nv_bfloat16> ref0_d(ref0_h), ref1_d(ref1_h), cap_d(cap_h);
  test_gpu::DeviceBuf<__nv_bfloat16> head_d(head_h), head_rn_d(head_rn_h), aud0_d(aud0_h);
  const v3::RefLatentView ref_views[2] = {{ref0_d.ptr, 2, 2}, {ref1_d.ptr, 2, 3}};

  v3::KvCache kv;
  kv.allocate(dit.make_kv_cache_spec(h_lat, w_lat, ref_tok, cap_len), dit.device());
  h3::Arena scratch;
  scratch.resize(std::max(dit.prepare_avatar_scratch_bytes(ref_grids, cap_len, v3::k_body_audio_tokens),
                          dit.step_avatar_scratch_bytes(3, h_lat, w_lat, ref_tok, cap_len, v3::k_body_audio_tokens)));
  auto c_pre = make_ctx(scratch, stream);
  dit.prefill_avatar(c_pre, head_d.ptr, head_rn_d.ptr, ref_views, cap_d.ptr, cap_len, aud0_d.ptr,
                     v3::k_head_audio_tokens, h_lat, w_lat, kv, stream);
  require(kv.video_frames() == 1 && kv.audio_tokens() == v3::k_head_audio_tokens && kv.has_pending_i0_ready(),
          "avatar prefill cache state mismatch");

  if (opt.check_measure) {
    const int vf0 = kv.video_frames(), at0 = kv.audio_tokens();
    const bool pi0 = kv.has_pending_i0_ready();
    auto meas = h3::nn::Ctx::measure();
    dit.step_avatar(meas, head_d.ptr, 1, 1, h_lat, w_lat, kv, head_rn_d.ptr, true, false, stream);
    require(meas.total_bytes() > 0 && kv.video_frames() == vf0 && kv.audio_tokens() == at0 &&
                kv.has_pending_i0_ready() == pi0,
            "step_avatar(Ctx::measure()) must return >0 scratch without mutating KvCache");
  }

  CpuAvatarState cpu_st;
  cpu_st.layers.resize(sz(m.layers));
  for (float t : dit.timesteps()) cpu_st.t_embs.push_back(timestep_embed_cpu(m, t));
  cpu_st.t_embs.push_back(timestep_embed_cpu(m, 0.25f));
  cpu_prepare_avatar(m, cpu_st, {ref0_h, ref1_h}, ref_grids, cap_h, cap_len, aud0_h, v3::k_head_audio_tokens);
  (void)cpu_step_avatar(m, cpu_st, head_rn_h, 4, 1, h_lat, w_lat, false, true);
  (void)cpu_step_avatar(m, cpu_st, head_h, 0, 1, h_lat, w_lat, true, false);
  cpu_commit_avatar_audio(cpu_st);

  const int body_tok = 3 * ft;
  test_gpu::DeviceBuf<__nv_bfloat16> aud_d(sz(v3::k_body_audio_tokens, a_dim)), out_d(sz(body_tok, m.video_channels));
  test_gpu::DeviceBuf<float> vid_f32_d(sz(body_tok, m.video_channels));
  h3::perf::state().reset();
  double worst_rel = 0.0;

  for (int chunk = 1; chunk <= 4; ++chunk) {
    const auto aud_h = test_gpu::rand_bf16(rng, sz(v3::k_body_audio_tokens, a_dim), 0.35);
    const auto noise_f32 = test_gpu::rand_f32(rng, sz(body_tok, m.video_channels), 0.4);
    aud_d.upload(aud_h, stream);
    vid_f32_d.upload(noise_f32, stream);
    auto ctx = make_ctx(scratch, stream);
    dit.denoise_avatar_chunk(ctx, vid_f32_d.ptr, ref_views, cap_d.ptr, cap_len, aud_d.ptr, v3::k_body_audio_tokens, 3,
                             h_lat, w_lat, kv, out_d.ptr, stream);
    const auto got = out_d.download(stream);

    if (cpu_st.has_pend_i0 && chunk == cpu_st.sink_chunks + cpu_st.window_chunks) {
      for (auto& lk : cpu_st.layers) { lk.vid_k[0] = lk.pend_i0_k; lk.vid_v[0] = lk.pend_i0_v; }
      cpu_st.has_pend_i0 = false;
    }
    cpu_prepare_avatar(m, cpu_st, {ref0_h, ref1_h}, ref_grids, cap_h, cap_len, aud_h, v3::k_body_audio_tokens);
    std::vector<double> x_cur(noise_f32.size());
    for (std::size_t i = 0; i < noise_f32.size(); ++i)
      x_cur[i] = dit.config().bf16_initial_noise ? bf16_round(noise_f32[i]) : static_cast<double>(noise_f32[i]);
    const bool clean_sink = chunk < cpu_st.sink_chunks;
    const auto ts = dit.timesteps();
    for (int step = static_cast<int>(ts.size()) - 1; step >= 1; --step) {
      const auto vel = cpu_step_avatar(m, cpu_st, to_bf16_vec(x_cur), step, 3, h_lat, w_lat, !clean_sink && (step == 1), false);
      const double dt = static_cast<double>(ts[sz(step - 1)] - ts[sz(step)]);
      for (std::size_t i = 0; i < x_cur.size(); ++i) x_cur[i] += bf16_round(vel[i]) * dt;
    }
    if (clean_sink) (void)cpu_step_avatar(m, cpu_st, to_bf16_vec(x_cur), 0, 3, h_lat, w_lat, true, false);
    cpu_commit_avatar_audio(cpu_st);

    const auto p = test_gpu::compare_parity(got.data(), x_cur.data(), x_cur.size(), true);
    worst_rel = std::max(worst_rel, p.rel_l2);
    require(p.rel_l2 < opt.tol, std::string(opt.tag) + " chunk " + std::to_string(chunk) +
                                    " rel_l2=" + std::to_string(p.rel_l2));
    if (chunk >= cpu_st.sink_chunks + cpu_st.window_chunks)
      require(!kv.has_pending_i0_ready(), "pending_i0 should be consumed at total_chunks");
  }
  if (opt.cuda_graph) require(h3::perf::state().cuda_graph.replays.load() > 0, "expected steady-state avatar CUDA graph replays");
  kv.free_vram();
  return worst_rel;
}

template <class Model>
void run_ring_streaming_parity(const Model& m, const std::filesystem::path& dir, bool bit_exact) {
  auto stream = h3::gpu::Stream::create();
  v3::DitLoadOptions full_opts{};
  full_opts.sink_frames = 1;
  full_opts.kv_cache_frames = 4;
  full_opts.attn_backend = v3::AttnBackend::flash;
  full_opts.cuda_graph = false;
  v3::DitLoadOptions tight_opts = full_opts;
  tight_opts.vram_budget_bytes = std::size_t(1) << 20;

  v3::Dit dit_full, dit_ring;
  dit_full.load(dir, full_opts, stream);
  dit_ring.load(dir, tight_opts, stream);
  require(dit_full.resident_layers() == m.layers && dit_full.ring_slots() == 0, "dit_full must be 100% resident");
  require(dit_ring.resident_layers() < m.layers && dit_ring.ring_slots() >= 1, "dit_ring must stream through Ring");

  test_gpu::Rng rng(999);
  const int h_lat = 4, w_lat = 4, n_tok = 16, ref_tok = 16, cap_len = 8;
  test_gpu::DeviceBuf<__nv_bfloat16> ref_d(test_gpu::rand_bf16(rng, sz(ref_tok, m.video_channels), 0.4)),
      cap_d(test_gpu::rand_bf16(rng, sz(cap_len, m.text_dim), 0.4)),
      src_d(test_gpu::rand_bf16(rng, sz(n_tok, m.video_channels), 0.4)),
      tgt_d(test_gpu::rand_bf16(rng, sz(n_tok, m.video_channels), 0.4)),
      vel_full(sz(n_tok, m.video_channels)), vel_ring(sz(n_tok, m.video_channels));
  const v3::RefLatentView rview[1] = {{ref_d.ptr, 4, 4}};
  const v3::kernels::Grid3D rgrid[1] = {{1, 4, 4}};

  v3::KvCache kv_full, kv_ring;
  kv_full.allocate(dit_full.make_kv_cache_spec(h_lat, w_lat, ref_tok, cap_len), dit_full.device());
  kv_ring.allocate(dit_ring.make_kv_cache_spec(h_lat, w_lat, ref_tok, cap_len), dit_ring.device());

  h3::Arena scratch;
  scratch.resize(std::max(dit_full.prefill_editing_scratch_bytes(rgrid, cap_len),
                          dit_full.step_editing_scratch_bytes(h_lat, w_lat, ref_tok, cap_len)));
  auto c1 = make_ctx(scratch, stream), c2 = make_ctx(scratch, stream);
  dit_full.prefill_editing(c1, rview, cap_d.ptr, cap_len, kv_full, stream);
  dit_ring.prefill_editing(c2, rview, cap_d.ptr, cap_len, kv_ring, stream);
  const int start_step = Model::k_is_pro ? 2 : 1;
  for (int chunk = 0; chunk < 3; ++chunk) {
    for (int step = start_step; step >= 1; --step) {
      const __nv_bfloat16* s_ptr = (!Model::k_is_pro || step == 2) ? src_d.ptr : nullptr;
      const bool write = (step == 1);
      auto s1 = make_ctx(scratch, stream), s2 = make_ctx(scratch, stream);
      dit_full.step_editing(s1, tgt_d.ptr, s_ptr, step, chunk, h_lat, w_lat, kv_full, vel_full.ptr, write, stream);
      dit_ring.step_editing(s2, tgt_d.ptr, s_ptr, step, chunk, h_lat, w_lat, kv_ring, vel_ring.ptr, write, stream);
      const auto a = vel_full.download(stream), b = vel_ring.download(stream);
      if (bit_exact) {
        require(test_gpu::count_diff_bytes(a.data(), b.data(), a.size() * sizeof(__nv_bfloat16)) == 0,
                "Ring streaming is not bit-identical to resident");
      } else {
        const auto p = test_gpu::compare_parity(b.data(), a.data(), a.size(), true);
        require(p.max_abs < 1e-5, "Ring streaming diverged from resident: max_abs=" + std::to_string(p.max_abs));
      }
    }
  }
  dit_ring.set_vram_budget(0, stream);
  require(dit_ring.resident_layers() == m.layers && dit_ring.ring_slots() == 0,
          "set_vram_budget(0) should promote back to 100% resident");
  dit_full.free_vram(stream);
  dit_ring.free_vram(stream);
  kv_full.free_vram();
  kv_ring.free_vram();
}

}  // namespace vidu_oracle
