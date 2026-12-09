#include "check.h"
#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/os.h"
#include "core/safetensors.h"
#include "l1/vidu_backbone_oracle.h"
#include "models/vidu_s3/refiner.h"
#include "nn/ctx.h"
#include "synth_safetensors.h"
#include "test_gpu_utils.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace {

using namespace h3;
namespace v3 = h3::vidu_s3;
namespace fs = std::filesystem;
using check::require;
using vidu_oracle::CpuMod4;
using vidu_oracle::LinearData;
using vidu_oracle::adamod_cpu;
using vidu_oracle::add_linear;
using vidu_oracle::append_vec;
using vidu_oracle::apply_temporal_rope_cpu;
using vidu_oracle::apply_video_rope_cpu;
using vidu_oracle::attend_cpu;
using vidu_oracle::bf16_round;
using vidu_oracle::final_scale_cpu;
using vidu_oracle::gated_mlp_cpu;
using vidu_oracle::make_linear;
using vidu_oracle::rms_norm_cpu;
using vidu_oracle::silu_f64;
using vidu_oracle::split_qkv_cpu;
using vidu_oracle::timestep_embed_cpu;

constexpr int k_gn_groups = 32;
constexpr double k_gn_eps = 1e-5;
constexpr double k_rms_eps = 1e-6;

struct Conv3dHost {
  int c_in = 0, c_out = 0;
  std::vector<float> w, b;
};

struct Conv2dHost {
  int c_in = 0, c_out = 0;
  std::vector<float> w, b;
};

struct GnHost {
  std::vector<float> w, b;
};

struct UpBlockHost {
  Conv3dHost conv1;
  GnHost norm1;
  Conv3dHost conv2;
  GnHost norm2;
};

struct BlockHost {
  LinearData x_qkv, x_proj, x_fc1, x_fc2, x_adamod;
  std::vector<__nv_bfloat16> q_ln, k_ln;
  LinearData a_qkv, a_proj, a_fc1, a_fc2, a_adamod;
  std::vector<__nv_bfloat16> a_q_ln, a_k_ln;
};

struct RefinerFixture {
  bool avatar = false;
  int c_vid = 8, c_dac = 16, c_up = 32, up_blocks = 2;
  int hidden = 256, heads = 2, head_dim = 128, ffn = 256, layers = 2;
  double rope_interp = 25.0 / 3.0;

  Conv3dHost init_conv, final_conv;
  GnHost init_norm;
  std::vector<UpBlockHost> res_blocks, post_res_blocks;
  Conv2dHost up_conv;

  LinearData patch_lin, a_lin, t_lin1, t_lin2, final_mod, final_lin;
  std::vector<__nv_bfloat16> patch_norm, a_norm;
  std::vector<BlockHost> blocks;
};

Conv3dHost make_conv3d(test_gpu::Rng& rng, int c_out, int c_in, double scale) {
  return {c_in, c_out, test_gpu::rand_uniform_f32(rng, std::size_t(c_out) * c_in * 27u, scale),
          test_gpu::rand_uniform_f32(rng, std::size_t(c_out), scale * 0.5)};
}

Conv2dHost make_conv2d(test_gpu::Rng& rng, int c_out, int c_in, double scale) {
  return {c_in, c_out, test_gpu::rand_uniform_f32(rng, std::size_t(c_out) * c_in * 9u, scale),
          test_gpu::rand_uniform_f32(rng, std::size_t(c_out), scale * 0.5)};
}

GnHost make_gn(test_gpu::Rng& rng, int c) {
  GnHost g{std::vector<float>(std::size_t(c)), test_gpu::rand_uniform_f32(rng, std::size_t(c), 0.1)};
  for (float& v : g.w) v = static_cast<float>(0.8 + 0.4 * rng.uniform());
  return g;
}

UpBlockHost make_up_block(test_gpu::Rng& rng, int c, double scale) {
  return {make_conv3d(rng, c, c, scale), make_gn(rng, c), make_conv3d(rng, c, c, scale), make_gn(rng, c)};
}

std::vector<__nv_bfloat16> make_norm_bf16(test_gpu::Rng& rng, int n) {
  std::vector<__nv_bfloat16> out(static_cast<std::size_t>(n));
  for (auto& v : out) v = __float2bfloat16_rn(static_cast<float>(0.8 + 0.4 * rng.uniform()));
  return out;
}

RefinerFixture build_fixture(bool avatar, int up_blocks, int layers, std::uint64_t seed) {
  test_gpu::Rng rng{seed};
  RefinerFixture f;
  f.avatar = avatar;
  f.up_blocks = up_blocks;
  f.layers = layers;
  constexpr double sc_up = 0.08, sc_lin = 0.04;

  f.init_conv = make_conv3d(rng, f.c_up, f.c_vid, sc_up);
  f.init_norm = make_gn(rng, f.c_up);
  for (int i = 0; i < f.up_blocks; ++i) f.res_blocks.push_back(make_up_block(rng, f.c_up, sc_up));
  f.up_conv = make_conv2d(rng, 4 * f.c_up, f.c_up, sc_up);
  for (int i = 0; i < f.up_blocks; ++i) f.post_res_blocks.push_back(make_up_block(rng, f.c_up, sc_up));
  f.final_conv = make_conv3d(rng, f.c_vid, f.c_up, sc_up);

  f.patch_lin = make_linear(rng, f.hidden, f.c_vid, sc_lin, true, false, 0);
  f.patch_norm = make_norm_bf16(rng, f.hidden);
  if (avatar) {
    f.a_lin = make_linear(rng, f.hidden, f.c_dac, sc_lin, true, false, 0);
    f.a_norm = make_norm_bf16(rng, f.hidden);
  }
  f.t_lin1 = make_linear(rng, f.hidden, 256, sc_lin, true, false, 0);
  f.t_lin2 = make_linear(rng, f.hidden, f.hidden, sc_lin, true, false, 0);
  f.final_mod = make_linear(rng, f.hidden, f.hidden, sc_lin, true, false, 0);
  f.final_lin = make_linear(rng, f.c_vid, f.hidden, sc_lin, true, false, 0);

  f.blocks.resize(static_cast<std::size_t>(f.layers));
  for (int l = 0; l < f.layers; ++l) {
    BlockHost& b = f.blocks[static_cast<std::size_t>(l)];
    b.x_qkv = make_linear(rng, 3 * f.hidden, f.hidden, sc_lin, false, true, 64);
    b.x_proj = make_linear(rng, f.hidden, f.hidden, sc_lin, false, true, 64);
    b.q_ln = make_norm_bf16(rng, f.head_dim);
    b.k_ln = make_norm_bf16(rng, f.head_dim);
    b.x_fc1 = make_linear(rng, 2 * f.ffn, f.hidden, sc_lin, false, true, 128);
    b.x_fc2 = make_linear(rng, f.hidden, f.ffn, sc_lin, false, true, 64);
    b.x_adamod = make_linear(rng, 4 * f.hidden, f.hidden, sc_lin, true, false, 0);
    if (avatar) {
      b.a_qkv = make_linear(rng, 3 * f.hidden, f.hidden, sc_lin, false, true, 64);
      b.a_proj = make_linear(rng, f.hidden, f.hidden, sc_lin, false, true, 64);
      b.a_q_ln = make_norm_bf16(rng, f.head_dim);
      b.a_k_ln = make_norm_bf16(rng, f.head_dim);
      b.a_fc1 = make_linear(rng, 2 * f.ffn, f.hidden, sc_lin, false, true, 128);
      b.a_fc2 = make_linear(rng, f.hidden, f.ffn, sc_lin, false, true, 64);
      b.a_adamod = make_linear(rng, 4 * f.hidden, f.hidden, sc_lin, true, false, 0);
    }
  }
  return f;
}

void write_fixture(const RefinerFixture& f, const fs::path& dir) {
  test_synth::StBuilder st;
  auto add_conv3d = [&](const std::string& p, const Conv3dHost& c) {
    st.add_f32(p + ".weight", {c.c_out, c.c_in, 3, 3, 3}, c.w);
    st.add_f32(p + ".bias", {c.c_out}, c.b);
  };
  auto add_gn = [&](const std::string& p, const GnHost& g, int c) {
    st.add_f32(p + ".weight", {c}, g.w);
    st.add_f32(p + ".bias", {c}, g.b);
  };
  auto add_up_blocks = [&](const std::string& pfx, const std::vector<UpBlockHost>& blks) {
    for (int i = 0; i < static_cast<int>(blks.size()); ++i) {
      const std::string p = pfx + std::to_string(i);
      const auto& b = blks[static_cast<std::size_t>(i)];
      add_conv3d(p + ".conv1", b.conv1);
      add_gn(p + ".norm1", b.norm1, f.c_up);
      add_conv3d(p + ".conv2", b.conv2);
      add_gn(p + ".norm2", b.norm2, f.c_up);
    }
  };

  add_conv3d("upscaler.initial_conv", f.init_conv);
  add_gn("upscaler.initial_norm", f.init_norm, f.c_up);
  add_up_blocks("upscaler.res_blocks.", f.res_blocks);
  st.add_f32("upscaler.upsampler.conv.weight", {f.up_conv.c_out, f.up_conv.c_in, 3, 3}, f.up_conv.w);
  st.add_f32("upscaler.upsampler.conv.bias", {f.up_conv.c_out}, f.up_conv.b);
  add_up_blocks("upscaler.post_upsample_res_blocks.", f.post_res_blocks);
  add_conv3d("upscaler.final_conv", f.final_conv);

  add_linear(st, "patch_embed.0", f.patch_lin);
  st.add_bf16("patch_embed.1.weight", {f.hidden}, f.patch_norm);
  if (f.avatar) {
    add_linear(st, "a_embed.0", f.a_lin);
    st.add_bf16("a_embed.1.weight", {f.hidden}, f.a_norm);
  }
  add_linear(st, "timestep_embed.linear1", f.t_lin1);
  add_linear(st, "timestep_embed.linear2", f.t_lin2);
  add_linear(st, "final_layer.adaln_modulation.1", f.final_mod);
  add_linear(st, "final_layer.linear", f.final_lin);

  for (int l = 0; l < f.layers; ++l) {
    const std::string p = "vidu_blocks." + std::to_string(l) + ".";
    const BlockHost& b = f.blocks[static_cast<std::size_t>(l)];
    add_linear(st, p + "self_attention.x_qkv", b.x_qkv);
    add_linear(st, p + "self_attention.x_proj", b.x_proj);
    st.add_bf16(p + "self_attention.q_layernorm.weight", {f.head_dim}, b.q_ln);
    st.add_bf16(p + "self_attention.k_layernorm.weight", {f.head_dim}, b.k_ln);
    add_linear(st, p + "x_mlp.linear_fc1", b.x_fc1);
    add_linear(st, p + "x_mlp.linear_fc2", b.x_fc2);
    add_linear(st, p + "x_adamod.modulate_proj", b.x_adamod);
    if (f.avatar) {
      add_linear(st, p + "self_attention.a_qkv", b.a_qkv);
      add_linear(st, p + "self_attention.a_proj", b.a_proj);
      st.add_bf16(p + "self_attention.a_q_layernorm.weight", {f.head_dim}, b.a_q_ln);
      st.add_bf16(p + "self_attention.a_k_layernorm.weight", {f.head_dim}, b.a_k_ln);
      add_linear(st, p + "a_mlp.linear_fc1", b.a_fc1);
      add_linear(st, p + "a_mlp.linear_fc2", b.a_fc2);
      add_linear(st, p + "a_adamod.modulate_proj", b.a_adamod);
    }
  }

  st.write(dir / "model.safetensors");
  nlohmann::json cfg = {
      {"hidden_size", f.hidden}, {"video_channels", f.c_vid}, {"num_attention_heads", f.heads},
      {"num_layers", f.layers}, {"ffn_hidden_size", f.ffn}, {"gemm_backend", "int8"},
      {"task", f.avatar ? "avatar" : "editing"}, {"upscaler_channels", f.c_up}, {"upscaler_blocks", f.up_blocks},
  };
  if (f.avatar) {
    cfg["dac_channels"] = f.c_dac;
    cfg["rope_interpolate_factor"] = f.rope_interp;
  }
  check::write_text(dir / "config.json", cfg.dump(2));
}

std::vector<double> conv3d_cpu_f64(const std::vector<double>& x, const Conv3dHost& c, int t, int h, int w) {
  const std::size_t hw = static_cast<std::size_t>(h) * w, thw = static_cast<std::size_t>(t) * hw;
  std::vector<double> y(static_cast<std::size_t>(c.c_out) * thw, 0.0);
  for (int co = 0; co < c.c_out; ++co) {
    const double bias = static_cast<double>(c.b[static_cast<std::size_t>(co)]);
    for (int ot = 0; ot < t; ++ot)
      for (int oy = 0; oy < h; ++oy)
        for (int ox = 0; ox < w; ++ox) {
          double acc = bias;
          for (int ci = 0; ci < c.c_in; ++ci)
            for (int kt = 0; kt < 3; ++kt) {
              const int it = ot + kt - 1;
              if (it < 0 || it >= t) continue;
              for (int ky = 0; ky < 3; ++ky) {
                const int iy = oy + ky - 1;
                if (iy < 0 || iy >= h) continue;
                for (int kx = 0; kx < 3; ++kx) {
                  const int ix = ox + kx - 1;
                  if (ix < 0 || ix >= w) continue;
                  const std::size_t wi = (((static_cast<std::size_t>(co) * c.c_in + ci) * 3u + kt) * 3u + ky) * 3u + kx;
                  const std::size_t xi = (static_cast<std::size_t>(ci) * t + it) * hw + static_cast<std::size_t>(iy) * w + ix;
                  acc += static_cast<double>(c.w[wi]) * x[xi];
                }
              }
            }
          y[(static_cast<std::size_t>(co) * t + ot) * hw + static_cast<std::size_t>(oy) * w + ox] = acc;
        }
  }
  return y;
}

std::vector<double> gn_cpu_f64(const std::vector<double>& x, const GnHost& g, int c, int t, int h, int w) {
  const std::size_t thw = static_cast<std::size_t>(t) * h * w;
  const int cpg = c / k_gn_groups;
  std::vector<double> y(x.size());
  for (int grp = 0; grp < k_gn_groups; ++grp) {
    const std::size_t n = static_cast<std::size_t>(cpg) * thw;
    double sum = 0.0, var = 0.0;
    for (int lc = 0; lc < cpg; ++lc)
      for (std::size_t i = 0; i < thw; ++i) sum += x[static_cast<std::size_t>(grp * cpg + lc) * thw + i];
    const double mean = sum / static_cast<double>(n);
    for (int lc = 0; lc < cpg; ++lc)
      for (std::size_t i = 0; i < thw; ++i) {
        const double d = x[static_cast<std::size_t>(grp * cpg + lc) * thw + i] - mean;
        var += d * d;
      }
    const double inv = 1.0 / std::sqrt(var / static_cast<double>(n) + k_gn_eps);
    for (int lc = 0; lc < cpg; ++lc) {
      const int ch = grp * cpg + lc;
      const double gw = static_cast<double>(g.w[static_cast<std::size_t>(ch)]);
      const double gb = static_cast<double>(g.b[static_cast<std::size_t>(ch)]);
      for (std::size_t i = 0; i < thw; ++i) {
        const std::size_t idx = static_cast<std::size_t>(ch) * thw + i;
        y[idx] = (x[idx] - mean) * inv * gw + gb;
      }
    }
  }
  return y;
}

std::vector<double> upscale_block_cpu_f64(const std::vector<double>& x, const UpBlockHost& b, int c, int t, int h, int w) {
  auto h1 = gn_cpu_f64(conv3d_cpu_f64(x, b.conv1, t, h, w), b.norm1, c, t, h, w);
  for (double& v : h1) v = silu_f64(v);
  auto h2 = gn_cpu_f64(conv3d_cpu_f64(h1, b.conv2, t, h, w), b.norm2, c, t, h, w);
  for (std::size_t i = 0; i < h2.size(); ++i) h2[i] = silu_f64(x[i] + h2[i]);
  return h2;
}

std::vector<double> upscaler_cpu_f64(const RefinerFixture& f, const std::vector<float>& lr_f32, int t, int h_lr, int w_lr) {
  std::vector<double> lr(lr_f32.begin(), lr_f32.end());
  auto hidden = gn_cpu_f64(conv3d_cpu_f64(lr, f.init_conv, t, h_lr, w_lr), f.init_norm, f.c_up, t, h_lr, w_lr);
  for (double& v : hidden) v = silu_f64(v);
  for (const auto& blk : f.res_blocks) hidden = upscale_block_cpu_f64(hidden, blk, f.c_up, t, h_lr, w_lr);

  const int h_hr = h_lr * 2, w_hr = w_lr * 2;
  const std::size_t hw_lr = static_cast<std::size_t>(h_lr) * w_lr, hw_hr = static_cast<std::size_t>(h_hr) * w_hr;
  std::vector<double> up(static_cast<std::size_t>(f.c_up) * t * hw_hr, 0.0);
  for (int ti = 0; ti < t; ++ti) {
    std::vector<double> c4(static_cast<std::size_t>(4 * f.c_up) * hw_lr, 0.0);
    for (int co = 0; co < 4 * f.c_up; ++co) {
      const double bias = static_cast<double>(f.up_conv.b[static_cast<std::size_t>(co)]);
      for (int oy = 0; oy < h_lr; ++oy)
        for (int ox = 0; ox < w_lr; ++ox) {
          double acc = bias;
          for (int ci = 0; ci < f.c_up; ++ci)
            for (int ky = 0; ky < 3; ++ky) {
              const int iy = oy + ky - 1;
              if (iy < 0 || iy >= h_lr) continue;
              for (int kx = 0; kx < 3; ++kx) {
                const int ix = ox + kx - 1;
                if (ix < 0 || ix >= w_lr) continue;
                acc += static_cast<double>(f.up_conv.w[((static_cast<std::size_t>(co) * f.c_up + ci) * 3u + ky) * 3u + kx]) *
                       hidden[(static_cast<std::size_t>(ci) * t + ti) * hw_lr + static_cast<std::size_t>(iy) * w_lr + ix];
              }
            }
          c4[static_cast<std::size_t>(co) * hw_lr + static_cast<std::size_t>(oy) * w_lr + ox] = acc;
        }
    }
    for (int ch = 0; ch < f.c_up; ++ch)
      for (int oy = 0; oy < h_hr; ++oy)
        for (int ox = 0; ox < w_hr; ++ox) {
          const int sc = ch * 4 + (oy & 1) * 2 + (ox & 1);
          up[(static_cast<std::size_t>(ch) * t + ti) * hw_hr + static_cast<std::size_t>(oy) * w_hr + ox] =
              c4[static_cast<std::size_t>(sc) * hw_lr + static_cast<std::size_t>(oy >> 1) * w_lr + (ox >> 1)];
        }
  }

  for (const auto& blk : f.post_res_blocks) up = upscale_block_cpu_f64(up, blk, f.c_up, t, h_hr, w_hr);
  auto out = conv3d_cpu_f64(up, f.final_conv, t, h_hr, w_hr);
  for (int ch = 0; ch < f.c_vid; ++ch)
    for (int ti = 0; ti < t; ++ti)
      for (int oy = 0; oy < h_hr; ++oy) {
        const double sy = std::clamp((oy + 0.5) * 0.5 - 0.5, 0.0, static_cast<double>(h_lr - 1));
        const int y0 = static_cast<int>(std::floor(sy)), y1 = std::min(y0 + 1, h_lr - 1);
        const double wy = sy - y0;
        for (int ox = 0; ox < w_hr; ++ox) {
          const double sx = std::clamp((ox + 0.5) * 0.5 - 0.5, 0.0, static_cast<double>(w_lr - 1));
          const int x0 = static_cast<int>(std::floor(sx)), x1 = std::min(x0 + 1, w_lr - 1);
          const double wx = sx - x0;
          const std::size_t base = (static_cast<std::size_t>(ch) * t + ti) * hw_lr;
          const double top = lr[base + static_cast<std::size_t>(y0) * w_lr + x0] +
                             wy * (lr[base + static_cast<std::size_t>(y1) * w_lr + x0] -
                                   lr[base + static_cast<std::size_t>(y0) * w_lr + x0]);
          const double bot = lr[base + static_cast<std::size_t>(y0) * w_lr + x1] +
                             wy * (lr[base + static_cast<std::size_t>(y1) * w_lr + x1] -
                                   lr[base + static_cast<std::size_t>(y0) * w_lr + x1]);
          out[(static_cast<std::size_t>(ch) * t + ti) * hw_hr + static_cast<std::size_t>(oy) * w_hr + ox] +=
              top + wx * (bot - top);
        }
      }
  return out;
}

std::vector<double> refiner_affine_cpu(const std::vector<double>& x, const std::vector<double>& mod,
                                       const std::vector<double>* res, const std::vector<int>* sel, int rows,
                                       int hidden) {
  std::vector<double> y = rms_norm_cpu(x, nullptr, rows, hidden);
  for (int r = 0; r < rows; ++r) {
    const std::size_t m_off = sel ? (static_cast<std::size_t>((*sel)[static_cast<std::size_t>(r)]) * hidden) : 0u;
    for (int c = 0; c < hidden; ++c) {
      const std::size_t idx = static_cast<std::size_t>(r) * hidden + c;
      const double delta = bf16_round(y[idx] * mod[m_off + c]);
      y[idx] = res ? bf16_round((*res)[idx] + delta) : delta;
    }
  }
  return y;
}

std::array<std::vector<double>, 4> pair_mod(const CpuMod4& m0, const CpuMod4& m1) {
  std::array<std::vector<double>, 4> out = {m0.s, m0.g, m0.ms, m0.mg};
  append_vec(out[0], m1.s);
  append_vec(out[1], m1.g);
  append_vec(out[2], m1.ms);
  append_vec(out[3], m1.mg);
  return out;
}

std::vector<double> refine_window_cpu_f64(const RefinerFixture& f, const std::vector<float>& lr_f32,
                                          const std::vector<float>* ref_hr_f32, const std::vector<float>* audio_dac_f32,
                                          const std::vector<float>& noise_f32, int t_win, int h_lr, int w_lr,
                                          int prefix_frames, int audio_tokens, bool return_full_window) {
  const int h_hr = h_lr * 2, w_hr = w_lr * 2, hw_hr = h_hr * w_hr, t_new = t_win - prefix_frames;
  std::vector<double> state = upscaler_cpu_f64(f, lr_f32, t_win, h_lr, w_lr);
  if (prefix_frames == 1) {
    for (int ch = 0; ch < f.c_vid; ++ch)
      for (int p = 0; p < hw_hr; ++p)
        state[(static_cast<std::size_t>(ch) * t_win) * hw_hr + p] =
            static_cast<double>((*ref_hr_f32)[static_cast<std::size_t>(ch) * hw_hr + p]);
  }
  for (int ch = 0; ch < f.c_vid; ++ch)
    for (int off = 0; off < t_new; ++off)
      for (int p = 0; p < hw_hr; ++p) {
        const std::size_t si = (static_cast<std::size_t>(ch) * t_win + prefix_frames + off) * hw_hr + p;
        state[si] = 0.5 * state[si] + 0.5 * static_cast<double>(noise_f32[(static_cast<std::size_t>(ch) * t_new + off) * hw_hr + p]);
      }

  const int tokens_v = t_win * hw_hr;
  std::vector<double> v_in(static_cast<std::size_t>(tokens_v) * f.c_vid);
  for (int ti = 0; ti < t_win; ++ti)
    for (int p = 0; p < hw_hr; ++p)
      for (int ch = 0; ch < f.c_vid; ++ch)
        v_in[static_cast<std::size_t>(ti * hw_hr + p) * f.c_vid + ch] =
            bf16_round(state[(static_cast<std::size_t>(ch) * t_win + ti) * hw_hr + p]);
  std::vector<double> video = rms_norm_cpu(f.patch_lin.forward(v_in, tokens_v, false, true), &f.patch_norm, tokens_v, f.hidden);

  std::vector<double> audio;
  if (audio_tokens > 0) {
    std::vector<double> a_in(static_cast<std::size_t>(audio_tokens) * f.c_dac);
    for (int tok = 0; tok < audio_tokens; ++tok)
      for (int ch = 0; ch < f.c_dac; ++ch)
        a_in[static_cast<std::size_t>(tok) * f.c_dac + ch] =
            bf16_round((*audio_dac_f32)[static_cast<std::size_t>(ch) * audio_tokens + tok]);
    audio = rms_norm_cpu(f.a_lin.forward(a_in, audio_tokens, false, true), &f.a_norm, audio_tokens, f.hidden);
  }

  const auto t0 = timestep_embed_cpu(f, 0.0f), t5 = timestep_embed_cpu(f, 0.5f);
  std::vector<int> sel(static_cast<std::size_t>(tokens_v));
  for (int tok = 0; tok < tokens_v; ++tok) sel[static_cast<std::size_t>(tok)] = (tok < prefix_frames * hw_hr) ? 0 : 1;
  const v3::kernels::Grid3D vid_g[1] = {{t_win, h_hr, w_hr}};

  for (int l = 0; l < f.layers; ++l) {
    const BlockHost& b = f.blocks[static_cast<std::size_t>(l)];
    const auto x_mod = pair_mod(adamod_cpu(b.x_adamod, t0, f.hidden), adamod_cpu(b.x_adamod, t5, f.hidden));
    const auto qkv_v = b.x_qkv.forward(refiner_affine_cpu(video, x_mod[0], nullptr, &sel, tokens_v, f.hidden), tokens_v, true, true);
    std::vector<double> q_v, k_v, v_v;
    split_qkv_cpu(qkv_v, b.q_ln, b.k_ln, tokens_v, f.heads, f.head_dim, false, q_v, k_v, v_v);
    apply_video_rope_cpu(q_v, vid_g, 0, f.heads, f.head_dim, false);
    apply_video_rope_cpu(k_v, vid_g, 0, f.heads, f.head_dim, false);

    CpuMod4 a_mod;
    if (audio_tokens > 0) {
      a_mod = adamod_cpu(b.a_adamod, t0, f.hidden);
      const auto qkv_a = b.a_qkv.forward(refiner_affine_cpu(audio, a_mod.s, nullptr, nullptr, audio_tokens, f.hidden), audio_tokens, true, true);
      std::vector<double> q_a, k_a, v_a;
      split_qkv_cpu(qkv_a, b.a_q_ln, b.a_k_ln, audio_tokens, f.heads, f.head_dim, false, q_a, k_a, v_a);
      apply_temporal_rope_cpu(q_a, 0, audio_tokens, f.heads, f.head_dim, f.head_dim / 4, f.rope_interp, false);
      apply_temporal_rope_cpu(k_a, 0, audio_tokens, f.heads, f.head_dim, f.head_dim / 4, f.rope_interp, false);
      append_vec(q_v, q_a);
      append_vec(k_v, k_a);
      append_vec(v_v, v_a);
    }

    const int tot = tokens_v + audio_tokens;
    const auto attn_out = attend_cpu(q_v, k_v, v_v, tot, tot, f.heads, f.head_dim);
    std::vector<double> attn_v(attn_out.begin(), attn_out.begin() + static_cast<std::ptrdiff_t>(tokens_v) * f.hidden);
    video = refiner_affine_cpu(b.x_proj.forward(attn_v, tokens_v, true, true), x_mod[1], &video, &sel, tokens_v, f.hidden);
    const auto v_upd = gated_mlp_cpu(b.x_fc1, b.x_fc2, refiner_affine_cpu(video, x_mod[2], nullptr, &sel, tokens_v, f.hidden), tokens_v, true, true);
    video = refiner_affine_cpu(v_upd, x_mod[3], &video, &sel, tokens_v, f.hidden);

    if (audio_tokens > 0) {
      std::vector<double> attn_a(attn_out.begin() + static_cast<std::ptrdiff_t>(tokens_v) * f.hidden, attn_out.end());
      audio = refiner_affine_cpu(b.a_proj.forward(attn_a, audio_tokens, true, true), a_mod.g, &audio, nullptr, audio_tokens, f.hidden);
      const auto a_upd = gated_mlp_cpu(b.a_fc1, b.a_fc2, refiner_affine_cpu(audio, a_mod.ms, nullptr, nullptr, audio_tokens, f.hidden), audio_tokens, true, true);
      audio = refiner_affine_cpu(a_upd, a_mod.mg, &audio, nullptr, audio_tokens, f.hidden);
    }
  }

  auto fscale = final_scale_cpu(f, t0);
  append_vec(fscale, final_scale_cpu(f, t5));
  const auto vel = f.final_lin.forward(refiner_affine_cpu(video, fscale, nullptr, &sel, tokens_v, f.hidden), tokens_v, false, true);
  for (int ch = 0; ch < f.c_vid; ++ch)
    for (int ti = prefix_frames; ti < t_win; ++ti)
      for (int p = 0; p < hw_hr; ++p)
        state[(static_cast<std::size_t>(ch) * t_win + ti) * hw_hr + p] -=
            0.5 * vel[static_cast<std::size_t>(ti * hw_hr + p) * f.c_vid + ch];

  if (return_full_window || prefix_frames == 0) return state;
  std::vector<double> trimmed(static_cast<std::size_t>(f.c_vid) * t_new * hw_hr);
  for (int ch = 0; ch < f.c_vid; ++ch)
    for (int off = 0; off < t_new; ++off)
      for (int p = 0; p < hw_hr; ++p)
        trimmed[(static_cast<std::size_t>(ch) * t_new + off) * hw_hr + p] =
            state[(static_cast<std::size_t>(ch) * t_win + prefix_frames + off) * hw_hr + p];
  return trimmed;
}

Arena make_arena(std::size_t bytes) {
  Arena a;
  if (bytes > 0) a.resize(bytes);
  return a;
}

void test_upscaler_fp64_parity() {
  check::ScratchDir tmp("vidu_refiner_upscaler");
  const RefinerFixture fix = build_fixture(false, 4, 1, 101);
  write_fixture(fix, tmp.dir);

  gpu::Stream stream = gpu::Stream::create();
  v3::Refiner ref = v3::Refiner::load(tmp.dir, 0, stream);
  require(ref.loaded() && ref.config().upscaler_blocks == 4, "upscaler fixture config mismatch");

  test_gpu::Rng rng{202};
  for (int t : {1, 3}) {
    const int h_lr = 4, w_lr = 5;
    const std::size_t lr_n = static_cast<std::size_t>(fix.c_vid) * t * h_lr * w_lr;
    const std::size_t hr_n = static_cast<std::size_t>(fix.c_vid) * t * (2 * h_lr) * (2 * w_lr);
    const std::vector<float> lr_h = test_gpu::rand_uniform_f32(rng, lr_n, 1.0);
    const std::vector<double> want = upscaler_cpu_f64(fix, lr_h, t, h_lr, w_lr);

    test_gpu::DeviceBuf<float> lr_d(lr_h), hr_d(hr_n);
    const std::size_t ws = ref.upscale_scratch_bytes(t, h_lr, w_lr);
    Arena scratch = make_arena(ws);
    nn::Ctx ctx = nn::Ctx::over(scratch.at(0), ws, stream);
    ref.upscale(ctx, lr_d.ptr, t, h_lr, w_lr, hr_d.ptr, stream);
    const auto p = test_gpu::compare_parity(hr_d.download(stream).data(), want.data(), hr_n, true);
    std::printf("  upscaler T=%d: max_abs=%.3e rel_l2=%.3e\n", t, p.max_abs, p.rel_l2);
    require(p.max_abs < 1e-4 && p.rel_l2 < 1e-5, "upscaler parity mismatch");
  }
}

void test_editing_refiner_parity() {
  check::ScratchDir tmp("vidu_refiner_editing");
  const RefinerFixture fix = build_fixture(false, 2, 2, 303);
  write_fixture(fix, tmp.dir);

  gpu::Stream stream = gpu::Stream::create();
  v3::Refiner ref = v3::Refiner::load(tmp.dir, 0, stream);
  require(!ref.config().is_avatar() && ref.config().layers == 2, "editing fixture config mismatch");

  test_gpu::Rng rng{404};
  const int h_lr = 3, w_lr = 4, hw_hr = (2 * h_lr) * (2 * w_lr);

  {
    const auto lr_h = test_gpu::rand_uniform_f32(rng, static_cast<std::size_t>(fix.c_vid) * h_lr * w_lr, 0.8);
    const auto noise_h = test_gpu::rand_uniform_f32(rng, static_cast<std::size_t>(fix.c_vid) * hw_hr, 1.0);
    const auto want = refine_window_cpu_f64(fix, lr_h, nullptr, nullptr, noise_h, 1, h_lr, w_lr, 0, 0, false);

    test_gpu::DeviceBuf<float> lr_d(lr_h), noise_d(noise_h), out_d(want.size());
    v3::WindowInput in{};
    in.lr_window_f32 = lr_d.ptr; in.noise_f32 = noise_d.ptr;
    in.t_window = 1; in.h_lr = h_lr; in.w_lr = w_lr; in.attn = v3::AttnBackend::flash;

    const std::size_t ws = ref.scratch_bytes({1, h_lr, w_lr, 0, 0, v3::AttnBackend::flash});
    Arena scratch = make_arena(ws);
    nn::Ctx ctx = nn::Ctx::over(scratch.at(0), ws, stream);
    ref.refine_window(ctx, in, out_d.ptr, stream);
    const auto p = test_gpu::compare_parity(out_d.download(stream).data(), want.data(), want.size(), true);
    std::printf("  editing chunk0 (flash): max_abs=%.3e rel_l2=%.3e cos=%.6f\n", p.max_abs, p.rel_l2, p.cosine);
    require(p.rel_l2 < 5e-3 && p.cosine > 0.9999, "editing chunk0 parity mismatch");

    const std::size_t sage_ws = ref.scratch_bytes({1, h_lr, w_lr, 0, 0, v3::AttnBackend::sage});
    Arena sage_scratch = make_arena(sage_ws);
    nn::Ctx sage_ctx = nn::Ctx::over(sage_scratch.at(0), sage_ws, stream);
    in.attn = v3::AttnBackend::sage;
    ref.refine_window(sage_ctx, in, out_d.ptr, stream);
    const auto ps = test_gpu::compare_parity(out_d.download(stream).data(), want.data(), want.size(), true);
    std::printf("  editing chunk0 (sage):  cos=%.6f\n", ps.cosine);
    require(ps.cosine > 0.995, "editing chunk0 sage cosine too low");
  }

  {
    const auto lr_h = test_gpu::rand_uniform_f32(rng, static_cast<std::size_t>(fix.c_vid) * 2 * h_lr * w_lr, 0.8);
    const auto ref_h = test_gpu::rand_uniform_f32(rng, static_cast<std::size_t>(fix.c_vid) * hw_hr, 0.8);
    const auto noise_h = test_gpu::rand_uniform_f32(rng, static_cast<std::size_t>(fix.c_vid) * hw_hr, 1.0);
    const auto want = refine_window_cpu_f64(fix, lr_h, &ref_h, nullptr, noise_h, 2, h_lr, w_lr, 1, 0, false);

    test_gpu::DeviceBuf<float> lr_d(lr_h), ref_d(ref_h), noise_d(noise_h), out_d(want.size());
    const std::size_t ws = ref.scratch_bytes({2, h_lr, w_lr, 1, 0, v3::AttnBackend::flash});
    Arena scratch = make_arena(ws);
    v3::WindowInput in{};
    in.lr_window_f32 = lr_d.ptr; in.reference_hr_f32 = ref_d.ptr; in.noise_f32 = noise_d.ptr;
    in.t_window = 2; in.h_lr = h_lr; in.w_lr = w_lr; in.prefix_frames = 1; in.attn = v3::AttnBackend::flash;
    {
      nn::Ctx ctx = nn::Ctx::over(scratch.at(0), ws, stream);
      ref.refine_window(ctx, in, out_d.ptr, stream);
    }
    const auto p = test_gpu::compare_parity(out_d.download(stream).data(), want.data(), want.size(), true);
    std::printf("  editing chunk1 (prefix=1): max_abs=%.3e rel_l2=%.3e cos=%.6f\n", p.max_abs, p.rel_l2, p.cosine);
    require(p.rel_l2 < 5e-3 && p.cosine > 0.9999, "editing chunk1 parity mismatch");

    const std::uint64_t s0 = v3::frame_noise_seed(42, 0), s1 = v3::frame_noise_seed(42, 1);
    require((s0 >> 63) == 0 && (s1 >> 63) == 0 && s0 != s1, "frame_noise_seed invariant failed");
    in.noise_f32 = nullptr; in.seed = 42; in.first_new_frame_idx = 1;
    test_gpu::DeviceBuf<float> pa(want.size()), pb(want.size());
    { nn::Ctx c = nn::Ctx::over(scratch.at(0), ws, stream); ref.refine_window(c, in, pa.ptr, stream); }
    { nn::Ctx c = nn::Ctx::over(scratch.at(0), ws, stream); ref.refine_window(c, in, pb.ptr, stream); }
    const auto ha = pa.download(stream), hb = pb.download(stream);
    require(test_gpu::count_diff_bytes(ha.data(), hb.data(), ha.size() * sizeof(float)) == 0,
            "Philox noise injection not deterministic");
  }
}

void test_avatar_refiner_parity() {
  check::ScratchDir tmp("vidu_refiner_avatar");
  const RefinerFixture fix = build_fixture(true, 2, 2, 505);
  write_fixture(fix, tmp.dir);

  gpu::Stream stream = gpu::Stream::create();
  v3::Refiner ref = v3::Refiner::load(tmp.dir, 0, stream);
  require(ref.config().is_avatar() && ref.config().dac_channels == fix.c_dac, "avatar fixture config mismatch");

  test_gpu::Rng rng{606};
  const int h_lr = 3, w_lr = 3, hw_hr = (2 * h_lr) * (2 * w_lr);
  for (int chunk = 0; chunk < 2; ++chunk) {
    const int t_win = (chunk == 0) ? 2 : 3, t_new = t_win - 1, audio_tokens = (chunk == 0) ? 8 : 10;
    const bool return_full = (chunk == 0);
    const auto lr_h = test_gpu::rand_uniform_f32(rng, static_cast<std::size_t>(fix.c_vid) * t_win * h_lr * w_lr, 0.8);
    const auto ref_h = test_gpu::rand_uniform_f32(rng, static_cast<std::size_t>(fix.c_vid) * hw_hr, 0.8);
    const auto audio_h = test_gpu::rand_uniform_f32(rng, static_cast<std::size_t>(fix.c_dac) * audio_tokens, 0.8);
    const auto noise_h = test_gpu::rand_uniform_f32(rng, static_cast<std::size_t>(fix.c_vid) * t_new * hw_hr, 1.0);
    const auto want = refine_window_cpu_f64(fix, lr_h, &ref_h, &audio_h, noise_h, t_win, h_lr, w_lr, 1, audio_tokens, return_full);

    test_gpu::DeviceBuf<float> lr_d(lr_h), ref_d(ref_h), audio_d(audio_h), noise_d(noise_h), out_d(want.size());
    const std::size_t ws = ref.scratch_bytes({t_win, h_lr, w_lr, 1, audio_tokens, v3::AttnBackend::flash});
    Arena scratch = make_arena(ws);
    nn::Ctx ctx = nn::Ctx::over(scratch.at(0), ws, stream);
    v3::WindowInput in{};
    in.lr_window_f32 = lr_d.ptr; in.reference_hr_f32 = ref_d.ptr; in.audio_dac_f32 = audio_d.ptr; in.noise_f32 = noise_d.ptr;
    in.t_window = t_win; in.h_lr = h_lr; in.w_lr = w_lr; in.prefix_frames = 1; in.audio_tokens = audio_tokens;
    in.return_full_window = return_full; in.attn = v3::AttnBackend::flash;
    ref.refine_window(ctx, in, out_d.ptr, stream);

    const auto got = out_d.download(stream);
    const auto p = test_gpu::compare_parity(got.data(), want.data(), want.size(), true);
    std::printf("  avatar chunk%d (audio=%d full=%d): max_abs=%.3e rel_l2=%.3e cos=%.6f\n", chunk, audio_tokens,
                return_full ? 1 : 0, p.max_abs, p.rel_l2, p.cosine);
    require(p.rel_l2 < 5e-3 && p.cosine > 0.9999, "avatar chunk parity mismatch");
    if (return_full) {
      for (int ch = 0; ch < fix.c_vid; ++ch)
        for (int pi = 0; pi < hw_hr; ++pi)
          require(got[(static_cast<std::size_t>(ch) * t_win) * hw_hr + pi] == ref_h[static_cast<std::size_t>(ch) * hw_hr + pi],
                  "avatar chunk0 frame 0 was modified");
    }
  }
}

void test_ring_streaming_and_validation() {
  check::ScratchDir tmp("vidu_refiner_ring");
  const RefinerFixture fix = build_fixture(false, 2, 2, 707);
  write_fixture(fix, tmp.dir);

  gpu::Stream stream = gpu::Stream::create();
  test_gpu::Rng rng{808};
  const int h_lr = 3, w_lr = 4, hw_hr = (2 * h_lr) * (2 * w_lr);
  const auto lr_h = test_gpu::rand_uniform_f32(rng, static_cast<std::size_t>(fix.c_vid) * 2 * h_lr * w_lr, 0.8);
  const auto ref_h = test_gpu::rand_uniform_f32(rng, static_cast<std::size_t>(fix.c_vid) * hw_hr, 0.8);
  const auto noise_h = test_gpu::rand_uniform_f32(rng, static_cast<std::size_t>(fix.c_vid) * hw_hr, 1.0);
  test_gpu::DeviceBuf<float> lr_d(lr_h), ref_d(ref_h), noise_d(noise_h);
  test_gpu::DeviceBuf<float> out_res(static_cast<std::size_t>(fix.c_vid) * hw_hr),
      out_ring(static_cast<std::size_t>(fix.c_vid) * hw_hr);

  v3::Refiner full = v3::Refiner::load(tmp.dir, 0, stream);
  require(full.resident_layers() == 2 && full.ring_slots() == 0, "expected 100% resident refiner");
  const std::size_t ws = full.scratch_bytes({2, h_lr, w_lr, 1, 0, v3::AttnBackend::flash});
  Arena scratch = make_arena(ws);
  v3::WindowInput in{};
  in.lr_window_f32 = lr_d.ptr; in.reference_hr_f32 = ref_d.ptr; in.noise_f32 = noise_d.ptr;
  in.t_window = 2; in.h_lr = h_lr; in.w_lr = w_lr; in.prefix_frames = 1; in.attn = v3::AttnBackend::flash;
  { nn::Ctx ctx = nn::Ctx::over(scratch.at(0), ws, stream); full.refine_window(ctx, in, out_res.ptr, stream); }
  const auto h_res = out_res.download(stream);
  full.free_vram(stream);

  v3::Refiner streamed = v3::Refiner::load(tmp.dir, std::size_t(1) << 20, stream);
  require(streamed.resident_layers() < streamed.config().layers && streamed.ring_slots() >= 1,
          "expected Ring streaming under tight VRAM budget");
  { nn::Ctx ctx = nn::Ctx::over(scratch.at(0), ws, stream); streamed.refine_window(ctx, in, out_ring.ptr, stream); }
  const auto h_ring = out_ring.download(stream);
  require(test_gpu::count_diff_bytes(h_res.data(), h_ring.data(), h_res.size() * sizeof(float)) == 0,
          "Ring streaming output diverged from full-resident output");

  check::ScratchDir bad_tmp("vidu_refiner_bad_layer1");
  RefinerFixture bad_fix = build_fixture(false, 1, 2, 709);
  bad_fix.blocks[1].x_fc1 = make_linear(rng, 2 * (bad_fix.ffn + 64), bad_fix.hidden, 0.04, false, true, 128);
  write_fixture(bad_fix, bad_tmp.dir);
  const std::string err = check::error_of([&] { (void)v3::Refiner::load(bad_tmp.dir, 0, stream); });
  require(!err.empty(), "Refiner::load must reject layer 1 mismatched projection shape upfront");

  for (bool is_avatar : {false, true}) {
    check::ScratchDir nj(is_avatar ? "vidu_refiner_nojson_avatar" : "vidu_refiner_nojson_editing");
    const RefinerFixture nfix = build_fixture(is_avatar, 1, 1, is_avatar ? 911 : 910);
    write_fixture(nfix, nj.dir);
    std::error_code ec;
    fs::remove(nj.dir / "config.json", ec);
    const fs::path st_path = nj.dir / "model.safetensors";
    const Safetensors st(st_path);
    const v3::BackboneConfig cfg_empty = v3::BackboneConfig::load(st);
    const v3::BackboneConfig cfg_dir = v3::BackboneConfig::load(st, st_path);
    require(cfg_empty.is_refiner() && cfg_empty.is_avatar() == is_avatar && cfg_empty.hidden == nfix.hidden &&
                cfg_empty.layers == nfix.layers && cfg_empty.upscaler_channels == nfix.c_up &&
                cfg_dir.dac_channels == (is_avatar ? nfix.c_dac : 0),
            "BackboneConfig::load without config.json mismatch");
    v3::Refiner ref = v3::Refiner::load(nj.dir, 0, stream);
    require(ref.loaded() && ref.config().is_refiner() && ref.config().is_avatar() == is_avatar,
            "Refiner::load without config.json failed");
    ref.free_vram(stream);
  }
}

void test_real_editing_refiner_smoke() {
  const fs::path ckpt_dir =
      test_synth::find_optional_model("VIDU_REFINER_EDITING_DIR", "vidu-s3/refiner/editing/quantized");
  if (ckpt_dir.empty() || !test_synth::all_index_shards_present(ckpt_dir)) {
    std::printf("  real editing refiner smoke skipped (checkpoint not present)\n");
    return;
  }

  gpu::Stream stream = gpu::Stream::create();
  v3::Refiner ref = v3::Refiner::load(ckpt_dir, 0, stream);
  require(ref.loaded() && ref.config().layers == 24 && ref.config().video_channels == 48, "unexpected real editing refiner config");

  const int t = 1, h_lr = 8, w_lr = 8;
  const std::size_t lr_n = static_cast<std::size_t>(ref.config().video_channels) * t * h_lr * w_lr;
  const std::size_t hr_n = static_cast<std::size_t>(ref.config().video_channels) * t * (2 * h_lr) * (2 * w_lr);
  test_gpu::Rng rng{909};
  test_gpu::DeviceBuf<float> lr_d(test_gpu::rand_uniform_f32(rng, lr_n, 0.5)), up_d(hr_n), out_d(hr_n);

  const std::size_t up_ws = ref.upscale_scratch_bytes(t, h_lr, w_lr);
  const std::size_t ref_ws = ref.scratch_bytes({t, h_lr, w_lr, 0, 0, v3::AttnBackend::auto_default});
  Arena scratch = make_arena(std::max(up_ws, ref_ws));
  { nn::Ctx ctx = nn::Ctx::over(scratch.at(0), up_ws, stream); ref.upscale(ctx, lr_d.ptr, t, h_lr, w_lr, up_d.ptr, stream); }
  v3::WindowInput in{};
  in.lr_window_f32 = lr_d.ptr; in.t_window = t; in.h_lr = h_lr; in.w_lr = w_lr; in.seed = 12345;
  { nn::Ctx ctx = nn::Ctx::over(scratch.at(0), ref_ws, stream); ref.refine_window(ctx, in, out_d.ptr, stream); }

  auto check_nonzero = [](const std::vector<float>& v, const char* label) {
    double l2 = 0.0;
    for (float x : v) {
      require(std::isfinite(x), std::string(label) + ": non-finite value");
      l2 += static_cast<double>(x) * x;
    }
    require(l2 > 0.0, std::string(label) + ": all-zero output");
    return std::sqrt(l2);
  };
  const double up_l2 = check_nonzero(up_d.download(stream), "real refiner upscaler");
  const double out_l2 = check_nonzero(out_d.download(stream), "real refiner refine_window");
  std::printf("  real editing refiner smoke ok: resident=%d/%d ring_slots=%d scratch_mb=%.1f up_l2=%.2f out_l2=%.2f\n",
              ref.resident_layers(), ref.config().layers, ref.ring_slots(),
              static_cast<double>(ref_ws) / 1048576.0, up_l2, out_l2);
}

}  // namespace

int main() {
  return test_gpu::run("vidu_refiner", [] {
    test_upscaler_fp64_parity();
    test_editing_refiner_parity();
    test_gpu::VramScope vram;
    test_avatar_refiner_parity();
    test_ring_streaming_and_validation();
    test_real_editing_refiner_smoke();
    vram.check_clean("vidu_refiner");
  });
}
