#include "models/h3/fast_video_vae_internal.h"

#include "core/safetensors.h"
#include "models/common/quantize.h"
#include "models/h3/kernels/fast_video_vae_kernels.h"
#include "models/h3/video_vae_config.h"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <system_error>

namespace tela::model::fastvae {
namespace {

using dwd::k_dim;

constexpr int k_qkv = k_dim * 3;
constexpr int k_ff = k_dim * 4;
constexpr const char* k_int8_names[4] = {"attn.to_qkv", "attn.to_out", "ff.w1", "ff.w2"};

[[noreturn]] void bad(const Safetensors& st, const std::string& what) {
  throw std::runtime_error("fast_video_vae: " + st.path().string() + ": " + what);
}

int count_indexed(const Safetensors& st, const std::string& head, const std::string& tail) {
  int n = 0;
  while (n < 64 && st.has(head + std::to_string(n) + tail)) ++n;
  return n;
}

const std::string* metadata(const Safetensors& st, const char* key) {
  const auto it = st.metadata().find(key);
  return it == st.metadata().end() ? nullptr : &it->second;
}

int parse_int(const Safetensors& st, const std::string& text, const char* key) {
  int value = 0;
  const char* end = text.data() + text.size();
  const auto [ptr, ec] = std::from_chars(text.data(), end, value);
  if (ec != std::errc{} || ptr != end) bad(st, std::string("metadata ") + key + " is not an integer: " + text);
  return value;
}

void expect_metadata(const Safetensors& st, const char* key, int actual) {
  const std::string* text = metadata(st, key);
  if (text && parse_int(st, *text, key) != actual)
    bad(st, std::string("metadata ") + key + "=" + *text + " but the tensors say " + std::to_string(actual));
}

std::size_t elements(std::initializer_list<std::int64_t> shape) {
  std::size_t n = 1;
  for (std::int64_t d : shape) n *= std::size_t(d);
  return n;
}

struct Placer {
  Bump& b;
  const Safetensors* st;

  bool fill() const noexcept { return st != nullptr && b.base != nullptr; }

  float* f32(const std::string& key, std::initializer_list<std::int64_t> shape) {
    const std::size_t n = elements(shape);
    float* p = b.alloc<float>(n);
    if (fill()) {
      expect_float(*st, key, shape);
      read_into(*st, key, p, n);
    }
    return p;
  }

  __nv_bfloat16* bf16(const std::string& key, std::initializer_list<std::int64_t> shape) {
    const std::size_t n = elements(shape);
    __nv_bfloat16* p = b.alloc<__nv_bfloat16>(n);
    if (fill()) {
      expect_float(*st, key, shape);
      read_into(*st, key, p, n);
    }
    return p;
  }

  static nn::Linear linear_of(const linear::Weight& w, linear::Format format) {
    nn::Linear lin{};
    lin.w = w;
    lin.format = format;
    lin.chunk_rows = 0;
    return lin;
  }

  nn::Linear linear(const std::string& prefix, int rows, int cols, bool int8 = false, bool has_bias = true) {
    linear::Weight w{};
    w.rows = rows;
    w.cols = cols;
    if (int8) {
      const std::size_t n = std::size_t(rows) * cols;
      std::int8_t* codes = b.alloc<std::int8_t>(n);
      float* scale = b.alloc<float>(std::size_t(rows));
      if (fill()) {
        const TensorView& v = expect_tensor(*st, prefix + ".weight", Dtype::i8, {rows, cols});
        std::memcpy(codes, v.data, n);
        const std::string key = prefix + ".weight_scale";
        if (st->at(key).shape.size() == 2) expect_float(*st, key, {rows, 1});
        else expect_float(*st, key, {rows});
        read_into(*st, key, scale, std::size_t(rows));
      }
      w.codes = codes;
      w.scale = scale;
    } else {
      w.codes = bf16(prefix + ".weight", {rows, cols});
    }
    if (has_bias) w.bias = bf16(prefix + ".bias", {rows});
    return linear_of(w, int8 ? linear::Format::int8 : linear::Format::bf16);
  }

  // Conv2d [co, ci, 3, 3] as a [rows_out, 9*ci] matrix; rows beyond co are zero.
  nn::Linear conv3x3(const std::string& prefix, int co, int ci, int rows_out) {
    const std::size_t cols = std::size_t(ci) * 9;
    __nv_bfloat16* dst = b.alloc<__nv_bfloat16>(std::size_t(rows_out) * cols);
    __nv_bfloat16* bias = b.alloc<__nv_bfloat16>(std::size_t(rows_out));
    if (fill()) {
      expect_float(*st, prefix + ".weight", {co, ci, 3, 3});
      expect_float(*st, prefix + ".bias", {co});
      std::vector<float> src(std::size_t(co) * cols), tmp(std::size_t(co) * cols), bias_f(static_cast<std::size_t>(co));
      read_into(*st, prefix + ".weight", src.data(), src.size());
      read_into(*st, prefix + ".bias", bias_f.data(), bias_f.size());
      permute_conv3x3(src.data(), co, ci, tmp.data());
      for (std::size_t i = 0; i < std::size_t(rows_out) * cols; ++i)
        dst[i] = __float2bfloat16_rn(i < tmp.size() ? tmp[i] : 0.f);
      for (int i = 0; i < rows_out; ++i) bias[i] = __float2bfloat16_rn(i < co ? bias_f[std::size_t(i)] : 0.f);
    }
    linear::Weight w{};
    w.rows = rows_out;
    w.cols = int(cols);
    w.codes = dst;
    w.bias = bias;
    return linear_of(w, linear::Format::bf16);
  }

  // Conv2d [co, ci, 1, 1] as a plain matrix.
  nn::Linear conv1x1(const std::string& prefix, int co, int ci) {
    __nv_bfloat16* dst = bf16(prefix + ".weight", {co, ci, 1, 1});
    __nv_bfloat16* bias = bf16(prefix + ".bias", {co});
    linear::Weight w{};
    w.rows = co;
    w.cols = ci;
    w.codes = dst;
    w.bias = bias;
    return linear_of(w, linear::Format::bf16);
  }

  RgbProj rgb_proj(const std::string& prefix, int channels) {
    RgbProj p;
    p.w = f32(prefix + ".weight", {channels, 3, 1, 1});
    p.b = f32(prefix + ".bias", {channels});
    return p;
  }

  GroupNormW group_norm(const std::string& prefix, int channels) {
    GroupNormW g;
    g.w = f32(prefix + ".weight", {channels});
    g.b = f32(prefix + ".bias", {channels});
    return g;
  }

  DenseBlock dense(const std::string& prefix, int c) {
    DenseBlock d;
    d.conv = conv3x3(prefix + "conv", c, c, c);
    d.mix = conv1x1(prefix + "tconv.mix", c, 3 * c);
    d.norm = group_norm(prefix + "norm", c);
    return d;
  }

  DwBlock depthwise(const std::string& prefix) {
    DwBlock d;
    float* dw = b.alloc<float>(std::size_t(9) * k_f_c);
    if (fill()) {
      const std::string key = prefix + "dw.weight";
      expect_float(*st, key, {k_f_c, 1, 3, 3});
      std::vector<float> src(std::size_t(9) * k_f_c);
      read_into(*st, key, src.data(), src.size());
      for (int c = 0; c < k_f_c; ++c)
        for (int tap = 0; tap < 9; ++tap) dw[tap * k_f_c + c] = src[std::size_t(c) * 9 + tap];
    }
    d.dw_w = dw;
    d.dw_b = f32(prefix + "dw.bias", {k_f_c});
    d.tdw_w = f32(prefix + "tdw.w", {3, k_f_c, 1, 1});
    d.pw1 = conv1x1(prefix + "pw1", 2 * k_f_c, k_f_c);
    d.pw2 = conv1x1(prefix + "pw2", k_f_c, 2 * k_f_c);
    return d;
  }

  void constants(const std::string& key, float* dst, const float* fallback) {
    if (!fill()) return;
    if (st->has(key)) read_into(*st, key, dst, std::size_t(k_latent_c));
    else std::copy_n(fallback, k_latent_c, dst);
  }
};

}

bool Config::any_int8() const noexcept {
  for (const auto& block : int8)
    for (bool q : block)
      if (q) return true;
  return false;
}

Config probe_config(const Safetensors& st) {
  Config cfg;
  if (!st.has("x_embedder.weight") || !st.has("proj_out.weight") || !st.has("register_tokens") ||
      !st.has("post_quant_conv.weight"))
    bad(st, "not a fast video decoder checkpoint (needs post_quant_conv, x_embedder, register_tokens, proj_out)");
  if (const std::string* arch = metadata(st, "tela.arch"); arch && *arch != "h3_perceiver_fast_vae")
    bad(st, "unknown tela.arch " + *arch);

  cfg.layers = count_indexed(st, "blocks.", ".norm1.weight");
  if (cfg.layers == 0) bad(st, "no blocks.*.norm1.weight");
  expect_metadata(st, "tela.num_layers", cfg.layers);
  cfg.int8.resize(std::size_t(cfg.layers));
  const int cols[4] = {k_dim, k_dim, k_dim, k_ff};
  for (int i = 0; i < cfg.layers; ++i) {
    for (int k = 0; k < 4; ++k) {
      const std::string prefix = "blocks." + std::to_string(i) + "." + k_int8_names[k];
      if (!st.has(prefix + ".weight")) bad(st, "missing " + prefix + ".weight");
      if (st.at(prefix + ".weight").dtype != Dtype::i8) continue;
      quant::verify_convrot_256(st, prefix, cols[k]);
      cfg.int8[std::size_t(i)][std::size_t(k)] = true;
    }
  }

  cfg.use_anchor = st.has("anchor.query");
  cfg.use_detail = st.has("detail.detail_in.weight");
  expect_metadata(st, "tela.use_anchor", cfg.use_anchor ? 1 : 0);
  expect_metadata(st, "tela.use_detail", cfg.use_detail ? 1 : 0);

  cfg.tap_at = cfg.layers / 2;
  if (const std::string* tap = metadata(st, "tela.tap_at")) cfg.tap_at = parse_int(st, *tap, "tela.tap_at");
  if (cfg.tap_at < 0 || cfg.tap_at > cfg.layers) bad(st, "tela.tap_at out of range");

  if (cfg.use_detail) {
    // Dilations do not show in any tensor shape, so the metadata is the only source for them.
    const std::string* dil = metadata(st, "tela.q_dil");
    if (!dil) bad(st, "detail head without tela.q_dil metadata");
    for (std::size_t from = 0; from <= dil->size();) {
      std::size_t to = dil->find(',', from);
      if (to == std::string::npos) to = dil->size();
      const int d = parse_int(st, dil->substr(from, to - from), "tela.q_dil");
      if (d < 1 || d > 64) bad(st, "tela.q_dil entry out of range: " + *dil);
      cfg.q_dil.push_back(d);
      from = to + 1;
    }
    const int q_blocks = count_indexed(st, "detail.q_blocks.", ".conv.weight");
    if (q_blocks != int(cfg.q_dil.size())) bad(st, "tela.q_dil does not match the number of detail.q_blocks");
    cfg.f_depth = count_indexed(st, "detail.f_blocks.", ".tdw.w");
    expect_metadata(st, "tela.f_depth", cfg.f_depth);
  }
  return cfg;
}

void place_weights(Weights& w, Bump& b, const Config& cfg, const Safetensors* st) {
  Placer p{b, st};

  float* mean = b.alloc<float>(std::size_t(k_latent_c));
  float* stdv = b.alloc<float>(std::size_t(k_latent_c));
  p.constants("latents_mean", mean, vae::k_default_latents_mean.data());
  p.constants("latents_std", stdv, vae::k_default_latents_std.data());
  w.mean = mean;
  w.stdv = stdv;

  float* pq_w = b.alloc<float>(std::size_t(k_latent_c) * k_latent_c);
  if (p.fill()) {
    const std::string key = "post_quant_conv.weight";
    if (st->at(key).shape.size() == 5) expect_float(*st, key, {k_latent_c, k_latent_c, 1, 1, 1});
    else expect_float(*st, key, {k_latent_c, k_latent_c});
    read_into(*st, key, pq_w, std::size_t(k_latent_c) * k_latent_c);
  }
  w.pq_w = pq_w;
  w.pq_b = p.f32("post_quant_conv.bias", {k_latent_c});
  w.x_embedder = p.linear("x_embedder", k_dim, k_latent_c);

  __nv_bfloat16* reg = b.alloc<__nv_bfloat16>(std::size_t(dwd::k_reg_tokens) * k_dim);
  if (p.fill()) {
    const std::string key = "register_tokens";
    if (st->at(key).shape.size() == 3) expect_float(*st, key, {1, dwd::k_reg_tokens, k_dim});
    else expect_float(*st, key, {dwd::k_reg_tokens, k_dim});
    read_into(*st, key, reg, std::size_t(dwd::k_reg_tokens) * k_dim);
  }
  w.reg_tokens = reg;

  w.norm_out = {};
  w.norm_out.weight = p.f32("norm_out.weight", {k_dim});
  w.norm_out.bias = p.f32("norm_out.bias", {k_dim});
  w.norm_out.eps = k_eps;
  w.proj_out = p.linear("proj_out", k_proj_patch, k_dim);

  w.blocks.assign(std::size_t(cfg.layers), Block{});
  for (int i = 0; i < cfg.layers; ++i) {
    const std::string pre = "blocks." + std::to_string(i) + ".";
    const auto& q = cfg.int8[std::size_t(i)];
    Block& blk = w.blocks[std::size_t(i)];
    blk.norm1.weight = p.f32(pre + "norm1.weight", {k_dim});
    blk.norm1.eps = k_eps;
    blk.norm2.weight = p.f32(pre + "norm2.weight", {k_dim});
    blk.norm2.eps = k_eps;
    blk.scale1 = p.f32(pre + "scale1", {k_dim});
    blk.scale2 = p.f32(pre + "scale2", {k_dim});
    blk.qkv = p.linear(pre + "attn.to_qkv", k_qkv, k_dim, q[0]);
    blk.out = p.linear(pre + "attn.to_out", k_dim, k_dim, q[1]);
    blk.qkv.chunk_rows = 4096;
    blk.out.chunk_rows = 4096;
    blk.ff = {};
    blk.ff.fc1 = p.linear(pre + "ff.w1", 2 * k_ff, k_dim, q[2]);
    blk.ff.fc2 = p.linear(pre + "ff.w2", k_dim, k_ff, q[3]);
    blk.ff.act = nn::Activation::swiglu;
  }

  if (cfg.use_anchor) {
    w.k_proj = p.linear("anchor.k_proj", k_anchor_heads * k_anchor_head_dim, k_dim, false, false);
    w.query = p.f32("anchor.query", {k_anchor_heads, k_anchor_head_dim});
    w.anchor_proj = p.linear("anchor.proj", k_anchor_c, 3 * k_dim);
    for (int i = 0; i < k_anchor_convs; ++i) {
      const std::string n = std::to_string(i);
      w.anchor_conv[std::size_t(i)] = p.conv3x3("anchor.convs." + n, k_anchor_c, k_anchor_c, k_anchor_c);
      w.anchor_norm[std::size_t(i)] = p.group_norm("anchor.norms." + n, k_anchor_c);
    }
    for (int i = 0; i < 2; ++i) {
      const std::string n = std::to_string(i);
      w.tap_gate[std::size_t(i)] = p.linear("tap_gate." + n, k_anchor_c, k_dim + k_anchor_c);
      w.tap_up[std::size_t(i)] = p.linear("tap_up." + n, k_dim, k_anchor_c);
    }
  }

  if (cfg.use_detail) {
    w.detail_in = p.linear("detail.detail_in", k_detail_patch, k_dim);
    w.rgb_q = p.rgb_proj("detail.rgb_q_proj", k_q_c);
    w.rgb_h = p.rgb_proj("detail.rgb_h_proj", k_h_c);
    w.rgb_f = p.rgb_proj("detail.rgb_f_proj", k_f_c);
    w.q_blocks.clear();
    for (std::size_t i = 0; i < cfg.q_dil.size(); ++i)
      w.q_blocks.push_back(p.dense("detail.q_blocks." + std::to_string(i) + ".", k_q_c));
    w.up_h = p.conv1x1("detail.up_h", 4 * k_h_c, k_q_c);
    w.h_blocks.clear();
    for (int i = 0; i < k_h_blocks; ++i)
      w.h_blocks.push_back(p.dense("detail.h_blocks." + std::to_string(i) + ".", k_h_c));
    w.up_f = p.conv1x1("detail.up_f", 4 * k_f_c, k_h_c);
    w.f_blocks.clear();
    for (int i = 0; i < cfg.f_depth; ++i)
      w.f_blocks.push_back(p.depthwise("detail.f_blocks." + std::to_string(i) + "."));
    w.out_conv = p.conv3x3("detail.out_conv", 3, k_f_c, k_delta_c);
  }
}

}
