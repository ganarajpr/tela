#include "models/kandinsky_sr/flux_vae.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/math.h"
#include "core/parse.h"
#include "core/pinned_uploader.h"
#include "kernels/conv/conv3d_bf16.h"
#include "kernels/linear/blas.h"
#include "models/kandinsky_sr/config.h"
#include "models/kandinsky_sr/kernels/flux_vae_ops.h"
#include "models/kandinsky_sr/kernels/ops.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace h3::models::kandinsky_sr {
namespace {

constexpr int k_gn_groups = 32;
constexpr float k_gn_eps = 1e-6f;
constexpr int k_mid_channels = 512;
constexpr int k_mid_q_chunk = 512;
constexpr std::size_t k_blas_ws_bytes = std::size_t(8) << 20;

constexpr int k_enc_ch[4] = {128, 256, 512, 512};
constexpr int k_dec_ch[4] = {512, 512, 256, 128};

std::string detect_vae_prefix(const Safetensors& st) {
  static constexpr std::string_view k_pfxs[] = {"", "first_stage_model."};
  for (std::string_view p : k_pfxs) {
    if (st.has(std::string(p) + "encoder.conv_in.weight") && st.has(std::string(p) + "decoder.conv_in.weight"))
      return std::string(p);
  }
  return {};
}

bool is_bfl_layout(const Safetensors& st, const std::string& pfx) {
  return st.has(pfx + "encoder.down.0.block.0.conv1.weight");
}

void run_bf16_gemm_f32(const __nv_bfloat16* w, const __nv_bfloat16* x, float* y, int m, int n, int k, bool trans_w,
                       nn::Workspace ws, cudaStream_t stream) {
  linear::dense_gemm({.w = w,
                      .x = x,
                      .y = y,
                      .m = m,
                      .n = n,
                      .k = k,
                      .ab_type = CUDA_R_16BF,
                      .cd_type = CUDA_R_32F,
                      .compute = CUBLAS_COMPUTE_32F,
                      .workspace = ws.data,
                      .workspace_bytes = ws.bytes,
                      .trans_w = trans_w,
                      .trans_x = false},
                     stream);
}

void transpose_oihw_to_ohwi(const std::vector<__nv_bfloat16>& src, __nv_bfloat16* dst, int c_out, int c_in, int kh,
                            int kw) {
  for (int co = 0; co < c_out; ++co) {
    for (int y = 0; y < kh; ++y) {
      for (int x = 0; x < kw; ++x) {
        for (int ci = 0; ci < c_in; ++ci) {
          const std::size_t s = ((std::size_t(co) * c_in + ci) * kh + y) * kw + x;
          const std::size_t d = ((std::size_t(co) * kh + y) * kw + x) * c_in + ci;
          dst[d] = src[s];
        }
      }
    }
  }
}

struct WeightSpec {
  std::string key;
  int c_out = 0;
  int c_in = 0;
  int k = 1;
  int slice_out = 0;
  bool is_f32 = false;
  std::size_t byte_off = 0;
  std::size_t bytes = 0;
};

struct LoadPlan {
  std::vector<WeightSpec> items;
  std::size_t total_bytes = 0;

  std::size_t add_f32(std::string key, int count, int slice_out = 0) {
    const int n = slice_out > 0 ? slice_out : count;
    const std::size_t off = round_up(total_bytes, std::size_t(256));
    const std::size_t bytes = std::size_t(n) * sizeof(float);
    items.push_back({std::move(key), count, 1, 1, slice_out, true, off, bytes});
    total_bytes = off + bytes;
    return off;
  }

  std::size_t add_bf16_conv(std::string key, int c_out, int c_in, int k, int slice_out = 0) {
    const int eff_out = slice_out > 0 ? slice_out : c_out;
    const std::size_t off = round_up(total_bytes, std::size_t(256));
    const std::size_t bytes = std::size_t(eff_out) * k * k * c_in * sizeof(__nv_bfloat16);
    items.push_back({std::move(key), c_out, c_in, k, slice_out, false, off, bytes});
    total_bytes = off + bytes;
    return off;
  }
};

}

FluxVae::~FluxVae() noexcept {
  if (device_ >= 0) {
    gpu::NothrowDeviceGuard dg(device_);
    weights_.release();
  }
}

void FluxVae::release_vram(cudaStream_t stream) noexcept {
  if (device_ < 0) return;
  gpu::NothrowDeviceGuard dg(device_);
  if (stream) gpu::drain_teardown(stream);
  weights_.release();
}

void FluxVae::validate_checkpoint(const Safetensors& st) {
  const std::string pfx = detect_vae_prefix(st);
  if (pfx.empty() && !st.has("encoder.conv_in.weight")) {
    throw parse::ValidationError(st.path().string() +
                                 ": not a FLUX.1 2D AutoencoderKL checkpoint (missing encoder.conv_in.weight)");
  }
  const TensorView& ein = st.at(pfx + "encoder.conv_in.weight");
  const TensorView& din = st.at(pfx + "decoder.conv_in.weight");
  const TensorView& eout = st.at(pfx + "encoder.conv_out.weight");
  const TensorView& dout = st.at(pfx + "decoder.conv_out.weight");
  if (ein.shape != std::vector<std::int64_t>{128, 3, 3, 3})
    throw parse::ValidationError(st.path().string() + ": expected FLUX VAE encoder.conv_in [128,3,3,3], got " +
                                 format_shape(ein.shape));
  if (din.shape != std::vector<std::int64_t>{512, 16, 3, 3})
    throw parse::ValidationError(st.path().string() + ": expected FLUX VAE decoder.conv_in [512,16,3,3], got " +
                                 format_shape(din.shape));
  if (eout.shape != std::vector<std::int64_t>{32, 512, 3, 3})
    throw parse::ValidationError(st.path().string() + ": expected FLUX VAE encoder.conv_out [32,512,3,3], got " +
                                 format_shape(eout.shape));
  if (dout.shape != std::vector<std::int64_t>{3, 128, 3, 3})
    throw parse::ValidationError(st.path().string() + ": expected FLUX VAE decoder.conv_out [3,128,3,3], got " +
                                 format_shape(dout.shape));
}

std::unique_ptr<FluxVae> FluxVae::load(const std::filesystem::path& path, int device, cudaStream_t stream) {
  const Safetensors st(path);
  validate_checkpoint(st);

  const std::string pfx = detect_vae_prefix(st);
  const bool bfl = is_bfl_layout(st, pfx);
  auto vae = std::make_unique<FluxVae>();
  vae->device_ = device;

  LoadPlan plan;
  struct NormRef {
    NormW* dst;
    std::size_t w_off;
    std::size_t b_off;
  };
  struct ConvRef {
    ConvW* dst;
    std::size_t w_off;
    std::size_t b_off;
    int c_in;
    int c_out;
    int k;
  };
  std::vector<NormRef> norm_refs;
  std::vector<ConvRef> conv_refs;

  auto reg_norm = [&](NormW& dst, const std::string& base, int ch) {
    const std::size_t wo = plan.add_f32(pfx + base + ".weight", ch);
    const std::size_t bo = plan.add_f32(pfx + base + ".bias", ch);
    norm_refs.push_back({&dst, wo, bo});
  };
  auto reg_conv = [&](ConvW& dst, const std::string& base, int c_out, int c_in, int k, int slice_out = 0) {
    const std::size_t wo = plan.add_bf16_conv(pfx + base + ".weight", c_out, c_in, k, slice_out);
    const std::size_t bo = plan.add_f32(pfx + base + ".bias", c_out, slice_out);
    conv_refs.push_back({&dst, wo, bo, c_in, slice_out > 0 ? slice_out : c_out, k});
  };
  auto reg_res = [&](ResBlock& dst, const std::string& base, int c_in, int c_out) {
    reg_norm(dst.norm1, base + ".norm1", c_in);
    reg_conv(dst.conv1, base + ".conv1", c_out, c_in, 3);
    reg_norm(dst.norm2, base + ".norm2", c_out);
    reg_conv(dst.conv2, base + ".conv2", c_out, c_out, 3);
    dst.has_shortcut = (c_in != c_out);
    if (dst.has_shortcut) {
      const std::string sc = bfl ? (base + ".nin_shortcut") : (base + ".conv_shortcut");
      reg_conv(dst.shortcut, sc, c_out, c_in, 1);
    }
  };
  auto reg_attn = [&](MidAttn& dst, const std::string& base) {
    reg_norm(dst.norm, base + (bfl ? ".norm" : ".group_norm"), k_mid_channels);
    reg_conv(dst.q, base + (bfl ? ".q" : ".to_q"), k_mid_channels, k_mid_channels, 1);
    reg_conv(dst.k, base + (bfl ? ".k" : ".to_k"), k_mid_channels, k_mid_channels, 1);
    reg_conv(dst.v, base + (bfl ? ".v" : ".to_v"), k_mid_channels, k_mid_channels, 1);
    reg_conv(dst.proj_out, base + (bfl ? ".proj_out" : ".to_out.0"), k_mid_channels, k_mid_channels, 1);
  };

  reg_conv(vae->enc_conv_in_, "encoder.conv_in", 128, 3, 3);
  int c_cur = 128;
  for (int b = 0; b < 4; ++b) {
    const int c_next = k_enc_ch[b];
    for (int r = 0; r < 2; ++r) {
      const std::string base = bfl ? ("encoder.down." + std::to_string(b) + ".block." + std::to_string(r))
                                   : ("encoder.down_blocks." + std::to_string(b) + ".resnets." + std::to_string(r));
      reg_res(vae->enc_down_[b][r], base, c_cur, c_next);
      c_cur = c_next;
    }
    if (b < 3) {
      const std::string ds = bfl ? ("encoder.down." + std::to_string(b) + ".downsample.conv")
                                 : ("encoder.down_blocks." + std::to_string(b) + ".downsamplers.0.conv");
      reg_conv(vae->enc_downsample_[b], ds, c_cur, c_cur, 3);
    }
  }
  reg_res(vae->enc_mid_res_[0], bfl ? "encoder.mid.block_1" : "encoder.mid_block.resnets.0", 512, 512);
  reg_attn(vae->enc_mid_attn_, bfl ? "encoder.mid.attn_1" : "encoder.mid_block.attentions.0");
  reg_res(vae->enc_mid_res_[1], bfl ? "encoder.mid.block_2" : "encoder.mid_block.resnets.1", 512, 512);
  reg_norm(vae->enc_norm_out_, bfl ? "encoder.norm_out" : "encoder.conv_norm_out", 512);
  reg_conv(vae->enc_conv_out_, "encoder.conv_out", 32, 512, 3, 16);

  reg_conv(vae->dec_conv_in_, "decoder.conv_in", 512, 16, 3);
  reg_res(vae->dec_mid_res_[0], bfl ? "decoder.mid.block_1" : "decoder.mid_block.resnets.0", 512, 512);
  reg_attn(vae->dec_mid_attn_, bfl ? "decoder.mid.attn_1" : "decoder.mid_block.attentions.0");
  reg_res(vae->dec_mid_res_[1], bfl ? "decoder.mid.block_2" : "decoder.mid_block.resnets.1", 512, 512);
  c_cur = 512;
  for (int b = 0; b < 4; ++b) {
    const int c_next = k_dec_ch[b];
    const int bfl_b = 3 - b;
    for (int r = 0; r < 3; ++r) {
      const std::string base = bfl ? ("decoder.up." + std::to_string(bfl_b) + ".block." + std::to_string(r))
                                   : ("decoder.up_blocks." + std::to_string(b) + ".resnets." + std::to_string(r));
      reg_res(vae->dec_up_[b][r], base, c_cur, c_next);
      c_cur = c_next;
    }
    if (b < 3) {
      const std::string us = bfl ? ("decoder.up." + std::to_string(bfl_b) + ".upsample.conv")
                                 : ("decoder.up_blocks." + std::to_string(b) + ".upsamplers.0.conv");
      reg_conv(vae->dec_upsample_[b], us, c_cur, c_cur, 3);
    }
  }
  reg_norm(vae->dec_norm_out_, bfl ? "decoder.norm_out" : "decoder.conv_norm_out", 128);
  reg_conv(vae->dec_conv_out_, "decoder.conv_out", 3, 128, 3);

  std::vector<std::byte> packed(round_up(plan.total_bytes, std::size_t(256)), std::byte{0});
  for (const WeightSpec& item : plan.items) {
    if (!st.has(item.key))
      throw parse::ValidationError(path.string() + ": missing FLUX VAE tensor '" + item.key + "'");
    if (item.is_f32) {
      const int eff_out = item.slice_out > 0 ? item.slice_out : item.c_out;
      std::vector<float> full(static_cast<std::size_t>(item.c_out));
      read_into(st, item.key, full.data(), full.size());
      std::memcpy(packed.data() + item.byte_off, full.data(), std::size_t(eff_out) * sizeof(float));
    } else {
      const std::size_t full_elems = std::size_t(item.c_out) * item.c_in * item.k * item.k;
      std::vector<__nv_bfloat16> full(full_elems);
      read_into(st, item.key, full.data(), full_elems);
      const int eff_out = item.slice_out > 0 ? item.slice_out : item.c_out;
      auto* dst = reinterpret_cast<__nv_bfloat16*>(packed.data() + item.byte_off);
      if (item.k == 1) {
        std::memcpy(dst, full.data(), std::size_t(eff_out) * item.c_in * sizeof(__nv_bfloat16));
      } else {
        transpose_oihw_to_ohwi(full, dst, eff_out, item.c_in, item.k, item.k);
      }
    }
  }

  gpu::DeviceGuard dg(device);
  vae->weights_.resize(packed.size());
  PinnedUploader uploader("flux_vae_upload", std::min<std::size_t>(packed.size(), std::size_t(32) << 20));
  uploader.upload(vae->weights_.at(0), packed.data(), packed.size(), stream);
  gpu::sync_setup(stream);

  std::byte* base_ptr = vae->weights_.at(0);
  for (const NormRef& nr : norm_refs) {
    nr.dst->w = reinterpret_cast<const float*>(base_ptr + nr.w_off);
    nr.dst->b = reinterpret_cast<const float*>(base_ptr + nr.b_off);
  }
  for (const ConvRef& cr : conv_refs) {
    cr.dst->w = reinterpret_cast<const __nv_bfloat16*>(base_ptr + cr.w_off);
    cr.dst->b = reinterpret_cast<const float*>(base_ptr + cr.b_off);
    cr.dst->c_in = cr.c_in;
    cr.dst->c_out = cr.c_out;
    cr.dst->k = cr.k;
  }
  return vae;
}

void FluxVae::run_conv(nn::Ctx& ctx, const ConvW& w, const __nv_bfloat16* x, int h_in, int w_in, int stride,
                       int pad_top, int pad_left, bool nearest_up_2x, const __nv_bfloat16* residual,
                       __nv_bfloat16* out) const {
  auto sc = ctx.scope();
  const int h_out = nearest_up_2x ? (h_in * 2) : (stride == 1 ? h_in : (h_in / stride));
  const int w_out = nearest_up_2x ? (w_in * 2) : (stride == 1 ? w_in : (w_in / stride));

  if (w.k == 1) {
    const int rows = h_out * w_out;
    auto y_f32 = ctx.alloc<float>(rows, w.c_out);
    auto ws = ctx.alloc_ws(k_blas_ws_bytes);
    if (ctx.is_measuring()) return;
    run_bf16_gemm_f32(w.w, x, y_f32.data, rows, w.c_out, w.c_in, true, ws, ctx.stream);
    flux_ops::f32_bias_res_to_bf16(y_f32.data, w.b, residual, out, rows, w.c_out, ctx.stream);
    return;
  }

  if (conv::supports_bf16_3d(w.c_in, w.c_out)) {
    if (ctx.is_measuring()) return;
    conv::conv3d_bf16({.x = x,
                       .weight = w.w,
                       .bias = w.b,
                       .residual = residual,
                       .out = out,
                       .frames = 1,
                       .h_in = h_in,
                       .w_in = w_in,
                       .h_out = h_out,
                       .w_out = w_out,
                       .c_in = w.c_in,
                       .c_out = w.c_out,
                       .kt = 1,
                       .stride = stride,
                       .pad_top = pad_top,
                       .pad_left = pad_left,
                       .nearest_up_2x = nearest_up_2x},
                      ctx.stream);
    return;
  }

  const int rows = h_out * w_out;
  const int k_dim = 9 * w.c_in;
  auto col = ctx.alloc<__nv_bfloat16>(rows, k_dim);
  auto y_f32 = ctx.alloc<float>(rows, w.c_out);
  auto ws = ctx.alloc_ws(k_blas_ws_bytes);
  if (ctx.is_measuring()) return;
  conv::im2col_2d(x, col.data, h_in, w_in, w.c_in, stride, pad_top, pad_left, h_out, w_out, ctx.stream);
  run_bf16_gemm_f32(w.w, col.data, y_f32.data, rows, w.c_out, k_dim, true, ws, ctx.stream);
  flux_ops::f32_bias_res_to_bf16(y_f32.data, w.b, residual, out, rows, w.c_out, ctx.stream);
}

void FluxVae::run_resnet(nn::Ctx& ctx, const ResBlock& b, const __nv_bfloat16* x, int h, int w,
                         __nv_bfloat16* out) const {
  auto sc = ctx.scope();
  const int hw = h * w;
  const int max_c = std::max(b.conv1.c_in, b.conv1.c_out);
  auto h1 = ctx.alloc<__nv_bfloat16>(hw, max_c);
  auto h2 = ctx.alloc<__nv_bfloat16>(hw, b.conv1.c_out);
  auto gn_ws = ctx.alloc_ws(flux_ops::group_norm_scratch_bytes(hw, k_gn_groups));
  if (!ctx.is_measuring())
    flux_ops::group_norm_bf16(x, b.norm1.w, b.norm1.b, h1.data, gn_ws.data, hw, b.conv1.c_in, k_gn_groups, k_gn_eps,
                              true, ctx.stream);
  run_conv(ctx, b.conv1, h1.data, h, w, 1, 1, 1, false, nullptr, h2.data);
  if (!ctx.is_measuring())
    flux_ops::group_norm_bf16(h2.data, b.norm2.w, b.norm2.b, h1.data, gn_ws.data, hw, b.conv2.c_in, k_gn_groups,
                              k_gn_eps, true, ctx.stream);

  const __nv_bfloat16* res = x;
  if (b.has_shortcut) {
    run_conv(ctx, b.shortcut, x, h, w, 1, 0, 0, false, nullptr, h2.data);
    res = h2.data;
  }
  run_conv(ctx, b.conv2, h1.data, h, w, 1, 1, 1, false, res, out);
}

void FluxVae::run_mid_attn(nn::Ctx& ctx, const MidAttn& a, const __nv_bfloat16* x, int h, int w,
                           __nv_bfloat16* out) const {
  auto sc = ctx.scope();
  const int hw = h * w;
  auto xn = ctx.alloc<__nv_bfloat16>(hw, k_mid_channels);
  auto gn_ws = ctx.alloc_ws(flux_ops::group_norm_scratch_bytes(hw, k_gn_groups));
  if (!ctx.is_measuring())
    flux_ops::group_norm_bf16(x, a.norm.w, a.norm.b, xn.data, gn_ws.data, hw, k_mid_channels, k_gn_groups, k_gn_eps,
                              false, ctx.stream);

  auto q = ctx.alloc<__nv_bfloat16>(hw, k_mid_channels);
  auto k = ctx.alloc<__nv_bfloat16>(hw, k_mid_channels);
  auto v = ctx.alloc<__nv_bfloat16>(hw, k_mid_channels);
  run_conv(ctx, a.q, xn.data, h, w, 1, 0, 0, false, nullptr, q.data);
  run_conv(ctx, a.k, xn.data, h, w, 1, 0, 0, false, nullptr, k.data);
  run_conv(ctx, a.v, xn.data, h, w, 1, 0, 0, false, nullptr, v.data);

  auto attn_out = ctx.alloc<__nv_bfloat16>(hw, k_mid_channels);
  const int chunk = std::min(k_mid_q_chunk, hw);
  {
    auto chunk_sc = ctx.scope();
    auto scores = ctx.alloc<float>(chunk, hw);
    auto probs = ctx.alloc<__nv_bfloat16>(chunk, hw);
    auto pv_f32 = ctx.alloc<float>(chunk, k_mid_channels);
    auto ws = ctx.alloc_ws(k_blas_ws_bytes);
    if (!ctx.is_measuring()) {
      const float scale = 1.0f / std::sqrt(float(k_mid_channels));
      for (int q0 = 0; q0 < hw; q0 += chunk) {
        const int qn = std::min(chunk, hw - q0);
        run_bf16_gemm_f32(k.data, q.data + std::size_t(q0) * k_mid_channels, scores.data, qn, hw, k_mid_channels, true,
                          ws, ctx.stream);
        flux_ops::softmax_scaled_rows_to_bf16(scores.data, probs.data, qn, hw, scale, ctx.stream);
        run_bf16_gemm_f32(v.data, probs.data, pv_f32.data, qn, k_mid_channels, hw, false, ws, ctx.stream);
        ops::affine_f32_to_bf16(pv_f32.data, attn_out.data + std::size_t(q0) * k_mid_channels, 1.0f, 0.0f,
                                std::size_t(qn) * k_mid_channels, ctx.stream);
      }
    }
  }
  run_conv(ctx, a.proj_out, attn_out.data, h, w, 1, 0, 0, false, x, out);
}

std::size_t FluxVae::measure_encode(int h, int w) const {
  nn::Ctx m = nn::Ctx::measure();
  encode(m, nullptr, h, w, nullptr);
  return m.total_bytes();
}

std::size_t FluxVae::measure_decode(int lat_h, int lat_w) const {
  nn::Ctx m = nn::Ctx::measure();
  decode_scaled(m, nullptr, lat_h, lat_w, nullptr);
  return m.total_bytes();
}

void FluxVae::encode(nn::Ctx& ctx, const float* rgb_unit_hwc, int h, int w, float* scaled_latent_hwc) const {
  H3_CHECK(h > 0 && w > 0 && (h % 8) == 0 && (w % 8) == 0, "FluxVae::encode: h and w must be positive multiples of 8");
  if (!ctx.is_measuring()) H3_CHECK(rgb_unit_hwc && scaled_latent_hwc, "FluxVae::encode: null buffer");
  gpu::DeviceGuard dg(device_);
  auto sc = ctx.scope();

  auto ping_a = ctx.alloc<__nv_bfloat16>(h * w, 128);
  auto ping_b = ctx.alloc<__nv_bfloat16>(h * w, 128);
  __nv_bfloat16* cur = ping_a.data;
  __nv_bfloat16* alt = ping_b.data;

  {
    auto in_sc = ctx.scope();
    auto x_in = ctx.alloc<__nv_bfloat16>(h * w, 3);
    if (!ctx.is_measuring())
      ops::affine_f32_to_bf16(rgb_unit_hwc, x_in.data, 2.0f, -1.0f, std::size_t(h) * w * 3, ctx.stream);
    run_conv(ctx, enc_conv_in_, x_in.data, h, w, 1, 1, 1, false, nullptr, cur);
  }

  int ch = h;
  int cw = w;
  for (int b = 0; b < 4; ++b) {
    for (int r = 0; r < 2; ++r) {
      run_resnet(ctx, enc_down_[b][r], cur, ch, cw, alt);
      std::swap(cur, alt);
    }
    if (b < 3) {
      run_conv(ctx, enc_downsample_[b], cur, ch, cw, 2, 0, 0, false, nullptr, alt);
      std::swap(cur, alt);
      ch /= 2;
      cw /= 2;
    }
  }

  run_resnet(ctx, enc_mid_res_[0], cur, ch, cw, alt);
  std::swap(cur, alt);
  run_mid_attn(ctx, enc_mid_attn_, cur, ch, cw, alt);
  std::swap(cur, alt);
  run_resnet(ctx, enc_mid_res_[1], cur, ch, cw, alt);
  std::swap(cur, alt);

  auto gn_ws = ctx.alloc_ws(flux_ops::group_norm_scratch_bytes(ch * cw, k_gn_groups));
  if (!ctx.is_measuring())
    flux_ops::group_norm_bf16(cur, enc_norm_out_.w, enc_norm_out_.b, alt, gn_ws.data, ch * cw, 512, k_gn_groups,
                              k_gn_eps, true, ctx.stream);
  std::swap(cur, alt);
  run_conv(ctx, enc_conv_out_, cur, ch, cw, 1, 1, 1, false, nullptr, alt);
  if (!ctx.is_measuring())
    flux_ops::scale_bf16_to_f32(alt, scaled_latent_hwc, k_flux_vae_scaling_factor, std::size_t(ch) * cw * 16,
                                ctx.stream);
}

void FluxVae::decode(nn::Ctx& ctx, const __nv_bfloat16* unscaled_latent_hwc, int lat_h, int lat_w,
                     float* rgb_unit_hwc) const {
  H3_CHECK(lat_h > 0 && lat_w > 0, "FluxVae::decode: invalid latent dimensions");
  if (!ctx.is_measuring()) H3_CHECK(unscaled_latent_hwc && rgb_unit_hwc, "FluxVae::decode: null buffer");
  gpu::DeviceGuard dg(device_);
  auto sc = ctx.scope();

  const int out_h = lat_h * 8;
  const int out_w = lat_w * 8;
  auto ping_a = ctx.alloc<__nv_bfloat16>(out_h * out_w, 256);
  auto ping_b = ctx.alloc<__nv_bfloat16>(out_h * out_w, 128);
  __nv_bfloat16* cur = ping_b.data;
  __nv_bfloat16* alt = ping_a.data;

  int ch = lat_h;
  int cw = lat_w;
  run_conv(ctx, dec_conv_in_, unscaled_latent_hwc, ch, cw, 1, 1, 1, false, nullptr, cur);

  run_resnet(ctx, dec_mid_res_[0], cur, ch, cw, alt);
  std::swap(cur, alt);
  run_mid_attn(ctx, dec_mid_attn_, cur, ch, cw, alt);
  std::swap(cur, alt);
  run_resnet(ctx, dec_mid_res_[1], cur, ch, cw, alt);
  std::swap(cur, alt);

  for (int b = 0; b < 4; ++b) {
    for (int r = 0; r < 3; ++r) {
      if (b == 3 && r == 0) {
        run_resnet(ctx, dec_up_[b][r], ping_a.data, ch, cw, ping_b.data);
        cur = ping_b.data;
        alt = ping_a.data;
      } else {
        run_resnet(ctx, dec_up_[b][r], cur, ch, cw, alt);
        std::swap(cur, alt);
      }
    }
    if (b < 3) {
      __nv_bfloat16* dst = (b == 2) ? ping_a.data : alt;
      run_conv(ctx, dec_upsample_[b], cur, ch, cw, 1, 1, 1, true, nullptr, dst);
      if (b == 2) {
        cur = ping_a.data;
        alt = ping_b.data;
      } else {
        std::swap(cur, alt);
      }
      ch *= 2;
      cw *= 2;
    }
  }

  auto gn_ws = ctx.alloc_ws(flux_ops::group_norm_scratch_bytes(ch * cw, k_gn_groups));
  if (!ctx.is_measuring())
    flux_ops::group_norm_bf16(cur, dec_norm_out_.w, dec_norm_out_.b, alt, gn_ws.data, ch * cw, 128, k_gn_groups,
                              k_gn_eps, true, ctx.stream);
  std::swap(cur, alt);
  run_conv(ctx, dec_conv_out_, cur, ch, cw, 1, 1, 1, false, nullptr, alt);
  if (!ctx.is_measuring())
    flux_ops::vae_bf16_to_unit_f32(alt, rgb_unit_hwc, std::size_t(ch) * cw * 3, ctx.stream);
}

void FluxVae::decode_scaled(nn::Ctx& ctx, const float* scaled_latent_hwc, int lat_h, int lat_w,
                            float* rgb_unit_hwc) const {
  auto sc = ctx.scope();
  auto unscaled = ctx.alloc<__nv_bfloat16>(lat_h * lat_w, 16);
  if (!ctx.is_measuring()) {
    ops::affine_f32_to_bf16(scaled_latent_hwc, unscaled.data, 1.0f / k_flux_vae_scaling_factor, 0.0f,
                            std::size_t(lat_h) * lat_w * 16, ctx.stream);
  }
  decode(ctx, unscaled.data, lat_h, lat_w, rgb_unit_hwc);
}

}
