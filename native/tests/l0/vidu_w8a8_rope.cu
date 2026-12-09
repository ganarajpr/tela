#include "check.h"
#include "core/check.h"
#include "kernels/linear/int8_groupwise.h"
#include "kernels/norm/norm.h"
#include "kernels/rope/rope.h"
#include "models/vidu_s3/kernels/rope_adaln.h"
#include "models/vidu_s3/kernels/upscaler.h"
#include "test_gpu_utils.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

namespace {

using check::require;
using test_gpu::DeviceBuf;
using test_gpu::Rng;
using test_gpu::sz;

float bf16_round(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

float max_nan_host(float a, float b) {
  if (std::isnan(a) || std::isnan(b)) return std::numeric_limits<float>::quiet_NaN();
  return a > b ? a : b;
}

void quantize_cpu(const std::vector<__nv_bfloat16>& x, int rows, int cols, int group_size,
                  std::vector<std::int8_t>& codes, std::vector<float>& scales) {
  const int groups = cols / group_size;
  codes.assign(sz(rows, cols), 0);
  scales.assign(sz(rows, groups), 0.0f);
  for (int r = 0; r < rows; ++r) {
    for (int g = 0; g < groups; ++g) {
      float amax = 0.0f;
      for (int i = 0; i < group_size; ++i) {
        const float v = __bfloat162float(x[sz(r, cols) + g * group_size + i]);
        amax = (i == 0) ? std::fabs(v) : max_nan_host(amax, std::fabs(v));
      }
      const float sc = max_nan_host(amax, 1.0e-6f) * (1.0f / 127.0f);
      scales[sz(r, groups) + g] = sc;
      for (int i = 0; i < group_size; ++i) {
        const float v = __bfloat162float(x[sz(r, cols) + g * group_size + i]);
        const float qf = std::nearbyintf(v / sc);
        const float cl = std::fmin(std::fmax(qf, -127.0f), 127.0f);
        codes[sz(r, cols) + g * group_size + i] = static_cast<std::int8_t>(static_cast<int>(cl));
      }
    }
  }
}

void swiglu_quantize_g64_cpu(const std::vector<__nv_bfloat16>& gate_up, int rows, int hidden,
                             std::vector<std::int8_t>& codes, std::vector<float>& scales) {
  std::vector<__nv_bfloat16> act(sz(rows, hidden));
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < hidden; ++c) {
      const float g = __bfloat162float(gate_up[sz(r, 2 * hidden) + c]);
      const float u = __bfloat162float(gate_up[sz(r, 2 * hidden) + hidden + c]);
      const float silu = g / (1.0f + std::exp(-g));
      act[sz(r, hidden) + c] = __float2bfloat16_rn(silu * u);
    }
  }
  quantize_cpu(act, rows, hidden, 64, codes, scales);
}

std::vector<float> grouped_gemm_cpu(const std::vector<std::int8_t>& a, const std::vector<float>& as,
                                    const std::vector<std::int8_t>& b, const std::vector<float>& bs,
                                    int m, int n, int k, int group_size) {
  const int groups = k / group_size;
  std::vector<float> y(sz(m, n), 0.0f);
  for (int r = 0; r < m; ++r) {
    for (int c = 0; c < n; ++c) {
      float acc = 0.0f;
      for (int g = 0; g < groups; ++g) {
        std::int32_t dot = 0;
        for (int i = 0; i < group_size; ++i) {
          dot += static_cast<std::int32_t>(a[sz(r, k) + g * group_size + i]) *
                 static_cast<std::int32_t>(b[sz(c, k) + g * group_size + i]);
        }
        acc = std::fmaf(static_cast<float>(dot), as[sz(r, groups) + g] * bs[sz(c, groups) + g], acc);
      }
      y[sz(r, n) + c] = bf16_round(acc);
    }
  }
  return y;
}

void test_groupwise_int8_case(Rng& rng, int m, int n, int k, int group_size, bool heavy_tail, bool inject_nan) {
  namespace gi = h3::linear::int8_groupwise;
  const int groups = k / group_size;
  std::vector<__nv_bfloat16> x(sz(m, k));
  for (int r = 0; r < m; ++r) {
    const float row_mag = (r == 0 && m > 1) ? 0.0f
                          : (r == 1 && m > 2) ? 1.0e-7f
                          : (heavy_tail ? std::pow(10.0f, static_cast<float>(rng.uniform() * 9.0 - 5.0)) : 1.0f);
    for (int c = 0; c < k; ++c) {
      const float g_mag = heavy_tail ? ((c / group_size) % 2 == 0 ? 1.0f : 0.01f) : 1.0f;
      x[sz(r, k) + c] = __float2bfloat16_rn(static_cast<float>(rng.gaussian()) * row_mag * g_mag);
    }
  }
  if (inject_nan) {
    const std::uint16_t qnan = 0x7FC0u;
    std::memcpy(&x[sz(0, k) + group_size - 1], &qnan, 2);
  }

  std::vector<std::int8_t> w_codes(sz(n, k));
  std::vector<float> w_scales(sz(n, groups));
  for (std::int8_t& v : w_codes) v = static_cast<std::int8_t>(std::clamp(int(std::lround(rng.gaussian() * 40.0)), -127, 127));
  for (float& s : w_scales) s = static_cast<float>((0.25 + rng.uniform()) * 1.0e-3);

  std::vector<std::int8_t> want_codes;
  std::vector<float> want_scales;
  quantize_cpu(x, m, k, group_size, want_codes, want_scales);
  const auto want_y = grouped_gemm_cpu(want_codes, want_scales, w_codes, w_scales, m, n, k, group_size);

  const DeviceBuf<__nv_bfloat16> d_x(x);
  const DeviceBuf<std::int8_t> d_w(w_codes);
  const DeviceBuf<float> d_ws(w_scales);
  DeviceBuf<std::uint8_t> d_mem(gi::coded_bytes(m, k, group_size));
  DeviceBuf<__nv_bfloat16> d_y(sz(m, n));

  const gi::Coded coded = gi::quantize(d_x.ptr, m, k, group_size, d_mem.ptr, 0);
  gi::Weight w{.codes = d_w.ptr, .scale = d_ws.ptr, .rows = n, .cols = k, .group_size = group_size};
  gi::multiply(coded, w, d_y.ptr, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  const auto got_codes = test_gpu::download_vec<std::int8_t>(coded.codes, sz(m, k));
  const auto got_scales = test_gpu::download_vec<float>(coded.scale, sz(m, groups));
  const auto got_y = d_y.download();

  if (inject_nan) {
    require(std::isnan(got_scales[0]), "int8_groupwise: NaN failed to propagate into scale");
    for (int c = 0; c < n; ++c) {
      require(std::isnan(__bfloat162float(got_y[c])), "int8_groupwise: NaN failed to propagate into GEMM output");
    }
    return;
  }

  for (std::size_t i = 0; i < got_scales.size(); ++i) {
    require(std::fabs(got_scales[i] - want_scales[i]) <= 1e-6f * std::max(1.0f, std::fabs(want_scales[i])),
            "int8_groupwise: scale mismatch");
  }
  int code_diffs = 0;
  for (std::size_t i = 0; i < got_codes.size(); ++i) {
    if (std::abs(int(got_codes[i]) - int(want_codes[i])) > 1) ++code_diffs;
  }
  require(code_diffs == 0, "int8_groupwise: int8 code mismatch > 1 LSB");

  float max_abs = 0.0f;
  for (std::size_t i = 0; i < got_y.size(); ++i) {
    const float g = __bfloat162float(got_y[i]);
    const float ref = want_y[i];
    const float err = std::fabs(g - ref);
    const float scale = std::max(1.0f, std::fabs(ref));
    require(err <= 1e-3f * scale, "int8_groupwise: GEMM output mismatch vs oracle");
    max_abs = std::max(max_abs, err);
  }
  std::printf("  w8a8 g=%-3d m=%-3d n=%-5d k=%-5d max_abs=%.4e\n", group_size, m, n, k, max_abs);
}

void test_swiglu_quantize(Rng& rng) {
  namespace gi = h3::linear::int8_groupwise;
  const int m = 37;
  const int hidden = 10880;
  const int n = 128;
  std::vector<__nv_bfloat16> gate_up(sz(m, 2 * hidden));
  for (int r = 0; r < m; ++r) {
    for (int c = 0; c < 2 * hidden; ++c) {
      gate_up[sz(r, 2 * hidden) + c] = __float2bfloat16_rn(static_cast<float>(rng.gaussian() * 3.0));
    }
  }
  std::vector<std::int8_t> want_codes;
  std::vector<float> want_scales;
  swiglu_quantize_g64_cpu(gate_up, m, hidden, want_codes, want_scales);

  const DeviceBuf<__nv_bfloat16> d_in(gate_up);
  DeviceBuf<std::uint8_t> d_mem(gi::coded_bytes(m, hidden, 64));
  const gi::Coded coded = gi::swiglu_quantize_g64(d_in.ptr, m, hidden, d_mem.ptr, 0);

  std::vector<std::int8_t> w_codes(sz(n, hidden));
  std::vector<float> w_scales(sz(n, hidden / 64), 1.0e-3f);
  for (std::int8_t& v : w_codes) v = static_cast<std::int8_t>(std::clamp(int(std::lround(rng.gaussian() * 30.0)), -127, 127));
  const DeviceBuf<std::int8_t> d_w(w_codes);
  const DeviceBuf<float> d_ws(w_scales);
  DeviceBuf<__nv_bfloat16> d_y(sz(m, n));
  gi::multiply(coded, {.codes = d_w.ptr, .scale = d_ws.ptr, .rows = n, .cols = hidden, .group_size = 64}, d_y.ptr, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  const auto got_codes = test_gpu::download_vec<std::int8_t>(coded.codes, sz(m, hidden));
  const auto got_scales = test_gpu::download_vec<float>(coded.scale, sz(m, hidden / 64));
  for (std::size_t i = 0; i < got_scales.size(); ++i) {
    require(std::fabs(got_scales[i] - want_scales[i]) <= 1e-5f * std::max(1.0f, std::fabs(want_scales[i])),
            "swiglu_quantize_g64: scale mismatch");
  }
  for (std::size_t i = 0; i < got_codes.size(); ++i) {
    require(std::abs(int(got_codes[i]) - int(want_codes[i])) <= 1, "swiglu_quantize_g64: code mismatch");
  }

  const auto want_y = grouped_gemm_cpu(want_codes, want_scales, w_codes, w_scales, m, n, hidden, 64);
  const auto got_y = d_y.download();
  float max_abs = 0.0f;
  for (std::size_t i = 0; i < got_y.size(); ++i) {
    const float err = std::fabs(__bfloat162float(got_y[i]) - want_y[i]);
    require(err <= 1e-3f * std::max(1.0f, std::fabs(want_y[i])), "swiglu_quantize_g64: fc2 GEMM mismatch");
    max_abs = std::max(max_abs, err);
  }
  std::printf("  swiglu_g64 m=%d hidden=%d max_abs=%.4e\n", m, hidden, max_abs);

  require(!check::error_of([&] { gi::coded_bytes(4, 128, 32); }).empty(), "invalid group_size must throw");
  require(!check::error_of([&] { gi::coded_bytes(4, 100, 64); }).empty(), "non-divisible cols must throw");
}

void test_vidu_rope_and_adaln(Rng& rng) {
  namespace vk = h3::vidu_s3::kernels;

  const int head_dim = 128;
  const int heads = 8;
  vk::GridList grids{};
  grids.count = 2;
  grids.items[0] = {2, 4, 4};
  grids.items[1] = {1, 3, 4};
  const int tokens = 2 * 4 * 4 + 1 * 3 * 4;
  const int half_dim = head_dim / 2;

  DeviceBuf<float> d_cos(sz(tokens, half_dim));
  DeviceBuf<float> d_sin(sz(tokens, half_dim));
  const std::vector<__nv_bfloat16> x = test_gpu::rand_bf16(rng, sz(tokens * heads, head_dim), 1.5);
  const DeviceBuf<__nv_bfloat16> d_x(x);
  DeviceBuf<__nv_bfloat16> d_out(x.size());

  const vk::RopeMode modes[] = {vk::RopeMode::exp2, vk::RopeMode::pow, vk::RopeMode::exp};
  for (vk::RopeMode mode : modes) {
    for (bool pinned : {false, true}) {
      vk::build_video_phases(grids, 3, head_dim, mode, pinned, d_cos.ptr, d_sin.ptr, 0);
      CUDA_CHECK(cudaDeviceSynchronize());
      const auto cos_h = d_cos.download();
      const auto sin_h = d_sin.download();

      for (int t = 0; t < tokens; ++t) {
        const bool in_g0 = t < 32;
        const int local = in_g0 ? t : (t - 32);
        const int h = in_g0 ? 4 : 3;
        const int w = 4;
        const int ft = pinned ? 0 : (local / (h * w) + (in_g0 ? 3 : 5));
        const int fy = (local / w) % h;
        const int fx = local % w;
        for (int p = 0; p < half_dim; ++p) {
          int lp = p;
          int width_ax = 32;
          int pos = ft;
          if (p >= 16 && p < 40) {
            lp = p - 16;
            width_ax = 48;
            pos = fy;
          } else if (p >= 40) {
            lp = p - 40;
            width_ax = 48;
            pos = fx;
          }
          const float inv_w = 1.0f / static_cast<float>(width_ax);
          float freq = 0.0f;
          if (mode == vk::RopeMode::exp2) freq = std::exp2((-16.0f * static_cast<float>(lp)) * inv_w);
          else if (mode == vk::RopeMode::pow) freq = 1.0f / std::pow(256.0f, (2.0f * static_cast<float>(lp)) * inv_w);
          else freq = std::exp(((-2.0f * static_cast<float>(lp)) * inv_w) * std::log(256.0f));
          const float ang = static_cast<float>(pos) * freq;
          require(std::fabs(cos_h[sz(t, half_dim) + p] - std::cos(ang)) < 1e-5f, "video_phases cos mismatch");
          require(std::fabs(sin_h[sz(t, half_dim) + p] - std::sin(ang)) < 1e-5f, "video_phases sin mismatch");
        }
      }

      vk::RotaryArgs rargs{};
      rargs.in = d_x.ptr;
      rargs.out = d_out.ptr;
      rargs.cos = d_cos.ptr;
      rargs.sin = d_sin.ptr;
      rargs.tokens = tokens;
      rargs.heads = heads;
      rargs.head_dim = head_dim;
      rargs.widths[0] = 32;
      rargs.widths[1] = 48;
      rargs.widths[2] = 48;
      rargs.axis_count = 3;
      rargs.mode = (mode == vk::RopeMode::pow) ? vk::RotaryMode::fp32_fma : vk::RotaryMode::fp32;
      vk::apply_rotary(rargs, 0);
      CUDA_CHECK(cudaDeviceSynchronize());

      const auto out_h = d_out.download();
      const int axis_starts[3] = {0, 32, 80};
      const int axis_w[3] = {32, 48, 48};
      for (int t = 0; t < tokens; ++t) {
        for (int hd = 0; hd < heads; ++hd) {
          const std::size_t base = sz(t * heads + hd, head_dim);
          int pair_off = 0;
          for (int ax = 0; ax < 3; ++ax) {
            const int half = axis_w[ax] / 2;
            for (int lp = 0; lp < half; ++lp) {
              const int c0 = axis_starts[ax] + lp;
              const int c1 = c0 + half;
              const float x0 = __bfloat162float(x[base + c0]);
              const float x1 = __bfloat162float(x[base + c1]);
              const float cs = cos_h[sz(t, half_dim) + pair_off + lp];
              const float sn = sin_h[sz(t, half_dim) + pair_off + lp];
              const float want0 = bf16_round(x0 * cs - x1 * sn);
              const float want1 = bf16_round(x1 * cs + x0 * sn);
              require(std::fabs(__bfloat162float(out_h[base + c0]) - want0) < 1e-3f, "3D RoPE c0 mismatch");
              require(std::fabs(__bfloat162float(out_h[base + c1]) - want1) < 1e-3f, "3D RoPE c1 mismatch");
            }
            pair_off += half;
          }
        }
      }
    }
  }

  DeviceBuf<float> d_seg_cos(half_dim);
  DeviceBuf<float> d_seg_sin(half_dim);
  vk::build_temporal_phases(2, 1, head_dim, vk::RopeMode::pow, 1.0f, true, d_seg_cos.ptr, d_seg_sin.ptr, 0);
  DeviceBuf<__nv_bfloat16> d_inplace(x);
  vk::RotaryArgs seg_args{};
  seg_args.in = d_inplace.ptr;
  seg_args.out = d_inplace.ptr;
  seg_args.cos = d_seg_cos.ptr;
  seg_args.sin = d_seg_sin.ptr;
  seg_args.tokens = tokens;
  seg_args.heads = heads;
  seg_args.head_dim = head_dim;
  seg_args.widths[0] = head_dim;
  seg_args.axis_count = 1;
  seg_args.broadcast = true;
  seg_args.mode = vk::RotaryMode::bf16;
  vk::apply_rotary(seg_args, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  const auto seg_cos = d_seg_cos.download();
  const auto seg_sin = d_seg_sin.download();
  const auto seg_out = d_inplace.download();
  for (int t = 0; t < tokens; ++t) {
    for (int hd = 0; hd < heads; ++hd) {
      const std::size_t base = sz(t * heads + hd, head_dim);
      for (int p = 0; p < half_dim; ++p) {
        const float x0 = __bfloat162float(x[base + p]);
        const float x1 = __bfloat162float(x[base + p + half_dim]);
        const float cs = seg_cos[p];
        const float sn = seg_sin[p];
        const float want0 = bf16_round(bf16_round(x0 * cs) + bf16_round(-x1 * sn));
        const float want1 = bf16_round(bf16_round(x1 * cs) + bf16_round(x0 * sn));
        require(std::fabs(__bfloat162float(seg_out[base + p]) - want0) == 0.0f, "BF16 segment RoPE c0 mismatch");
        require(std::fabs(__bfloat162float(seg_out[base + p + half_dim]) - want1) == 0.0f, "BF16 segment RoPE c1 mismatch");
      }
    }
  }

  const int audio_toks = 25;
  DeviceBuf<float> d_acos(sz(audio_toks, 16));
  DeviceBuf<float> d_asin(sz(audio_toks, 16));
  vk::build_temporal_phases(50, audio_toks, 32, vk::RopeMode::exp, 25.0f / 3.0f, false, d_acos.ptr, d_asin.ptr, 0);
  const auto ax = test_gpu::rand_bf16(rng, sz(audio_toks * heads, head_dim), 1.5);
  const DeviceBuf<__nv_bfloat16> d_ax(ax);
  DeviceBuf<__nv_bfloat16> d_aout(ax.size());
  vk::RotaryArgs aargs{};
  aargs.in = d_ax.ptr;
  aargs.out = d_aout.ptr;
  aargs.cos = d_acos.ptr;
  aargs.sin = d_asin.ptr;
  aargs.tokens = audio_toks;
  aargs.heads = heads;
  aargs.head_dim = head_dim;
  aargs.widths[0] = 32;
  aargs.axis_count = 1;
  vk::apply_rotary(aargs, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  const auto aout_h = d_aout.download();
  for (int t = 0; t < audio_toks; ++t) {
    for (int hd = 0; hd < heads; ++hd) {
      const std::size_t base = sz(t * heads + hd, head_dim);
      for (int c = 32; c < head_dim; ++c) {
        require(__bfloat162float(aout_h[base + c]) == __bfloat162float(ax[base + c]), "audio RoPE modified tail channel");
      }
    }
  }

  const auto r_tab = test_gpu::rand_bf16(rng, sz(8, head_dim), 0.5);
  std::vector<std::int32_t> ref_ids(audio_toks);
  for (int t = 0; t < audio_toks; ++t) ref_ids[t] = (t % 7) + 1;
  const DeviceBuf<__nv_bfloat16> d_rtab(r_tab);
  const DeviceBuf<std::int32_t> d_rids(ref_ids);
  vk::add_r_embed(d_aout.ptr, d_rtab.ptr, d_rids.ptr, 0, audio_toks, heads, head_dim, 0, 0, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  const auto aremb_h = d_aout.download();
  for (int t = 0; t < audio_toks; ++t) {
    for (int hd = 0; hd < heads; ++hd) {
      const std::size_t base = sz(t * heads + hd, head_dim);
      for (int c = 0; c < head_dim; ++c) {
        const float want = bf16_round(__bfloat162float(aout_h[base + c]) +
                                      __bfloat162float(r_tab[sz(ref_ids[t], head_dim) + c]));
        require(std::fabs(__bfloat162float(aremb_h[base + c]) - want) == 0.0f, "add_r_embed mismatch");
      }
    }
  }

  const auto q_weight = test_gpu::rand_bf16(rng, head_dim, 1.0, 1.0);
  const DeviceBuf<__nv_bfloat16> d_qw(q_weight);
  DeviceBuf<__nv_bfloat16> d_qk_out(x.size());
  vk::QkNormRopeArgs qk_args{};
  qk_args.in = d_x.ptr;
  qk_args.out = d_qk_out.ptr;
  qk_args.weight = d_qw.ptr;
  qk_args.cos = d_cos.ptr;
  qk_args.sin = d_sin.ptr;
  qk_args.tokens = tokens;
  qk_args.heads = heads;
  qk_args.head_dim = head_dim;
  qk_args.widths[0] = 32;
  qk_args.widths[1] = 48;
  qk_args.widths[2] = 48;
  qk_args.axis_count = 3;
  vk::qk_norm_rope_fp32(qk_args, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  const auto qk_out_h = d_qk_out.download();
  const auto cos_exp = d_cos.download();
  const auto sin_exp = d_sin.download();
  for (int t = 0; t < tokens; ++t) {
    for (int hd = 0; hd < heads; ++hd) {
      const std::size_t base = sz(t * heads + hd, head_dim);
      float ss = 0.0f;
      for (int c = 0; c < head_dim; ++c) {
        const float v = __bfloat162float(x[base + c]);
        ss += v * v;
      }
      const float inv = 1.0f / std::sqrt(ss / static_cast<float>(head_dim) + 1e-6f);
      float normed[128];
      for (int c = 0; c < head_dim; ++c) normed[c] = (__bfloat162float(x[base + c]) * inv) * __bfloat162float(q_weight[c]);
      const int axis_starts[3] = {0, 32, 80};
      const int axis_w[3] = {32, 48, 48};
      int pair_off = 0;
      for (int ax = 0; ax < 3; ++ax) {
        const int half = axis_w[ax] / 2;
        for (int lp = 0; lp < half; ++lp) {
          const int c0 = axis_starts[ax] + lp;
          const int c1 = c0 + half;
          const float cs = cos_exp[sz(t, half_dim) + pair_off + lp];
          const float sn = sin_exp[sz(t, half_dim) + pair_off + lp];
          const float w0 = bf16_round(normed[c0] * cs - normed[c1] * sn);
          const float w1 = bf16_round(normed[c1] * cs + normed[c0] * sn);
          const float tol0 = std::max(1e-3f, 1.2e-2f * std::fabs(w0));
          const float tol1 = std::max(1e-3f, 1.2e-2f * std::fabs(w1));
          require(std::fabs(__bfloat162float(qk_out_h[base + c0]) - w0) <= tol0, "qk_norm_rope_fp32 c0 mismatch");
          require(std::fabs(__bfloat162float(qk_out_h[base + c1]) - w1) <= tol1, "qk_norm_rope_fp32 c1 mismatch");
        }
        pair_off += half;
      }
    }
  }

  for (bool weight_bf16 : {false, true}) {
    vk::HeadRmsNormArgs hargs{};
    hargs.in = d_x.ptr;
    hargs.out = d_qk_out.ptr;
    hargs.weight = d_qw.ptr;
    hargs.tokens = tokens;
    hargs.heads = heads;
    hargs.head_dim = head_dim;
    hargs.weight_in_bf16 = weight_bf16;
    vk::rms_norm_heads(hargs, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto got = d_qk_out.download();
    for (int t = 0; t < tokens; ++t) {
      for (int hd = 0; hd < heads; ++hd) {
        const std::size_t base = sz(t * heads + hd, head_dim);
        float ss = 0.0f;
        for (int c = 0; c < head_dim; ++c) {
          const float v = __bfloat162float(x[base + c]);
          ss += v * v;
        }
        const float inv = 1.0f / std::sqrt(ss / static_cast<float>(head_dim) + 1e-6f);
        for (int c = 0; c < head_dim; ++c) {
          float n = __bfloat162float(x[base + c]) * inv;
          if (weight_bf16) n = bf16_round(n);
          const float want = bf16_round(n * __bfloat162float(q_weight[c]));
          require(std::fabs(__bfloat162float(got[base + c]) - want) < 1e-3f, "rms_norm_heads mismatch");
        }
      }
    }
  }

  for (int hidden : {4096, 131}) {
    const int rows = 19;
    const auto hx = test_gpu::rand_bf16(rng, sz(rows, hidden), 2.0);
    const auto hres = test_gpu::rand_bf16(rng, sz(rows, hidden), 1.5);
    const auto hmod_bf16 = test_gpu::rand_bf16(rng, hidden, 0.8, 1.0);
    const auto hmod_f32 = test_gpu::rand_vec<float>(rng, sz(2, hidden), 0.8, 1.0);
    std::vector<std::int32_t> sel(rows);
    for (int r = 0; r < rows; ++r) sel[r] = (r >= rows / 2) ? 1 : 0;

    const DeviceBuf<__nv_bfloat16> d_hx(hx);
    DeviceBuf<__nv_bfloat16> d_hres(hres);
    const DeviceBuf<__nv_bfloat16> d_mbf16(hmod_bf16);
    const DeviceBuf<float> d_mf32(hmod_f32);
    const DeviceBuf<std::int32_t> d_sel(sel);
    DeviceBuf<__nv_bfloat16> d_hy(sz(rows, hidden));

    vk::adaln4_modulate(d_hx.ptr, d_mbf16.ptr, rows, hidden, 1e-6f, d_hy.ptr, 0);
    vk::adaln4_residual(d_hres.ptr, d_hx.ptr, d_mbf16.ptr, rows, hidden, 1e-6f, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto got_mod = d_hy.download();
    const auto got_res = d_hres.download();

    DeviceBuf<__nv_bfloat16> d_ra_res(hres);
    vk::refiner_affine(d_hx.ptr, d_mf32.ptr, d_ra_res.ptr, d_sel.ptr, rows, hidden, 1e-6f, d_ra_res.ptr, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto got_ra = d_ra_res.download();

    for (int r = 0; r < rows; ++r) {
      float ss = 0.0f;
      for (int c = 0; c < hidden; ++c) {
        const float v = __bfloat162float(hx[sz(r, hidden) + c]);
        ss += v * v;
      }
      const float inv = 1.0f / std::sqrt(ss / static_cast<float>(hidden) + 1e-6f);
      for (int c = 0; c < hidden; ++c) {
        const float xv = __bfloat162float(hx[sz(r, hidden) + c]);
        const float rv = __bfloat162float(hres[sz(r, hidden) + c]);
        const float m16 = __bfloat162float(hmod_bf16[c]);
        const float want_m = bf16_round(bf16_round(xv * inv) * m16);
        const float want_r = bf16_round(rv + want_m);
        const float m32 = hmod_f32[sz(sel[r], hidden) + c];
        const float want_ra = bf16_round(rv + bf16_round((xv * inv) * m32));
        const float tol_m = std::max(1e-3f, 1.2e-2f * std::fabs(want_m));
        const float tol_r = std::max(1e-3f, 1.5e-2f * (std::fabs(rv) + std::fabs(want_m)));
        const float tol_ra = std::max(1e-3f, 1.5e-2f * (std::fabs(rv) + std::fabs((xv * inv) * m32)));
        require(std::fabs(__bfloat162float(got_mod[sz(r, hidden) + c]) - want_m) <= tol_m, "adaln4_modulate mismatch");
        require(std::fabs(__bfloat162float(got_res[sz(r, hidden) + c]) - want_r) <= tol_r, "adaln4_residual mismatch");
        require(std::fabs(__bfloat162float(got_ra[sz(r, hidden) + c]) - want_ra) <= tol_ra, "refiner_affine mismatch");
      }
    }
  }
  std::printf("  vidu_rope_adaln ok\n");
}

void test_norm_additions_and_neox_rope(Rng& rng) {
  const int rows = 13;
  const int cols = 259;
  const auto a_f32 = test_gpu::rand_vec<float>(rng, sz(rows, cols), 2.0);
  const auto b_bf16 = test_gpu::rand_bf16(rng, sz(rows, cols), 1.5);
  const auto bias = test_gpu::rand_bf16(rng, cols, 0.5);

  DeviceBuf<__nv_bfloat16> d_dst(b_bf16);
  const DeviceBuf<float> d_src(a_f32);
  const DeviceBuf<__nv_bfloat16> d_bias(bias);
  DeviceBuf<__nv_bfloat16> d_conv(sz(rows, cols));
  DeviceBuf<float> d_back_f32(sz(rows, cols));

  h3::norm::f32_to_bf16(d_src.ptr, d_conv.ptr, a_f32.size(), 0);
  h3::norm::bf16_to_f32(d_conv.ptr, d_back_f32.ptr, a_f32.size(), 0);
  h3::norm::add_f32_to_bf16(d_dst.ptr, d_src.ptr, a_f32.size(), 0);
  h3::norm::add_bias(d_dst.ptr, d_bias.ptr, rows, cols, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  const auto got_conv = d_conv.download();
  const auto got_back = d_back_f32.download();
  const auto got_add = d_dst.download();
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) {
      const std::size_t idx = sz(r, cols) + c;
      require(__bfloat162float(got_conv[idx]) == bf16_round(a_f32[idx]), "f32_to_bf16 mismatch");
      require(got_back[idx] == __bfloat162float(got_conv[idx]), "bf16_to_f32 mismatch");
      const float step1 = bf16_round(__bfloat162float(b_bf16[idx]) + a_f32[idx]);
      const float step2 = bf16_round(step1 + __bfloat162float(bias[c]));
      require(__bfloat162float(got_add[idx]) == step2, "add_f32_to_bf16/add_bias mismatch");
    }
  }

  DeviceBuf<float> d_ovl(sz(rows, cols));
  require(!check::error_of([&] {
            h3::norm::f32_to_bf16(d_ovl.ptr, reinterpret_cast<__nv_bfloat16*>(d_ovl.ptr), a_f32.size(), 0);
          }).empty(),
          "norm::f32_to_bf16 must reject overlapping src/dst");
  require(!check::error_of([&] {
            h3::norm::bf16_to_f32(reinterpret_cast<const __nv_bfloat16*>(d_ovl.ptr), d_ovl.ptr, a_f32.size(), 0);
          }).empty(),
          "norm::bf16_to_f32 must reject overlapping x/out");
  require(!check::error_of([&] {
            h3::vidu_s3::kernels::euler_sub_cthw_f32(d_ovl.ptr, d_ovl.ptr, 2, 2, 0, 16, 0.5f, 0);
          }).empty(),
          "euler_sub_cthw_f32 must reject overlapping state/vel");

  const auto gate = test_gpu::rand_bf16(rng, sz(rows, cols), 2.0);
  const auto up = test_gpu::rand_bf16(rng, sz(rows, cols), 2.0);
  const DeviceBuf<__nv_bfloat16> d_g(gate), d_u(up);
  DeviceBuf<__nv_bfloat16> d_geglu_split(sz(rows, cols));
  h3::norm::geglu_tanh(d_g.ptr, d_u.ptr, d_geglu_split.ptr, sz(rows, cols), 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  const auto got_gs = d_geglu_split.download();
  for (std::size_t i = 0; i < got_gs.size(); ++i) {
    const float gv = __bfloat162float(gate[i]);
    const float uv = __bfloat162float(up[i]);
    const float gelu = 0.5f * gv * (1.0f + std::tanh(0.7978845608028654f * (gv + 0.044715f * gv * gv * gv)));
    const float want = bf16_round(gelu * uv);
    require(std::fabs(__bfloat162float(got_gs[i]) - want) <= std::max(1e-3f, 1.2e-2f * std::fabs(want)),
            "geglu_tanh split mismatch");
  }

  const int neox_toks = 17;
  const int q_heads = 16;
  const int kv_heads = 8;
  const int hd = 256;
  const auto q_in = test_gpu::rand_bf16(rng, sz(neox_toks, q_heads * hd), 1.5);
  const auto k_in = test_gpu::rand_bf16(rng, sz(neox_toks, kv_heads * hd), 1.5);
  DeviceBuf<__nv_bfloat16> d_q(q_in), d_k(k_in);
  h3::kernels::rope::Args rargs{};
  rargs.q = d_q.ptr;
  rargs.k = d_k.ptr;
  rargs.tokens = neox_toks;
  rargs.q_heads = q_heads;
  rargs.kv_heads = kv_heads;
  rargs.params.theta = 10000.0f;
  rargs.params.head_dim = hd;
  h3::kernels::rope::apply_neox(rargs, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  const auto q_out = d_q.download();
  const auto k_out = d_k.download();
  for (int t = 0; t < neox_toks; ++t) {
    for (int p = 0; p < hd / 2; ++p) {
      const float inv_f = std::exp(-2.0f * std::log(10000.0f) * static_cast<float>(p) / static_cast<float>(hd));
      const float ang = static_cast<float>(t) * inv_f;
      const float cs = std::cos(ang);
      const float sn = std::sin(ang);
      for (int h = 0; h < q_heads; ++h) {
        const std::size_t base = sz(t, q_heads * hd) + h * hd;
        const float x0 = __bfloat162float(q_in[base + p]);
        const float x1 = __bfloat162float(q_in[base + p + hd / 2]);
        require(std::fabs(__bfloat162float(q_out[base + p]) - bf16_round(x0 * cs - x1 * sn)) < 1e-2f,
                "neox rope q c0 mismatch");
        require(std::fabs(__bfloat162float(q_out[base + p + hd / 2]) - bf16_round(x0 * sn + x1 * cs)) < 1e-2f,
                "neox rope q c1 mismatch");
      }
      for (int h = 0; h < kv_heads; ++h) {
        const std::size_t base = sz(t, kv_heads * hd) + h * hd;
        const float x0 = __bfloat162float(k_in[base + p]);
        const float x1 = __bfloat162float(k_in[base + p + hd / 2]);
        require(std::fabs(__bfloat162float(k_out[base + p]) - bf16_round(x0 * cs - x1 * sn)) < 1e-2f,
                "neox rope k c0 mismatch");
      }
    }
  }
  std::printf("  norm_additions + neox_rope(D=256) ok\n");

  const int yarn_toks = 11;
  const int yarn_qh = 4;
  const int yarn_kh = 2;
  const int yarn_hd = 128;
  const int pos_stride = 3;
  const std::int64_t pos_offset = 10;
  std::vector<std::int64_t> pos_buf(sz(yarn_toks, pos_stride), 999999);
  for (int t = 0; t < yarn_toks; ++t) pos_buf[sz(t, pos_stride)] = static_cast<std::int64_t>(t * 17 + 5);
  const auto yq_in = test_gpu::rand_bf16(rng, sz(yarn_toks, yarn_qh * yarn_hd), 1.5);
  const auto yk_in = test_gpu::rand_bf16(rng, sz(yarn_toks, yarn_kh * yarn_hd), 1.5);
  DeviceBuf<__nv_bfloat16> d_yq(yq_in), d_yk(yk_in);
  const DeviceBuf<std::int64_t> d_pos(pos_buf);

  h3::kernels::rope::Args yargs{};
  yargs.q = d_yq.ptr;
  yargs.k = d_yk.ptr;
  yargs.tokens = yarn_toks;
  yargs.q_heads = yarn_qh;
  yargs.kv_heads = yarn_kh;
  yargs.pos_offset = pos_offset;
  yargs.positions = d_pos.ptr;
  yargs.pos_stride = pos_stride;
  yargs.params.theta = 10000.0f;
  yargs.params.head_dim = yarn_hd;
  yargs.params.scale = 4.0f;
  yargs.params.orig_max_pos = 8192;
  yargs.params.yarn_attn_scale = 1.15f;
  yargs.params.yarn_beta_fast = 32.0f;
  yargs.params.yarn_beta_slow = 1.0f;
  h3::kernels::rope::apply_neox(yargs, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  const auto yq_out = d_yq.download();
  const auto yk_out = d_yk.download();
  const double log_theta = std::log(10000.0);
  constexpr double k_two_pi = 6.283185307179586476925286766559;
  const auto corr_dim = [&](double n_rot) {
    return (static_cast<double>(yarn_hd) * std::log(8192.0 / (n_rot * k_two_pi))) / (2.0 * log_theta);
  };
  const double y_lo = std::max(0.0, std::floor(corr_dim(32.0)));
  const double y_hi = std::min(static_cast<double>(yarn_hd / 2 - 1), std::ceil(corr_dim(1.0)));
  const double y_inv_span = 1.0 / ((y_hi > y_lo) ? (y_hi - y_lo) : 1e-3);
  const double inv_scale = 0.25;
  for (int t = 0; t < yarn_toks; ++t) {
    const double pos = static_cast<double>(pos_buf[sz(t, pos_stride)] + pos_offset);
    for (int p = 0; p < yarn_hd / 2; ++p) {
      const double base_inv_f = std::exp(-2.0 * log_theta * static_cast<double>(p) / static_cast<double>(yarn_hd));
      const double ramp = 1.0 - std::clamp((static_cast<double>(p) - y_lo) * y_inv_span, 0.0, 1.0);
      const double inv_f = base_inv_f * (ramp * (1.0 - inv_scale) + inv_scale);
      const double ang = pos * inv_f;
      const float ce = static_cast<float>(std::cos(ang) * 1.15);
      const float se = static_cast<float>(std::sin(ang) * 1.15);
      for (int h = 0; h < yarn_qh; ++h) {
        const std::size_t base = sz(t, yarn_qh * yarn_hd) + h * yarn_hd;
        const float x0 = __bfloat162float(yq_in[base + p]);
        const float x1 = __bfloat162float(yq_in[base + p + yarn_hd / 2]);
        require(std::fabs(__bfloat162float(yq_out[base + p]) - bf16_round(x0 * ce - x1 * se)) < 2e-2f,
                "neox yarn pos_stride>1 q c0 mismatch");
        require(std::fabs(__bfloat162float(yq_out[base + p + yarn_hd / 2]) - bf16_round(x0 * se + x1 * ce)) < 2e-2f,
                "neox yarn pos_stride>1 q c1 mismatch");
      }
      for (int h = 0; h < yarn_kh; ++h) {
        const std::size_t base = sz(t, yarn_kh * yarn_hd) + h * yarn_hd;
        const float x0 = __bfloat162float(yk_in[base + p]);
        const float x1 = __bfloat162float(yk_in[base + p + yarn_hd / 2]);
        require(std::fabs(__bfloat162float(yk_out[base + p]) - bf16_round(x0 * ce - x1 * se)) < 2e-2f,
                "neox yarn pos_stride>1 k c0 mismatch");
      }
    }
  }

  {
    auto bad = yargs;
    bad.pos_stride = -1;
    require(!check::error_of([&] { h3::kernels::rope::apply_neox(bad, 0); }).empty(),
            "apply_neox must reject negative pos_stride");
  }
  {
    auto bad = yargs;
    bad.q_row_stride = yarn_qh * yarn_hd - 1;
    require(!check::error_of([&] { h3::kernels::rope::apply_neox(bad, 0); }).empty(),
            "apply_neox must reject undersized q_row_stride");
  }
  {
    auto bad = yargs;
    bad.params.yarn_beta_fast = 0.0f;
    require(!check::error_of([&] { h3::kernels::rope::apply_neox(bad, 0); }).empty(),
            "apply_neox must reject non-positive yarn_beta_fast");
  }
  {
    auto bad = yargs;
    bad.params.yarn_attn_scale = std::numeric_limits<float>::quiet_NaN();
    require(!check::error_of([&] { h3::kernels::rope::apply_neox(bad, 0); }).empty(),
            "apply_neox must reject NaN yarn_attn_scale");
  }
  std::printf("  neox_rope(YaRN + pos_stride=3) ok\n");
}

}  // namespace

int main() {
  return test_gpu::run("vidu_w8a8_rope", [] {
    test_gpu::VramScope vram;
    Rng rng(0x56494455ULL);
    test_groupwise_int8_case(rng, 1, 65, 64, 64, false, false);
    test_groupwise_int8_case(rng, 25, 192, 128, 128, true, false);
    test_groupwise_int8_case(rng, 37, 256, 4096, 64, true, false);
    test_groupwise_int8_case(rng, 130, 384, 4096, 128, true, false);
    test_groupwise_int8_case(rng, 576, 256, 4096, 64, false, false);
    test_groupwise_int8_case(rng, 4, 64, 128, 64, false, true);
    test_groupwise_int8_case(rng, 4, 64, 128, 128, false, true);
    test_swiglu_quantize(rng);
    test_vidu_rope_and_adaln(rng);
    test_norm_additions_and_neox_rope(rng);
    vram.check_clean("vidu_w8a8_rope");
  });
}
