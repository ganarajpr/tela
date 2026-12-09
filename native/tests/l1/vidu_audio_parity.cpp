#include "check.h"
#include "test_gpu_utils.h"

#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/os.h"
#include "core/safetensors.h"
#include "kernels/conv/conv1d.h"
#include "kernels/norm/norm.h"
#include "l1/vidu_synth_fixtures.h"
#include "models/vidu_s3/dac_vae.h"
#include "models/vidu_s3/wav2vec.h"
#include "nn/ctx.h"
#include "synth_safetensors.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

using namespace h3;

namespace {

using test_gpu::DeviceBuf;
using test_gpu::Rng;
using test_gpu::compare_parity;
using test_gpu::rand_f32;

std::vector<float> pack_seq_host(const std::vector<float>& dense, int streams, int rows, int cols, int pad) {
  const kernels::Seq1d s{nullptr, rows, cols, pad, streams};
  std::vector<float> out(s.floats(), 0.f);
  for (int st = 0; st < streams; ++st) {
    for (int r = 0; r < rows; ++r) {
      const std::size_t dst = (std::size_t(pad) + std::size_t(st) * std::size_t(rows + pad) + std::size_t(r)) * cols;
      const std::size_t src = (std::size_t(st) * std::size_t(rows) + std::size_t(r)) * cols;
      std::copy_n(dense.data() + src, cols, out.data() + dst);
    }
  }
  return out;
}

std::vector<float> unpack_seq_host(const std::vector<float>& padded, int streams, int rows, int cols, int pad) {
  std::vector<float> out(std::size_t(streams) * rows * cols);
  for (int st = 0; st < streams; ++st) {
    for (int r = 0; r < rows; ++r) {
      const std::size_t src = (std::size_t(pad) + std::size_t(st) * std::size_t(rows + pad) + std::size_t(r)) * cols;
      const std::size_t dst = (std::size_t(st) * std::size_t(rows) + std::size_t(r)) * cols;
      std::copy_n(padded.data() + src, cols, out.data() + dst);
    }
  }
  return out;
}

std::vector<double> conv1d_ref_f64(const std::vector<float>& x, int streams, int x_rows, const std::vector<float>& w_pt,
                                   const float* bias, const kernels::Conv1dParams& p, int y_rows,
                                   const std::vector<float>* init_y = nullptr) {
  const int in_g = p.in_ch / p.groups;
  const int out_g = p.out_ch / p.groups;
  std::vector<double> y(std::size_t(streams) * y_rows * p.out_ch, 0.0);
  for (int s = 0; s < streams; ++s) {
    for (int r = 0; r < y_rows; ++r) {
      for (int oc = 0; oc < p.out_ch; ++oc) {
        const int g = oc / out_g;
        double acc = (p.accumulate && init_y) ? double((*init_y)[(std::size_t(s) * y_rows + r) * p.out_ch + oc]) : 0.0;
        if (bias) acc += double(bias[oc]);
        for (int t = 0; t < p.taps; ++t) {
          const int ir = r * p.stride + t * p.dilation - p.pad;
          if (ir < 0 || ir >= x_rows) continue;
          for (int ic = 0; ic < in_g; ++ic) {
            const double xv = double(x[(std::size_t(s) * x_rows + ir) * p.in_ch + g * in_g + ic]);
            const double wv = double(w_pt[(std::size_t(oc) * in_g + ic) * p.taps + t]);
            acc += xv * wv;
          }
        }
        y[(std::size_t(s) * y_rows + r) * p.out_ch + oc] = acc;
      }
    }
  }
  return y;
}

std::vector<double> conv_transpose1d_ref_f64(const std::vector<float>& x, int streams, int x_rows,
                                             const std::vector<float>& w_pt, const float* bias,
                                             const kernels::Conv1dParams& p, int y_rows) {
  std::vector<double> y(std::size_t(streams) * y_rows * p.out_ch, 0.0);
  for (int s = 0; s < streams; ++s) {
    for (int o = 0; o < y_rows; ++o) {
      for (int oc = 0; oc < p.out_ch; ++oc) {
        double acc = bias ? double(bias[oc]) : 0.0;
        for (int t = 0; t < p.taps; ++t) {
          const int num = o + p.pad - t;
          if (num < 0 || (num % p.stride) != 0) continue;
          const int ir = num / p.stride;
          if (ir >= x_rows) continue;
          for (int ic = 0; ic < p.in_ch; ++ic) {
            const double xv = double(x[(std::size_t(s) * x_rows + ir) * p.in_ch + ic]);
            const double wv = double(w_pt[(std::size_t(ic) * p.out_ch + oc) * p.taps + t]);
            acc += xv * wv;
          }
        }
        y[(std::size_t(s) * y_rows + o) * p.out_ch + oc] = acc;
      }
    }
  }
  return y;
}

void test_conv1d_primitives(cudaStream_t stream) {
  Rng rng(0x1337u);
  DeviceBuf<std::byte> ws(std::size_t(8) << 20);

  auto check_conv = [&](int streams, int x_rows, kernels::Conv1dParams p, int pad_halo, bool with_bias) {
    const int y_rows = p.out_rows(x_rows);
    const int in_g = p.in_ch / p.groups;
    const auto x_h = rand_f32(rng, std::size_t(streams) * x_rows * p.in_ch, 0.5);
    const auto w_pt = rand_f32(rng, std::size_t(p.out_ch) * in_g * p.taps, 0.3);
    const auto b_h = rand_f32(rng, std::size_t(p.out_ch), 0.2);
    const auto y0_h = rand_f32(rng, std::size_t(streams) * y_rows * p.out_ch, 0.4);
    std::vector<float> w_pack(w_pt.size());
    kernels::pack_conv1d_weight(w_pt.data(), w_pack.data(), p.out_ch, in_g, p.taps, false);

    DeviceBuf<float> x_d(pack_seq_host(x_h, streams, x_rows, p.in_ch, pad_halo));
    DeviceBuf<float> w_d(w_pack), b_d(b_h);
    DeviceBuf<float> y_d(pack_seq_host(y0_h, streams, y_rows, p.out_ch, 0));
    const kernels::Seq1d xs{x_d.ptr, x_rows, p.in_ch, pad_halo, streams};
    const kernels::Seq1d ys{y_d.ptr, y_rows, p.out_ch, 0, streams};
    kernels::zero_seq1d_halos(xs, stream);
    kernels::conv1d(xs, w_d.ptr, with_bias ? b_d.ptr : nullptr, p, ys, ws.ptr, ws.bytes(), stream);
    const auto got = unpack_seq_host(y_d.download(stream), streams, y_rows, p.out_ch, 0);
    const auto ref = conv1d_ref_f64(x_h, streams, x_rows, w_pt, with_bias ? b_h.data() : nullptr, p, y_rows, &y0_h);
    const auto par = compare_parity(got.data(), ref.data(), ref.size(), true);
    check::require(par.max_abs < 1e-4 && par.rel_l2 < 1e-5, "conv1d parity failed");
  };

  check_conv(2, 41, {16, 12, 7, 2, 3, 9, 1, false, false}, 32, true);
  check_conv(2, 41, {16, 12, 7, 2, 3, 9, 1, true, false}, 32, true);
  check_conv(1, 29, {2, 5, 7, 1, 1, 3, 1, false, false}, 0, true);
  check_conv(1, 19, {64, 64, 128, 1, 1, 64, 16, false, false}, 0, true);
  check_conv(1, 19, {64, 64, 128, 1, 1, 64, 16, true, false}, 0, false);

  auto check_conv_t = [&](int streams, int x_rows, kernels::Conv1dParams p, int pad_halo) {
    const int y_rows = p.transpose_out_rows(x_rows);
    const auto x_h = rand_f32(rng, std::size_t(streams) * x_rows * p.in_ch, 0.5);
    const auto w_pt = rand_f32(rng, std::size_t(p.in_ch) * p.out_ch * p.taps, 0.3);
    const auto b_h = rand_f32(rng, std::size_t(p.out_ch), 0.2);
    std::vector<float> w_pack(w_pt.size());
    kernels::pack_conv1d_weight(w_pt.data(), w_pack.data(), p.out_ch, p.in_ch, p.taps, true);

    DeviceBuf<float> x_d(pack_seq_host(x_h, streams, x_rows, p.in_ch, pad_halo));
    DeviceBuf<float> w_d(w_pack), b_d(b_h);
    DeviceBuf<float> y_d(std::size_t(streams) * y_rows * p.out_ch);
    const kernels::Seq1d xs{x_d.ptr, x_rows, p.in_ch, pad_halo, streams};
    const kernels::Seq1d ys{y_d.ptr, y_rows, p.out_ch, 0, streams};
    kernels::zero_seq1d_halos(xs, stream);
    kernels::conv_transpose1d(xs, w_d.ptr, b_d.ptr, p, ys, ws.ptr, ws.bytes(), stream);
    const auto got = y_d.download(stream);
    const auto ref = conv_transpose1d_ref_f64(x_h, streams, x_rows, w_pt, b_h.data(), p, y_rows);
    const auto par = compare_parity(got.data(), ref.data(), ref.size(), true);
    check::require(par.max_abs < 1e-4 && par.rel_l2 < 1e-5, "conv_transpose1d parity failed");
  };

  check_conv_t(2, 13, {16, 8, 8, 4, 1, 2, 1, false, false}, 16);
  check_conv_t(1, 17, {12, 8, 10, 5, 1, 3, 1, false, false}, 16);
  check_conv_t(1, 11, {3, 5, 6, 3, 1, 2, 1, false, false}, 0);

  for (int cols : {16, 5}) {
    const int rows = 37, streams = 2;
    const auto x_h = rand_f32(rng, std::size_t(streams) * rows * cols, 15.0);
    auto a_h = rand_f32(rng, std::size_t(cols), 1.0, 1.5);
    a_h[0] = 1e-6f;
    DeviceBuf<float> x_d(x_h), a_d(a_h), y_d(x_h.size());
    kernels::snake1d({x_d.ptr, rows, cols, 0, streams}, a_d.ptr, {y_d.ptr, rows, cols, 0, streams}, stream);
    const auto got = y_d.download(stream);
    std::vector<double> ref(x_h.size());
    for (std::size_t i = 0; i < x_h.size(); ++i) {
      const double xv = double(x_h[i]), av = double(a_h[i % std::size_t(cols)]);
      const double sn = std::sin(av * xv);
      ref[i] = xv + sn * sn / (av + 1e-9);
    }
    check::require(compare_parity(got.data(), ref.data(), ref.size(), true).max_abs < 1e-4, "snake1d parity failed");
  }

  {
    const auto x_h = rand_f32(rng, 259, 4.0);
    DeviceBuf<float> d1(x_h), d2(x_h);
    kernels::tanh_f32(d1.ptr, d1.ptr, x_h.size(), stream);
    norm::gelu_exact(d2.ptr, x_h.size(), stream);
    const auto g1 = d1.download(stream), g2 = d2.download(stream);
    std::vector<double> r1(x_h.size()), r2(x_h.size());
    for (std::size_t i = 0; i < x_h.size(); ++i) {
      const double v = double(x_h[i]);
      r1[i] = std::tanh(v);
      r2[i] = 0.5 * v * (1.0 + std::erf(v * 0.70710678118654752440));
    }
    check::require(compare_parity(g1.data(), r1.data(), r1.size(), true).max_abs < 1e-5, "tanh_f32 parity failed");
    check::require(compare_parity(g2.data(), r2.data(), r2.size(), true).max_abs < 1e-5, "norm::gelu_exact failed");
  }

  for (int groups : {16, 4}) {
    const int rows = 73, cols = 16;
    const auto x_h = rand_f32(rng, std::size_t(rows) * cols, 0.5, 1000.0);
    const auto w_h = rand_f32(rng, std::size_t(cols), 0.5, 1.0);
    const auto b_h = rand_f32(rng, std::size_t(cols), 0.2);
    DeviceBuf<float> x_d(x_h), w_d(w_h), b_d(b_h);
    kernels::group_norm_1d_f32(x_d.ptr, w_d.ptr, b_d.ptr, rows, cols, groups, 1e-5f, x_d.ptr, stream);
    const auto got = x_d.download(stream);
    std::vector<double> ref(x_h.size());
    const int cpg = cols / groups;
    for (int g = 0; g < groups; ++g) {
      double sum = 0.0;
      const int n = rows * cpg;
      for (int r = 0; r < rows; ++r)
        for (int j = 0; j < cpg; ++j) sum += double(x_h[std::size_t(r) * cols + g * cpg + j]);
      const double mean = sum / double(n);
      double vs = 0.0;
      for (int r = 0; r < rows; ++r)
        for (int j = 0; j < cpg; ++j) {
          const double d = double(x_h[std::size_t(r) * cols + g * cpg + j]) - mean;
          vs += d * d;
        }
      const double inv = 1.0 / std::sqrt(vs / double(n) + 1e-5);
      for (int r = 0; r < rows; ++r)
        for (int j = 0; j < cpg; ++j) {
          const int c = g * cpg + j;
          ref[std::size_t(r) * cols + c] = (double(x_h[std::size_t(r) * cols + c]) - mean) * inv * w_h[c] + b_h[c];
        }
    }
    check::require(compare_parity(got.data(), ref.data(), ref.size(), true).max_abs < 1e-4, "group_norm_1d failed");
  }

  {
    const int rows = 17, cols = 64;
    const auto x_h = rand_f32(rng, std::size_t(rows) * cols, 2.0, -50.0);
    const auto w_h = rand_f32(rng, std::size_t(cols), 0.4, 1.0);
    DeviceBuf<float> x_d(x_h), w_d(w_h), y_d(x_h.size());
    norm::layer_norm(x_d.ptr, w_d.ptr, nullptr, rows, cols, 1e-5f, y_d.ptr, stream);
    const auto got = y_d.download(stream);
    std::vector<double> ref(x_h.size());
    for (int r = 0; r < rows; ++r) {
      double sum = 0.0;
      for (int c = 0; c < cols; ++c) sum += double(x_h[std::size_t(r) * cols + c]);
      const double mean = sum / double(cols);
      double vs = 0.0;
      for (int c = 0; c < cols; ++c) {
        const double d = double(x_h[std::size_t(r) * cols + c]) - mean;
        vs += d * d;
      }
      const double inv = 1.0 / std::sqrt(vs / double(cols) + 1e-5);
      for (int c = 0; c < cols; ++c)
        ref[std::size_t(r) * cols + c] = (double(x_h[std::size_t(r) * cols + c]) - mean) * inv * w_h[c];
    }
    check::require(compare_parity(got.data(), ref.data(), ref.size(), true).max_abs < 1e-4, "norm::layer_norm failed");
  }

  {
    const int d0 = 4, d1 = 3, d2 = 5;
    auto v = rand_f32(rng, std::size_t(d0) * d1 * d2, 1.0);
    std::fill_n(v.data(), std::size_t(d1) * d2, 0.f);
    const auto g0 = rand_f32(rng, std::size_t(d0), 0.5, 1.0);
    const auto g1 = rand_f32(rng, std::size_t(d1), 0.5, 1.0);
    const auto g2 = rand_f32(rng, std::size_t(d2), 0.5, 1.0);
    std::vector<float> out0(v.size()), out1(v.size()), out2(v.size());
    kernels::weight_norm_fold(g0.data(), v.data(), d0, d1, d2, 0, out0.data());
    kernels::weight_norm_fold(g1.data(), v.data(), d0, d1, d2, 1, out1.data());
    kernels::weight_norm_fold(g2.data(), v.data(), d0, d1, d2, 2, out2.data());
    for (int j = 0; j < d1 * d2; ++j) check::require(out0[std::size_t(j)] == 0.f, "zero norm slice must be 0");
    for (int i1 = 0; i1 < d1; ++i1) {
      double nsq = 0.0;
      for (int i0 = 0; i0 < d0; ++i0)
        for (int i2 = 0; i2 < d2; ++i2) {
          const double val = double(v[(i0 * d1 + i1) * d2 + i2]);
          nsq += val * val;
        }
      const double sc = double(g1[std::size_t(i1)]) / std::sqrt(nsq);
      for (int i0 = 0; i0 < d0; ++i0)
        for (int i2 = 0; i2 < d2; ++i2) {
          const std::size_t idx = (std::size_t(i0) * d1 + i1) * d2 + i2;
          check::require(std::abs(double(out1[idx]) - double(v[idx]) * sc) < 1e-6, "weight_norm_fold dim=1 failed");
        }
    }
    for (int i2 = 0; i2 < d2; ++i2) {
      double nsq = 0.0;
      for (int i0 = 0; i0 < d0; ++i0)
        for (int i1 = 0; i1 < d1; ++i1) nsq += double(v[(i0 * d1 + i1) * d2 + i2]) * double(v[(i0 * d1 + i1) * d2 + i2]);
      const double sc = double(g2[std::size_t(i2)]) / std::sqrt(nsq);
      for (int i0 = 0; i0 < d0; ++i0)
        for (int i1 = 0; i1 < d1; ++i1) {
          const std::size_t idx = (std::size_t(i0) * d1 + i1) * d2 + i2;
          check::require(std::abs(double(out2[idx]) - double(v[idx]) * sc) < 1e-6, "weight_norm_fold dim=2 failed");
        }
    }
  }
}

void test_dac_synthetic(cudaStream_t stream) {
  {
    vidu_s3::DacVae unloaded;
    check::require(!check::error_of([&] { (void)unloaded.encode_scratch_bytes(8000); }).empty(),
                   "unloaded DacVae::encode_scratch_bytes must throw");
    check::require(!check::error_of([&] { (void)unloaded.decode_scratch_bytes(16); }).empty(),
                   "unloaded DacVae::decode_scratch_bytes must throw");
  }

  Rng rng(0xDA01u);
  check::ScratchDir tmp("vidu_dac_syn");
  vidu_synth::write_synth_dac(tmp.dir, rng,
                              {.latent_dim = 8, .d_model = 8, .dec_ch = 32, .strides = {2, 2}, .rates = {2, 2},
                               .norm_latents = true, .mean_val = 0.1f, .var_val = 2.25f});

  auto dac = vidu_s3::DacVae::load(tmp.dir, stream);
  Arena arena;
  arena.resize(std::max(dac->encode_scratch_bytes(8000), dac->decode_scratch_bytes(100)));
  nn::Ctx ctx = nn::Ctx::over(arena.at(0), arena.capacity(), stream);

  const int n_samples = 240;
  const auto pcm48 = rand_f32(rng, std::size_t(n_samples) * 2, 0.4);
  std::vector<float> lat_full(std::size_t(dac->encoder_out_rows(n_samples)) * 8);
  const int tok_full = dac->encode(ctx, pcm48.data(), n_samples, 48000, 2, lat_full.data(), stream);
  check::require(tok_full == 60, "synthetic DAC token count mismatch");

  std::vector<float> lat_chunked(lat_full.size());
  const int tok_ch = dac->encode(ctx, pcm48.data(), n_samples, 48000, 2, lat_chunked.data(), stream, 25, 10);
  check::require(tok_ch == tok_full, "chunked DAC token count mismatch");
  const auto seam = compare_parity(lat_chunked.data() + 10 * 8, lat_full.data() + 10 * 8, 40 * 8, true);
  check::require(seam.rel_l2 < 1e-2, "DAC chunk overlap rel_l2 too high: " + std::to_string(seam.rel_l2));

  {
    const int n_odd = 243;
    const auto pcm_odd = rand_f32(rng, std::size_t(n_odd) * 2, 0.4);
    nn::Ctx m_full = nn::Ctx::measure();
    nn::Ctx m_ch = nn::Ctx::measure();
    const int tok_mf = dac->encode(m_full, nullptr, n_odd, 48000, 2, nullptr, stream);
    const int tok_mc = dac->encode(m_ch, nullptr, n_odd, 48000, 2, nullptr, stream, 25, 10);
    std::vector<float> l_f(std::size_t(tok_mf) * 8), l_c(std::size_t(tok_mc) * 8);
    const int tok_ef = dac->encode(ctx, pcm_odd.data(), n_odd, 48000, 2, l_f.data(), stream);
    const int tok_ec = dac->encode(ctx, pcm_odd.data(), n_odd, 48000, 2, l_c.data(), stream, 25, 10);
    check::require(tok_mf == tok_mc && tok_mf == tok_ef && tok_mf == tok_ec,
                   "DAC measuring vs executing chunked/unchunked token count mismatch");
  }

  const auto pcm44_mono = rand_f32(rng, 220, 0.4);
  const int est44 = int(div_up(std::int64_t(220) * 48000, 44100));
  std::vector<float> lat44(std::size_t(dac->encoder_out_rows(est44)) * 8);
  check::require(dac->encode(ctx, pcm44_mono.data(), 220, 44100, 1, lat44.data(), stream) > 0, "44.1k mono failed");

  std::vector<float> pcm_dec;
  dac->decode(ctx, lat_full.data(), tok_full, pcm_dec, stream);
  check::require(int(pcm_dec.size()) == dac->decoder_out_rows(tok_full) * 2, "DAC decode size mismatch");
  for (float v : pcm_dec) check::require(std::isfinite(v) && std::abs(v) <= 1.0f, "DAC decode out of [-1, 1]");

  const auto mux = vidu_s3::DacVae::prepend_mux_lead(pcm_dec, 2, 2000, 2100);
  check::require(mux.size() == 2100u * 2u && mux[0] == 0.f && mux[3999] == 0.f && mux[4000] == pcm_dec[0],
                 "DAC mux lead mismatch");

  int av_toks = 0;
  const auto av_lat = dac->encode_avatar(ctx, pcm48.data(), n_samples, 48000, 2, 2, stream, &av_toks);
  check::require(av_toks == dac->encoder_out_rows(8000) + 50 && int(av_lat.size()) == av_toks * 8,
                 "encode_avatar shape mismatch");

  check::require(!check::error_of([&] { dac->encode(ctx, pcm48.data(), 0, 48000, 2, lat_full.data(), stream); }).empty(),
                 "0 samples should throw");
  check::require(!check::error_of([&] { dac->encode(ctx, pcm48.data(), 16, 48000, 3, lat_full.data(), stream); }).empty(),
                 "3 channels should throw");

  dac->free_vram(stream);
  check::require(!dac->loaded(), "free_vram did not release weights");
  check::require(!check::error_of([&] { (void)dac->encode_scratch_bytes(8000); }).empty(),
                 "encode_scratch_bytes after free_vram must throw");
  check::require(!check::error_of([&] { (void)dac->decode_scratch_bytes(16); }).empty(),
                 "decode_scratch_bytes after free_vram must throw");
  check::require(!check::error_of([&] { dac->decode(ctx, lat_full.data(), 4, pcm_dec, stream); }).empty(),
                 "decode after free_vram must throw");

  check::ScratchDir bad("vidu_dac_bad");
  check::require(!check::error_of([&] { (void)vidu_s3::DacVae::load(bad.dir, stream); }).empty(), "missing files");
  check::write_text(bad.dir / "model.safetensors", "x");
  nlohmann::json bad_cfg = {
      {"sample_rate", 48000}, {"io_channels", 2}, {"latent_dim", 64}, {"downsampling_ratio", 960},
      {"norm_latents", true},
      {"encoder", {{"in_channels", 2}, {"latent_dim", 128}, {"d_model", 128}, {"strides", {4, 5, 6, 8}}}},
      {"decoder", {{"out_channels", 2}, {"latent_dim", 64}, {"channels", 1536}, {"rates", {8, 6, 5, 4}}}},
      {"latents_mean", std::vector<float>(64, 0.f)}, {"latents_var", std::vector<float>(64, -1.f)},
  };
  check::write_text(bad.dir / "config.json", bad_cfg.dump());
  check::require(!check::error_of([&] { (void)vidu_s3::DacVae::load(bad.dir, stream); }).empty(), "var<=0 must throw");
  bad_cfg["latents_var"] = std::vector<float>(32, 1.f);
  check::write_text(bad.dir / "config.json", bad_cfg.dump());
  check::require(!check::error_of([&] { (void)vidu_s3::DacVae::load(bad.dir, stream); }).empty(), "bad len must throw");
  bad_cfg["latents_var"] = std::vector<float>(64, 1.f);
  bad_cfg["downsampling_ratio"] = 959;
  check::write_text(bad.dir / "config.json", bad_cfg.dump());
  check::require(!check::error_of([&] { (void)vidu_s3::DacVae::load(bad.dir, stream); }).empty(),
                 "downsampling_ratio != prod(enc_strides) must throw");
}

struct SyntheticW2vWeights {
  static constexpr int k_h = 64;
  static constexpr int k_inter = 128;
  static constexpr int k_c0 = 16;
  static constexpr int k_pos_k = 8;
  static constexpr int k_pos_g = 4;
  static constexpr double k_ln_eps = 1e-5;

  bool stable_ln = false;
  bool feat_norm_is_layer = false;
  bool conv_bias = false;
  std::vector<int> conv_kernel = {10, 3};
  std::vector<int> conv_stride = {5, 2};
  std::vector<float> conv_w[2];
  std::vector<float> conv_b[2];
  std::vector<float> conv_norm_w[2];
  std::vector<float> conv_norm_b[2];
  std::vector<float> fp_ln_w, fp_ln_b, fp_proj_w, fp_proj_b;
  std::vector<float> pos_g, pos_v, pos_b;
  std::vector<float> enc_ln_w, enc_ln_b;
  std::vector<float> q_w, q_b, k_w, k_b, v_w, v_b, out_w, out_b;
  std::vector<float> el_ln_w, el_ln_b, fc1_w, fc1_b, fc2_w, fc2_b, el_final_ln_w, el_final_ln_b;
};

std::vector<double> layer_norm_f64(const std::vector<double>& x, const std::vector<float>& w,
                                   const std::vector<float>& b, int rows, int cols, double eps) {
  std::vector<double> y(x.size());
  for (int r = 0; r < rows; ++r) {
    double sum = 0.0;
    for (int c = 0; c < cols; ++c) sum += x[std::size_t(r) * cols + c];
    const double mean = sum / double(cols);
    double vs = 0.0;
    for (int c = 0; c < cols; ++c) {
      const double d = x[std::size_t(r) * cols + c] - mean;
      vs += d * d;
    }
    const double inv = 1.0 / std::sqrt(vs / double(cols) + eps);
    for (int c = 0; c < cols; ++c) {
      const std::size_t off = std::size_t(r) * cols + c;
      y[off] = (x[off] - mean) * inv * double(w[std::size_t(c)]) + double(b[std::size_t(c)]);
    }
  }
  return y;
}

std::vector<double> linear_f64(const std::vector<double>& x, const std::vector<float>& w, const std::vector<float>& b,
                               int rows, int out_c, int in_c) {
  std::vector<double> y(std::size_t(rows) * out_c, 0.0);
  for (int r = 0; r < rows; ++r) {
    for (int o = 0; o < out_c; ++o) {
      double acc = double(b[std::size_t(o)]);
      for (int i = 0; i < in_c; ++i) {
        acc += x[std::size_t(r) * in_c + i] * double(w[std::size_t(o) * in_c + i]);
      }
      y[std::size_t(r) * out_c + o] = acc;
    }
  }
  return y;
}

void gelu_exact_inplace_f64(std::vector<double>& x) {
  constexpr double k_inv_sqrt2 = 0.70710678118654752440;
  for (double& v : x) v = 0.5 * v * (1.0 + std::erf(v * k_inv_sqrt2));
}

std::vector<double> wav2vec_ref_f64(const SyntheticW2vWeights& w, const std::vector<float>& pcm16, int target_len) {
  constexpr int k_h = SyntheticW2vWeights::k_h;
  constexpr int k_inter = SyntheticW2vWeights::k_inter;
  constexpr int k_c0 = SyntheticW2vWeights::k_c0;
  constexpr int k_pos_k = SyntheticW2vWeights::k_pos_k;
  constexpr int k_pos_g = SyntheticW2vWeights::k_pos_g;

  const int padded = vidu_s3::Wav2Vec2::padded_audio_len(int(pcm16.size()), target_len, w.conv_kernel, w.conv_stride);
  std::vector<double> cur(std::size_t(padded), 0.0);
  for (std::size_t i = 0; i < pcm16.size(); ++i) cur[i] = double(pcm16[i]);

  double sum = 0.0;
  for (double v : cur) sum += v;
  const double mean = sum / double(cur.size());
  double vs = 0.0;
  for (double v : cur) {
    const double d = v - mean;
    vs += d * d;
  }
  const double inv_std = 1.0 / std::sqrt(vs / double(cur.size()) + 1e-7);
  for (double& v : cur) v = (v - mean) * inv_std;

  int rows = padded;
  for (int i = 0; i < 2; ++i) {
    const int in_ch = (i == 0) ? 1 : k_c0;
    const int k = w.conv_kernel[std::size_t(i)];
    const int s = w.conv_stride[std::size_t(i)];
    const int next_rows = (rows - k) / s + 1;
    std::vector<double> nxt(std::size_t(next_rows) * k_c0, 0.0);
    for (int r = 0; r < next_rows; ++r) {
      for (int oc = 0; oc < k_c0; ++oc) {
        double acc = w.conv_bias ? double(w.conv_b[i][std::size_t(oc)]) : 0.0;
        for (int t = 0; t < k; ++t) {
          for (int ic = 0; ic < in_ch; ++ic) {
            acc += cur[std::size_t(r * s + t) * in_ch + ic] * double(w.conv_w[i][(std::size_t(oc) * in_ch + ic) * k + t]);
          }
        }
        nxt[std::size_t(r) * k_c0 + oc] = acc;
      }
    }
    if (w.feat_norm_is_layer) {
      nxt = layer_norm_f64(nxt, w.conv_norm_w[i], w.conv_norm_b[i], next_rows, k_c0, 1e-5);
    } else if (i == 0) {
      for (int c = 0; c < k_c0; ++c) {
        double csum = 0.0;
        for (int r = 0; r < next_rows; ++r) csum += nxt[std::size_t(r) * k_c0 + c];
        const double cmean = csum / double(next_rows);
        double cvs = 0.0;
        for (int r = 0; r < next_rows; ++r) {
          const double d = nxt[std::size_t(r) * k_c0 + c] - cmean;
          cvs += d * d;
        }
        const double cinv = 1.0 / std::sqrt(cvs / double(next_rows) + 1e-5);
        for (int r = 0; r < next_rows; ++r) {
          double& slot = nxt[std::size_t(r) * k_c0 + c];
          slot = (slot - cmean) * cinv * double(w.conv_norm_w[0][std::size_t(c)]) +
                 double(w.conv_norm_b[0][std::size_t(c)]);
        }
      }
    }
    gelu_exact_inplace_f64(nxt);
    cur = std::move(nxt);
    rows = next_rows;
  }

  const int seq_len = rows;
  const auto fp_norm = layer_norm_f64(cur, w.fp_ln_w, w.fp_ln_b, seq_len, k_c0, SyntheticW2vWeights::k_ln_eps);
  std::vector<double> h = linear_f64(fp_norm, w.fp_proj_w, w.fp_proj_b, seq_len, k_h, k_c0);

  const int in_g = k_h / k_pos_g;
  std::vector<float> pos_w(w.pos_v.size());
  kernels::weight_norm_fold(w.pos_g.data(), w.pos_v.data(), k_h, in_g, k_pos_k, 2, pos_w.data());
  std::vector<float> h_f32(h.size());
  for (std::size_t i = 0; i < h.size(); ++i) h_f32[i] = float(h[i]);
  auto pos = conv1d_ref_f64(h_f32, 1, seq_len, pos_w, w.pos_b.data(),
                            {k_h, k_h, k_pos_k, 1, 1, k_pos_k / 2, k_pos_g, false, false}, seq_len);
  gelu_exact_inplace_f64(pos);
  for (std::size_t i = 0; i < h.size(); ++i) h[i] += pos[i];

  if (!w.stable_ln) h = layer_norm_f64(h, w.enc_ln_w, w.enc_ln_b, seq_len, k_h, SyntheticW2vWeights::k_ln_eps);

  const auto attn_in =
      w.stable_ln ? layer_norm_f64(h, w.el_ln_w, w.el_ln_b, seq_len, k_h, SyntheticW2vWeights::k_ln_eps) : h;
  const auto q = linear_f64(attn_in, w.q_w, w.q_b, seq_len, k_h, k_h);
  const auto k = linear_f64(attn_in, w.k_w, w.k_b, seq_len, k_h, k_h);
  const auto v = linear_f64(attn_in, w.v_w, w.v_b, seq_len, k_h, k_h);
  std::vector<double> attn(std::size_t(seq_len) * k_h, 0.0);
  const double scale = 1.0 / std::sqrt(double(k_h));
  for (int i = 0; i < seq_len; ++i) {
    std::vector<double> scores(static_cast<std::size_t>(seq_len), 0.0);
    double mx = -1e300;
    for (int j = 0; j < seq_len; ++j) {
      double dot = 0.0;
      for (int d = 0; d < k_h; ++d) dot += q[std::size_t(i) * k_h + d] * k[std::size_t(j) * k_h + d];
      scores[std::size_t(j)] = dot * scale;
      mx = std::max(mx, scores[std::size_t(j)]);
    }
    double denom = 0.0;
    for (double& sc : scores) {
      sc = std::exp(sc - mx);
      denom += sc;
    }
    for (int j = 0; j < seq_len; ++j) {
      const double p = scores[std::size_t(j)] / denom;
      for (int d = 0; d < k_h; ++d) attn[std::size_t(i) * k_h + d] += p * v[std::size_t(j) * k_h + d];
    }
  }
  const auto proj = linear_f64(attn, w.out_w, w.out_b, seq_len, k_h, k_h);
  for (std::size_t i = 0; i < h.size(); ++i) h[i] += proj[i];

  if (!w.stable_ln) {
    h = layer_norm_f64(h, w.el_ln_w, w.el_ln_b, seq_len, k_h, SyntheticW2vWeights::k_ln_eps);
    auto ff = linear_f64(h, w.fc1_w, w.fc1_b, seq_len, k_inter, k_h);
    gelu_exact_inplace_f64(ff);
    const auto ff2 = linear_f64(ff, w.fc2_w, w.fc2_b, seq_len, k_h, k_inter);
    for (std::size_t i = 0; i < h.size(); ++i) h[i] += ff2[i];
    h = layer_norm_f64(h, w.el_final_ln_w, w.el_final_ln_b, seq_len, k_h, SyntheticW2vWeights::k_ln_eps);
  } else {
    const auto ff_in = layer_norm_f64(h, w.el_final_ln_w, w.el_final_ln_b, seq_len, k_h, SyntheticW2vWeights::k_ln_eps);
    auto ff = linear_f64(ff_in, w.fc1_w, w.fc1_b, seq_len, k_inter, k_h);
    gelu_exact_inplace_f64(ff);
    const auto ff2 = linear_f64(ff, w.fc2_w, w.fc2_b, seq_len, k_h, k_inter);
    for (std::size_t i = 0; i < h.size(); ++i) h[i] += ff2[i];
    h = layer_norm_f64(h, w.enc_ln_w, w.enc_ln_b, seq_len, k_h, SyntheticW2vWeights::k_ln_eps);
  }

  h.resize(std::size_t(target_len) * k_h);
  return h;
}

SyntheticW2vWeights build_synthetic_wav2vec(const std::filesystem::path& dir, Rng& rng, bool stable_ln,
                                            bool feat_norm_is_layer, bool conv_bias, bool with_prefix) {
  SyntheticW2vWeights w{};
  w.stable_ln = stable_ln;
  w.feat_norm_is_layer = feat_norm_is_layer;
  w.conv_bias = conv_bias;
  constexpr int k_h = SyntheticW2vWeights::k_h;
  constexpr int k_inter = SyntheticW2vWeights::k_inter;
  constexpr int k_c0 = SyntheticW2vWeights::k_c0;
  constexpr int k_pos_k = SyntheticW2vWeights::k_pos_k;
  constexpr int k_pos_g = SyntheticW2vWeights::k_pos_g;

  nlohmann::json cfg = {
      {"hidden_size", k_h}, {"num_hidden_layers", 1}, {"num_attention_heads", 1}, {"intermediate_size", k_inter},
      {"conv_dim", {k_c0, k_c0}}, {"conv_kernel", {10, 3}}, {"conv_stride", {5, 2}}, {"conv_bias", conv_bias},
      {"feat_extract_norm", feat_norm_is_layer ? "layer" : "group"}, {"num_conv_pos_embeddings", k_pos_k},
      {"num_conv_pos_embedding_groups", k_pos_g}, {"layer_norm_eps", 1e-5},
      {"do_stable_layer_norm", stable_ln},
  };
  check::write_text(dir / "config.json", cfg.dump(2));

  test_synth::StBuilder tb;
  const std::string pfx = with_prefix ? "wav2vec2." : "";
  w.conv_w[0] = rand_f32(rng, k_c0 * 10, 0.2);
  w.conv_w[1] = rand_f32(rng, k_c0 * k_c0 * 3, 0.15);
  tb.add_f32(pfx + "feature_extractor.conv_layers.0.conv.weight", {k_c0, 1, 10}, w.conv_w[0]);
  tb.add_f32(pfx + "feature_extractor.conv_layers.1.conv.weight", {k_c0, k_c0, 3}, w.conv_w[1]);
  if (conv_bias) {
    for (int i = 0; i < 2; ++i) {
      w.conv_b[i] = rand_f32(rng, k_c0, 0.08);
      tb.add_f32(pfx + "feature_extractor.conv_layers." + std::to_string(i) + ".conv.bias", {k_c0}, w.conv_b[i]);
    }
  }
  w.conv_norm_w[0] = rand_f32(rng, k_c0, 0.25, 1.0);
  w.conv_norm_b[0] = rand_f32(rng, k_c0, 0.08);
  tb.add_f32(pfx + "feature_extractor.conv_layers.0.layer_norm.weight", {k_c0}, w.conv_norm_w[0]);
  tb.add_f32(pfx + "feature_extractor.conv_layers.0.layer_norm.bias", {k_c0}, w.conv_norm_b[0]);
  if (feat_norm_is_layer) {
    w.conv_norm_w[1] = rand_f32(rng, k_c0, 0.25, 1.0);
    w.conv_norm_b[1] = rand_f32(rng, k_c0, 0.08);
    tb.add_f32(pfx + "feature_extractor.conv_layers.1.layer_norm.weight", {k_c0}, w.conv_norm_w[1]);
    tb.add_f32(pfx + "feature_extractor.conv_layers.1.layer_norm.bias", {k_c0}, w.conv_norm_b[1]);
  }

  w.fp_ln_w = rand_f32(rng, k_c0, 0.25, 1.0);
  w.fp_ln_b = rand_f32(rng, k_c0, 0.08);
  w.fp_proj_w = rand_f32(rng, k_h * k_c0, 0.15);
  w.fp_proj_b = rand_f32(rng, k_h, 0.05);
  tb.add_f32(pfx + "feature_projection.layer_norm.weight", {k_c0}, w.fp_ln_w);
  tb.add_f32(pfx + "feature_projection.layer_norm.bias", {k_c0}, w.fp_ln_b);
  tb.add_f32(pfx + "feature_projection.projection.weight", {k_h, k_c0}, w.fp_proj_w);
  tb.add_f32(pfx + "feature_projection.projection.bias", {k_h}, w.fp_proj_b);

  const int in_g = k_h / k_pos_g;
  w.pos_v = rand_f32(rng, std::size_t(k_h) * in_g * k_pos_k, 0.15);
  w.pos_g.resize(k_pos_k);
  for (float& x : w.pos_g) x = float(0.2 + 0.3 * rng.uniform());
  w.pos_b = rand_f32(rng, k_h, 0.05);
  const std::string pos_pfx = pfx + "encoder.pos_conv_embed.conv";
  if (stable_ln) {
    tb.add_f32(pos_pfx + ".parametrizations.weight.original0", {1, 1, k_pos_k}, w.pos_g);
    tb.add_f32(pos_pfx + ".parametrizations.weight.original1", {k_h, in_g, k_pos_k}, w.pos_v);
  } else {
    tb.add_f32(pos_pfx + ".weight_g", {1, 1, k_pos_k}, w.pos_g);
    tb.add_f32(pos_pfx + ".weight_v", {k_h, in_g, k_pos_k}, w.pos_v);
  }
  tb.add_f32(pos_pfx + ".bias", {k_h}, w.pos_b);

  w.enc_ln_w = rand_f32(rng, k_h, 0.25, 1.0);
  w.enc_ln_b = rand_f32(rng, k_h, 0.08);
  tb.add_f32(pfx + "encoder.layer_norm.weight", {k_h}, w.enc_ln_w);
  tb.add_f32(pfx + "encoder.layer_norm.bias", {k_h}, w.enc_ln_b);

  const std::string lp = pfx + "encoder.layers.0.";
  w.q_w = rand_f32(rng, k_h * k_h, 0.1);
  w.q_b = rand_f32(rng, k_h, 0.02);
  w.k_w = rand_f32(rng, k_h * k_h, 0.1);
  w.k_b = rand_f32(rng, k_h, 0.02);
  w.v_w = rand_f32(rng, k_h * k_h, 0.1);
  w.v_b = rand_f32(rng, k_h, 0.02);
  w.out_w = rand_f32(rng, k_h * k_h, 0.1);
  w.out_b = rand_f32(rng, k_h, 0.02);
  tb.add_f32(lp + "attention.q_proj.weight", {k_h, k_h}, w.q_w);
  tb.add_f32(lp + "attention.q_proj.bias", {k_h}, w.q_b);
  tb.add_f32(lp + "attention.k_proj.weight", {k_h, k_h}, w.k_w);
  tb.add_f32(lp + "attention.k_proj.bias", {k_h}, w.k_b);
  tb.add_f32(lp + "attention.v_proj.weight", {k_h, k_h}, w.v_w);
  tb.add_f32(lp + "attention.v_proj.bias", {k_h}, w.v_b);
  tb.add_f32(lp + "attention.out_proj.weight", {k_h, k_h}, w.out_w);
  tb.add_f32(lp + "attention.out_proj.bias", {k_h}, w.out_b);

  w.el_ln_w = rand_f32(rng, k_h, 0.25, 1.0);
  w.el_ln_b = rand_f32(rng, k_h, 0.08);
  w.fc1_w = rand_f32(rng, k_inter * k_h, 0.1);
  w.fc1_b = rand_f32(rng, k_inter, 0.02);
  w.fc2_w = rand_f32(rng, k_h * k_inter, 0.1);
  w.fc2_b = rand_f32(rng, k_h, 0.02);
  w.el_final_ln_w = rand_f32(rng, k_h, 0.25, 1.0);
  w.el_final_ln_b = rand_f32(rng, k_h, 0.08);
  tb.add_f32(lp + "layer_norm.weight", {k_h}, w.el_ln_w);
  tb.add_f32(lp + "layer_norm.bias", {k_h}, w.el_ln_b);
  tb.add_f32(lp + "feed_forward.intermediate_dense.weight", {k_inter, k_h}, w.fc1_w);
  tb.add_f32(lp + "feed_forward.intermediate_dense.bias", {k_inter}, w.fc1_b);
  tb.add_f32(lp + "feed_forward.output_dense.weight", {k_h, k_inter}, w.fc2_w);
  tb.add_f32(lp + "feed_forward.output_dense.bias", {k_h}, w.fc2_b);
  tb.add_f32(lp + "final_layer_norm.weight", {k_h}, w.el_final_ln_w);
  tb.add_f32(lp + "final_layer_norm.bias", {k_h}, w.el_final_ln_b);
  if (with_prefix) tb.add_f32("lm_head.weight", {32, k_h}, rand_f32(rng, 32 * k_h, 0.1));
  tb.write(dir / "model.safetensors");
  return w;
}

void test_wav2vec_synthetic(cudaStream_t stream) {
  {
    vidu_s3::Wav2Vec2 unloaded;
    check::require(!check::error_of([&] { (void)unloaded.scratch_bytes(9600, 48000); }).empty(),
                   "unloaded Wav2Vec2::scratch_bytes must throw");
  }

  const std::vector<int> prod_k = {10, 3, 3, 3, 3, 2, 2};
  const std::vector<int> prod_s = {5, 2, 2, 2, 2, 2, 2};
  check::require(vidu_s3::Wav2Vec2::feature_output_len(0, prod_k, prod_s) == 0, "len 0");
  check::require(vidu_s3::Wav2Vec2::feature_output_len(399, prod_k, prod_s) == 0, "len 399");
  check::require(vidu_s3::Wav2Vec2::feature_output_len(400, prod_k, prod_s) == 1, "len 400");
  check::require(vidu_s3::Wav2Vec2::feature_output_len(16000, {}, {}) == 0, "empty feature_output_len");
  check::require(vidu_s3::Wav2Vec2::feature_output_len(16000, prod_k, std::vector<int>{5}) == 0,
                 "mismatched feature_output_len");
  check::require(vidu_s3::Wav2Vec2::feature_output_len(16000, std::vector<int>{10}, std::vector<int>{0}) == 0,
                 "zero stride feature_output_len");
  check::require(vidu_s3::Wav2Vec2::padded_audio_len(100, 1, prod_k, prod_s) == 400, "pad 100->400");
  check::require(vidu_s3::Wav2Vec2::padded_audio_len(16000, 50, prod_k, prod_s) == 16080, "pad 16000->16080");
  check::require(vidu_s3::Wav2Vec2::feature_output_len(16080, prod_k, prod_s) == 50, "feat(16080)==50");
  check::require(vidu_s3::Wav2Vec2::feature_output_len(16079, prod_k, prod_s) == 49, "feat(16079)==49");

  check::require(!check::error_of([&] { (void)vidu_s3::Wav2Vec2::padded_audio_len(100, 1, {}, {}); }).empty(),
                 "empty padded_audio_len must throw");
  check::require(!check::error_of([&] {
                   const std::vector<int> k = {10, 3}, s = {5};
                   (void)vidu_s3::Wav2Vec2::padded_audio_len(100, 1, k, s);
                 }).empty(),
                 "mismatched padded_audio_len must throw");
  check::require(!check::error_of([&] {
                   const std::vector<int> k = {10, 0}, s = {5, 2};
                   (void)vidu_s3::Wav2Vec2::padded_audio_len(100, 1, k, s);
                 }).empty(),
                 "non-positive kernel in padded_audio_len must throw");
  check::require(!check::error_of([&] {
                   const std::vector<int> k = {10, 3}, s = {5, 0};
                   (void)vidu_s3::Wav2Vec2::padded_audio_len(100, 1, k, s);
                 }).empty(),
                 "non-positive stride in padded_audio_len must throw");
  check::require(!check::error_of([&] { (void)vidu_s3::Wav2Vec2::padded_audio_len(-1, 1, prod_k, prod_s); }).empty(),
                 "negative num_samples in padded_audio_len must throw");

  Rng rng(0x22ECu);
  struct W2vCase {
    bool stable_ln;
    bool feat_norm_is_layer;
    bool conv_bias;
    bool with_prefix;
    const char* name;
  };
  const W2vCase cases[2] = {
      {false, false, false, true, "vidu_w2v_group_post"},
      {true, true, true, false, "vidu_w2v_layer_pre"},
  };
  for (const W2vCase& tc : cases) {
    check::ScratchDir tmp(tc.name);
    const SyntheticW2vWeights syn =
        build_synthetic_wav2vec(tmp.dir, rng, tc.stable_ln, tc.feat_norm_is_layer, tc.conv_bias, tc.with_prefix);
    auto w2v = vidu_s3::Wav2Vec2::load(tmp.dir, stream);
    check::require(w2v->config().do_stable_layer_norm == tc.stable_ln, "do_stable_layer_norm mismatch");
    check::require(w2v->config().feat_extract_norm_is_layer == tc.feat_norm_is_layer, "feat_extract_norm mismatch");
    check::require(w2v->config().conv_bias == tc.conv_bias, "conv_bias mismatch");

    Arena arena;
    arena.resize(w2v->scratch_bytes(9600, 48000));
    nn::Ctx ctx = nn::Ctx::over(arena.at(0), arena.capacity(), stream);

    const auto pcm48 = rand_f32(rng, 9600u * 2u, 0.3);
    DeviceBuf<__nv_bfloat16> out_d(10 * 64);
    int toks = 0;
    w2v->encode(ctx, pcm48.data(), 9600, 48000, 2, out_d.ptr, &toks, stream);
    check::require(toks == 10, "0.2s audio must yield 10 tokens");
    const auto h1 = test_gpu::to_f32(out_d.download(stream));
    double norm2 = 0.0;
    for (float v : h1) {
      check::require(std::isfinite(v), "wav2vec produced non-finite value");
      norm2 += double(v) * double(v);
    }
    check::require(norm2 > 1e-4, "wav2vec output unexpectedly zero");

    w2v->encode(ctx, pcm48.data(), 9600, 48000, 2, out_d.ptr, &toks, stream);
    const auto h2 = test_gpu::to_f32(out_d.download(stream));
    check::require(compare_parity(h1.data(), h2.data(), h1.size()).max_abs == 0.0, "wav2vec non-deterministic");

    const auto pcm44 = rand_f32(rng, 8820, 0.3);
    int toks44 = 0;
    w2v->encode(ctx, pcm44.data(), 8820, 44100, 1, out_d.ptr, &toks44, stream);
    check::require(toks44 == 10, "44.1k mono 0.2s must yield 10 tokens");

    const auto pcm16 = rand_f32(rng, 3200, 0.3);
    int toks16 = 0;
    w2v->encode(ctx, pcm16.data(), 3200, 16000, 1, out_d.ptr, &toks16, stream);
    check::require(toks16 == 10, "16k mono 0.2s must yield 10 tokens");
    const auto got16 = test_gpu::to_f32(out_d.download(stream));
    const auto ref16 = wav2vec_ref_f64(syn, pcm16, toks16);
    const auto par16 = compare_parity(got16.data(), ref16.data(), ref16.size(), true);
    check::require(par16.cosine > 0.999 && par16.max_abs < 0.05,
                   std::string(tc.name) + " CPU FP64 oracle mismatch: cos=" + std::to_string(par16.cosine) +
                       " max_abs=" + std::to_string(par16.max_abs));

    check::require(!check::error_of([&] { w2v->encode(ctx, pcm48.data(), 0, 16000, 1, out_d.ptr, &toks, stream); }).empty(),
                   "0 samples should throw");
    w2v->free_vram(stream);
    check::require(!check::error_of([&] { (void)w2v->scratch_bytes(9600, 48000); }).empty(),
                   "scratch_bytes after free_vram must throw");
    check::require(!check::error_of([&] { w2v->encode(ctx, pcm48.data(), 9600, 48000, 2, out_d.ptr, &toks, stream); }).empty(),
                   "encode after free_vram must throw");
  }
}

void test_dac_real_checkpoint(cudaStream_t stream) {
  const std::string dir = os::env_var("DAC_VAE_DIR");
  if (dir.empty()) return;
  auto dac = vidu_s3::DacVae::load(dir, stream);
  Arena arena;
  arena.resize(std::max(dac->encode_scratch_bytes(48000), dac->decode_scratch_bytes(25)));
  nn::Ctx ctx = nn::Ctx::over(arena.at(0), arena.capacity(), stream);

  std::vector<float> pcm(48000u * 2u);
  for (int i = 0; i < 48000; ++i) {
    const float v = 0.25f * std::sin(2.f * 3.14159265f * 440.f * float(i) / 48000.f);
    pcm[std::size_t(i) * 2u] = v;
    pcm[std::size_t(i) * 2u + 1u] = 0.8f * v;
  }
  int total_toks = 0;
  const auto av = dac->encode_avatar(ctx, pcm.data(), 48000, 48000, 2, 2, stream, &total_toks);
  check::require(total_toks == 58 && av.size() == 58u * 64u, "real DAC avatar token count mismatch");
  for (float v : av) check::require(std::isfinite(v), "real DAC avatar latent non-finite");

  std::vector<float> decoded;
  dac->decode(ctx, av.data() + 8u * 64u, 25, decoded, stream);
  check::require(decoded.size() == 23996u * 2u, "real DAC 25-tok decode length mismatch");
  for (float v : decoded) check::require(std::isfinite(v) && std::abs(v) <= 1.0f, "real DAC decode out of range");
  dac->free_vram(stream);
  std::printf("DAC_VAE_DIR real checkpoint ok (58 avatar toks, 23996 stereo samples)\n");
}

}

int main() {
  return test_gpu::run("vidu_audio_parity", [] {
    test_gpu::VramScope vram;
    gpu::Stream stream = gpu::Stream::create();
    test_conv1d_primitives(stream);
    test_dac_synthetic(stream);
    test_wav2vec_synthetic(stream);
    test_dac_real_checkpoint(stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    vram.check_clean("vidu_audio_parity");
  });
}
