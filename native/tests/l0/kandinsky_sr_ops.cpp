#include "check.h"

#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "models/kandinsky_sr/config.h"
#include "models/kandinsky_sr/kernels/ops.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

using check::rel_l2;
using check::require;
using namespace h3;
using namespace h3::models::kandinsky_sr;

__nv_bfloat16 f32_to_bf16(float v) { return __float2bfloat16(v); }
float bf16_to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }

void test_qk_rmsnorm_rope(int head_dim, cudaStream_t stream) {
  const int t = 1, gh = 4, gw = 4;
  const int rows = t * gh * gw;
  const int heads = 4;
  const int d = heads * head_dim;
  const int rope_axes[3] = {head_dim == 128 ? 32 : 16, head_dim == 128 ? 48 : 24, head_dim == 128 ? 48 : 24};
  const float rope_scale[3] = {1.f, 1.f, 1.f};

  std::vector<float2> h_rope;
  ops::build_rope_3d_host(t, gh, gw, rope_axes, rope_scale, h_rope);

  std::vector<__nv_bfloat16> h_qkv(std::size_t(rows) * 3 * d);
  std::vector<__nv_bfloat16> h_qw(static_cast<std::size_t>(head_dim));
  std::vector<__nv_bfloat16> h_kw(static_cast<std::size_t>(head_dim));
  for (std::size_t i = 0; i < h_qkv.size(); ++i)
    h_qkv[i] = f32_to_bf16(std::sin(float(i) * 0.13f) * 1.7f);
  for (int i = 0; i < head_dim; ++i) {
    h_qw[static_cast<std::size_t>(i)] = f32_to_bf16(0.8f + 0.01f * float(i));
    h_kw[static_cast<std::size_t>(i)] = f32_to_bf16(1.1f - 0.005f * float(i));
  }

  std::vector<double> ref_qkv(h_qkv.size());
  for (std::size_t i = 0; i < h_qkv.size(); ++i) ref_qkv[i] = double(bf16_to_f32(h_qkv[i]));

  const double eps = double(std::numeric_limits<float>::epsilon());
  for (int r = 0; r < rows; ++r) {
    for (int h = 0; h < heads; ++h) {
      for (int is_k = 0; is_k < 2; ++is_k) {
        const std::size_t base = std::size_t(r) * 3 * d + std::size_t(is_k) * d + std::size_t(h) * head_dim;
        const auto& w = is_k ? h_kw : h_qw;
        double sum_sq = 0.0;
        for (int i = 0; i < head_dim; ++i) sum_sq += ref_qkv[base + i] * ref_qkv[base + i];
        const double inv = 1.0 / std::sqrt(sum_sq / double(head_dim) + eps);
        std::vector<double> normed(static_cast<std::size_t>(head_dim));
        for (int i = 0; i < head_dim; ++i) {
          normed[static_cast<std::size_t>(i)] =
              double(bf16_to_f32(f32_to_bf16(float(ref_qkv[base + i] * inv * double(bf16_to_f32(w[i]))))));
        }
        for (int p = 0; p < head_dim / 2; ++p) {
          const float2 cs = h_rope[std::size_t(r) * (head_dim / 2) + p];
          const double x0 = normed[static_cast<std::size_t>(2 * p)];
          const double x1 = normed[static_cast<std::size_t>(2 * p + 1)];
          ref_qkv[base + 2 * p] = double(cs.x) * x0 - double(cs.y) * x1;
          ref_qkv[base + 2 * p + 1] = double(cs.y) * x0 + double(cs.x) * x1;
        }
      }
    }
  }

  Arena d_qkv, d_qw, d_kw, d_rope;
  d_qkv.resize(h_qkv.size() * sizeof(__nv_bfloat16));
  d_qw.resize(h_qw.size() * sizeof(__nv_bfloat16));
  d_kw.resize(h_kw.size() * sizeof(__nv_bfloat16));
  d_rope.resize(h_rope.size() * sizeof(float2));
  CUDA_CHECK(cudaMemcpyAsync(d_qkv.at(0), h_qkv.data(), d_qkv.capacity(), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_qw.at(0), h_qw.data(), d_qw.capacity(), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_kw.at(0), h_kw.data(), d_kw.capacity(), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_rope.at(0), h_rope.data(), d_rope.capacity(), cudaMemcpyHostToDevice, stream));

  auto* q_ptr = reinterpret_cast<__nv_bfloat16*>(d_qkv.at(0));
  ops::qk_rmsnorm_interleaved_rope_3d(q_ptr, q_ptr + d, 3 * d, 3 * d,
                                      reinterpret_cast<const __nv_bfloat16*>(d_qw.at(0)),
                                      reinterpret_cast<const __nv_bfloat16*>(d_kw.at(0)),
                                      reinterpret_cast<const float2*>(d_rope.at(0)), rows, heads, head_dim, stream);
  std::vector<__nv_bfloat16> got(h_qkv.size());
  CUDA_CHECK(cudaMemcpyAsync(got.data(), d_qkv.at(0), d_qkv.capacity(), cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);

  const double err = rel_l2(got, ref_qkv);
  require(err < 6e-3, "qk_rmsnorm_interleaved_rope_3d rel_l2 too high: " + std::to_string(err));
}

void test_add_row_and_patchify(cudaStream_t stream) {
  const int rows = 16, cols = 64;
  std::vector<__nv_bfloat16> h_x(std::size_t(rows) * cols);
  std::vector<float> h_b(static_cast<std::size_t>(cols));
  std::vector<double> ref(h_x.size());
  for (int c = 0; c < cols; ++c) h_b[static_cast<std::size_t>(c)] = 0.25f * std::cos(float(c));
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) {
      const std::size_t i = std::size_t(r) * cols + c;
      h_x[i] = f32_to_bf16(0.5f * std::sin(float(i)));
      ref[i] = double(bf16_to_f32(h_x[i])) + double(h_b[static_cast<std::size_t>(c)]);
    }
  }
  Arena d_x, d_b;
  d_x.resize(h_x.size() * sizeof(__nv_bfloat16));
  d_b.resize(h_b.size() * sizeof(float));
  CUDA_CHECK(cudaMemcpyAsync(d_x.at(0), h_x.data(), d_x.capacity(), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_b.at(0), h_b.data(), d_b.capacity(), cudaMemcpyHostToDevice, stream));
  ops::add_row_f32_to_bf16(reinterpret_cast<__nv_bfloat16*>(d_x.at(0)), reinterpret_cast<const float*>(d_b.at(0)), rows,
                           cols, stream);
  std::vector<__nv_bfloat16> got(h_x.size());
  CUDA_CHECK(cudaMemcpyAsync(got.data(), d_x.at(0), d_x.capacity(), cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
  require(rel_l2(got, ref) < 5e-3, "add_row_f32_to_bf16 mismatch");

  const int h = 8, w = 8, c = 16, ph = 2, pw = 2;
  std::vector<__nv_bfloat16> lat(std::size_t(h) * w * c);
  for (std::size_t i = 0; i < lat.size(); ++i) lat[i] = f32_to_bf16(float(i % 97) * 0.1f - 4.0f);
  Arena d_lat, d_tok, d_out;
  d_lat.resize(lat.size() * sizeof(__nv_bfloat16));
  d_tok.resize(lat.size() * sizeof(__nv_bfloat16));
  d_out.resize(lat.size() * sizeof(__nv_bfloat16));
  CUDA_CHECK(cudaMemcpyAsync(d_lat.at(0), lat.data(), d_lat.capacity(), cudaMemcpyHostToDevice, stream));
  ops::patchify_2d_hwc_to_tokens(reinterpret_cast<const __nv_bfloat16*>(d_lat.at(0)),
                                 reinterpret_cast<__nv_bfloat16*>(d_tok.at(0)), h, w, c, ph, pw, stream);
  std::vector<__nv_bfloat16> h_tok(lat.size());
  CUDA_CHECK(cudaMemcpyAsync(h_tok.data(), d_tok.at(0), d_tok.capacity(), cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);

  for (int gy = 0; gy < h / ph; ++gy) {
    for (int gx = 0; gx < w / pw; ++gx) {
      for (int py = 0; py < ph; ++py) {
        for (int px = 0; px < pw; ++px) {
          for (int ch = 0; ch < c; ++ch) {
            const std::size_t ti = (std::size_t(gy) * (w / pw) + gx) * (ph * pw * c) + (py * pw + px) * c + ch;
            const std::size_t li = (std::size_t(gy * ph + py) * w + (gx * pw + px)) * c + ch;
            require(bf16_to_f32(h_tok[ti]) == bf16_to_f32(lat[li]), "patchify channel-inner ordering mismatch");
          }
        }
      }
    }
  }

  std::vector<__nv_bfloat16> out_tok(lat.size());
  for (int gy = 0; gy < h / ph; ++gy) {
    for (int gx = 0; gx < w / pw; ++gx) {
      for (int ch = 0; ch < c; ++ch) {
        for (int py = 0; py < ph; ++py) {
          for (int px = 0; px < pw; ++px) {
            const std::size_t ti = (std::size_t(gy) * (w / pw) + gx) * (c * ph * pw) + (ch * ph + py) * pw + px;
            const std::size_t li = (std::size_t(gy * ph + py) * w + (gx * pw + px)) * c + ch;
            out_tok[ti] = lat[li];
          }
        }
      }
    }
  }
  CUDA_CHECK(cudaMemcpyAsync(d_tok.at(0), out_tok.data(), d_tok.capacity(), cudaMemcpyHostToDevice, stream));
  ops::unpatchify_2d_tokens_to_hwc(reinterpret_cast<const __nv_bfloat16*>(d_tok.at(0)),
                                   reinterpret_cast<__nv_bfloat16*>(d_out.at(0)), h, w, c, ph, pw, stream);
  std::vector<__nv_bfloat16> h_out(lat.size());
  CUDA_CHECK(cudaMemcpyAsync(h_out.data(), d_out.at(0), d_out.capacity(), cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
  for (std::size_t i = 0; i < lat.size(); ++i)
    require(bf16_to_f32(h_out[i]) == bf16_to_f32(lat[i]), "unpatchify channel-outer ordering mismatch");

  std::vector<float> lq_f32(lat.size(), 1.5f);
  Arena d_lq;
  d_lq.resize(lq_f32.size() * sizeof(float));
  CUDA_CHECK(cudaMemcpyAsync(d_lq.at(0), lq_f32.data(), d_lq.capacity(), cudaMemcpyHostToDevice, stream));
  const float ts = 0.15f;
  const float inv_scale = 1.0f / k_flux_vae_scaling_factor;
  ops::unpatchify_2d_flow_step(reinterpret_cast<const __nv_bfloat16*>(d_tok.at(0)),
                               reinterpret_cast<const float*>(d_lq.at(0)), ts, inv_scale,
                               reinterpret_cast<__nv_bfloat16*>(d_out.at(0)), h, w, c, ph, pw, stream);
  CUDA_CHECK(cudaMemcpyAsync(h_out.data(), d_out.at(0), d_out.capacity(), cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
  std::vector<double> ref_flow(lat.size());
  for (std::size_t i = 0; i < lat.size(); ++i)
    ref_flow[i] = (double(lq_f32[i]) - double(ts) * double(bf16_to_f32(lat[i]))) * double(inv_scale);
  require(rel_l2(h_out, ref_flow) < 5e-3, "unpatchify_2d_flow_step mismatch");
}

void test_bicubic(cudaStream_t stream) {
  const int sh = 16, sw = 16, dh = 32, dw = 32;
  std::vector<float> src(std::size_t(sh) * sw * 3);
  for (int y = 0; y < sh; ++y) {
    for (int x = 0; x < sw; ++x) {
      const std::size_t i = (std::size_t(y) * sw + x) * 3;
      src[i + 0] = (x == 0 || x == sw - 1) ? 0.0f : 1.0f;
      src[i + 1] = float(y) / float(sh - 1);
      src[i + 2] = 0.5f;
    }
  }
  Arena d_src, d_dst;
  d_src.resize(src.size() * sizeof(float));
  d_dst.resize(std::size_t(dh) * dw * 3 * sizeof(float));
  CUDA_CHECK(cudaMemcpyAsync(d_src.at(0), src.data(), d_src.capacity(), cudaMemcpyHostToDevice, stream));
  ops::bicubic_resize_rgb_f32(reinterpret_cast<const float*>(d_src.at(0)), reinterpret_cast<float*>(d_dst.at(0)), sh,
                              sw, dh, dw, true, stream);
  std::vector<float> got(std::size_t(dh) * dw * 3);
  CUDA_CHECK(cudaMemcpyAsync(got.data(), d_dst.at(0), d_dst.capacity(), cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);

  for (std::size_t i = 0; i < got.size(); i += 3) {
    require(got[i + 0] >= 0.0f && got[i + 0] <= 1.0f, "bicubic clamp [0,1] on channel 0");
    require(std::abs(got[i + 2] - 0.5f) < 1e-5f, "bicubic preserves constant 0.5 channel");
  }
}

}

int main() {
  return check::run("kandinsky_sr_ops", [] {
    gpu::Stream stream = gpu::Stream::create(false);
    test_qk_rmsnorm_rope(64, stream);
    test_qk_rmsnorm_rope(128, stream);
    test_add_row_and_patchify(stream);
    test_bicubic(stream);
  });
}
