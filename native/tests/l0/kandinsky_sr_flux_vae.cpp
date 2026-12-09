#include "check.h"

#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/safetensors.h"
#include "models/kandinsky_sr/config.h"
#include "models/kandinsky_sr/dit.h"
#include "models/kandinsky_sr/flux_vae.h"
#include "models/kandinsky_sr/kernels/flux_vae_ops.h"
#include "nn/ctx.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
using check::rel_l2;
using check::require;
using namespace h3;
using namespace h3::models::kandinsky_sr;

struct TempDir {
  fs::path dir;
  explicit TempDir(const char* name) {
    dir = fs::temp_directory_path() /
          (std::string("tela_test_") + name + "_" +
           std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
};

struct TensorBuf {
  std::string name;
  Dtype dtype;
  std::vector<std::int64_t> shape;
  std::vector<std::byte> bytes;
};

void write_pack(const fs::path& path, const std::vector<TensorBuf>& bufs) {
  std::vector<std::pair<std::string, TensorView>> views;
  for (const TensorBuf& b : bufs)
    views.emplace_back(b.name, TensorView{b.dtype, b.shape, b.bytes.data(), b.bytes.size()});
  write_safetensors(path, views);
}

TensorBuf bf16_buf(std::string name, std::vector<std::int64_t> shape, float val) {
  std::size_t n = 1;
  for (std::int64_t d : shape) n *= static_cast<std::size_t>(d);
  std::vector<__nv_bfloat16> vals(n, __float2bfloat16(val));
  std::vector<std::byte> b(n * sizeof(__nv_bfloat16));
  std::memcpy(b.data(), vals.data(), b.size());
  return {std::move(name), Dtype::bf16, std::move(shape), std::move(b)};
}

TensorBuf f32_buf(std::string name, std::vector<std::int64_t> shape, float val) {
  std::size_t n = 1;
  for (std::int64_t d : shape) n *= static_cast<std::size_t>(d);
  std::vector<float> vals(n, val);
  std::vector<std::byte> b(n * sizeof(float));
  std::memcpy(b.data(), vals.data(), b.size());
  return {std::move(name), Dtype::f32, std::move(shape), std::move(b)};
}

void write_synthetic_flux_vae(const fs::path& path, float enc_out_bias) {
  constexpr int k_enc_ch[4] = {128, 256, 512, 512};
  constexpr int k_dec_ch[4] = {512, 512, 256, 128};
  std::vector<TensorBuf> out;

  auto add_norm = [&](const std::string& pfx, int ch) {
    out.push_back(f32_buf(pfx + ".weight", {ch}, 1.0f));
    out.push_back(f32_buf(pfx + ".bias", {ch}, 0.0f));
  };
  auto add_conv = [&](const std::string& pfx, int co, int ci, int k, float wv = 0.0f, float bv = 0.0f) {
    if (k == 1) out.push_back(bf16_buf(pfx + ".weight", {co, ci, 1, 1}, wv));
    else out.push_back(bf16_buf(pfx + ".weight", {co, ci, k, k}, wv));
    out.push_back(f32_buf(pfx + ".bias", {co}, bv));
  };
  auto add_lin = [&](const std::string& pfx, int co, int ci) {
    out.push_back(bf16_buf(pfx + ".weight", {co, ci}, 0.0f));
    out.push_back(f32_buf(pfx + ".bias", {co}, 0.0f));
  };
  auto add_res = [&](const std::string& base, int ci, int co) {
    add_norm(base + ".norm1", ci);
    add_conv(base + ".conv1", co, ci, 3);
    add_norm(base + ".norm2", co);
    add_conv(base + ".conv2", co, co, 3);
    if (ci != co) add_conv(base + ".conv_shortcut", co, ci, 1);
  };
  auto add_attn = [&](const std::string& base) {
    add_norm(base + ".group_norm", 512);
    add_lin(base + ".to_q", 512, 512);
    add_lin(base + ".to_k", 512, 512);
    add_lin(base + ".to_v", 512, 512);
    add_lin(base + ".to_out.0", 512, 512);
  };

  add_conv("encoder.conv_in", 128, 3, 3);
  int c_cur = 128;
  for (int b = 0; b < 4; ++b) {
    for (int r = 0; r < 2; ++r) {
      add_res("encoder.down_blocks." + std::to_string(b) + ".resnets." + std::to_string(r), c_cur, k_enc_ch[b]);
      c_cur = k_enc_ch[b];
    }
    if (b < 3) add_conv("encoder.down_blocks." + std::to_string(b) + ".downsamplers.0.conv", c_cur, c_cur, 3);
  }
  add_res("encoder.mid_block.resnets.0", 512, 512);
  add_attn("encoder.mid_block.attentions.0");
  add_res("encoder.mid_block.resnets.1", 512, 512);
  add_norm("encoder.conv_norm_out", 512);
  add_conv("encoder.conv_out", 32, 512, 3, 0.0f, enc_out_bias);

  add_conv("decoder.conv_in", 512, 16, 3);
  add_res("decoder.mid_block.resnets.0", 512, 512);
  add_attn("decoder.mid_block.attentions.0");
  add_res("decoder.mid_block.resnets.1", 512, 512);
  c_cur = 512;
  for (int b = 0; b < 4; ++b) {
    for (int r = 0; r < 3; ++r) {
      add_res("decoder.up_blocks." + std::to_string(b) + ".resnets." + std::to_string(r), c_cur, k_dec_ch[b]);
      c_cur = k_dec_ch[b];
    }
    if (b < 3) add_conv("decoder.up_blocks." + std::to_string(b) + ".upsamplers.0.conv", c_cur, c_cur, 3);
  }
  add_norm("decoder.conv_norm_out", 128);
  add_conv("decoder.conv_out", 3, 128, 3, 0.0f, 0.0f);

  write_pack(path, out);
}

void write_synthetic_dit(const fs::path& path) {
  constexpr int k_d = 256;
  constexpr int k_ff = 512;
  constexpr int k_hd = 64;
  constexpr int k_td = 32;
  constexpr int k_steps = 26;
  std::vector<TensorBuf> out;
  out.push_back(f32_buf("time_embed_table", {k_steps, k_td}, 0.1f));
  out.push_back(bf16_buf("visual_embeddings.in_layer.weight", {k_d, 64}, 0.02f));
  out.push_back(bf16_buf("visual_embeddings.in_layer.bias", {k_d}, 0.01f));
  out.push_back(bf16_buf("out_layer.out_layer.weight", {64, k_d}, 0.02f));
  out.push_back(bf16_buf("out_layer.out_layer.bias", {64}, 0.0f));
  out.push_back(f32_buf("out_layer.modulation.out_layer.weight", {2 * k_d, k_td}, 0.01f));
  out.push_back(f32_buf("out_layer.modulation.out_layer.bias", {2 * k_d}, 0.0f));

  for (int b = 0; b < 2; ++b) {
    const std::string p = "visual_transformer_blocks." + std::to_string(b) + ".";
    out.push_back(f32_buf(p + "xattn_bias_table", {k_steps, k_d}, 0.005f * float(b + 1)));
    out.push_back(bf16_buf(p + "visual_modulation_table", {k_steps, 6 * k_d}, 0.01f));
    out.push_back(bf16_buf(p + "self_attention.query_norm.weight", {k_hd}, 1.0f));
    out.push_back(bf16_buf(p + "self_attention.key_norm.weight", {k_hd}, 1.0f));
    for (const char* proj : {"to_query", "to_key", "to_value", "out_layer"}) {
      out.push_back(bf16_buf(p + "self_attention." + proj + ".weight", {k_d, k_d}, 0.01f));
      out.push_back(bf16_buf(p + "self_attention." + proj + ".bias", {k_d}, 0.0f));
    }
    out.push_back(bf16_buf(p + "feed_forward.in_layer.weight", {k_ff, k_d}, 0.01f));
    out.push_back(bf16_buf(p + "feed_forward.out_layer.weight", {k_d, k_ff}, 0.01f));
  }
  write_pack(path, out);
}

void test_group_norm_oracle(cudaStream_t stream) {
  const int hw = 64, c = 128, g = 32;
  const float eps = 1e-6f;
  std::vector<__nv_bfloat16> x(std::size_t(hw) * c);
  std::vector<float> w(c), b(c);
  for (std::size_t i = 0; i < x.size(); ++i) x[i] = __float2bfloat16(std::sin(float(i) * 0.17f) * 2.0f);
  for (int i = 0; i < c; ++i) {
    w[static_cast<std::size_t>(i)] = 0.7f + 0.005f * float(i);
    b[static_cast<std::size_t>(i)] = -0.1f + 0.002f * float(i);
  }

  std::vector<double> ref(x.size());
  const int cpg = c / g;
  for (int gi = 0; gi < g; ++gi) {
    double sum = 0.0, sq = 0.0;
    for (int r = 0; r < hw; ++r) {
      for (int ci = 0; ci < cpg; ++ci) {
        const double v = double(__bfloat162float(x[std::size_t(r) * c + gi * cpg + ci]));
        sum += v;
        sq += v * v;
      }
    }
    const double n = double(hw) * double(cpg);
    const double mean = sum / n;
    const double inv = 1.0 / std::sqrt(std::max(sq / n - mean * mean, 0.0) + double(eps));
    for (int r = 0; r < hw; ++r) {
      for (int ci = 0; ci < cpg; ++ci) {
        const int ch = gi * cpg + ci;
        const std::size_t idx = std::size_t(r) * c + ch;
        double v = (double(__bfloat162float(x[idx])) - mean) * inv * double(w[ch]) + double(b[ch]);
        v = v / (1.0 + std::exp(-v));
        ref[idx] = v;
      }
    }
  }

  Arena d_x, d_out, d_w, d_b, d_ws;
  d_x.resize(x.size() * sizeof(__nv_bfloat16));
  d_out.resize(x.size() * sizeof(__nv_bfloat16));
  d_w.resize(w.size() * sizeof(float));
  d_b.resize(b.size() * sizeof(float));
  d_ws.resize(flux_ops::group_norm_scratch_bytes(hw, g));
  CUDA_CHECK(cudaMemcpyAsync(d_x.at(0), x.data(), d_x.capacity(), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_w.at(0), w.data(), d_w.capacity(), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_b.at(0), b.data(), d_b.capacity(), cudaMemcpyHostToDevice, stream));
  flux_ops::group_norm_bf16(reinterpret_cast<const __nv_bfloat16*>(d_x.at(0)),
                            reinterpret_cast<const float*>(d_w.at(0)), reinterpret_cast<const float*>(d_b.at(0)),
                            reinterpret_cast<__nv_bfloat16*>(d_out.at(0)), d_ws.at(0), hw, c, g, eps, true, stream);
  std::vector<__nv_bfloat16> got(x.size());
  CUDA_CHECK(cudaMemcpyAsync(got.data(), d_out.at(0), d_out.capacity(), cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
  require(rel_l2(got, ref) < 8e-3, "group_norm_bf16 + SiLU oracle mismatch");
}

void test_flux_vae_scaling_and_measure(cudaStream_t stream) {
  TempDir td("ksr_flux_vae");
  const fs::path vae_path = td.dir / "flux_vae.safetensors";
  const float bias_val = 2.0f;
  write_synthetic_flux_vae(vae_path, bias_val);

  auto vae = FluxVae::load(vae_path, 0, stream);
  const int h = 64, w = 64, lh = 8, lw = 8;
  const std::size_t enc_ws = vae->measure_encode(h, w);
  const std::size_t dec_ws = vae->measure_decode(lh, lw);
  require(enc_ws > 0 && dec_ws > 0, "measure_encode/decode must be positive");

  Arena ws, d_rgb, d_lat;
  ws.resize(std::max(enc_ws, dec_ws));
  d_rgb.resize(std::size_t(h) * w * 3 * sizeof(float));
  d_lat.resize(std::size_t(lh) * lw * 16 * sizeof(float));
  CUDA_CHECK(cudaMemsetAsync(d_rgb.at(0), 0, d_rgb.capacity(), stream));

  {
    nn::Ctx ctx = nn::Ctx::over(ws.at(0), enc_ws, stream);
    vae->encode(ctx, reinterpret_cast<const float*>(d_rgb.at(0)), h, w, reinterpret_cast<float*>(d_lat.at(0)));
    require(ctx.total_bytes() == enc_ws, "encode peak scratch must match measure_encode() exactly");
  }
  std::vector<float> h_lat(std::size_t(lh) * lw * 16);
  CUDA_CHECK(cudaMemcpyAsync(h_lat.data(), d_lat.at(0), d_lat.capacity(), cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);

  const float expected_scaled = bias_val * k_flux_vae_scaling_factor;
  for (float v : h_lat) {
    require(std::abs(v - expected_scaled) < 1e-3f,
            "FLUX VAE encode must apply scaling_factor=0.3611 ONLY (no shift_factor=0.1159)");
  }

  {
    nn::Ctx ctx = nn::Ctx::over(ws.at(0), dec_ws, stream);
    vae->decode_scaled(ctx, reinterpret_cast<const float*>(d_lat.at(0)), lh, lw,
                       reinterpret_cast<float*>(d_rgb.at(0)));
    require(ctx.total_bytes() == dec_ws, "decode peak scratch must match measure_decode() exactly");
  }
  std::vector<float> h_rgb(std::size_t(h) * w * 3);
  CUDA_CHECK(cudaMemcpyAsync(h_rgb.data(), d_rgb.at(0), d_rgb.capacity(), cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
  for (float v : h_rgb) require(std::abs(v - 0.5f) < 1e-2f, "zero conv_out must map to 0.5 in [0,1]");

  vae->release_vram(stream);
}

void test_dit_cuda_graph_bitexact(cudaStream_t stream) {
  TempDir td("ksr_dit_graph");
  const fs::path dit_path = td.dir / "dit.safetensors";
  write_synthetic_dit(dit_path);

  const Safetensors st(dit_path);
  const ArchConfig arch = load_arch(st);
  const ExecConfig exec{.format = linear::Format::bf16, .path = linear::Path::base, .attn = AttnKind::dense};
  auto dit = KandinskyDit::load(dit_path, arch, exec, 0, 0, {}, stream);

  const int lh = 16, lw = 16;
  const std::size_t n = std::size_t(lh) * lw * 16;
  std::vector<__nv_bfloat16> h_in(n);
  for (std::size_t i = 0; i < n; ++i) h_in[i] = __float2bfloat16(std::sin(float(i) * 0.11f) * 0.5f);

  Arena d_in, d_out_eager, d_out_graph;
  d_in.resize(n * sizeof(__nv_bfloat16));
  d_out_eager.resize(n * sizeof(__nv_bfloat16));
  d_out_graph.resize(n * sizeof(__nv_bfloat16));
  CUDA_CHECK(cudaMemcpyAsync(d_in.at(0), h_in.data(), d_in.capacity(), cudaMemcpyHostToDevice, stream));

  dit->forward_2d(reinterpret_cast<const __nv_bfloat16*>(d_in.at(0)),
                  reinterpret_cast<__nv_bfloat16*>(d_out_eager.at(0)), lh, lw, 12, plan::CudaGraph::off, nullptr,
                  stream);
  std::vector<__nv_bfloat16> eager_out(n);
  CUDA_CHECK(cudaMemcpyAsync(eager_out.data(), d_out_eager.at(0), d_out_eager.capacity(), cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);

  for (int run = 0; run < 3; ++run) {
    dit->forward_2d(reinterpret_cast<const __nv_bfloat16*>(d_in.at(0)),
                    reinterpret_cast<__nv_bfloat16*>(d_out_graph.at(0)), lh, lw, 12, plan::CudaGraph::on, nullptr,
                    stream);
  }
  require(dit->graph_entries() == 1, "GraphCache must capture exactly 1 entry across warm + replays");
  std::vector<__nv_bfloat16> graph_out_1(n);
  CUDA_CHECK(cudaMemcpyAsync(graph_out_1.data(), d_out_graph.at(0), d_out_graph.capacity(), cudaMemcpyDeviceToHost,
                             stream));
  gpu::sync_download(stream);

  dit->forward_2d(reinterpret_cast<const __nv_bfloat16*>(d_in.at(0)),
                  reinterpret_cast<__nv_bfloat16*>(d_out_graph.at(0)), lh, lw, 15, plan::CudaGraph::on, nullptr,
                  stream);
  require(dit->graph_entries() == 1, "changing timestep must reuse the same single captured CUDA Graph");

  dit->forward_2d(reinterpret_cast<const __nv_bfloat16*>(d_in.at(0)),
                  reinterpret_cast<__nv_bfloat16*>(d_out_graph.at(0)), lh, lw, 12, plan::CudaGraph::on, nullptr,
                  stream);
  std::vector<__nv_bfloat16> graph_out_2(n);
  CUDA_CHECK(cudaMemcpyAsync(graph_out_2.data(), d_out_graph.at(0), d_out_graph.capacity(), cudaMemcpyDeviceToHost,
                             stream));
  gpu::sync_download(stream);

  for (std::size_t i = 0; i < n; ++i) {
    require(__bfloat162float(graph_out_1[i]) == __bfloat162float(graph_out_2[i]),
            "CUDA Graph replay must be bit-exact (max_abs == 0.0)");
    require(std::abs(__bfloat162float(graph_out_1[i]) - __bfloat162float(eager_out[i])) == 0.0f,
            "CUDA Graph output must match eager output bit-for-bit");
  }

  dit->park(stream, HostPin::unpinned);
  require(dit->graph_entries() == 0, "park() must invalidate GraphCache");
  dit->restore(stream);

  dit->set_resident_blocks(1, stream);
  require(dit->resident_blocks() == 1 && dit->streamed_blocks() == 1,
          "set_resident_blocks(1) must stream the remaining block via Ring");
  dit->park(stream, HostPin::tail);
  dit->restore(stream);
  dit->forward_2d(reinterpret_cast<const __nv_bfloat16*>(d_in.at(0)),
                  reinterpret_cast<__nv_bfloat16*>(d_out_graph.at(0)), lh, lw, 12, plan::CudaGraph::on, nullptr,
                  stream);
  std::vector<__nv_bfloat16> streamed_out(n);
  CUDA_CHECK(cudaMemcpyAsync(streamed_out.data(), d_out_graph.at(0), d_out_graph.capacity(), cudaMemcpyDeviceToHost,
                             stream));
  gpu::sync_download(stream);
  for (std::size_t i = 0; i < n; ++i) {
    require(__bfloat162float(streamed_out[i]) == __bfloat162float(eager_out[i]),
            "Ring-streamed DiT forward_2d must match all-resident eager output bit-for-bit");
  }

  dit->release_vram(stream);
}

}

int main() {
  return check::run("kandinsky_sr_flux_vae", [] {
    gpu::Stream stream = gpu::Stream::create(false);
    test_group_norm_oracle(stream);
    test_flux_vae_scaling_and_measure(stream);
    test_dit_cuda_graph_bitexact(stream);
  });
}
