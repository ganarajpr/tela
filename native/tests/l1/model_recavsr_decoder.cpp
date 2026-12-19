#include "test_gpu_utils.h"
#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/safetensors.h"
#include "models/recavsr/decoder.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

// Phase 4 gate: the FlashDecoder on the DiT latents and LQ blocks of the cafe capture (blocks 1-3), against kopperx's
// bf16 reference (phase4_capture.py) and an FP32 oracle (phase4_oracle.py). PSNR is on pixels mapped to [0, 255].
namespace {

using namespace tela;
using bf16 = __nv_bfloat16;

constexpr int blocks = 3;
constexpr int grid_h = 138, grid_w = 240;
constexpr int rgb_h = grid_h * 16, rgb_w = grid_w * 16;
constexpr int timed_passes = 3;

std::array<float, recavsr::flash::latent_channels> read_array(const std::string& text, const std::string& key) {
  const std::size_t at = text.find("\"" + key + "\"");
  check::require(at != std::string::npos, "vae_config.json: no " + key);
  const char* p = text.c_str() + text.find('[', at) + 1;
  std::array<float, recavsr::flash::latent_channels> out{};
  for (float& v : out) {
    char* end = nullptr;
    v = std::strtof(p, &end);
    p = end;
    while (*p == ',' || *p == ' ' || *p == '\n' || *p == '\r') ++p;
  }
  return out;
}

recavsr::flash::Normalization read_normalization(const std::filesystem::path& path) {
  std::ifstream in(path);
  std::stringstream text;
  text << in.rdbuf();
  return {read_array(text.str(), "latents_mean"), read_array(text.str(), "latents_std")};
}

struct Reference {
  const std::byte* data;
  bool is_f32;
};

double value_of(const Reference& r, std::size_t i) {
  return r.is_f32 ? double(reinterpret_cast<const float*>(r.data)[i]) : double(__bfloat162float(reinterpret_cast<const bf16*>(r.data)[i]));
}

// Sum of squared pixel differences per frame, ours NHWC [T, H, W, 3] against a [1, 3, T, H, W] tensor.
std::vector<double> frame_errors(const bf16* ours, const Reference& ref, int frames) {
  std::vector<double> sq(std::size_t(frames), 0.0);
  std::vector<std::thread> pool;
  for (int t = 0; t < frames; ++t)
    pool.emplace_back([&, t] {
      double sum = 0;
      for (int c = 0; c < 3; ++c)
        for (int y = 0; y < rgb_h; ++y) {
          const std::size_t row = (std::size_t(c) * frames + t) * rgb_h + y;
          for (int x = 0; x < rgb_w; ++x) {
            const double a = double(__bfloat162float(ours[((std::size_t(t) * rgb_h + y) * rgb_w + x) * 3 + c]));
            const double d = (a - value_of(ref, row * rgb_w + x)) * 127.5;
            sum += d * d;
          }
        }
      sq[std::size_t(t)] = sum / (3.0 * rgb_h * rgb_w);
    });
  for (std::thread& th : pool) th.join();
  return sq;
}

std::vector<double> frame_errors(const Reference& a, const Reference& b, int frames) {
  std::vector<double> sq(std::size_t(frames), 0.0);
  const std::size_t plane = std::size_t(rgb_h) * rgb_w;
  for (int t = 0; t < frames; ++t) {
    double sum = 0;
    for (int c = 0; c < 3; ++c) {
      const std::size_t base = (std::size_t(c) * frames + t) * plane;
      for (std::size_t i = 0; i < plane; ++i) {
        const double d = (value_of(a, base + i) - value_of(b, base + i)) * 127.5;
        sum += d * d;
      }
    }
    sq[std::size_t(t)] = sum / (3.0 * double(plane));
  }
  return sq;
}

double psnr(double mse) { return mse > 0 ? 10.0 * std::log10(255.0 * 255.0 / mse) : 999.0; }

double mean_of(const std::vector<double>& v) {
  double s = 0;
  for (double x : v) s += x;
  return s / double(v.size());
}

struct Score {
  double block_db = 0, worst_frame_db = 0;
};

Score score(const std::vector<double>& sq) {
  return {psnr(mean_of(sq)), psnr(*std::max_element(sq.begin(), sq.end()))};
}

struct CaptureBlock {
  Safetensors latent_file, lq_file;
  const TensorView *latent, *lq;
  CaptureBlock(const std::filesystem::path& dir, int block)
      : latent_file(dir / ("block" + std::to_string(block) + ".safetensors")),
        lq_file(dir / ("block" + std::to_string(block) + "_lq.safetensors")),
        latent(&latent_file.at("latent")),
        lq(&lq_file.at("lq")) {}
};

void upload_view(Arena& arena, const TensorView& v) {
  arena.resize(v.bytes);
  CUDA_CHECK(cudaMemcpy(arena.at(0), v.data, v.bytes, cudaMemcpyHostToDevice));
}

}

int main() {
  return test_gpu::run("model_recavsr_decoder", [] {
    const Safetensors weights_file(check::model("recavsr/flashdecoder.safetensors"));
    const recavsr::flash::Normalization normalization = read_normalization(check::model("recavsr/vae_config.json"));
    const std::filesystem::path capture = check::data("recavsr-phase1"), phase4 = check::data("recavsr-phase4");
    gpu::Stream stream(true);
    const recavsr::flash::Weights weights = recavsr::flash::Weights::load(weights_file, normalization, stream.get());

    std::vector<std::unique_ptr<CaptureBlock>> inputs;
    std::vector<Arena> latents(blocks), lqs(blocks);
    for (int b = 0; b < blocks; ++b) {
      inputs.push_back(std::make_unique<CaptureBlock>(capture, b + 1));
      upload_view(latents[std::size_t(b)], *inputs.back()->latent);
      upload_view(lqs[std::size_t(b)], *inputs.back()->lq);
    }

    std::vector<std::vector<bf16>> decoded(blocks);
    std::vector<std::vector<double>> ms(timed_passes + 1, std::vector<double>(blocks, 0.0));
    for (int pass = 0; pass <= timed_passes; ++pass) {
      recavsr::flash::Decoder decoder(weights, grid_h, grid_w, 6, stream.get());
      for (int b = 0; b < blocks; ++b) {
        const TensorView& lat = *inputs[std::size_t(b)]->latent;
        const recavsr::flash::Block in{latents[std::size_t(b)].at(0), recavsr::flash::kernels::Latent::f32, int(lat.shape[2]),
                                       reinterpret_cast<const bf16*>(lqs[std::size_t(b)].at(0)), int(inputs[std::size_t(b)]->lq->shape[2])};
        const gpu::Event start(cudaEventDefault), stop(cudaEventDefault);
        start.record(stream.get());
        const recavsr::flash::Frames out = decoder.decode(in);
        stop.record(stream.get());
        CUDA_CHECK(cudaStreamSynchronize(stream.get()));
        float elapsed = 0;
        CUDA_CHECK(cudaEventElapsedTime(&elapsed, start.get(), stop.get()));
        ms[std::size_t(pass)][std::size_t(b)] = elapsed;
        if (pass == 0) decoded[std::size_t(b)] = test_gpu::download_vec<bf16>(out.data, std::size_t(out.count) * rgb_h * rgb_w * 3);
      }
    }
    for (int b = 0; b < blocks; ++b) {
      std::vector<double> xs;
      for (int pass = 1; pass <= timed_passes; ++pass) xs.push_back(ms[std::size_t(pass)][std::size_t(b)]);
      std::sort(xs.begin(), xs.end());
      std::printf("block %d: %.1f ms median (%.1f %.1f %.1f)\n", b + 1, xs[1], xs[0], xs[1], xs[2]);
    }

    bool ok = true;
    for (int b = 0; b < blocks; ++b) {
      const std::string name = std::to_string(b + 1);
      const Safetensors ref_file(phase4 / ("ref_block" + name + ".safetensors"));
      const Safetensors oracle_file(phase4 / ("oracle_block" + name + ".safetensors"));
      const TensorView &ref_view = ref_file.at("rgb"), &oracle_view = oracle_file.at("rgb");
      const int frames = int(ref_view.shape[2]);
      check::require(std::size_t(frames) * rgb_h * rgb_w * 3 == decoded[std::size_t(b)].size(), "frame count differs from the reference");
      const Reference ref{ref_view.data, false}, oracle{oracle_view.data, true};
      const Score vs_ref = score(frame_errors(decoded[std::size_t(b)].data(), ref, frames));
      const Score vs_oracle = score(frame_errors(decoded[std::size_t(b)].data(), oracle, frames));
      const Score ref_vs_oracle = score(frame_errors(ref, oracle, frames));
      const bool pass = vs_ref.worst_frame_db >= 45.0;
      std::printf("block %d (%d frames): tela vs ref %.2f dB (worst frame %.2f) | tela vs fp32 %.2f dB | ref vs fp32 %.2f dB  %s\n",
                  b + 1, frames, vs_ref.block_db, vs_ref.worst_frame_db, vs_oracle.block_db, ref_vs_oracle.block_db,
                  pass ? "ok" : "BELOW");
      ok &= pass;
    }
    check::require(ok, "FlashDecoder below the parity gate");
  });
}
