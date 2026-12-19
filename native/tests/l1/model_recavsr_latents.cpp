#include "test_gpu_utils.h"
#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/safetensors.h"
#include "models/recavsr/config.h"
#include "models/recavsr/stream.h"
#include "models/recavsr/weights.h"
#include "nn/ctx.h"

#include <cuda_bf16.h>

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

// Phase 3 gate: the whole streaming DiT step (LQ causal convs, patch + recycle embeddings, 30 layers, head) on blocks
// 1-3 of the cafe capture, from the captured LQ frames and noise; each block recycles tela's own previous latents.
//  bf16: err(tela, FP32 oracle) <= 1.10 x err(bf16 reference, FP32 oracle) per block (phase3_oracle.py fp32).
//  int8: err(tela int8, FP32 oracle) <= 1.10 x sqrt(q^2 + b^2), q = err(int8 oracle, FP32 oracle) (phase3_oracle.py
//        int8), b = err(tela bf16, FP32 oracle): the Phase 2 rule (see model_recavsr_stack.cpp).
// Also printed: PSNR of tela's latents against the reference node's, over the reference's peak.
namespace {

using namespace tela;
using bf16 = __nv_bfloat16;

constexpr int height = 2208, width = 3840;
constexpr double oracle_slack = 1.10;

double psnr(const std::vector<float>& got, const std::vector<float>& want) {
  double se = 0, peak = 0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    const double d = double(got[i]) - want[i];
    se += d * d;
    peak = std::max(peak, std::fabs(double(want[i])));
  }
  return 10 * std::log10(peak * peak / (se / double(want.size())));
}

struct Run {
  std::vector<std::vector<float>> latents;
  float prefix_ms = 0, body_ms = 0;
};

Run run(const Safetensors& file, const Safetensors& prompt, const std::filesystem::path& capture,
        linear::Format format, cudaStream_t stream) {
  std::vector<int> all(recavsr::block_count);
  for (int i = 0; i < recavsr::block_count; ++i) all[std::size_t(i)] = i;
  const recavsr::Weights w = recavsr::Weights::load(file, all, format, stream);
  recavsr::Session s = recavsr::Session::create(w, check::read<bf16>(prompt, "positive"), height, width, stream);

  const std::size_t latent_plane = std::size_t(height / recavsr::vae_stride) * (width / recavsr::vae_stride);
  const std::size_t lq_frame = std::size_t(height) * width;
  Arena io, scratch;
  const std::size_t lq_bytes = 3 * recavsr::prefix_rgb * lq_frame * sizeof(bf16);
  const std::size_t lat_bytes = recavsr::latent_channels * recavsr::prefix_latents * latent_plane * sizeof(float);
  io.resize(lq_bytes + 2 * lat_bytes);
  auto* lq = reinterpret_cast<bf16*>(io.at(0));
  auto* noise = reinterpret_cast<float*>(io.at(lq_bytes));
  auto* out = reinterpret_cast<float*>(io.at(lq_bytes + lat_bytes));
  {
    nn::Ctx measure = nn::Ctx::measure();
    recavsr::step(measure, s, lq, noise, out);
    scratch.resize(measure.total_bytes());
    std::printf("  scratch %.0f MiB, KV history %.0f MiB, LQ state %.0f MiB\n", double(measure.total_bytes()) / (1 << 20),
                double(s.caches.arena.capacity()) / (1 << 20), double(s.lq.arena.capacity()) / (1 << 20));
  }
  Run r;
  for (int b = 1; b <= 3; ++b) {
    const Safetensors cap(capture / ("block" + std::to_string(b) + ".safetensors"));
    const Safetensors lqf(capture / ("block" + std::to_string(b) + "_lq.safetensors"));
    const std::vector<bf16> lq_host = check::read<bf16>(lqf, "lq");
    const std::vector<float> noise_host = check::read<float>(cap, "noise");
    check::require(lq_host.size() == 3 * std::size_t(recavsr::next_rgb(s)) * lq_frame, "lq: frame count mismatch");
    CUDA_CHECK(cudaMemcpy(lq, lq_host.data(), lq_host.size() * sizeof(bf16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(noise, noise_host.data(), noise_host.size() * sizeof(float), cudaMemcpyHostToDevice));
    nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity(), stream);
    const gpu::Event start(cudaEventDefault), stop(cudaEventDefault);
    start.record(stream);
    recavsr::step(c, s, lq, noise, out);
    stop.record(stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start.get(), stop.get()));
    std::printf("  block %d: step %.1f ms\n", b, ms);
    (b == 1 ? r.prefix_ms : r.body_ms) = ms;
    r.latents.push_back(test_gpu::download_vec<float>(out, noise_host.size()));
  }
  return r;
}

}

int main() {
  return test_gpu::run("model_recavsr_latents", [] {
    const Safetensors file(check::model("recavsr/transformer.safetensors"));
    const Safetensors prompt(check::model("recavsr/prompt.safetensors"));
    const std::filesystem::path capture = check::data("recavsr-phase1");
    gpu::Stream stream(true);
    std::printf("bf16\n");
    const Run bf = run(file, prompt, capture, linear::Format::bf16, stream.get());
    std::printf("int8\n");
    const Run i8 = run(file, prompt, capture, linear::Format::int8, stream.get());

    bool ok = true;
    for (int b = 1; b <= 3; ++b) {
      const std::string n = std::to_string(b);
      const Safetensors cap(capture / ("block" + n + ".safetensors"));
      const std::vector<float> ref = check::read<float>(cap, "latent");
      const std::vector<float> o32 =
          check::read<float>(Safetensors(capture / ("oracle3_fp32_block" + n + ".safetensors")), "latent");
      const std::vector<float> o8 =
          check::read<float>(Safetensors(capture / ("oracle3_int8_block" + n + ".safetensors")), "latent");
      const auto& tb = bf.latents[std::size_t(b - 1)];
      const auto& ti = i8.latents[std::size_t(b - 1)];
      const double e_bf = check::rel_l2(tb, o32), e_ref = check::rel_l2(ref, o32);
      const double q = check::rel_l2(o8, o32), e_i8 = check::rel_l2(ti, o32);
      const double expected = std::sqrt(q * q + e_bf * e_bf);
      const bool pass = e_bf <= oracle_slack * e_ref, pass8 = e_i8 <= oracle_slack * expected;
      ok &= pass && pass8;
      std::printf("block %d\n  bf16 vs fp32 oracle %.5f | ref %.5f (x%.2f) %s | PSNR vs ref %.1f dB\n", b, e_bf, e_ref,
                  e_bf / e_ref, pass ? "ok" : "OVER", psnr(tb, ref));
      std::printf("  int8 vs fp32 oracle %.5f | quantizer cost %.5f, expected %.5f (x%.2f) %s | PSNR vs ref %.1f dB\n",
                  e_i8, q, expected, e_i8 / expected, pass8 ? "ok" : "OVER", psnr(ti, ref));
    }
    std::printf("step: bf16 prefix %.1f ms body %.1f ms | int8 prefix %.1f ms body %.1f ms\n", bf.prefix_ms, bf.body_ms,
                i8.prefix_ms, i8.body_ms);
    check::require(ok, "ReCaVSR latents further from the oracle than the gate allows");
  });
}
