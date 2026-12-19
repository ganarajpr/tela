#include "test_gpu_utils.h"
#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/safetensors.h"
#include "models/recavsr/cache.h"
#include "models/recavsr/conditioning.h"
#include "models/recavsr/config.h"
#include "models/recavsr/dit.h"
#include "models/recavsr/kernels/attention.h"
#include "models/recavsr/weights.h"
#include "nn/ctx.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <map>
#include <numeric>
#include <string>
#include <vector>

// Phase 2 gate: the whole 30-layer DiT stack with the routed KV history, blocks 1-3 of the cafe capture.
// Each block starts from the captured layer-0 input; history is built from tela's own earlier blocks.
//  bf16: err(tela, FP32 oracle) <= 1.10 x err(bf16 reference, FP32 oracle) at layers 0, 7, 29 (phase2_oracle.py fp32).
//  int8: (1) tela's int8 codes equal phase2_quant_codes.py's mirror of the ConvRot quantizer; (2) err(tela int8,
//        FP32 oracle) <= 1.10 x sqrt(q^2 + b^2), q = err(int8 oracle, FP32 oracle) (the quantizer's own cost, from
//        phase2_oracle.py int8) and b = err(tela bf16, FP32 oracle): int8 adds its quantization noise and nothing else.
//        Revised after the first run: the first gate, err(tela int8, int8 oracle) <= 1.25 x b, cannot hold for any
//        bf16 implementation. tela's bf16 inputs move ~10% of values across an int8 rounding boundary, so its rounding
//        noise is independent of the oracle's, not equal to it; measured, err(tela int8, FP32) = sqrt(q^2 + b^2) to 3%.
namespace {

using namespace tela;
using bf16 = __nv_bfloat16;

constexpr int grid_h = 69, grid_w = 120, span = grid_h * grid_w;
constexpr double oracle_slack = 1.10;
constexpr std::array<int, 5> saved = {0, 7, 14, 21, 29};
constexpr std::array<int, 3> referenced = {0, 7, 29};
constexpr int starts[3] = {0, 6, 8};

double rel_l2(const std::vector<bf16>& got, const std::vector<float>& want) {
  check::require(got.size() == want.size(), "rel_l2: size mismatch");
  double d = 0, n = 0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    const double a = double(__bfloat162float(got[i])) - want[i];
    d += a * a;
    n += double(want[i]) * want[i];
  }
  return std::sqrt(d / n);
}

double rel_l2(const std::vector<bf16>& got, const std::vector<bf16>& want) {
  std::vector<float> w(want.size());
  std::ranges::transform(want, w.begin(), [](bf16 v) { return __bfloat162float(v); });
  return rel_l2(got, w);
}

// Per (block, layer): tela's hidden state after that layer.
using Snapshots = std::map<std::pair<int, int>, std::vector<bf16>>;

// tela's int8 ConvRot codes of a linear against phase2_quant_codes.py's mirror of the quantizer: the same rotation,
// scale and rounding must give the same codes (ties from summation order may differ by one step).
bool check_codes(const nn::Linear& lin, const std::filesystem::path& capture, const std::string& name) {
  const Safetensors want(capture / ("codes_" + name + ".safetensors"));
  const std::vector<std::int8_t> codes = check::read<std::int8_t>(want, "codes");
  const std::vector<float> scales = check::read<float>(want, "scale");
  const std::size_t n = std::size_t(lin.w.rows) * lin.w.cols;
  check::require(codes.size() == n && scales.size() == std::size_t(lin.w.rows), "check_codes: shape mismatch");
  const std::vector<std::int8_t> got = test_gpu::download_vec<std::int8_t>(static_cast<const std::int8_t*>(lin.w.codes), n);
  const std::vector<float> got_scale = test_gpu::download_vec<float>(lin.w.scale, scales.size());
  std::size_t same = 0, one = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const int d = std::abs(int(got[i]) - int(codes[i]));
    same += d == 0;
    one += d == 1;
  }
  double worst = 0;
  for (std::size_t r = 0; r < scales.size(); ++r)
    worst = std::max(worst, std::fabs(double(got_scale[r]) - scales[r]) / scales[r]);
  const bool ok = same + one == n && double(same) >= 0.999 * double(n) && worst < 1e-5;
  std::printf("  int8 codes %-22s identical %.5f, off by one %.5f, worst scale rel diff %.2g  %s\n", name.c_str(),
              double(same) / double(n), double(one) / double(n), worst, ok ? "ok" : "MISMATCH");
  return ok;
}

struct Timing {
  float prefix_ms = 0, body_ms = 0;
};

Timing run_stack(const Safetensors& file, const Safetensors& prompt, const std::filesystem::path& capture,
                 linear::Format format, Snapshots& out, bool& ok, cudaStream_t stream) {
  std::vector<int> all(recavsr::block_count);
  std::iota(all.begin(), all.end(), 0);
  const recavsr::Weights w = recavsr::Weights::load(file, all, format, stream);
  if (format == linear::Format::int8) {
    ok &= check_codes(w.blocks[7].self.q, capture, "blocks.7.attn1.to_q");
    ok &= check_codes(w.blocks[7].ffn.fc2, capture, "blocks.7.ffn.net.2");
  }
  const recavsr::Conditioning cond =
      recavsr::Conditioning::prepare(w, check::read<bf16>(prompt, "positive"), recavsr::inference_timestep, stream);
  const recavsr::Rope rope = recavsr::Rope::build(grid_h, grid_w, stream);
  recavsr::Caches caches = recavsr::Caches::create(all, span);

  Arena state_buf, scratch;
  state_buf.resize(std::size_t(recavsr::prefix_latents) * span * recavsr::hidden * sizeof(bf16));
  bf16* state = reinterpret_cast<bf16*>(state_buf.at(0));
  {
    nn::Ctx measure = nn::Ctx::measure();
    const nn::Tensor<bf16> s{state, recavsr::prefix_latents * span, recavsr::hidden};
    recavsr::forward_layers(measure, w, cond, rope, caches, 0, s);
    scratch.resize(measure.total_bytes());
    std::printf("  scratch %.0f MiB, KV history %.0f MiB\n", double(measure.total_bytes()) / (1 << 20),
                double(caches.arena.capacity()) / (1 << 20));
  }
  Timing t;
  for (int b = 1; b <= 3; ++b) {
    const Safetensors cap(capture / ("block" + std::to_string(b) + ".safetensors"));
    const std::vector<bf16> in = check::read<bf16>(cap, "l0.in.hidden");
    CUDA_CHECK(cudaMemcpy(state, in.data(), in.size() * sizeof(bf16), cudaMemcpyHostToDevice));
    const nn::Tensor<bf16> s{state, int(in.size() / recavsr::hidden), recavsr::hidden};
    nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity(), stream);
    const gpu::Event start(cudaEventDefault), stop(cudaEventDefault);
    int begin = 0;
    float total = 0;
    for (const int layer : saved) {
      start.record(stream);
      recavsr::forward_layers(c, w, cond, rope, caches, starts[b - 1], s, begin, layer + 1);
      stop.record(stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      float ms = 0;
      CUDA_CHECK(cudaEventElapsedTime(&ms, start.get(), stop.get()));
      total += ms;
      out[{b, layer}] = test_gpu::download_vec<bf16>(state, s.numel());
      begin = layer + 1;
    }
    std::printf("  block %d (%d latent frames): 30 layers %.1f ms\n", b, s.rows / span, total);
    if (b == 1) t.prefix_ms = total;
    else t.body_ms = total;  // block 3: the fuller history
  }
  return t;
}

// Window attention alone for a body block (2 query frames) at each history depth the router uses.
void time_attention(cudaStream_t stream) {
  const std::size_t plane = std::size_t(span) * recavsr::hidden;
  Arena buf;
  constexpr int planes_total = 2 + 2 + 2 * 8;  // q, out, 8 key planes, 8 value planes
  buf.resize(planes_total * plane * sizeof(bf16));
  CUDA_CHECK(cudaMemsetAsync(buf.at(0), 0, planes_total * plane * sizeof(bf16), stream));
  auto* q = reinterpret_cast<bf16*>(buf.at(0));
  bf16* out = q + 2 * plane;
  const recavsr::kernels::Window window{grid_h, grid_w, recavsr::window_rows, recavsr::window_cols};
  const gpu::Event start(cudaEventDefault), stop(cudaEventDefault);
  std::printf("window attention, body block (2 query frames, %d heads):\n", recavsr::heads);
  for (const int history : {0, 1, 2, 4, 6}) {
    recavsr::kernels::Planes planes{};
    planes.count = history + 2;
    for (int p = 0; p < planes.count; ++p) {
      planes.key[p] = q + (4 + p) * plane;
      planes.value[p] = q + (12 + p) * plane;
    }
    recavsr::kernels::attend_window(q, 2, planes, window, recavsr::heads, out, stream);
    constexpr int reps = 10;
    start.record(stream);
    for (int r = 0; r < reps; ++r)
      recavsr::kernels::attend_window(q, 2, planes, window, recavsr::heads, out, stream);
    stop.record(stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start.get(), stop.get()));
    std::printf("  %d history planes: %.2f ms\n", history, ms / reps);
  }
}

}

int main() {
  return test_gpu::run("model_recavsr_stack", [] {
    const Safetensors file(check::model("recavsr/transformer.safetensors"));
    const Safetensors prompt(check::model("recavsr/prompt.safetensors"));
    const std::filesystem::path capture = check::data("recavsr-phase1");
    gpu::Stream stream(true);
    time_attention(stream.get());

    Snapshots bf, i8;
    bool ok = true;
    std::printf("bf16 stack\n");
    const Timing tb = run_stack(file, prompt, capture, linear::Format::bf16, bf, ok, stream.get());
    std::printf("int8 stack\n");
    const Timing ti = run_stack(file, prompt, capture, linear::Format::int8, i8, ok, stream.get());

    for (int b = 1; b <= 3; ++b) {
      std::printf("block %d\n", b);
      const Safetensors cap(capture / ("block" + std::to_string(b) + ".safetensors"));
      const Safetensors o32(capture / ("oracle2_fp32_block" + std::to_string(b) + ".safetensors"));
      const Safetensors o8(capture / ("oracle2_int8_block" + std::to_string(b) + ".safetensors"));
      for (const int layer : saved) {
        const std::string l = "l" + std::to_string(layer);
        const std::vector<float> fp32 = check::read<float>(o32, l + ".hidden");
        const std::vector<float> q8 = check::read<float>(o8, l + ".hidden");
        const double e_bf = rel_l2(bf[{b, layer}], fp32), e_i8 = rel_l2(i8[{b, layer}], q8);
        const double cost = rel_l2(i8[{b, layer}], fp32), q = check::rel_l2(q8, fp32);
        const double expected = std::sqrt(q * q + e_bf * e_bf);
        std::printf("  %-4s bf16 vs fp32 oracle %.5f", l.c_str(), e_bf);
        if (std::ranges::find(referenced, layer) != referenced.end()) {
          const std::vector<bf16> ref = check::read<bf16>(cap, l + ".out.hidden");
          const double e_ref = rel_l2(ref, fp32);
          const bool pass = e_bf <= oracle_slack * e_ref;
          ok &= pass;
          std::printf(" | ref %.5f (x%.2f) %s | tela vs ref %.5f", e_ref, e_bf / e_ref, pass ? "ok" : "OVER",
                      rel_l2(bf[{b, layer}], ref));
        }
        const bool pass8 = cost <= oracle_slack * expected;
        ok &= pass8;
        std::printf("\n       int8 vs fp32 oracle %.5f | quantizer cost %.5f, expected sqrt(q^2+b^2) %.5f (x%.2f) %s"
                    " | vs int8 oracle %.5f\n", cost, q, expected, cost / expected, pass8 ? "ok" : "OVER", e_i8);
      }
    }
    std::printf("30-layer stack: bf16 prefix %.1f ms body %.1f ms | int8 prefix %.1f ms body %.1f ms\n", tb.prefix_ms,
                tb.body_ms, ti.prefix_ms, ti.body_ms);
    check::require(ok, "ReCaVSR stack further from its oracle than the gate allows");
  });
}
