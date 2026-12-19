#include "test_gpu_utils.h"
#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/safetensors.h"
#include "models/recavsr/conditioning.h"
#include "models/recavsr/config.h"
#include "models/recavsr/dit.h"
#include "models/recavsr/weights.h"
#include "nn/ctx.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using namespace tela;
using bf16 = __nv_bfloat16;

constexpr int layers[] = {0, 7, 29};
constexpr int grid_h = 69, grid_w = 120;
// tela must sit no further from an FP32 oracle (phase1_oracle.py) than the bf16 reference itself does.
constexpr double oracle_slack = 1.10;
constexpr double exact_bar = 0.001;

struct Stats {
  double rel_l2 = 0, max_abs = 0, gt1 = 0, gt4 = 0;
};

double ulp_of(double v) {
  if (v == 0.0) return std::ldexp(1.0, -133);
  int e = 0;
  std::frexp(v, &e);
  return std::ldexp(1.0, e - 8);
}

template <class A, class B>
Stats compare(const std::vector<A>& got, const std::vector<B>& want) {
  check::require(got.size() == want.size(), "compare: size mismatch");
  Stats s;
  double diff = 0, norm = 0;
  std::size_t gt1 = 0, gt4 = 0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    const double a = check::scalar_f64(got[i]), b = check::scalar_f64(want[i]), d = std::fabs(a - b);
    diff += d * d;
    norm += b * b;
    s.max_abs = std::max(s.max_abs, d);
    const double u = ulp_of(b);
    gt1 += d > u;
    gt4 += d > 4 * u;
  }
  s.rel_l2 = norm > 0 ? std::sqrt(diff / norm) : std::sqrt(diff);
  s.gt1 = double(gt1) / double(want.size());
  s.gt4 = double(gt4) / double(want.size());
  return s;
}

bool report(const std::string& name, const Stats& s, double bar) {
  const bool ok = s.rel_l2 <= bar;
  std::printf("  %-22s vs ref rel_l2 %.5f max_abs %.3g >1ulp %.3f | bar %.5f  %s\n", name.c_str(), s.rel_l2, s.max_abs,
              s.gt1, bar, ok ? "ok" : "OVER");
  return ok;
}

bool judge(const std::string& name, const std::vector<bf16>& tela, const std::vector<bf16>& ref,
           const std::vector<float>& oracle) {
  const Stats direct = compare(tela, ref);
  const double e_tela = compare(tela, oracle).rel_l2, e_ref = compare(ref, oracle).rel_l2;
  const bool ok = e_tela <= oracle_slack * e_ref;
  std::printf("  %-22s vs ref rel_l2 %.5f >1ulp %.3f | vs fp32 oracle: tela %.5f ref %.5f (x%.2f)  %s\n",
              name.c_str(), direct.rel_l2, direct.gt1, e_tela, e_ref, e_tela / e_ref, ok ? "ok" : "OVER");
  return ok;
}

template <class T>
const T* upload(Arena& arena, const std::vector<T>& host) {
  arena.resize(std::max<std::size_t>(host.size() * sizeof(T), 256));
  if (!host.empty()) CUDA_CHECK(cudaMemcpy(arena.at(0), host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
  return reinterpret_cast<const T*>(arena.at(0));
}

template <class T>
std::vector<T> download(const T* device, std::size_t count) {
  return test_gpu::download_vec<T>(device, count);
}

bool check_conditioning(const recavsr::Conditioning& cond, const Safetensors& cap, const Safetensors& oracle) {
  bool ok = true;
  std::printf("conditioning (%d prompt tokens)\n", cond.tokens);
  ok &= report("temb", compare(download(cond.temb, recavsr::hidden), check::read<bf16>(cap, "temb")), exact_bar);
  ok &= report("timestep_proj",
               compare(download(cond.timestep_proj, std::size_t(recavsr::modulations) * recavsr::hidden),
                       check::read<bf16>(cap, "timestep_proj")),
               exact_bar);
  const std::size_t ctx = std::size_t(cond.tokens) * recavsr::hidden;
  ok &= judge("context", download(cond.context, ctx), check::read<bf16>(cap, "context"), check::read<float>(oracle, "context"));
  for (std::size_t i = 0; i < std::size(layers); ++i) {
    const std::string l = "l" + std::to_string(layers[i]);
    const recavsr::LayerConditioning& lc = cond.layers[i];
    ok &= report(l + ".modulation",
                 compare(download(lc.modulation, std::size_t(recavsr::modulations) * recavsr::hidden),
                         check::read<float>(cap, l + ".modulation")),
                 exact_bar);
    ok &= judge(l + ".cross_k", download(lc.cross_key, ctx), check::read<bf16>(cap, l + ".cross_k"),
                check::read<float>(oracle, l + ".cross_k"));
    ok &= judge(l + ".cross_v", download(lc.cross_value, ctx), check::read<bf16>(cap, l + ".cross_v"),
                check::read<float>(oracle, l + ".cross_v"));
  }
  return ok;
}

bool check_layer(const recavsr::Weights& w, const recavsr::Conditioning& cond, const recavsr::Rope& rope,
                 const Safetensors& cap, const Safetensors& oracle, std::size_t li, cudaStream_t stream) {
  const std::string l = "l" + std::to_string(layers[li]);
  const std::vector<bf16> hidden_in = check::read<bf16>(cap, l + ".in.hidden");
  const std::vector<std::int32_t> slots = check::read<std::int32_t>(cap, l + ".in.slots");
  const std::vector<std::int32_t> positions = check::read<std::int32_t>(cap, l + ".in.past_positions");
  const std::vector<std::int32_t> query = check::read<std::int32_t>(cap, l + ".in.query_positions");
  const int rows = int(hidden_in.size() / recavsr::hidden);
  const std::vector<int> slot_ids(slots.begin(), slots.end()), past_pos(positions.begin(), positions.end()),
      query_pos(query.begin(), query.end());

  Arena hidden_buf, key_buf, value_buf, past_k, past_v;
  bf16* hidden = const_cast<bf16*>(upload(hidden_buf, hidden_in));
  key_buf.resize(hidden_in.size() * sizeof(bf16));
  value_buf.resize(hidden_in.size() * sizeof(bf16));
  const recavsr::History history{upload(past_k, check::read<bf16>(cap, l + ".in.past_key")),
                                 upload(past_v, check::read<bf16>(cap, l + ".in.past_value")), slot_ids, past_pos};
  const recavsr::Step step{query_pos, history};
  const nn::Tensor<bf16> h{hidden, rows, recavsr::hidden};
  const nn::Tensor<bf16> k{reinterpret_cast<bf16*>(key_buf.at(0)), rows, recavsr::hidden};
  const nn::Tensor<bf16> v{reinterpret_cast<bf16*>(value_buf.at(0)), rows, recavsr::hidden};

  nn::Ctx measure = nn::Ctx::measure();
  recavsr::forward(measure, w.blocks[li], cond.layers[li], rope, step, h, k, v);
  Arena scratch;
  scratch.resize(measure.total_bytes());
  nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity(), stream);
  const gpu::Event start(cudaEventDefault), stop(cudaEventDefault);
  start.record(stream);
  recavsr::forward(c, w.blocks[li], cond.layers[li], rope, step, h, k, v);
  stop.record(stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  float ms = 0;
  CUDA_CHECK(cudaEventElapsedTime(&ms, start.get(), stop.get()));
  std::printf(" layer %d: %d rows, %zu history planes, %.1f ms, scratch %.0f MiB\n", layers[li], rows, slot_ids.size(),
              ms, double(measure.total_bytes()) / (1 << 20));

  bool ok = true;
  ok &= judge(l + ".hidden", download(h.data, h.numel()), check::read<bf16>(cap, l + ".out.hidden"),
              check::read<float>(oracle, l + ".hidden"));
  ok &= judge(l + ".k", download(k.data, k.numel()), check::read<bf16>(cap, l + ".out.k"), check::read<float>(oracle, l + ".k"));
  ok &= judge(l + ".v", download(v.data, v.numel()), check::read<bf16>(cap, l + ".out.v"), check::read<float>(oracle, l + ".v"));
  return ok;
}

}

int main() {
  return test_gpu::run("model_recavsr_block", [] {
    const Safetensors file(check::model("recavsr/transformer.safetensors"));
    const Safetensors prompt(check::model("recavsr/prompt.safetensors"));
    const std::filesystem::path capture = check::data("recavsr-phase1");
    const Safetensors cond_cap(capture / "conditioning.safetensors");
    gpu::Stream stream(true);

    const recavsr::Weights w = recavsr::Weights::load(file, layers, linear::Format::bf16, stream.get());
    const recavsr::Conditioning cond =
        recavsr::Conditioning::prepare(w, check::read<bf16>(prompt, "positive"), recavsr::inference_timestep, stream.get());
    bool ok = check_conditioning(cond, cond_cap, Safetensors(capture / "oracle_conditioning.safetensors"));
    const recavsr::Rope rope = recavsr::Rope::build(grid_h, grid_w, stream.get());
    for (int block = 1; block <= 3; ++block) {
      std::printf("block %d\n", block);
      const Safetensors cap(capture / ("block" + std::to_string(block) + ".safetensors"));
      const Safetensors oracle(capture / ("oracle_block" + std::to_string(block) + ".safetensors"));
      for (std::size_t li = 0; li < std::size(layers); ++li) ok &= check_layer(w, cond, rope, cap, oracle, li, stream.get());
    }
    check::require(ok, "ReCaVSR block further from the FP32 oracle than the bf16 reference");
  });
}
