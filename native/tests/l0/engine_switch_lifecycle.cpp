#include "test_gpu_utils.h"

#include "core/arena.h"
#include "core/check.h"
#include "core/heap.h"
#include "core/ring.h"
#include "core/safetensors.h"
#include "engine/engine_internal.h"
#include "engine/pipeline.h"
#include "h3/engine.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace h3;
namespace fs = std::filesystem;
using check::require;

constexpr std::size_t k_mib = std::size_t(1) << 20;
constexpr std::size_t k_alloc_bytes = 8 * k_mib;
constexpr std::size_t k_pin_bytes = 1 * k_mib;

std::vector<std::string> g_events;
std::size_t g_live_vram_bytes = 0;
std::size_t g_peak_vram_bytes = 0;
std::vector<std::string> g_last_b_extra;

bool has_extra(const engine::Options& opts, std::string_view needle) {
  return std::find(opts.extra.begin(), opts.extra.end(), needle) != opts.extra.end();
}

class MockPipeline final : public engine::Pipeline {
 public:
  MockPipeline(std::string tag, std::uint8_t pixel_val)
      : tag_(std::move(tag)), pixel_val_(pixel_val) {}

  ~MockPipeline() override {
    release_all();
    g_events.push_back(tag_ + ".dtor");
  }

  engine::ModelSpec spec() const override {
    return {tag_.c_str(), 12, 16, 16, 0.f, false, false};
  }

  engine::RenderMeta meta() const override {
    return {tag_, tag_ + "_ckpt", "BF16"};
  }

  void configure(const engine::Options& opts, const gpu::Profile&, cudaStream_t stream,
                 h3_progress_fn, void*) override {
    g_events.push_back(tag_ + ".configure");
    if (tag_ == "B") g_last_b_extra = opts.extra;
    release_all();
    (void)heap_.alloc(k_alloc_bytes);
    arena_.resize(2 * k_mib);
    pinned_ = try_pin(k_pin_bytes);
    account_add(heap_.mapped() + arena_.capacity());
    CUDA_CHECK(cudaMemsetAsync(reinterpret_cast<void*>(heap_.base_address()), pixel_val_, k_alloc_bytes, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (has_extra(opts, "fail-configure=1")) {
      throw std::runtime_error(tag_ + ": simulated mid-load configure failure");
    }
    configured_ = true;
  }

  engine::RenderResult render(const h3_inputs&, cudaStream_t stream, h3_progress_fn, void*) override {
    g_events.push_back(tag_ + ".render");
    if (!configured_) throw std::runtime_error(tag_ + ": not configured");
    if (heap_.is_parked()) heap_.restore(stream);
    if (arena_.capacity() == 0) arena_.resize(2 * k_mib);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    engine::RenderResult res;
    res.width = 16;
    res.height = 16;
    res.frame_count = 1;
    res.frames.assign(std::size_t(16) * 16 * 3, pixel_val_);
    return res;
  }

  void free_vram(cudaStream_t stream) override {
    g_events.push_back(tag_ + ".free_vram");
    if (stream) CUDA_CHECK(cudaStreamSynchronize(stream));
    release_all();
  }

 private:
  void account_add(std::size_t bytes) {
    tracked_bytes_ = bytes;
    g_live_vram_bytes += bytes;
    if (g_live_vram_bytes > g_peak_vram_bytes) g_peak_vram_bytes = g_live_vram_bytes;
  }

  void release_all() {
    if (tracked_bytes_ > 0) {
      g_live_vram_bytes -= tracked_bytes_;
      tracked_bytes_ = 0;
    }
    arena_.release();
    pinned_.reset();
    heap_.release_va();
  }

  std::string tag_;
  std::uint8_t pixel_val_ = 0;
  Heap heap_;
  Arena arena_;
  std::unique_ptr<Pinned> pinned_;
  std::size_t tracked_bytes_ = 0;
  bool configured_ = false;
};

void validate_mock(std::string_view tag, const engine::Options& opts) {
  if (has_extra(opts, "fail-validate=1"))
    throw std::runtime_error(std::string(tag) + ": validate rejected fail-validate=1");
}

}

namespace h3::engine::detail {

std::span<const Family> builtin_families() {
  static const Family k_fams[] = {
      {
          .name = "mock_a",
          .probe = [](const Safetensors& st) -> std::optional<ModelSpec> {
            if (!st.has("mock_a.weight")) return std::nullopt;
            return ModelSpec{"mock_a", 12, 16, 16, 0.f, false, false};
          },
          .validate = [](const Options& o) { validate_mock("A", o); },
          .find_default_ckpt = nullptr,
          .create = []() -> std::unique_ptr<Pipeline> { return std::make_unique<MockPipeline>("A", 0x11); },
          .quantize = nullptr,
      },
      {
          .name = "mock_b",
          .probe = [](const Safetensors& st) -> std::optional<ModelSpec> {
            if (!st.has("mock_b.weight")) return std::nullopt;
            return ModelSpec{"mock_b", 12, 16, 16, 0.f, false, false};
          },
          .validate = [](const Options& o) { validate_mock("B", o); },
          .find_default_ckpt = nullptr,
          .create = []() -> std::unique_ptr<Pipeline> { return std::make_unique<MockPipeline>("B", 0x22); },
          .quantize = nullptr,
      },
  };
  return k_fams;
}

bool try_quantize_encoder(const Options&, const std::filesystem::path&, h3_progress_fn, void*) {
  return false;
}

}

namespace {

using test_gpu::VramScope;

std::size_t find_event(const std::vector<std::string>& ev, std::string_view name, std::size_t from = 0) {
  for (std::size_t i = from; i < ev.size(); ++i)
    if (ev[i] == name) return i;
  return std::string::npos;
}

}

int main() {
  return test_gpu::run("engine_switch_lifecycle", [] {
    const VramScope baseline;
    const fs::path ckpt_a = check::scratch("switch_lc_a.safetensors");
    const fs::path ckpt_b = check::scratch("switch_lc_b.safetensors");
    const fs::path ckpt_unk = check::scratch("switch_lc_unk.safetensors");
    {
      std::vector<std::uint16_t> w(16, 0x3f80);
      const TensorView tv{Dtype::bf16, {4, 4}, reinterpret_cast<const std::byte*>(w.data()), w.size() * 2};
      write_safetensors(ckpt_a, std::vector<std::pair<std::string, TensorView>>{{"mock_a.weight", tv}});
      write_safetensors(ckpt_b, std::vector<std::pair<std::string, TensorView>>{{"mock_b.weight", tv}});
      write_safetensors(ckpt_unk, std::vector<std::pair<std::string, TensorView>>{{"alien.weight", tv}});
    }

    const std::string opt_a = "checkpoint=" + ckpt_a.string();
    const std::string opt_b = "checkpoint=" + ckpt_b.string();
    const std::string opt_unk = "checkpoint=" + ckpt_unk.string();

    g_events.clear();
    g_live_vram_bytes = 0;
    g_peak_vram_bytes = 0;

    const char* open_a_opts[] = {opt_a.c_str(), "a_only_flag=1"};
    h3_engine* eng = h3_open(open_a_opts, 2);
    require(eng != nullptr, std::string("h3_open(A) failed: ") + h3_error(nullptr));

    h3_output_spec spec{};
    require(h3_get_output_spec(eng, &spec) == 0 && std::string_view(spec.family) == "A" && spec.latent_c == 16,
            "h3_get_output_spec populated after open(A)");
    h3_inputs in{};
    h3_outputs out{};
    require(h3_render(eng, &in, &out) == 0 && out.frames != nullptr && out.frames[0] == 0x11, "render A");

    const std::size_t single_pipeline_peak = g_peak_vram_bytes;
    require(single_pipeline_peak >= k_alloc_bytes, "tracked single pipeline VRAM");

    {
      const std::size_t mark = g_events.size();
      const char* set_b_bad_val[] = {opt_b.c_str(), "fail-validate=1"};
      require(h3_set(eng, set_b_bad_val, 2) == 1, "B validate failure must return 1");
      require(find_event(g_events, "A.free_vram", mark) == std::string::npos &&
                  find_event(g_events, "A.dtor", mark) == std::string::npos,
              "A must stay untouched when B validate() throws");
      require(h3_render(eng, &in, &out) == 0 && out.frames != nullptr && out.frames[0] == 0x11,
              "A still renders after B validate failure");
    }

    {
      const std::size_t mark = g_events.size();
      const char* set_unk[] = {opt_unk.c_str()};
      require(h3_set(eng, set_unk, 1) == 1 && std::strstr(h3_error(eng), "unrecognized") != nullptr,
              "unrecognized checkpoint must fail with clear error");
      require(find_event(g_events, "A.free_vram", mark) == std::string::npos &&
                  find_event(g_events, "A.dtor", mark) == std::string::npos,
              "A must stay untouched on unrecognized checkpoint");
      require(h3_render(eng, &in, &out) == 0 && out.frames != nullptr && out.frames[0] == 0x11,
              "A still renders after unrecognized checkpoint");
    }

    {
      const std::size_t mark = g_events.size();
      g_last_b_extra.clear();
      const char* set_b_reset[] = {"reset=on", opt_b.c_str()};
      require(h3_set(eng, set_b_reset, 2) == 0, std::string("h3_set(reset=on, B) failed: ") + h3_error(eng));
      const std::size_t idx_free = find_event(g_events, "A.free_vram", mark);
      const std::size_t idx_dtor = find_event(g_events, "A.dtor", mark);
      const std::size_t idx_b_cfg = find_event(g_events, "B.configure", mark);
      require(idx_free != std::string::npos && idx_dtor != std::string::npos && idx_b_cfg != std::string::npos,
              "switch A->B must emit A.free_vram, A.dtor, B.configure");
      require(idx_free < idx_dtor && idx_dtor < idx_b_cfg,
              "A.free_vram and A.dtor MUST complete strictly before B.configure");
      require(g_peak_vram_bytes == single_pipeline_peak,
              "peak VRAM across A->B switch must never exceed max(A, B)");
      require(g_last_b_extra.empty(), "reset=on must prevent stale A-only opts.extra from leaking to B");
      require(h3_render(eng, &in, &out) == 0 && out.frames != nullptr && out.frames[0] == 0x22, "render B");
    }

    {
      const std::size_t mark = g_events.size();
      const char* set_a_ok[] = {"reset=on", opt_a.c_str()};
      require(h3_set(eng, set_a_ok, 2) == 0, std::string("switch B->A failed: ") + h3_error(eng));
      require(find_event(g_events, "B.dtor", mark) < find_event(g_events, "A.configure", mark),
              "B.dtor must precede A.configure");

      const std::size_t fail_mark = g_events.size();
      const char* set_b_fail[] = {"reset=on", opt_b.c_str(), "fail-configure=1"};
      require(h3_set(eng, set_b_fail, 3) == 1, "B mid-load configure failure must return 1");
      require(find_event(g_events, "A.dtor", fail_mark) != std::string::npos &&
                  find_event(g_events, "B.free_vram", fail_mark) != std::string::npos &&
                  find_event(g_events, "B.dtor", fail_mark) != std::string::npos,
              "mid-load B failure must roll back B and release A");
      require(g_live_vram_bytes == 0 && Pinned::total_pinned_bytes() == 0,
              "mid-load failure must leave 0 live VRAM and 0 pinned bytes");
      baseline.check_clean("after mid-load B failure");
      require(h3_render(eng, &in, &out) == 1, "h3_render after failed switch must fail");

      const char* recover_a[] = {"reset=on", opt_a.c_str()};
      require(h3_set(eng, recover_a, 2) == 0, std::string("recovery to A failed: ") + h3_error(eng));
      require(h3_render(eng, &in, &out) == 0 && out.frames != nullptr && out.frames[0] == 0x11,
              "render A succeeds after recovery");
    }

    require(h3_free_vram(eng) == 0, "h3_free_vram");
    require(g_live_vram_bytes == 0 && Pinned::total_pinned_bytes() == 0, "h3_free_vram releases all VRAM & pins");
    baseline.check_clean("after h3_free_vram");

    h3_close(eng);
    require(g_live_vram_bytes == 0 && Pinned::total_pinned_bytes() == 0, "h3_close leaves 0 VRAM & 0 pinned bytes");
    baseline.check_clean("after h3_close");

    for (const fs::path& p : {ckpt_a, ckpt_b, ckpt_unk}) {
      std::error_code ec;
      fs::remove(p, ec);
    }
  });
}
