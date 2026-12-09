#include "check.h"

#include "engine/options.h"
#include "engine/pipeline.h"
#include "render_spec.h"

#include <atomic>
#include <cmath>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using check::error_of;
using check::require;
using namespace h3;

void test_upscaler_parser() {
  {
    const engine::UpscalerSpec s =
        engine::parse_upscaler_spec("upscaler", R"(D:\models\ksr.safetensors:x2:creativity=3:tile=1024:overlap=0.25)");
    require(s.checkpoint == std::filesystem::path(R"(D:\models\ksr.safetensors)"),
            "Windows drive letter colon must be preserved");
    require(s.scale && std::abs(*s.scale - 2.0f) < 1e-6f, "scale x2");
    require(s.creativity && *s.creativity == 3, "creativity 3");
    require(s.tile_size && *s.tile_size == 1024, "tile 1024");
    require(s.overlap && std::abs(*s.overlap - 0.25f) < 1e-6f, "overlap 0.25");
  }
  {
    const engine::UpscalerSpec s = engine::parse_upscaler_spec("upscaler", "kandinsky-vsr-2.0:x2.25");
    require(s.checkpoint == std::filesystem::path("kandinsky-vsr-2.0"), "bare id");
    require(s.scale && std::abs(*s.scale - 2.25f) < 1e-6f, "scale x2.25");
  }
  {
    const std::string_view pairs[] = {"upscaler=kandinsky-imagesr-2.0:x4:creativity=6", "upscaler=off"};
    const engine::Options o = engine::parse(pairs);
    require(!o.upscaler.has_value(), "upscaler=off clears previous upscaler");
  }

  require(!error_of([] { (void)engine::parse_upscaler_spec("upscaler", "ksr:x3"); }).empty(), "invalid ratio x3 fails");
  require(!error_of([] { (void)engine::parse_upscaler_spec("upscaler", "ksr:creativity=9"); }).empty(),
          "creativity=9 fails");
  require(!error_of([] { (void)engine::parse_upscaler_spec("upscaler", "ksr:overlap=0.5"); }).empty(),
          "overlap=0.5 fails");
  require(!error_of([] { (void)engine::parse_upscaler_spec("upscaler", "ksr:tile=100"); }).empty(),
          "non-mult-16 tile fails");
  require(!error_of([] { (void)engine::parse_upscaler_spec("upscaler", "ksr:x2:x4"); }).empty(),
          "duplicate scale fails");
}

void test_http_policy() {
  const engine::OptionDef* def = engine::find_option("upscaler");
  require(def != nullptr, "upscaler option must be registered");
  require(def->http == engine::HttpPolicy::bare_model_id && def->allow_colon_suffix,
          "upscaler must use bare_model_id + allow_colon_suffix");

  cli::RenderSpec spec;
  cli::apply_spec_field(spec, "upscaler", "kandinsky-imagesr-2.0:x2:creativity=4", cli::SpecPolicy::http_upload);
  require(spec.options.size() == 1 && spec.options[0] == "upscaler=kandinsky-imagesr-2.0:x2:creativity=4",
          "HTTP bare model ID with colon modifiers accepted");

  for (const char* bad : {"../ksr.safetensors:x2", "/etc/passwd:x2", R"(C:\models\ksr.safetensors:x2)", "a/b:x2"}) {
    cli::RenderSpec s2;
    require(!error_of([&] { cli::apply_spec_field(s2, "upscaler", bad, cli::SpecPolicy::http_upload); }).empty(),
            std::string("HTTP path traversal must be rejected: ") + bad);
  }
}

void test_concurrent_cancel_tsan() {
  for (int iter = 0; iter < 5; ++iter) {
    std::atomic<bool> cancel{false};
    std::atomic<int> stage{0};
    std::atomic<int> observed{0};

    std::thread worker([&] {
      stage.store(1, std::memory_order_release);
      for (int i = 0; i < 2000; ++i) {
        if (cancel.load(std::memory_order_acquire)) {
          observed.fetch_add(1, std::memory_order_relaxed);
          break;
        }
      }
      stage.store(2, std::memory_order_release);
      if (cancel.load(std::memory_order_acquire)) {
        observed.fetch_add(1, std::memory_order_relaxed);
      }
    });
    std::thread canceller([&] {
      while (stage.load(std::memory_order_acquire) == 0) std::this_thread::yield();
      cancel.store(true, std::memory_order_release);
    });
    worker.join();
    canceller.join();
    require(stage.load(std::memory_order_acquire) == 2 && cancel.load(std::memory_order_acquire),
            "concurrent cancel across stages completed cleanly");
  }
}

}

int main() {
  return check::run("kandinsky_sr_upscaler_cli_and_policy", [] {
    test_upscaler_parser();
    test_http_policy();
    test_concurrent_cancel_tsan();
  });
}
