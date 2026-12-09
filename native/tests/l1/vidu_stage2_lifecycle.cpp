#include "check.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/perf.h"
#include "h3/engine.h"
#include "l1/vidu_synth_fixtures.h"
#include "test_gpu_utils.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace h3;
namespace fs = std::filesystem;
using check::require;

struct SynthUniverse {
  check::ScratchDir tmp{"vidu_s3_lifecycle"};
  fs::path root;
  fs::path edit_ckpt;
  fs::path avatar_ckpt;
  fs::path edit_refiner;
  fs::path avatar_refiner;
  fs::path tok_alt;

  SynthUniverse() {
    root = tmp.dir / "vidu-s3";
    test_gpu::Rng rng(0x5301u);
    const vidu_synth::SynthViduSpec spec{};
    vidu_synth::write_synth_t5gemma(root / "t5gemma-9b-9b-prefixlm-it", spec.text_dim, spec.ffn, rng);
    tok_alt = root / "t5gemma-9b-9b-prefixlm-it/tokenizer_alt.json";
    vidu_synth::write_wan_encoder(root / "wan22_vae/Wan2.2_VAE.safetensors", spec.vid_ch, 8, rng);
    vidu_synth::write_wan_decoder(root / "lightvae/decoder.safetensors", spec.vid_ch, 8, true, true, rng);
    vidu_synth::write_synth_dac(root / "audio_vae", rng);
    vidu_synth::write_synth_wav2vec(root / "wav2vec2-base-960h", spec.speech_ch, rng);
    edit_ckpt = root / "editing-mini/backbone/quantized";
    avatar_ckpt = root / "avatar-mini/backbone/quantized";
    edit_refiner = root / "refiner/editing/quantized";
    avatar_refiner = root / "refiner/avatar/quantized";
    vidu_synth::write_synth_vidu_backbone(edit_ckpt, false, rng, spec);
    vidu_synth::write_synth_vidu_backbone(avatar_ckpt, true, rng, spec);
    vidu_synth::write_synth_vidu_refiner(edit_refiner, false, rng, spec);
    vidu_synth::write_synth_vidu_refiner(avatar_refiner, true, rng, spec);
  }
};

struct EngineGuard {
  h3_engine* eng = nullptr;
  explicit EngineGuard(const std::vector<std::string>& opts) {
    std::vector<const char*> ptrs;
    for (const std::string& o : opts) ptrs.push_back(o.c_str());
    eng = h3_open(ptrs.data(), static_cast<int>(ptrs.size()));
    require(eng != nullptr, std::string("h3_open failed: ") + h3_error(nullptr));
  }
  ~EngineGuard() { h3_close(eng); }
  EngineGuard(const EngineGuard&) = delete;
  EngineGuard& operator=(const EngineGuard&) = delete;

  int set(const std::vector<std::string>& opts) const {
    std::vector<const char*> ptrs;
    for (const std::string& o : opts) ptrs.push_back(o.c_str());
    return h3_set(eng, ptrs.data(), static_cast<int>(ptrs.size()));
  }

  void set_ok(const std::vector<std::string>& opts, const char* label) const {
    const int rc = set(opts);
    require(rc == 0, std::string(label) + ": " + h3_error(eng));
  }

  void render_ok(const h3_inputs& in, h3_outputs& out, const char* label) const {
    const int rc = h3_render(eng, &in, &out);
    require(rc == 0, std::string(label) + ": " + h3_error(eng));
  }
};

void run_tests() {
  SynthUniverse u;

  {
    const std::vector<std::string> edit_opts = {
        "checkpoint=" + u.edit_ckpt.string(),
        "quant=text=bf16",
        "attn=flash",
        "sink-frames=1",
        "kv-cache-frames=3",
    };
    EngineGuard eg(edit_opts);

    require(eg.set({"refiner=" + (u.tmp.dir / "nonexistent_refiner").string()}) != 0,
            "bad --refiner fails atomically");

    const std::vector<std::uint8_t> guide_rgb(9u * 32u * 32u * 3u, 110u);
    const std::vector<std::uint8_t> sheet_a(32u * 16u * 3u, 180u);
    const std::vector<std::uint8_t> sheet_transposed(16u * 32u * 3u, 180u);

    {
      const std::array<h3_picture, 2> bad_sheets = {{{sheet_a.data(), 32, 16, 0.0, 0}, {nullptr, 0, 0, 0.0, 0}}};
      h3_inputs bad_in{};
      bad_in.guide = guide_rgb.data();
      bad_in.guide_frames = 9;
      bad_in.guide_width = 32;
      bad_in.guide_height = 32;
      bad_in.sheets = bad_sheets.data();
      bad_in.sheet_count = 2;
      bad_in.prompt = "hi";
      bad_in.width = 64;
      bad_in.height = 64;
      bad_in.frames = 9;
      h3_outputs bad_out{};
      require(h3_render(eg.eng, &bad_in, &bad_out) != 0, "null/zero sheet[1] rejected cleanly");
      bad_in.sheets = nullptr;
      bad_in.sheet_count = 0;
      bad_in.width = 4128;
      bad_in.height = 64;
      require(h3_render(eg.eng, &bad_in, &bad_out) != 0, "width > 4096 rejected cleanly");
    }

    h3_inputs in{};
    in.guide = guide_rgb.data();
    in.guide_frames = 9;
    in.guide_width = 32;
    in.guide_height = 32;
    in.guide_fps = 24.0f;
    in.sheet = sheet_a.data();
    in.sheet_width = 32;
    in.sheet_height = 16;
    in.prompt = "hi";
    in.width = 64;
    in.height = 64;
    in.frames = 9;
    in.seed = 42;

    int progress_calls = 0;
    int last_step = -1;
    int preview_hits = 0;
    auto cb = [](void* p, const h3_progress_event* ev) {
      auto* st = static_cast<std::array<int, 3>*>(p);
      ++(*st)[0];
      if (ev->stage == H3_STAGE_STEP_X0) {
        require(ev->step >= (*st)[1], "monotonic progress step");
        (*st)[1] = ev->step;
        if (ev->decoded_rgb != nullptr) ++(*st)[2];
      }
    };
    std::array<int, 3> cb_state = {0, -1, 0};
    h3_set_progress(eg.eng, cb, &cb_state);

    h3_outputs out1{};
    eg.render_ok(in, out1, "Editing full 2-stage render failed");
    progress_calls = cb_state[0];
    last_step = cb_state[1];
    preview_hits = cb_state[2];
    require(out1.frame_count == 9 && out1.width == 64 && out1.height == 64 && out1.is_cache_hit == 0,
            "Editing full 2-stage output geometry & cold cache");
    require(progress_calls > 0 && last_step > 0 && preview_hits == 3,
            "monotonic progress & Stage-2 decoded_rgb previews fired");
    h3_set_progress(eg.eng, nullptr, nullptr);

    h3_outputs out2{};
    eg.render_ok(in, out2, "Editing cached render failed");
    require(out2.is_cache_hit == 1, "Stage0Cache hit on identical Editing inputs");

    in.sheet = sheet_transposed.data();
    in.sheet_width = 16;
    in.sheet_height = 32;
    h3_outputs out3{};
    eg.render_ok(in, out3, "Editing transposed render failed");
    require(out3.is_cache_hit == 0, "Stage0Cache invalidated on transposed same-byte-count image");

    eg.set_ok({"tokenizer=" + u.tok_alt.string()}, "tokenizer switch failed");
    h3_outputs out4{};
    eg.render_ok(in, out4, "post-tokenizer render failed");
    require(out4.is_cache_hit == 0, "Stage0Cache invalidated on --tokenizer change");

    eg.set_ok({"vram-budget=4gb"}, "bidirectional vram-budget shrink");
    eg.set_ok({"vram-budget=12gb"}, "bidirectional vram-budget grow");
    eg.set_ok({"vram-budget=auto"}, "bidirectional vram-budget reset");

    eg.set_ok({"no-refiner=on"}, "switch to LR-only");
    in.width = 32;
    in.height = 32;
    h3_outputs out_lr{};
    eg.render_ok(in, out_lr, "LR-only render failed");
    require(out_lr.width == 32 && out_lr.height == 32 && out_lr.is_cache_hit == 0,
            "LR-only geometry & Stage0Cache invalidation on --no-refiner");
    {
      std::lock_guard<std::mutex> lk(perf::state().notes_mu);
      require(perf::state().notes.contains("vidu_lr_only"), "LR-only latched vidu_lr_only perf note");
    }

    struct CancelCtx {
      h3_engine* eng;
      int seen = 0;
    } cancel_ctx{eg.eng, 0};
    h3_set_progress(
        eg.eng,
        [](void* p, const h3_progress_event* ev) {
          auto* c = static_cast<CancelCtx*>(p);
          if (ev->stage == H3_STAGE_STEP_X0 && ++c->seen == 1) h3_cancel(c->eng);
        },
        &cancel_ctx);
    h3_outputs out_cancel{};
    require(h3_render(eg.eng, &in, &out_cancel) != 0, "mid-render h3_cancel aborts render cleanly");
    h3_set_progress(eg.eng, nullptr, nullptr);
    require(h3_free_vram(eg.eng) == 0, "h3_free_vram succeeds");
  }

  test_gpu::VramScope vram;
  {
    const std::string ref_tl = R"([{"start":0.0,"images":[0]},{"start":1.0,"images":[1]}])";
    const std::string prompt_tl = R"([{"start":0.0,"end":1.0,"prompt":"hi"},{"start":1.0,"end":3.0,"prompt":"hi a"}])";
    const std::vector<std::string> av_opts = {
        "checkpoint=" + u.avatar_ckpt.string(),
        "quant=text=bf16",
        "attn=flash",
        "sink-frames=1",
        "kv-cache-frames=4",
        "prompt-timeline=" + prompt_tl,
        "ref-timeline=" + ref_tl,
        "cuda-graph=on",
    };
    EngineGuard eg(av_opts);

    std::vector<std::uint8_t> img0(32u * 32u * 3u, 90u);
    std::vector<std::uint8_t> img1(32u * 32u * 3u, 210u);
    for (std::size_t i = 0; i < img1.size(); ++i) img1[i] = static_cast<std::uint8_t>((i * 13 + 7) & 255u);
    const std::array<h3_picture, 2> sheets = {{{img0.data(), 32, 32, 0.0, 0}, {img1.data(), 32, 32, 0.0, 0}}};
    std::vector<float> audio(24000u * 4u, 0.05f);

    h3_inputs in{};
    in.sheets = sheets.data();
    in.sheet_count = 2;
    in.audio = audio.data();
    in.audio_samples = static_cast<int>(audio.size());
    in.audio_rate = 24000;
    in.audio_channels = 1;
    in.width = 64;
    in.height = 64;
    in.frames = 1 + 12 * 5;
    in.seed = 77;

    h3_outputs out_graph{};
    eg.render_ok(in, out_graph, "Avatar steady-state CUDA-graph render failed");
    require(out_graph.frame_count == 61 && out_graph.width == 64 && out_graph.height == 64 &&
                out_graph.audio_rate == 48000 && out_graph.audio_samples == 61 * 2000,
            "Avatar 2-stage output frames & 48kHz mux audio match expected shape");
    require(perf::state().cuda_graph.replays.load() > 0,
            "Avatar steady-state render achieved cuda_graph.replays > 0");
    const std::vector<float> lat_graph(out_graph.latent, out_graph.latent + out_graph.latent_floats);

    eg.set_ok({"cuda-graph=off"}, "disable cuda-graph");
    h3_outputs out_eager{};
    eg.render_ok(in, out_eager, "Avatar eager render failed");
    require(out_eager.latent_floats == lat_graph.size(), "graph vs eager latent size match");
    float max_diff = 0.0f;
    for (std::size_t i = 0; i < lat_graph.size(); ++i) {
      max_diff = std::max(max_diff, std::fabs(lat_graph[i] - out_eager.latent[i]));
    }
    require(max_diff < 1e-4f, "Avatar cuda-graph vs eager parity failed: max_diff=" + std::to_string(max_diff));

    eg.set_ok({"cuda-graph=on", "gpu-limit=50"}, "enable cuda-graph with gpu-limit=50");
    in.frames = 1 + 12 * 1;
    h3_outputs out_paced{};
    eg.render_ok(in, out_paced, "Avatar paced render failed");
    const char* off_reason = perf::state().cuda_graph.off_reason.load();
    require(off_reason != nullptr && std::string_view(off_reason) == "gpu_limit" &&
                !perf::state().cuda_graph.warn_off.load(),
            "cuda-graph=on + gpu-limit=50 records OFF(gpu_limit) without capture_failed warning");
  }

  vram.check_clean("vidu_stage2_lifecycle");
}

}  // namespace

int main() { return test_gpu::run("vidu_stage2_lifecycle", run_tests); }
