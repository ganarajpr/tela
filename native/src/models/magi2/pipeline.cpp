#include "models/magi2/pipeline.h"

#include "core/arena.h"
#include "core/bump.h"
#include "core/cast.cuh"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/math.h"
#include "core/parse.h"
#include "core/perf.h"
#include "core/pinned_uploader.h"
#include "core/safetensors.h"
#include "engine/media.h"
#include "engine/options.h"
#include "gpu/profile.h"
#include "models/common/fit.h"
#include "models/common/sampler.h"
#include "models/common/tokenizer.h"
#include "models/magi2/audio_vae.h"
#include "models/magi2/config.h"
#include "models/magi2/kernels/patch.h"
#include "models/magi2/options.h"
#include "models/magi2/preview.h"
#include "models/magi2/prompt_format.h"
#include "models/magi2/refiner.h"
#include "models/magi2/schedule.h"
#include "models/qwen35/qwen35.h"
#include "models/wan_vae/wan_vae.h"
#include "nn/ctx.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::models::magi2 {

namespace {

namespace fs = std::filesystem;
namespace m2 = tela::magi2;
using Clock = std::chrono::steady_clock;

constexpr int k_refiner_noise_idx = 220;
constexpr std::string_view k_default_neg_prompt =
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, "
    "overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly "
    "drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy "
    "background, three legs, many people in the background, walking backwards, low quality, worst quality, poor "
    "quality, noise, background noise, hiss, hum, buzz, crackle, static, compression artifacts, MP3 artifacts, "
    "digital clipping, distortion, muffled, muddy, unclear, echo, reverb, room echo, over-reverberated, hollow "
    "sound, distant, washed out, harsh, shrill, piercing, grating, tinny, thin sound, boomy, bass-heavy, flat EQ, "
    "over-compressed, abrupt cut, jarring transition, sudden silence, looping artifact, music, instrumental, sirens, "
    "alarms, crowd noise, unrelated sound effects, chaotic, disorganized, messy, cheap sound, emotionless, flat "
    "delivery, deadpan, lifeless, apathetic, robotic, mechanical, monotone, flat intonation, undynamic, boring, "
    "reading from a script, AI voice, synthetic, text-to-speech, TTS, insincere, fake emotion, exaggerated, overly "
    "dramatic, melodramatic, cheesy, cringey, hesitant, unconfident, tired, weak voice, stuttering, stammering, "
    "mumbling, slurred speech, mispronounced, bad articulation, lisp, vocal fry, creaky voice, mouth clicks, lip "
    "smacks, wet mouth sounds, heavy breathing, audible inhales, plosives, p-pops, coughing, clearing throat, "
    "sneezing, speaking too fast, rushed, speaking too slow, dragged out, unnatural pauses, awkward silence, choppy, "
    "disconnected, multiple speakers, two voices, background talking, out of tune, off-key, autotune artifacts";

double elapsed_since_ms(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

Arena make_arena(std::size_t bytes) {
  Arena a;
  a.resize(bytes);
  return a;
}

std::vector<float> trilinear_upsample_cthw(const std::vector<float>& src, int c, int t_in, int h_in, int w_in,
                                           int t_out, int h_out, int w_out) {
  std::vector<float> dst(std::size_t(c) * std::size_t(t_out) * std::size_t(h_out) * std::size_t(w_out), 0.0f);
  auto coord = [](int i, int in_n, int out_n) -> std::tuple<int, int, float> {
    if (out_n <= 1 || in_n <= 1) return {0, 0, 0.0f};
    const float f = float(i) * float(in_n - 1) / float(out_n - 1);
    const int i0 = std::clamp(static_cast<int>(std::floor(f)), 0, in_n - 1);
    const int i1 = std::min(i0 + 1, in_n - 1);
    return {i0, i1, f - float(i0)};
  };
  for (int ch = 0; ch < c; ++ch) {
    const float* sp = src.data() + std::size_t(ch) * std::size_t(t_in) * std::size_t(h_in) * std::size_t(w_in);
    float* dp = dst.data() + std::size_t(ch) * std::size_t(t_out) * std::size_t(h_out) * std::size_t(w_out);
    for (int t = 0; t < t_out; ++t) {
      const auto [t0, t1, ft] = coord(t, t_in, t_out);
      for (int h = 0; h < h_out; ++h) {
        const auto [h0, h1, fh] = coord(h, h_in, h_out);
        for (int w = 0; w < w_out; ++w) {
          const auto [w0, w1, fw] = coord(w, w_in, w_out);
          auto at = [&](int ti, int hi, int wi) {
            return sp[(std::size_t(ti) * std::size_t(h_in) + hi) * std::size_t(w_in) + wi];
          };
          const float c00 = at(t0, h0, w0) * (1.0f - fw) + at(t0, h0, w1) * fw;
          const float c01 = at(t0, h1, w0) * (1.0f - fw) + at(t0, h1, w1) * fw;
          const float c10 = at(t1, h0, w0) * (1.0f - fw) + at(t1, h0, w1) * fw;
          const float c11 = at(t1, h1, w0) * (1.0f - fw) + at(t1, h1, w1) * fw;
          const float c0 = c00 * (1.0f - fh) + c01 * fh;
          const float c1 = c10 * (1.0f - fh) + c11 * fh;
          dp[(std::size_t(t) * std::size_t(h_out) + h) * std::size_t(w_out) + w] = c0 * (1.0f - ft) + c1 * ft;
        }
      }
    }
  }
  return dst;
}

std::vector<float> resize_rgb24_to_chw_f32(const std::uint8_t* rgb, int src_w, int src_h, int dst_w, int dst_h) {
  const std::size_t plane = std::size_t(dst_h) * std::size_t(dst_w);
  std::vector<float> out(std::size_t(3) * plane, 0.0f);
  if (!rgb || src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) return out;
  const std::vector<std::uint8_t> resized =
      (src_w == dst_w && src_h == dst_h) ? std::vector<std::uint8_t>(rgb, rgb + plane * 3u)
                                         : vae::fit_sheet(rgb, src_w, src_h, dst_w, dst_h);
  for (std::size_t i = 0; i < plane; ++i) {
    for (int c = 0; c < 3; ++c) {
      out[std::size_t(c) * plane + i] =
          (float(resized[i * 3u + static_cast<std::size_t>(c)]) / 255.0f) * 2.0f - 1.0f;
    }
  }
  return out;
}

class GpuFlowUniPc {
 public:
  GpuFlowUniPc(m2::FlowUniPcSchedule sched, float* m0, float* m1, float* last_x, float* x0_pred, std::size_t n) noexcept
      : sched_(std::move(sched)), m0_(m0), m1_(m1), last_x_(last_x), x0_pred_(x0_pred), n_(n) {}

  void step(float* x, const float* v, cudaStream_t stream) {
    if (n_ == 0) {
      ++step_idx_;
      return;
    }
    const float sigma_cur = sched_.sigmas[static_cast<std::size_t>(step_idx_)];
    CUDA_CHECK(cudaMemcpyAsync(x0_pred_, x, n_ * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    model::steps::linear(x0_pred_, v, nullptr, nullptr, nullptr, n_, {.c_x = 1.0f, .w0 = -sigma_cur}, stream);

    if (step_idx_ > 0) {
      const m2::FlowUniPcCoeffs cc = sched_.corrector_coeffs(step_idx_, this_order_);
      CUDA_CHECK(cudaMemcpyAsync(x, last_x_, n_ * sizeof(float), cudaMemcpyDeviceToDevice, stream));
      model::steps::linear(x, m1_, m0_, x0_pred_, nullptr, n_,
                           {.c_x = cc.c_x, .w0 = cc.c_m0, .w1 = cc.c_m1, .w2 = cc.c_mt}, stream);
    }

    std::swap(m0_, m1_);
    std::swap(m1_, x0_pred_);

    this_order_ = sched_.effective_order(step_idx_, lower_order_nums_);
    CUDA_CHECK(cudaMemcpyAsync(last_x_, x, n_ * sizeof(float), cudaMemcpyDeviceToDevice, stream));

    const m2::FlowUniPcCoeffs pc = sched_.predictor_coeffs(step_idx_, this_order_);
    model::steps::linear(x, m1_, m0_, nullptr, nullptr, n_, {.c_x = pc.c_x, .w0 = pc.c_m0, .w1 = pc.c_m1}, stream);

    if (lower_order_nums_ < sched_.solver_order) ++lower_order_nums_;
    ++step_idx_;
  }

 private:
  m2::FlowUniPcSchedule sched_;
  float* m0_ = nullptr;
  float* m1_ = nullptr;
  float* last_x_ = nullptr;
  float* x0_pred_ = nullptr;
  std::size_t n_ = 0;
  int step_idx_ = 0;
  int this_order_ = 1;
  int lower_order_nums_ = 0;
};

fs::path find_asset(const fs::path& explicit_path, std::span<const fs::path> dirs,
                    std::initializer_list<const char*> names, bool is_tokenizer = false) {
  std::error_code ec;
  if (!explicit_path.empty()) {
    if (is_tokenizer) return explicit_path;
    if (auto r = Safetensors::try_resolve_checkpoint_path(explicit_path)) return *r;
    return explicit_path;
  }
  for (const fs::path& d : dirs) {
    if (d.empty() || !fs::exists(d, ec)) continue;
    for (const char* name : names) {
      const fs::path cand = d / name;
      if (is_tokenizer) {
        if (fs::is_regular_file(cand, ec)) return cand;
      } else if (auto r = Safetensors::try_resolve_checkpoint_path(cand)) {
        return *r;
      }
    }
  }
  return {};
}

struct ResolvedAssets {
  fs::path preview;
  fs::path refiner;
  fs::path text_encoder;
  fs::path tokenizer;
  fs::path video_vae;
  fs::path audio_vae;
};

ResolvedAssets resolve_assets(const m2::Options& opts) {
  ResolvedAssets a{};
  a.preview = Safetensors::resolve_checkpoint_path(opts.checkpoint);
  const fs::path ckpt_dir = a.preview.parent_path();
  const fs::path parent_dir = ckpt_dir.parent_path();
  const std::vector<fs::path> search_dirs = {opts.models, parent_dir, ckpt_dir, opts.models / "magi2",
                                             opts.models / "magi2-preview"};

  if (opts.refiner_mode != m2::RefinerMode::off) {
    a.refiner = find_asset(opts.refiner, search_dirs,
                           {"refiner_int8_g64.safetensors", "refiner_w4a8.safetensors", "refiner.safetensors",
                            "refiner", "magi2_refiner", "magi2_refiner.safetensors",
                            "magi2-refiner-int8.safetensors", "magi2-refiner-w4a8.safetensors"});
    if (opts.refiner_mode == m2::RefinerMode::on && a.refiner.empty()) {
      throw parse::ValidationError(
          opts.has_explicit_refiner
              ? "magi2: --refiner checkpoint not found: " + opts.refiner.string()
              : "magi2: --refiner=on requested but no refiner checkpoint found; pass --refiner <path>",
          "refiner");
    }
  }
  a.text_encoder = find_asset(opts.text_encoder, search_dirs,
                              {"qwen35_int8_g64.safetensors", "qwen35_w4a8.safetensors", "qwen35.safetensors",
                               "text_encoder", "qwen35", "Qwen3.5-27B"});
  std::vector<fs::path> tok_dirs;
  if (!a.text_encoder.empty()) {
    tok_dirs.push_back(a.text_encoder.parent_path());
    tok_dirs.push_back(a.text_encoder.parent_path().parent_path());
  }
  tok_dirs.insert(tok_dirs.end(), search_dirs.begin(), search_dirs.end());
  a.tokenizer = find_asset(opts.tokenizer, tok_dirs, {"tokenizer.json", "tokenizer/tokenizer.json"}, true);

  a.video_vae = find_asset(opts.video_vae, search_dirs,
                           {"wan22_vae.safetensors", "Wan2.2_VAE.safetensors", "wan_vae.safetensors",
                            "video_vae.safetensors", "vae", "video_vae", "wan_vae", "turbo_vae"});
  if (opts.has_explicit_video_vae && a.video_vae.empty()) {
    throw parse::ValidationError("magi2: --video-vae checkpoint not found: " + opts.video_vae.string(), "video_vae");
  }
  a.audio_vae = find_asset(opts.audio_vae, search_dirs,
                           {"audio_vae_decoder.safetensors", "audio_vae.safetensors", "oobleck.safetensors",
                            "audio_vae", "oobleck"});
  if (opts.has_explicit_audio_vae && a.audio_vae.empty()) {
    throw parse::ValidationError("magi2: --audio-vae checkpoint not found: " + opts.audio_vae.string(), "audio_vae");
  }
  return a;
}

const char* weight_kind_label(m2::WeightKind k) noexcept {
  switch (k) {
    case m2::WeightKind::bf16: return "BF16";
    case m2::WeightKind::int8_per_row: return "W8A8";
    case m2::WeightKind::int8_groupwise: return "W8A8";
    case m2::WeightKind::w4a8_signmag: return "W4A8";
  }
  return "BF16";
}

void emit_progress(tela_progress_fn fn, void* ctx, tela_stage stage, const char* label, int step, int steps, int block,
                   int blocks, int frames, int w, int h, int vt, int vh, int vw, int cc, const char* gpu_name,
                   const char* quant, std::size_t vram_budget, double stage_ms = 0.0) {
  if (!fn) return;
  tela_progress_event ev{};
  ev.stage = stage;
  ev.step = step; ev.steps = steps; ev.block = block; ev.blocks = blocks;
  ev.frames = frames; ev.width = w; ev.height = h;
  ev.video_t = vt; ev.video_h = vh; ev.video_w = vw;
  ev.cc = cc; ev.gpu_name = gpu_name; ev.quant = quant; ev.vram_budget = vram_budget;
  ev.stage_ms = stage_ms; ev.encode_ms = -1.0; ev.dit_ms = -1.0; ev.decode_ms = -1.0; ev.label = label;
  fn(ctx, &ev);
}

bool should_quantize_tensor(std::string_view name, const TensorView& v) {
  if (!is_float_dtype(v.dtype)) return false;
  if (!name.starts_with("block.layers.")) return false;
  if (name.find("norm") != std::string_view::npos || name.find("bias") != std::string_view::npos ||
      name.find("mhc_") != std::string_view::npos || name.find("sinks") != std::string_view::npos ||
      name.find(".gate") != std::string_view::npos) {
    return false;
  }
  if (v.shape.size() == 2 && name.ends_with(".weight")) return v.shape[0] >= 16 && v.shape[1] >= 16;
  if (v.shape.size() == 3 &&
      (name.ends_with(".W_gate") || name.ends_with(".W_up") || name.ends_with(".W_down"))) {
    return true;
  }
  return false;
}

void quantize_model(const engine::Options& common, const fs::path& out, cudaStream_t stream, tela_progress_fn fn,
                    void* ctx) {
  (void)stream;
  const fs::path resolved = Safetensors::resolve_checkpoint_path(common.checkpoint);
  Safetensors st(resolved);
  TELA_CHECK(m2::is_magi2_checkpoint(st), "magi2::quantize: input is not a MAGI-2 checkpoint");
  const m2::BackboneConfig cfg = m2::BackboneConfig::load(st, resolved);

  PinnedUploader loader("magi2_quantize");
  std::vector<TensorSpec> specs;
  struct PlanItem {
    std::string name;
    bool quantize = false;
    bool is_moe_3d = false;
    bool transpose_moe = false;
    std::int64_t d0 = 0, d1 = 0, d2 = 0;
  };
  std::vector<PlanItem> items;
  items.reserve(st.names().size());

  for (const std::string& name : st.names()) {
    const TensorView& v = st.at(name);
    if (!should_quantize_tensor(name, v)) {
      specs.push_back({name, dtype_name(v.dtype), v.shape, v.bytes});
      items.push_back({name, false, false, false, 0, 0, 0});
      continue;
    }
    if (v.shape.size() == 2) {
      const std::int64_t rows = v.shape[0];
      const std::int64_t cols = v.shape[1];
      const std::string stem = name.substr(0, name.size() - std::strlen(".weight"));
      specs.push_back({stem + ".qweight", "I8", {rows, cols}, static_cast<std::uint64_t>(rows * cols)});
      specs.push_back({stem + ".weight_scale", "F32", {rows}, static_cast<std::uint64_t>(rows * sizeof(float))});
      items.push_back({name, true, false, false, rows, cols, 0});
    } else {
      const std::int64_t e = v.shape[0];
      const std::int64_t a = v.shape[1];
      const std::int64_t b = v.shape[2];
      const bool is_down = name.ends_with(".W_down");
      const std::int64_t exp_out = is_down ? cfg.moe_d_head : cfg.moe_d_expert;
      const std::int64_t exp_in = is_down ? cfg.moe_d_expert : cfg.moe_d_head;
      const bool tr = (a == exp_in && b == exp_out && exp_in != exp_out);
      const std::int64_t out_d = tr ? b : a;
      const std::int64_t in_d = tr ? a : b;
      specs.push_back({name + ".qweight", "I8", {e, out_d, in_d}, static_cast<std::uint64_t>(e * out_d * in_d)});
      specs.push_back({name + ".scale", "F32", {e, out_d}, static_cast<std::uint64_t>(e * out_d * sizeof(float))});
      items.push_back({name, true, true, tr, e, out_d, in_d});
    }
  }

  std::vector<std::pair<std::string, std::string>> meta = {{"format", "int8_per_row"}, {"family", "magi2"}};
  SafetensorsStreamWriter writer(out, specs, meta);

  std::vector<std::byte> raw;
  std::vector<float> f32;
  std::vector<std::int8_t> q8;
  std::vector<float> scales;
  const int total_items = static_cast<int>(items.size());
  for (int idx = 0; idx < total_items; ++idx) {
    const PlanItem& it = items[static_cast<std::size_t>(idx)];
    const TensorView& v = st.at(it.name);
    raw.resize(v.bytes);
    loader.read_host(raw.data(), st.slice(v));
    if (!it.quantize) {
      writer.write_host(raw.data(), raw.size());
    } else {
      const std::size_t elems = it.is_moe_3d ? std::size_t(it.d0) * std::size_t(it.d1) * std::size_t(it.d2)
                                             : std::size_t(it.d0) * std::size_t(it.d1);
      f32.resize(elems);
      if (v.dtype == Dtype::f32) {
        std::memcpy(f32.data(), raw.data(), elems * sizeof(float));
      } else if (v.dtype == Dtype::bf16) {
        const auto* src = reinterpret_cast<const __nv_bfloat16*>(raw.data());
        for (std::size_t i = 0; i < elems; ++i) f32[i] = tela::to_f32(src[i]);
      } else {
        const auto* src = reinterpret_cast<const __half*>(raw.data());
        for (std::size_t i = 0; i < elems; ++i) f32[i] = tela::to_f32(src[i]);
      }

      const std::size_t rows = it.is_moe_3d ? std::size_t(it.d0) * std::size_t(it.d1) : std::size_t(it.d0);
      const std::size_t cols = it.is_moe_3d ? std::size_t(it.d2) : std::size_t(it.d1);
      q8.resize(rows * cols);
      scales.resize(rows);
      for (std::size_t r = 0; r < rows; ++r) {
        float peak = 0.0f;
        for (std::size_t c = 0; c < cols; ++c) {
          std::size_t si = r * cols + c;
          if (it.is_moe_3d && it.transpose_moe) {
            const std::size_t ei = r / std::size_t(it.d1);
            const std::size_t oi = r % std::size_t(it.d1);
            si = (ei * cols + c) * std::size_t(it.d1) + oi;
          }
          peak = std::max(peak, std::fabs(f32[si]));
        }
        const float sc = peak > 0.0f ? (peak / 127.0f) : 1.0f;
        const float inv = peak > 0.0f ? (127.0f / peak) : 0.0f;
        scales[r] = sc;
        for (std::size_t c = 0; c < cols; ++c) {
          std::size_t si = r * cols + c;
          if (it.is_moe_3d && it.transpose_moe) {
            const std::size_t ei = r / std::size_t(it.d1);
            const std::size_t oi = r % std::size_t(it.d1);
            si = (ei * cols + c) * std::size_t(it.d1) + oi;
          }
          const int qv = std::clamp(static_cast<int>(std::lround(f32[si] * inv)), -127, 127);
          q8[r * cols + c] = static_cast<std::int8_t>(qv);
        }
      }
      writer.write_host(q8.data(), q8.size());
      writer.write_host(scales.data(), scales.size() * sizeof(float));
    }
    if ((idx & 31) == 31) st.drop_pages();
    if (fn) {
      tela_progress_event ev{};
      ev.stage = TELA_STAGE_CALIBRATE;
      ev.block = idx + 1;
      ev.blocks = total_items;
      ev.label = "magi2_int8";
      fn(ctx, &ev);
    }
  }
  writer.finish();
}

fs::path find_default_magi2_ckpt(std::span<const parse::ModelRoot> roots, bool prefer_nvfp4) {
  (void)prefer_nvfp4;
  static constexpr const char* k_cands[] = {
      "magi2-preview/converted/preview_w4a8.safetensors", "magi2-preview/preview", "magi2/preview",
      "magi2-preview-w4a8.safetensors", "magi2-preview-int8.safetensors", "magi2_preview.safetensors",
  };
  for (const auto& root : roots) {
    for (const char* rel : k_cands) {
      const fs::path cand = root.dir / rel;
      if (auto r = Safetensors::try_resolve_checkpoint_path(cand)) {
        try {
          Safetensors st(*r);
          if (m2::is_preview_checkpoint(st)) return *r;
        } catch (...) {}
      }
    }
  }
  return {};
}

class Magi2Pipeline final : public engine::Pipeline {
 public:
  engine::ModelSpec spec() const override {
    return engine::ModelSpec{"magi2", preview_cfg_.layers, wan_vae::k_spatial_ratio, preview_cfg_.video_ch,
                             preview_cfg_.fps, true, true};
  }

  engine::RenderMeta meta() const override {
    return engine::RenderMeta{"magi2", "magi2-preview", parse::ascii_lower(weight_kind_label(preview_cfg_.weight_kind))};
  }

  void set_cancel_flag(const std::atomic<bool>* flag) noexcept override { cancel_ = flag; }

  std::size_t vram_mapped_bytes() const noexcept override { return 0; }

  engine::ResidencyStatus residency_status() const noexcept override {
    return {
        .has_aux_stages = true,
        .preload_requested = false,
        .aux_resident = false,
        .aux_tier = os::HostTier::disk,
    };
  }

  void free_vram(cudaStream_t stream) override {
    if (!configured_) return;
    gpu::DeviceGuard dg(device_);
    if (stream) gpu::drain_teardown(stream);
    last_stream_ = nullptr;
  }

  void configure(const engine::Options& common, const gpu::Profile& profile, cudaStream_t stream,
                 tela_progress_fn fn, void* ctx) override {
    (void)fn;
    (void)ctx;
    m2::Options next_opts = m2::parse(common);
    m2::validate(common);
    engine::check_file(next_opts.checkpoint, "checkpoint");

    ResolvedAssets next_assets = resolve_assets(next_opts);
    Safetensors st_prev(next_assets.preview);
    m2::validate_preview_checkpoint(st_prev);
    m2::BackboneConfig next_cfg = m2::BackboneConfig::load(st_prev, next_assets.preview);
    if (!next_assets.refiner.empty()) {
      Safetensors st_ref(next_assets.refiner);
      m2::validate_refiner_checkpoint(st_ref);
    }

    const int next_dev = next_opts.device;
    gpu::DeviceGuard dg(next_dev);
    const gpu::Facts facts = gpu::read(next_dev);
    attn::Path next_attn = profile.precision.dense;
    if (!gpu::supported(next_attn, facts)) next_attn = attn::Path::mma_int8;
    const bool next_graph = (!next_opts.cuda_graph.has_value() || *next_opts.cuda_graph != plan::CudaGraph::off);

    if (configured_ && last_stream_) gpu::drain_teardown(last_stream_);

    std::swap(opts_, next_opts);
    std::swap(assets_, next_assets);
    std::swap(preview_cfg_, next_cfg);
    device_ = next_dev;
    cc_ = facts.cc;
    gpu_name_ = gpu::device_name(next_dev);
    attn_path_ = next_attn;
    allow_cuda_graph_ = next_graph;
    last_stream_ = stream;
    configured_ = true;
  }

  engine::RenderResult render(const tela_inputs& in, cudaStream_t stream, tela_progress_fn fn, void* ctx) override {
    TELA_CHECK(configured_, "magi2::Pipeline::render: configure() must be called first");
    gpu::DeviceGuard dg(device_);
    last_stream_ = stream;
    perf::state().reset();

    const int sp = wan_vae::k_spatial_ratio;
    const int prev_steps = std::max(1, opts_.steps);
    const int ref_steps = std::max(1, opts_.refiner_steps);
    const m2::StagePlan plan = m2::plan_render_stages({
        .req_w = in.width,
        .req_h = in.height,
        .req_frames = in.frames,
        .refiner_mode = opts_.refiner_mode,
        .has_refiner_asset = !assets_.refiner.empty(),
        .refiner_steps = ref_steps,
        .patch_w = preview_cfg_.patch_w,
        .patch_h = preview_cfg_.patch_h,
        .spatial_ratio = sp,
        .temporal_ratio = wan_vae::k_temporal_ratio,
        .preview_fps = preview_cfg_.fps,
    });

    const bool use_refiner = plan.use_refiner;
    const int prev_lat_t = plan.prev_lat_t;
    const int prev_lat_h = plan.prev_lat_h;
    const int prev_lat_w = plan.prev_lat_w;
    const int ref_lat_h = plan.ref_lat_h;
    const int ref_lat_w = plan.ref_lat_w;
    const int final_lat_t = plan.final_lat_t;
    const int final_frames = plan.final_frames;
    const int final_w = plan.final_w;
    const int final_h = plan.final_h;
    const int audio_len = plan.audio_len;

    perf::state().reset();
    if (plan.auto_disabled_refiner) {
      const std::string msg = "auto-disabled Refiner for sub-1080p output (" + std::to_string(final_w) + "x" +
                              std::to_string(final_h) + "); pass --refiner=on to force";
      perf::state().note("magi2.refiner_auto_off", msg.c_str());
    }
    if (plan.forced_sub1080p_refiner) {
      const std::string msg = "Refiner forced below 1080p (" + std::to_string(final_w) + "x" + std::to_string(final_h) +
                              "); upstream trains Refiner for >=1080p only";
      perf::state().note("magi2.refiner_sub1080p", msg.c_str());
    }
    if (plan.low_refiner_steps) {
      const std::string msg =
          "Refiner steps=" + std::to_string(ref_steps) + " (<5); upstream Refiner uses 5 steps";
      perf::state().note("magi2.refiner_low_steps", msg.c_str());
    }

    const float video_cfg = (in.cfg_scale > 0.0f) ? in.cfg_scale : opts_.cfg_scale;
    const float audio_cfg = opts_.audio_cfg;
    const float refiner_cfg = opts_.refiner_cfg;
    const char* qlabel = weight_kind_label(preview_cfg_.weight_kind);

    engine::RenderResult res{};
    res.width = final_w;
    res.height = final_h;
    res.frame_count = final_frames;
    res.fps = plan.output_fps;

    auto check_cancel = [&]() {
      if (cancel_ && cancel_->load(std::memory_order_acquire)) throw std::runtime_error("magi2: render cancelled");
    };

    const auto t_enc0 = Clock::now();
    double qwen35_ms = 0.0, ref_vae_ms = 0.0, preview_ms = 0.0, refiner_ms = 0.0, video_vae_ms = 0.0,
           audio_vae_ms = 0.0;
    if (assets_.video_vae.empty()) {
      throw parse::ValidationError(
          "magi2: --video-vae (Wan2.2 VAE) checkpoint not found; pass --video-vae <path/to/wan22_vae.safetensors>",
          "video_vae");
    }
    emit_progress(fn, ctx, TELA_STAGE_ENCODE_START, "qwen35", 0, prev_steps, 0, preview_cfg_.layers, final_frames,
                  final_w, final_h, prev_lat_t, prev_lat_h, prev_lat_w, cc_, gpu_name_.c_str(), qlabel,
                  opts_.vram_budget_bytes);

    m2::Conditioning cond{};
    {
      check_cancel();
      TELA_CHECK(!assets_.text_encoder.empty(), "magi2: --text-encoder (Qwen3.5) path not found");
      const std::vector<int> fig_ids = m2::figure_ids_from_inputs(in);
      if (!fig_ids.empty() && prev_lat_t < 9) {
        perf::state().note("magi2.short_clip",
                           "I2V prev_lat_t < 9 (<65 refiner / <33 preview frames) can over-contrast frame 0; use >=73 frames");
      }
      const std::string formatted = m2::format_prompt(in.prompt ? in.prompt : "", fig_ids);
      const std::vector<m2::ByteSpan> fig_spans = m2::find_figure_byte_spans(formatted, fig_ids);

      std::vector<std::vector<float>> fig_specials(fig_ids.size());
      {
        qwen35::OpenOptions qopts{};
        qopts.vram_budget_bytes = opts_.vram_budget_bytes;
        qopts.device = device_;
        qopts.spill_dir = opts_.spill_dir;
        auto qenc = qwen35::Encoder::open(assets_.text_encoder, assets_.tokenizer, qopts);
        const text_encoder::Tokenizer* tok = qenc->tokenizer();
        TELA_CHECK(tok != nullptr, "magi2: Qwen3.5 tokenizer.json not found");
        const int model_layers = std::max(qenc->config().num_hidden_layers, qenc->loaded_layers());
        const int tap_layer = std::clamp(model_layers - 3, 0, qenc->loaded_layers() - 1);
        const std::array<int, 1> taps = {tap_layer};

        const std::vector<text_encoder::TokenSpan> spans = tok->encode_with_offsets(formatted);
        std::vector<std::int32_t> ids;
        ids.reserve(spans.size());
        for (const auto& s : spans) ids.push_back(s.id);
        if (ids.empty()) ids.push_back(0);

        const qwen35::EncodeResult pos = qenc->encode({ids, taps, false}, stream);
        cond.text_len = pos.tokens;
        cond.text_ch = pos.hidden;
        cond.text_embeds.resize(std::size_t(pos.tokens) * std::size_t(pos.hidden));
        for (std::size_t i = 0; i < cond.text_embeds.size(); ++i) {
          cond.text_embeds[i] = tela::to_f32(pos.taps[0][i]);
        }

        for (std::size_t k = 0; k < fig_spans.size(); ++k) {
          fig_specials[k].assign(static_cast<std::size_t>(cond.text_ch), 0.0f);
          int matched = 0;
          for (std::size_t ti = 0; ti < spans.size() && static_cast<int>(ti) < cond.text_len; ++ti) {
            if (static_cast<std::int32_t>(spans[ti].byte_end) > fig_spans[k].begin &&
                static_cast<std::int32_t>(spans[ti].byte_begin) < fig_spans[k].end) {
              for (int d = 0; d < cond.text_ch; ++d) {
                fig_specials[k][static_cast<std::size_t>(d)] +=
                    cond.text_embeds[ti * std::size_t(cond.text_ch) + static_cast<std::size_t>(d)];
              }
              ++matched;
            }
          }
          if (matched > 0) {
            const float inv = 1.0f / float(matched);
            for (float& v : fig_specials[k]) v *= inv;
          }
        }

        std::string neg_str = (in.prompt_neg && in.prompt_neg[0] != '\0') ? std::string(in.prompt_neg)
                                                                          : opts_.prompt_neg;
        if (neg_str.empty() && (video_cfg != 1.0f || audio_cfg != 1.0f || (use_refiner && refiner_cfg != 1.0f))) {
          neg_str = std::string(k_default_neg_prompt);
        }
        if (!neg_str.empty()) {
          std::vector<std::int32_t> neg_ids = tok->encode(neg_str);
          if (!neg_ids.empty()) {
            const qwen35::EncodeResult neg = qenc->encode({neg_ids, taps, false}, stream);
            cond.neg_text_len = neg.tokens;
            cond.neg_text_embeds.resize(std::size_t(neg.tokens) * std::size_t(neg.hidden));
            for (std::size_t i = 0; i < cond.neg_text_embeds.size(); ++i) {
              cond.neg_text_embeds[i] = tela::to_f32(neg.taps[0][i]);
            }
          }
        }
        qenc->release_vram();
        qwen35_ms = elapsed_since_ms(t_enc0);
      }

      if (!fig_ids.empty() && !assets_.video_vae.empty()) {
        const auto t_ref_enc0 = Clock::now();
        auto venc = wan_vae::Encoder::load(assets_.video_vae, stream);
        std::vector<m2::RefGridSize> ref_grids(fig_ids.size());
        std::size_t max_in_b = 0, max_out_b = 0, max_scratch_b = 0;
        for (std::size_t k = 0; k < fig_ids.size(); ++k) {
          const int sw = (in.sheet_count > 0) ? in.sheets[k].width : in.sheet_width;
          const int sh = (in.sheet_count > 0) ? in.sheets[k].height : in.sheet_height;
          const m2::RefGridSize rg = m2::plan_ref_image_size(sw, sh, prev_lat_w, prev_lat_h, sp, preview_cfg_.patch_w,
                                                             preview_cfg_.patch_h);
          ref_grids[k] = rg;
          max_in_b = std::max(max_in_b, round_up(std::size_t(3) * rg.pixel_h * rg.pixel_w * sizeof(float), 256));
          max_out_b = std::max(
              max_out_b, round_up(std::size_t(venc->config().z_dim) * rg.lat_h * rg.lat_w * sizeof(float), 256));
          max_scratch_b = std::max(max_scratch_b, venc->frame_scratch_bytes(rg.pixel_h, rg.pixel_w));
        }
        Arena enc_arena = make_arena(max_in_b + max_out_b + max_scratch_b);
        PinnedUploader up("magi2_ref_enc");
        for (std::size_t k = 0; k < fig_ids.size(); ++k) {
          const std::uint8_t* rgb = (in.sheet_count > 0) ? in.sheets[k].rgb : in.sheet;
          const int sw = (in.sheet_count > 0) ? in.sheets[k].width : in.sheet_width;
          const int sh = (in.sheet_count > 0) ? in.sheets[k].height : in.sheet_height;
          const m2::RefGridSize& rg = ref_grids[k];
          std::vector<float> chw = resize_rgb24_to_chw_f32(rgb, sw, sh, rg.pixel_w, rg.pixel_h);
          auto* d_in = reinterpret_cast<float*>(enc_arena.at(0));
          auto* d_out = reinterpret_cast<float*>(enc_arena.at(max_in_b));
          up.upload(d_in, chw.data(), chw.size() * sizeof(float), stream);
          nn::Ctx c = nn::Ctx::over(enc_arena.at(max_in_b + max_out_b), max_scratch_b, stream);
          venc->encode_frame(c, d_in, rg.pixel_h, rg.pixel_w, d_out, stream);
          m2::RefImageLatent ref{};
          ref.c = venc->config().z_dim;
          ref.h = rg.lat_h;
          ref.w = rg.lat_w;
          ref.figure_id = fig_ids[k];
          ref.special_token = std::move(fig_specials[k]);
          ref.latent.resize(std::size_t(ref.c) * std::size_t(ref.h) * std::size_t(ref.w));
          CUDA_CHECK(cudaMemcpyAsync(ref.latent.data(), d_out, ref.latent.size() * sizeof(float),
                                     cudaMemcpyDeviceToHost, stream));
          gpu::sync_download(stream);
          cond.ref_latents.push_back(std::move(ref));
        }
        venc->free_vram(stream);
        ref_vae_ms = elapsed_since_ms(t_ref_enc0);
      }
    }
    res.encode_ms = elapsed_since_ms(t_enc0);
    emit_progress(fn, ctx, TELA_STAGE_ENCODE_DONE, "qwen35", 0, prev_steps, 0, preview_cfg_.layers, final_frames, final_w,
                  final_h, prev_lat_t, prev_lat_h, prev_lat_w, cc_, gpu_name_.c_str(), qlabel, opts_.vram_budget_bytes,
                  res.encode_ms);

    const auto t_sample0 = Clock::now();
    std::vector<float> vid_latent(std::size_t(preview_cfg_.video_ch) * std::size_t(prev_lat_t) *
                                  std::size_t(prev_lat_h) * std::size_t(prev_lat_w));
    std::vector<float> aud_latent(std::size_t(audio_len) * std::size_t(preview_cfg_.audio_ch));

    {
      check_cancel();
      m2::PreviewOpenOptions popts{opts_.vram_budget_bytes, device_, {}, opts_.spill_dir, attn_path_, opts_.use_spark,
                                   opts_.spark_topk};
      auto preview = m2::PreviewDit::open(assets_.preview, popts);

      const std::size_t vid_n = vid_latent.size(), aud_n = aud_latent.size();
      Bump b = Bump::measure();
      const std::size_t off_v = m2::detail::bump_alloc_off(b, vid_n * sizeof(float));
      const std::size_t off_vv = m2::detail::bump_alloc_off(b, vid_n * sizeof(float));
      const std::size_t off_vm0 = m2::detail::bump_alloc_off(b, vid_n * sizeof(float));
      const std::size_t off_vm1 = m2::detail::bump_alloc_off(b, vid_n * sizeof(float));
      const std::size_t off_vlx = m2::detail::bump_alloc_off(b, vid_n * sizeof(float));
      const std::size_t off_vx0 = m2::detail::bump_alloc_off(b, vid_n * sizeof(float));
      const std::size_t off_a = m2::detail::bump_alloc_off(b, aud_n * sizeof(float));
      const std::size_t off_av = m2::detail::bump_alloc_off(b, aud_n * sizeof(float));
      const std::size_t off_am0 = m2::detail::bump_alloc_off(b, aud_n * sizeof(float));
      const std::size_t off_am1 = m2::detail::bump_alloc_off(b, aud_n * sizeof(float));
      const std::size_t off_alx = m2::detail::bump_alloc_off(b, aud_n * sizeof(float));
      const std::size_t off_ax0 = m2::detail::bump_alloc_off(b, aud_n * sizeof(float));
      Arena lat_arena = make_arena(round_up(b.bytes(), 256));
      auto fptr = [&](std::size_t off) { return reinterpret_cast<float*>(lat_arena.at(off)); };

      m2::kernels::fill_normal_f32(fptr(off_v), vid_n, in.seed, stream);
      m2::kernels::fill_normal_f32(fptr(off_a), aud_n, in.seed ^ 0xA5A5A5A55A5A5A5AULL, stream);

      const m2::FlowUniPcSchedule sched = m2::FlowUniPcSchedule::make(prev_steps, opts_.shift);
      GpuFlowUniPc vid_solver(sched, fptr(off_vm0), fptr(off_vm1), fptr(off_vlx), fptr(off_vx0), vid_n);
      GpuFlowUniPc aud_solver(sched, fptr(off_am0), fptr(off_am1), fptr(off_alx), fptr(off_ax0), aud_n);

      emit_progress(fn, ctx, TELA_STAGE_SAMPLE_START, "preview", 0, prev_steps, 0, preview_cfg_.layers, final_frames,
                    final_w, final_h, prev_lat_t, prev_lat_h, prev_lat_w, cc_, gpu_name_.c_str(), qlabel,
                    opts_.vram_budget_bytes);

      for (int s = 0; s < prev_steps; ++s) {
        check_cancel();
        const auto ts0 = Clock::now();
        m2::PreviewStepInput sin{fptr(off_v), fptr(off_a), prev_lat_t, prev_lat_h, prev_lat_w, audio_len,
                                 sched.sigmas[static_cast<std::size_t>(s)], &cond, video_cfg, audio_cfg, true};
        m2::PreviewStepOutput sout{fptr(off_vv), fptr(off_av)};

        std::function<void(int, int)> on_layer;
        if (fn) {
          on_layer = [&](int done_l, int total_l) {
            emit_progress(fn, ctx, TELA_STAGE_BLOCK, "preview", s, prev_steps, done_l, total_l, final_frames, final_w,
                          final_h, prev_lat_t, prev_lat_h, prev_lat_w, cc_, gpu_name_.c_str(), qlabel,
                          opts_.vram_budget_bytes);
          };
        }
        preview->step_cfg(sin, sout, stream, cancel_, on_layer);
        vid_solver.step(fptr(off_v), fptr(off_vv), stream);
        aud_solver.step(fptr(off_a), fptr(off_av), stream);
        res.step_ms.push_back(elapsed_since_ms(ts0));
      }

      CUDA_CHECK(cudaMemcpyAsync(vid_latent.data(), fptr(off_v), vid_n * sizeof(float), cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaMemcpyAsync(aud_latent.data(), fptr(off_a), aud_n * sizeof(float), cudaMemcpyDeviceToHost, stream));
      gpu::sync_download(stream);
      preview->release_vram();
      preview_ms = elapsed_since_ms(t_sample0);
    }

    int out_lat_t = prev_lat_t;
    int out_lat_h = prev_lat_h;
    int out_lat_w = prev_lat_w;

    if (use_refiner) {
      check_cancel();
      const auto t_ref0 = Clock::now();
      out_lat_t = final_lat_t;
      out_lat_h = ref_lat_h;
      out_lat_w = ref_lat_w;
      vid_latent = trilinear_upsample_cthw(vid_latent, preview_cfg_.video_ch, prev_lat_t, prev_lat_h, prev_lat_w,
                                           out_lat_t, out_lat_h, out_lat_w);
      const std::vector<float> ddpm_sigmas = m2::zero_snr_ddpm_sigmas(1000, false, true);
      const float sigma_rn = ddpm_sigmas[static_cast<std::size_t>(k_refiner_noise_idx)];
      const float noise_sc = std::sqrt(std::max(0.0f, 1.0f - sigma_rn * sigma_rn));

      m2::RefinerOpenOptions ropts{opts_.vram_budget_bytes, device_, {}, opts_.spill_dir, attn_path_, allow_cuda_graph_};
      auto refiner = m2::RefinerDit::open(assets_.refiner, ropts);

      const std::size_t vid_n = vid_latent.size();
      Bump b = Bump::measure();
      const std::size_t off_v = m2::detail::bump_alloc_off(b, vid_n * sizeof(float));
      const std::size_t off_vv = m2::detail::bump_alloc_off(b, vid_n * sizeof(float));
      const std::size_t off_vm0 = m2::detail::bump_alloc_off(b, vid_n * sizeof(float));
      const std::size_t off_vm1 = m2::detail::bump_alloc_off(b, vid_n * sizeof(float));
      const std::size_t off_vlx = m2::detail::bump_alloc_off(b, vid_n * sizeof(float));
      const std::size_t off_vx0 = m2::detail::bump_alloc_off(b, vid_n * sizeof(float));
      Arena ref_arena = make_arena(round_up(b.bytes(), 256));
      auto fptr = [&](std::size_t off) { return reinterpret_cast<float*>(ref_arena.at(off)); };

      PinnedUploader up("magi2_stage2_lat");
      up.upload(fptr(off_v), vid_latent.data(), vid_n * sizeof(float), stream);
      m2::kernels::fill_normal_f32(fptr(off_vx0), vid_n, in.seed ^ 0x9E3779B97F4A7C15ULL, stream);
      model::steps::linear(fptr(off_v), fptr(off_vx0), nullptr, nullptr, nullptr, vid_n,
                           {.c_x = sigma_rn, .w0 = noise_sc}, stream);

      const m2::FlowUniPcSchedule rsched = m2::FlowUniPcSchedule::make(ref_steps, opts_.refiner_shift);
      GpuFlowUniPc rsolver(rsched, fptr(off_vm0), fptr(off_vm1), fptr(off_vlx), fptr(off_vx0), vid_n);
      const char* rqlabel = weight_kind_label(refiner->config().weight_kind);

      for (int s = 0; s < ref_steps; ++s) {
        check_cancel();
        const auto ts0 = Clock::now();
        m2::RefinerStepInput rin{fptr(off_v), nullptr, out_lat_t, out_lat_h, out_lat_w, 0, &cond, refiner_cfg, 1.0f};
        m2::RefinerStepOutput rout{fptr(off_vv), nullptr};

        std::function<void(int, int)> on_layer;
        if (fn) {
          on_layer = [&](int done_l, int total_l) {
            emit_progress(fn, ctx, TELA_STAGE_BLOCK, "refiner", s, ref_steps, done_l, total_l, final_frames, final_w,
                          final_h, out_lat_t, out_lat_h, out_lat_w, cc_, gpu_name_.c_str(), rqlabel,
                          opts_.vram_budget_bytes);
          };
        }
        refiner->step_cfg(rin, rout, stream, cancel_, on_layer);
        rsolver.step(fptr(off_v), fptr(off_vv), stream);
        res.step_ms.push_back(elapsed_since_ms(ts0));
      }
      CUDA_CHECK(cudaMemcpyAsync(vid_latent.data(), fptr(off_v), vid_n * sizeof(float), cudaMemcpyDeviceToHost, stream));
      gpu::sync_download(stream);
      refiner->release_vram();
      refiner_ms = elapsed_since_ms(t_ref0);
    }
    res.sample_ms = elapsed_since_ms(t_sample0);

    res.latent = vid_latent;
    res.latent_c = preview_cfg_.video_ch;
    res.latent_t = out_lat_t;
    res.latent_h = out_lat_h;
    res.latent_w = out_lat_w;

    const auto t_dec0 = Clock::now();
    emit_progress(fn, ctx, TELA_STAGE_DECODE_START, "vae", 0, prev_steps, 0, preview_cfg_.layers, final_frames, final_w,
                  final_h, out_lat_t, out_lat_h, out_lat_w, cc_, gpu_name_.c_str(), qlabel, opts_.vram_budget_bytes);

    if (!assets_.video_vae.empty()) {
      check_cancel();
      const auto t_vdec0 = Clock::now();
      auto vdec = wan_vae::Decoder::load(assets_.video_vae, stream);
      const int dec_frames = wan_vae::Decoder::output_frames(out_lat_t);
      const std::size_t lat_b = round_up(vid_latent.size() * sizeof(float), 256);
      const std::size_t rgb_elems = std::size_t(dec_frames) * 3u * std::size_t(final_h) * std::size_t(final_w);
      const std::size_t rgb_b = round_up(rgb_elems * sizeof(float), 256);
      const std::size_t scratch_b = vdec->scratch_bytes(out_lat_t, out_lat_h, out_lat_w);
      Arena dec_arena = make_arena(lat_b + rgb_b + scratch_b);
      PinnedUploader up("magi2_vdec");
      auto* d_lat = reinterpret_cast<float*>(dec_arena.at(0));
      auto* d_rgb = reinterpret_cast<float*>(dec_arena.at(lat_b));
      up.upload(d_lat, vid_latent.data(), vid_latent.size() * sizeof(float), stream);
      nn::Ctx c = nn::Ctx::over(dec_arena.at(lat_b + rgb_b), scratch_b, stream);
      vdec->decode(c, d_lat, out_lat_t, out_lat_h, out_lat_w, d_rgb, nullptr, stream);

      std::vector<float> h_rgb(rgb_elems);
      CUDA_CHECK(cudaMemcpyAsync(h_rgb.data(), d_rgb, rgb_elems * sizeof(float), cudaMemcpyDeviceToHost, stream));
      gpu::sync_download(stream);

      res.frame_count = dec_frames;
      res.frames.resize(std::size_t(dec_frames) * std::size_t(final_h) * std::size_t(final_w) * 3u);
      const std::size_t plane = std::size_t(final_h) * std::size_t(final_w);
      for (int f = 0; f < dec_frames; ++f) {
        const float* fp = h_rgb.data() + std::size_t(f) * 3u * plane;
        std::uint8_t* dp = res.frames.data() + std::size_t(f) * plane * 3u;
        for (std::size_t i = 0; i < plane; ++i) {
          for (int ch = 0; ch < 3; ++ch) {
            const float v = std::clamp(fp[std::size_t(ch) * plane + i] * 0.5f + 0.5f, 0.0f, 1.0f);
            dp[i * 3u + static_cast<std::size_t>(ch)] = static_cast<std::uint8_t>(std::lround(v * 255.0f));
          }
        }
      }
      vdec->free_vram(stream);
      video_vae_ms = elapsed_since_ms(t_vdec0);
    }

    if (!assets_.audio_vae.empty() && !aud_latent.empty()) {
      check_cancel();
      const auto t_adec0 = Clock::now();
      auto adec = m2::OobleckDecoder::load(assets_.audio_vae, device_);
      m2::DecodedAudio da = adec->decode(aud_latent.data(), audio_len, res.frame_count, res.fps, stream);
      res.audio = std::move(da.interleaved);
      res.audio_rate = da.rate;
      audio_vae_ms = elapsed_since_ms(t_adec0);
    }

    res.decode_ms = elapsed_since_ms(t_dec0);
    const double total_ms = res.encode_ms + res.sample_ms + res.decode_ms;
    std::fprintf(stderr,
                 "[tela:magi2] stages qwen35=%.2fs ref_vae=%.2fs preview=%.2fs (%d steps) refiner=%.2fs (%d steps) "
                 "video_vae=%.2fs audio_vae=%.2fs total=%.2fs (%dx%d %df @ %.2ffps)\n",
                 qwen35_ms / 1e3, ref_vae_ms / 1e3, preview_ms / 1e3, prev_steps, refiner_ms / 1e3,
                 use_refiner ? ref_steps : 0, video_vae_ms / 1e3, audio_vae_ms / 1e3, total_ms / 1e3, res.width,
                 res.height, res.frame_count, res.fps);
    perf::state().emit(0, preview_cfg_.layers, res.encode_ms, res.sample_ms, res.decode_ms, total_ms);
    emit_progress(fn, ctx, TELA_STAGE_DECODE_DONE, "vae", 0, prev_steps, 0, preview_cfg_.layers, res.frame_count,
                  res.width, res.height, out_lat_t, out_lat_h, out_lat_w, cc_, gpu_name_.c_str(), qlabel,
                  opts_.vram_budget_bytes, res.decode_ms);
    emit_progress(fn, ctx, TELA_STAGE_DONE, "magi2", prev_steps, prev_steps, preview_cfg_.layers, preview_cfg_.layers,
                  res.frame_count, res.width, res.height, out_lat_t, out_lat_h, out_lat_w, cc_, gpu_name_.c_str(),
                  qlabel, opts_.vram_budget_bytes, res.encode_ms + res.sample_ms + res.decode_ms);
    return res;
  }

 private:
  bool configured_ = false;
  m2::Options opts_{};
  ResolvedAssets assets_{};
  m2::BackboneConfig preview_cfg_{};
  int device_ = 0;
  int cc_ = 0;
  std::string gpu_name_;
  attn::Path attn_path_ = attn::Path::mma_int8;
  bool allow_cuda_graph_ = true;
  cudaStream_t last_stream_ = nullptr;
  const std::atomic<bool>* cancel_ = nullptr;
};

}  // namespace

const engine::Family& family() {
  static const engine::Family k_family{
      .name = "magi2",
      .probe = [](const Safetensors& ckpt) -> std::optional<engine::ModelSpec> {
        if (!m2::is_magi2_checkpoint(ckpt)) return std::nullopt;
        if (m2::is_refiner_checkpoint(ckpt)) m2::validate_preview_checkpoint(ckpt);
        const m2::BackboneConfig cfg = m2::BackboneConfig::load(ckpt);
        return engine::ModelSpec{"magi2", cfg.layers, wan_vae::k_spatial_ratio, cfg.video_ch, cfg.fps, true, true};
      },
      .options = &m2::option_defs,
      .validate = &m2::validate,
      .find_default_ckpt = &find_default_magi2_ckpt,
      .create = []() -> std::unique_ptr<engine::Pipeline> { return std::make_unique<Magi2Pipeline>(); },
      .quantize = &quantize_model,
  };
  return k_family;
}

}  // namespace tela::models::magi2
