#pragma once

#include "engine/inpaint.h"
#include "engine/pipeline.h"
#include "models/h3/cache.h"
#include "models/h3/dit.h"
#include "models/h3/dit_sampler.h"
#include "models/h3/options.h"
#include "models/h3/pack.h"
#include "models/h3/stages.h"
#include "plan/plan.h"

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace h3::models::h3 {

using Clock = std::chrono::steady_clock;
inline double since_ms(Clock::time_point start) { return std::chrono::duration<double, std::milli>(Clock::now() - start).count(); }
template <class Fn> struct ScopeGuard { Fn fn; ~ScopeGuard() { fn(); } };

struct ProgressRelay {
  h3_progress_fn fn = nullptr;
  void* ctx = nullptr;
  const std::atomic<bool>* cancel = nullptr;
  h3_progress_event base{};
  void emit(h3_stage stage, double stage_ms = 0.0) {
    if (!fn) return;
    h3_progress_event ev = base;
    ev.stage = stage, ev.stage_ms = stage_ms;
    fn(ctx, &ev);
  }
};

struct CanvasState {
  bool active = false;
  int frames = 0, width = 0, height = 0;
  engine::inpaint::CropPlan crop_plan;
  std::vector<std::uint8_t> orig_rgb, render_rgb;
  std::vector<float> orig_mask, render_mask, audio;
  engine::Canvas encoded;
};

struct RenderState {
  h3_inputs eff{};
  std::vector<h3_video> eff_guides;
  engine::PackSettings eff_pack;
  plan::Settings eff_attn;
  model::Request request;
  engine::Geometry geometry;
  engine::WindowPlan wplan;
  engine::WindowSchedule window_schedule;
  engine::WindowPackContext wpacked;
  std::vector<model::ContextWindow> ctx_windows;
  ProgressRelay relay;
  engine::Picture first_frame_pic, last_frame_pic;
  engine::Clip context_clip;
  engine::Pcm context_pcm;
  int context_x0_h = 0, context_x0_w = 0, context_x0_saved_t = 0;
  engine::KeyframeInputs keyframes;
  CanvasState canvas;
  std::vector<engine::RefModBlock> refmod_blocks;
  std::string name = "render";
  double prompt_ms = 0, sheet_ms = 0, guide_ms = 0, sound_ms = 0, keyframe_ms = 0;
  std::size_t dit_peak_bytes = 0;
};

bool same_file_path(const std::filesystem::path& a, const std::filesystem::path& b);
std::size_t effective_budget_bytes(const model::Model& model, int device, std::size_t vram_budget_bytes);
void release_dit_host_pins(model::Model& model, cudaStream_t stream);
void ensure_vram(model::Model& model, int device, std::size_t vram_budget_bytes, cudaStream_t stream,
                 std::size_t need_bytes, std::size_t headroom_bytes, const char* reason = "ensure_vram");

void check_context_options(const model::Options& opts);
void check_canvas_options(const model::Options& opts);
void load_init_latent(const std::filesystem::path& file, h3_inputs& eff, CanvasState& canvas);
void prepare_canvas(const model::Options& opts, const engine::PackSettings& pack, h3_inputs& eff, CanvasState& canvas,
                    engine::inpaint::CanvasMedia& cm);
void encode_canvas(const model::Options& opts, model::Model& model, engine::Codecs& codecs, const engine::Geometry& g,
                   CanvasState& canvas, cudaStream_t stream, engine::RenderResult& out);
void composite_canvas(const CanvasState& canvas, const engine::MaskSpec& mask, engine::Decoded& decoded);

enum class WeightAction : std::uint8_t { keep, rebranch, reload_same_device, reload_new_device };
enum class CodecAction : std::uint8_t { keep, reconfigure_preload, reset };

struct ConfigurePlan {
  bool first_configure = false, had_prev_branches = false;
  WeightAction weights = WeightAction::keep;
  CodecAction codecs = CodecAction::keep;
  bool reopen_plan = false, reload_ref_lora = false, reset_cache = false;
  std::filesystem::path effective_image_vae;
  bool reloads_weights() const noexcept {
    return weights == WeightAction::reload_same_device || weights == WeightAction::reload_new_device;
  }
};

struct ConfigureSnapshot {
  bool configured = false, is_ready = false, has_audio = false;
  model::HeadKind head_kind = model::HeadKind::plain;
  gpu::Precision precision{};
  const model::Options* options = nullptr;
};

ConfigurePlan plan_configure(const ConfigureSnapshot& cur, const model::Options& next,
                             const gpu::Precision& next_precision, const std::vector<lora::File>& cur_eff,
                             const std::vector<lora::File>& next_eff);

void check_inputs(const h3_inputs& in);
void resolve_inputs(const model::Options& opts, const model::Model& model, RenderState& s);
void run_conditioning_and_pack(const model::Options& opts, model::Model& model, engine::Codecs& codecs,
                               engine::Cache& cache, cudaStream_t stream, RenderState& s, engine::RenderResult& out);

}
