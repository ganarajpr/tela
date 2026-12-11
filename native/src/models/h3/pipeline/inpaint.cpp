#include "models/h3/pipeline/internal.h"

#include "core/log.h"
#include "engine/media.h"
#include "engine/options.h"
#include "models/h3/video_vae.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace h3::models::h3 {

void check_context_options(const model::Options& opts) {
  if (opts.context_video.empty() && opts.context_x0.empty()) {
    if (opts.context_video_frames > 0)
      throw engine::ValidationError("context-video-frames: needs --context-video or --context-x0", "context-video-frames");
    return;
  }
  const char* const key = opts.context_x0.empty() ? "context-video" : "context-x0";
  const auto conflict = [key](const char* flag) {
    throw engine::ValidationError(std::string(key) + ": cannot be combined with --" + flag, key);
  };
  if (!opts.first_frame.empty()) conflict("first-frame");
  if (!opts.canvas.empty()) conflict("canvas (inpaint)");
  if (!opts.mask.empty()) conflict("mask (inpaint)");
  if (!opts.init_latent.empty()) conflict("init-latent");
}

void check_canvas_options(const model::Options& opts) {
  check_context_options(opts);
  if (!opts.init_latent.empty()) {
    const auto conflict = [](const char* flag) {
      throw engine::ValidationError(std::string("init-latent: cannot be combined with --") + flag, flag);
    };
    if (!opts.canvas.empty()) conflict("canvas");
    if (!opts.mask.empty()) conflict("mask");
    if (opts.pack.is_facefix) conflict("facefix");
    engine::check_file(opts.init_latent, "init_latent");
    return;
  }
  if (opts.canvas.empty()) {
    if (!opts.mask.empty() || opts.pack.is_facefix)
      throw engine::ValidationError("inpaint: --mask and --facefix require --canvas <image|video>",
                                    !opts.mask.empty() ? "mask" : "facefix");
    if (opts.pack.denoise < 1.f - 1e-6f)
      throw engine::ValidationError("inpaint: --denoise < 1.0 requires --canvas <image|video>", "denoise");
    return;
  }
  engine::check_file(opts.canvas, "canvas");
  if (!opts.mask.empty()) engine::check_file(opts.mask.path, "mask");
  if (opts.pack.is_facefix) {
    if (opts.mask.empty())
      throw engine::ValidationError("inpaint: --facefix requires --mask <mask.png|mask.mp4>", "mask");
    if (opts.pack.is_remake)
      throw engine::ValidationError("inpaint: --facefix cannot be combined with --remake", "facefix");
    if (!opts.first_frame.empty() || !opts.last_frame.empty() || !opts.pack.pins.empty())
      throw engine::ValidationError("inpaint: --facefix cannot be combined with --first-frame, --last-frame, or --pins",
                                    "facefix");
  }
}

void load_init_latent(const std::filesystem::path& file, h3_inputs& eff, CanvasState& canvas) {
  const auto refuse = [](const std::string& what) { throw engine::ValidationError("init-latent: " + what, "init-latent"); };
  engine::Latent latent = engine::read_latent(file);
  if (latent.c != model::latent_channels)
    refuse("expected " + std::to_string(model::latent_channels) + " channels, got " + std::to_string(latent.c));
  if (latent.t < 1 || latent.h < 2 || latent.w < 2 || latent.h % 2 != 0 || latent.w % 2 != 0)
    refuse("the latent grid " + std::to_string(latent.t) + "x" + std::to_string(latent.h) + "x" +
           std::to_string(latent.w) + " needs T >= 1 and an even H, W >= 2");
  const int frames = vae::Decoder::output_frames(latent.t);
  const int width = latent.w * 16, height = latent.h * 16;
  if ((eff.width != 0 || eff.height != 0) && (eff.width != width || eff.height != height))
    refuse("the latent decodes to " + std::to_string(width) + "x" + std::to_string(height) + ", not " +
           std::to_string(eff.width) + "x" + std::to_string(eff.height));
  if (eff.frames < 0) refuse("frames must not be negative");
  const int want_frames = eff.frames == 1 ? 1 : engine::round_up_frames(eff.frames);
  if (eff.frames != 0 && want_frames != frames)
    refuse("the latent decodes to " + std::to_string(frames) + " frames, not " + std::to_string(eff.frames));
  canvas.active = true;
  canvas.frames = frames, canvas.width = width, canvas.height = height;
  canvas.encoded.t = latent.t, canvas.encoded.h = latent.h, canvas.encoded.w = latent.w;
  canvas.encoded.latent = std::move(latent.data);
  eff.width = width, eff.height = height, eff.frames = frames;
  log("init_latent", std::format("{} latent={}x{}x{} size={}x{} frames={}", file.filename().string(), canvas.encoded.t,
                                 canvas.encoded.h, canvas.encoded.w, width, height, frames));
}

void prepare_canvas(const model::Options& opts, const engine::PackSettings& pack, h3_inputs& eff, CanvasState& canvas,
                    engine::inpaint::CanvasMedia& cm) {
  if (!opts.init_latent.empty()) {
    check_canvas_options(opts);
    load_init_latent(opts.init_latent, eff, canvas);
    return;
  }
  if (opts.canvas.empty()) {
    check_canvas_options(opts);
    return;
  }
  const int max_frames = eff.frames > 0 ? engine::round_up_frames(eff.frames) : 0;
  cm = engine::inpaint::load_canvas(opts.canvas, max_frames);
  int full_frames = 1;
  if (eff.frames > 1) full_frames = engine::round_up_frames(eff.frames);
  else if (eff.frames == 0 && cm.count >= 5) full_frames = ((cm.count - 5) / 17) * 17 + 5;
  else if (eff.frames == 0 && cm.count != 1)
    throw std::runtime_error("inpaint: canvas video needs at least 5 frames (or pass --frames 1)");
  if (cm.count < full_frames)
    throw std::runtime_error("inpaint: canvas has " + std::to_string(cm.count) + " frames, " +
                             std::to_string(full_frames) + " needed");

  const double scale = opts.has_explicit_megapixels
                           ? std::sqrt(pack.megapixels * 1024.0 * 1024.0 / (double(cm.width) * cm.height))
                           : 1.0;
  const auto round32 = [](double v) { return std::max(32, int(std::nearbyint(v / 32.0)) * 32); };
  const int full_w = (eff.width || eff.height) ? eff.width : round32(cm.width * scale);
  const int full_h = (eff.width || eff.height) ? eff.height : round32(cm.height * scale);
  if (full_w <= 0 || full_h <= 0 || full_w % 32 != 0 || full_h % 32 != 0)
    throw std::runtime_error("inpaint: canvas output size " + std::to_string(full_w) + "x" +
                             std::to_string(full_h) + " must be a positive multiple of 32");

  canvas.active = true;
  canvas.frames = full_frames, canvas.width = full_w, canvas.height = full_h;
  canvas.orig_rgb = vae::fit_cover(cm.frames.data(), full_frames, cm.width, cm.height, full_w, full_h);
  if (!opts.mask.empty())
    canvas.orig_mask = engine::inpaint::load_mask(opts.mask, full_frames, full_h, full_w);

  if (pack.is_facefix) {
    if (canvas.orig_mask.empty())
      throw std::runtime_error("inpaint: --facefix requires --mask <mask.png|mask.mp4>");
    const double explicit_mp = opts.has_explicit_megapixels ? pack.megapixels : 0.0;
    canvas.crop_plan = engine::inpaint::plan_facefix_crop(canvas.orig_mask, full_frames, full_h, full_w, explicit_mp, 32);
    canvas.render_rgb = engine::inpaint::crop_and_resize_rgb(canvas.orig_rgb.data(), full_frames, canvas.crop_plan);
    canvas.render_mask = engine::inpaint::crop_and_resize_mask(canvas.orig_mask, full_frames, canvas.crop_plan);
    eff.width = canvas.crop_plan.render_w, eff.height = canvas.crop_plan.render_h, eff.frames = full_frames;
    log("inpaint", std::format("mode=facefix full={}x{} crop={},{} {}x{} render={}x{} frames={} denoise={:.2f}",
                               full_w, full_h, canvas.crop_plan.x, canvas.crop_plan.y, canvas.crop_plan.w,
                               canvas.crop_plan.h, canvas.crop_plan.render_w, canvas.crop_plan.render_h, full_frames,
                               pack.denoise));
  } else {
    eff.width = full_w, eff.height = full_h, eff.frames = full_frames;
    log("inpaint", std::format("mode=canvas size={}x{} frames={} mask={} denoise={:.2f}",
                               full_w, full_h, full_frames, canvas.orig_mask.empty() ? "none" : "yes", pack.denoise));
  }
}

void encode_canvas(const model::Options& opts, model::Model& model, engine::Codecs& codecs, const engine::Geometry& g,
                   CanvasState& canvas, cudaStream_t stream, engine::RenderResult& out) {
  if (!canvas.active || !canvas.encoded.latent.empty()) return;
  const auto c0 = Clock::now();
  const std::uint8_t* rgb = canvas.crop_plan.active ? canvas.render_rgb.data() : canvas.orig_rgb.data();
  const std::span<const float> mask =
      canvas.crop_plan.active ? std::span<const float>(canvas.render_mask) : std::span<const float>(canvas.orig_mask);
  const std::size_t need = codecs.canvas_encode_scratch_bytes(g.frames, g.height, g.width);
  ensure_vram(model, opts.device, opts.vram_budget_bytes, stream, need, std::size_t(512) << 20);
  canvas.encoded.latent = codecs.encode_canvas(rgb, g.frames, g.height, g.width, model.arena, stream);
  canvas.encoded.t = g.video_t;
  canvas.encoded.h = g.height / 16;
  canvas.encoded.w = g.width / 16;
  if (!mask.empty()) {
    std::vector<int> starts;
    const engine::inpaint::MaskGrid grid = engine::h3_mask_grid(g.frames, starts);
    canvas.encoded.mask = engine::inpaint::reduce_mask_to_latent(mask, g.frames, g.height, g.width, grid);
  }
  out.encode_ms += since_ms(c0);
}

void composite_canvas(const CanvasState& canvas, const engine::MaskSpec& mask, engine::Decoded& decoded) {
  if (!canvas.active || canvas.orig_mask.empty() || decoded.frames.empty()) return;
  if (canvas.crop_plan.active) {
    decoded.frames = engine::inpaint::paste_back_crop(canvas.orig_rgb.data(), decoded.frames.data(), canvas.orig_mask,
                                                      canvas.frames, canvas.crop_plan, mask.feather_px);
    decoded.width = canvas.crop_plan.full_w;
    decoded.height = canvas.crop_plan.full_h;
  } else {
    decoded.frames = engine::inpaint::composite_full(canvas.orig_rgb.data(), decoded.frames.data(), canvas.orig_mask,
                                                     canvas.frames, canvas.height, canvas.width, mask.feather_px);
  }
}

}
