#include "models/magi2/options.h"

#include "core/parse.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <string_view>
#include <utility>

namespace tela::magi2 {

namespace {

constexpr int k_default_preview_w = 768;
constexpr int k_default_preview_h = 432;
constexpr int k_default_refiner_w = 1920;
constexpr int k_default_refiner_h = 1088;
constexpr int k_default_frames = 121;
constexpr int k_refiner_min_short_edge = 1024;
constexpr int k_refiner_min_preview_short_edge = 512;
constexpr int k_refiner_recommended_steps = 5;

using parse::ascii_lower;
using parse::fail;
using parse::named;
using parse::number;
using parse::positive;
using parse::set_opt_path;
using parse::split_pair;
using parse::toggle;

void apply_magi2_quant(Options& opts, std::string_view value) {
  const std::size_t eq = value.find('=');
  if (eq == std::string_view::npos || eq == 0 || eq + 1 == value.size() ||
      value.find('=', eq + 1) != std::string_view::npos) {
    fail("quant", value, "wanted <part>=<type> (MAGI-2 extra part: refiner)");
  }
  const std::string part = ascii_lower(value.substr(0, eq));
  const std::string type = ascii_lower(value.substr(eq + 1));
  if (part != "refiner") {
    fail("quant", value, "unknown MAGI-2 quant part '" + part + "' (expected refiner)");
  }
  static constexpr std::pair<std::string_view, std::string_view> k_refiner_quant[] = {
      {"auto", "auto"}, {"bf16", "bf16"}, {"int8", "int8"}, {"int4", "w4a8"}, {"w4a8", "w4a8"},
  };
  opts.refiner_quant = std::string(named("quant", value, k_refiner_quant, type));
  opts.has_explicit_refiner_quant = (opts.refiner_quant != "auto");
}

void apply_extra_pair(Options& opts, std::string_view raw) {
  const auto [norm, value, _] = split_pair(raw, true);
  if (norm == "refiner") {
    const std::string low = ascii_lower(value);
    if (low == "off" || low == "none") {
      opts.refiner.clear();
      opts.has_explicit_refiner = false;
      opts.refiner_mode = RefinerMode::off;
    } else if (low == "auto") {
      opts.refiner.clear();
      opts.has_explicit_refiner = false;
      opts.refiner_mode = RefinerMode::auto_select;
    } else if (low == "on") {
      opts.refiner.clear();
      opts.has_explicit_refiner = false;
      opts.refiner_mode = RefinerMode::on;
    } else {
      set_opt_path(opts.refiner, norm, value);
      opts.has_explicit_refiner = true;
      opts.refiner_mode = RefinerMode::on;
    }
  } else if (norm == "video-vae") {
    set_opt_path(opts.video_vae, norm, value);
    opts.has_explicit_video_vae = true;
  } else if (norm == "audio-vae") {
    set_opt_path(opts.audio_vae, norm, value);
    opts.has_explicit_audio_vae = true;
  } else if (norm == "no-refiner") {
    opts.refiner_mode = toggle(norm, value) ? RefinerMode::off : RefinerMode::on;
  } else if (norm == "audio-cfg") {
    const float v = number<float>(norm, value, value);
    if (v < 0.0f) fail(norm, value, "must be 0 or more");
    opts.audio_cfg = v;
  } else if (norm == "refiner-cfg") {
    const float v = number<float>(norm, value, value);
    if (v < 0.0f) fail(norm, value, "must be 0 or more");
    opts.refiner_cfg = v;
  } else if (norm == "refiner-steps") {
    const int n = number<int>(norm, value, value);
    if (n < 1) fail(norm, value, "must be 1 or more");
    opts.refiner_steps = n;
  } else if (norm == "shift") {
    opts.shift = positive<float>(norm, value, value);
    opts.has_explicit_shift = true;
  } else if (norm == "refiner-shift") {
    opts.refiner_shift = positive<float>(norm, value, value);
    opts.has_explicit_refiner_shift = true;
  } else if (norm == "spark") {
    opts.use_spark = toggle(norm, value);
  } else if (norm == "spark-topk") {
    const float topk = number<float>(norm, value, value);
    if (!(topk > 0.0f && topk <= 1.0f)) fail(norm, value, "must be in (0, 1]");
    opts.spark_topk = topk;
    opts.use_spark = true;
  } else if (norm == "quant") {
    apply_magi2_quant(opts, value);
  } else {
    throw engine::ValidationError("unknown MAGI-2 option '" + norm + "'", norm);
  }
}

}  // namespace

std::span<const engine::OptionDef> option_defs() noexcept {
  using K = engine::OptionKind;
  using H = engine::HttpPolicy;
  using R = engine::OptionRole;
  static constexpr engine::OptionDef k_defs[] = {
      {"refiner", K::model_asset, H::deny, R::none, "diffusion_models"},
      {"video-vae", K::model_asset, H::deny, R::none, "vae"},
      {"audio-vae", K::model_asset, H::deny, R::none, "vae"},
      {"no-refiner", K::flag, H::allow},
      {"audio-cfg", K::number, H::allow},
      {"refiner-cfg", K::number, H::allow},
      {"refiner-steps", K::integer, H::allow},
      {"shift", K::number, H::allow},
      {"refiner-shift", K::number, H::allow},
      {"spark", K::flag, H::allow},
      {"spark-topk", K::number, H::allow},
  };
  return k_defs;
}

Options parse(const engine::Options& common) {
  Options opts;
  static_cast<engine::Options&>(opts) = common;
  if (opts.steps == 0) opts.steps = 100;
  if (!opts.has_explicit_cfg) opts.cfg_scale = 5.0f;
  if (!opts.has_explicit_sampler) opts.sampler_name = "flow_unipc";

  const std::vector<std::string> extras = std::move(opts.extra);
  opts.extra.clear();
  for (const std::string& raw : extras) apply_extra_pair(opts, raw);
  return opts;
}

void validate(const engine::Options& common) { (void)parse(common); }

StagePlan plan_render_stages(const StagePlanInput& in) noexcept {
  const int sp = std::max(1, in.spatial_ratio);
  const int tr = std::max(1, in.temporal_ratio);
  const int pw = std::max(1, in.patch_w);
  const int ph = std::max(1, in.patch_h);
  const bool force_refiner = (in.refiner_mode == RefinerMode::on) && in.has_refiner_asset;

  const int req_w = (in.req_w > 0) ? in.req_w : (force_refiner ? k_default_refiner_w : k_default_preview_w);
  const int req_h = (in.req_h > 0) ? in.req_h : (force_refiner ? k_default_refiner_h : k_default_preview_h);
  const int req_frames = (in.req_frames > 0) ? in.req_frames : k_default_frames;

  const int ref_w = std::max(sp, (req_w / sp) * sp);
  const int ref_h = std::max(sp, (req_h / sp) * sp);
  const bool is_1080p = std::min(ref_w, ref_h) >= k_refiner_min_short_edge;

  bool use_refiner = false;
  switch (in.refiner_mode) {
    case RefinerMode::off:         use_refiner = false; break;
    case RefinerMode::on:          use_refiner = in.has_refiner_asset; break;
    case RefinerMode::auto_select: use_refiner = in.has_refiner_asset && is_1080p; break;
  }

  int prev_w = ref_w;
  int prev_h = ref_h;
  if (use_refiner) {
    prev_w = ref_w >= 2 * sp ? std::max(sp, ((ref_w / 2) / sp) * sp) : ref_w;
    prev_h = ref_h >= 2 * sp ? std::max(sp, ((ref_h / 2) / sp) * sp) : ref_h;
    const int half_short = std::min(prev_w, prev_h);
    const int ref_short = std::min(ref_w, ref_h);
    if (half_short < k_refiner_min_preview_short_edge && ref_short > half_short) {
      const int target_short = std::min(ref_short, k_refiner_min_preview_short_edge);
      const double scale = double(target_short) / double(ref_short);
      prev_w = std::clamp(static_cast<int>(std::floor(double(ref_w) * scale / double(sp))) * sp, sp, ref_w);
      prev_h = std::clamp(static_cast<int>(std::floor(double(ref_h) * scale / double(sp))) * sp, sp, ref_h);
    }
  }

  const int prev_lat_w = std::max(pw, (prev_w / sp / pw) * pw);
  const int prev_lat_h = std::max(ph, (prev_h / sp / ph) * ph);
  const int ref_lat_w = std::max(1, ref_w / sp);
  const int ref_lat_h = std::max(1, ref_h / sp);

  const int prev_lat_t =
      use_refiner ? std::max(1, (req_frames - 1) / (2 * tr) + 1) : std::max(1, (req_frames - 1) / tr + 1);
  const int final_lat_t = use_refiner ? (2 * prev_lat_t - 1) : prev_lat_t;
  const int final_frames = (final_lat_t - 1) * tr + 1;
  const int final_w = (use_refiner ? ref_lat_w : prev_lat_w) * sp;
  const int final_h = (use_refiner ? ref_lat_h : prev_lat_h) * sp;
  const int audio_len = std::max(1, (prev_lat_t - 1) * (2 * tr) + 1);
  const float output_fps = use_refiner ? (in.preview_fps * 2.0f) : in.preview_fps;

  return StagePlan{
      .use_refiner = use_refiner,
      .auto_disabled_refiner = (in.refiner_mode == RefinerMode::auto_select) && in.has_refiner_asset && !is_1080p,
      .forced_sub1080p_refiner = use_refiner && !is_1080p,
      .low_refiner_steps = use_refiner && in.refiner_steps < k_refiner_recommended_steps,
      .prev_lat_t = prev_lat_t,
      .prev_lat_h = prev_lat_h,
      .prev_lat_w = prev_lat_w,
      .ref_lat_h = ref_lat_h,
      .ref_lat_w = ref_lat_w,
      .final_lat_t = final_lat_t,
      .final_frames = final_frames,
      .final_w = final_w,
      .final_h = final_h,
      .audio_len = audio_len,
      .output_fps = output_fps,
  };
}

RefGridSize plan_ref_image_size(int src_w, int src_h, int prev_lat_w, int prev_lat_h, int spatial_ratio, int patch_w,
                                int patch_h) noexcept {
  const int sp = std::max(1, spatial_ratio);
  const int align_w = sp * std::max(1, patch_w);
  const int align_h = sp * std::max(1, patch_h);
  const int max_len = std::max(prev_lat_h * sp, prev_lat_w * sp);
  int dst_w = std::max(align_w, prev_lat_w * sp);
  int dst_h = std::max(align_h, prev_lat_h * sp);
  if (src_w > 0 && src_h > 0 && max_len > 0) {
    const double scale = double(max_len) / double(std::max(src_w, src_h));
    const int scaled_w = static_cast<int>(std::floor(double(src_w) * scale));
    const int scaled_h = static_cast<int>(std::floor(double(src_h) * scale));
    dst_w = std::max(align_w, (scaled_w / align_w) * align_w);
    dst_h = std::max(align_h, (scaled_h / align_h) * align_h);
  }
  return {dst_w, dst_h, dst_w / sp, dst_h / sp};
}

}  // namespace tela::magi2
