#pragma once

#include "engine/options.h"
#include "engine/pipeline.h"

#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>

namespace tela::magi2 {

enum class RefinerMode : std::uint8_t { auto_select, on, off };

struct Options : engine::Options {
  Options() {
    sampler_name = "flow_unipc";
    steps = 100;
    cfg_scale = 5.0f;
  }

  std::filesystem::path refiner;
  std::filesystem::path video_vae;
  std::filesystem::path audio_vae;
  std::string refiner_quant = "auto";

  RefinerMode refiner_mode = RefinerMode::auto_select;
  float audio_cfg = 7.0f;
  float refiner_cfg = 2.0f;
  int refiner_steps = 5;
  float shift = 7.0f;
  float refiner_shift = 5.0f;
  bool use_spark = false;
  float spark_topk = 0.25f;

  bool has_explicit_refiner = false;
  bool has_explicit_video_vae = false;
  bool has_explicit_audio_vae = false;
  bool has_explicit_refiner_quant = false;
  bool has_explicit_shift = false;
  bool has_explicit_refiner_shift = false;
};

struct StagePlanInput {
  int req_w = 0;
  int req_h = 0;
  int req_frames = 0;
  RefinerMode refiner_mode = RefinerMode::auto_select;
  bool has_refiner_asset = false;
  int refiner_steps = 5;
  int patch_w = 1;
  int patch_h = 1;
  int spatial_ratio = 16;
  int temporal_ratio = 4;
  float preview_fps = 12.5f;
};

struct StagePlan {
  bool use_refiner = false;
  bool auto_disabled_refiner = false;
  bool forced_sub1080p_refiner = false;
  bool low_refiner_steps = false;
  int prev_lat_t = 0;
  int prev_lat_h = 0;
  int prev_lat_w = 0;
  int ref_lat_h = 0;
  int ref_lat_w = 0;
  int final_lat_t = 0;
  int final_frames = 0;
  int final_w = 0;
  int final_h = 0;
  int audio_len = 0;
  float output_fps = 12.5f;
};

struct RefGridSize {
  int pixel_w = 0;
  int pixel_h = 0;
  int lat_w = 0;
  int lat_h = 0;
};

std::span<const engine::OptionDef> option_defs() noexcept;
Options parse(const engine::Options& common);
void validate(const engine::Options& common);
StagePlan plan_render_stages(const StagePlanInput& in) noexcept;
RefGridSize plan_ref_image_size(int src_w, int src_h, int prev_lat_w, int prev_lat_h, int spatial_ratio, int patch_w,
                                int patch_h) noexcept;

}  // namespace tela::magi2
