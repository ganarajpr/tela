#pragma once

#include "engine/options.h"
#include "engine/pipeline.h"
#include "models/t5gemma/t5gemma.h"
#include "models/vidu_s3/config.h"

#include <filesystem>
#include <span>
#include <string>
#include <string_view>

namespace h3::vidu_s3 {

struct Options : engine::Options {
  std::filesystem::path refiner;
  std::filesystem::path video_vae;
  std::filesystem::path lightvae;
  std::filesystem::path audio_vae;
  std::filesystem::path wav2vec;
  std::string resolution = "512";
  int sink_frames = 0;
  int kv_cache_frames = 0;
  float i0_renoise_t = 0.0f;
  std::string prompt_timeline;
  std::string ref_timeline;
  bool disable_refiner = false;
  AttnBackend attn_backend = AttnBackend::auto_default;
  t5gemma::WeightPrecision text_precision = t5gemma::WeightPrecision::int8;
};

std::span<const engine::OptionDef> option_defs() noexcept;
int resolution_preset_side(std::string_view preset);
Options parse(const engine::Options& common);
Options parse(std::span<const std::string_view> pairs);
void validate(const engine::Options& common);
void resolve_assets(Options& opts, const BackboneConfig& cfg);

}  // namespace h3::vidu_s3
