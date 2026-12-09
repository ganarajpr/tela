#pragma once

#include "engine/options.h"
#include "engine/pipeline.h"
#include "models/kandinsky_sr/config.h"

#include <filesystem>
#include <optional>
#include <span>
#include <string>

namespace h3::models::kandinsky_sr {

enum class StitchMode : std::uint8_t { pixel, latent };
enum class AttnOption : std::uint8_t { auto_, dense, nabla };

struct Options {
  std::filesystem::path vae;
  std::filesystem::path upscaler_3d;
  float scale = 2.0f;
  bool has_explicit_scale = false;
  std::optional<int> creativity;
  std::optional<float> timestep;
  int tile_size = 1024;
  bool has_explicit_tile_size = false;
  float overlap = 0.25f;
  AttnOption attn = AttnOption::auto_;
  StitchMode stitch = StitchMode::pixel;
};

std::span<const engine::OptionDef> option_defs() noexcept;
Options parse_sr(const engine::Options& base);
std::filesystem::path resolve_vae_path(const Options& sr_opts, const engine::Options& base,
                                       const ArchConfig& arch);
void validate(const engine::Options& base);
void validate_against_arch(const Options& sr_opts, const engine::Options& base, const ArchConfig& arch);

}
