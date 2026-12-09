#pragma once

#include "engine/pipeline.h"
#include "gpu/profile.h"
#include "lora/lora.h"
#include "plan/plan.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace h3::engine {

enum class PreviewMode : std::uint8_t { auto_, on, off };

struct UpscalerSpec {
  std::filesystem::path checkpoint;
  std::filesystem::path vae;
  std::optional<float> scale;
  std::optional<int> creativity;
  std::optional<int> tile_size;
  std::optional<float> overlap;
  bool operator==(const UpscalerSpec&) const = default;
};

struct OptionEvent {
  enum class Kind : std::uint8_t { pair, call_break, preset_begin, preset_end };
  Kind kind = Kind::pair;
  std::string text;
};

struct Options {
  std::filesystem::path checkpoint;
  std::filesystem::path models;
  std::filesystem::path text_encoder;
  std::filesystem::path tokenizer;
  std::filesystem::path act_scales;
  std::filesystem::path hessians;
  std::filesystem::path capture_hessians;
  std::vector<lora::File> loras;
  int device = 0;
  std::size_t vram_budget_bytes = 0;
  std::size_t ram_budget_bytes = 0;
  std::filesystem::path spill_dir;
  int gpu_limit = 100;
  PreviewMode preview = PreviewMode::auto_;
  bool is_cache = true;
  bool is_preload_codecs = false;
  bool is_oneshot = false;
  int steps = 0;
  float cfg_scale = 0.0f;
  std::string prompt_neg;
  std::string sampler_name;
  double megapixels = 0.0;
  linear::Format quantize_format = linear::Format::int4;
  bool is_nvfp4_hadamard = false;
  std::optional<plan::CudaGraph> cuda_graph;
  gpu::Overrides overrides;
  std::string text_quant;
  std::optional<UpscalerSpec> upscaler;
  std::vector<std::string> extra;
  std::vector<OptionEvent> history;
  bool has_reset = false;
  bool has_explicit_models = false;
  bool has_explicit_vram_budget = false;
  bool has_explicit_ram_budget = false;
  bool has_explicit_spill_dir = false;
  bool has_explicit_gpu_limit = false;
  bool has_explicit_preload_codecs = false;
  bool has_explicit_text_encoder = false;
  bool has_explicit_text_quant = false;
  bool has_explicit_cfg = false;
  bool has_explicit_sampler = false;
  bool has_explicit_megapixels = false;
  std::size_t auto_preset_lora_count = 0;
  std::size_t auto_preset_extra_count = 0;
};

void apply_env_defaults(Options& opts);
std::vector<std::pair<int, std::string>> read_preset_lines(std::string_view value);
bool apply_option(Options& opts, std::string_view normalized_key, std::string_view value, bool& has_loras);
void apply_pairs(Options& opts, std::span<const std::string_view> pairs, bool& has_loras);
void dedupe_auto_preset_loras(std::vector<lora::File>& loras, std::size_t& auto_preset_lora_count);
Options parse(std::span<const std::string_view> pairs, Options base = {});
UpscalerSpec parse_upscaler_spec(std::string_view key, std::string_view value);
using parse::ValidationError;

std::span<const OptionDef> option_defs() noexcept;
const OptionDef* find_option(std::string_view normalized_key, const Family* family = nullptr) noexcept;
const OptionDef* find_option_by_role(OptionRole role, const Family* family = nullptr) noexcept;
bool is_engine_option_key(std::string_view normalized_key) noexcept;
std::filesystem::path find_preset(std::string_view name, const std::filesystem::path& exe_dir = {});
std::filesystem::path find_default_preset(const std::filesystem::path& exe_dir = {});
gpu::Profile pick_profile(const gpu::Facts& facts, const Options& opts);
RenderMeta render_meta(const h3_engine* engine);
std::filesystem::path resolved_checkpoint(const h3_engine* engine);
enum class RefModKind : std::uint8_t { image, video, audio };

struct RefModSource {
  RefModKind kind = RefModKind::image;
  std::filesystem::path path;
  double megapixels = 0.0;
};

struct RefModBuild {
  std::vector<RefModSource> sources;
  std::string output;
  std::string name;
  std::string concept_type;
  std::string description;
  std::filesystem::path mask;
  float retention = 1.0f;
  double max_seconds = 30.0;
  int max_frames = 0;
  Dtype dtype = Dtype::f32;
  std::vector<std::string> options;
};

struct RefModSummary {
  std::filesystem::path path;
  int format_version = 4;
  int item_count = 0;
  int token_count = 0;
  Dtype dtype = Dtype::f32;
  double elapsed_ms = 0.0;
};

std::optional<float> parse_refmod_retention(std::string_view text);
RefModSummary build_refmod(const RefModBuild& req);

}
