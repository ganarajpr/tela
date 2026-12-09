#pragma once

#include "core/parse.h"
#include "core/safetensors.h"
#include "gpu/profile.h"
#include "h3/engine.h"

#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace h3::engine {

struct Options;

enum class OptionKind : std::uint8_t { flag, integer, number, text, model_asset, media_input, host_path };
enum class HttpPolicy : std::uint8_t { deny, allow, bare_model_id, upload_only };
enum class OptionRole : std::uint8_t { none, first_frame, last_frame, edit_canvas, edit_mask, prompt_source };

struct OptionDef {
  std::string_view key;
  OptionKind kind = OptionKind::text;
  HttpPolicy http = HttpPolicy::deny;
  OptionRole role = OptionRole::none;
  const char* model_subdir = nullptr;
  bool repeatable = false;
  bool allow_at_file = false;
  bool allow_colon_suffix = false;
};

struct ModelSpec {
  const char* family = "";
  int total_blocks = 0;
  int spatial_multiple = 16;
  int latent_channels = 16;
  float default_fps = 0.f;
  bool supports_video = false;
  bool supports_audio = false;
  bool requires_prompt = true;
  bool is_upscaler = false;
};

struct ProbedModel {
  const struct Family* family = nullptr;
  ModelSpec spec{};
  std::uint64_t total_bytes = 0;
};

struct RenderMeta {
  std::string family;
  std::string model = "tela";
  std::string quant = "int8";
};

struct RenderResult {
  std::vector<std::uint8_t> frames;
  int frame_count = 0;
  int width = 0;
  int height = 0;
  float fps = 0.f;
  std::vector<float> audio;
  int audio_rate = 0;
  std::vector<float> latent;
  int latent_c = 0;
  int latent_t = 0;
  int latent_h = 0;
  int latent_w = 0;
  int is_cache_hit = 0;
  double encode_ms = 0.0;
  double pack_ms = 0.0;
  double sample_ms = 0.0;
  double decode_ms = 0.0;
  double restore_ms = 0.0;
  std::vector<double> step_ms;
  std::size_t peak_bytes = 0;
};

struct Pipeline {
  virtual ~Pipeline() = default;
  virtual ModelSpec spec() const = 0;
  virtual RenderMeta meta() const = 0;
  virtual void configure(const Options& opts, const gpu::Profile& profile, cudaStream_t stream,
                         h3_progress_fn fn, void* ctx) = 0;
  virtual RenderResult render(const h3_inputs& in, cudaStream_t stream, h3_progress_fn fn, void* ctx) = 0;
  virtual void free_vram(cudaStream_t stream) = 0;
  virtual void release_vram(cudaStream_t stream) noexcept {
    try {
      free_vram(stream);
    } catch (...) {}
  }
  virtual void set_cancel_flag(const std::atomic<bool>* flag) noexcept { (void)flag; }
};

struct Family {
  const char* name = "";
  std::optional<ModelSpec> (*probe)(const Safetensors& ckpt) = nullptr;
  std::span<const OptionDef> (*options)() noexcept = nullptr;
  void (*validate)(const Options& opts) = nullptr;
  std::filesystem::path (*find_default_ckpt)(std::span<const parse::ModelRoot> roots, bool prefer_nvfp4) = nullptr;
  std::unique_ptr<Pipeline> (*create)() = nullptr;
  void (*quantize)(const Options& opts, const std::filesystem::path& out, cudaStream_t stream,
                   h3_progress_fn fn, void* ctx) = nullptr;
};

std::span<const Family> families();
const Family* probe_family(const Safetensors& ckpt);
const Family* probe_family_path(const std::filesystem::path& path);
std::optional<ProbedModel> probe_model(const std::filesystem::path& path);
bool codec_gazer_available();

}
