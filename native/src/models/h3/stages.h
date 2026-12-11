#pragma once

#include "core/arena.h"
#include "engine/inpaint.h"
#include "engine/media.h"
#include "h3/engine.h"
#include "models/h3/codecopsd.h"
#include "models/h3/config.h"
#include "models/h3/dit.h"
#include "models/h3/refmod.h"
#include "models/h3/video_vae.h"
#include "models/qwen3vl/qwen3vl.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace h3::engine {

inline constexpr int k_max_guides = 16;
inline constexpr int k_max_audio_refs = 16;

inline constexpr bool window_scope_includes(std::uint64_t mask, int wi) noexcept {
  return mask == 0 || wi < 0 || (wi < 64 && ((mask >> wi) & std::uint64_t(1)) != 0);
}

struct Prompt {
  std::vector<__nv_bfloat16> states;
  std::vector<std::uint8_t> tags;
  std::vector<std::uint8_t> keep;

  std::vector<float> attn_l24;
  std::vector<float> attn_l40;
  std::vector<std::int32_t> vision_rows;
  int sheet_vision_count = 0;
  int guide_blocks = 0;
};
struct Sheet {
  std::vector<float> latent;
  int h = 0, w = 0;
  std::vector<std::uint8_t> keep;
};
struct Guide {
  std::vector<float> latent;
  int t = 0, h = 0, w = 0;
  std::vector<std::uint8_t> keep;
  std::vector<std::uint8_t> cache;
};
struct GazeSet {
  std::vector<Gaze> sheets;
  std::vector<Gaze> guides;
};
struct AudioTrack {
  std::vector<float> latent;
  int steps = 0;
  bool empty() const noexcept { return steps <= 0 || latent.empty(); }
};
struct Sound {
  std::vector<AudioTrack> guide_refs;
  std::vector<AudioTrack> standalone_refs;
  AudioTrack target;
};
struct Keyframe {
  int frame_index = 0;
  std::vector<float> latent;
  int t = 1, h = 0, w = 0;
};
struct AudioKeyframe {
  double cursor_offset = 0.0;
  std::vector<float> latent;
  int steps = 0;
};
struct KeyframeInputs {
  h3_picture first{};
  h3_picture last{};
  std::vector<h3_picture> pinned;
  h3_video context_video{};
  std::vector<float> context_video_latent;
  h3_audio_ref context_audio{};
  int context_audio_frames = 0;

  bool has_first() const { return first.rgb != nullptr || first.width > 0 || first.height > 0; }
  bool has_last() const { return last.rgb != nullptr || last.width > 0 || last.height > 0; }
  bool has_pinned() const { return !pinned.empty(); }
  bool has_context_latent() const { return !context_video_latent.empty(); }
  bool has_context_video() const { return context_video.rgb != nullptr || context_video.frames > 0 || has_context_latent(); }
  bool has_context_audio() const {
    return context_audio.pcm != nullptr || (context_video.audio != nullptr && context_video.audio_samples > 0);
  }
  bool empty() const { return !has_first() && !has_last() && !has_pinned() && !has_context_video(); }
};
struct Canvas {
  std::vector<float> latent;
  std::vector<float> mask;
  int t = 0, h = 0, w = 0;
  bool empty() const noexcept { return latent.empty(); }
};
struct RefModBlock {
  refmod::Kind kind = refmod::Kind::image;
  int t = 1, h = 0, w = 0;
  std::vector<float> latent;
};
struct Encoded {
  Prompt prompt;
  Prompt prompt_neg;
  Sheet sheet;
  std::vector<Sheet> sheets;
  std::vector<Guide> guides;
  Sound sound;
  std::vector<Keyframe> keyframes;
  std::vector<AudioKeyframe> audio_keyframes;
  Canvas canvas;
  std::vector<RefModBlock> refmods;
};

enum class AudioMode : std::uint8_t { forced, generate, none };
enum class DiffDiffusion : std::uint8_t { auto_, on, off };
enum class WindowBlendMode : std::uint8_t { auto_, average, pin, warmup };

struct WindowBlend {
  WindowBlendMode mode = WindowBlendMode::auto_;
  int seq_steps = -1;
  int carry_frames = 0;
  bool operator==(const WindowBlend&) const = default;
};

struct PackSettings {
  model::Sampler sampler = model::Sampler::lcm;
  std::vector<float> knots;
  float shift_video = model::shift_video, shift_audio = model::shift_audio;
  double megapixels = 0.92;
  double guide_megapixels = 0.23;
  bool has_explicit_guide_megapixels = false;
  std::optional<double> sheet_megapixels;
  float visual_aug = 0.999f, audio_aug = 1.f;
  AudioMode audio_mode = AudioMode::forced;
  bool is_image_model = false;
  bool is_remake = false;
  int visual_refmod_count = 0;
  std::vector<int> pins;
  float keyframe_until = 0.f;
  float denoise = 1.f;
  DiffDiffusion diff_diffusion = DiffDiffusion::auto_;
  bool is_facefix = false;
};

struct AudioGeometry {
  int cut = 0, samples = 0;
  int reference_t = 0, reference_offset = 0;
};

struct GuideGeometry {
  int frames = 0;
  int width = 0, height = 0;
  int feed_width = 0, feed_height = 0;
  AudioGeometry audio;
  std::uint64_t window_mask = 0;
};

struct SheetGeometry {
  int width = 0, height = 0;
  int vision_width = 0, vision_height = 0;
  std::uint64_t window_mask = 0;
};

struct Geometry {
  int width = 0, height = 0, frames = 0;
  int video_t = 0, audio_t = 0;
  int context_video_frames = 0, context_video_t = 0, context_audio_frames = 0, context_audio_t = 0;
  bool context_from_latent = false;
  std::vector<GuideGeometry> guides;
  int sheet_width = 0, sheet_height = 0;
  std::vector<SheetGeometry> sheets;
  bool has_first_frame = false;
  bool has_last_frame = false;
  bool is_remake = false;
  AudioMode audio_mode = AudioMode::forced;
  int visual_refmod_count = 0;
  std::vector<int> pins;
  std::vector<int> pinned_sheets;
  std::vector<AudioGeometry> standalone_audios;
  int target_audio_samples = 0;

  bool has_guides() const noexcept { return !guides.empty(); }
  bool has_keyframes() const noexcept { return has_first_frame || has_last_frame || !pins.empty() || context_video_t > 0; }
  const AudioGeometry& forced_audio() const noexcept {
    static constexpr AudioGeometry k_empty{};
    if (guides.size() == 1 && standalone_audios.empty()) return guides[0].audio;
    if (standalone_audios.size() == 1) return standalone_audios[0];
    return k_empty;
  }
  int total_ref_audio_t() const noexcept {
    int total = 0;
    for (const GuideGeometry& gg : guides) total += gg.audio.reference_t;
    for (const AudioGeometry& sa : standalone_audios) total += sa.reference_t;
    return total;
  }
  bool has_any_audio() const noexcept {
    for (const GuideGeometry& gg : guides)
      if (gg.audio.cut > 0) return true;
    for (const AudioGeometry& sa : standalone_audios)
      if (sa.cut > 0) return true;
    return false;
  }
};

std::vector<h3_picture> input_sheets(const h3_inputs& inputs);
std::vector<h3_video> input_guides(const h3_inputs& inputs, AudioMode audio_mode = AudioMode::forced);
std::vector<h3_audio_ref> input_audios(const h3_inputs& inputs);
std::vector<h3_audio_ref> standalone_audios(const h3_inputs& inputs, AudioMode audio_mode = AudioMode::forced);
h3_audio_ref forced_audio_source(const h3_inputs& inputs, AudioMode audio_mode = AudioMode::forced);
void resolve_render_audio(h3_inputs& eff, PackSettings& pack, bool has_explicit_audio_mode,
                          std::vector<float>& canvas_audio_buf, inpaint::CanvasMedia& canvas, int canvas_frames);

Geometry geometry(const h3_inputs& inputs, const PackSettings& settings, const KeyframeInputs* keyframes = nullptr);

std::pair<int, int> size_short_edge(int width, int height, int low, int high);

int latent_frames(int frames);

int round_up_frames(int frames);

inline inpaint::MaskGrid h3_mask_grid(int frames, std::vector<int>& starts) {
  starts = (frames == 1) ? std::vector<int>{0} : frame_groups(frames);
  return {model::latent_channels, 16, 32, 1, starts};
}

struct Decoded {
  std::vector<std::uint8_t> frames;
  int frame_count = 0, width = 0, height = 0;
  std::vector<float> audio;
  int audio_rate = 0;
  std::string vae_label;
};

struct CodecPaths {
  std::filesystem::path text_encoder;
  std::filesystem::path video_vae;
  std::filesystem::path video_vae_decode;
  std::filesystem::path image_vae;
  std::filesystem::path audio_vae;
  std::filesystem::path tokenizer;
  std::filesystem::path models;
  bool has_explicit_models = false;
  bool is_vae_encode_int8 = true;
  vae::DecodePrecision vae_decode_precision = vae::DecodePrecision::int8;
  text_encoder::WeightPrecision text_precision = text_encoder::WeightPrecision::int8;
  std::optional<std::size_t> vram_budget;
  std::optional<bool> is_preload_codecs;
  std::filesystem::path spill_dir;
};

enum class Stage : std::uint8_t { video_dec, image_dec, audio_dec };

constexpr std::size_t k_tight_codec_vram_bytes = std::size_t(16) << 30;
constexpr std::size_t k_codec_preload_vram_bytes = std::size_t(1) << 30;

constexpr bool allows_resident_codecs(bool is_preload_codecs, std::size_t vram_budget_bytes,
                                      std::size_t device_total_bytes) noexcept {
  if (!is_preload_codecs) return false;
  const std::size_t effective_bytes =
      vram_budget_bytes > 0
          ? (device_total_bytes > 0 ? std::min(vram_budget_bytes, device_total_bytes) : vram_budget_bytes)
          : device_total_bytes;
  return effective_bytes > k_tight_codec_vram_bytes;
}

class Codecs {
 public:
  class PrefetchGuard {
   public:
    PrefetchGuard() = default;
    explicit PrefetchGuard(const Codecs* codecs) noexcept : codecs_(codecs) {}
    ~PrefetchGuard() noexcept { cancel(); }
    PrefetchGuard(const PrefetchGuard&) = delete;
    PrefetchGuard& operator=(const PrefetchGuard&) = delete;
    PrefetchGuard(PrefetchGuard&& other) noexcept : codecs_(std::exchange(other.codecs_, nullptr)) {}
    PrefetchGuard& operator=(PrefetchGuard&& other) noexcept {
      if (this != &other) {
        cancel();
        codecs_ = std::exchange(other.codecs_, nullptr);
      }
      return *this;
    }

   private:
    void cancel() noexcept;
    const Codecs* codecs_ = nullptr;
  };

  explicit Codecs(const CodecPaths& paths);
  ~Codecs();
  Codecs(const Codecs&) = delete;
  Codecs& operator=(const Codecs&) = delete;

  void configure(std::size_t vram_budget, bool is_preload_codecs);
  void check_required(bool need_video_enc, bool need_video_dec, bool need_image_dec, bool need_audio) const;
  bool should_overlap_encode() const;
  void set_encode_overlap(bool active) noexcept;

  GazeSet gaze(const h3_inputs& inputs, const Geometry& geometry, const CodecOpsdSettings& settings) const;

  void start_prep(const h3_inputs& inputs, const Geometry& geometry, bool need_guide, bool need_sound);
  void clear_prep();
  void finish_encode();
  void finish_decode();
  Prompt encode_prompt(const h3_inputs& inputs, const Geometry& geometry, Arena& arena, cudaStream_t stream,
                       bool use_prefix_cache = true, const GazeSet* gazes = nullptr, bool capture_saliency = false,
                       std::string_view picture_label = "<Picture %d>: ",
                       const KeyframeInputs* keyframes = nullptr, int window_index = -1);
  std::vector<Sheet> encode_sheets(const h3_inputs& inputs, const Geometry& geometry, Arena& arena, cudaStream_t stream);
  std::vector<Keyframe> encode_keyframes(const KeyframeInputs& keyframes, const Geometry& geometry, Arena& arena,
                                         cudaStream_t stream);
  std::vector<AudioKeyframe> encode_context_audio(const KeyframeInputs& keyframes, const Geometry& geometry,
                                                  Arena& arena, cudaStream_t stream);
  std::vector<Guide> encode_guides(const h3_inputs& inputs, const Geometry& geometry, Arena& arena, cudaStream_t stream);
  std::vector<float> encode_canvas(const std::uint8_t* rgb, int frames, int height, int width, Arena& arena,
                                   cudaStream_t stream);
  std::size_t canvas_encode_scratch_bytes(int frames, int height, int width) const;
  Sound encode_sound(const h3_inputs& inputs, const Geometry& geometry, Arena& arena, cudaStream_t stream);
  std::pair<std::vector<float>, int> encode_audio_ref(const float* pcm, int samples, int channels, int rate,
                                                      Arena& arena, cudaStream_t stream);

  std::size_t encode_scratch_bytes(const Geometry& geometry, bool need_prompt, bool need_sheet, bool need_guide,
                                   bool need_sound, bool need_keyframes = false) const;
  [[nodiscard]] PrefetchGuard prefetch(std::span<const Stage> stages, int threads = 4) const;
  std::size_t decode_scratch_bytes(int t, int h, int w, int audio_t = 0, AudioMode audio_mode = AudioMode::forced,
                                   bool skip_video_decode = false) const;
  Decoded decode(const model::Result& result, const model::Request& request, const h3_inputs& inputs,
                 const Geometry& geometry, Arena& arena, cudaStream_t stream,
                 AudioMode audio_mode = AudioMode::forced, bool skip_video_decode = false) const;

 private:
  friend class PrefetchGuard;
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

model::Request pack(const Encoded& encoded, const h3_inputs& inputs, const PackSettings& settings);

}
