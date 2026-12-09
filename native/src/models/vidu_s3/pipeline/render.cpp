#include "models/vidu_s3/pipeline.h"

#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/parse.h"
#include "core/perf.h"
#include "core/safetensors.h"
#include "core/sha256.h"
#include "engine/media.h"
#include "models/vidu_s3/dac_vae.h"
#include "models/vidu_s3/pipeline/types.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace h3::vidu_s3 {
namespace {

namespace fs = std::filesystem;

struct Stage0CacheKey {
  Task task = Task::editing;
  bool has_refiner = false;
  int caption_length = 0;
  int video_channels = 0;
  int dac_channels = 0;
  int speech_channels = 0;
  fs::path text_encoder;
  fs::path tokenizer;
  t5gemma::WeightPrecision text_precision = t5gemma::WeightPrecision::int8;
  fs::path video_vae;
  fs::path audio_vae;
  fs::path wav2vec;
  std::string resolution;
  int h_lr_px = 0;
  int w_lr_px = 0;
  int expected_frames = 0;
  int inference_frames = 0;
  std::string prompt_source;
  std::string ref_timeline;
  int guide_w = 0;
  int guide_h = 0;
  int guide_frames = 0;
  float guide_fps = 0.0f;
  std::vector<std::pair<int, int>> sheet_dims;
  int audio_rate = 0;
  int audio_channels = 0;
  int audio_samples = 0;
  std::array<std::uint8_t, 32> media_sha256{};

  bool operator==(const Stage0CacheKey&) const = default;
};

struct Stage0CacheEntry {
  Stage0CacheKey key;
  Stage0Data data;
};

std::pair<int, int> avatar_resolution_hw(std::string_view preset, int width, int height) {
  const int side = resolution_preset_side(preset);
  const double ratio = double(width) / double(height);
  const double hf = std::sqrt(double(side) * side / ratio);
  const double wf = hf * ratio;
  const int h = std::max(16, static_cast<int>(std::llround(hf / 16.0)) * 16);
  const int w = std::max(16, static_cast<int>(std::llround(wf / 16.0)) * 16);
  return {h, w};
}

std::array<std::uint8_t, 32> hash_media_inputs(const h3_inputs& in, const std::vector<h3_picture>& sheets,
                                               bool is_avatar) {
  Sha256 h;
  if (!is_avatar && in.guide && in.guide_frames > 0 && in.guide_width > 0 && in.guide_height > 0) {
    const std::size_t n = std::size_t(in.guide_frames) * std::size_t(in.guide_width) * std::size_t(in.guide_height) * 3u;
    h.update(in.guide, n);
  }
  for (const h3_picture& pic : sheets) {
    h.update_val(pic.width).update_val(pic.height);
    if (pic.rgb && pic.width > 0 && pic.height > 0) {
      h.update(pic.rgb, std::size_t(pic.width) * std::size_t(pic.height) * 3u);
    }
  }
  if (is_avatar && in.audio && in.audio_samples > 0 && in.audio_channels > 0) {
    h.update(in.audio, std::size_t(in.audio_samples) * std::size_t(in.audio_channels) * sizeof(float));
  }
  return h.digest();
}

std::vector<h3_picture> collect_sheets(const h3_inputs& in) {
  std::vector<h3_picture> out;
  if (in.sheets && in.sheet_count > 0) {
    out.assign(in.sheets, in.sheets + in.sheet_count);
  } else if (in.sheet && in.sheet_width > 0 && in.sheet_height > 0) {
    out.push_back({in.sheet, in.sheet_width, in.sheet_height, 0.0, 0});
  }
  return out;
}

const char* quant_name_of(WeightKind kind) noexcept {
  switch (kind) {
    case WeightKind::bf16: return "BF16";
    case WeightKind::w8a8_g64:
    case WeightKind::w8a8_g128: return "W8A8";
    case WeightKind::w4a8_signmag: return "W4A8";
  }
  return "W8A8";
}

void validate_resolved_assets(const Options& opts, const BackboneConfig& cfg) {
  H3_CHECK(!opts.text_encoder.empty(), "Vidu-S3 requires --text-encoder (t5gemma-9b-9b-prefixlm-it)");
  engine::check_file(opts.text_encoder, "text-encoder");
  H3_CHECK(!opts.video_vae.empty(), "Vidu-S3 requires --video-vae (Wan2.2_VAE.safetensors)");
  engine::check_file(opts.video_vae, "video-vae");
  H3_CHECK(!opts.lightvae.empty(), "Vidu-S3 requires --lightvae (lightvae/decoder.safetensors)");
  engine::check_file(opts.lightvae, "lightvae");
  if (!opts.disable_refiner && !opts.refiner.empty()) {
    engine::check_file(opts.refiner, "refiner");
    const Safetensors rst(opts.refiner);
    const BackboneConfig rcfg = BackboneConfig::load(rst, opts.refiner);
    H3_CHECK(rcfg.is_refiner(), "refiner checkpoint is not a Vidu-S3 Refiner: " + opts.refiner.string());
    H3_CHECK(rcfg.task == cfg.task, "refiner task does not match backbone task");
  }
  if (cfg.is_avatar()) {
    H3_CHECK(!opts.audio_vae.empty(), "Vidu-S3 Avatar requires --audio-vae (DAC 48kHz)");
    engine::check_file(opts.audio_vae, "audio-vae");
    DacVae::validate_config(opts.audio_vae);
    H3_CHECK(!opts.wav2vec.empty(), "Vidu-S3 Avatar requires --wav2vec (wav2vec2-base-960h)");
    engine::check_file(opts.wav2vec, "wav2vec");
  }
}

class ViduS3Pipeline final : public engine::Pipeline {
 public:
  ViduS3Pipeline() = default;
  ~ViduS3Pipeline() noexcept override { release_vram(nullptr); }

  engine::ModelSpec spec() const override {
    return {
        .family = "vidu_s3",
        .total_blocks = cfg_.layers,
        .spatial_multiple = has_refiner() ? 32 : 16,
        .latent_channels = cfg_.video_channels > 0 ? cfg_.video_channels : 48,
        .default_fps = k_fps,
        .supports_video = true,
        .supports_audio = cfg_.is_avatar(),
    };
  }

  engine::RenderMeta meta() const override {
    return {
        .family = "vidu_s3",
        .model = options_.checkpoint.stem().string(),
        .quant = parse::ascii_lower(quant_name_of(cfg_.weight_kind)),
    };
  }

  void set_cancel_flag(const std::atomic<bool>* flag) noexcept override { cancel_flag_ = flag; }

  void free_vram(cudaStream_t stream) override {
    if (device_ < 0) return;
    gpu::DeviceGuard dg(device_);
    if (t5_) t5_->free_vram(stream);
    if (dit_.loaded()) dit_.free_vram(stream);
    if (refiner_.loaded()) refiner_.free_vram(stream);
  }

  void configure(const engine::Options& common, const gpu::Profile& profile, cudaStream_t stream, h3_progress_fn,
                 void*) override {
    Options next = parse(common);
    const Safetensors st(next.checkpoint);
    const BackboneConfig next_cfg = BackboneConfig::load(st, next.checkpoint);
    H3_CHECK(!next_cfg.is_refiner(),
               "checkpoint is a Vidu-S3 refiner; pass a Vidu-S3 backbone via --checkpoint and pass this file via --refiner");
    resolve_assets(next, next_cfg);
    validate_resolved_assets(next, next_cfg);

    gpu::DeviceGuard dg(next.device);
    std::string next_gpu_name = gpu::device_name(next.device);

    const bool use_graph = next.cuda_graph.value_or(plan::CudaGraph::auto_) != plan::CudaGraph::off;
    const bool dit_reload = !is_ready_ || next.checkpoint != options_.checkpoint || next.device != options_.device ||
                            next.sink_frames != options_.sink_frames ||
                            next.kv_cache_frames != options_.kv_cache_frames ||
                            next.i0_renoise_t != options_.i0_renoise_t || next.spill_dir != options_.spill_dir ||
                            next.ram_budget_bytes != options_.ram_budget_bytes;
    const bool refiner_changed = next.refiner != options_.refiner || next.disable_refiner != options_.disable_refiner ||
                                 next.device != options_.device || next.spill_dir != options_.spill_dir ||
                                 next.ram_budget_bytes != options_.ram_budget_bytes;
    const bool t5_changed = next.text_encoder != options_.text_encoder || next.tokenizer != options_.tokenizer ||
                            next.text_precision != options_.text_precision || next.device != options_.device ||
                            next.spill_dir != options_.spill_dir || next.ram_budget_bytes != options_.ram_budget_bytes;
    const bool stage0_changed = t5_changed || next.video_vae != options_.video_vae ||
                                next.audio_vae != options_.audio_vae || next.wav2vec != options_.wav2vec ||
                                refiner_changed;

    Dit staged_dit;
    if (dit_reload) {
      if (is_ready_ && next.device == device_) {
        dit_.free_vram(stream);
        refiner_.free_vram(stream);
        if (t5_) t5_->free_vram(stream);
      }
      if (is_ready_ && next.checkpoint != options_.checkpoint) {
        dit_ = Dit{};
        is_ready_ = false;
      }
      DitLoadOptions dopt{};
      dopt.device = next.device;
      dopt.vram_budget_bytes = next.vram_budget_bytes;
      dopt.allow_pin = true;
      dopt.defer_upload = true;
      dopt.spill_dir = next.spill_dir;
      dopt.attn_backend = next.attn_backend;
      dopt.i0_renoise_t = next.i0_renoise_t;
      dopt.sink_frames = next.sink_frames;
      dopt.kv_cache_frames = next.kv_cache_frames;
      dopt.cuda_graph = use_graph;
      staged_dit.load(next.checkpoint, dopt, stream);
    } else {
      dit_.set_attn_backend(next.attn_backend);
      dit_.set_cuda_graph(use_graph);
      dit_.set_vram_budget(next.vram_budget_bytes, stream);
    }
    if (refiner_.loaded() && !refiner_changed) refiner_.set_vram_budget(next.vram_budget_bytes, stream);
    if (t5_ && !t5_changed) t5_->set_vram_budget(next.vram_budget_bytes, stream);

    if (dit_reload) dit_ = std::move(staged_dit);
    if (refiner_changed) refiner_ = Refiner{};
    if (t5_changed) t5_.reset();
    if (stage0_changed) stage0_cache_.reset();

    options_ = std::move(next);
    cfg_ = next_cfg;
    device_ = options_.device;
    gpu_name_ = std::move(next_gpu_name);
    gpu_cc_ = profile.facts.cc;
    is_ready_ = true;
  }

  engine::RenderResult render(const h3_inputs& in, cudaStream_t stream, h3_progress_fn fn, void* ctx) override {
    H3_CHECK(is_ready_ && dit_.loaded(), "ViduS3Pipeline::render: pipeline not configured");
    H3_CHECK(in.request == nullptr, "Vidu-S3 does not support captured --request files");

    gpu::DeviceGuard dg(device_);
    const auto render_t0 = Clock::now();
    const RenderPlan plan = build_render_plan(in);

    h3_progress_event base_ev{};
    base_ev.frames = plan.expected_frames;
    base_ev.width = plan.out_w;
    base_ev.height = plan.out_h;
    base_ev.video_t = plan.lat_frames;
    base_ev.video_h = plan.h_lat;
    base_ev.video_w = plan.w_lat;
    base_ev.total_blocks = cfg_.layers;
    base_ev.cc = gpu_cc_;
    base_ev.gpu_name = gpu_name_.c_str();
    base_ev.quant = quant_name_of(cfg_.weight_kind);
    base_ev.vram_budget = options_.vram_budget_bytes;
    base_ev.cuda_stream = stream;
    base_ev.latent_channels = cfg_.video_channels;
    base_ev.encode_ms = -1.0;
    base_ev.dit_ms = -1.0;
    base_ev.decode_ms = -1.0;

    std::size_t peak_vram_bytes = 0;
    const RenderHooks hooks{cancel_flag_, &peak_vram_bytes, fn, ctx, &base_ev};
    hooks.check_cancelled();

    engine::RenderResult out{};
    out.frame_count = plan.expected_frames;
    out.width = plan.out_w;
    out.height = plan.out_h;
    out.fps = k_fps;
    out.latent_c = cfg_.video_channels;
    out.latent_t = plan.lat_frames;
    out.latent_h = plan.has_refiner ? plan.h_lat * 2 : plan.h_lat;
    out.latent_w = plan.has_refiner ? plan.w_lat * 2 : plan.w_lat;

    hooks.emit(H3_STAGE_ENCODE_START, 0.0);
    const auto s0_t0 = Clock::now();
    const Stage0CacheKey s0_key = make_stage0_key(in, plan);
    Stage0Data local_s0;
    const Stage0Data* s0 = nullptr;
    if (options_.is_cache && stage0_cache_ && stage0_cache_->key == s0_key) {
      s0 = &stage0_cache_->data;
      out.is_cache_hit = 1;
    } else {
      dit_.free_vram(stream);
      refiner_.free_vram(stream);
      local_s0 = run_stage0(in, plan, options_, cfg_, device_, t5_, stream, hooks);
      if (options_.is_cache) {
        stage0_cache_ = Stage0CacheEntry{s0_key, std::move(local_s0)};
        s0 = &stage0_cache_->data;
      } else {
        s0 = &local_s0;
      }
    }
    out.encode_ms = since_ms(s0_t0);
    base_ev.encode_ms = out.encode_ms;
    hooks.emit(H3_STAGE_ENCODE_DONE, out.encode_ms);

    const int s1_chunks = cfg_.is_avatar() ? plan.body_chunks : plan.lat_frames;
    const int s1_steps_per_chunk = std::max(1, static_cast<int>(dit_.timesteps().size()) - 1);
    const int s2_chunks = plan.has_refiner ? (cfg_.is_avatar() ? plan.body_chunks : plan.lat_frames) : 0;
    const int total_steps = s1_chunks * s1_steps_per_chunk + s2_chunks;
    int progress_step = 0;

    hooks.emit(H3_STAGE_SAMPLE_START, 0.0, 0, total_steps);
    const auto s1_t0 = Clock::now();
    int streamed_blocks = 0;
    std::vector<float> stage1_latents =
        run_stage1(plan, *s0, cfg_, device_, dit_, in.seed, stream, hooks, streamed_blocks, progress_step, total_steps,
                   out.step_ms);
    if (options_.is_oneshot) {
      dit_ = Dit{};
      is_ready_ = false;
    }
    out.sample_ms = since_ms(s1_t0);
    base_ev.dit_ms = out.sample_ms;
    base_ev.resident_blocks = cfg_.layers - streamed_blocks;

    hooks.emit(H3_STAGE_DECODE_START, 0.0, progress_step, total_steps);
    const auto s2_t0 = Clock::now();
    double refiner_dit_ms = 0.0;
    run_stage2(plan, *s0, stage1_latents, options_, cfg_, device_, refiner_, in.seed, stream, hooks, progress_step,
               total_steps, refiner_dit_ms, out);
    out.decode_ms = since_ms(s2_t0);
    base_ev.decode_ms = out.decode_ms;
    hooks.emit(H3_STAGE_DECODE_DONE, out.decode_ms, total_steps, total_steps);

    if (cfg_.is_avatar()) {
      out.audio = s0->mux_audio_48k;
      out.audio_rate = k_audio_rate_hz;
    }
    out.peak_bytes = peak_vram_bytes;

    const double total_ms = since_ms(render_t0);
    const double dit_total_ms = out.sample_ms + refiner_dit_ms;
    const double vae_total_ms = std::max(0.0, out.decode_ms - refiner_dit_ms);
    perf::state().emit(streamed_blocks, cfg_.layers, out.encode_ms, dit_total_ms, vae_total_ms, total_ms);
    hooks.emit(H3_STAGE_DONE, total_ms, total_steps, total_steps);
    return out;
  }

 private:
  bool has_refiner() const noexcept { return !options_.disable_refiner && !options_.refiner.empty(); }

  RenderPlan build_render_plan(const h3_inputs& in) const {
    RenderPlan p{};
    p.has_refiner = has_refiner();
    p.sheets = collect_sheets(in);
    for (const h3_picture& pic : p.sheets) {
      H3_CHECK(pic.rgb != nullptr && pic.width > 0 && pic.height > 0 && pic.width <= k_max_dim &&
                     pic.height <= k_max_dim,
                 "Vidu-S3 reference image must have non-null pixels and dimensions in (0, 4096]");
    }
    const int req_mult = p.has_refiner ? 32 : 16;

    if (cfg_.is_avatar()) {
      H3_CHECK(!p.sheets.empty(), "Vidu-S3 Avatar requires a reference portrait image (--ref <image>)");
      H3_CHECK(in.audio != nullptr && in.audio_samples > 0 && in.audio_rate > 0 &&
                     (in.audio_channels == 1 || in.audio_channels == 2),
                 "Vidu-S3 Avatar requires driving audio (--ref <audio.wav> or --audio <audio.wav>)");
      if (in.frames > 0) {
        H3_CHECK(in.frames >= 13 && (in.frames - 1) % 12 == 0,
                   "Vidu-S3 Avatar --frames must satisfy frames >= 13 and (frames - 1) % 12 == 0");
        p.body_chunks = (in.frames - 1) / 12;
        H3_CHECK(p.body_chunks <= k_max_body_chunks, "Vidu-S3 Avatar --frames exceeds maximum body chunks");
        p.expected_frames = in.frames;
      } else {
        const double audio_s = double(in.audio_samples) / double(in.audio_rate);
        const double raw_chunks = std::ceil(audio_s / 0.5 - 1e-9);
        H3_CHECK(std::isfinite(raw_chunks) && raw_chunks <= double(k_max_body_chunks),
                   "Vidu-S3 Avatar audio duration exceeds maximum body chunks");
        p.body_chunks = std::max(1, static_cast<int>(raw_chunks));
        p.expected_frames = 1 + 12 * p.body_chunks;
      }
      p.inference_frames = p.expected_frames;
      p.lat_frames = 1 + 3 * p.body_chunks;
      p.duration_s = 0.5 * double(p.body_chunks);
      if (!options_.ref_timeline.empty()) {
        p.ref_changes = parse_refs(options_.ref_timeline, static_cast<int>(p.sheets.size()), p.duration_s);
      }
    } else {
      H3_CHECK(in.guide != nullptr && in.guide_width > 0 && in.guide_height > 0 && in.guide_width <= k_max_dim &&
                     in.guide_height <= k_max_dim && in.guide_frames > 0,
                 "Vidu-S3 Editing requires a source video (--ref <video.mp4> or --guide <video.mp4>)");
      H3_CHECK(in.guide_frames >= 9 && in.guide_frames <= 4 * k_max_body_chunks,
                 "Vidu-S3 Editing requires a source video with 9..40000 frames");
      H3_CHECK(p.sheets.size() <= 2, "Vidu-S3 Editing accepts at most 2 reference images");
      if (in.frames > 0) {
        H3_CHECK(in.frames >= 9 && (in.frames - 1) % 4 == 0,
                   "Vidu-S3 Editing --frames must satisfy frames >= 9 and (frames - 1) % 4 == 0");
        H3_CHECK(in.guide_frames >= in.frames,
                   "Vidu-S3 Editing source video has fewer frames than requested --frames");
        p.expected_frames = in.frames;
        p.inference_frames = in.frames;
      } else {
        p.expected_frames = in.guide_frames;
        const int rem = (p.expected_frames - 1) % 4;
        p.inference_frames = rem == 0 ? p.expected_frames : (p.expected_frames + (4 - rem));
      }
      p.lat_frames = 1 + (p.inference_frames - 1) / 4;
      p.duration_s = double(p.expected_frames) / double(k_fps);
    }

    if (in.width > 0 || in.height > 0) {
      H3_CHECK(in.width > 0 && in.height > 0 && (in.width % req_mult == 0) && (in.height % req_mult == 0),
                 "Vidu-S3 output width/height must be positive multiples of " + std::to_string(req_mult));
      p.out_w = in.width;
      p.out_h = in.height;
      p.w_lr_px = p.has_refiner ? in.width / 2 : in.width;
      p.h_lr_px = p.has_refiner ? in.height / 2 : in.height;
    } else {
      std::tie(p.h_lr_px, p.w_lr_px) =
          cfg_.is_avatar() ? avatar_resolution_hw(options_.resolution, p.sheets[0].width, p.sheets[0].height)
                           : editing_resolution_hw(options_.resolution, in.guide_width, in.guide_height);
      p.out_h = p.has_refiner ? p.h_lr_px * 2 : p.h_lr_px;
      p.out_w = p.has_refiner ? p.w_lr_px * 2 : p.w_lr_px;
    }

    H3_CHECK(p.out_w > 0 && p.out_h > 0 && p.out_w <= k_max_dim && p.out_h <= k_max_dim && p.w_lr_px > 0 &&
                   p.h_lr_px > 0 && p.w_lr_px <= k_max_dim && p.h_lr_px <= k_max_dim,
               "Vidu-S3 output dimensions must be in (0, 4096]");
    p.h_lat = p.h_lr_px / 16;
    p.w_lat = p.w_lr_px / 16;
    H3_CHECK(p.h_lat > 0 && p.w_lat > 0, "Vidu-S3 latent grid must be positive");

    const std::string_view raw_prompt =
        !options_.prompt_timeline.empty() ? std::string_view(options_.prompt_timeline)
                                          : (in.prompt ? std::string_view(in.prompt) : std::string_view{});
    H3_CHECK(!parse::trim(raw_prompt).empty(), "Vidu-S3 requires --prompt or --prompt-timeline");
    p.prompt_source = std::string(raw_prompt);
    p.prompt_segments = parse_prompts(p.prompt_source, p.duration_s);
    if (!cfg_.is_avatar()) {
      H3_CHECK(p.prompt_segments.size() == 1,
                 "Vidu-S3 Editing uses one static prompt; multi-segment timelines require Avatar");
    }
    return p;
  }

  Stage0CacheKey make_stage0_key(const h3_inputs& in, const RenderPlan& p) const {
    Stage0CacheKey k{};
    k.task = cfg_.task;
    k.has_refiner = p.has_refiner;
    k.caption_length = cfg_.caption_length;
    k.video_channels = cfg_.video_channels;
    k.dac_channels = cfg_.dac_channels;
    k.speech_channels = cfg_.speech_channels;
    k.text_encoder = options_.text_encoder;
    k.tokenizer = options_.tokenizer;
    k.text_precision = options_.text_precision;
    k.video_vae = options_.video_vae;
    k.audio_vae = options_.audio_vae;
    k.wav2vec = options_.wav2vec;
    k.resolution = options_.resolution;
    k.h_lr_px = p.h_lr_px;
    k.w_lr_px = p.w_lr_px;
    k.expected_frames = p.expected_frames;
    k.inference_frames = p.inference_frames;
    k.prompt_source = p.prompt_source;
    k.ref_timeline = options_.ref_timeline;
    k.guide_w = in.guide_width;
    k.guide_h = in.guide_height;
    k.guide_frames = in.guide_frames;
    k.guide_fps = in.guide_fps;
    k.sheet_dims.reserve(p.sheets.size());
    for (const h3_picture& pic : p.sheets) k.sheet_dims.emplace_back(pic.width, pic.height);
    if (cfg_.is_avatar()) {
      k.audio_rate = in.audio_rate;
      k.audio_channels = in.audio_channels;
      k.audio_samples = in.audio_samples;
    }
    k.media_sha256 = hash_media_inputs(in, p.sheets, cfg_.is_avatar());
    return k;
  }

  Options options_;
  BackboneConfig cfg_{};
  int device_ = -1;
  int gpu_cc_ = 0;
  std::string gpu_name_;
  bool is_ready_ = false;
  const std::atomic<bool>* cancel_flag_ = nullptr;

  std::unique_ptr<t5gemma::Encoder> t5_;
  Dit dit_;
  Refiner refiner_;
  std::optional<Stage0CacheEntry> stage0_cache_;
};

}  // namespace

std::pair<int, int> editing_resolution_hw(std::string_view preset, int width, int height) {
  const int side = resolution_preset_side(preset);
  const double scale = std::sqrt(double(side) * side / (double(width) * height));
  const int h = std::max(1, static_cast<int>(double(height) * scale / 16.0)) * 16;
  const int w = std::max(1, static_cast<int>(double(width) * scale / 16.0)) * 16;
  return {h, w};
}

}  // namespace h3::vidu_s3

namespace h3::models::vidu_s3 {

const engine::Family& family() {
  static const engine::Family k_vidu_family{
      .name = "vidu_s3",
      .probe = [](const Safetensors& st) -> std::optional<engine::ModelSpec> {
        const auto summary = h3::vidu_s3::probe_summary(st);
        if (!summary) return std::nullopt;
        if (summary->is_refiner) {
          throw parse::ValidationError(
              "checkpoint is a Vidu-S3 refiner; pass a Vidu-S3 backbone via --checkpoint and pass this file via --refiner",
              "checkpoint");
        }
        return engine::ModelSpec{
            .family = "vidu_s3",
            .total_blocks = summary->layers,
            .spatial_multiple = 16,
            .latent_channels = summary->latent_channels,
            .default_fps = h3::vidu_s3::k_fps,
            .supports_video = true,
            .supports_audio = summary->is_avatar,
        };
      },
      .options = &h3::vidu_s3::option_defs,
      .validate = &h3::vidu_s3::validate,
      .find_default_ckpt = nullptr,
      .create = []() -> std::unique_ptr<engine::Pipeline> {
        return std::make_unique<h3::vidu_s3::ViduS3Pipeline>();
      },
      .quantize = nullptr,
  };
  return k_vidu_family;
}

}  // namespace h3::models::vidu_s3
