#include "models/vidu_s3/options.h"

#include "core/parse.h"
#include "core/safetensors.h"
#include "models/vidu_s3/timeline.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace h3::vidu_s3 {
namespace {

namespace fs = std::filesystem;

using parse::ascii_lower;
using parse::fail;
using parse::named;
using parse::number;
using parse::set_path;
using parse::split_pair;
using parse::toggle;

constexpr std::pair<std::string_view, int> k_resolution_presets[] = {
    {"384", 384},   {"512", 512},   {"768", 768},   {"360p", 480},
    {"480p", 640},  {"540p", 720},  {"720p", 960},  {"1080p", 1440},
};

void reject_pth_vae(std::string_view key, const fs::path& p) {
  if (ascii_lower(p.extension().string()) == ".pth") {
    fail(key, p.string(),
         "unconverted Wan2.2 .pth checkpoint is not supported; convert once via: "
         "python3 tools/convert_wan22_vae.py " +
             p.string() + " " + fs::path(p).replace_extension(".safetensors").string());
  }
}

void apply_t5_quant(Options& opts, std::string_view value) {
  const std::string low = ascii_lower(value);
  if (low.empty() || low == "auto" || low == "int8") {
    opts.text_precision = t5gemma::WeightPrecision::int8;
    return;
  }
  if (low == "bf16") {
    opts.text_precision = t5gemma::WeightPrecision::bf16;
    return;
  }
  fail("quant", "text=" + std::string(value), "Vidu-S3 text encoder supports auto, int8, or bf16");
}

void apply_vidu_extra(Options& opts, std::string_view raw) {
  const auto [key, value, has_eq] = split_pair(raw, true);
  if (key == "refiner") {
    const std::string low = ascii_lower(value);
    if (low == "off" || low == "none") {
      opts.refiner.clear();
      opts.disable_refiner = true;
    } else {
      set_path(opts.refiner, key, value);
      opts.disable_refiner = false;
    }
  } else if (key == "no-refiner") {
    opts.disable_refiner = toggle(key, has_eq ? value : std::string_view{});
    if (opts.disable_refiner) opts.refiner.clear();
  } else if (key == "video-vae") {
    set_path(opts.video_vae, key, value);
    reject_pth_vae(key, opts.video_vae);
  } else if (key == "lightvae") {
    set_path(opts.lightvae, key, value);
  } else if (key == "audio-vae") {
    set_path(opts.audio_vae, key, value);
  } else if (key == "wav2vec") {
    set_path(opts.wav2vec, key, value);
  } else if (key == "resolution") {
    const std::string low = ascii_lower(value);
    (void)named(key, value, k_resolution_presets, low);
    opts.resolution = low;
  } else if (key == "sink-frames") {
    const int n = number<int>(key, value, value);
    if (n < 0) fail(key, value, "must be 0 (default) or >= 1");
    opts.sink_frames = n;
  } else if (key == "kv-cache-frames") {
    const int n = number<int>(key, value, value);
    if (n < 0 || n == 1) fail(key, value, "must be 0 (default) or >= 2");
    opts.kv_cache_frames = n;
  } else if (key == "i0-renoise-t") {
    const float t = number<float>(key, value, value);
    if (!(t >= 0.0f && t <= 1.0f)) fail(key, value, "must be in [0.0, 1.0]");
    opts.i0_renoise_t = t;
  } else if (key == "prompt-timeline") {
    if (parse::trim(value).empty()) fail(key, value, "must not be empty");
    (void)parse_prompts(value);
    opts.prompt_timeline = std::string(value);
  } else if (key == "ref-timeline") {
    if (parse::trim(value).empty()) fail(key, value, "must not be empty");
    (void)parse_refs(value);
    opts.ref_timeline = std::string(value);
  } else if (key == "attn") {
    static constexpr std::pair<std::string_view, AttnBackend> k_attn[] = {
        {"auto", AttnBackend::auto_default},
        {"flash", AttnBackend::flash},
        {"sage", AttnBackend::sage},
    };
    opts.attn_backend = named(key, value, k_attn, ascii_lower(value));
  } else {
    throw engine::ValidationError("unknown option '" + key + "'", key);
  }
}

void validate_common_and_parsed(const Options& opts) {
  if (!opts.loras.empty()) {
    throw engine::ValidationError("Vidu-S3 does not support --lora", "lora");
  }
  if (opts.cfg_scale > 1.0f) {
    throw engine::ValidationError("Vidu-S3 does not support CFG (--cfg > 1.0)", "cfg");
  }
  if (!opts.prompt_neg.empty()) {
    throw engine::ValidationError("Vidu-S3 does not support --prompt-neg", "prompt-neg");
  }
  if (opts.steps > 0) {
    throw engine::ValidationError("Vidu-S3 uses a fixed Euler schedule and does not support --steps", "steps");
  }
  if (!opts.sampler_name.empty()) {
    throw engine::ValidationError("Vidu-S3 uses a fixed Euler schedule and does not support --sampler", "sampler");
  }
  if (opts.sink_frames > 0 && opts.kv_cache_frames > 0 && opts.kv_cache_frames <= opts.sink_frames) {
    throw engine::ValidationError("kv-cache-frames must be greater than sink-frames", "kv-cache-frames");
  }
  if (!opts.video_vae.empty()) reject_pth_vae("video-vae", opts.video_vae);

  if (!opts.checkpoint.empty()) {
    const auto resolved = Safetensors::try_resolve_checkpoint_path(opts.checkpoint);
    if (resolved) {
      std::optional<BackboneConfig> cfg;
      try {
        const Safetensors st(*resolved);
        if (const auto summary = probe_summary(st); summary && !summary->is_refiner) {
          cfg = BackboneConfig::load(st, *resolved);
        }
      } catch (...) {}
      if (cfg) {
        if (opts.overrides.weights) {
          const linear::Format want = *opts.overrides.weights;
          const bool ok =
              (want == linear::Format::bf16 && cfg->weight_kind == WeightKind::bf16) ||
              (want == linear::Format::int8 &&
               (cfg->weight_kind == WeightKind::w8a8_g64 || cfg->weight_kind == WeightKind::w8a8_g128)) ||
              (want == linear::Format::int4 && opts.overrides.linear == linear::Path::w4a8 &&
               cfg->weight_kind == WeightKind::w4a8_signmag);
          if (!ok) {
            throw engine::ValidationError("--quant dit=... does not match Vidu-S3 checkpoint weight format", "quant");
          }
        }
        if (!cfg->is_avatar()) {
          if (opts.i0_renoise_t > 0.0f) {
            throw engine::ValidationError("i0-renoise-t is only supported on Vidu-S3 Avatar checkpoints",
                                          "i0-renoise-t");
          }
          if (!opts.ref_timeline.empty()) {
            throw engine::ValidationError("ref-timeline is only supported on Vidu-S3 Avatar checkpoints",
                                          "ref-timeline");
          }
          if (!opts.prompt_timeline.empty() && parse_prompts(opts.prompt_timeline).size() != 1) {
            throw engine::ValidationError("Editing uses one static prompt; multi-segment timelines require Avatar",
                                          "prompt-timeline");
          }
        }
        const int sink = opts.sink_frames > 0 ? opts.sink_frames : cfg->default_sink_frames;
        const int max_f = opts.kv_cache_frames > 0 ? opts.kv_cache_frames : cfg->default_kv_cache_frames;
        if (sink < 1 || max_f <= sink || (sink - 1) % cfg->chunk_frames != 0 ||
            (max_f - sink) % cfg->chunk_frames != 0) {
          throw engine::ValidationError("sink-frames / kv-cache-frames must satisfy 1 <= sink < kv and align to chunk",
                                        "kv-cache-frames");
        }
      }
    }
  }
}

std::vector<fs::path> collect_vidu_roots(const Options& opts) {
  std::vector<fs::path> roots;
  std::error_code ec;
  auto add_unique = [&](const fs::path& dir) {
    if (dir.empty() || !fs::is_directory(dir, ec)) return;
    for (const fs::path& existing : roots) {
      std::error_code eq_ec;
      if (fs::equivalent(existing, dir, eq_ec) && !eq_ec) return;
    }
    roots.push_back(dir);
  };

  if (!opts.checkpoint.empty()) {
    fs::path cur = fs::is_directory(opts.checkpoint, ec) ? opts.checkpoint : opts.checkpoint.parent_path();
    for (int up = 0; up <= 4 && !cur.empty(); ++up) {
      add_unique(cur);
      const fs::path parent = cur.parent_path();
      if (parent == cur) break;
      cur = parent;
    }
  }
  const auto model_roots = parse::model_search_roots(opts.has_explicit_models ? opts.models : fs::path{});
  for (const parse::ModelRoot& rt : model_roots) {
    add_unique(rt.dir / "vidu-s3");
    add_unique(rt.dir / "vidu_s3");
  }
  return roots;
}

fs::path find_first_existing(const std::vector<fs::path>& roots, std::initializer_list<const char*> rels,
                             bool require_file) {
  std::error_code ec;
  for (const fs::path& r : roots) {
    for (const char* rel : rels) {
      const fs::path cand = r / rel;
      if (require_file) {
        if (fs::is_regular_file(cand, ec) && !ec) return cand;
      } else {
        if (fs::exists(cand, ec) && !ec) return cand;
      }
    }
  }
  return {};
}

fs::path find_in_model_roots(std::span<const parse::ModelRoot> model_roots, std::string_view subdir,
                             std::string_view name) {
  std::error_code ec;
  for (const parse::ModelRoot& rt : model_roots) {
    const fs::path cand = rt.dir / subdir / name;
    if (fs::exists(cand, ec) && !ec) return cand;
  }
  return {};
}

}  // namespace

std::span<const engine::OptionDef> option_defs() noexcept {
  using K = engine::OptionKind;
  using H = engine::HttpPolicy;
  using R = engine::OptionRole;
  static constexpr engine::OptionDef k_defs[] = {
      {"refiner", K::model_asset, H::deny, R::none, "vidu-s3"},
      {"no-refiner", K::flag, H::allow},
      {"video-vae", K::model_asset, H::deny, R::none, "vae"},
      {"lightvae", K::model_asset, H::deny, R::none, "vae"},
      {"audio-vae", K::model_asset, H::deny, R::none, "vae"},
      {"wav2vec", K::model_asset, H::deny, R::none, "audio_encoders"},
      {"resolution", K::text, H::allow},
      {"sink-frames", K::integer, H::allow},
      {"kv-cache-frames", K::integer, H::allow},
      {"i0-renoise-t", K::number, H::allow},
      {"prompt-timeline", K::text, H::allow, R::prompt_source, nullptr, false, true},
      {"ref-timeline", K::text, H::allow, R::none, nullptr, false, true},
      {"attn", K::text, H::deny},
  };
  return k_defs;
}

int resolution_preset_side(std::string_view preset) {
  return named("resolution", preset, k_resolution_presets, ascii_lower(preset));
}

Options parse(const engine::Options& common) {
  Options opts;
  static_cast<engine::Options&>(opts) = common;
  apply_t5_quant(opts, common.text_quant);
  for (const std::string& ex : common.extra) apply_vidu_extra(opts, ex);
  validate_common_and_parsed(opts);
  return opts;
}

Options parse(std::span<const std::string_view> pairs) { return parse(engine::parse(pairs)); }

void validate(const engine::Options& common) { (void)parse(common); }

void resolve_assets(Options& opts, const BackboneConfig& cfg) {
  const auto model_roots = parse::model_search_roots(opts.has_explicit_models ? opts.models : fs::path{});
  const std::vector<fs::path> vidu_roots = collect_vidu_roots(opts);

  if (!opts.text_encoder.empty()) {
    opts.text_encoder = parse::resolve_model(opts.text_encoder, "text_encoders", model_roots, "text-encoder");
  } else {
    opts.text_encoder = find_first_existing(
        vidu_roots, {"t5gemma-9b-9b-prefixlm-it", "local/text_encoder", "text_encoder"}, false);
    if (opts.text_encoder.empty()) {
      opts.text_encoder = find_in_model_roots(model_roots, "text_encoders", "t5gemma-9b-9b-prefixlm-it");
    }
  }
  if (!opts.tokenizer.empty()) {
    opts.tokenizer = parse::resolve_model(opts.tokenizer, "text_encoders", model_roots, "tokenizer");
  }

  if (!opts.video_vae.empty()) {
    opts.video_vae = parse::resolve_model(opts.video_vae, "vae", model_roots, "video-vae");
    reject_pth_vae("video-vae", opts.video_vae);
  } else {
    opts.video_vae = find_first_existing(
        vidu_roots, {"wan22_vae/Wan2.2_VAE.safetensors", "local/video_vae/Wan2.2_VAE.safetensors"}, true);
    if (opts.video_vae.empty()) {
      static constexpr std::string_view k_names[] = {"Wan2.2_VAE.safetensors"};
      opts.video_vae = parse::find_first_file(model_roots, "vae", k_names);
    }
    if (opts.video_vae.empty()) {
      const fs::path pth =
          find_first_existing(vidu_roots, {"wan22_vae/Wan2.2_VAE.pth", "local/video_vae/Wan2.2_VAE.pth"}, true);
      if (!pth.empty()) reject_pth_vae("video-vae", pth);
    }
  }

  if (!opts.lightvae.empty()) {
    opts.lightvae = parse::resolve_model(opts.lightvae, "vae", model_roots, "lightvae");
  } else {
    opts.lightvae = find_first_existing(vidu_roots, {"lightvae/decoder.safetensors"}, true);
    if (opts.lightvae.empty()) {
      static constexpr std::string_view k_names[] = {"lightvae/decoder.safetensors", "lightvae_decoder.safetensors"};
      opts.lightvae = parse::find_first_file(model_roots, "vae", k_names);
    }
  }

  if (!opts.disable_refiner) {
    if (!opts.refiner.empty()) {
      opts.refiner = parse::resolve_model(opts.refiner, "vidu-s3", model_roots, "refiner");
    } else {
      const char* task_dir = cfg.is_avatar() ? "refiner/avatar/quantized" : "refiner/editing/quantized";
      const char* task_alt = cfg.is_avatar() ? "refiner/avatar" : "refiner/editing";
      opts.refiner = find_first_existing(vidu_roots, {task_dir, task_alt}, false);
    }
  }

  if (cfg.is_avatar()) {
    if (!opts.audio_vae.empty()) {
      opts.audio_vae = parse::resolve_model(opts.audio_vae, "vae", model_roots, "audio-vae");
    } else {
      opts.audio_vae = find_first_existing(vidu_roots, {"audio_vae", "local/audio_vae"}, false);
    }
    if (!opts.wav2vec.empty()) {
      opts.wav2vec = parse::resolve_model(opts.wav2vec, "audio_encoders", model_roots, "wav2vec");
    } else {
      opts.wav2vec = find_first_existing(vidu_roots, {"wav2vec2-base-960h", "local/wav2vec", "wav2vec"}, false);
      if (opts.wav2vec.empty()) {
        opts.wav2vec = find_in_model_roots(model_roots, "audio_encoders", "wav2vec2-base-960h");
      }
    }
  }
}

}  // namespace h3::vidu_s3
