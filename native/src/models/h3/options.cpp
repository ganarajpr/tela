#include "models/h3/options.h"

#include "core/parse.h"
#include "core/safetensors.h"
#include "engine/inpaint.h"
#include "models/h3/dit.h"

#include <algorithm>
#include <cmath>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace h3::model {
namespace {

using parse::ascii_lower;
using parse::fail;
using parse::named;
using parse::number;
using parse::positive;
using parse::set_opt_path;
using parse::set_path;
using parse::split;
using parse::split_pair;
using parse::toggle;
using parse::trim;

float parse_drop(std::string_view key, std::string_view value, std::string_view text) {
  const float drop = number<float>(key, value, text);
  if (!(drop > 0.f && drop < 1.f)) fail(key, value, "drop must be in (0, 1)");
  return drop;
}

int checked_context_frames(std::string_view key, std::string_view value, int frames) {
  if (!is_context_frame_count(frames))
    fail(key, value, "context frames must be 5, 22, 39, 56, ... (17k + 5), got " + std::to_string(frames));
  return frames;
}

void apply_context_video(Options& options, std::string_view key, std::string_view value) {
  const std::string low = ascii_lower(trim(value));
  if (low == "off" || low == "none") {
    options.context_video.clear(), options.context_video_frames = 0;
    return;
  }
  const parse::PathFrames split = parse::split_path_frames(trim(value));
  if (split.path.empty()) fail(key, value, "is empty");
  options.context_video = split.path;
  options.context_video_frames =
      checked_context_frames(key, value, split.has_frames ? split.frames : k_context_default_frames);
}

void apply_context_audio(Options& options, std::string_view key, std::string_view value) {
  const std::string low = ascii_lower(trim(value));
  options.context_audio.clear(), options.context_audio_frames = 0;
  if (low == "off" || low == "none") {
    options.context_audio_mode = ContextAudioMode::off;
    return;
  }
  const parse::PathFrames split = parse::split_path_frames(trim(value));
  if (split.path.empty()) fail(key, value, "is empty");
  if (split.has_frames) options.context_audio_frames = split.frames;
  if (ascii_lower(split.path) == "auto") options.context_audio_mode = ContextAudioMode::auto_;
  else options.context_audio_mode = ContextAudioMode::file, options.context_audio = split.path;
  if (split.has_frames && split.frames <= 0) fail(key, value, "frame count must be positive");
}

struct ParseState {
  bool has_loras = false;
  bool has_knots = false;
  bool has_refmods = false;
  std::size_t extra_seen = 0;
  std::size_t auto_preset_extra_count = 0;
};

int parse_nonneg_int(std::string_view key, std::string_view value) {
  const std::string low = ascii_lower(value);
  if (low == "auto" || low == "off") return 0;
  const int n = number<int>(key, value, value);
  if (n < 0) fail(key, value, "must be 0 or more");
  return n;
}

std::vector<float> parse_knots(std::string_view key, std::string_view value) {
  std::vector<float> out;
  for (const std::string_view piece : split(value, ',')) out.push_back(number<float>(key, value, piece));
  if (out.size() < 2) fail(key, value, "needs at least 2 values");
  if (out.front() > 1.f || out.back() < 0.f) fail(key, value, "every knot must be in [0, 1]");
  for (std::size_t i = 1; i < out.size(); ++i)
    if (!(out[i] < out[i - 1])) fail(key, value, "knots must strictly decrease");
  return out;
}

void apply_sampler(Options& options, std::string_view key, std::string_view value, const ParseState& state) {
  const std::string low = ascii_lower(value);
  const Sampler val = named(key, value, sampler_names, low);
  if (val != options.pack.sampler && !state.has_knots) options.pack.knots.clear();
  options.pack.sampler = val;
  options.sampler_name = low;
  options.has_explicit_sampler = true;
}

void apply_text_quant(Options& options, std::string_view raw_value, std::string_view type) {
  struct TextQuantSpec {
    std::string_view name;
    text_encoder::WeightPrecision precision;
    std::string_view default_file;
    bool is_explicit;
  };
  static constexpr TextQuantSpec k_specs[] = {
      {"auto", text_encoder::WeightPrecision::int8, k_text_int8_file, false},
      {"int8", text_encoder::WeightPrecision::int8, k_text_int8_file, true},
      {"int4", text_encoder::WeightPrecision::int4, k_text_int8_file, true},
      {"w4a8", text_encoder::WeightPrecision::w4a8, k_text_w4a8_file, true},
      {"nvfp4", text_encoder::WeightPrecision::nvfp4, k_text_nvfp4_file, true},
      {"nvfp4a8", text_encoder::WeightPrecision::nvfp4a8, k_text_nvfp4_file, true},
      {"bf16", text_encoder::WeightPrecision::bf16, k_text_bf16_file, true},
  };
  for (const TextQuantSpec& sp : k_specs) {
    if (type != sp.name) continue;
    options.has_explicit_text_precision = sp.is_explicit;
    options.text_precision = sp.precision;
    if (!options.has_explicit_text_encoder) options.text_encoder = sp.default_file;
    return;
  }
  fail("quant", raw_value, "text must be one of auto int8 int4 w4a8 nvfp4 nvfp4a8 bf16");
}

void apply_h3_quant(Options& options, std::string_view value) {
  const std::size_t eq = value.find('=');
  if (eq == std::string_view::npos || eq == 0 || eq + 1 == value.size() || value.find('=', eq + 1) != std::string_view::npos)
    fail("quant", value, "wanted <part>=<type> (parts: dit, attn, attn-dense, attn-sparse, vae-video-enc, vae-video-dec, text)");
  const std::string part = ascii_lower(value.substr(0, eq)), type = ascii_lower(value.substr(eq + 1));

  if (part == "vae-video-enc") {
    static constexpr std::pair<std::string_view, bool> k_enc[] = {{"int8", true}, {"fp16", false}};
    options.is_vae_encode_int8 = named("quant", value, k_enc, type);
  } else if (part == "vae-video-dec") {
    static constexpr std::pair<std::string_view, vae::DecodePrecision> k_dec[] = {
        {"int8", vae::DecodePrecision::int8},
        {"int8:bf16", vae::DecodePrecision::int8_bf16},
        {"int4", vae::DecodePrecision::int4},
    };
    options.vae_decode_precision = named("quant", value, k_dec, type);
    if (!options.has_explicit_video_vae_decode) options.video_vae_decode = k_vae_int8_file;
  } else if (part == "text") {
    apply_text_quant(options, value, type);
  } else {
    fail("quant", value, "unknown part '" + part + "' (must be one of dit attn attn-dense attn-sparse vae-video-enc vae-video-dec text)");
  }
}

void apply_ref_tokens(Options& options, std::string_view key, std::string_view value) {
  if (value.empty()) fail(key, value, "wanted full, codec[:drop], or pcrg[:drop[:sigma]]");
  const std::vector<std::string_view> parts = split(value, ':');
  const std::string mode = ascii_lower(parts[0]);
  auto& co = options.codec_opsd;
  if (mode == "full" || mode == "off") {
    if (parts.size() > 1) fail(key, value, "full takes no parameters");
    co.mode = engine::RefTokensMode::full, co.is_enabled = false, co.video_drop.reset();
  } else if (mode == "codec") {
    if (parts.size() > 2) fail(key, value, "wanted codec[:drop|threshold]");
    co.mode = engine::RefTokensMode::codec, co.is_enabled = true;
    if (parts.size() == 1 || parts[1].empty()) co.video_drop = 0.70f;
    else if (ascii_lower(parts[1]) == "threshold") co.video_drop.reset();
    else co.video_drop = parse_drop(key, value, parts[1]);
  } else if (mode == "pcrg") {
    if (parts.size() > 3) fail(key, value, "wanted pcrg[:drop[:sigma]]");
    co.mode = engine::RefTokensMode::pcrg, co.is_enabled = true, co.video_drop = 0.70f, co.pcrg_sigma = 0.40f;
    if (parts.size() >= 2 && !parts[1].empty()) co.video_drop = parse_drop(key, value, parts[1]);
    if (parts.size() == 3 && !parts[2].empty()) {
      const float sigma = number<float>(key, value, parts[2]);
      if (!(sigma >= 0.f && sigma <= 1.f)) fail(key, value, "sigma must be in [0, 1]");
      co.pcrg_sigma = sigma;
    }
  } else {
    fail(key, value, "wanted full, codec[:drop], or pcrg[:drop[:sigma]]");
  }
}

int parse_carry_frames(std::string_view key, std::string_view value, std::string_view part, bool allow_full) {
  const std::string low = ascii_lower(part);
  if (low == "auto" || (allow_full && low == "full")) return 0;
  const int carry = number<int>(key, value, part);
  if (carry < 5) fail(key, value, "carry_frames must be >= 5");
  return carry;
}

void apply_window_blend(Options& options, std::string_view key, std::string_view value) {
  if (value.empty()) fail(key, value, "wanted auto, average, pin[:carry_frames], or warmup[:steps[:carry_frames]]");
  const std::vector<std::string_view> parts = split(value, ':');
  const std::string mode = ascii_lower(parts[0]);
  engine::WindowBlend wb{};
  if (mode == "auto" || mode == "average") {
    if (parts.size() > 1) fail(key, value, mode + " takes no parameters");
    wb.mode = mode == "auto" ? engine::WindowBlendMode::auto_ : engine::WindowBlendMode::average;
  } else if (mode == "pin") {
    if (parts.size() > 2) fail(key, value, "wanted pin[:carry_frames]");
    wb.mode = engine::WindowBlendMode::pin;
    if (parts.size() == 2 && !parts[1].empty()) wb.carry_frames = parse_carry_frames(key, value, parts[1], true);
  } else if (mode == "warmup") {
    if (parts.size() > 3) fail(key, value, "wanted warmup[:steps[:carry_frames]]");
    wb.mode = engine::WindowBlendMode::warmup;
    if (parts.size() >= 2 && !parts[1].empty() && ascii_lower(parts[1]) != "auto") {
      const int st = number<int>(key, value, parts[1]);
      if (st == 0) fail(key, value, "use --window-blend average for 0 sequential steps");
      if (st < 0) fail(key, value, "steps must be >= 1");
      wb.seq_steps = st;
    }
    if (parts.size() == 3 && !parts[2].empty()) wb.carry_frames = parse_carry_frames(key, value, parts[2], false);
  } else {
    fail(key, value, "wanted auto, average, pin[:carry_frames], or warmup[:steps[:carry_frames]]");
  }
  options.window_blend = wb;
}

void apply_ref_lora(Options& options, std::string_view key, std::string_view value) {
  if (value == "none" || value == "off") {
    options.codec_opsd.lora.clear();
    options.codec_opsd.lora_audio_rows = false;
    return;
  }
  const std::size_t sep = value.find_last_of("/\\");
  const std::size_t base_start = (sep == std::string_view::npos) ? 0 : sep + 1;
  const std::vector<std::string_view> tail = split(value.substr(base_start), ':');
  const std::string mode = tail.size() == 3 ? ascii_lower(tail[2]) : std::string{};
  if (tail[0].empty() || (mode != "ref" && mode != "audio"))
    fail(key, value, "wanted file[:strength[:fold|branch|ref|audio]]");
  options.codec_opsd.lora_audio_rows = mode == "audio";
  options.codec_opsd.lora = std::filesystem::path(value.substr(0, base_start + tail[0].size()));
  options.codec_opsd.lora_strength = !tail[1].empty() ? number<float>(key, value, tail[1]) : 1.f;
}

void apply_refmod(Options& options, std::string_view value, ParseState& state) {
  const std::string low = ascii_lower(value);
  if (low == "none" || low == "off") {
    options.refmods.clear();
    state.has_refmods = true;
    return;
  }
  const refmod::Spec spec = refmod::parse_spec(value);
  if (!state.has_refmods) options.refmods.clear();
  state.has_refmods = true;
  options.refmods.push_back(spec);
}

void apply_pih3_f1_audio(Options& options, std::string_view key, std::string_view value) {
  const std::string low = ascii_lower(trim(value));
  options.pih3_f1_audio_donor.clear();
  if (low.empty()) fail(key, value, "wanted off, on, or a diffusion model file");
  if (low == "off" || low == "0" || low == "false" || low == "none") {
    options.is_pih3_f1_audio = false;
    return;
  }
  options.is_pih3_f1_audio = true;
  if (low == "on" || low == "1" || low == "true" || low == "base") return;
  set_path(options.pih3_f1_audio_donor, key, trim(value));
}

void apply_spectral(Options& options, std::string_view key, std::string_view value) {
  const std::string_view spec = trim(value);
  const std::size_t colon = spec.find(':');
  const std::string head = ascii_lower(spec.substr(0, colon));
  const std::string_view rest = colon == std::string_view::npos ? std::string_view{} : spec.substr(colon + 1);
  spectral::Config next;
  if (head == "on") {
    next.mode = spectral::Mode::online;
    if (colon != std::string_view::npos && trim(rest).empty()) fail(key, value, "wanted on[:<delta>[:<min_scale>]]");
    const std::vector<std::string_view> parts =
        colon == std::string_view::npos ? std::vector<std::string_view>{} : split(rest, ':');
    if (parts.size() > 2) fail(key, value, "wanted on[:<delta>[:<min_scale>]]");
    if (!parts.empty()) next.delta = number<float>(key, value, parts[0]);
    if (parts.size() > 1) next.min_scale = number<float>(key, value, parts[1]);
    if (!(next.delta > 0.f && next.delta < 1.f)) fail(key, value, "delta must be in (0, 1)");
    if (!(next.min_scale == 0.f || (next.min_scale > 0.f && next.min_scale <= 1.f)))
      fail(key, value, "min_scale must be 0 (auto) or in (0, 1]");
  } else if (head == "fixed") {
    next.mode = spectral::Mode::fixed;
    next.schedule_spec = std::string(trim(rest));
    if (next.schedule_spec.empty()) fail(key, value, "wanted fixed:<schedule>");
  } else if (head != "off" || colon != std::string_view::npos) {
    fail(key, value, "wanted off, on[:<delta>[:<min_scale>]] or fixed:<schedule>");
  }
  options.spectral = std::move(next);
}

void set_text_attn_boost(Options& options, std::string_view key, std::string_view value) {
  const std::string_view spec = trim(value);
  if (ascii_lower(spec) == "off" || ascii_lower(spec) == "none") {
    options.text_attn_boost = {};
    return;
  }
  const char* wanted = "wanted off or <blocks>:<k_scale>[:<v_scale>[:<sigma_min>]] (e.g. 0-20:1.25:1.0:0.85)";
  const std::vector<std::string_view> parts = split(spec, ':');
  if (parts.size() < 2 || parts.size() > 4) fail(key, value, wanted);
  TextAttnBoost next;
  for (const std::string_view raw : split(parts[0], ',')) {
    const std::string_view part = trim(raw);
    if (part.empty()) continue;
    const std::size_t dash = part.find('-');
    const int lo = number<int>(key, value, dash == std::string_view::npos ? part : trim(part.substr(0, dash)));
    const int hi = dash == std::string_view::npos ? lo : number<int>(key, value, trim(part.substr(dash + 1)));
    if (lo < 0 || hi < lo || hi >= k_text_boost_blocks) fail(key, value, "blocks must name blocks within 0-49");
    for (int b = lo; b <= hi; ++b) next.blocks |= std::uint64_t(1) << b;
  }
  if (next.blocks == 0) fail(key, value, "blocks must name blocks within 0-49");
  next.k_scale = number<float>(key, value, trim(parts[1]));
  if (parts.size() > 2) next.v_scale = number<float>(key, value, trim(parts[2]));
  if (parts.size() > 3) next.sigma_min = number<double>(key, value, trim(parts[3]));
  if (!(next.k_scale >= 0.2f && next.k_scale <= 3.0f)) fail(key, value, "k_scale must be in [0.2, 3.0]");
  if (!(next.v_scale >= 0.2f && next.v_scale <= 3.0f)) fail(key, value, "v_scale must be in [0.2, 3.0]");
  if (!(next.sigma_min >= 0.0 && next.sigma_min <= 1.0)) fail(key, value, "sigma_min must be in [0.0, 1.0]");
  options.text_attn_boost = next;
}

void set_dwd_adapter_rows(Options& options, std::string_view key, std::string_view value) {
  const std::string low = ascii_lower(trim(value));
  const auto reset = [&] { options.dwd_rows_first = 0; options.dwd_rows_last = block_count - 1; };
  if (low == "all") {
    options.is_dwd_rows_video = false;
    reset();
  } else if (low == "video") {
    options.is_dwd_rows_video = true;
    reset();
  } else if (low.rfind("video:", 0) == 0) {
    const std::string range = low.substr(6);
    const auto number = [&](const std::string& t) {
      if (t.empty() || t.size() > 3 || t.find_first_not_of("0123456789") != std::string::npos)
        fail(key, value, "video:<a-b> wants a block range such as video:12-24");
      return std::stoi(t);
    };
    const std::size_t dash = range.find('-');
    const int first = number(dash == std::string::npos ? range : range.substr(0, dash));
    const int last = dash == std::string::npos ? first : number(range.substr(dash + 1));
    if (first > last || last >= block_count)
      fail(key, value, "video:<a-b> must satisfy 0 <= a <= b <= " + std::to_string(block_count - 1));
    options.is_dwd_rows_video = true;
    options.dwd_rows_first = first;
    options.dwd_rows_last = last;
  } else fail(key, value, "wanted all, video or video:<a-b>");
}

void set_dwd_rgb_fold(Options& options, std::string_view key, std::string_view value) {
  const std::string low = ascii_lower(trim(value));
  if (low == "off" || low == "none") {
    options.dwd_rgb_fold = {};
    return;
  }
  const std::vector<std::string_view> parts = split(low, ',');
  if (parts.size() != 3) fail(key, value, "wanted off or <contrast>,<lift>,<sat>");
  DwdRgbFold fold{.contrast = number<float>(key, value, trim(parts[0])),
                  .lift = number<float>(key, value, trim(parts[1])),
                  .sat = number<float>(key, value, trim(parts[2]))};
  if (!(fold.contrast >= k_dwd_fold_contrast_min && fold.contrast <= k_dwd_fold_contrast_max))
    fail(key, value, "contrast must be in [0.2, 2.0]");
  if (!(fold.lift >= k_dwd_fold_lift_min && fold.lift <= k_dwd_fold_lift_max))
    fail(key, value, "lift must be in [-0.5, 0.5]");
  if (!(fold.sat >= k_dwd_fold_sat_min && fold.sat <= k_dwd_fold_sat_max))
    fail(key, value, "sat must be in [0.0, 2.0]");
  options.dwd_rgb_fold = fold;
}

bool apply_h3_only_option(Options& options, std::string_view key, std::string_view value, ParseState& state) {
  if (key == "video-vae") {
    set_path(options.video_vae, key, value);
    options.has_explicit_video_vae = true;
  } else if (key == "video-vae-decode") {
    set_path(options.video_vae_decode, key, value);
    options.has_explicit_video_vae_decode = true;
    if (options.vae_decode_precision == vae::DecodePrecision::int4)
      options.vae_decode_precision = vae::DecodePrecision::int8;
  } else if (key == "image-vae") {
    const std::string low = ascii_lower(value);
    if (low == "off" || low == "none" || low == "0" || low == "false") options.image_vae.clear();
    else if (low.empty() || low == "auto") options.image_vae = "auto";
    else set_path(options.image_vae, key, value);
    options.has_explicit_image_vae = true;
  } else if (key == "audio-vae") {
    set_path(options.audio_vae, key, value);
  } else if (key == "refmod") {
    apply_refmod(options, value, state);
  } else if (key == "dwd-adapter") {
    set_opt_path(options.dwd_adapter, key, value);
  } else if (key == "pih3-f1-audio") {
    apply_pih3_f1_audio(options, key, value);
  } else if (key == "pih3-split-b46-lora") {
    set_opt_path(options.pih3_split_b46_lora, key, value);
  } else if (key == "save-x0-tail") {
    set_opt_path(options.save_x0_tail, key, value);
  } else if (key == "context-x0") {
    set_opt_path(options.context_x0, key, value);
  } else if (key == "tone-anchor") {
    set_opt_path(options.tone_anchor, key, value);
  } else if (key == "spectral") {
    apply_spectral(options, key, value);
  } else if (key == "pih3-video-mlp") {
    options.is_pih3_video_mlp = toggle(key, ascii_lower(trim(value)));
  } else if (key == "dwd-adapter-rows") {
    set_dwd_adapter_rows(options, key, value);
  } else if (key == "text-attn-boost") {
    set_text_attn_boost(options, key, value);
  } else if (key == "dwd-rgb-fold") {
    set_dwd_rgb_fold(options, key, value);
  } else if (key == "window-frames") {
    options.window_frames = parse_nonneg_int(key, value);
  } else if (key == "window-overlap") {
    options.window_overlap = parse_nonneg_int(key, value);
  } else if (key == "window-rope") {
    const std::string mode = ascii_lower(value);
    if (mode == "local" || mode == "global") options.is_window_rope_global = (mode == "global");
    else fail(key, value, "wanted local or global");
  } else if (key == "window-blend") {
    apply_window_blend(options, key, value);
  } else if (key == "audio") {
    static constexpr std::pair<std::string_view, engine::AudioMode> k_audio[] = {
        {"forced", engine::AudioMode::forced},
        {"generate", engine::AudioMode::generate},
        {"none", engine::AudioMode::none},
    };
    options.pack.audio_mode = named(key, value, k_audio, ascii_lower(value));
    options.has_explicit_audio_mode = true;
  } else if (key == "knots") {
    options.pack.knots = parse_knots(key, value);
    options.steps = 0, state.has_knots = true;
    if (state.extra_seen >= state.auto_preset_extra_count) options.has_explicit_knots = true;
  } else if (key == "shift") {
    const std::vector<std::string_view> parts = split(value, '/');
    if (parts.size() != 2) fail(key, value, "wanted video/audio");
    const float sv = positive(key, value, parts[0]), sa = positive(key, value, parts[1]);
    if ((sv != options.pack.shift_video || sa != options.pack.shift_audio) && !state.has_knots)
      options.pack.knots.clear();
    options.pack.shift_video = sv, options.pack.shift_audio = sa;
  } else if (key == "guide-megapixels") {
    options.pack.guide_megapixels = positive<double>(key, value, value);
    options.pack.has_explicit_guide_megapixels = true;
  } else if (key == "sheet-megapixels") {
    options.pack.sheet_megapixels = positive<double>(key, value, value);
  } else if (key == "ref-tokens") {
    apply_ref_tokens(options, key, value);
  } else if (key == "ref-mask") {
    set_opt_path(options.codec_opsd.ref_mask, key, value);
  } else if (key == "first-frame") {
    set_opt_path(options.first_frame, key, value);
  } else if (key == "last-frame") {
    set_opt_path(options.last_frame, key, value);
  } else if (key == "context-video") {
    apply_context_video(options, key, value);
  } else if (key == "context-video-frames") {
    options.context_video_frames = checked_context_frames(key, value, number<int>(key, value, value));
  } else if (key == "context-audio") {
    apply_context_audio(options, key, value);
  } else if (key == "ref-vlm-drop") {
    options.codec_opsd.is_vlm_drop = toggle(key, value);
  } else if (key == "remake") {
    options.pack.is_remake = toggle(key, value);
  } else if (key == "pins") {
    options.pack.pins.clear();
    std::string low = ascii_lower(trim(value));
    if (!low.empty() && low != "none" && low != "off") {
      std::replace(low.begin(), low.end(), ',', ' ');
      for (const std::string_view tok : split(low, ' ')) {
        const std::string_view t = trim(tok);
        if (t.empty()) continue;
        if (t == "none" || t == "off" || t == "-" || t == "x") {
          options.pack.pins.push_back(-1);
          continue;
        }
        const int p = number<int>(key, value, t);
        if (p < 0) fail(key, value, "pin frame indices must be 0 or more, or none to leave that reference unpinned");
        options.pack.pins.push_back(p);
      }
    }
  } else if (key == "keyframe-until") {
    const float ku = number<float>(key, value, value);
    if (!(ku >= 0.f && ku <= 1.f)) fail(key, value, "must be in [0, 1]");
    options.pack.keyframe_until = ku;
  } else if (key == "canvas") {
    set_opt_path(options.canvas, key, value);
  } else if (key == "init-latent") {
    set_opt_path(options.init_latent, key, value);
  } else if (key == "skip-decode") {
    options.is_skip_decode = toggle(key, value);
  } else if (key == "mask") {
    options.mask = engine::inpaint::parse_mask_spec(key, value);
  } else if (key == "denoise") {
    const float d = number<float>(key, value, value);
    if (!(d > 0.f && d <= 1.f)) fail(key, value, "must be in (0, 1]");
    options.pack.denoise = d;
  } else if (key == "diff-diffusion") {
    static constexpr std::pair<std::string_view, engine::DiffDiffusion> k_diff[] = {
        {"auto", engine::DiffDiffusion::auto_}, {"on", engine::DiffDiffusion::on}, {"1", engine::DiffDiffusion::on},
        {"true", engine::DiffDiffusion::on}, {"off", engine::DiffDiffusion::off}, {"0", engine::DiffDiffusion::off},
        {"false", engine::DiffDiffusion::off},
    };
    options.pack.diff_diffusion = named(key, value, k_diff, ascii_lower(value));
  } else if (key == "facefix") {
    options.pack.is_facefix = toggle(key, value);
  } else if (plan::set(options.attention, key, value, block_count)) {
    return true;
  } else {
    return false;
  }
  return true;
}

void apply_h3_extra(Options& opts, std::string_view raw, ParseState& state) {
  const auto [norm, value, _] = split_pair(raw);
  if (norm == "lora") { apply_ref_lora(opts, norm, value); return; }
  if (norm == "quant") { apply_h3_quant(opts, value); return; }
  if (!apply_h3_only_option(opts, norm, value, state)) throw engine::ValidationError("unknown option '" + norm + "'", norm);
}

void apply_h3_pair(Options& options, std::string_view pair, ParseState& state) {
  const auto [norm, value, _] = split_pair(pair);

  if (norm == "reset") {
    if (value.empty() || value == "on" || value == "1" || value == "true") {
      const std::size_t keep_auto = state.auto_preset_extra_count;
      options = Options{};
      state = {};
      state.auto_preset_extra_count = keep_auto;
    } else {
      fail(norm, value, "on");
    }
    return;
  }
  if (norm == "preset") {
    const bool saved_has_knots = state.has_knots;
    for (const auto& [line, p] : engine::read_preset_lines(value)) {
      try {
        apply_h3_pair(options, p, state);
      } catch (const std::runtime_error& error) {
        throw std::runtime_error(std::string(value) + ":" + std::to_string(line) + ": " + error.what());
      }
    }
    state.has_knots = saved_has_knots;
    return;
  }
  if (apply_h3_only_option(options, norm, value, state)) {
    ++state.extra_seen;
    return;
  }

  const std::filesystem::path prev_ckpt = options.checkpoint;
  const std::size_t extra_before = options.extra.size();
  if (engine::apply_option(options, norm, value, state.has_loras)) {
    for (std::size_t i = extra_before; i < options.extra.size(); ++i) apply_h3_extra(options, options.extra[i], state);
    const std::size_t added_extra = options.extra.size() - extra_before;
    const bool pushed_extra = added_extra > 0;
    state.extra_seen += added_extra;
    options.extra.resize(extra_before);
    if (norm == "checkpoint" && !prev_ckpt.empty() && options.checkpoint != prev_ckpt && !state.has_knots) {
      options.pack.knots.clear();
      if (options.steps == 0) options.has_explicit_knots = false;
    }
    else if (norm == "quant" && !pushed_extra && ascii_lower(value).starts_with("text="))
      apply_text_quant(options, value, options.text_quant);
    else if (norm == "sampler")
      apply_sampler(options, norm, options.sampler_name, state);
    else if (norm == "steps") {
      options.pack.knots.clear();
      state.has_knots = false;
      options.has_explicit_knots = true;
    } else if (norm == "megapixels") {
      options.pack.megapixels = options.megapixels;
    }
    return;
  }
  throw engine::ValidationError("unknown option '" + norm + "'", norm);
}

}


std::span<const engine::OptionDef> option_defs() noexcept {
  using K = engine::OptionKind;
  using H = engine::HttpPolicy;
  using R = engine::OptionRole;
  static constexpr engine::OptionDef k_defs[] = {
      {"video-vae", K::model_asset, H::deny, R::none, "vae"},
      {"video-vae-decode", K::model_asset, H::deny, R::none, "vae"},
      {"image-vae", K::model_asset, H::deny, R::none, "vae"},
      {"audio-vae", K::model_asset, H::deny, R::none, "vae"},
      {"refmod", K::model_asset, H::bare_model_id, R::none, "refmods", true},
      {"dwd-adapter", K::model_asset, H::deny, R::none, "diffusion_models"},
      {"pih3-f1-audio", K::text, H::bare_model_id},
      {"pih3-split-b46-lora", K::model_asset, H::bare_model_id, R::none, "loras"},
      {"save-x0-tail", K::host_path, H::deny},
      {"context-x0", K::host_path, H::deny},
      {"tone-anchor", K::host_path, H::deny},
      {"spectral", K::text, H::allow},
      {"pih3-video-mlp", K::text, H::allow},
      {"text-attn-boost", K::text, H::allow},
      {"dwd-adapter-rows", K::text, H::allow},
      {"dwd-rgb-fold", K::text, H::allow},
      {"window-frames", K::integer, H::allow},
      {"window-overlap", K::integer, H::allow},
      {"window-rope", K::text, H::allow},
      {"window-blend", K::text, H::allow},
      {"audio", K::text, H::allow},
      {"knots", K::text, H::allow},
      {"shift", K::text, H::allow},
      {"guide-megapixels", K::number, H::allow},
      {"sheet-megapixels", K::number, H::allow},
      {"ref-tokens", K::text, H::allow},
      {"ref-mask", K::media_input, H::upload_only},
      {"first-frame", K::media_input, H::upload_only, R::first_frame},
      {"last-frame", K::media_input, H::upload_only, R::last_frame},
      {"context-video", K::media_input, H::upload_only, R::context_video},
      {"context-video-frames", K::integer, H::allow},
      {"context-audio", K::media_input, H::upload_only, R::context_audio},
      {"ref-vlm-drop", K::flag, H::allow},
      {"remake", K::flag, H::allow},
      {"pins", K::text, H::allow},
      {"keyframe-until", K::number, H::allow},
      {"canvas", K::media_input, H::upload_only, R::edit_canvas},
      {"init-latent", K::host_path, H::deny},
      {"skip-decode", K::flag, H::deny},
      {"mask", K::media_input, H::upload_only, R::edit_mask},
      {"denoise", K::number, H::allow},
      {"diff-diffusion", K::text, H::allow},
      {"facefix", K::flag, H::allow},
      {"spark", K::flag, H::allow},
      {"spark-warmup", K::number, H::allow},
      {"spark-min-rows", K::integer, H::allow},
      {"spark-topk", K::number, H::allow},
      {"spark-tau", K::number, H::allow},
      {"step-cache", K::text, H::allow},
      {"step-cache-thresh", K::number, H::allow},
      {"step-cache-alpha", K::number, H::allow},
      {"qkv-chunk", K::text, H::deny},
      {"reuse-schedule", K::text, H::allow},
      {"reuse", K::flag, H::allow},
      {"reuse-blocks", K::integer, H::allow},
      {"reuse-anchor", K::integer, H::allow},
      {"cuda-graph", K::text, H::deny},
      {"ref-cache", K::text, H::allow},
  };
  return k_defs;
}

std::filesystem::path find_default_checkpoint(std::span<const parse::ModelRoot> roots, bool prefer_nvfp4) {
  namespace fs = std::filesystem;
  std::vector<fs::path> int8, nvfp4, int4, others;
  std::set<std::string> seen;
  for (const parse::ModelRoot& rt : roots) {
    if (rt.dir.empty()) continue;
    const fs::path dir = rt.dir / "diffusion_models";
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) continue;
    std::vector<fs::path> entries;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
      std::error_code f_ec;
      if (fs::is_regular_file(entry.path(), f_ec)) entries.push_back(entry.path());
    }
    std::sort(entries.begin(), entries.end());
    for (const fs::path& p : entries) {
      const std::string fname = p.filename().string();
      const std::string name = ascii_lower(fname);
      if (!name.ends_with(".safetensors")) continue;
      if (name.find("minimax") == std::string::npos || name.find("h3") == std::string::npos) continue;
      if (!seen.insert(fname).second) continue;
      if (name.find("int8") != std::string::npos) {
        int8.push_back(p);
      } else if (name.find("nvfp4") != std::string::npos) {
        if (prefer_nvfp4) nvfp4.push_back(p);
      } else if (name.find("w4a4") != std::string::npos || name.find("int4") != std::string::npos) {
        int4.push_back(p);
      } else {
        others.push_back(p);
      }
    }
  }
  if (!int8.empty()) return int8.front();
  if (!nvfp4.empty()) return nvfp4.front();
  if (!int4.empty()) return int4.front();
  if (!others.empty()) return others.front();
  return {};
}

std::filesystem::path find_default_text_encoder(std::span<const parse::ModelRoot> roots, bool prefer_nvfp4) {
  static constexpr std::string_view k_blackwell_order[5] = {
      k_text_nvfp4_awq_file, k_text_nvfp4_file, k_text_w4a8_file, k_text_int8_file, k_text_bf16_file};
  static constexpr std::string_view k_fallback_order[5] = {
      k_text_w4a8_file, k_text_int8_file, k_text_nvfp4_awq_file, k_text_nvfp4_file, k_text_bf16_file};
  const auto order = prefer_nvfp4 ? std::span<const std::string_view>(k_blackwell_order)
                                  : std::span<const std::string_view>(k_fallback_order);
  const auto hit = parse::find_first_file(roots, "text_encoders", order);
  return hit.empty() ? std::filesystem::path(k_text_int8_file) : hit;
}

text_encoder::WeightPrecision resolve_text_precision(const Options& options, bool has_fp4) {
  if (options.has_explicit_text_precision) return options.text_precision;
  std::error_code ec;
  if (!options.text_encoder.empty() && std::filesystem::is_regular_file(options.text_encoder, ec) && !ec) {
    std::optional<Safetensors> st;
    try {
      st.emplace(options.text_encoder);
    } catch (const std::exception&) {
      return options.text_precision;
    }
    if (text_encoder::is_nvfp4_checkpoint(*st)) {
      return has_fp4 ? text_encoder::WeightPrecision::nvfp4a8 : text_encoder::WeightPrecision::nvfp4;
    }
    if (text_encoder::is_w4a8_checkpoint(*st)) return text_encoder::WeightPrecision::w4a8;
    return text_encoder::WeightPrecision::int8;
  }
  return options.text_precision;
}

std::filesystem::path find_default_image_vae(std::span<const parse::ModelRoot> roots) {
  static constexpr std::string_view k_order[2] = {k_ostris_image_vae_file, k_minimax_image_vae_file};
  return parse::find_first_file(roots, "vae", k_order);
}

void resolve_vae_paths(Options& opts, std::span<const parse::ModelRoot> roots, bool include_image_vae) {
  namespace fs = std::filesystem;
  opts.video_vae = parse::resolve_model(opts.video_vae, "vae", roots, "video_vae", false);
  opts.video_vae_decode = parse::resolve_model(opts.video_vae_decode, "vae", roots, "video_vae_decode", false);
  if (!opts.has_explicit_video_vae && !fs::exists(opts.video_vae) && fs::exists(opts.video_vae_decode))
    opts.video_vae = opts.video_vae_decode;
  if (include_image_vae) {
    if (opts.image_vae == "auto") opts.image_vae = find_default_image_vae(roots);
    else if (!opts.image_vae.empty()) opts.image_vae = parse::resolve_model(opts.image_vae, "vae", roots, "image_vae");
  }
  opts.audio_vae = parse::resolve_model(opts.audio_vae, "vae", roots, "audio_vae", false);
}

engine::CodecPaths make_codec_paths(const Options& o, bool refmod_only) {
  return {
      .text_encoder = refmod_only ? std::filesystem::path{} : o.text_encoder,
      .video_vae = o.video_vae,
      .video_vae_decode = o.video_vae_decode,
      .image_vae = refmod_only ? std::filesystem::path{} : o.image_vae,
      .audio_vae = o.audio_vae,
      .tokenizer = refmod_only ? std::filesystem::path{} : o.tokenizer,
      .models = o.models,
      .has_explicit_models = o.has_explicit_models,
      .is_vae_encode_int8 = o.is_vae_encode_int8,
      .vae_decode_precision = o.vae_decode_precision,
      .text_precision = o.text_precision,
      .vram_budget = o.vram_budget_bytes,
      .is_preload_codecs = o.is_preload_codecs,
      .spill_dir = o.spill_dir,
  };
}

void check_spectral(const Options& options) {
  if (!options.spectral.active()) return;
  const auto conflict = [](const char* flag) {
    throw engine::ValidationError(std::string("spectral: cannot be combined with --") + flag, flag);
  };
  if (options.window_frames > 0) conflict("window-frames");
  if (options.pack.is_remake) conflict("remake");
  if (options.pack.diff_diffusion == engine::DiffDiffusion::on) conflict("diff-diffusion");
  if (!options.canvas.empty()) conflict("canvas");
  if (!options.mask.empty()) conflict("mask");
  if (options.pack.is_facefix) conflict("facefix");
  if (!options.init_latent.empty()) conflict("init-latent");
  if (options.pack.keyframe_until > 0.f) conflict("keyframe-until");
  if (!supports_spectral_trace(options.pack.sampler))
    throw engine::ValidationError(
        "spectral: needs a supported single-stage sampler (lcm, euler, piflow, res_multistep or dpmpp_2m), got --sampler " +
            options.sampler_name,
        "sampler");
}

Options parse(const engine::Options& common) {
  Options opts;
  ParseState state;
  state.auto_preset_extra_count = common.auto_preset_extra_count;
  bool saved_has_knots = false;
  for (const engine::OptionEvent& ev : common.history) {
    if (ev.kind == engine::OptionEvent::Kind::call_break) {
      state.has_loras = false;
      state.has_knots = false;
      state.has_refmods = false;
    } else if (ev.kind == engine::OptionEvent::Kind::preset_begin) {
      saved_has_knots = state.has_knots;
    } else if (ev.kind == engine::OptionEvent::Kind::preset_end) {
      state.has_knots = saved_has_knots;
    } else {
      apply_h3_pair(opts, ev.text, state);
    }
  }
  opts.has_reset = common.has_reset;
  opts.auto_preset_lora_count = common.auto_preset_lora_count;
  opts.auto_preset_extra_count = common.auto_preset_extra_count;
  if (!common.checkpoint.empty()) opts.checkpoint = common.checkpoint;
  if (!common.has_explicit_models && !common.models.empty()) opts.models = common.models;
  if (!common.has_explicit_vram_budget && common.vram_budget_bytes != 0) opts.vram_budget_bytes = common.vram_budget_bytes;
  if (!common.has_explicit_ram_budget && common.ram_budget_bytes != 0) opts.ram_budget_bytes = common.ram_budget_bytes;
  if (!common.has_explicit_spill_dir && !common.spill_dir.empty()) opts.spill_dir = common.spill_dir;
  if (!common.has_explicit_gpu_limit) opts.gpu_limit = common.gpu_limit;
  if (!common.has_explicit_preload_codecs) opts.is_preload_codecs = common.is_preload_codecs;
  check_spectral(opts);
  return opts;
}

Options parse(std::span<const std::string_view> pairs, Options options) {
  ParseState state;
  for (const std::string_view pair : pairs) apply_h3_pair(options, pair, state);
  return options;
}

const char* apply_head_defaults(Options& options, const StepHead& head, bool has_audio) {
  options.pack.is_image_model = !has_audio;
  if (!has_audio && !options.has_explicit_audio_mode) options.pack.audio_mode = engine::AudioMode::none;
  if (head.kind == HeadKind::plain || head.audio_only_basis) return nullptr;
  if (!options.has_explicit_sampler) {
    options.pack.sampler = Sampler::euler;
    options.sampler_name = "euler";
  }
  if (!options.has_explicit_cfg) options.cfg_scale = 1.0f;

  if (head.kind == HeadKind::horizon_basis) {
    if (options.pack.knots.empty() || (!options.has_explicit_knots && options.steps == 0)) {
      const int n = options.steps > 0 ? options.steps : head.default_steps;
      options.pack.knots = shifted_schedule(n, options.pack.shift_video, 1.f, head.default_final_step_scale);
      return "anyflow2";
    }
    return nullptr;
  }

  const char* src = nullptr;
  if (!options.has_explicit_knots && options.steps == 0 && !head.pdd_sigmas.empty()) {
    options.pack.knots.assign(head.pdd_sigmas.begin(), head.pdd_sigmas.end());
    src = "pdd";
  }
  if (!has_audio && !options.has_explicit_image_vae && (options.image_vae.empty() || options.image_vae == "auto")) {
    auto roots = parse::model_search_roots(options.has_explicit_models ? options.models : std::filesystem::path{});
    if (!options.has_explicit_models && !options.models.empty()) {
      std::error_code ec;
      if (std::filesystem::is_directory(options.models, ec) &&
          std::none_of(roots.begin(), roots.end(), [&](const parse::ModelRoot& r) {
            return std::filesystem::equivalent(r.dir, options.models, ec) && !ec;
          }))
        roots.insert(roots.begin(), {options.models, "tela"});
    }
    options.image_vae = find_default_image_vae(roots);
  }
  if (!has_audio && !options.has_explicit_megapixels) options.pack.megapixels = 16.0;
  return src;
}

gpu::Profile pick_profile(const gpu::Facts& facts, const Options& options) {
  if (options.vae_decode_precision == vae::DecodePrecision::int4 &&
      !gpu::supported(linear::Format::int4, linear::Path::base, facts)) {
    throw std::runtime_error("vae-video-dec=int4 is unsupported on compute capability " +
                             std::to_string(facts.cc / 10) + "." + std::to_string(facts.cc % 10) +
                             " (s4x4 MMA removed on sm_90+); use --quant vae-video-dec=int8");
  }
  gpu::Overrides overrides = options.overrides;
  if (!overrides.weights) {
    std::error_code ec;
    if (!options.checkpoint.empty() && std::filesystem::is_regular_file(options.checkpoint, ec) && !ec) {
      const Safetensors st(options.checkpoint);
      if (is_self_contained_nvfp4(st)) {
        overrides.weights = linear::Format::nvfp4;
        if (!overrides.linear) overrides.linear = linear::Path::base;
      } else if (is_self_contained_w4a4(st)) {
        overrides.weights = linear::Format::int4;
      }
    }
  }
  return gpu::pick(facts, overrides);
}

}
