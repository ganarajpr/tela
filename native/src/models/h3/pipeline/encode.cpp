#include "models/h3/pipeline/internal.h"

#include "core/log.h"
#include "core/os.h"
#include "core/perf.h"
#include "engine/media.h"
#include "models/h3/codecopsd.h"
#include "models/h3/dit_spectral.h"
#include "models/h3/pack.h"
#include "models/h3/prompt_format.h"
#include "models/h3/refmod.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <format>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace h3::models::h3 {
namespace {

namespace fs = std::filesystem;

struct EncodeContext {
  cudaStream_t stream = nullptr;
  const engine::GazeSet* gazes = nullptr;
  const engine::KeyframeInputs* keyframes = nullptr;
  int prompt_frames = 0;
  bool capture_saliency = false;
  std::string_view picture_label;
};

void log_text_attn_boost(const model::TextAttnBoost& boost, const std::vector<float>& sigmas) {
  if (!boost.active()) return;
  std::string blocks;
  for (int b = 0; b < model::k_text_boost_blocks; ++b) {
    if (!boost.covers(b)) continue;
    int e = b;
    while (e + 1 < model::k_text_boost_blocks && boost.covers(e + 1)) ++e;
    blocks += (blocks.empty() ? "" : ",") + (e == b ? std::to_string(b) : std::format("{}-{}", b, e));
    b = e;
  }
  const int steps = std::max(0, int(sigmas.size()) - 1);
  int applied = 0;
  for (int i = 0; i < steps; ++i) applied += boost.at_sigma(sigmas[std::size_t(i)]) ? 1 : 0;
  log("text_attn_boost", std::format("blocks={} k_scale={:.3f} v_scale={:.3f} sigma_min={:.3f} steps={}/{} (cuda graph off on those steps)",
                                     blocks, boost.k_scale, boost.v_scale, boost.sigma_min, applied, steps));
}

bool host_ram_tight_for(std::size_t next_stage_bytes) noexcept {
  const os::HostMemInfo mem = os::host_mem_info();
  const std::size_t avail = mem.effective_available_bytes();
  const std::size_t headroom = os::host_pin_headroom_bytes();
  if (mem.total_bytes > 0 && (next_stage_bytes > avail || headroom > avail - next_stage_bytes)) return true;
  const std::size_t limit = os::host_pin_limit_bytes();
  const std::size_t pinned = Pinned::total_pinned_bytes();
  return limit < std::numeric_limits<std::size_t>::max() &&
         (next_stage_bytes > limit || pinned > limit - next_stage_bytes);
}

struct ConditioningResult {
  const engine::Encoded* cached_encoded = nullptr;
  std::optional<engine::Encoded> cfg_encoded;
  std::optional<engine::GazeSet> gazes;
  double gaze_ms = 0.0;
  bool has_guide = false;
  bool is_pcrg = false;

  const engine::Encoded& source() const { return cfg_encoded ? *cfg_encoded : *cached_encoded; }
};

std::vector<float> p95_norm(std::span<const float> x) {
  std::vector<float> sorted(x.begin(), x.end());
  std::sort(sorted.begin(), sorted.end());
  const std::size_t n = sorted.size();
  const float lo = sorted[std::min(n - 1, (n * 5) / 100)];
  const float hi = sorted[std::min(n - 1, (n * 95) / 100)];
  const float span = hi - lo;
  std::vector<float> out(n, 0.f);
  if (span > 1e-12f)
    for (std::size_t i = 0; i < n; ++i) out[i] = std::clamp((x[i] - lo) / span, 0.f, 1.f);
  return out;
}

void strip_audio(RenderState& s) {
  s.eff.audio = nullptr, s.eff.audio_samples = s.eff.audio_rate = s.eff.audio_channels = 0;
  s.eff.audio_refs = nullptr, s.eff.audio_ref_count = 0;
  if (s.eff.guide_count > 0 && s.eff.guides) {
    s.eff_guides.assign(s.eff.guides, s.eff.guides + s.eff.guide_count);
    for (h3_video& v : s.eff_guides)
      v.audio = nullptr, v.audio_samples = v.audio_rate = v.audio_channels = 0;
    s.eff.guides = s.eff_guides.data();
  }
}

std::string format_window_blend(const engine::WindowBlend& b) {
  switch (b.mode) {
    case engine::WindowBlendMode::auto_: return "auto";
    case engine::WindowBlendMode::average: return "average";
    case engine::WindowBlendMode::pin: return b.carry_frames > 0 ? std::format("pin:{}", b.carry_frames) : "pin";
    case engine::WindowBlendMode::warmup:
      if (b.seq_steps > 0 && b.carry_frames > 0) return std::format("warmup:{}:{}", b.seq_steps, b.carry_frames);
      if (b.seq_steps > 0) return std::format("warmup:{}", b.seq_steps);
      if (b.carry_frames > 0) return std::format("warmup:auto:{}", b.carry_frames);
      return "warmup";
  }
  return "auto";
}

void apply_ref_mask_override(engine::Guide& g0, const fs::path& mask_path, int guide_frames, bool fill_cache) {
  if (mask_path.empty()) return;
  const auto rmask = engine::load_ref_mask(mask_path, g0.t, g0.h / 2, g0.w / 2, guide_frames);
  for (std::size_t i = 0; i < std::min(rmask.size(), g0.keep.size()); ++i) {
    if (!rmask[i]) continue;
    if (fill_cache) {
      if (!g0.keep[i]) g0.keep[i] = g0.cache[i] = 1;
    } else {
      g0.keep[i] = 1;
    }
  }
}

model::Request pack_pcrg(const engine::Encoded& encoded, const h3_inputs& eff, const engine::Geometry& geometry,
                         const model::Options& options) {
  engine::Encoded pruned = encoded;
  engine::Guide& g0 = pruned.guides.at(0);
  const int ph = g0.h / 2, pw = g0.w / 2, cells = ph * pw;
  const std::vector<float> r_map = engine::pcrg_redundancy_scores(g0.latent, g0.t, g0.h, g0.w);
  std::vector<float> g24(cells, 0.f), g40(cells, 0.f), g_map(cells, 0.f);
  const int blocks = std::max(1, pruned.prompt.guide_blocks), sv = pruned.prompt.sheet_vision_count;
  if (int(pruned.prompt.vision_rows.size()) >= sv + blocks * cells && !pruned.prompt.attn_l24.empty()) {
    for (int b = 0; b < blocks; ++b)
      for (int k = 0; k < cells; ++k) {
        const int row = pruned.prompt.vision_rows[sv + b * cells + k];
        g24[k] += pruned.prompt.attn_l24[row] / float(blocks);
        g40[k] += pruned.prompt.attn_l40[row] / float(blocks);
      }
  }
  const std::vector<float> n24 = p95_norm(g24), n40 = p95_norm(g40);
  for (int k = 0; k < cells; ++k) g_map[k] = 0.5f * (n24[k] + n40[k]);

  const float rho = options.codec_opsd.video_drop.value_or(0.70f), sigma = options.codec_opsd.pcrg_sigma;
  const engine::PcrgAssignment asgn = engine::pcrg_assign(r_map, g_map, ph, pw, rho, sigma);
  g0.keep.resize(std::size_t(g0.t) * cells);
  g0.cache.resize(std::size_t(g0.t) * cells);
  for (int tf = 0; tf < g0.t; ++tf) {
    std::copy(asgn.keep_mask.begin(), asgn.keep_mask.end(), g0.keep.begin() + std::size_t(tf) * cells);
    std::copy(asgn.cache_mask.begin(), asgn.cache_mask.end(), g0.cache.begin() + std::size_t(tf) * cells);
  }
  apply_ref_mask_override(g0, options.codec_opsd.ref_mask, geometry.guides[0].frames, true);
  model::Request req = engine::pack(pruned, eff, options.pack);
  log("pcrg", std::format("grid={}x{} rho={:.2f} sigma={:.2f} keep={} ({:.1f}%) cache={} ({:.1f}%) prune={} ({:.1f}%) rows={} reusable_begin={}",
                          ph, pw, rho, sigma, asgn.keep_count, 100.0 * asgn.keep_count / cells,
                          asgn.cache_count, 100.0 * asgn.cache_count / cells,
                          asgn.prune_count, 100.0 * asgn.prune_count / cells, req.layout.rows, req.layout.reusable_begin));
  return req;
}

model::Request pack_gaze(const engine::Encoded& encoded, const engine::GazeSet& gazes, double gaze_ms,
                         const h3_inputs& eff, const engine::Geometry& geometry, const model::Options& options) {
  engine::Encoded pruned = encoded;
  if (pruned.sheets.empty()) {
    if (!gazes.sheets.empty()) pruned.sheet.keep = gazes.sheets[0].keep;
  } else {
    for (std::size_t i = 0; i < std::min(pruned.sheets.size(), gazes.sheets.size()); ++i)
      pruned.sheets[i].keep = gazes.sheets[i].keep;
  }
  for (std::size_t i = 0; i < std::min(pruned.guides.size(), gazes.guides.size()); ++i)
    pruned.guides[i].keep = gazes.guides[i].keep;
  if (pruned.guides.size() == 1)
    apply_ref_mask_override(pruned.guides[0], options.codec_opsd.ref_mask, geometry.guides[0].frames, false);
  model::Request req = engine::pack(pruned, eff, options.pack);
  int sh_kept = 0, sh_tot = 0, gd_kept = 0, gd_tot = 0;
  for (const engine::Gaze& gz : gazes.sheets) sh_kept += gz.kept_count(), sh_tot += gz.total_count();
  for (const engine::Gaze& gz : gazes.guides) gd_kept += gz.kept_count(), gd_tot += gz.total_count();
  log("codec_opsd", std::format("gaze_ms={:.1f} sheet={}/{} guide={}/{} text={} total_rows={} ref=[{},{})",
                                gaze_ms, sh_kept, sh_tot, gd_kept, gd_tot,
                                int(pruned.prompt.tags.size()), req.layout.rows, req.layout.ref_video_begin,
                                req.layout.ref_video_end));
  return req;
}

std::vector<engine::RefModBlock> open_refmod_blocks(std::span<const refmod::Spec> specs, bool allow_audio) {
  std::vector<engine::RefModBlock> blocks;
  int total_tokens = 0;
  for (const refmod::Spec& spec : specs) {
    engine::check_file(spec.path, "RefMod");
    const std::vector<refmod::Item> items = refmod::load(spec.path, spec.filter);
    for (const refmod::Item& item : items) {
      if (item.kind == refmod::Kind::audio && !allow_audio) continue;
      const std::optional<std::vector<float>> weakened = refmod::weaken(item, spec.strength);
      if (!weakened) continue;
      for (int c = 0; c < spec.copies; ++c) {
        blocks.push_back(engine::RefModBlock{item.kind, item.t, item.h, item.w, *weakened});
        total_tokens += item.token_count();
      }
    }
  }
  if (!specs.empty())
    log("refmod", std::format("files={} blocks={} tokens={}", specs.size(), blocks.size(), total_tokens));
  return blocks;
}

engine::Encoders make_encoders(const model::Options& opts, model::Model& model, engine::Codecs& codecs,
                               EncodeContext ctx) {
  return {
      .prepare = [&opts, &model, &codecs, ctx](const h3_inputs& in, const engine::Geometry& g, bool np, bool nsh,
                                               bool ng, bool ns, bool nkf) {
        int pf = 0;
        for (const engine::GuideGeometry& gg : g.guides)
          pf += (ctx.prompt_frames > 0) ? std::min(gg.frames, ctx.prompt_frames) : gg.frames;
        const std::size_t need = codecs.encode_scratch_bytes(g, np, nsh, ng, ns, nkf);
        const std::size_t floor = np ? ((std::size_t(2200) << 20) + std::size_t(pf / 24) * (std::size_t(40) << 20)) : 0;
        ensure_vram(model, opts.device, opts.vram_budget_bytes, ctx.stream, std::max(need, floor),
                    std::size_t(512) << 20);
        codecs.start_prep(in, g, ng, ns);
      },
      .should_overlap = [&codecs] { return codecs.should_overlap_encode(); },
      .set_overlap = [&codecs](bool active) { codecs.set_encode_overlap(active); },
      .prompt = [&opts, &model, &codecs, ctx](const h3_inputs& in, const engine::Geometry& g) {
        engine::Geometry pg = g;
        if (ctx.prompt_frames > 0)
          for (engine::GuideGeometry& gg : pg.guides) gg.frames = std::min(gg.frames, ctx.prompt_frames);
        return codecs.encode_prompt(in, pg, model.arena, ctx.stream, opts.is_cache, ctx.gazes,
                                    ctx.capture_saliency, ctx.picture_label, ctx.keyframes);
      },
      .sheets = [&model, &codecs, ctx](const h3_inputs& in, const engine::Geometry& g) {
        return codecs.encode_sheets(in, g, model.arena, ctx.stream);
      },
      .guides = [&model, &codecs, ctx](const h3_inputs& in, const engine::Geometry& g) {
        return codecs.encode_guides(in, g, model.arena, ctx.stream);
      },
      .sound = [&model, &codecs, ctx](const h3_inputs& in, const engine::Geometry& g) {
        return codecs.encode_sound(in, g, model.arena, ctx.stream);
      },
      .keyframes = [&model, &codecs, ctx](const engine::KeyframeInputs& kf, const engine::Geometry& g) {
        return codecs.encode_keyframes(kf, g, model.arena, ctx.stream);
      },
      .context_audio = [&model, &codecs, ctx](const engine::KeyframeInputs& kf, const engine::Geometry& g) {
        return codecs.encode_context_audio(kf, g, model.arena, ctx.stream);
      },
  };
}

engine::Prompt prompt_for_window(const model::Options& opts, model::Model& model, engine::Codecs& codecs,
                                 const RenderState& s, const EncodeContext& ctx, const char* prompt_text,
                                 int window_index = -1) {
  h3_inputs in = s.eff;
  in.prompt = prompt_text;
  engine::Geometry g = s.geometry;
  if (ctx.prompt_frames > 0)
    for (engine::GuideGeometry& gg : g.guides) gg.frames = std::min(gg.frames, ctx.prompt_frames);
  ensure_vram(model, opts.device, opts.vram_budget_bytes, ctx.stream,
              codecs.encode_scratch_bytes(g, true, false, false, false, false), std::size_t(512) << 20);
  return codecs.encode_prompt(in, g, model.arena, ctx.stream, opts.is_cache, ctx.gazes, false, ctx.picture_label,
                              ctx.keyframes, window_index);
}

ConditioningResult run_conditioning(const model::Options& opts, model::Model& model, engine::Codecs& codecs,
                                    engine::Cache& cache, cudaStream_t stream, RenderState& s,
                                    engine::RenderResult& out) {
  ConditioningResult cond;
  cond.has_guide = s.geometry.has_guides();
  cond.is_pcrg = cond.has_guide && (opts.codec_opsd.mode == engine::RefTokensMode::pcrg);

  const auto mark = Clock::now();
  if (!s.wplan.is_windowed() && cond.has_guide && opts.codec_opsd.is_enabled && !cond.is_pcrg) {
    const auto g0 = Clock::now();
    cond.gazes = codecs.gaze(s.eff, s.geometry, opts.codec_opsd);
    cond.gaze_ms = since_ms(g0);
  }

  const int prompt_frames = s.wplan.is_windowed() ? engine::window_pixel_frames(s.wplan.window_t) : 0;
  const EncodeContext ctx{
      .stream = stream,
      .gazes = (cond.gazes && opts.codec_opsd.is_vlm_drop) ? &*cond.gazes : nullptr,
      .keyframes = s.keyframes.empty() ? nullptr : &s.keyframes,
      .prompt_frames = prompt_frames,
      .capture_saliency = prompt_frames == 0 && opts.codec_opsd.mode == engine::RefTokensMode::pcrg,
      .picture_label = model.weights.has_audio ? model::prompt_format::k_video_picture_label
                                               : model::prompt_format::k_image_picture_label,
  };
  const engine::Encoders encoders = make_encoders(opts, model, codecs, ctx);
  const engine::Cache::Result encoded =
      cache.refresh(s.eff, s.geometry, !opts.is_cache, ctx.keyframes,
                    {ctx.prompt_frames, ctx.gazes != nullptr, ctx.capture_saliency}, &encoders);
  out.encode_ms = since_ms(mark), out.is_cache_hit = encoded.is_hit;
  if (s.relay.fn) {
    s.relay.base.encode_ms = out.encode_ms;
    s.relay.emit(H3_STAGE_ENCODE_DONE, out.encode_ms);
  }
  s.prompt_ms = encoded.prompt_ms, s.sheet_ms = encoded.sheet_ms, s.guide_ms = encoded.guide_ms,
  s.sound_ms = encoded.sound_ms, s.keyframe_ms = encoded.keyframe_ms;
  cond.cached_encoded = &encoded.encoded;

  if (s.eff.cfg_scale > 1.0f) {
    const auto neg_t0 = Clock::now();
    cond.cfg_encoded = encoded.encoded;
    cond.cfg_encoded->prompt_neg =
        prompt_for_window(opts, model, codecs, s, ctx, s.eff.prompt_neg ? s.eff.prompt_neg : "");
    const double neg_ms = since_ms(neg_t0);
    s.prompt_ms += neg_ms, out.encode_ms += neg_ms;
  }
  return cond;
}

std::vector<engine::Prompt> window_prompts(const model::Options& opts, model::Model& model, engine::Codecs& codecs,
                                           RenderState& s, cudaStream_t stream, engine::RenderResult& out) {
  std::vector<engine::Prompt> win_prompts;
  if (!s.eff.prompt) return win_prompts;
  const std::string_view prompt_sv(s.eff.prompt);
  const engine::PromptBeats beats = engine::split_prompt_for_windows(prompt_sv, s.wplan, !opts.is_window_rope_global);
  const int n_win = int(s.wplan.windows.size());
  if (!beats.had_separator && prompt_sv.find("||") != std::string_view::npos) {
    std::fprintf(stderr,
                 "tela: warning: prompt contains `||` without surrounding whitespace; using the full prompt for all %d windows (put spaces or newlines around `||` to split beats).\n",
                 n_win);
  } else if (beats.had_separator && beats.beat_count < 2) {
    std::fprintf(stderr,
                 "tela: warning: prompt beat separator produced only %d non-empty beat; using the full prompt for all %d windows.\n",
                 beats.beat_count, n_win);
  } else if (beats.beat_count > 0 && beats.beat_count != n_win) {
    std::fprintf(stderr, "tela: warning: prompt has %d beats for %d context windows (%s).\n", beats.beat_count, n_win,
                 beats.beat_count > n_win ? "trailing beats will be dropped"
                                          : "last beat will repeat for remaining windows");
  }
  const bool has_beats = beats.texts.size() == s.wplan.windows.size();
  const bool has_scoped_refs =
      std::any_of(s.geometry.guides.begin(), s.geometry.guides.end(),
                  [](const engine::GuideGeometry& gg) { return gg.window_mask != 0; }) ||
      std::any_of(s.geometry.sheets.begin(), s.geometry.sheets.end(),
                  [](const engine::SheetGeometry& sh) { return sh.window_mask != 0; });
  if (!has_beats && !has_scoped_refs) return win_prompts;

  const EncodeContext ctx{
      .stream = stream,
      .gazes = nullptr,
      .keyframes = s.keyframes.empty() ? nullptr : &s.keyframes,
      .prompt_frames = engine::window_pixel_frames(s.wplan.window_t),
      .capture_saliency = false,
      .picture_label = model.weights.has_audio ? model::prompt_format::k_video_picture_label
                                               : model::prompt_format::k_image_picture_label,
  };
  const auto sp_t0 = Clock::now();
  win_prompts.reserve(s.wplan.windows.size());
  for (std::size_t wi = 0; wi < s.wplan.windows.size(); ++wi) {
    const char* text = has_beats ? beats.texts[wi].c_str() : s.eff.prompt;
    win_prompts.push_back(prompt_for_window(opts, model, codecs, s, ctx, text, int(wi)));
  }
  const double sp_ms = since_ms(sp_t0);
  s.prompt_ms += sp_ms, out.encode_ms += sp_ms;
  log("context_window_prompts", std::format("windows={} ms={:.1f}", win_prompts.size(), sp_ms));
  return win_prompts;
}

void pack_request(const model::Options& opts, model::Model& model, engine::Codecs& codecs,
                  const ConditioningResult& cond, std::size_t eff_budget_bytes, cudaStream_t stream, RenderState& s,
                  engine::RenderResult& out) {
  const auto mark = Clock::now();
  std::optional<engine::Encoded> augmented;
  const engine::Encoded* src_encoded = &cond.source();
  if (s.canvas.active || !s.refmod_blocks.empty()) {
    augmented = cond.source();
    if (s.canvas.active) augmented->canvas = s.canvas.encoded;
    if (!s.refmod_blocks.empty()) augmented->refmods = s.refmod_blocks;
    src_encoded = &*augmented;
  }
  if (!s.geometry.standalone_audios.empty()) {
    const char* mode_name = s.eff_pack.audio_mode == engine::AudioMode::generate
                                ? "generate"
                                : (s.eff_pack.audio_mode == engine::AudioMode::forced ? "forced" : "none");
    log("audio_refs", std::format("count={} mode={} ref_t={}", s.geometry.standalone_audios.size(), mode_name,
                                  s.geometry.total_ref_audio_t()));
  }
  if (!s.wplan.is_windowed()) {
    model::Options pack_opts = opts;
    pack_opts.pack = s.eff_pack;
    s.request = cond.is_pcrg
                    ? pack_pcrg(*src_encoded, s.eff, s.geometry, pack_opts)
                    : (cond.gazes ? pack_gaze(*src_encoded, *cond.gazes, cond.gaze_ms, s.eff, s.geometry, pack_opts)
                                  : engine::pack(*src_encoded, s.eff, s.eff_pack));
    s.request.dwd_adapter = opts.is_skip_decode ? std::filesystem::path{} : opts.dwd_adapter;
    s.request.spectral = opts.spectral;
    model::spectral::check_request(s.request);
    s.request.dwd_rgb_fold = opts.dwd_rgb_fold;
    s.request.enable_video_mlp = opts.is_pih3_video_mlp;
    s.request.dwd_rows_video = opts.is_dwd_rows_video;
    s.request.dwd_rows_first = opts.dwd_rows_first;
    s.request.dwd_rows_last = opts.dwd_rows_last;
    s.request.text_attn_boost = opts.text_attn_boost;
    log_text_attn_boost(opts.text_attn_boost, s.request.sigmas);
    s.request.enable_split_b46 = !opts.pih3_split_b46_lora.empty();
    s.request.capture_x0_prev = !opts.save_x0_tail.empty() && int(s.request.sigmas.size()) - 1 >= 2;
    s.request.tone_anchor = opts.tone_anchor;
    s.request.tone_anchor_skip_t = s.geometry.context_video_t;
    out.pack_ms = since_ms(mark);
    return;
  }
  if (opts.spectral.active()) throw std::runtime_error("spectral: is incompatible with windowed mode");

  const std::vector<engine::Prompt> win_prompts = window_prompts(opts, model, codecs, s, stream, out);
  s.wpacked = engine::pack_windows(*src_encoded, s.eff, s.eff_pack, s.wplan, opts.is_window_rope_global, win_prompts);
  s.wpacked.base_request.dwd_adapter = opts.is_skip_decode ? std::filesystem::path{} : opts.dwd_adapter;
  s.wpacked.base_request.dwd_rgb_fold = opts.dwd_rgb_fold;
  s.wpacked.base_request.enable_video_mlp = opts.is_pih3_video_mlp;
  s.wpacked.base_request.dwd_rows_video = opts.is_dwd_rows_video;
  s.wpacked.base_request.dwd_rows_first = opts.dwd_rows_first;
  s.wpacked.base_request.dwd_rows_last = opts.dwd_rows_last;
  s.wpacked.base_request.text_attn_boost = opts.text_attn_boost;
  log_text_attn_boost(opts.text_attn_boost, s.wpacked.base_request.sigmas);
  s.wpacked.base_request.enable_split_b46 = !opts.pih3_split_b46_lora.empty();
  const int steps = std::max(1, int(s.wpacked.base_request.sigmas.size()) - 1);
  s.window_schedule = engine::resolve_window_schedule(opts.window_blend, steps, cond.has_guide);
  const std::string blend_label = format_window_blend(opts.window_blend);
  const int carry_tok = s.window_schedule.seq_steps <= 0
                            ? 0
                            : (s.window_schedule.carry_tokens > 0 ? s.window_schedule.carry_tokens : s.wplan.overlap_t);
  const int carry_f = carry_tok > 0 ? engine::window_pixel_frames(carry_tok) : 0;
  log("context_window",
      std::format("mode={} total_t={} ({}f) W={} ({}f) S={} O={} windows={} rope={} blend={} seq_steps={}/{} carry={}({}f)",
                  s.wplan.auto_windowed ? "auto" : "explicit", s.geometry.video_t, s.geometry.frames,
                  s.wplan.window_t, engine::window_pixel_frames(s.wplan.window_t), s.wplan.stride_t, s.wplan.overlap_t,
                  s.wplan.windows.size(), opts.is_window_rope_global ? "global" : "local", blend_label,
                  s.window_schedule.seq_steps, steps, carry_tok, carry_f));
  if (s.wplan.auto_windowed) {
    const double need_gb = double(s.wplan.est_single_pass_bytes) / double(std::size_t(1) << 30);
    const double bud_gb = double(eff_budget_bytes) / double(std::size_t(1) << 30);
    const bool is_int4 = model.profile.precision.weights == linear::Format::int4 ||
                         model.profile.precision.weights == linear::Format::nvfp4;
    std::fprintf(stderr,
                 "tela: context windowing enabled (single-pass needs ~%.1f GiB > %.1f GiB VRAM budget; %zu windows of %df, blend=%s). Tip: separate per-window prompt beats with `||` (or `|`) so each window gets its own prompt.%s\n",
                 need_gb, bud_gb, s.wplan.windows.size(), engine::window_pixel_frames(s.wplan.window_t),
                 blend_label.c_str(),
                 is_int4 ? " Lower --size/--frames or raise --vram-budget for single-pass."
                         : " Consider --quant dit=w4a8 with an INT4/W4A4 checkpoint (~11.8 GB) or lower --size/--frames for single-pass.");
  }

  const std::vector<engine::WindowPins> pins = engine::plan_window_pins(s.wplan, s.window_schedule);
  s.ctx_windows.reserve(s.wplan.windows.size());
  for (std::size_t wi = 0; wi < s.wplan.windows.size(); ++wi) {
    const auto& w = s.wplan.windows[wi];
    s.ctx_windows.push_back({std::move(s.wpacked.windows[wi].layout), std::move(s.wpacked.windows[wi].cond_video),
                             std::move(s.wpacked.windows[wi].cond_audio), w.video_begin, w.video_len,
                             w.audio_begin, w.audio_len, w.video_weights, w.audio_weights,
                             std::move(s.wpacked.windows[wi].text), pins[wi].video, pins[wi].audio});
  }
  const auto& br = s.wpacked.base_request;
  s.request.video_t = br.video_t, s.request.video_h = br.video_h, s.request.video_w = br.video_w;
  s.request.audio_t = br.audio_t, s.request.audio_scale = br.audio_scale;
  out.pack_ms = since_ms(mark);
}

void check_audio_fields(const float* audio, int samples, int rate, int channels) {
  if (audio && (samples <= 0 || rate <= 0 || channels <= 0))
    throw std::runtime_error("inputs: the audio has no samples, rate or channels");
}

}

void check_inputs(const h3_inputs& in) {
  if (in.request) return;
  const std::vector<h3_video> guides = engine::input_guides(in);
  for (std::size_t i = 0; i < guides.size(); ++i) {
    const h3_video& g = guides[i];
    if (!g.rgb || g.frames <= 0 || g.width <= 0 || g.height <= 0)
      throw std::runtime_error(guides.size() == 1 ? "inputs: the guide is missing or empty"
                                                  : "inputs: guide " + std::to_string(i + 1) + " is missing or empty");
    check_audio_fields(g.audio, g.audio_samples, g.audio_rate, g.audio_channels);
  }
  if (in.sheet_count < 0) throw std::runtime_error("inputs: sheet_count must be non-negative");
  if (in.sheet_count > 0 || in.sheet || in.sheet_width > 0 || in.sheet_height > 0) {
    if (in.sheet_count > 0 && !in.sheets) throw std::runtime_error("inputs: sheets pointer is null");
    const std::vector<h3_picture> sheets = engine::input_sheets(in);
    for (std::size_t i = 0; i < sheets.size(); ++i)
      if (!sheets[i].rgb || sheets[i].width <= 0 || sheets[i].height <= 0)
        throw std::runtime_error(sheets.size() == 1 ? "inputs: the sheet is missing or empty"
                                                    : "inputs: sheet " + std::to_string(i + 1) + " is missing or empty");
  }
  if (!in.prompt) throw std::runtime_error("inputs: the prompt is missing");
  const std::vector<h3_audio_ref> audios = engine::input_audios(in);
  for (std::size_t i = 0; i < audios.size(); ++i) {
    const h3_audio_ref& a = audios[i];
    if (!a.pcm || a.samples <= 0 || a.rate <= 0 || a.channels <= 0)
      throw std::runtime_error(audios.size() == 1
                                   ? "inputs: the audio has no samples, rate or channels"
                                   : "inputs: audio ref " + std::to_string(i + 1) + " has no samples, rate or channels");
  }
  if (!std::isfinite(in.cfg_scale) || in.cfg_scale < 0.f)
    throw std::runtime_error("inputs: cfg_scale must be finite and >= 0");
}

constexpr int k_latent_pixels = 16;

void load_context_audio(const model::Options& opts, RenderState& s, int frames) {
  s.keyframes.context_audio_frames = opts.context_audio_frames;
  const int audio_frames = opts.context_audio_frames > 0 ? opts.context_audio_frames : frames;
  const int need_samples = int(std::nearbyint(double(audio_frames) * (5.0 / 3.0))) * 800 + 800;
  const bool from_file = opts.context_audio_mode == model::ContextAudioMode::file && !opts.context_audio.empty();
  const bool from_clip_audio = opts.context_audio_mode == model::ContextAudioMode::auto_ &&
                               s.eff_pack.audio_mode != engine::AudioMode::none && !opts.context_video.empty();
  const std::filesystem::path& source = from_file ? opts.context_audio : opts.context_video;
  if (!from_file && !from_clip_audio) return;
  if (from_file) engine::check_file(opts.context_audio, "context_audio");
  s.context_pcm = engine::read_pcm_tail(source, need_samples);
  s.keyframes.context_audio = {s.context_pcm.samples.data(), s.context_pcm.count, s.context_pcm.rate, 2};
}

void load_context_x0(const model::Options& opts, RenderState& s) {
  engine::check_file(opts.context_x0, "context_x0");
  const int frames = opts.context_video_frames > 0 ? opts.context_video_frames : model::k_context_default_frames;
  engine::Latent saved = engine::read_x0_tail(opts.context_x0);
  const int need_t = engine::latent_frames(frames);
  if (saved.c != model::latent_channels)
    throw engine::ValidationError("context-x0: " + opts.context_x0.string() + " has " + std::to_string(saved.c) +
                                      " channels, expected " + std::to_string(model::latent_channels),
                                  "context-x0");
  if (saved.t < need_t)
    throw engine::ValidationError("context-x0: " + opts.context_x0.string() + " holds " + std::to_string(saved.t) +
                                      " latent frames, " + std::to_string(frames) + " context frames need " +
                                      std::to_string(need_t),
                                  "context-x0");
  s.keyframes.context_video_latent = engine::latent_tail(saved.data, saved.c, saved.t, saved.h, saved.w, need_t);
  h3_video& cv = s.keyframes.context_video;
  cv.frames = frames, cv.width = saved.w * k_latent_pixels, cv.height = saved.h * k_latent_pixels;
  cv.fps = 24.f;
  s.context_x0_h = saved.h, s.context_x0_w = saved.w, s.context_x0_saved_t = saved.t;
  load_context_audio(opts, s, frames);
}

void load_context(const model::Options& opts, RenderState& s) {
  if (!opts.context_x0.empty()) {
    load_context_x0(opts, s);
    return;
  }
  engine::check_file(opts.context_video, "context_video");
  const bool want_clip_audio =
      opts.context_audio_mode == model::ContextAudioMode::auto_ && s.eff_pack.audio_mode != engine::AudioMode::none;
  s.context_clip = engine::read_clip_tail(opts.context_video, opts.context_video_frames, want_clip_audio);
  if (s.context_clip.count < opts.context_video_frames)
    throw engine::ValidationError("context-video: " + opts.context_video.string() + " yielded only " +
                                      std::to_string(s.context_clip.count) + " frames at 24 fps, requested " +
                                      std::to_string(opts.context_video_frames),
                                  "context-video");
  const int frames = opts.context_video_frames;
  const std::size_t frame_bytes = std::size_t(s.context_clip.width) * s.context_clip.height * 3;
  h3_video& cv = s.keyframes.context_video;
  cv.rgb = s.context_clip.frames.data() + std::size_t(s.context_clip.count - frames) * frame_bytes;
  cv.frames = frames, cv.width = s.context_clip.width, cv.height = s.context_clip.height;
  cv.fps = float(s.context_clip.fps);
  if (want_clip_audio && s.context_clip.audio_samples > 0) {
    cv.audio = s.context_clip.audio.data();
    cv.audio_samples = s.context_clip.audio_samples, cv.audio_rate = s.context_clip.audio_rate, cv.audio_channels = 2;
  }
  s.keyframes.context_audio_frames = opts.context_audio_frames;
  if (opts.context_audio_mode == model::ContextAudioMode::file && !opts.context_audio.empty()) {
    engine::check_file(opts.context_audio, "context_audio");
    const int audio_frames = opts.context_audio_frames > 0 ? opts.context_audio_frames : frames;
    const int need_samples = int(std::nearbyint(double(audio_frames) * (5.0 / 3.0))) * 800 + 800;
    s.context_pcm = engine::read_pcm_tail(opts.context_audio, need_samples);
    s.keyframes.context_audio = {s.context_pcm.samples.data(), s.context_pcm.count, s.context_pcm.rate, 2};
  }
}

void check_context_x0_geometry(const model::Options& opts, const RenderState& s) {
  if (opts.context_x0.empty()) return;
  const engine::Geometry& g = s.geometry;
  if (g.height / k_latent_pixels != s.context_x0_h || g.width / k_latent_pixels != s.context_x0_w)
    throw engine::ValidationError(
        "context-x0: " + opts.context_x0.string() + " is " + std::to_string(s.context_x0_w * k_latent_pixels) +
            "x" + std::to_string(s.context_x0_h * k_latent_pixels) + " pixels, the render is " +
            std::to_string(g.width) + "x" + std::to_string(g.height) + " (pass a matching --size)",
        "context-x0");
}

void log_context(const engine::Geometry& g) {
  if (g.context_video_t <= 0) return;
  const double offset = std::nearbyint((5.0 / 3.0) * double(g.context_video_frames)) - double(g.context_audio_t);
  if (g.context_from_latent) {
    log("context", std::format("x0_latent frames={} latent_t={} audio_t={} offset={:.0f} (skipped video VAE encode)",
                               g.context_video_frames, g.context_video_t, g.context_audio_t, offset));
    return;
  }
  log("context", std::format("frames={} latent_t={} audio_t={} offset={:.0f}", g.context_video_frames, g.context_video_t,
                             g.context_audio_t, offset));
}

void resolve_inputs(const model::Options& opts, const model::Model& model, RenderState& s) {
  if (!opts.first_frame.empty()) {
    engine::check_file(opts.first_frame, "first_frame");
    s.first_frame_pic = engine::read_picture(opts.first_frame);
    s.keyframes.first = {s.first_frame_pic.rgb.data(), s.first_frame_pic.width, s.first_frame_pic.height, 0.0};
  }
  if (!opts.last_frame.empty()) {
    engine::check_file(opts.last_frame, "last_frame");
    if (!opts.first_frame.empty() && same_file_path(opts.first_frame, opts.last_frame)) {
      s.keyframes.last = s.keyframes.first;
    } else {
      s.last_frame_pic = engine::read_picture(opts.last_frame);
      s.keyframes.last = {s.last_frame_pic.rgb.data(), s.last_frame_pic.width, s.last_frame_pic.height, 0.0};
    }
  }
  engine::inpaint::CanvasMedia cm;
  prepare_canvas(opts, s.eff_pack, s.eff, s.canvas, cm);
  engine::resolve_render_audio(s.eff, s.eff_pack, opts.has_explicit_audio_mode, s.canvas.audio, cm, s.canvas.frames);
  if (s.eff_pack.audio_mode == engine::AudioMode::none) strip_audio(s);
  if (!opts.context_video.empty() || !opts.context_x0.empty()) load_context(opts, s);
  if (!opts.refmods.empty()) {
    const bool allow_audio =
        model.weights.has_audio && s.eff_pack.audio_mode != engine::AudioMode::none && s.eff.frames != 1;
    s.refmod_blocks = open_refmod_blocks(opts.refmods, allow_audio);
    s.eff_pack.visual_refmod_count = int(std::count_if(
        s.refmod_blocks.begin(), s.refmod_blocks.end(),
        [](const engine::RefModBlock& b) { return b.kind != refmod::Kind::audio; }));
  }
  if (!s.eff_pack.pins.empty()) {
    const std::vector<h3_picture> sheets = engine::input_sheets(s.eff);
    for (std::size_t i = 0; i < std::min(sheets.size(), s.eff_pack.pins.size()); ++i)
      if (s.eff_pack.pins[i] >= 0) s.keyframes.pinned.push_back(sheets[i]);
  }
  s.geometry = engine::geometry(s.eff, s.eff_pack, s.keyframes.empty() ? nullptr : &s.keyframes);
  check_context_x0_geometry(opts, s);
  log_context(s.geometry);
  if (s.geometry.frames == 1) {
    s.eff_pack.audio_mode = engine::AudioMode::none;
    strip_audio(s);
  }
  const int steps = std::max(1, int(s.eff_pack.knots.size()) - 1);
  s.wplan = engine::plan_windows(
      s.geometry.video_t, s.geometry.audio_t, s.geometry.total_ref_audio_t(), opts.window_frames, opts.window_overlap,
      [&](int win_t) -> engine::WindowFit {
        const engine::WindowTokenEstimate est = engine::estimate_window_tokens(s.geometry, s.refmod_blocks, win_t);
        const model::FitEstimate fe = model::estimate_fit(
            model, 1024 + est.media_tokens, 1024, est.ref_video_tokens, est.media_tokens, est.latent_floats, steps,
            s.eff_attn, s.eff.cfg_scale > 1.0f, !opts.dwd_adapter.empty());
        return {fe.fits, fe.peak_bytes};
      });
  engine::check_render_compat(
      s.geometry, s.wplan,
      {.has_dwd_adapter = !opts.dwd_adapter.empty(),
       .cfg_scale = s.eff.cfg_scale,
       .keyframe_until = s.eff_pack.keyframe_until,
       .ref_tokens_mode = opts.codec_opsd.mode,
       .has_ref_mask = !opts.codec_opsd.ref_mask.empty(),
       .audio_mode = s.eff_pack.audio_mode,
       .sampler = s.eff_pack.sampler,
       .window_blend = opts.window_blend,
       .steps = steps});
  if (s.relay.fn) {
    s.relay.base.frames = s.geometry.frames, s.relay.base.width = s.geometry.width, s.relay.base.height = s.geometry.height;
    s.relay.base.video_t = s.geometry.video_t, s.relay.base.video_h = s.geometry.height / 16,
    s.relay.base.video_w = s.geometry.width / 16;
    s.relay.emit(H3_STAGE_ENCODE_START);
  }
}

void run_conditioning_and_pack(const model::Options& opts, model::Model& model, engine::Codecs& codecs,
                               engine::Cache& cache, cudaStream_t stream, RenderState& s, engine::RenderResult& out) {
  const bool need_video_enc = !s.geometry.sheets.empty() || s.geometry.has_guides() || s.geometry.has_keyframes() ||
                              (s.canvas.active && s.canvas.encoded.latent.empty());
  const bool use_dwd = !opts.dwd_adapter.empty();
  const bool need_image_dec = !opts.is_skip_decode && !use_dwd && s.geometry.video_t == 1 && !opts.image_vae.empty();
  const bool need_audio = s.geometry.has_any_audio() ||
                          (s.eff_pack.audio_mode == engine::AudioMode::generate && s.geometry.audio_t > 0) ||
                          (s.geometry.is_remake && s.geometry.audio_t > 0 && s.geometry.target_audio_samples > 0);
  codecs.check_required(need_video_enc, !opts.is_skip_decode && !use_dwd && !need_image_dec, need_image_dec, need_audio);

  ScopeGuard finish_codecs{[&] { codecs.finish_encode(); }};
  const bool text_is_w4 = opts.text_precision == text_encoder::WeightPrecision::int4 ||
                          opts.text_precision == text_encoder::WeightPrecision::w4a8 ||
                          text_encoder::is_nvfp4_precision(opts.text_precision);
  const std::size_t enc_host_need_bytes = text_is_w4 ? (std::size_t(16) << 30) : (std::size_t(3) << 30);
  if (host_ram_tight_for(enc_host_need_bytes)) release_dit_host_pins(model, stream);

  const std::size_t eff_budget_bytes = effective_budget_bytes(model, opts.device, opts.vram_budget_bytes);
  const ConditioningResult cond = run_conditioning(opts, model, codecs, cache, stream, s, out);
  encode_canvas(opts, model, codecs, s.geometry, s.canvas, stream, out);
  pack_request(opts, model, codecs, cond, eff_budget_bytes, stream, s, out);
}

}
