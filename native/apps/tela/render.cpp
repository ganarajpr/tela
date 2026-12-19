#include "cli.h"
#include "vsr.h"
#include "core/log.h"
#include "core/safetensors.h"
#include "engine/media.h"
#include "engine/options.h"
#include "h3/engine.h"
#include "output_name.h"
#include "preview.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <future>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace h3::cli {
namespace {

namespace fs = std::filesystem;

struct RenderCli {
  RenderSpec spec;
  RefBundle refs;
  std::vector<fs::path> batch_guides;
  fs::path output, save_latent, save_audio_pcm;
  std::string request, name, shots;
  bool has_prompt = false;
  bool has_name = false;
  bool dry_run = false;
  float preview_scale = 1.0f;
  int shots_context = 0;
  bool has_shots_context = false;
  std::string vsr;  // "" = off; "recavsr": a 4K pass on -o after the render
  int vsr_scale = 3;
  bool fps48 = false, hdr = false;
};

struct ShotEntry {
  RenderSpec spec;
  RefBundle refs;
  bool has_refs = false;
  std::optional<bool> chain;
  bool has_seed = false;
  bool has_cfg = false;
  int context_frames = -1;
  bool context_prev = false;
};

int parse_context_frames(std::string_view key, std::string_view text) {
  const std::string low = ascii_lower(parse::trim(text));
  if (low.empty() || low == "0" || low == "off" || low == "none") return 0;
  const int frames = parse::number<int>(key, text, low);
  if (frames < 5 || (frames - 5) % 17 != 0)
    parse::fail(key, text, "context frames must be 0, 5, 22, 39, ... (17k + 5)");
  return frames;
}

bool is_chain_word(std::string_view text) {
  const std::string low = ascii_lower(text);
  return low == "prev" || low == "chain";
}

constexpr int k_default_shot_context_frames = 22;

int resolve_frames_for_fps(const RenderSpec& spec, double fps) {
  if (spec.frames > 0) return spec.frames;
  if (spec.seconds) return std::max(1, int(std::nearbyint(*spec.seconds * (fps > 0.0 ? fps : 24.0))));
  return 0;
}

bool is_off_token(std::string_view s) {
  const std::string low = ascii_lower(s);
  return low.empty() || low == "none" || low == "off";
}

struct ShotFrames {
  std::string first = "off";
  std::string last = "off";
  bool chains_prev = false;
};

ShotFrames resolve_shot_frames(const ShotEntry& sh, std::string_view cli_ff, std::string_view cli_lf,
                               std::string_view ff_key, std::string_view lf_key, std::size_t idx, std::size_t total) {
  ShotFrames out;
  const std::string sh_ff = ff_key.empty() ? std::string{} : find_option_value(sh.spec.options, ff_key);
  const std::string sh_lf = lf_key.empty() ? std::string{} : find_option_value(sh.spec.options, lf_key);
  if (!sh_ff.empty()) {
    const std::string low = ascii_lower(sh_ff);
    if (low == "prev" || low == "chain") out.chains_prev = (idx > 0);
    else if (!is_off_token(low)) out.first = sh_ff;
  } else if (idx == 0 && !is_off_token(cli_ff)) {
    out.first = std::string(cli_ff);
  } else if (idx > 0 && sh.chain.value_or(true)) {
    out.chains_prev = true;
  }
  if (!sh_lf.empty()) {
    if (!is_off_token(sh_lf)) out.last = sh_lf;
  } else if (idx + 1 == total && !is_off_token(cli_lf)) {
    out.last = std::string(cli_lf);
  }
  return out;
}

std::string role_key(engine::OptionRole role) {
  const engine::OptionDef* def = find_known_role(role);
  return def ? std::string(def->key) : std::string{};
}

std::string role_value(std::span<const std::string> opts, engine::OptionRole role) {
  const std::string k = role_key(role);
  return k.empty() ? std::string{} : find_option_value(opts, k);
}

std::vector<std::string> collect_asset_values(std::span<const std::string> opts, std::string_view subdir) {
  std::vector<std::string> out;
  for (const std::string& o : opts) {
    const auto [k, v, has_eq] = parse::split_pair(o, true);
    if (!has_eq) continue;
    const engine::OptionDef* def = find_known_option(k);
    if (!def || def->kind != engine::OptionKind::model_asset || !def->model_subdir || def->model_subdir != subdir)
      continue;
    const std::string low = ascii_lower(v);
    if (low == "none" || low == "off") out.clear();
    else out.emplace_back(v);
  }
  return out;
}

RenderCli parse_args(const std::vector<std::string>& args) {
  RenderCli cli;
  std::vector<fs::path> guide_lists;
  for (FlagCursor cur{args, 0, true}; !cur.done();) {
    auto [key, eq] = cur.next();
    std::string norm = ascii_lower(key);
    std::replace(norm.begin(), norm.end(), '_', '-');

    if (norm == "ref") {
      const std::string val = cur.need(key, eq);
      cli.spec.refs.push_back(val);
      cli.refs.add(val);
    } else if (norm == "shots") {
      cli.shots = cur.need(key, eq);
    } else if (norm == "shots-context") {
      try {
        cli.shots_context = parse_context_frames(norm, cur.need(key, eq));
      } catch (const std::exception& e) {
        usage(e.what());
      }
      cli.has_shots_context = true;
    } else if (norm == "prompt") {
      apply_spec_field(cli.spec, "prompt", cur.need(key, eq), SpecPolicy::local_fs);
      cli.has_prompt = true;
    } else if (norm == "prompt-neg") {
      apply_spec_field(cli.spec, "prompt-neg", cur.need(key, eq), SpecPolicy::local_fs);
    } else if (norm == "guide") {
      const std::string val = cur.need(key, eq);
      cli.spec.refs.push_back(val);
      cli.refs.guides.push_back({val, 0.0, 0});
    } else if (norm == "guides") {
      guide_lists.push_back(cur.need(key, eq));
    } else if (norm == "sheet") {
      const std::string val = cur.need(key, eq);
      cli.spec.refs.push_back(val);
      cli.refs.sheets.push_back({val, 0.0, 0});
    } else if (norm == "audio") {
      const std::string val = cur.need(key, eq);
      if (is_audio_mode_word(val)) apply_spec_field(cli.spec, "audio", ascii_lower(val), SpecPolicy::local_fs);
      else {
        cli.spec.refs.push_back(val);
        cli.refs.audios.push_back(val);
      }
    } else if (norm == "output") {
      cli.output = cur.need(key, eq);
    } else if (norm == "save-latent") {
      cli.save_latent = cur.need(key, eq);
    } else if (norm == "save-audio-pcm") {
      cli.save_audio_pcm = cur.need(key, eq);
    } else if (norm == "name") {
      cli.name = cur.need(key, eq);
      cli.has_name = true;
    } else if (norm == "request") {
      cli.request = cur.need(key, eq);
    } else if (norm == "preview-scale") {
      cli.preview_scale = parse_flag_float(key, cur.need(key, eq));
      if (cli.preview_scale < 0.5f || cli.preview_scale > 4.0f) usage("--preview-scale must be in [0.5, 4]");
    } else if (norm == "dry-run" || norm == "explain") {
      cli.dry_run = eq ? parse::toggle(key, *eq) : true;
    } else if (norm == "cfg" || norm == "size" || norm == "seed" || norm == "width" || norm == "height" ||
               norm == "frames" || norm == "seconds" || norm == "crf" || norm == "pix-fmt" || norm == "model") {
      try {
        apply_spec_field(cli.spec, norm, cur.need(key, eq), SpecPolicy::local_fs);
      } catch (const std::exception& e) {
        usage(e.what());
      }
    } else if (norm == "vsr") {
      const std::string v = ascii_lower(cur.need(key, eq));
      if (v == "off" || v == "none") cli.vsr.clear();
      else if (v.starts_with("recavsr")) {
        cli.vsr = "recavsr";
        if (v.size() > 7) {
          if (v[7] != ':') usage("--vsr is off or recavsr[:<scale>]");
          cli.vsr_scale = parse_flag_int<int>(key, v.substr(8));
        }
      } else usage("--vsr is off or recavsr[:<scale>]");
    } else if (norm == "fps48") {
      cli.fps48 = parse::toggle(key, cur.opt(eq));
    } else if (norm == "hdr") {
      cli.hdr = parse::toggle(key, cur.opt(eq));
    } else {
      const engine::OptionDef* def = find_known_option(norm);
      if (!def) usage("unknown option '" + norm + "'");
      const std::string val = (def->kind == engine::OptionKind::flag) ? cur.opt(eq) : cur.need(key, eq);
      try {
        apply_spec_field(cli.spec, norm, val, SpecPolicy::local_fs);
      } catch (const std::exception& e) {
        usage(e.what());
      }
    }
  }
  resolve_video_encode(cli.spec.video_encode, cli.spec.has_crf);
  if (!cli.spec.model.empty() && !has_option_key(cli.spec.options, "checkpoint"))
    cli.spec.options.push_back("checkpoint=" + cli.spec.model);

  for (const fs::path& list : guide_lists) {
    std::ifstream in(list);
    if (!in) throw std::runtime_error("cannot read " + list.string());
    for (std::string line; std::getline(in, line);) {
      const std::string_view t = parse::trim(line);
      if (!t.empty() && t.front() != '#') cli.batch_guides.emplace_back(t);
    }
  }
  if (!cli.batch_guides.empty() && !cli.refs.guides.empty()) usage("--guides cannot be combined with video --ref");
  if (cli.spec.width > 0 && cli.spec.height == 0) usage("--width requires --height");
  if (cli.spec.height > 0 && cli.spec.width == 0) usage("--height requires --width");
  if (!cli.request.empty() && cli.output.empty()) usage("--request requires -o <latent.safetensors>");
  if (!cli.shots.empty() && !cli.batch_guides.empty()) usage("--shots cannot be combined with --guides");
  if (!cli.shots.empty() && !cli.request.empty()) usage("--shots cannot be combined with --request");
  if ((!cli.save_latent.empty() || !cli.save_audio_pcm.empty()) &&
      (!cli.shots.empty() || !cli.batch_guides.empty() || !cli.request.empty()))
    usage("--save-latent and --save-audio-pcm need a single render (no --shots, --guides or --request)");
  if (cli.spec.frames > 0 && cli.spec.seconds) usage("--frames and --seconds cannot both be set");
  if (cli.spec.seed == 0) cli.spec.seed = random_seed();
  return cli;
}

std::vector<ShotEntry> load_shots_json(const std::string& raw, int* doc_context_frames = nullptr) {
  std::string text;
  if (!raw.empty() && raw.front() == '@') {
    text = resolve_prompt_text(raw);
  } else {
    std::error_code ec;
    text = fs::is_regular_file(fs::path(raw), ec) ? resolve_prompt_text("@" + raw) : raw;
  }
  const nlohmann::json doc = nlohmann::json::parse(text);
  const nlohmann::json* arr = doc.is_array() ? &doc
                                             : (doc.is_object() && doc.contains("shots") && doc["shots"].is_array()
                                                    ? &doc["shots"]
                                                    : nullptr);
  if (!arr || arr->empty()) throw std::runtime_error("--shots: expected a non-empty JSON array of shots");
  if (doc_context_frames && doc.is_object() && doc.contains("context_frames") && !doc["context_frames"].is_null()) {
    const nlohmann::json& cf = doc["context_frames"];
    *doc_context_frames = parse_context_frames("context_frames", cf.is_string() ? cf.get<std::string>() : cf.dump());
  }
  std::vector<ShotEntry> shots;
  shots.reserve(arr->size());
  for (std::size_t i = 0; i < arr->size(); ++i) {
    const nlohmann::json& obj = (*arr)[i];
    if (!obj.is_object() || !obj.contains("prompt") || !obj["prompt"].is_string())
      throw std::runtime_error("--shots: shot " + std::to_string(i + 1) + " is missing a string 'prompt'");
    nlohmann::json spec_obj = obj;
    ShotEntry entry;
    if (spec_obj.contains("chain") && spec_obj["chain"].is_boolean()) {
      entry.chain = spec_obj["chain"].get<bool>();
      spec_obj.erase("chain");
    }
    if (spec_obj.contains("continue") && spec_obj["continue"].is_boolean()) {
      entry.chain = spec_obj["continue"].get<bool>();
      spec_obj.erase("continue");
    }
    if (spec_obj.contains("context_frames")) {
      const nlohmann::json& cf = spec_obj["context_frames"];
      if (!cf.is_null())
        entry.context_frames = parse_context_frames("context_frames", cf.is_string() ? cf.get<std::string>() : cf.dump());
      spec_obj.erase("context_frames");
    }
    for (const char* chained : {"context_video", "context_audio"}) {
      if (!spec_obj.contains(chained) || !spec_obj[chained].is_string() || !is_chain_word(spec_obj[chained].get<std::string>()))
        continue;
      entry.context_prev = entry.context_prev || std::string_view(chained) == "context_video";
      spec_obj.erase(chained);
    }
    entry.has_refs = spec_obj.contains("ref") || spec_obj.contains("refs");
    entry.has_seed = spec_obj.contains("seed") && !spec_obj["seed"].is_null();
    entry.has_cfg = spec_obj.contains("cfg") && !spec_obj["cfg"].is_null();
    parse_spec_json(spec_obj, entry.spec, SpecPolicy::local_fs, nullptr, nullptr, true);
    if (entry.spec.frames > 0 && entry.spec.seconds)
      throw std::runtime_error("--shots: shot " + std::to_string(i + 1) + " cannot set both 'frames' and 'seconds'");
    entry.refs = parse_refs(entry.spec.refs);
    shots.push_back(std::move(entry));
  }
  return shots;
}

void validate_shot_media_upfront(const std::vector<ShotEntry>& shots) {
  const std::string ff_key = role_key(engine::OptionRole::first_frame);
  for (const ShotEntry& sh : shots) {
    RenderSpec filtered = sh.spec;
    filtered.options.erase(std::remove_if(filtered.options.begin(), filtered.options.end(), [&](const std::string& o) {
                             const auto [k, v, has_eq] = parse::split_pair(o, true);
                             if (!has_eq || k != ff_key) return false;
                             const std::string low = ascii_lower(v);
                             return low == "prev" || low == "chain";
                           }),
                           filtered.options.end());
    validate_local_media_inputs(filtered);
  }
}

void run_dry_run(const RenderCli& cli) {
  std::vector<ShotEntry> shots;
  if (!cli.shots.empty()) {
    shots = load_shots_json(cli.shots);
    validate_shot_media_upfront(shots);
  } else if (cli.request.empty()) {
    if (!cli.has_prompt || cli.spec.prompt.empty()) usage("--prompt is missing");
    for (const fs::path& g : cli.batch_guides) engine::check_file(g, "guide");
    validate_local_media_inputs(cli.spec);
  } else {
    engine::check_file(cli.request, "request");
  }

  std::vector<std::string_view> views;
  views.reserve(cli.spec.options.size());
  for (const std::string& o : cli.spec.options) views.emplace_back(o);
  engine::Options parsed = engine::parse(views);
  engine::apply_env_defaults(parsed);

  const auto roots = parse::model_search_roots(parsed.has_explicit_models ? parsed.models : fs::path{});
  fs::path resolved_ckpt = parsed.checkpoint;
  if (!resolved_ckpt.empty()) {
    try {
      resolved_ckpt = parse::resolve_model(resolved_ckpt, "diffusion_models", roots, "checkpoint");
    } catch (...) {}
  } else {
    for (const engine::Family& f : engine::families()) {
      if (f.find_default_ckpt) {
        if (const fs::path cand = f.find_default_ckpt(roots, false); !cand.empty()) {
          resolved_ckpt = cand;
          break;
        }
      }
    }
  }
  const auto probed = resolved_ckpt.empty() ? std::nullopt : probe_cached(resolved_ckpt);
  if (probed && probed->family && probed->family->validate) {
    engine::Options check_opts = parsed;
    check_opts.checkpoint = resolved_ckpt;
    probed->family->validate(check_opts);
  }

  const double dry_fps = (probed && probed->spec.default_fps > 0.f) ? double(probed->spec.default_fps) : 24.0;
  nlohmann::json plan = {
      {"dry_run", true},
      {"version", H3_VERSION},
      {"checkpoint", resolved_ckpt.string()},
      {"family", probed && probed->family ? std::string(probed->family->name) : std::string{}},
      {"format", checkpoint_format_label(resolved_ckpt.filename().string())},
      {"device", parsed.device},
      {"vram_budget_bytes", parsed.vram_budget_bytes},
      {"ram_budget_bytes", parsed.ram_budget_bytes},
      {"prompt", cli.spec.prompt},
      {"prompt_neg", cli.spec.prompt_neg},
      {"width", cli.spec.width},
      {"height", cli.spec.height},
      {"frames", resolve_frames_for_fps(cli.spec, dry_fps)},
      {"seed", cli.spec.seed},
      {"cfg", cli.spec.cfg},
      {"refs", cli.spec.refs},
      {"options", cli.spec.options},
      {"output", cli.output.string()},
      {"shots_count", shots.size()},
  };
  const std::string out = plan.dump(2) + "\n";
  std::fwrite(out.data(), 1, out.size(), stdout);
}

struct Engine {
  h3_engine* handle = nullptr;
  explicit Engine(const std::vector<std::string>& options, h3_progress_fn fn = nullptr, void* ctx = nullptr) {
    std::vector<const char*> pairs;
    pairs.reserve(options.size());
    for (const std::string& o : options) pairs.push_back(o.c_str());
    handle = h3_open_ex(pairs.data(), int(pairs.size()), fn, ctx);
    if (!handle) throw std::runtime_error(h3_error(nullptr));
  }
  ~Engine() { h3_close(handle); }
  Engine(const Engine&) = delete;
  void set(const std::vector<std::string>& options) const {
    std::vector<const char*> pairs;
    pairs.reserve(options.size());
    for (const std::string& o : options) pairs.push_back(o.c_str());
    if (h3_set(handle, pairs.data(), int(pairs.size()))) throw std::runtime_error(h3_error(handle));
  }
  h3_outputs render(const h3_inputs& inputs) const {
    h3_outputs outputs{};
    if (h3_render(handle, &inputs, &outputs)) throw std::runtime_error(h3_error(handle));
    return outputs;
  }
};

struct HudDetachGuard {
  h3_engine* handle = nullptr;
  std::unique_ptr<PreviewHud>& hud;
  ~HudDetachGuard() { finish(); }
  void finish() {
    if (!hud) return;
    if (handle) h3_set_progress(handle, nullptr, nullptr);
    hud->finish();
    hud.reset();
  }
};

struct HudRelay {
  PreviewHud* hud = nullptr;
  const output_name::Spec* spec = nullptr;
  output_name::Fields fields;

  static void callback(void* ctx, const h3_progress_event* ev) {
    if (!ctx || !ev) return;
    auto* r = static_cast<HudRelay*>(ctx);
    if (ev->stage == H3_STAGE_ENCODE_START && r->spec && ev->width > 0 && ev->height > 0) {
      try {
        r->fields.width = ev->width;
        r->fields.height = ev->height;
        r->fields.frames = ev->frames;
        r->hud->set_output_name(output_name::preview(*r->spec, r->fields).filename().string());
      } catch (...) {}
    }
    PreviewHud::callback(r->hud, ev);
  }
};

struct RelayDetach {
  h3_engine* handle = nullptr;
  ~RelayDetach() { if (handle) h3_set_progress(handle, nullptr, nullptr); }
};

h3_outputs render_with_hud(const Engine& engine, const h3_inputs& inputs, const std::string& name, float preview_scale,
                           HudDetachGuard& open_guard, bool& had_preview,
                           const output_name::Spec* out_spec = nullptr,
                           const output_name::Fields* preview_fields = nullptr) {
  if (open_guard.hud) {
    had_preview = true;
    open_guard.hud->set_output_name(name);
    HudRelay relay{open_guard.hud.get(), out_spec, preview_fields ? *preview_fields : output_name::Fields{}};
    if (out_spec && preview_fields) h3_set_progress(engine.handle, HudRelay::callback, &relay);
    const RelayDetach detach_relay{out_spec && preview_fields ? engine.handle : nullptr};
    const h3_outputs out = engine.render(inputs);
    open_guard.finish();
    return out;
  }
  std::unique_ptr<PreviewHud> clip_hud;
  HudRelay relay{nullptr, out_spec, preview_fields ? *preview_fields : output_name::Fields{}};
  if (is_preview_enabled(h3_preview_mode(engine.handle), 2)) {
    clip_hud = std::make_unique<PreviewHud>(name, preview_scale);
    relay.hud = clip_hud.get();
    if (out_spec && preview_fields) h3_set_progress(engine.handle, HudRelay::callback, &relay);
    else h3_set_progress(engine.handle, PreviewHud::callback, clip_hud.get());
  }
  HudDetachGuard clip_guard{engine.handle, clip_hud};
  had_preview = clip_hud != nullptr;
  return engine.render(inputs);
}

OwnedOutput copy_output(const h3_outputs& out) {
  OwnedOutput owned;
  owned.meta = out;
  if (out.frames && out.frame_count > 0 && out.width > 0 && out.height > 0) {
    const std::size_t n = std::size_t(out.frame_count) * out.width * out.height * 3;
    owned.frames.assign(out.frames, out.frames + n);
  }
  if (out.audio && out.audio_samples > 0)
    owned.audio.assign(out.audio, out.audio + std::size_t(out.audio_samples) * 2);
  return owned;
}

void save_sidecars(const RenderCli& cli, const h3_outputs& out, const Engine& engine) {
  if (!cli.save_latent.empty()) {
    h3_output_spec spec{};
    h3_get_output_spec(engine.handle, &spec);
    if (!out.latent || spec.latent_c <= 0 || spec.latent_t <= 0 || spec.latent_h <= 0 || spec.latent_w <= 0)
      throw std::runtime_error("the render returned no latent to --save-latent");
    engine::write_latent(cli.save_latent, std::span<const float>(out.latent, out.latent_floats), spec.latent_c,
                         spec.latent_t, spec.latent_h, spec.latent_w);
    log("saved", cli.save_latent.string());
  }
  if (!cli.save_audio_pcm.empty()) {
    if (!out.audio || out.audio_samples <= 0) throw std::runtime_error("the render returned no audio to --save-audio-pcm");
    engine::write_pcm(cli.save_audio_pcm, std::span<const float>(out.audio, std::size_t(out.audio_samples) * 2));
    log("saved", cli.save_audio_pcm.string());
  }
}

std::string asset_stem(std::string_view spec) {
  const std::size_t sep = spec.find_last_of("/\\");
  const std::size_t base_start = (sep == std::string_view::npos) ? 0 : sep + 1;
  const std::size_t colon = spec.find(':', base_start);
  return fs::path(spec.substr(0, colon)).stem().string();
}

void run_request(const RenderCli& cli) {
  const Safetensors request(cli.request);
  const auto scalar = [&](const char* name) { return *reinterpret_cast<const std::int32_t*>(request.at(name).data); };
  std::unique_ptr<PreviewHud> open_hud;
  if (is_preview_enabled(requested_preview_mode(cli.spec.options), 2))
    open_hud = std::make_unique<PreviewHud>(cli.output.filename().string(), cli.preview_scale);
  const Engine engine(cli.spec.options, open_hud ? PreviewHud::callback : nullptr, open_hud.get());
  HudDetachGuard detach{engine.handle, open_hud};
  h3_inputs inputs{};
  inputs.request = cli.request.c_str();
  bool had_preview = false;
  const h3_outputs out = render_with_hud(engine, inputs, cli.output.filename().string(), cli.preview_scale, detach, had_preview);
  h3_output_spec spec{};
  h3_get_output_spec(engine.handle, &spec);
  const std::vector<std::int64_t> shape = {
      spec.latent_c > 0 ? spec.latent_c : 24,
      spec.latent_t > 0 ? spec.latent_t : scalar("video_t"),
      spec.latent_h > 0 ? spec.latent_h : scalar("video_h"),
      spec.latent_w > 0 ? spec.latent_w : scalar("video_w"),
  };
  const TensorView latent{Dtype::f32, shape, reinterpret_cast<const std::byte*>(out.latent),
                          out.latent_floats * sizeof(float)};
  write_safetensors(cli.output, std::vector<std::pair<std::string, TensorView>>{{"video", latent}});
}

void run_clips(const RenderCli& cli) {
  if (!cli.has_prompt || cli.spec.prompt.empty()) usage("--prompt is missing");
  for (const fs::path& g : cli.batch_guides) engine::check_file(g, "guide");
  validate_local_media_inputs(cli.spec);

  const std::string ff_val = role_value(cli.spec.options, engine::OptionRole::first_frame);
  const std::string lf_val = role_value(cli.spec.options, engine::OptionRole::last_frame);
  if ((!is_off_token(ff_val) || !is_off_token(lf_val)) && !cli.batch_guides.empty())
    throw std::runtime_error("--first-frame/--last-frame cannot be combined with batch --guides");

  check_audio_ref_mode(cli.refs.audios.size(), cli.spec.options);

  const bool is_batch = !cli.batch_guides.empty();
  const std::size_t run_count = is_batch ? cli.batch_guides.size() : 1;
  const bool is_image_out = !cli.output.empty() && is_image_output_ext(cli.output);
  if (is_image_out && (!cli.refs.guides.empty() || is_batch))
    throw std::runtime_error("video --ref/--guide requires --frames >= 5 (image output " + cli.output.string() +
                             " is not allowed; use an .mp4 output)");
  const int est_frames =
      (cli.spec.frames == 0 && !cli.spec.seconds && is_image_out) ? 1 : resolve_frames_for_fps(cli.spec, 24.0);
  if (is_image_out && est_frames > 1)
    throw std::runtime_error("image output " + cli.output.string() + " requires --frames 1");
  const int max_clip_frames = cli.spec.frames > 0 ? cli.spec.frames + 32 : 0;

  const std::string eff_name = cli.has_name ? cli.name : output_name::default_template();
  const output_name::Spec out_spec{cli.output, eff_name, {}, is_batch, output_name::overwrite_enabled()};
  const std::vector<std::string> refmods = collect_asset_values(cli.spec.options, "refmods");

  auto make_fields = [&](std::size_t idx, const engine::RenderMeta& meta, int w, int h, int frames) {
    output_name::Fields f;
    f.prompt = cli.spec.prompt;
    f.model = meta.model;
    f.quant = meta.quant;
    f.seed = cli.spec.seed;
    f.width = w;
    f.height = h;
    f.frames = frames;
    if (!refmods.empty()) f.ref = asset_stem(refmods[0]);
    else if (!cli.refs.sheets.empty()) f.ref = cli.refs.sheets[0].path.stem().string();
    if (is_batch) f.guide = cli.batch_guides[idx].stem().string();
    else if (!cli.refs.guides.empty()) f.guide = cli.refs.guides[0].path.stem().string();
    return f;
  };

  RefBundle init_refs = cli.refs;
  if (is_batch) init_refs.guides = {{cli.batch_guides[0], 0.0, 0}};
  std::future<LoadedRefs> init_fut = std::async(std::launch::async, [init_refs, max_clip_frames] {
    return load_refs(init_refs, max_clip_frames);
  });

  std::vector<std::string> engine_options = cli.spec.options;
  if (run_count == 1 && !has_option_key(engine_options, "one-shot") && !has_option_key(engine_options, "oneshot"))
    engine_options.push_back("one-shot=on");

  std::unique_ptr<PreviewHud> open_hud;
  if (is_preview_enabled(requested_preview_mode(engine_options), 2))
    open_hud = std::make_unique<PreviewHud>(cli.output.empty() ? std::string("render") : cli.output.filename().string(),
                                            cli.preview_scale);
  const Engine engine(engine_options, open_hud ? PreviewHud::callback : nullptr, open_hud.get());
  HudDetachGuard detach{engine.handle, open_hud};
  const engine::RenderMeta meta = engine::render_meta(engine.handle);
  h3_output_spec init_spec{};
  h3_get_output_spec(engine.handle, &init_spec);
  const double model_fps = init_spec.fps > 0.f ? double(init_spec.fps) : 24.0;
  const int eff_frames =
      (cli.spec.frames == 0 && !cli.spec.seconds && is_image_out) ? 1 : resolve_frames_for_fps(cli.spec, model_fps);
  if (is_image_out && eff_frames > 1)
    throw std::runtime_error("image output " + cli.output.string() + " requires --frames 1");

  LoadedRefs init = init_fut.get();
  std::future<void> pending_write;
  std::future<engine::Clip> next_clip_fut;
  auto flush_write = [&] { if (pending_write.valid()) pending_write.get(); };
  try {
    for (std::size_t i = 0; i < run_count; ++i) {
      const auto start = std::chrono::steady_clock::now();
      std::vector<engine::Clip> run_clips_vec;
      if (i == 0) run_clips_vec = std::move(init.clips);
      else run_clips_vec.push_back(next_clip_fut.get());
      if (is_batch && i + 1 < cli.batch_guides.size()) {
        const fs::path next_guide = cli.batch_guides[i + 1];
        next_clip_fut = std::async(std::launch::async, [next_guide, max_clip_frames] {
          return engine::read_clip(next_guide, max_clip_frames);
        });
      }
      const std::vector<h3_video> guide_views =
          is_batch ? make_guide_views(run_clips_vec, {}) : make_guide_views(run_clips_vec, cli.refs.guides);
      const output_name::Fields pre_fields = make_fields(i, meta, cli.spec.width, cli.spec.height, eff_frames);
      const std::string hud_name = output_name::preview(out_spec, pre_fields).filename().string();
      const h3_inputs inputs = build_inputs(guide_views, init.sheet_views, init.audio_views, cli.spec.prompt,
                                            cli.spec.width, cli.spec.height, eff_frames, cli.spec.seed,
                                            cli.spec.prompt_neg, cli.spec.cfg);
      bool had_preview = false;
      const h3_outputs out = render_with_hud(engine, inputs, hud_name, cli.preview_scale, detach, had_preview, &out_spec, &pre_fields);
      h3_output_spec out_meta{};
      h3_get_output_spec(engine.handle, &out_meta);
      const double fps = out_meta.fps > 0.f ? double(out_meta.fps) : 24.0;
      flush_write();
      save_sidecars(cli, out, engine);
      if (!out.frames) {
        if (!cli.output.empty()) log("skipped", "no decoded frames (--skip-decode on): not writing " + cli.output.string());
        continue;
      }
      const output_name::Fields post_fields = make_fields(i, meta, out.width, out.height, out.frame_count);
      auto reserved = std::make_shared<output_name::ReservedPath>(output_name::reserve(out_spec, post_fields));
      const fs::path dst = reserved->path();
      if (i + 1 < run_count) {
        auto owned = std::make_shared<OwnedOutput>(copy_output(out));
        const engine::VideoEncodeOptions encode = cli.spec.video_encode;
        pending_write = std::async(std::launch::async, [owned, reserved, encode, fps] {
          write_output_media(owned->view(), reserved->path(), encode, fps);
          reserved->commit();
        });
      } else {
        write_output_media(out, dst, cli.spec.video_encode, fps);
        reserved->commit();
      }
      if (!had_preview) {
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        const std::string guide_str = is_batch ? cli.batch_guides[i].string()
                                               : (!cli.refs.guides.empty() ? cli.refs.guides[0].path.string() : "none");
        log("clip", "i=" + std::to_string(i + 1) + "/" + std::to_string(run_count) + " guide=" + guide_str +
                        " out=" + dst.string() + " hit=" + std::to_string(out.is_cache_hit) +
                        " encode_ms=" + std::to_string(out.encode_ms) + " sample_ms=" + std::to_string(out.sample_ms) +
                        " decode_ms=" + std::to_string(out.decode_ms) + " s=" + std::to_string(seconds));
      } else {
        log("saved", dst.string());
      }
    }
    flush_write();
  } catch (...) {
    if (next_clip_fut.valid()) { try { next_clip_fut.wait(); } catch (...) {} }
    if (pending_write.valid()) { try { pending_write.wait(); } catch (...) {} }
    throw;
  }
}

int shot_context_frames(const ShotEntry& sh, const ShotFrames& sf, std::size_t idx, int base_frames) {
  if (idx == 0 || !sf.chains_prev) return 0;
  if (sh.context_frames >= 0) return sh.context_frames;
  if (sh.context_prev && base_frames == 0) return k_default_shot_context_frames;
  return base_frames;
}

struct ShotContextFiles {
  fs::path video, audio;
};

ShotContextFiles write_shot_context(const h3_outputs& out, int frames, double fps, const fs::path& stem,
                                    const engine::VideoEncodeOptions& encode) {
  ShotContextFiles files;
  if (!out.frames || out.frame_count < frames) return files;
  h3_outputs tail = out;
  tail.frames = out.frames + std::size_t(out.frame_count - frames) * out.width * out.height * 3;
  tail.frame_count = frames;
  tail.audio = nullptr, tail.audio_samples = 0;
  engine::VideoEncodeOptions near_lossless = encode;
  near_lossless.crf = 12;
  files.video = fs::path(stem).concat("_ctx.mp4");
  engine::write_clip(tail, files.video, near_lossless, fps);
  const int audio_n = int(std::lround(double(frames) / fps * out.audio_rate));
  if (out.audio && out.audio_samples >= audio_n && audio_n > 0) {
    files.audio = fs::path(stem).concat("_ctx.f32");
    engine::write_pcm(files.audio, std::span<const float>(out.audio + std::size_t(out.audio_samples - audio_n) * 2,
                                                          std::size_t(audio_n) * 2));
  }
  return files;
}

struct TrimmedShot {
  h3_outputs view;
  std::vector<float> audio;
};

TrimmedShot trim_context_overlap(const h3_outputs& out, int overlap) {
  TrimmedShot t{out, {}};
  if (overlap <= 0 || out.frame_count <= overlap) return t;
  t.view.frames = out.frames + std::size_t(overlap) * out.width * out.height * 3;
  t.view.frame_count = out.frame_count - overlap;
  if (!out.audio || out.audio_samples <= 0) return t;
  const int cut = std::min(out.audio_samples, int(std::lround(double(overlap) / 24.0 * out.audio_rate)));
  t.audio.assign(out.audio + std::size_t(cut) * 2, out.audio + std::size_t(out.audio_samples) * 2);
  const int fade = std::min(int(t.audio.size() / 2), out.audio_rate / 100);
  for (int s = 0; s < fade; ++s)
    for (int c = 0; c < 2; ++c) t.audio[std::size_t(s) * 2 + c] *= float(s) / float(fade);
  t.view.audio = t.audio.empty() ? nullptr : t.audio.data();
  t.view.audio_samples = int(t.audio.size() / 2);
  return t;
}

void run_shots(const RenderCli& cli) {
  if (!cli.batch_guides.empty()) throw std::runtime_error("--shots cannot be combined with --guides");
  if (cli.has_prompt) throw std::runtime_error("--shots cannot be combined with --prompt");
  check_refs_exist(cli.refs);
  validate_local_media_inputs(cli.spec);

  const std::string ff_key = role_key(engine::OptionRole::first_frame);
  const std::string lf_key = role_key(engine::OptionRole::last_frame);
  const std::string cli_ff = role_value(cli.spec.options, engine::OptionRole::first_frame);
  const std::string cli_lf = role_value(cli.spec.options, engine::OptionRole::last_frame);

  int doc_context_frames = 0;
  const std::vector<ShotEntry> shots = load_shots_json(cli.shots, &doc_context_frames);
  const int base_context = cli.has_shots_context ? cli.shots_context : doc_context_frames;
  for (std::size_t i = 0; i < shots.size(); ++i) {
    const ShotEntry& sh = shots[i];
    const std::string tag = "--shots: shot " + std::to_string(i + 1) + ": ";
    const RefBundle& eff_refs = sh.has_refs ? sh.refs : cli.refs;
    check_refs_exist(eff_refs, tag);
    check_audio_ref_mode(eff_refs.audios.size(), cli.spec.options);
    const ShotFrames sf = resolve_shot_frames(sh, cli_ff, cli_lf, ff_key, lf_key, i, shots.size());
    if (sf.first != "off" && !fs::exists(sf.first))
      throw std::runtime_error(tag + "no such first frame " + sf.first);
    if (sf.last != "off" && !fs::exists(sf.last))
      throw std::runtime_error(tag + "no such last frame " + sf.last);
    std::vector<std::string> check_opts;
    for (const auto& list : {cli.spec.options, sh.spec.options})
      for (const std::string& o : list)
        if (const std::string k = parse::split_pair(o, true).key; k != "checkpoint" && k != "preset")
          check_opts.push_back(o);
    if (!ff_key.empty() && (sf.chains_prev || sf.first != "off"))
      check_opts.push_back(ff_key + "=" + (sf.chains_prev ? "chain" : sf.first));
    if (!lf_key.empty() && sf.last != "off") check_opts.push_back(lf_key + "=" + sf.last);
    preflight_validate_options(check_opts);
  }
  validate_shot_media_upfront(shots);

  const std::string eff_name = cli.has_name ? cli.name : output_name::default_template();
  const output_name::Spec out_spec{cli.output, eff_name, {}, false, output_name::overwrite_enabled()};

  std::unique_ptr<PreviewHud> open_hud;
  if (is_preview_enabled(requested_preview_mode(cli.spec.options), 2))
    open_hud = std::make_unique<PreviewHud>("storyboard", cli.preview_scale);
  const Engine engine(cli.spec.options, open_hud ? PreviewHud::callback : nullptr, open_hud.get());
  HudDetachGuard detach{engine.handle, open_hud};
  const engine::RenderMeta meta = engine::render_meta(engine.handle);
  h3_output_spec init_spec{};
  h3_get_output_spec(engine.handle, &init_spec);
  const double shot_fps = init_spec.fps > 0.f ? double(init_spec.fps) : 24.0;
  const int cli_default_frames = resolve_frames_for_fps(cli.spec, shot_fps);

  const fs::path tmp_dir = fs::temp_directory_path() /
                           ("tela-shots-" + std::to_string(os::process_id()) + "-" + std::to_string(random_seed()));
  fs::create_directories(tmp_dir);
  struct DirCleanup {
    fs::path dir;
    ~DirCleanup() { std::error_code ec; fs::remove_all(dir, ec); }
  } cleanup{tmp_dir};

  std::vector<int> context_frames(shots.size(), 0);
  for (std::size_t i = 0; i < shots.size(); ++i)
    context_frames[i] = shot_context_frames(shots[i], resolve_shot_frames(shots[i], cli_ff, cli_lf, ff_key, lf_key, i, shots.size()),
                                            i, base_context);
  const bool uses_context = std::any_of(context_frames.begin(), context_frames.end(), [](int n) { return n > 0; });
  const std::string ctx_video_key = role_key(engine::OptionRole::context_video);
  const std::string ctx_audio_key = role_key(engine::OptionRole::context_audio);

  std::vector<fs::path> shot_mp4s;
  shot_mp4s.reserve(shots.size());
  fs::path prev_last_frame;
  ShotContextFiles prev_context;
  int final_w = cli.spec.width, final_h = cli.spec.height, total_frames = 0;

  for (std::size_t i = 0; i < shots.size(); ++i) {
    const ShotEntry& sh = shots[i];
    std::vector<std::string> delta = sh.spec.options;
    const ShotFrames sf = resolve_shot_frames(sh, cli_ff, cli_lf, ff_key, lf_key, i, shots.size());
    const int ctx_n = context_frames[i];
    const bool has_context = ctx_n > 0 && !prev_context.video.empty();
    if (!ff_key.empty()) {
      const std::string ff = has_context ? "off"
                             : sf.chains_prev ? (prev_last_frame.empty() ? "off" : prev_last_frame.string())
                                              : sf.first;
      delta.push_back(ff_key + "=" + ff);
    }
    if (uses_context && !ctx_video_key.empty() && !ctx_audio_key.empty()) {
      delta.push_back(ctx_video_key + "=" +
                      (has_context ? prev_context.video.string() + ":" + std::to_string(ctx_n) : std::string("off")));
      delta.push_back(ctx_audio_key + "=" +
                      (!has_context ? std::string("auto")
                       : prev_context.audio.empty() ? std::string("off")
                                                    : prev_context.audio.string()));
    }
    if (!lf_key.empty()) delta.push_back(lf_key + "=" + sf.last);
    engine.set(delta);

    const int eff_frames =
        (sh.spec.frames > 0 || sh.spec.seconds) ? resolve_frames_for_fps(sh.spec, shot_fps) : cli_default_frames;
    const RefBundle& eff_refs = sh.has_refs ? sh.refs : cli.refs;
    const LoadedRefs media = load_refs(eff_refs, eff_frames <= 0 ? 0 : eff_frames + 32);
    const std::uint64_t seed = sh.has_seed ? sh.spec.seed : (cli.spec.seed + i);
    const float cfg = sh.has_cfg ? sh.spec.cfg : cli.spec.cfg;
    const std::string& pneg = sh.spec.prompt_neg.empty() ? cli.spec.prompt_neg : sh.spec.prompt_neg;
    const h3_inputs inputs = build_inputs(media.guide_views, media.sheet_views, media.audio_views, sh.spec.prompt,
                                          final_w, final_h, eff_frames, seed, pneg, cfg);
    bool had_preview = false;
    const std::string label = "shot_" + std::to_string(i + 1) + "_" + std::to_string(shots.size());
    const h3_outputs out = render_with_hud(engine, inputs, label, cli.preview_scale, detach, had_preview);
    final_w = out.width;
    final_h = out.height;

    const fs::path shot_mp4 = tmp_dir / (label + ".mp4");
    h3_output_spec out_spec_v{};
    h3_get_output_spec(engine.handle, &out_spec_v);
    const double out_fps = out_spec_v.fps > 0.f ? double(out_spec_v.fps) : shot_fps;
    const TrimmedShot kept = trim_context_overlap(out, has_context ? ctx_n : 0);
    total_frames += kept.view.frame_count;
    engine::write_clip(kept.view, shot_mp4, cli.spec.video_encode, out_fps);
    shot_mp4s.push_back(shot_mp4);

    prev_context = {};
    const int next_ctx = i + 1 < shots.size() ? context_frames[i + 1] : 0;
    if (next_ctx > 0) prev_context = write_shot_context(out, next_ctx, out_fps, tmp_dir / label, cli.spec.video_encode);

    if (out.frames && out.frame_count > 0) {
      prev_last_frame = tmp_dir / (label + "_last.png");
      h3_outputs last_view = out;
      last_view.frames = out.frames + std::size_t(out.frame_count - 1) * out.width * out.height * 3;
      last_view.frame_count = 1;
      engine::write_image(last_view, prev_last_frame);
    }
    log("shot", std::string("i=") + std::to_string(i + 1) + "/" + std::to_string(shots.size()) +
                    " frames=" + std::to_string(out.frame_count) + " encode_ms=" + std::to_string(out.encode_ms) +
                    " sample_ms=" + std::to_string(out.sample_ms) + " decode_ms=" + std::to_string(out.decode_ms));
  }

  output_name::Fields fields;
  fields.prompt = shots[0].spec.prompt;
  fields.model = meta.model;
  fields.quant = meta.quant;
  fields.seed = cli.spec.seed;
  fields.width = final_w;
  fields.height = final_h;
  fields.frames = total_frames;
  auto reserved = output_name::reserve(out_spec, fields);
  engine::concat_clips(shot_mp4s, reserved.path(), cli.spec.video_encode);
  reserved.commit();
  log("saved", reserved.path().string());
}

}

namespace render {

// --vsr recavsr: once the render has written -o and freed its engine (H3 and ReCaVSR do not fit on one card
// together), upscale that file to <stem>_4k.mp4 with `tela vsr`.
void run_vsr(const RenderCli& cli) {
  const std::string ext = parse::ascii_lower(cli.output.extension().string());
  if (cli.output.empty() || ext != ".mp4")
    usage("--vsr needs an explicit -o <file>.mp4 to upscale");
  const fs::path out = fs::path(cli.output).replace_filename(cli.output.stem().string() + "_4k.mp4");
  std::vector<std::string> args = {"--in", cli.output.string(), "-o", out.string(), "--scale",
                                    std::to_string(cli.vsr_scale)};
  if (cli.fps48) args.push_back("--fps48");
  if (cli.hdr) args.push_back("--hdr");
  vsr::run(args);
}

int run(const std::vector<std::string>& args) {
  const RenderCli cli = parse_args(args);
  if (cli.dry_run) {
    run_dry_run(cli);
    return 0;
  }
  if (!cli.vsr.empty() && (cli.output.empty() || !cli.request.empty()))
    usage("--vsr needs an explicit -o <file>.mp4 (and no --request)");
  if ((cli.fps48 || cli.hdr) && cli.vsr.empty()) usage("--fps48 / --hdr apply to the --vsr pass: add --vsr recavsr");
  if (!cli.request.empty()) run_request(cli);
  else if (!cli.shots.empty()) run_shots(cli);
  else run_clips(cli);
  if (!cli.vsr.empty()) run_vsr(cli);
  return 0;
}

}

}
