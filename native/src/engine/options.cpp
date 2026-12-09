#include "engine/options.h"

#include "core/os.h"
#include "core/parse.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace h3::engine {
namespace {

using parse::ascii_lower;
using parse::fail;
using parse::named;
using parse::number;
using parse::positive;
using parse::set_path;
using parse::split;
using parse::split_pair;
using parse::toggle;
using parse::trim;
using parse::budget_bytes;

void apply_lora(Options& opts, std::string_view key, std::string_view value, bool& has_loras) {
  const std::string low = ascii_lower(value);
  if (low == "none" || low == "off") {
    opts.loras.clear();
    opts.auto_preset_lora_count = 0;
    std::erase_if(opts.extra, [](const std::string& e) { return split_pair(e, true).key == "lora"; });
    has_loras = true;
    return;
  }
  const std::size_t sep = value.find_last_of("/\\");
  const std::size_t base_start = (sep == std::string_view::npos) ? 0 : sep + 1;
  const std::vector<std::string_view> tail = split(value.substr(base_start), ':');
  if (tail[0].empty() || tail.size() > 3) fail(key, value, "wanted file[:strength[:fold|branch|ref]]");
  const std::string_view path_sv = value.substr(0, base_start + tail[0].size());
  const float strength = (tail.size() > 1 && !tail[1].empty()) ? number<float>(key, value, tail[1]) : 1.f;
  if (tail.size() > 2 && ascii_lower(tail[2]) == "ref") {
    opts.extra.push_back("lora=" + std::string(value));
    return;
  }
  lora::File file{.path = std::filesystem::path(path_sv), .strength = strength};
  if (tail.size() > 2) file.apply = named(key, value, lora::apply_names, tail[2]);
  if (!has_loras) {
    opts.loras.clear();
    opts.auto_preset_lora_count = 0;
  }
  has_loras = true;
  opts.loras.push_back(file);
}

void apply_quant(Options& opts, std::string_view value) {
  const std::size_t eq = value.find('=');
  if (eq == std::string_view::npos || eq == 0 || eq + 1 == value.size() ||
      value.find('=', eq + 1) != std::string_view::npos)
    fail("quant", value, "wanted <part>=<type>");
  const std::string part = ascii_lower(value.substr(0, eq));
  const std::string type = ascii_lower(value.substr(eq + 1));

  static constexpr std::pair<std::string_view, std::pair<linear::Format, linear::Path>> k_dit[] = {
      {"bf16", {linear::Format::bf16, linear::Path::base}},
      {"int8", {linear::Format::int8, linear::Path::base}},
      {"w4a4", {linear::Format::int4, linear::Path::base}},
      {"w4a8", {linear::Format::int4, linear::Path::w4a8}},
      {"nvfp4", {linear::Format::nvfp4, linear::Path::base}},
      {"nvfp4a8", {linear::Format::nvfp4, linear::Path::w4a8}},
  };
  static constexpr std::pair<std::string_view, attn::Path> k_attn[] = {
      {"fp4", attn::Path::mma_fp4}, {"fp8", attn::Path::mma_fp8}, {"int8", attn::Path::mma_int8},
  };
  static constexpr std::pair<std::string_view, attn::Path> k_attn_dense[] = {
      {"f16", attn::Path::mma_int8_f16}, {"fp4", attn::Path::mma_fp4},
      {"fp8", attn::Path::mma_fp8}, {"int8", attn::Path::mma_int8},
  };

  if (part == "dit") {
    const auto [fmt, path] = named("quant", value, k_dit, type);
    opts.overrides.weights = fmt, opts.overrides.linear = path;
  } else if (part == "attn") {
    opts.overrides.dense = opts.overrides.sparse = named("quant", value, k_attn, type);
  } else if (part == "attn-dense") {
    opts.overrides.dense = named("quant", value, k_attn_dense, type);
  } else if (part == "attn-sparse") {
    opts.overrides.sparse = named("quant", value, k_attn, type);
  } else if (part == "text") {
    opts.text_quant = type;
    opts.has_explicit_text_quant = (type != "auto");
  } else {
    opts.extra.push_back("quant=" + std::string(value));
  }
}

void apply_pair(Options& opts, std::string_view pair, bool& has_loras) {
  auto [norm, value, has_eq] = split_pair(pair);
  if (norm == "reset") {
    if (value.empty() || value == "on" || value == "1" || value == "true") {
      opts = Options{};
      opts.has_reset = true;
      has_loras = false;
    } else {
      fail(norm, value, "on");
    }
    return;
  }
  if (norm == "preset") {
    opts.history.push_back({OptionEvent::Kind::preset_begin, {}});
    for (const auto& [line, p] : read_preset_lines(value)) {
      try {
        apply_pair(opts, p, has_loras);
      } catch (const std::runtime_error& error) {
        throw std::runtime_error(std::string(value) + ":" + std::to_string(line) + ": " + error.what());
      }
    }
    opts.history.push_back({OptionEvent::Kind::preset_end, {}});
    return;
  }
  const bool handled = apply_option(opts, norm, value, has_loras);
  std::string raw = has_eq ? (norm + "=" + std::string(value)) : std::move(norm);
  opts.history.push_back({OptionEvent::Kind::pair, handled ? std::move(raw) : raw});
  if (!handled) opts.extra.push_back(std::move(raw));
}

}

std::vector<std::pair<int, std::string>> read_preset_lines(std::string_view value) {
  const std::filesystem::path resolved = find_preset(value, os::executable_dir());
  std::ifstream file{resolved.empty() ? std::filesystem::path(value) : resolved};
  if (!file) fail("preset", value, "cannot read the file");
  std::vector<std::pair<int, std::string>> out;
  std::string text;
  for (int line = 1; std::getline(file, text); ++line) {
    if (line == 1 && text.starts_with("\xEF\xBB\xBF")) text.erase(0, 3);
    const std::string_view pair = trim(text);
    if (pair.empty() || pair.front() == '#') continue;
    if (pair.substr(0, pair.find('=')) == "preset") {
      throw std::runtime_error(std::string(value) + ":" + std::to_string(line) + ": preset=" + std::string(value) +
                               ": a preset cannot name a preset");
    }
    out.emplace_back(line, std::string(pair));
  }
  return out;
}

bool apply_option(Options& opts, std::string_view norm, std::string_view value, bool& has_loras) {
  if (norm == "checkpoint") { set_path(opts.checkpoint, norm, value); return true; }
  if (norm == "models") { set_path(opts.models, norm, value); opts.has_explicit_models = true; return true; }
  if (norm == "text-encoder") { set_path(opts.text_encoder, norm, value); opts.has_explicit_text_encoder = true; return true; }
  if (norm == "tokenizer") { set_path(opts.tokenizer, norm, value); return true; }
  if (norm == "act-scales") { set_path(opts.act_scales, norm, value); return true; }
  if (norm == "hessians") { set_path(opts.hessians, norm, value); return true; }
  if (norm == "capture-hessians") { set_path(opts.capture_hessians, norm, value); return true; }
  if (norm == "lora") { apply_lora(opts, norm, value, has_loras); return true; }
  if (norm == "format") {
    static constexpr std::pair<std::string_view, linear::Format> k_formats[] = {
        {"int4", linear::Format::int4}, {"int8", linear::Format::int8}, {"nvfp4", linear::Format::nvfp4},
    };
    opts.quantize_format = named(norm, value, k_formats, ascii_lower(value));
    return true;
  }
  if (norm == "hadamard") {
    static constexpr std::pair<std::string_view, bool> k_hadamard[] = {
        {"", true}, {"16", true}, {"on", true}, {"1", true}, {"true", true},
        {"none", false}, {"off", false}, {"0", false}, {"false", false},
    };
    opts.is_nvfp4_hadamard = named(norm, value, k_hadamard, ascii_lower(value));
    return true;
  }
  if (norm == "device") {
    opts.device = number<int>(norm, value, value);
    if (opts.device < 0) fail(norm, value, "must be 0 or more");
    return true;
  }
  if (norm == "encode-cache") { opts.is_cache = toggle(norm, value, false); return true; }
  if (norm == "preload-codecs") {
    opts.is_preload_codecs = toggle(norm, value);
    opts.has_explicit_preload_codecs = true;
    return true;
  }
  if (norm == "one-shot" || norm == "oneshot") {
    opts.is_oneshot = toggle(norm, value);
    return true;
  }
  if (norm == "vram-budget") {
    opts.vram_budget_bytes = budget_bytes(norm, value);
    opts.has_explicit_vram_budget = true;
    return true;
  }
  if (norm == "ram-budget") {
    opts.ram_budget_bytes = budget_bytes(norm, value);
    opts.has_explicit_ram_budget = true;
    return true;
  }
  if (norm == "spill-dir") {
    set_path(opts.spill_dir, norm, value);
    opts.has_explicit_spill_dir = true;
    return true;
  }
  if (norm == "gpu-limit") {
    opts.gpu_limit = parse::gpu_limit(norm, value);
    opts.has_explicit_gpu_limit = true;
    return true;
  }
  if (norm == "preview") {
    static constexpr std::pair<std::string_view, PreviewMode> k_preview[] = {
        {"auto", PreviewMode::auto_}, {"", PreviewMode::on}, {"on", PreviewMode::on}, {"1", PreviewMode::on},
        {"true", PreviewMode::on}, {"off", PreviewMode::off}, {"0", PreviewMode::off}, {"false", PreviewMode::off},
    };
    opts.preview = named(norm, value, k_preview, ascii_lower(value));
    return true;
  }
  if (norm == "residency") { opts.overrides.residency = named(norm, value, gpu::residency_names); return true; }
  if (norm == "cfg") {
    const float cfg = number<float>(norm, value, value);
    if (cfg < 0.f) fail(norm, value, "must be 0 or more");
    opts.cfg_scale = cfg;
    opts.has_explicit_cfg = true;
    return true;
  }
  if (norm == "prompt-neg") { opts.prompt_neg = std::string(value); return true; }
  if (norm == "quant") { apply_quant(opts, value); return true; }
  if (norm == "sampler") {
    if (value.empty()) fail(norm, value, "is empty");
    opts.sampler_name = ascii_lower(value);
    opts.has_explicit_sampler = true;
    return true;
  }
  if (norm == "steps") {
    opts.steps = number<int>(norm, value, value);
    if (opts.steps < 1) fail(norm, value, "must be 1 or more");
    return true;
  }
  if (norm == "megapixels") {
    opts.megapixels = positive<double>(norm, value, value);
    opts.has_explicit_megapixels = true;
    return true;
  }
  if (norm == "cuda-graph") {
    opts.cuda_graph = plan::parse_cuda_graph(norm, value);
    return true;
  }
  if (norm == "upscaler") {
    const std::string low = ascii_lower(value);
    if (low == "off" || low == "none") {
      opts.upscaler.reset();
    } else {
      opts.upscaler = parse_upscaler_spec(norm, value);
    }
    return true;
  }
  return false;
}

std::span<const OptionDef> option_defs() noexcept {
  static constexpr OptionDef k_defs[] = {
      {"reset", OptionKind::flag, HttpPolicy::deny},
      {"preset", OptionKind::host_path, HttpPolicy::deny},
      {"checkpoint", OptionKind::model_asset, HttpPolicy::bare_model_id, OptionRole::none, "diffusion_models"},
      {"models", OptionKind::host_path, HttpPolicy::deny},
      {"text-encoder", OptionKind::model_asset, HttpPolicy::deny, OptionRole::none, "text_encoders"},
      {"tokenizer", OptionKind::model_asset, HttpPolicy::deny, OptionRole::none, "text_encoders"},
      {"act-scales", OptionKind::host_path, HttpPolicy::deny},
      {"hessians", OptionKind::host_path, HttpPolicy::deny},
      {"capture-hessians", OptionKind::host_path, HttpPolicy::deny},
      {"lora", OptionKind::model_asset, HttpPolicy::deny, OptionRole::none, "loras", true},
      {"format", OptionKind::text, HttpPolicy::deny},
      {"hadamard", OptionKind::flag, HttpPolicy::deny},
      {"device", OptionKind::integer, HttpPolicy::deny},
      {"encode-cache", OptionKind::flag, HttpPolicy::deny},
      {"preload-codecs", OptionKind::flag, HttpPolicy::deny},
      {"one-shot", OptionKind::flag, HttpPolicy::deny},
      {"oneshot", OptionKind::flag, HttpPolicy::deny},
      {"vram-budget", OptionKind::text, HttpPolicy::deny},
      {"ram-budget", OptionKind::text, HttpPolicy::deny},
      {"spill-dir", OptionKind::host_path, HttpPolicy::deny},
      {"gpu-limit", OptionKind::integer, HttpPolicy::deny},
      {"preview", OptionKind::text, HttpPolicy::deny},
      {"residency", OptionKind::text, HttpPolicy::deny},
      {"cfg", OptionKind::number, HttpPolicy::allow},
      {"prompt-neg", OptionKind::text, HttpPolicy::allow},
      {"quant", OptionKind::text, HttpPolicy::deny, OptionRole::none, nullptr, true},
      {"sampler", OptionKind::text, HttpPolicy::allow},
      {"steps", OptionKind::integer, HttpPolicy::allow},
      {"megapixels", OptionKind::number, HttpPolicy::allow},
      {"cuda-graph", OptionKind::text, HttpPolicy::deny},
      {"upscaler", OptionKind::model_asset, HttpPolicy::bare_model_id, OptionRole::none, "diffusion_models", false,
       false, true},
  };
  return k_defs;
}

const OptionDef* find_option(std::string_view normalized_key, const Family* family) noexcept {
  for (const OptionDef& def : option_defs())
    if (def.key == normalized_key) return &def;
  if (family && family->options) {
    for (const OptionDef& def : family->options())
      if (def.key == normalized_key) return &def;
  }
  return nullptr;
}

const OptionDef* find_option_by_role(OptionRole role, const Family* family) noexcept {
  if (role == OptionRole::none) return nullptr;
  for (const OptionDef& def : option_defs())
    if (def.role == role) return &def;
  if (family && family->options) {
    for (const OptionDef& def : family->options())
      if (def.role == role) return &def;
  }
  return nullptr;
}

bool is_engine_option_key(std::string_view normalized_key) noexcept {
  return find_option(normalized_key, nullptr) != nullptr;
}

std::filesystem::path find_preset(std::string_view name, const std::filesystem::path& exe_dir) {
  namespace fs = std::filesystem;
  if (name.empty()) return {};
  std::error_code ec;
  const fs::path literal(name);
  if (fs::is_regular_file(literal, ec)) return fs::weakly_canonical(literal, ec);
  if (name.find('/') != std::string_view::npos || name.find('\\') != std::string_view::npos) return {};
  const std::string file = name.ends_with(".txt") ? std::string(name) : std::string(name) + ".txt";
  std::vector<fs::path> candidates;
  if (!exe_dir.empty()) {
    for (const char* rel : {"../presets", "presets", "../../presets", "../../native/presets"})
      candidates.push_back(exe_dir / rel / file);
  }
  candidates.push_back(fs::path("native/presets") / file);
  candidates.push_back(fs::path("presets") / file);
#ifdef H3_ASSETS_DIR
  candidates.push_back(fs::path(H3_ASSETS_DIR) / "../presets" / file);
#endif
  for (const fs::path& p : candidates) {
    if (fs::is_regular_file(p, ec)) return fs::weakly_canonical(p, ec);
  }
  return {};
}

std::filesystem::path find_default_preset(const std::filesystem::path& exe_dir) {
  return find_preset("default.txt", exe_dir);
}

void apply_env_defaults(Options& opts) {
  if (!opts.has_explicit_models) opts.models = parse::resolve_models_dir();
  if (!opts.has_explicit_vram_budget) opts.vram_budget_bytes = parse::default_vram_budget_bytes();
  if (!opts.has_explicit_ram_budget) opts.ram_budget_bytes = parse::default_ram_budget_bytes();
  if (!opts.has_explicit_spill_dir) opts.spill_dir = parse::default_spill_dir();
  if (!opts.has_explicit_gpu_limit) opts.gpu_limit = parse::default_gpu_limit();
  if (!opts.has_explicit_preload_codecs) opts.is_preload_codecs = parse::default_preload_codecs();
}

void apply_pairs(Options& opts, std::span<const std::string_view> pairs, bool& has_loras) {
  for (const std::string_view pair : pairs) apply_pair(opts, pair, has_loras);
}

void dedupe_auto_preset_loras(std::vector<lora::File>& loras, std::size_t& auto_preset_lora_count) {
  const std::size_t preset_n = std::min(auto_preset_lora_count, loras.size());
  auto same_file = [](const std::filesystem::path& a, const std::filesystem::path& b) {
    if (a.empty() || b.empty()) return false;
    if (a == b) return true;
    std::error_code ec;
    if (std::filesystem::equivalent(a, b, ec) && !ec) return true;
    return a.lexically_normal() == b.lexically_normal();
  };
  std::size_t write = 0;
  for (std::size_t i = 0; i < preset_n; ++i) {
    bool overridden = false;
    for (std::size_t j = preset_n; j < loras.size(); ++j) {
      if (same_file(loras[i].path, loras[j].path)) {
        overridden = true;
        break;
      }
    }
    if (!overridden) {
      if (write != i) loras[write] = std::move(loras[i]);
      ++write;
    }
  }
  if (write < preset_n) {
    loras.erase(loras.begin() + static_cast<std::ptrdiff_t>(write),
                loras.begin() + static_cast<std::ptrdiff_t>(preset_n));
  }
  auto_preset_lora_count = write;
}

Options parse(std::span<const std::string_view> pairs, Options base) {
  if (!pairs.empty() && !base.history.empty()) base.history.push_back({OptionEvent::Kind::call_break, {}});
  bool has_loras = false;
  apply_pairs(base, pairs, has_loras);
  return base;
}

UpscalerSpec parse_upscaler_spec(std::string_view key, std::string_view value) {
  if (value.empty()) fail(key, value, "wanted <name|path|off>[:x1|:x2|:x2.25|:x4][:creativity=0..8][:tile=px][:overlap=0..0.49]");
  const std::size_t sep = value.find_last_of("/\\");
  const std::size_t base_start = (sep == std::string_view::npos) ? 0 : sep + 1;
  const std::vector<std::string_view> tail = split(value.substr(base_start), ':');
  if (tail.empty() || tail[0].empty())
    fail(key, value, "missing upscaler checkpoint before ':'");

  UpscalerSpec spec;
  spec.checkpoint = std::filesystem::path(value.substr(0, base_start + tail[0].size()));

  for (std::size_t i = 1; i < tail.size(); ++i) {
    const std::string_view tok = tail[i];
    if (tok.empty()) fail(key, value, "empty modifier after ':'");
    const std::string low = ascii_lower(tok);
    if (low == "x1" || low == "x2" || low == "x2.25" || low == "x4") {
      if (spec.scale) fail(key, value, "duplicate scale modifier");
      if (low == "x1") spec.scale = 1.0f;
      else if (low == "x2") spec.scale = 2.0f;
      else if (low == "x2.25") spec.scale = 2.25f;
      else spec.scale = 4.0f;
      continue;
    }
    const std::size_t eq = tok.find('=');
    if (eq == std::string_view::npos || eq == 0 || eq + 1 == tok.size())
      fail(key, value, "unknown modifier '" + std::string(tok) + "' (expected x1|x2|x2.25|x4|creativity=|tile=|overlap=)");
    const std::string mk = ascii_lower(tok.substr(0, eq));
    const std::string_view mv = tok.substr(eq + 1);
    if (mk == "creativity") {
      if (spec.creativity) fail(key, value, "duplicate creativity modifier");
      const int c = number<int>(key, value, mv);
      if (c < 0 || c > 8) fail(key, value, "creativity must be in 0..8");
      spec.creativity = c;
    } else if (mk == "tile") {
      if (spec.tile_size) fail(key, value, "duplicate tile modifier");
      const int ts = number<int>(key, value, mv);
      if (ts <= 0 || (ts % 16) != 0) fail(key, value, "tile must be a positive multiple of 16");
      spec.tile_size = ts;
    } else if (mk == "overlap") {
      if (spec.overlap) fail(key, value, "duplicate overlap modifier");
      const float ov = number<float>(key, value, mv);
      if (!std::isfinite(ov) || ov < 0.0f || ov >= 0.5f) fail(key, value, "overlap must lie in [0.0, 0.5)");
      spec.overlap = ov;
    } else if (mk == "vae") {
      if (!spec.vae.empty()) fail(key, value, "duplicate vae modifier");
      spec.vae = std::filesystem::path(mv);
    } else {
      fail(key, value, "unknown modifier '" + mk + "' (expected x1|x2|x2.25|x4|creativity=|tile=|overlap=|vae=)");
    }
  }
  return spec;
}

gpu::Profile pick_profile(const gpu::Facts& facts, const Options& opts) {
  return gpu::pick(facts, opts.overrides);
}

}
