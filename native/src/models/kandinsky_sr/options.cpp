#include "models/kandinsky_sr/options.h"

#include "core/parse.h"
#include "core/safetensors.h"
#include "models/kandinsky_sr/config.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace h3::models::kandinsky_sr {
namespace {

namespace fs = std::filesystem;

using parse::ascii_lower;
using parse::fail;
using parse::named;
using parse::number;
using parse::set_path;
using parse::split_pair;

constexpr std::array<float, 9> k_creativity_x1 = {0.005f, 0.015f, 0.025f, 0.035f, 0.05f,
                                                  0.07f,  0.086f, 0.10f,  0.118f};
constexpr std::array<float, 9> k_creativity_x2 = {0.07f, 0.086f, 0.118f, 0.134f, 0.15f,
                                                  0.18f, 0.21f,  0.27f,  0.30f};
constexpr std::array<float, 9> k_creativity_x4 = {0.17f, 0.1885f, 0.207f, 0.2255f, 0.244f,
                                                  0.278f, 0.312f, 0.346f, 0.38f};

constexpr std::array<float, 26> k_default_baked_26 = {
    0.005f, 0.01f,  0.015f, 0.02f,  0.025f, 0.035f, 0.05f,  0.07f, 0.086f,
    0.1f,   0.118f, 0.134f, 0.15f,  0.17f,  0.18f,  0.1885f, 0.207f, 0.21f,
    0.2255f, 0.244f, 0.27f,  0.278f, 0.3f,   0.312f, 0.346f, 0.38f,
};

constexpr std::array<float, 19> k_default_baked_19 = {
    0.05f,  0.07f,  0.086f, 0.118f, 0.134f, 0.15f, 0.17f,  0.18f,  0.1885f, 0.207f,
    0.21f,  0.2255f, 0.244f, 0.27f,  0.278f, 0.3f,  0.312f, 0.346f, 0.38f,
};

std::string detect_key_prefix(const Safetensors& ckpt) {
  static constexpr std::string_view k_prefixes[] = {"", "model.diffusion_model.", "diffusion_model."};
  for (std::string_view pfx : k_prefixes) {
    if (ckpt.has(std::string(pfx) + "visual_transformer_blocks.0.self_attention.to_query.weight"))
      return std::string(pfx);
  }
  return {};
}

bool has_any_text_blocks(const Safetensors& ckpt, std::string_view pfx) {
  const std::string probe = std::string(pfx) + "text_transformer_blocks.0.";
  for (const std::string& name : ckpt.names()) {
    if (name.starts_with(probe)) return true;
  }
  return false;
}

std::optional<nlohmann::json> load_transformer_config_json(const Safetensors& ckpt) {
  const auto& meta = ckpt.metadata();
  if (const auto it = meta.find("kandinsky-imagesr.transformer_config"); it != meta.end()) {
    const nlohmann::json j = nlohmann::json::parse(it->second, nullptr, false);
    if (!j.is_discarded() && j.is_object()) return j;
  }
  if (const auto it = meta.find("architecture"); it != meta.end()) {
    const nlohmann::json j = nlohmann::json::parse(it->second, nullptr, false);
    if (!j.is_discarded() && j.is_object()) return j;
  }
  const fs::path sibling = ckpt.config_dir() / "config.json";
  std::error_code ec;
  if (!sibling.empty() && fs::is_regular_file(sibling, ec) && !ec) {
    std::ifstream f(sibling);
    if (f) {
      const nlohmann::json j = nlohmann::json::parse(f, nullptr, false);
      if (!j.is_discarded() && j.is_object()) return j;
    }
  }
  return std::nullopt;
}

void parse_baked_timesteps(const Safetensors& ckpt, const std::optional<nlohmann::json>& cfg_json,
                           ArchConfig& arch) {
  auto read_arr = [&](const nlohmann::json& arr) {
    if (!arr.is_array()) return false;
    std::vector<float> out;
    out.reserve(arr.size());
    for (const auto& item : arr) {
      if (!item.is_number()) return false;
      const float v = item.get<float>();
      if (!std::isfinite(v) || !(v > 0.f && v < 1.f))
        throw parse::ValidationError("kandinsky_sr: baked_timesteps contains value outside (0, 1)");
      out.push_back(v);
    }
    if (static_cast<int>(out.size()) != arch.baked_steps)
      throw parse::ValidationError("kandinsky_sr: baked_timesteps count (" + std::to_string(out.size()) +
                                   ") != time_embed_table rows (" + std::to_string(arch.baked_steps) + ")");
    arch.baked_timesteps = std::move(out);
    return true;
  };

  if (const auto it = ckpt.metadata().find("baked_timesteps"); it != ckpt.metadata().end()) {
    const nlohmann::json j = nlohmann::json::parse(it->second, nullptr, false);
    if (!j.is_discarded() && read_arr(j)) return;
    throw parse::ValidationError("kandinsky_sr: invalid __metadata__['baked_timesteps'] JSON");
  }
  if (cfg_json && cfg_json->contains("baked_timesteps") && read_arr((*cfg_json)["baked_timesteps"])) return;

  if (arch.baked_steps == static_cast<int>(k_default_baked_26.size())) {
    arch.baked_timesteps.assign(k_default_baked_26.begin(), k_default_baked_26.end());
    return;
  }
  if (arch.baked_steps == static_cast<int>(k_default_baked_19.size())) {
    arch.baked_timesteps.assign(k_default_baked_19.begin(), k_default_baked_19.end());
    return;
  }
  throw parse::ValidationError("kandinsky_sr: missing baked_timesteps metadata for " +
                               std::to_string(arch.baked_steps) + "-row time_embed_table");
}

bool is_valid_2d_scale(float s) noexcept {
  return std::abs(s - 1.f) < 1e-5f || std::abs(s - 2.f) < 1e-5f || std::abs(s - 4.f) < 1e-5f;
}

bool is_valid_3d_scale(float s) noexcept {
  return std::abs(s - 2.f) < 1e-5f || std::abs(s - 2.25f) < 1e-5f || std::abs(s - 4.f) < 1e-5f;
}

bool is_readable_safetensors_file(const fs::path& p) {
  std::error_code ec;
  return !p.empty() && fs::is_regular_file(p, ec) && !ec;
}

std::optional<fs::path> probe_adjacent_flux_vae_from(const fs::path& ckpt) {
  if (ckpt.empty()) return std::nullopt;
  const fs::path dir = ckpt.parent_path();
  const fs::path parent = dir.parent_path();
  const fs::path grand = parent.parent_path();
  const std::array<fs::path, 8> candidates = {
      dir / "vae" / "diffusion_pytorch_model.safetensors",
      parent / "vae" / "diffusion_pytorch_model.safetensors",
      dir / "ae.safetensors",
      parent / "ae.safetensors",
      parent / "Kandinsky-ImageSR-2.0" / "vae" / "diffusion_pytorch_model.safetensors",
      grand / "Kandinsky-ImageSR-2.0" / "vae" / "diffusion_pytorch_model.safetensors",
      parent / "vae" / "ae.safetensors",
      grand / "vae" / "ae.safetensors",
  };
  for (const fs::path& cand : candidates) {
    if (is_readable_safetensors_file(cand)) return cand;
  }
  return std::nullopt;
}

std::optional<fs::path> probe_adjacent_flux_vae(const fs::path& ckpt) {
  if (auto hit = probe_adjacent_flux_vae_from(ckpt)) return hit;
  std::error_code ec;
  const fs::path canon = fs::weakly_canonical(ckpt, ec);
  if (!ec && canon != ckpt) return probe_adjacent_flux_vae_from(canon);
  return std::nullopt;
}

}

std::optional<ArchConfig> probe_arch(const Safetensors& ckpt) {
  const std::string pfx = detect_key_prefix(ckpt);
  if (pfx.empty() && !ckpt.has("visual_transformer_blocks.0.self_attention.to_query.weight"))
    return std::nullopt;
  if (has_any_text_blocks(ckpt, pfx)) return std::nullopt;

  const auto k = [&](std::string_view rel) { return pfx + std::string(rel); };
  const bool has_2d_tables = ckpt.has(k("time_embed_table")) && ckpt.has(k("visual_transformer_blocks.0.xattn_bias_table"));
  const bool has_3d_keys = ckpt.has(k("time_embeddings.timestep_embedder.linear_1.weight")) && ckpt.has(k("pooled_bias"));
  if (!has_2d_tables && !has_3d_keys) return std::nullopt;

  ArchConfig arch;
  arch.key_prefix = pfx;
  arch.variant = has_2d_tables ? Variant::image_2d : Variant::video_3d;

  const TensorView& q_w = ckpt.at(k("visual_transformer_blocks.0.self_attention.to_query.weight"));
  if (q_w.shape.size() != 2 || q_w.shape[0] <= 0 || q_w.shape[0] != q_w.shape[1])
    throw parse::ValidationError("kandinsky_sr: invalid to_query.weight shape " + format_shape(q_w.shape));
  arch.hidden = static_cast<int>(q_w.shape[0]);

  if (!ckpt.has(k("visual_transformer_blocks.0.self_attention.query_norm.weight")))
    throw parse::ValidationError("kandinsky_sr: missing query_norm.weight");
  const TensorView& qn = ckpt.at(k("visual_transformer_blocks.0.self_attention.query_norm.weight"));
  if (qn.shape.size() != 1 || qn.shape[0] <= 0)
    throw parse::ValidationError("kandinsky_sr: invalid query_norm.weight shape " + format_shape(qn.shape));
  arch.head_dim = static_cast<int>(qn.shape[0]);
  if (arch.hidden % arch.head_dim != 0)
    throw parse::ValidationError("kandinsky_sr: hidden (" + std::to_string(arch.hidden) +
                                 ") not divisible by head_dim (" + std::to_string(arch.head_dim) + ")");
  arch.heads = arch.hidden / arch.head_dim;

  const std::string ff_in_2d = k("visual_transformer_blocks.0.feed_forward.in_layer.weight");
  const std::string ff_in_3d = k("visual_transformer_blocks.0.feed_forward.net.0.proj.weight");
  const TensorView* ff_w = ckpt.has(ff_in_2d) ? &ckpt.at(ff_in_2d) : (ckpt.has(ff_in_3d) ? &ckpt.at(ff_in_3d) : nullptr);
  if (!ff_w || ff_w->shape.size() != 2 || ff_w->shape[1] != arch.hidden || ff_w->shape[0] <= 0)
    throw parse::ValidationError("kandinsky_sr: missing or invalid feed_forward input weight");
  arch.ffn = static_cast<int>(ff_w->shape[0]);

  if (!ckpt.has(k("visual_embeddings.in_layer.weight")) || !ckpt.has(k("out_layer.out_layer.weight")))
    throw parse::ValidationError("kandinsky_sr: missing visual_embeddings.in_layer or out_layer.out_layer");
  const TensorView& emb_w = ckpt.at(k("visual_embeddings.in_layer.weight"));
  const TensorView& out_w = ckpt.at(k("out_layer.out_layer.weight"));
  if (emb_w.shape.size() != 2 || emb_w.shape[0] != arch.hidden || out_w.shape.size() != 2 ||
      out_w.shape[1] != arch.hidden)
    throw parse::ValidationError("kandinsky_sr: invalid visual_embeddings or out_layer shape");
  arch.in_channels = static_cast<int>(emb_w.shape[1]);
  arch.out_channels = static_cast<int>(out_w.shape[0]);

  int depth = 0;
  while (depth < 256 && ckpt.has(k("visual_transformer_blocks." + std::to_string(depth) + ".self_attention.to_query.weight")))
    ++depth;
  if (depth <= 0) throw parse::ValidationError("kandinsky_sr: zero visual_transformer_blocks found");
  arch.depth = depth;

  const auto cfg_json = load_transformer_config_json(ckpt);
  if (cfg_json) {
    if (cfg_json->contains("visual_cond") && (*cfg_json)["visual_cond"].is_boolean())
      arch.visual_cond = (*cfg_json)["visual_cond"].get<bool>();
    if (cfg_json->contains("baked_latent_size") && (*cfg_json)["baked_latent_size"].is_number_integer())
      arch.baked_latent_size = (*cfg_json)["baked_latent_size"].get<int>();
    if (cfg_json->contains("axes_dims") && (*cfg_json)["axes_dims"].is_array() && (*cfg_json)["axes_dims"].size() == 3) {
      for (int i = 0; i < 3; ++i) arch.rope_axes[i] = (*cfg_json)["axes_dims"][i].get<int>();
    }
    if (cfg_json->contains("patch_size") && (*cfg_json)["patch_size"].is_array() && (*cfg_json)["patch_size"].size() == 3) {
      arch.patch_h = (*cfg_json)["patch_size"][1].get<int>();
      arch.patch_w = (*cfg_json)["patch_size"][2].get<int>();
    }
  } else if (arch.head_dim == 64) {
    arch.rope_axes[0] = 16;
    arch.rope_axes[1] = 24;
    arch.rope_axes[2] = 24;
  }

  if (arch.rope_axes[0] + arch.rope_axes[1] + arch.rope_axes[2] != arch.head_dim)
    throw parse::ValidationError("kandinsky_sr: sum(rope_axes) != head_dim");
  if ((arch.rope_axes[0] & 1) || (arch.rope_axes[1] & 1) || (arch.rope_axes[2] & 1))
    throw parse::ValidationError("kandinsky_sr: rope_axes entries must be even");

  if (arch.variant == Variant::image_2d) {
    if (arch.visual_cond || arch.in_channels != 64 || arch.out_channels != 64)
      throw parse::ValidationError("kandinsky_sr: 2D ImageSR requires visual_cond=false and in/out_channels=64 (got " +
                                   std::to_string(arch.in_channels) + "/" + std::to_string(arch.out_channels) + ")");
    arch.latent_channels = 16;
    const TensorView& tet = ckpt.at(k("time_embed_table"));
    if (tet.shape.size() != 2 || tet.shape[0] <= 0 || tet.shape[1] <= 0)
      throw parse::ValidationError("kandinsky_sr: invalid time_embed_table shape " + format_shape(tet.shape));
    arch.baked_steps = static_cast<int>(tet.shape[0]);
    arch.time_dim = static_cast<int>(tet.shape[1]);

    const bool has_baked_mod = ckpt.has(k("visual_transformer_blocks.0.visual_modulation_table"));
    const bool has_mod_mlp = ckpt.has(k("visual_transformer_blocks.0.visual_modulation.out_layer.weight"));
    if (has_baked_mod) {
      arch.mod = ModSource::baked_table;
      const TensorView& mt = ckpt.at(k("visual_transformer_blocks.0.visual_modulation_table"));
      if (mt.shape.size() != 2 || mt.shape[0] != arch.baked_steps || mt.shape[1] != 6 * arch.hidden)
        throw parse::ValidationError("kandinsky_sr: invalid visual_modulation_table shape " + format_shape(mt.shape));
    } else if (has_mod_mlp) {
      arch.mod = ModSource::table_mlp;
      const TensorView& mw = ckpt.at(k("visual_transformer_blocks.0.visual_modulation.out_layer.weight"));
      if (mw.shape.size() != 2 || mw.shape[0] != 9 * arch.hidden || mw.shape[1] != arch.time_dim)
        throw parse::ValidationError("kandinsky_sr: invalid visual_modulation.out_layer.weight shape " +
                                     format_shape(mw.shape));
    } else {
      throw parse::ValidationError("kandinsky_sr: missing visual_modulation_table or visual_modulation.out_layer");
    }

    if (!ckpt.has(k("out_layer.modulation.out_layer.weight")))
      throw parse::ValidationError("kandinsky_sr: missing out_layer.modulation.out_layer.weight");
    parse_baked_timesteps(ckpt, cfg_json, arch);
  } else {
    if (arch.out_channels != 640)
      throw parse::ValidationError("kandinsky_sr: 3D VSR requires out_layer.out_layer.weight out_dim=640 (got " +
                                   std::to_string(arch.out_channels) + ")");
    arch.mod = ModSource::live_time_mlp;
    arch.latent_channels = 64;
    const TensorView& te1 = ckpt.at(k("time_embeddings.timestep_embedder.linear_1.weight"));
    if (te1.shape.size() == 2) arch.time_dim = static_cast<int>(te1.shape[0]);
  }
  return arch;
}

ArchConfig load_arch(const Safetensors& ckpt) {
  auto arch = probe_arch(ckpt);
  if (!arch) throw parse::ValidationError(ckpt.path().string() + ": not a Kandinsky SR 2.0 checkpoint");
  return *arch;
}

int resolve_timestep_index(const ArchConfig& arch, float scale, std::optional<int> creativity,
                           std::optional<float> explicit_timestep, float& out_timestep) {
  if (creativity && explicit_timestep)
    throw parse::ValidationError("kandinsky_sr: --sr-creativity and --sr-timestep are mutually exclusive");
  float t = 0.0f;
  if (explicit_timestep) {
    t = *explicit_timestep;
  } else {
    const int level = creativity.value_or(4);
    if (level < 0 || level > 8)
      throw parse::ValidationError("kandinsky_sr: --sr-creativity must be in 0..8");
    if (std::abs(scale - 1.f) < 1e-5f) t = k_creativity_x1[static_cast<std::size_t>(level)];
    else if (std::abs(scale - 2.f) < 1e-5f) t = k_creativity_x2[static_cast<std::size_t>(level)];
    else if (std::abs(scale - 4.f) < 1e-5f) t = k_creativity_x4[static_cast<std::size_t>(level)];
    else throw parse::ValidationError("kandinsky_sr: 2D ImageSR supports --sr-scale 1, 2, or 4");
  }
  if (!std::isfinite(t) || !(t > 0.f && t < 1.f))
    throw parse::ValidationError("kandinsky_sr: timestep must lie in (0, 1)");
  int best_idx = -1;
  float best_dist = std::numeric_limits<float>::infinity();
  for (int i = 0; i < static_cast<int>(arch.baked_timesteps.size()); ++i) {
    const float d = std::abs(arch.baked_timesteps[static_cast<std::size_t>(i)] - t);
    if (d < best_dist) {
      best_dist = d;
      best_idx = i;
    }
  }
  if (best_idx < 0 || best_dist > 1e-5f) {
    throw parse::ValidationError("kandinsky_sr: timestep " + std::to_string(t) +
                                 " is not present in checkpoint baked_timesteps");
  }
  out_timestep = arch.baked_timesteps[static_cast<std::size_t>(best_idx)];
  return best_idx;
}

std::span<const engine::OptionDef> option_defs() noexcept {
  static constexpr engine::OptionDef k_defs[] = {
      {"sr-vae", engine::OptionKind::model_asset, engine::HttpPolicy::deny, engine::OptionRole::none, "vae"},
      {"sr-upscaler", engine::OptionKind::model_asset, engine::HttpPolicy::deny, engine::OptionRole::none,
       "upscale_models"},
      {"sr-scale", engine::OptionKind::number, engine::HttpPolicy::allow, engine::OptionRole::none, nullptr},
      {"sr-creativity", engine::OptionKind::integer, engine::HttpPolicy::allow, engine::OptionRole::none, nullptr},
      {"sr-timestep", engine::OptionKind::number, engine::HttpPolicy::allow, engine::OptionRole::none, nullptr},
      {"sr-tile-size", engine::OptionKind::integer, engine::HttpPolicy::allow, engine::OptionRole::none, nullptr},
      {"sr-overlap", engine::OptionKind::number, engine::HttpPolicy::allow, engine::OptionRole::none, nullptr},
      {"sr-attn", engine::OptionKind::text, engine::HttpPolicy::allow, engine::OptionRole::none, nullptr},
      {"sr-stitch", engine::OptionKind::text, engine::HttpPolicy::allow, engine::OptionRole::none, nullptr},
  };
  return k_defs;
}

Options parse_sr(const engine::Options& base) {
  Options opts;
  if (base.upscaler) {
    if (!base.upscaler->vae.empty()) opts.vae = base.upscaler->vae;
    if (base.upscaler->scale) {
      opts.scale = *base.upscaler->scale;
      opts.has_explicit_scale = true;
    }
    if (base.upscaler->creativity) opts.creativity = base.upscaler->creativity;
    if (base.upscaler->tile_size) {
      opts.tile_size = *base.upscaler->tile_size;
      opts.has_explicit_tile_size = true;
    }
    if (base.upscaler->overlap) opts.overlap = *base.upscaler->overlap;
  }
  static constexpr std::pair<std::string_view, AttnOption> k_attn_names[] = {
      {"auto", AttnOption::auto_},
      {"dense", AttnOption::dense},
      {"nabla", AttnOption::nabla},
  };
  static constexpr std::pair<std::string_view, StitchMode> k_stitch_names[] = {
      {"pixel", StitchMode::pixel},
      {"latent", StitchMode::latent},
  };

  for (const std::string& raw : base.extra) {
    const auto [key, value, has_eq] = split_pair(raw, true);
    if (key == "sr-vae") {
      set_path(opts.vae, key, value);
    } else if (key == "sr-upscaler") {
      set_path(opts.upscaler_3d, key, value);
    } else if (key == "sr-scale") {
      opts.scale = number<float>(key, value, value);
      opts.has_explicit_scale = true;
    } else if (key == "sr-creativity") {
      const int c = number<int>(key, value, value);
      if (c < 0 || c > 8) fail(key, value, "must be an integer in 0..8");
      opts.creativity = c;
    } else if (key == "sr-timestep") {
      const float t = number<float>(key, value, value);
      if (!std::isfinite(t) || !(t > 0.f && t < 1.f)) fail(key, value, "must lie in (0, 1)");
      opts.timestep = t;
    } else if (key == "sr-tile-size") {
      const int ts = number<int>(key, value, value);
      if (ts <= 0 || (ts % 16) != 0) fail(key, value, "must be a positive multiple of 16");
      opts.tile_size = ts;
      opts.has_explicit_tile_size = true;
    } else if (key == "sr-overlap") {
      const float ov = number<float>(key, value, value);
      if (!std::isfinite(ov) || ov < 0.f || ov >= 0.5f) fail(key, value, "must lie in [0.0, 0.5)");
      opts.overlap = ov;
    } else if (key == "sr-attn") {
      opts.attn = named(key, value, k_attn_names, ascii_lower(value));
    } else if (key == "sr-stitch") {
      opts.stitch = named(key, value, k_stitch_names, ascii_lower(value));
    } else {
      throw parse::ValidationError("kandinsky_sr: unknown option '" + key + "'");
    }
  }
  return opts;
}

fs::path resolve_vae_path(const Options& sr_opts, const engine::Options& base, const ArchConfig& arch) {
  const auto roots = parse::model_search_roots(base.has_explicit_models ? base.models : fs::path{});
  if (!sr_opts.vae.empty()) {
    return parse::resolve_model(sr_opts.vae, "vae", roots, "sr-vae");
  }
  if (arch.variant == Variant::image_2d) {
    if (const auto adj = probe_adjacent_flux_vae(base.checkpoint)) return *adj;
    for (const char* name : {"ae.safetensors", "flux_vae.safetensors", "flux1_vae.safetensors"}) {
      try {
        return parse::resolve_model(fs::path(name), "vae", roots, "sr-vae");
      } catch (...) {}
    }
    throw parse::ValidationError(
        "kandinsky_sr: FLUX.1 2D VAE not found (pass --sr-vae <path> or place vae/diffusion_pytorch_model.safetensors "
        "adjacent to checkpoint or ae.safetensors under models/vae/)");
  }
  throw parse::ValidationError("kandinsky_sr: 3D Video SR (Phase 2) is not yet enabled in this build");
}

void validate_against_arch(const Options& sr_opts, const engine::Options& base, const ArchConfig& arch) {
  if (!base.loras.empty())
    throw parse::ValidationError("kandinsky_sr: --lora is not supported");
  if (base.has_explicit_cfg && base.cfg_scale > 1.0f)
    throw parse::ValidationError("kandinsky_sr: --cfg > 1.0 is not supported (prompt-free 1-step SR)");
  if (!base.text_encoder.empty())
    throw parse::ValidationError("kandinsky_sr: --text-encoder is not supported (zero-text-encoder model)");
  if (base.overrides.weights.has_value()) {
    const linear::Format fmt = *base.overrides.weights;
    if (fmt != linear::Format::bf16 && fmt != linear::Format::int8)
      throw parse::ValidationError("kandinsky_sr: --quant dit supports only bf16 or int8");
  }
  if (base.overrides.linear.has_value() && *base.overrides.linear != linear::Path::base)
    throw parse::ValidationError("kandinsky_sr: w4a8 linear path is not supported");
  if (sr_opts.creativity && sr_opts.timestep)
    throw parse::ValidationError("kandinsky_sr: --sr-creativity and --sr-timestep are mutually exclusive");
  if (sr_opts.overlap < 0.f || sr_opts.overlap >= 0.5f)
    throw parse::ValidationError("kandinsky_sr: --sr-overlap must lie in [0.0, 0.5)");

  if (arch.variant == Variant::image_2d) {
    if (sr_opts.attn == AttnOption::nabla)
      throw parse::ValidationError("kandinsky_sr: --sr-attn nabla is only supported on 3D VSR checkpoints");
    if (!is_valid_2d_scale(sr_opts.scale))
      throw parse::ValidationError("kandinsky_sr: 2D ImageSR requires --sr-scale 1, 2, or 4");
    const int scale_i = static_cast<int>(std::lround(sr_opts.scale));
    const int expected_tile = arch.baked_latent_size * 8;
    const int tile = sr_opts.has_explicit_tile_size ? sr_opts.tile_size : expected_tile;
    if (tile <= 0 || (tile % 16) != 0 || (tile % scale_i) != 0)
      throw parse::ValidationError("kandinsky_sr: --sr-tile-size must be positive and divisible by 16 and scale");
    if (arch.baked_steps > 0 && tile != expected_tile)
      throw parse::ValidationError("kandinsky_sr: baked 2D checkpoint requires --sr-tile-size " +
                                   std::to_string(expected_tile) + " (got " + std::to_string(tile) + ")");
    float resolved_t = 0.0f;
    (void)resolve_timestep_index(arch, sr_opts.scale, sr_opts.creativity, sr_opts.timestep, resolved_t);
  } else {
    if (sr_opts.creativity || sr_opts.timestep)
      throw parse::ValidationError("kandinsky_sr: --sr-creativity/--sr-timestep apply to 2D ImageSR only");
    if (!is_valid_3d_scale(sr_opts.scale))
      throw parse::ValidationError("kandinsky_sr: 3D VSR requires --sr-scale 2, 2.25, or 4");
    throw parse::ValidationError("kandinsky_sr: 3D Video SR (Phase 2) is not yet enabled in this build");
  }

  (void)resolve_vae_path(sr_opts, base, arch);
}

void validate(const engine::Options& base) {
  const Options sr_opts = parse_sr(base);
  if (base.checkpoint.empty()) {
    if (!base.loras.empty()) throw parse::ValidationError("kandinsky_sr: --lora is not supported");
    if (base.has_explicit_cfg && base.cfg_scale > 1.0f)
      throw parse::ValidationError("kandinsky_sr: --cfg > 1.0 is not supported");
    if (!base.text_encoder.empty())
      throw parse::ValidationError("kandinsky_sr: --text-encoder is not supported");
    if (sr_opts.creativity && sr_opts.timestep)
      throw parse::ValidationError("kandinsky_sr: --sr-creativity and --sr-timestep are mutually exclusive");
    return;
  }
  const Safetensors ckpt(base.checkpoint);
  const ArchConfig arch = load_arch(ckpt);
  validate_against_arch(sr_opts, base, arch);
}

}
