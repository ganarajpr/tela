#pragma once

#include "core/safetensors.h"
#include "kernels/linear/linear.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace h3::models::kandinsky_sr {

inline constexpr float k_flux_vae_scaling_factor = 0.3611f;
inline constexpr std::uint64_t k_max_sr_pixels = 16384ULL * 16384ULL;

enum class Variant : std::uint8_t { image_2d, video_3d };
enum class AttnKind : std::uint8_t { dense, nabla };
enum class ModSource : std::uint8_t {
  baked_table,
  table_mlp,
  live_time_mlp,
};

struct ArchConfig {
  Variant variant = Variant::image_2d;
  ModSource mod = ModSource::baked_table;
  int depth = 0;
  int hidden = 0;
  int ffn = 0;
  int heads = 0;
  int head_dim = 0;
  int time_dim = 512;
  int patch_h = 2;
  int patch_w = 2;
  int in_channels = 0;
  int out_channels = 0;
  int latent_channels = 0;
  int rope_axes[3] = {32, 48, 48};
  float rope_scale[3] = {1.f, 1.f, 1.f};
  float norm_eps = 1e-5f;
  int baked_latent_size = 128;
  int baked_steps = 0;
  std::vector<float> baked_timesteps;
  bool visual_cond = false;
  std::string key_prefix;

  bool has_xattn_bias() const noexcept { return baked_steps > 0; }
};

struct ExecConfig {
  linear::Format format = linear::Format::bf16;
  linear::Path path = linear::Path::base;
  AttnKind attn = AttnKind::dense;
};

std::optional<ArchConfig> probe_arch(const Safetensors& ckpt);
ArchConfig load_arch(const Safetensors& ckpt);
int resolve_timestep_index(const ArchConfig& arch, float scale, std::optional<int> creativity,
                           std::optional<float> explicit_timestep, float& out_timestep);

}
