#pragma once

#include "core/safetensors.h"
#include "kernels/attn/attn.h"
#include "models/vidu_s3/kernels/rope_adaln.h"
#include "nn/ctx.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <vector>

namespace h3::vidu_s3 {

inline constexpr std::size_t k_blas_ws_bytes = std::size_t(4) << 20;

enum class Task : std::uint8_t { editing, avatar };
enum class Variant : std::uint8_t { mini, pro, refiner };
enum class WeightKind : std::uint8_t { bf16, w8a8_g64, w8a8_g128, w4a8_signmag };
enum class AttnBackend : std::uint8_t { auto_default, flash, sage };

struct BackboneConfig {
  Task task = Task::editing;
  Variant variant = Variant::mini;
  WeightKind weight_kind = WeightKind::bf16;
  int hidden = 0;
  int heads = 0;
  int head_dim = 0;
  int layers = 0;
  int ffn = 0;
  int cond_ffn = 0;
  int video_channels = 48;
  int text_dim = 0;
  int caption_length = 0;
  int dac_channels = 0;
  int speech_channels = 0;
  int reference_embeddings = 0;
  int num_experts = 0;
  int expert_hidden = 0;
  int top_k = 0;
  int upscaler_channels = 0;
  int upscaler_blocks = 0;
  float rope_interpolate_factor = 1.0f;
  kernels::RopeMode rope_mode = kernels::RopeMode::pow;
  kernels::RotaryMode spatial_rotary = kernels::RotaryMode::fp32;
  bool fp32_silu = false;
  bool rms_weight_in_bf16 = false;
  bool video_attends_hist_audio = false;
  bool sink_clean = false;
  bool bf16_initial_noise = false;
  bool source_step0_only = false;
  int chunk_frames = 1;
  int default_sink_frames = 1;
  int default_kv_cache_frames = 7;

  constexpr bool is_avatar() const noexcept { return task == Task::avatar; }
  constexpr bool is_pro() const noexcept { return variant == Variant::pro; }
  constexpr bool is_refiner() const noexcept { return variant == Variant::refiner; }

  static BackboneConfig load(const Safetensors& st, const std::filesystem::path& ckpt_path = {});
};
static_assert(std::is_trivially_copyable_v<BackboneConfig>);

struct ProbeSummary {
  bool is_refiner = false;
  int layers = 0;
  int latent_channels = 0;
  bool is_avatar = false;
};

std::optional<ProbeSummary> probe_summary(const Safetensors& st);

struct LinearSlot {
  WeightKind kind = WeightKind::bf16;
  int rows = 0;
  int cols = 0;
  int group_size = 0;
  int padded_cols = 0;
  int num_ranks = 1;
  bool row_sharded = false;
  const __nv_bfloat16* bf16_w = nullptr;
  const std::int8_t* i8_codes = nullptr;
  const float* w_scale = nullptr;
  const std::uint8_t* w4_packed = nullptr;
  const std::uint8_t* w4_gs = nullptr;
  const float* w4_cs = nullptr;
  const float* w4_inv_smooth = nullptr;
  const __nv_bfloat16* bias = nullptr;

  constexpr bool present() const noexcept {
    return rows > 0 && cols > 0 && (bf16_w != nullptr || i8_codes != nullptr || w4_packed != nullptr);
  }
};
static_assert(std::is_trivially_copyable_v<LinearSlot>);

struct LinearLayout {
  WeightKind kind = WeightKind::bf16;
  int rows = 0;
  int cols = 0;
  int group_size = 0;
  int padded_cols = 0;
  int num_ranks = 1;
  bool row_sharded = false;
  bool has_bias = false;
  bool present = false;

  std::size_t codes_off = 0;
  std::size_t scale_off = 0;
  std::size_t cs_off = 0;
  std::size_t smooth_off = 0;
  std::size_t bias_off = 0;

  LinearSlot bind(const std::byte* base) const noexcept;
};
static_assert(std::is_trivially_copyable_v<LinearLayout>);

std::size_t advance_aligned(std::size_t& cursor, std::size_t bytes, std::size_t align_bytes = 256) noexcept;

LinearLayout inspect_linear(const Safetensors& st, std::string_view base, int expected_rows, int expected_cols,
                            bool required = true);

void place_linear(LinearLayout& layout, std::size_t& cursor, std::size_t align_bytes = 256) noexcept;

void queue_linear(const Safetensors& st, std::string_view base, const LinearLayout& layout, std::byte* dst_base,
                  std::vector<HostCopy>& copies);

LinearSlot dummy_linear_slot(const LinearLayout& layout) noexcept;

bool resolve_sage_attention(AttnBackend backend, bool default_sage, int head_dim, const char* note_key,
                            const char* note_reason);

void attend_qkv(nn::Ctx& ctx, __nv_bfloat16* q, __nv_bfloat16* k, const __nv_bfloat16* v, int q_rows,
                int kv_rows, int heads, int head_dim, bool use_sage, const attn::Device& attn_dev, attn::Path sage_path,
                __nv_bfloat16* out, cudaStream_t stream);

void run_linear(nn::Ctx& c, const LinearSlot& slot, const __nv_bfloat16* x, int rows, __nv_bfloat16* y,
                cudaStream_t stream);

void run_gated_mlp(nn::Ctx& c, const LinearSlot& fc1, const LinearSlot& fc2, const __nv_bfloat16* x, int rows,
                   __nv_bfloat16* y, cudaStream_t stream);

void run_gelu_mlp(nn::Ctx& c, const LinearSlot& fc1, const LinearSlot& fc2, const __nv_bfloat16* x, int rows,
                  __nv_bfloat16* y, cudaStream_t stream);

std::vector<std::vector<__nv_bfloat16>> precompute_timestep_embeds(const Safetensors& st,
                                                                   std::span<const float> times, int hidden,
                                                                   bool fp32_silu);

std::vector<__nv_bfloat16> precompute_adaln_bf16(const Safetensors& st, std::string_view prefix,
                                                 std::span<const std::vector<__nv_bfloat16>> t_embs, int hidden,
                                                 bool fp32_silu);

std::vector<float> precompute_adaln_refiner_f32(const Safetensors& st, std::string_view prefix,
                                                std::span<const std::vector<__nv_bfloat16>> t_embs, int hidden);

std::vector<__nv_bfloat16> precompute_final_scale_bf16(const Safetensors& st,
                                                       std::span<const std::vector<__nv_bfloat16>> t_embs, int hidden);

std::vector<float> precompute_final_scale_refiner_f32(const Safetensors& st,
                                                      std::span<const std::vector<__nv_bfloat16>> t_embs, int hidden);

}  // namespace h3::vidu_s3
