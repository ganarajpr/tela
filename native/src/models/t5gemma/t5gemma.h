#pragma once

#include "core/arena.h"
#include "core/pinned_uploader.h"
#include "core/ring.h"
#include "core/safetensors.h"
#include "core/spill_file.h"
#include "kernels/linear/linear.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string_view>
#include <type_traits>
#include <vector>

namespace h3::nn {
struct Ctx;
}

namespace h3::text_encoder {
class Tokenizer;
}

namespace h3::t5gemma {

inline constexpr std::string_view k_encoder_prefix = "model.encoder.";
inline constexpr int k_head_dim = 256;
inline constexpr int k_max_layers = 64;
inline constexpr int k_default_max_tokens = 4096;

enum class WeightPrecision : std::uint8_t { bf16, int8 };

struct Config {
  int hidden = 0;
  int layers = 0;
  int q_heads = 0;
  int kv_heads = 0;
  int head_dim = k_head_dim;
  int ffn = 0;
  int vocab = 0;
  int sliding_window = 4096;
  float rms_eps = 1e-6f;
  float rope_theta = 10000.0f;
  float attn_softcap = 50.0f;
  float query_pre_attn_scalar = 256.0f;
  std::uint64_t sliding_layer_mask = 0x5555555555555555ULL;

  constexpr int q_dim() const noexcept { return q_heads * head_dim; }
  constexpr int kv_dim() const noexcept { return kv_heads * head_dim; }
  constexpr bool is_sliding(int layer) const noexcept {
    if (sliding_window <= 0) return false;
    return (layer >= 0 && layer < k_max_layers) ? (((sliding_layer_mask >> layer) & 1ULL) != 0ULL) : ((layer & 1) == 0);
  }
  constexpr int window_for(int layer) const noexcept { return is_sliding(layer) ? sliding_window : 0; }
  float attn_scale() const noexcept {
    const float scalar = query_pre_attn_scalar > 0.0f ? query_pre_attn_scalar : static_cast<float>(head_dim);
    return 1.0f / std::sqrt(scalar);
  }
  __nv_bfloat16 embed_scale_bf16() const noexcept {
    return __float2bfloat16_rn(std::sqrt(static_cast<float>(hidden)));
  }

  static Config load(const Safetensors& st);
  static Config load(const Safetensors& st, const std::filesystem::path& config_json);
};

static_assert(std::is_trivially_copyable_v<Config>);

struct OpenOptions {
  WeightPrecision precision = WeightPrecision::bf16;
  bool allow_pin = true;
  int device = -1;
  std::size_t vram_budget_bytes = 0;
  std::filesystem::path tokenizer_path{};
  std::filesystem::path spill_dir{};
};

struct LayerWeights {
  linear::Weight q{};
  linear::Weight k{};
  linear::Weight v{};
  linear::Weight o{};
  linear::Weight gate{};
  linear::Weight up{};
  linear::Weight down{};
  float* pre_attn_norm = nullptr;
  float* post_attn_norm = nullptr;
  float* pre_ffn_norm = nullptr;
  float* post_ffn_norm = nullptr;
};

struct EmbedTable {
  Dtype dtype = Dtype::bf16;
  std::filesystem::path shard_path;
  std::size_t offset_bytes = 0;
  std::size_t vocab_rows = 0;
  int hidden = 0;
  std::vector<float> scales;
};

struct HostWeights {
  Config cfg{};
  WeightPrecision precision = WeightPrecision::bf16;
  EmbedTable embed;
  LayerTable store;
  Pieces pieces;
  std::vector<float> final_norm;

  bool is_pinned() const noexcept { return store.is_pinned(); }
  std::size_t slot_bytes() const noexcept { return store.slot_bytes(); }
};

bool is_checkpoint(const Safetensors& st) noexcept;
std::size_t layer_slot_bytes(WeightPrecision precision, const Config& cfg);
LayerWeights layer_at(std::byte* slot, WeightPrecision precision, const Config& cfg);
HostWeights load_weights(const std::filesystem::path& checkpoint, WeightPrecision precision = WeightPrecision::bf16,
                         bool allow_pin = true, const std::filesystem::path& spill_dir = {});

class Encoder {
 public:
  Encoder() = default;
  ~Encoder() noexcept;
  Encoder(const Encoder&) = delete;
  Encoder& operator=(const Encoder&) = delete;
  Encoder(Encoder&& other) noexcept;
  Encoder& operator=(Encoder&& other) noexcept;

  static Encoder open(const std::filesystem::path& checkpoint, const OpenOptions& opts = {});

  const Config& config() const noexcept { return host_.cfg; }
  int resident_layers() const noexcept { return resident_layers_; }
  int ring_slots() const noexcept { return ring_slots_; }
  std::size_t layer_slot_bytes() const noexcept { return host_.slot_bytes(); }
  std::size_t vram_bytes() const noexcept { return weights_arena_.capacity() + scratch_arena_.capacity(); }
  std::size_t scratch_bytes(int tokens) const;

  void set_vram_budget(std::size_t bytes, cudaStream_t stream = nullptr);
  void free_vram(cudaStream_t stream = nullptr) noexcept;

  void encode(nn::Ctx& ctx, std::span<const std::int32_t> token_ids, __nv_bfloat16* out_dev,
              cudaStream_t stream = nullptr);
  std::vector<__nv_bfloat16> encode_text(std::string_view text, cudaStream_t stream,
                                         std::size_t max_tokens = k_default_max_tokens,
                                         std::vector<std::int32_t>* out_token_ids = nullptr);

 private:
  void ensure_device_weights(std::size_t scratch_need_bytes, cudaStream_t stream);
  void encode_ready(nn::Ctx& ctx, std::span<const std::int32_t> token_ids, __nv_bfloat16* out_dev,
                    cudaStream_t stream);
  void gather_embeds(std::span<const std::int32_t> token_ids, std::vector<__nv_bfloat16>& dst) const;

  HostWeights host_;
  std::unique_ptr<text_encoder::Tokenizer> tokenizer_;
  int device_ = 0;
  std::size_t vram_budget_bytes_ = 0;
  int resident_layers_ = 0;
  int ring_slots_ = 0;
  bool has_gpu_weights_ = false;
  Arena weights_arena_;
  Arena scratch_arena_;
  std::unique_ptr<PinnedUploader> uploader_;
};

}
