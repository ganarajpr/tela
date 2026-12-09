#pragma once

#include "core/arena.h"
#include "core/pinned_uploader.h"
#include "core/ring.h"
#include "core/spill_file.h"
#include "gpu/profile.h"
#include "models/vidu_s3/config.h"
#include "nn/ctx.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

namespace h3::vidu_s3 {

struct RefinerLoadOptions {
  int device = -1;
  bool allow_pin = true;
  bool defer_upload = false;
  std::filesystem::path spill_dir;
};

struct WindowShape {
  int t_window = 0;
  int h_lr = 0;
  int w_lr = 0;
  int prefix_frames = 0;
  int audio_tokens = 0;
  AttnBackend attn = AttnBackend::auto_default;
};

struct WindowInput {
  const float* lr_window_f32 = nullptr;
  const float* reference_hr_f32 = nullptr;
  const float* audio_dac_f32 = nullptr;
  const float* noise_f32 = nullptr;
  int t_window = 0;
  int h_lr = 0;
  int w_lr = 0;
  int prefix_frames = 0;
  int audio_tokens = 0;
  std::uint64_t seed = 0;
  int first_new_frame_idx = 0;
  bool return_full_window = false;
  AttnBackend attn = AttnBackend::auto_default;
};

std::uint64_t frame_noise_seed(std::uint64_t seed, int frame_idx);

struct RefinerConv3dView {
  const float* w_kt = nullptr;
  const float* bias = nullptr;
  int c_in = 0;
  int c_out = 0;
};

struct RefinerConv2dView {
  const float* w = nullptr;
  const float* bias = nullptr;
  int c_in = 0;
  int c_out = 0;
};

struct RefinerGroupNormView {
  const float* weight = nullptr;
  const float* bias = nullptr;
};

struct RefinerUpscaleBlockView {
  RefinerConv3dView conv1{};
  RefinerGroupNormView norm1{};
  RefinerConv3dView conv2{};
  RefinerGroupNormView norm2{};
};

struct RefinerFixedWeights {
  RefinerConv3dView initial_conv{};
  RefinerGroupNormView initial_norm{};
  std::vector<RefinerUpscaleBlockView> res_blocks;
  RefinerConv2dView upsampler_conv{};
  std::vector<RefinerUpscaleBlockView> post_res_blocks;
  RefinerConv3dView final_conv{};

  LinearSlot patch_linear{};
  const __nv_bfloat16* patch_norm = nullptr;
  LinearSlot a_linear{};
  const __nv_bfloat16* a_norm = nullptr;
  const float* final_scale = nullptr;
  LinearSlot final_linear{};
};

struct RefinerStreamWeights {
  LinearSlot qkv{};
  LinearSlot proj{};
  const __nv_bfloat16* q_ln = nullptr;
  const __nv_bfloat16* k_ln = nullptr;
  LinearSlot fc1{};
  LinearSlot fc2{};
  const float* scale = nullptr;
  const float* gate = nullptr;
  const float* mlp_scale = nullptr;
  const float* mlp_gate = nullptr;
};

struct RefinerBlockWeights {
  RefinerStreamWeights video{};
  RefinerStreamWeights audio{};
};

struct RefinerFixedLayout {
  LinearLayout patch_linear{};
  std::size_t patch_norm_off = 0;
  LinearLayout a_linear{};
  std::size_t a_norm_off = 0;
  std::size_t final_scale_off = 0;
  LinearLayout final_linear{};
  std::size_t total_bytes = 0;
  bool has_audio = false;
};

struct RefinerStreamLayout {
  LinearLayout qkv{};
  LinearLayout proj{};
  std::size_t q_ln_off = 0;
  std::size_t k_ln_off = 0;
  LinearLayout fc1{};
  LinearLayout fc2{};
  std::size_t scale_off = 0;
  std::size_t gate_off = 0;
  std::size_t mlp_scale_off = 0;
  std::size_t mlp_gate_off = 0;
};

struct RefinerBlockLayout {
  RefinerStreamLayout video{};
  RefinerStreamLayout audio{};
  std::size_t total_bytes = 0;
  bool has_audio = false;
};

class Refiner {
 public:
  Refiner() = default;
  ~Refiner() noexcept;
  Refiner(const Refiner&) = delete;
  Refiner& operator=(const Refiner&) = delete;
  Refiner(Refiner&& other) noexcept;
  Refiner& operator=(Refiner&& other) noexcept;

  static Refiner load(const std::filesystem::path& path, std::size_t vram_budget_bytes, cudaStream_t stream,
                      const RefinerLoadOptions& opts = {});

  std::size_t upscale_scratch_bytes(int t, int h_lr, int w_lr) const;
  void upscale(nn::Ctx& ctx, const float* lr_latent_f32, int t, int h_lr, int w_lr, float* hr_out_f32,
               cudaStream_t stream);

  std::size_t scratch_bytes(const WindowShape& shape) const;
  void refine_window(nn::Ctx& ctx, const WindowInput& in, float* hr_out_f32, cudaStream_t stream);

  void set_vram_budget(std::size_t bytes, cudaStream_t stream = nullptr);
  void free_vram(cudaStream_t stream = nullptr) noexcept;

  const BackboneConfig& config() const noexcept { return cfg_; }
  bool loaded() const noexcept { return s_.loaded; }
  int resident_layers() const noexcept { return s_.resident_layers; }
  int ring_slots() const noexcept { return s_.ring_slots; }
  std::size_t layer_slot_bytes() const noexcept { return s_.layer_slot_bytes; }

 private:
  struct State {
    int device = -1;
    std::size_t vram_budget_bytes = 0;
    std::size_t fixed_bytes = 0;
    std::size_t layer_slot_bytes = 0;
    int resident_layers = 0;
    int ring_slots = 0;
    bool loaded = false;
    bool has_gpu_weights = false;
    bool fixed_uploaded = false;
    attn::Device attn_dev{};
    attn::Path sage_path = attn::Path::mma_int8;
  };

  static RefinerFixedWeights bind_fixed_weights(const std::byte* base, const BackboneConfig& cfg,
                                                const RefinerFixedLayout& layout, bool measuring = false);
  static RefinerBlockWeights bind_block_weights(const std::byte* slot, const RefinerBlockLayout& layout,
                                                bool measuring = false) noexcept;

  void ensure_device_weights(std::size_t scratch_need_bytes, bool scratch_preallocated, cudaStream_t stream);
  void upscale_impl(nn::Ctx& ctx, const float* lr_latent_f32, int t, int h_lr, int w_lr, float* hr_out_f32,
                    cudaStream_t stream) const;
  void refine_impl(nn::Ctx& ctx, const WindowInput& in, float* hr_out_f32, cudaStream_t stream) const;

  BackboneConfig cfg_{};
  RefinerFixedLayout fixed_layout_{};
  RefinerBlockLayout block_layout_{};
  State s_{};

  std::vector<std::byte> fixed_host_;
  LayerTable layer_store_;
  Pieces layer_pieces_;

  Arena fixed_arena_;
  Arena blocks_arena_;
  std::unique_ptr<PinnedUploader> uploader_;
};

}  // namespace h3::vidu_s3
