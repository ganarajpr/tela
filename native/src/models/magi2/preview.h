#pragma once

#include "kernels/attn/attn.h"
#include "models/magi2/config.h"
#include "models/magi2/prompt_format.h"

#include <cuda_runtime_api.h>

#include <atomic>
#include <cstddef>
#include <filesystem>
#include <functional>
#include <memory>

namespace tela::magi2 {

struct PreviewOpenOptions {
  std::size_t vram_budget_bytes = 0;
  int device = -1;
  std::filesystem::path config_json;
  std::filesystem::path spill_dir;
  attn::Path attn_path = attn::Path::mma_int8;
  bool use_spark = false;
  float spark_topk = 0.25f;
};

struct PreviewStepInput {
  const float* video_latent = nullptr;
  const float* audio_latent = nullptr;
  int video_t = 0;
  int video_h = 0;
  int video_w = 0;
  int audio_len = 0;
  float timestep = 0.0f;
  const Conditioning* cond = nullptr;
  float video_cfg = 1.0f;
  float audio_cfg = 1.0f;
  bool use_ref_for_uncond = true;
};

struct PreviewStepOutput {
  float* video_velocity = nullptr;
  float* audio_velocity = nullptr;
};

class PreviewDit {
 public:
  static std::unique_ptr<PreviewDit> open(const std::filesystem::path& checkpoint,
                                          const PreviewOpenOptions& opts = {});

  ~PreviewDit() noexcept;
  PreviewDit(const PreviewDit&) = delete;
  PreviewDit& operator=(const PreviewDit&) = delete;
  PreviewDit(PreviewDit&& other) noexcept;
  PreviewDit& operator=(PreviewDit&& other) noexcept;

  const BackboneConfig& config() const noexcept;
  int device() const noexcept;
  int resident_layers() const noexcept;
  int ring_slots() const noexcept;
  bool is_direct_stream() const noexcept;
  std::size_t vram_budget_bytes() const noexcept;
  std::size_t scratch_bytes(int video_tokens, int ref_tokens, int audio_tokens, int text_tokens,
                            bool cfg_dual = true) const;

  void set_vram_budget(std::size_t bytes);
  void release_vram() noexcept;

  void step_cfg(const PreviewStepInput& in, const PreviewStepOutput& out, cudaStream_t stream,
                const std::atomic<bool>* cancel = nullptr, std::function<void(int, int)> on_layer = {});

 private:
  struct Impl;
  explicit PreviewDit(std::unique_ptr<Impl> impl) noexcept;
  std::unique_ptr<Impl> impl_;
};

}  // namespace tela::magi2
