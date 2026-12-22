#pragma once

// Fast perceiver video decoder (H3PerceiverFastDecoder): the Sol shifted-window ViT3D, an optional clip-wide
// ContentAnchor2D injected at two taps, and an optional post-unpatchify causal multi-scale DetailHead.
// Reached through vae::Decoder, which routes to it when the checkpoint has blocks.0.norm1.weight and
// x_embedder.weight; a raw sol_h3_vae.safetensors loads with both extra parts off.
//
// Weights stay in host memory. Each decode() uploads them into the caller's scratch, so between decodes this
// class holds no GPU memory.

#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

namespace tela {
class Safetensors;
}

namespace tela::model::fastvae {

class FastVideoDecoder {
 public:
  static bool is_fast_checkpoint(const Safetensors& st) noexcept;
  // 1 for a still, else 4*t minus 3 per started block of 5 latent frames (equals vae::Decoder::output_frames).
  static int output_frames(int latent_t);
  // Scratch a decode needs, from the checkpoint header alone.
  static std::size_t scratch_bytes(const std::filesystem::path& checkpoint, int t, int h_lat, int w_lat);

  // Host-only (no CUDA calls); returns null when cancelled.
  static std::unique_ptr<FastVideoDecoder> load(const std::filesystem::path& checkpoint, int threads = 0,
                                                const std::atomic<bool>* cancel = nullptr);
  ~FastVideoDecoder();
  FastVideoDecoder(const FastVideoDecoder&) = delete;
  FastVideoDecoder& operator=(const FastVideoDecoder&) = delete;

  std::size_t scratch_bytes(int t, int h_lat, int w_lat) const;
  std::size_t host_bytes() const noexcept;
  void release_gpu() const noexcept;

  // latent [24, t, h_lat, w_lat] normalised x0 -> RGB u8 [frames, 16*h_lat, 16*w_lat, 3].
  std::vector<std::uint8_t> decode(const float* latent, int t, int h_lat, int w_lat, void* scratch,
                                   std::size_t scratch_bytes, cudaStream_t stream,
                                   std::vector<float>* frames_f32 = nullptr) const;

 private:
  struct Impl;
  explicit FastVideoDecoder(std::unique_ptr<Impl> impl) noexcept;
  std::unique_ptr<Impl> impl_;
};

}
