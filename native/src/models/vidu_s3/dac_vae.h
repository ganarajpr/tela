#pragma once

#include "core/arena.h"
#include "kernels/conv/conv1d.h"
#include "nn/ctx.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <filesystem>
#include <memory>
#include <vector>

namespace h3::vidu_s3 {

struct DacConfig {
  int sample_rate = 48000;
  int io_channels = 2;
  int latent_dim = 64;
  int downsampling_ratio = 960;
  bool norm_latents = false;

  int enc_in_channels = 2;
  int enc_latent_dim = 128;
  int enc_d_model = 128;
  std::vector<int> enc_strides;

  int dec_out_channels = 2;
  int dec_latent_dim = 64;
  int dec_channels = 1536;
  std::vector<int> dec_rates;

  std::vector<float> latents_mean;
  std::vector<float> latents_std;
};

class DacVae {
 public:
  static constexpr int k_avatar_head_samples = 8000;
  static constexpr int k_avatar_chunk_tokens = 25;
  static constexpr int k_avatar_overlap_tokens = 5;
  static constexpr int k_mux_lead_samples = 2000;

  DacVae() = default;
  ~DacVae() noexcept;
  DacVae(const DacVae&) = delete;
  DacVae& operator=(const DacVae&) = delete;
  DacVae(DacVae&& other) noexcept;
  DacVae& operator=(DacVae&& other) noexcept;

  static void validate_config(const std::filesystem::path& dir_or_file);
  static std::unique_ptr<DacVae> load(const std::filesystem::path& dir_or_file, cudaStream_t stream = nullptr);

  const DacConfig& config() const noexcept { return cfg_; }
  bool loaded() const noexcept { return weights_arena_.capacity() > 0; }

  int encoder_out_rows(int in_samples) const noexcept;
  int decoder_out_rows(int tokens) const noexcept;
  std::size_t encode_scratch_bytes(int max_samples) const;
  std::size_t decode_scratch_bytes(int max_tokens) const;

  int encode(nn::Ctx& c, const float* pcm, int samples, int rate, int channels, float* latents_out,
             cudaStream_t stream, int chunk_tokens = 0, int overlap_tokens = 0) const;

  std::vector<float> encode_avatar(nn::Ctx& c, const float* pcm, int samples, int rate, int channels, int body_chunks,
                                   cudaStream_t stream, int* out_tokens = nullptr) const;

  void decode(nn::Ctx& c, const float* latents, int tokens, std::vector<float>& pcm_out, cudaStream_t stream) const;

  void free_vram(cudaStream_t stream = nullptr);

  static std::vector<float> prepend_mux_lead(const std::vector<float>& pcm_interleaved, int channels = 2,
                                             int lead_samples = k_mux_lead_samples, int target_samples = 0);

 private:
  struct ConvLayer {
    std::size_t weight = 0;
    std::size_t bias = 0;
    int out_ch = 0;
    int in_ch = 0;
    int taps = 0;
  };
  struct ResUnit {
    std::size_t alpha_a = 0;
    std::size_t alpha_b = 0;
    ConvLayer wide{};
    ConvLayer narrow{};
    int dilation = 1;
  };
  struct EncBlock {
    ResUnit units[3]{};
    std::size_t alpha = 0;
    ConvLayer down{};
    int stride = 1;
  };
  struct DecBlock {
    std::size_t alpha = 0;
    ConvLayer up{};
    ResUnit units[3]{};
    int stride = 1;
  };
  struct Layout {
    ConvLayer enc_stem{};
    std::vector<EncBlock> enc_blocks;
    std::size_t enc_alpha = 0;
    ConvLayer enc_last{};
    ConvLayer enc_proj{};

    ConvLayer dec_stem{};
    std::vector<DecBlock> dec_blocks;
    std::size_t dec_alpha = 0;
    ConvLayer dec_last{};
    std::size_t weight_bytes = 0;
  };

  void release_arena_nothrow() noexcept;
  void run_res_units(const ResUnit (&units)[3], const float* wbase, const h3::kernels::Seq1d& x,
                     const h3::kernels::Seq1d& h, const h3::kernels::Seq1d& g, const nn::Workspace& ws,
                     cudaStream_t stream) const;
  void run_encode_segment(nn::Ctx& c, const float* pcm_interleaved, int samples, float* latents_out,
                          cudaStream_t stream) const;

  int device_ = -1;
  DacConfig cfg_{};
  Layout layout_{};
  Arena weights_arena_;
};

}
