#pragma once

#include "core/arena.h"
#include "nn/ctx.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

namespace h3::vidu_s3 {

struct Wav2VecConfig {
  int hidden_size = 768;
  int num_hidden_layers = 12;
  int num_attention_heads = 12;
  int intermediate_size = 3072;
  std::vector<int> conv_dim;
  std::vector<int> conv_kernel;
  std::vector<int> conv_stride;
  bool conv_bias = false;
  bool feat_extract_norm_is_layer = false;
  int num_conv_pos_embeddings = 128;
  int num_conv_pos_embedding_groups = 16;
  float layer_norm_eps = 1e-5f;
  bool do_stable_layer_norm = false;
  bool do_normalize = true;
};

class Wav2Vec2 {
 public:
  static constexpr int k_sample_rate = 16000;
  static constexpr int k_token_rate = 50;

  Wav2Vec2() = default;
  ~Wav2Vec2() noexcept;
  Wav2Vec2(const Wav2Vec2&) = delete;
  Wav2Vec2& operator=(const Wav2Vec2&) = delete;
  Wav2Vec2(Wav2Vec2&& other) noexcept;
  Wav2Vec2& operator=(Wav2Vec2&& other) noexcept;

  static std::unique_ptr<Wav2Vec2> load(const std::filesystem::path& dir_or_file, cudaStream_t stream = nullptr);

  const Wav2VecConfig& config() const noexcept { return cfg_; }
  bool loaded() const noexcept { return weights_arena_.capacity() > 0; }

  static int target_tokens(int samples, int rate) noexcept;
  static int feature_output_len(int num_samples, std::span<const int> kernels, std::span<const int> strides) noexcept;
  static int padded_audio_len(int num_samples, int target_len, std::span<const int> kernels,
                              std::span<const int> strides);

  std::size_t scratch_bytes(int samples, int rate) const;

  void encode(nn::Ctx& c, const float* pcm, int samples, int rate, int channels, __nv_bfloat16* out_dev,
              int* out_tokens, cudaStream_t stream) const;

  void free_vram(cudaStream_t stream = nullptr);

 private:
  static constexpr std::size_t k_no_offset = ~std::size_t(0);

  struct ConvLayer {
    std::size_t weight = k_no_offset;
    std::size_t bias = k_no_offset;
    std::size_t norm_w = k_no_offset;
    std::size_t norm_b = k_no_offset;
    int in_ch = 0;
    int out_ch = 0;
    int kernel = 0;
    int stride = 0;
  };
  struct EncoderLayer {
    std::size_t qkv_w = k_no_offset;
    std::size_t qkv_b = k_no_offset;
    std::size_t out_proj_w = k_no_offset;
    std::size_t out_proj_b = k_no_offset;
    std::size_t ln_w = k_no_offset;
    std::size_t ln_b = k_no_offset;
    std::size_t fc1_w = k_no_offset;
    std::size_t fc1_b = k_no_offset;
    std::size_t fc2_w = k_no_offset;
    std::size_t fc2_b = k_no_offset;
    std::size_t final_ln_w = k_no_offset;
    std::size_t final_ln_b = k_no_offset;
  };
  struct Layout {
    std::vector<ConvLayer> conv_layers;
    std::size_t fp_ln_w = k_no_offset;
    std::size_t fp_ln_b = k_no_offset;
    std::size_t fp_proj_w = k_no_offset;
    std::size_t fp_proj_b = k_no_offset;
    std::size_t pos_conv_w = k_no_offset;
    std::size_t pos_conv_b = k_no_offset;
    std::size_t enc_ln_w = k_no_offset;
    std::size_t enc_ln_b = k_no_offset;
    std::vector<EncoderLayer> layers;
    std::size_t weight_bytes = 0;
  };

  void release_arena_nothrow() noexcept;

  int device_ = -1;
  Wav2VecConfig cfg_{};
  Layout layout_{};
  Arena weights_arena_;
};

}
