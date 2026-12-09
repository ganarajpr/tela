#pragma once

#include "core/arena.h"
#include "core/safetensors.h"
#include "nn/ctx.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <filesystem>
#include <memory>

namespace h3::models::kandinsky_sr {

class FluxVae {
 public:
  FluxVae() = default;
  ~FluxVae() noexcept;
  FluxVae(const FluxVae&) = delete;
  FluxVae& operator=(const FluxVae&) = delete;

  static void validate_checkpoint(const Safetensors& st);
  static std::unique_ptr<FluxVae> load(const std::filesystem::path& path, int device, cudaStream_t stream);

  std::size_t measure_encode(int h, int w) const;
  std::size_t measure_decode(int lat_h, int lat_w) const;

  void encode(nn::Ctx& ctx, const float* rgb_unit_hwc, int h, int w, float* scaled_latent_hwc) const;
  void decode(nn::Ctx& ctx, const __nv_bfloat16* unscaled_latent_hwc, int lat_h, int lat_w,
              float* rgb_unit_hwc) const;
  void decode_scaled(nn::Ctx& ctx, const float* scaled_latent_hwc, int lat_h, int lat_w, float* rgb_unit_hwc) const;

  void release_vram(cudaStream_t stream) noexcept;
  std::size_t weight_bytes() const noexcept { return weights_.capacity(); }
  int device() const noexcept { return device_; }

 private:
  struct NormW {
    const float* w = nullptr;
    const float* b = nullptr;
  };
  struct ConvW {
    const __nv_bfloat16* w = nullptr;
    const float* b = nullptr;
    int c_in = 0;
    int c_out = 0;
    int k = 3;
  };
  struct ResBlock {
    NormW norm1;
    ConvW conv1;
    NormW norm2;
    ConvW conv2;
    ConvW shortcut;
    bool has_shortcut = false;
  };
  struct MidAttn {
    NormW norm;
    ConvW q;
    ConvW k;
    ConvW v;
    ConvW proj_out;
  };

  void run_conv(nn::Ctx& ctx, const ConvW& w, const __nv_bfloat16* x, int h_in, int w_in, int stride, int pad_top,
                int pad_left, bool nearest_up_2x, const __nv_bfloat16* residual, __nv_bfloat16* out) const;
  void run_resnet(nn::Ctx& ctx, const ResBlock& b, const __nv_bfloat16* x, int h, int w, __nv_bfloat16* out) const;
  void run_mid_attn(nn::Ctx& ctx, const MidAttn& a, const __nv_bfloat16* x, int h, int w, __nv_bfloat16* out) const;

  int device_ = -1;
  Arena weights_;

  ConvW enc_conv_in_;
  ResBlock enc_down_[4][2]{};
  ConvW enc_downsample_[3]{};
  ResBlock enc_mid_res_[2]{};
  MidAttn enc_mid_attn_{};
  NormW enc_norm_out_{};
  ConvW enc_conv_out_{};

  ConvW dec_conv_in_;
  ResBlock dec_mid_res_[2]{};
  MidAttn dec_mid_attn_{};
  ResBlock dec_up_[4][3]{};
  ConvW dec_upsample_[3]{};
  NormW dec_norm_out_{};
  ConvW dec_conv_out_{};
};

}
