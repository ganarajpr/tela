#pragma once

// Config, weight layout and the anchor / tap / detail heads of FastVideoDecoder.

#include "core/bump.h"
#include "models/h3/window_geometry.h"
#include "nn/ctx.h"
#include "nn/linear.h"
#include "nn/mlp.h"
#include "nn/norm.h"
#include "nn/tensor.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <vector>

namespace tela {
class Safetensors;
}

namespace tela::model::fastvae {

inline constexpr int k_anchor_convs = 3;
inline constexpr int k_h_blocks = 2;
inline constexpr int k_anchor_groups = 32;
inline constexpr int k_q_c = 48, k_q_groups = 16;
inline constexpr int k_h_c = 24, k_h_groups = 8;
inline constexpr int k_f_c = 16;
// The output conv has 3 channels; padded to 8 so every GEMM row stays 16-byte aligned.
inline constexpr int k_delta_c = 8;
inline constexpr int k_proj_patch = 3 * 4 * 16 * 16;
inline constexpr int k_detail_patch = k_q_c * 4 * 4 * 4;
inline constexpr float k_eps = 1e-5f;

struct Config {
  int layers = 0;
  int tap_at = 0;
  bool use_anchor = false;
  bool use_detail = false;
  std::vector<int> q_dil;
  int f_depth = 0;
  std::vector<std::array<bool, 4>> int8;  // per block: to_qkv, to_out, w1, w2
  bool any_int8() const noexcept;
};

struct Block {
  nn::RmsNorm<__nv_bfloat16, float> norm1{}, norm2{};
  nn::Linear qkv{}, out{};
  nn::Mlp ff{};
  const float* scale1 = nullptr;
  const float* scale2 = nullptr;
};

struct GroupNormW {
  const float* w = nullptr;
  const float* b = nullptr;
};

struct RgbProj {
  const float* w = nullptr;  // [channels, 3]
  const float* b = nullptr;
};

struct DenseBlock {
  nn::Linear conv{};  // [C, 9C] over the im2col neighbourhood
  nn::Linear mix{};   // [C, 3C] over the temporal taps
  GroupNormW norm{};
};

struct DwBlock {
  const float* dw_w = nullptr;   // [9, C]
  const float* dw_b = nullptr;   // [C]
  const float* tdw_w = nullptr;  // [3, C]
  nn::Linear pw1{}, pw2{};
};

struct Weights {
  const float* mean = nullptr;
  const float* stdv = nullptr;
  const float* pq_w = nullptr;
  const float* pq_b = nullptr;
  nn::Linear x_embedder{}, proj_out{};
  const __nv_bfloat16* reg_tokens = nullptr;
  nn::LayerNorm<__nv_bfloat16, float> norm_out{};
  std::vector<Block> blocks;

  nn::Linear k_proj{}, anchor_proj{};
  const float* query = nullptr;
  std::array<nn::Linear, k_anchor_convs> anchor_conv{};
  std::array<GroupNormW, k_anchor_convs> anchor_norm{};
  std::array<nn::Linear, 2> tap_gate{}, tap_up{};

  nn::Linear detail_in{}, up_h{}, up_f{}, out_conv{};
  RgbProj rgb_q{}, rgb_h{}, rgb_f{};
  std::vector<DenseBlock> q_blocks, h_blocks;
  std::vector<DwBlock> f_blocks;
};

// PyTorch Conv2d weight [co, ci, 3, 3] -> [co, 9*ci] with column = (ky*3 + kx)*ci + channel.
inline void permute_conv3x3(const float* src, int co, int ci, float* dst) {
  for (int o = 0; o < co; ++o)
    for (int i = 0; i < ci; ++i)
      for (int tap = 0; tap < 9; ++tap)
        dst[std::size_t(o) * 9 * ci + std::size_t(tap) * ci + i] = src[(std::size_t(o) * ci + i) * 9 + tap];
}

// Reads and validates the header. Throws on anything that is not a complete fast decoder checkpoint.
Config probe_config(const Safetensors& st);

// Carves every weight out of `b`. With `st` and a real buffer the tensors are read and converted into it; with
// st == nullptr only the pointers are laid out (measuring, or addressing the uploaded device copy).
void place_weights(Weights& w, Bump& b, const Config& cfg, const Safetensors* st);

// x: the residual stream right after the embedding. out: [h*w, 512].
void run_anchor(nn::Ctx& c, const Weights& w, const dwd::DwdGeometry& geo, nn::Tensor<const __nv_bfloat16> x,
                nn::Tensor<__nv_bfloat16> out);

// x[token rows] += tap_up(sigmoid(tap_gate([x, anchor])) * anchor)
void run_tap(nn::Ctx& c, const Weights& w, int tap, const dwd::DwdGeometry& geo, nn::Tensor<__nv_bfloat16> x,
             nn::Tensor<const __nv_bfloat16> anchor);

// Last two input frames of every causal temporal filter, carried across pieces and blocks.
struct DetailState {
  std::vector<nn::Tensor<__nv_bfloat16>> q, h, f;
};

DetailState alloc_detail_state(nn::Ctx& c, const Config& cfg, int h_lat, int w_lat);

// frames pixel frames [pf0, pf0 + frames) of one latent frame. patches = detail_in(u) [h*w, 3072], base the
// matching [frames*16h*16w, 3]. delta: [frames*16h*16w, 8], columns 0..2 = RGB residual.
void run_detail(nn::Ctx& c, const Weights& w, const Config& cfg, DetailState& state, bool is_first,
                const __nv_bfloat16* patches, const float* base, int pf0, int frames, int h_lat, int w_lat,
                nn::Tensor<__nv_bfloat16> delta);

}
