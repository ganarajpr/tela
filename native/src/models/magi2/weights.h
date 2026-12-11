#pragma once

#include "core/bump.h"
#include "core/pinned_uploader.h"
#include "core/ring.h"
#include "core/safetensors.h"
#include "core/spill_file.h"
#include "kernels/moe/moe.h"
#include "models/common/linear_slot.h"
#include "models/magi2/config.h"
#include "models/magi2/prompt_format.h"
#include "nn/ctx.h"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace tela::magi2::detail {

inline constexpr std::size_t k_magi2_align_bytes = model::k_linear_align_bytes;

struct MoeWeightOffs {
  tela::kernels::moe::Format fmt = tela::kernels::moe::Format::bf16;
  int flat_experts = 0;
  int rows = 0;
  int cols = 0;
  int padded_cols = 0;
  int group_size = 0;
  bool needs_bf16_transpose = false;
  bool has_inv_smooth = false;
  bool inv_smooth_1d = false;
  std::string main_key;
  std::string scale_key;
  std::string gs_key;
  std::string cs_key;
  std::string inv_key;
  std::size_t weights = 0;
  std::size_t group_scale = 0;
  std::size_t channel_scale = 0;
  std::size_t inv_smooth = 0;
};

struct AdapterLayout {
  std::size_t vid_w = 0, vid_b = 0;
  std::size_t aud_w = 0, aud_b = 0;
  std::size_t txt_w = 0, txt_b = 0;
  std::size_t final_norm_v = 0, final_lin_v = 0;
  std::size_t final_norm_a = 0, final_lin_a = 0;
  std::size_t total_bytes = 0;
};

struct MoeHeadPieceLayout {
  MoeWeightOffs w_gate{}, w_up{}, w_down{};
  std::size_t router_gate = 0;
  std::size_t router_bias = 0;
  bool has_tail = false;
  model::LinearOffs merge_linear{};
  std::size_t alpha_post_mlp = 0, alpha_res_mlp = 0;
  std::size_t bias_post_mlp = 0, bias_res_mlp = 0;
  std::size_t total_bytes = 0;
};

struct PreviewLayerLayout {
  BlockKind kind = BlockKind::mm_dense;
  int attn_mod = 1;
  int mlp_mod = 1;
  bool has_expert_bias = false;
  std::size_t meta_bytes = 0;
  std::size_t non_moe_bytes = 0;
  std::size_t total_bytes = 0;

  std::size_t attn_pre_norm = 0, q_norm = 0, k_norm = 0, sinks = 0;
  std::size_t mhc_norm = 0;
  std::size_t alpha_pre_attn = 0, alpha_post_attn = 0, alpha_res_attn = 0;
  std::size_t alpha_pre_mlp = 0, alpha_post_mlp = 0, alpha_res_mlp = 0;
  std::size_t bias_pre_attn = 0, bias_post_attn = 0, bias_res_attn = 0;
  std::size_t bias_pre_mlp = 0, bias_post_mlp = 0, bias_res_mlp = 0;
  std::size_t phi_attn = 0, phi_mlp = 0;
  std::size_t mlp_pre_norm = 0;
  std::size_t router_gate = 0, router_bias = 0;

  model::LinearOffs linear_qkv{}, linear_g{}, linear_proj{};
  model::LinearOffs up_gate_proj{}, down_proj{};
  model::LinearOffs split_linear{}, merge_linear{};
  model::LinearOffs shared_fc1{}, shared_fc2{}, mm_shared_fc1{}, mm_shared_fc2{};
  MoeWeightOffs w_gate{}, w_up{}, w_down{};
};

struct RefinerLayerLayout {
  int attn_mod = 1;
  int mlp_mod = 1;
  bool local_attn = true;
  bool headwise_gate = true;
  std::size_t meta_bytes = 0;
  std::size_t total_bytes = 0;
  std::size_t attn_pre_norm = 0, q_norm = 0, k_norm = 0, sinks = 0;
  std::size_t mlp_pre_norm = 0;
  model::LinearOffs linear_qkv{}, linear_g{}, linear_proj{};
  model::LinearOffs up_gate_proj{}, down_proj{};
};

struct ModSegs {
  int video_begin = 0, video_count = 0;
  int audio_begin = 0, audio_count = 0;
  int text_begin = 0, text_count = 0;
  int total = 0;
};

inline std::pair<int, int> seg_range(const ModSegs& s, int m) noexcept {
  if (m == 0) return {s.video_begin, s.video_count};
  if (m == 1) return {s.audio_begin, s.audio_count};
  return {s.text_begin, s.text_count};
}

std::string layer_pfx(int idx);
std::uint64_t hash_cond(const Conditioning* cond) noexcept;
void apply_3d_rope(__nv_bfloat16* q, __nv_bfloat16* k, int tokens, int q_heads, int kv_heads, int head_dim,
                   const float* pos_3d, cudaStream_t stream);
void load_adapters(const Safetensors& st, PinnedUploader& loader, const BackboneConfig& cfg, AdapterLayout& lay,
                   std::vector<std::byte>& host_out);
tela::kernels::moe::ExpertWeight bind_moe_head(const std::byte* base, const MoeWeightOffs& o, int head_idx,
                                               int experts_per_head) noexcept;
MoeHeadPieceLayout build_moe_head_piece_layout(const BackboneConfig& cfg, const PreviewLayerLayout& lay, bool has_tail);
PreviewLayerLayout build_preview_layer_layout(const Safetensors& st, const BackboneConfig& cfg, int idx,
                                              bool& any_quant_fallback, bool& can_direct);
void stage_preview_layer_meta(const Safetensors& st, PinnedUploader& loader, const BackboneConfig& cfg,
                              const PreviewLayerLayout& lay, int layer_idx, std::byte* dst);
void collect_preview_layer_bulk(const Safetensors& st, PinnedUploader& loader, const BackboneConfig& cfg,
                                const PreviewLayerLayout& lay, int layer_idx, std::byte* dst,
                                std::vector<std::pair<std::size_t, ByteSource>>& slices,
                                std::vector<HostCopy>& host_copies, bool stage_moe_to_host, bool include_moe = true);
Pieces build_preview_sublayer_pieces(int resident_layers, const BackboneConfig& cfg,
                                     const std::vector<PreviewLayerLayout>& layouts,
                                     const MoeHeadPieceLayout& head_lay, const MoeHeadPieceLayout& tail_lay,
                                     std::size_t slot_bytes, bool direct_stream, const Safetensors* st_direct,
                                     const std::vector<std::vector<std::byte>>& direct_meta,
                                     const std::vector<std::vector<Copy>>& direct_copies, const LayerTable& table,
                                     std::vector<int>& layer_piece_base);
std::size_t build_pinned_host_cache(Pieces& pieces, std::unique_ptr<Pinned>& cache, PinnedUploader& uploader,
                                    const Safetensors* st_direct, int device);
void finish_cfg_combine(float* vid_out, const float* uncond_vid, float vid_cfg, std::size_t vid_floats, float* aud_out,
                        const float* uncond_aud, float aud_cfg, std::size_t aud_floats, cudaStream_t stream);
void run_mm_rms_norm(const __nv_bfloat16* x, const float* w, int num_mod, const ModSegs& segs, int cols, float eps,
                     __nv_bfloat16* out, cudaStream_t stream);
void run_mm_linear(nn::Ctx& c, const model::LinearSlot& full_slot, int num_mod, const ModSegs& segs,
                   const __nv_bfloat16* x, __nv_bfloat16* y);
void run_f32_linear(const float* w, const float* x, float* y, const float* bias, int m, int n, int k,
                    cudaStream_t stream);
Pieces build_stream_pieces(int resident_layers, int total_layers, std::size_t slot_bytes, bool direct_stream,
                           const std::vector<std::vector<Copy>>& direct_copies, const LayerTable* table = nullptr);
std::vector<float> build_preview_positions(int t_tok, int h_tok, int w_tok, const std::vector<RefImageLatent>& refs,
                                           int patch_h, int patch_w, int n_audio, int n_text_prompt);

RefinerLayerLayout build_refiner_layer_layout(const Safetensors& st, const BackboneConfig& cfg, int idx,
                                              bool& any_quant_fallback);
void stage_refiner_layer_meta(const Safetensors& st, PinnedUploader& loader, const BackboneConfig& cfg,
                              const RefinerLayerLayout& lay, int layer_idx, std::byte* dst);
void collect_refiner_layer_slices(const Safetensors& st, const BackboneConfig& cfg, const RefinerLayerLayout& lay,
                                  int layer_idx, std::vector<std::pair<std::size_t, ByteSource>>& slices);
std::vector<float> build_refiner_positions_padded(int t_tok, int h_tok, int w_tok, int block_t, int block_h,
                                                  int block_w, int n_audio, int n_text, int total_padded);

}  // namespace tela::magi2::detail
