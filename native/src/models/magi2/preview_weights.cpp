#include "models/magi2/weights.h"

#include "core/cast.cuh"
#include "core/check.h"
#include "core/math.h"
#include "core/os.h"
#include "core/perf.h"
#include "kernels/linear/blas.h"
#include "kernels/norm/norm.h"
#include "models/common/linear_slot.h"
#include "models/common/sampler.h"
#include "models/common/vram.h"
#include "models/magi2/kernels/patch.h"

#include <cuda_fp16.h>

#include <cmath>
#include <cstring>
#include <stdexcept>

namespace tela::magi2::detail {

namespace moe = tela::kernels::moe;

namespace {

constexpr float k_rope_theta = 10000.0f;

MoeWeightOffs probe_moe_weight(const Safetensors& st, const std::string& base, int flat_experts, int out_dim,
                               int in_dim, bool& any_quant_fallback, model::WeightKind expected_kind) {
  MoeWeightOffs o{};
  o.flat_experts = flat_experts;
  o.rows = out_dim;
  o.cols = in_dim;
  o.padded_cols = in_dim;

  if (st.has(base + ".packed") || (st.has(base + ".qweight") && st.at(base + ".qweight").dtype == Dtype::u8)) {
    o.fmt = moe::Format::w4a8_signmag;
    o.main_key = st.has(base + ".packed") ? (base + ".packed") : (base + ".qweight");
    o.gs_key = base + ".group_scale";
    o.cs_key = base + ".channel_scale";
    o.inv_key = base + ".inv_smooth";
    const TensorView& pk = st.at(o.main_key);
    TELA_CHECK(pk.dtype == Dtype::u8 && pk.shape.size() == 3 && pk.shape[0] == flat_experts && pk.shape[1] == out_dim,
             base + ": invalid w4a8 MoE tensor shape");
    o.padded_cols = static_cast<int>(pk.shape[2] * 2);
    o.has_inv_smooth = st.has(o.inv_key);
    if (o.has_inv_smooth) o.inv_smooth_1d = (st.at(o.inv_key).shape.size() == 1);
    return o;
  }

  if (st.has(base)) o.main_key = base;
  else if (st.has(base + ".weight")) o.main_key = base + ".weight";
  else if (st.has(base + ".qweight")) o.main_key = base + ".qweight";
  else throw std::runtime_error("magi2::PreviewDit: missing MoE weight " + base);

  const TensorView& w = st.at(o.main_key);
  TELA_CHECK(w.shape.size() == 3 && w.shape[0] == flat_experts, base + ": MoE weight must be 3D [E, *, *]");
  if (w.dtype == Dtype::i8) {
    o.fmt = moe::Format::int8;
    TELA_CHECK(w.shape[1] == out_dim && w.shape[2] == in_dim, base + ": INT8 MoE weight must be [E, out, in]");
    o.scale_key = st.has(base + ".weight_scale") ? (base + ".weight_scale") : (base + ".scale");
    const TensorView& sc = st.at(o.scale_key);
    TELA_CHECK(sc.dtype == Dtype::f32, base + ": INT8 MoE scale must be F32");
    if (sc.shape.size() == 3 && sc.shape[2] > 1) o.group_size = in_dim / static_cast<int>(sc.shape[2]);
    o.padded_cols = round_up(in_dim, 64);
    TELA_CHECK(o.padded_cols == in_dim, base + ": INT8 MoE cols must be multiple of 64");
    return o;
  }

  TELA_CHECK(w.dtype == Dtype::bf16, base + ": unsupported MoE weight dtype");
  o.fmt = moe::Format::bf16;
  if (expected_kind != model::WeightKind::bf16) any_quant_fallback = true;
  if (w.shape[1] == out_dim && w.shape[2] == in_dim) o.needs_bf16_transpose = false;
  else if (w.shape[1] == in_dim && w.shape[2] == out_dim) o.needs_bf16_transpose = true;
  else throw std::runtime_error(base + ": unexpected MoE weight shape");
  return o;
}

void place_moe_weight_offs(Bump& bump, MoeWeightOffs& o) {
  const std::size_t er = std::size_t(o.flat_experts) * std::size_t(o.rows);
  if (o.fmt == moe::Format::bf16) {
    o.weights = model::bump_align_off(bump, er * std::size_t(o.cols) * sizeof(__nv_bfloat16));
  } else if (o.fmt == moe::Format::int8) {
    const int groups = o.group_size > 0 ? (o.cols / o.group_size) : 1;
    o.weights = model::bump_align_off(bump, er * std::size_t(o.cols));
    o.channel_scale = model::bump_align_off(bump, er * std::size_t(groups) * sizeof(float));
  } else {
    o.weights = model::bump_align_off(bump, er * std::size_t(o.padded_cols / 2));
    o.group_scale = model::bump_align_off(bump, er * std::size_t(o.padded_cols / 16));
    o.channel_scale = model::bump_align_off(bump, er * sizeof(float));
    o.inv_smooth = model::bump_align_off(bump, std::size_t(o.flat_experts) * std::size_t(o.padded_cols) * sizeof(float));
  }
}

void stage_moe_weight_host(const Safetensors& st, PinnedUploader& loader, const MoeWeightOffs& o, std::byte* dst,
                           std::vector<HostCopy>& copies) {
  if (o.fmt == moe::Format::bf16) {
    if (!o.needs_bf16_transpose) {
      copies.push_back({dst + o.weights, st.slice(st.at(o.main_key))});
      return;
    }
    const std::size_t elems = std::size_t(o.flat_experts) * std::size_t(o.rows) * std::size_t(o.cols);
    std::vector<__nv_bfloat16> raw(elems);
    loader.read_host(raw.data(), st.slice(st.at(o.main_key)));
    auto* out = reinterpret_cast<__nv_bfloat16*>(dst + o.weights);
    for (int e = 0; e < o.flat_experts; ++e) {
      const __nv_bfloat16* src_e = raw.data() + std::size_t(e) * std::size_t(o.cols) * std::size_t(o.rows);
      __nv_bfloat16* dst_e = out + std::size_t(e) * std::size_t(o.rows) * std::size_t(o.cols);
      for (int k = 0; k < o.cols; ++k) {
        for (int n = 0; n < o.rows; ++n) {
          dst_e[std::size_t(n) * std::size_t(o.cols) + k] = src_e[std::size_t(k) * std::size_t(o.rows) + n];
        }
      }
    }
    return;
  }
  if (o.fmt == moe::Format::int8) {
    copies.push_back({dst + o.weights, st.slice(st.at(o.main_key))});
    copies.push_back({dst + o.channel_scale, st.slice(st.at(o.scale_key))});
    return;
  }
  copies.push_back({dst + o.weights, st.slice(st.at(o.main_key))});
  copies.push_back({dst + o.group_scale, st.slice(st.at(o.gs_key))});
  copies.push_back({dst + o.channel_scale, st.slice(st.at(o.cs_key))});
  if (o.has_inv_smooth && !o.inv_smooth_1d) {
    copies.push_back({dst + o.inv_smooth, st.slice(st.at(o.inv_key))});
  } else {
    std::vector<float> one_row(static_cast<std::size_t>(o.padded_cols), 1.0f);
    if (o.has_inv_smooth) {
      model::read_f32_vec(st, loader, o.inv_key, static_cast<std::size_t>(o.padded_cols), 0.0f, one_row.data());
    }
    auto* out = reinterpret_cast<float*>(dst + o.inv_smooth);
    for (int e = 0; e < o.flat_experts; ++e) {
      std::memcpy(out + std::size_t(e) * std::size_t(o.padded_cols), one_row.data(),
                  static_cast<std::size_t>(o.padded_cols) * sizeof(float));
    }
  }
}

}  // namespace

std::string layer_pfx(int idx) { return "block.layers." + std::to_string(idx) + "."; }

std::uint64_t hash_cond(const Conditioning* cond) noexcept {
  if (!cond) return 0;
  std::uint64_t h = 14695981039346656037ULL;
  auto mix = [&](std::uint64_t v) { h = (h ^ v) * 1099511628211ULL; };
  auto mix_vec = [&](const std::vector<float>& vec) {
    mix(vec.size());
    const std::size_t step = std::max<std::size_t>(1, vec.size() / 64);
    for (std::size_t i = 0; i < vec.size(); i += step) {
      std::uint32_t bits = 0;
      std::memcpy(&bits, &vec[i], sizeof(bits));
      mix(bits);
    }
  };
  mix_vec(cond->text_embeds);
  mix_vec(cond->neg_text_embeds);
  mix(cond->ref_latents.size());
  for (const auto& r : cond->ref_latents) {
    mix(static_cast<std::uint64_t>(r.h) << 32 | static_cast<std::uint64_t>(r.w));
    mix_vec(r.latent);
    mix_vec(r.special_token);
  }
  return h;
}

void apply_3d_rope(__nv_bfloat16* q, __nv_bfloat16* k, int tokens, int q_heads, int kv_heads, int head_dim,
                   const float* pos_3d, cudaStream_t stream) {
  kernels::apply_3d_fourier_rope_bf16(q, k, tokens, q_heads, kv_heads, head_dim, pos_3d, k_rope_theta, stream);
}

void load_adapters(const Safetensors& st, PinnedUploader& loader, const BackboneConfig& cfg, AdapterLayout& lay,
                   std::vector<std::byte>& host_out) {
  const int flat_dim = cfg.mhc_streams * cfg.hidden;
  Bump ab = Bump::measure();
  lay.vid_w = model::bump_align_off(ab, std::size_t(flat_dim) * std::size_t(cfg.video_ch) * sizeof(float));
  lay.vid_b = model::bump_align_off(ab, std::size_t(flat_dim) * sizeof(float));
  lay.aud_w = model::bump_align_off(ab, std::size_t(flat_dim) * std::size_t(cfg.audio_ch) * sizeof(float));
  lay.aud_b = model::bump_align_off(ab, std::size_t(flat_dim) * sizeof(float));
  lay.txt_w = model::bump_align_off(ab, std::size_t(flat_dim) * std::size_t(cfg.text_ch) * sizeof(float));
  lay.txt_b = model::bump_align_off(ab, std::size_t(flat_dim) * sizeof(float));
  lay.final_norm_v = model::bump_align_off(ab, std::size_t(flat_dim) * sizeof(float));
  lay.final_lin_v = model::bump_align_off(ab, std::size_t(cfg.video_ch) * std::size_t(flat_dim) * sizeof(float));
  lay.final_norm_a = model::bump_align_off(ab, std::size_t(flat_dim) * sizeof(float));
  lay.final_lin_a = model::bump_align_off(ab, std::size_t(cfg.audio_ch) * std::size_t(flat_dim) * sizeof(float));
  lay.total_bytes = round_up(ab.bytes(), k_magi2_align_bytes);
  host_out.assign(lay.total_bytes, std::byte{0});

  auto adst = [&](std::size_t off) { return reinterpret_cast<float*>(host_out.data() + off); };
  model::read_f32_vec(st, loader, "pre_adapter.video_embedder.weight", std::size_t(flat_dim) * cfg.video_ch, 0.0f, adst(lay.vid_w));
  model::read_f32_vec(st, loader, "pre_adapter.video_embedder.bias", static_cast<std::size_t>(flat_dim), 0.0f, adst(lay.vid_b));
  model::read_f32_vec(st, loader, "pre_adapter.audio_embedder.weight", std::size_t(flat_dim) * cfg.audio_ch, 0.0f, adst(lay.aud_w));
  model::read_f32_vec(st, loader, "pre_adapter.audio_embedder.bias", static_cast<std::size_t>(flat_dim), 0.0f, adst(lay.aud_b));
  model::read_f32_vec(st, loader, "pre_adapter.text_embedder.weight", std::size_t(flat_dim) * cfg.text_ch, 0.0f, adst(lay.txt_w));
  model::read_f32_vec(st, loader, "pre_adapter.text_embedder.bias", static_cast<std::size_t>(flat_dim), 0.0f, adst(lay.txt_b));
  model::read_f32_vec(st, loader, "post_adapter.final_norm_video.weight", static_cast<std::size_t>(flat_dim), 1.0f, adst(lay.final_norm_v));
  model::read_f32_vec(st, loader, "post_adapter.final_linear_video.weight", std::size_t(cfg.video_ch) * flat_dim, 0.0f, adst(lay.final_lin_v));
  model::read_f32_vec(st, loader, "post_adapter.final_norm_audio.weight", static_cast<std::size_t>(flat_dim), 1.0f, adst(lay.final_norm_a));
  model::read_f32_vec(st, loader, "post_adapter.final_linear_audio.weight", std::size_t(cfg.audio_ch) * flat_dim, 0.0f, adst(lay.final_lin_a));
}

moe::ExpertWeight bind_moe_head(const std::byte* base, const MoeWeightOffs& o, int head_idx, int experts_per_head) noexcept {
  moe::ExpertWeight w{};
  w.rows = o.rows;
  w.cols = o.cols;
  w.padded_cols = o.padded_cols;
  w.group_size = o.group_size;
  w.num_ranks = 1;
  w.row_sharded = false;
  if (!base) return w;
  const std::size_t e0 = std::size_t(head_idx) * std::size_t(experts_per_head);
  const std::size_t r0 = e0 * std::size_t(o.rows);
  if (o.fmt == moe::Format::bf16) {
    w.weights = base + o.weights + r0 * std::size_t(o.cols) * sizeof(__nv_bfloat16);
  } else if (o.fmt == moe::Format::int8) {
    const int groups = o.group_size > 0 ? (o.cols / o.group_size) : 1;
    w.weights = base + o.weights + r0 * std::size_t(o.cols);
    w.channel_scale = reinterpret_cast<const float*>(base + o.channel_scale) + r0 * std::size_t(groups);
  } else {
    w.weights = base + o.weights + r0 * std::size_t(o.padded_cols / 2);
    w.group_scale = reinterpret_cast<const std::uint8_t*>(base + o.group_scale) + r0 * std::size_t(o.padded_cols / 16);
    w.channel_scale = reinterpret_cast<const float*>(base + o.channel_scale) + r0;
    w.inv_smooth = reinterpret_cast<const float*>(base + o.inv_smooth) + e0 * std::size_t(o.padded_cols);
  }
  return w;
}

MoeHeadPieceLayout build_moe_head_piece_layout(const BackboneConfig& cfg, const PreviewLayerLayout& lay, bool has_tail) {
  MoeHeadPieceLayout out{};
  out.has_tail = has_tail;
  Bump b = Bump::measure();
  auto make_sub = [&](const MoeWeightOffs& full) {
    MoeWeightOffs s = full;
    s.flat_experts = cfg.moe_experts;
    place_moe_weight_offs(b, s);
    return s;
  };
  out.w_gate = make_sub(lay.w_gate);
  out.w_up = make_sub(lay.w_up);
  out.w_down = make_sub(lay.w_down);
  out.router_gate = model::bump_align_off(b, std::size_t(cfg.moe_experts) * std::size_t(cfg.moe_d_head) * sizeof(float));
  if (lay.has_expert_bias) out.router_bias = model::bump_align_off(b, std::size_t(cfg.moe_experts) * sizeof(float));
  if (has_tail) {
    out.merge_linear = lay.merge_linear;
    model::place_linear_offs(b, out.merge_linear);
    if (cfg.mhc_streams > 1) {
      const int n = cfg.mhc_streams;
      out.alpha_post_mlp = model::bump_align_off(b, sizeof(float));
      out.alpha_res_mlp = model::bump_align_off(b, sizeof(float));
      out.bias_post_mlp = model::bump_align_off(b, std::size_t(n) * sizeof(float));
      out.bias_res_mlp = model::bump_align_off(b, std::size_t(n) * std::size_t(n) * sizeof(float));
    }
  }
  out.total_bytes = round_up(b.bytes(), k_magi2_align_bytes);
  return out;
}

std::string expert_bias_key(const Safetensors& st, const std::string& layer_prefix) {
  const std::string ema = layer_prefix + "mlp.moe_mlp.router.expert_bias_ema";
  if (st.has(ema)) return ema;
  const std::string raw = layer_prefix + "mlp.moe_mlp.router.expert_bias";
  return st.has(raw) ? raw : std::string{};
}

PreviewLayerLayout build_preview_layer_layout(const Safetensors& st, const BackboneConfig& cfg, int idx,
                                              bool& any_quant_fallback, bool& can_direct) {
  const std::string p = layer_pfx(idx);
  const int H = cfg.hidden;
  const int D = cfg.head_dim;
  const int Q = cfg.q_heads;
  const int KV = cfg.kv_heads;
  const int n = cfg.mhc_streams;
  const model::WeightKind exp_kind = cfg.weight_kind;

  PreviewLayerLayout lay{};
  lay.kind = cfg.block_kinds[static_cast<std::size_t>(idx)];
  lay.attn_mod = (lay.kind == BlockKind::mm_dense) ? 3 : 1;
  lay.mlp_mod = (lay.kind == BlockKind::mm_dense || lay.kind == BlockKind::mh_moe) ? 3 : 1;
  lay.has_expert_bias = (lay.kind == BlockKind::mh_moe) && !expert_bias_key(st, p).empty();

  Bump bump = Bump::measure();
  lay.attn_pre_norm = model::bump_align_off(bump, std::size_t(lay.attn_mod) * H * sizeof(float));
  lay.q_norm = model::bump_align_off(bump, std::size_t(lay.attn_mod) * D * sizeof(float));
  lay.k_norm = model::bump_align_off(bump, std::size_t(lay.attn_mod) * D * sizeof(float));
  if (cfg.has_sinks) lay.sinks = model::bump_align_off(bump, std::size_t(Q) * sizeof(float));
  if (n > 1) {
    const int flat_dim = n * H;
    const int mhc_out = 2 * n + n * n;
    lay.mhc_norm = model::bump_align_off(bump, std::size_t(lay.attn_mod) * flat_dim * sizeof(float));
    lay.alpha_pre_attn = model::bump_align_off(bump, sizeof(float));
    lay.alpha_post_attn = model::bump_align_off(bump, sizeof(float));
    lay.alpha_res_attn = model::bump_align_off(bump, sizeof(float));
    lay.alpha_pre_mlp = model::bump_align_off(bump, sizeof(float));
    lay.alpha_post_mlp = model::bump_align_off(bump, sizeof(float));
    lay.alpha_res_mlp = model::bump_align_off(bump, sizeof(float));
    lay.bias_pre_attn = model::bump_align_off(bump, std::size_t(n) * sizeof(float));
    lay.bias_post_attn = model::bump_align_off(bump, std::size_t(n) * sizeof(float));
    lay.bias_res_attn = model::bump_align_off(bump, std::size_t(n) * n * sizeof(float));
    lay.bias_pre_mlp = model::bump_align_off(bump, std::size_t(n) * sizeof(float));
    lay.bias_post_mlp = model::bump_align_off(bump, std::size_t(n) * sizeof(float));
    lay.bias_res_mlp = model::bump_align_off(bump, std::size_t(n) * n * sizeof(float));
    lay.phi_attn = model::bump_align_off(bump, std::size_t(flat_dim) * mhc_out * sizeof(float));
    lay.phi_mlp = model::bump_align_off(bump, std::size_t(flat_dim) * mhc_out * sizeof(float));
  }
  lay.mlp_pre_norm = model::bump_align_off(bump, std::size_t(lay.mlp_mod) * H * sizeof(float));
  if (lay.kind == BlockKind::mh_moe) {
    const std::size_t flat_e = std::size_t(cfg.moe_heads) * std::size_t(cfg.moe_experts);
    lay.router_gate = model::bump_align_off(bump, flat_e * std::size_t(cfg.moe_d_head) * sizeof(float));
    if (lay.has_expert_bias) lay.router_bias = model::bump_align_off(bump, flat_e * sizeof(float));
  }
  lay.meta_bytes = round_up(bump.bytes(), k_magi2_align_bytes);

  const int q_size = Q * D;
  const int kv_size = KV * D;
  auto probe_place = [&](const std::string& stem, int rows, int cols) {
    model::LinearOffs o = model::probe_linear(st, stem, rows, cols, &any_quant_fallback, exp_kind);
    model::place_linear_offs(bump, o);
    return o;
  };
  lay.linear_qkv = probe_place(p + "attention.linear_qkv", lay.attn_mod * (q_size + 2 * kv_size), H);
  if (cfg.has_attn_gate) lay.linear_g = probe_place(p + "attention.linear_g", lay.attn_mod * Q, H);
  lay.linear_proj = probe_place(p + "attention.linear_proj", lay.attn_mod * H, q_size);

  if (lay.kind == BlockKind::mh_moe) {
    lay.split_linear = probe_place(p + "mlp.split_linear", cfg.moe_split_dim, H);
    lay.merge_linear = probe_place(p + "mlp.merge_linear", H, cfg.moe_split_dim);
    if (cfg.moe_shared_inter > 0) {
      lay.shared_fc1 = probe_place(p + "mlp.shared_expert_fc1", 2 * cfg.moe_shared_inter, H);
      lay.shared_fc2 = probe_place(p + "mlp.shared_expert_fc2", H, cfg.moe_shared_inter);
    }
    if (cfg.moe_mm_shared_inter > 0) {
      lay.mm_shared_fc1 =
          probe_place(p + "mlp.modality_specific_shared_expert_fc1", 3 * 2 * cfg.moe_mm_shared_inter, H);
      lay.mm_shared_fc2 =
          probe_place(p + "mlp.modality_specific_shared_expert_fc2", 3 * H, cfg.moe_mm_shared_inter);
    }
    lay.non_moe_bytes = round_up(bump.bytes(), k_magi2_align_bytes);
    const int flat_e = cfg.moe_heads * cfg.moe_experts;
    lay.w_gate = probe_moe_weight(st, p + "mlp.moe_mlp.W_gate", flat_e, cfg.moe_d_expert, cfg.moe_d_head,
                                  any_quant_fallback, exp_kind);
    lay.w_up = probe_moe_weight(st, p + "mlp.moe_mlp.W_up", flat_e, cfg.moe_d_expert, cfg.moe_d_head,
                                any_quant_fallback, exp_kind);
    lay.w_down = probe_moe_weight(st, p + "mlp.moe_mlp.W_down", flat_e, cfg.moe_d_head, cfg.moe_d_expert,
                                  any_quant_fallback, exp_kind);
    place_moe_weight_offs(bump, lay.w_gate);
    place_moe_weight_offs(bump, lay.w_up);
    place_moe_weight_offs(bump, lay.w_down);
    auto moe_ok = [](const MoeWeightOffs& m) {
      if (m.fmt == moe::Format::bf16) return !m.needs_bf16_transpose;
      if (m.fmt == moe::Format::w4a8_signmag) return m.has_inv_smooth && !m.inv_smooth_1d;
      return true;
    };
    if (!moe_ok(lay.w_gate) || !moe_ok(lay.w_up) || !moe_ok(lay.w_down)) can_direct = false;
  } else {
    lay.up_gate_proj = probe_place(p + "mlp.up_gate_proj", lay.mlp_mod * 2 * cfg.dense_inter, H);
    lay.down_proj = probe_place(p + "mlp.down_proj", lay.mlp_mod * H, cfg.dense_inter);
    lay.non_moe_bytes = round_up(bump.bytes(), k_magi2_align_bytes);
  }
  lay.total_bytes = round_up(bump.bytes(), k_magi2_align_bytes);
  return lay;
}

void stage_preview_layer_meta(const Safetensors& st, PinnedUploader& loader, const BackboneConfig& cfg,
                              const PreviewLayerLayout& lay, int layer_idx, std::byte* dst) {
  const std::string p = layer_pfx(layer_idx);
  const int H = cfg.hidden;
  const int D = cfg.head_dim;
  const int n = cfg.mhc_streams;
  const auto f32_dst = [&](std::size_t off) { return reinterpret_cast<float*>(dst + off); };

  model::read_f32_vec(st, loader, p + "attention.pre_norm.weight", std::size_t(lay.attn_mod) * H, 1.0f, f32_dst(lay.attn_pre_norm));
  model::read_f32_vec(st, loader, p + "attention.q_norm.weight", std::size_t(lay.attn_mod) * D, 1.0f, f32_dst(lay.q_norm));
  model::read_f32_vec(st, loader, p + "attention.k_norm.weight", std::size_t(lay.attn_mod) * D, 1.0f, f32_dst(lay.k_norm));
  if (cfg.has_sinks) model::read_f32_vec(st, loader, p + "attention.sinks", static_cast<std::size_t>(cfg.q_heads), 0.0f, f32_dst(lay.sinks));

  if (n > 1) {
    const int flat_dim = n * H;
    const int mhc_out = 2 * n + n * n;
    model::read_f32_vec(st, loader, p + "mhc_norm.weight", std::size_t(lay.attn_mod) * flat_dim, 1.0f, f32_dst(lay.mhc_norm));
    model::read_f32_vec(st, loader, p + "mhc_alpha_pre_attn", 1, 0.0f, f32_dst(lay.alpha_pre_attn));
    model::read_f32_vec(st, loader, p + "mhc_alpha_post_attn", 1, 0.0f, f32_dst(lay.alpha_post_attn));
    model::read_f32_vec(st, loader, p + "mhc_alpha_res_attn", 1, 0.0f, f32_dst(lay.alpha_res_attn));
    model::read_f32_vec(st, loader, p + "mhc_alpha_pre_mlp", 1, 0.0f, f32_dst(lay.alpha_pre_mlp));
    model::read_f32_vec(st, loader, p + "mhc_alpha_post_mlp", 1, 0.0f, f32_dst(lay.alpha_post_mlp));
    model::read_f32_vec(st, loader, p + "mhc_alpha_res_mlp", 1, 0.0f, f32_dst(lay.alpha_res_mlp));
    model::read_f32_vec(st, loader, p + "mhc_bias_pre_attn", static_cast<std::size_t>(n), 0.0f, f32_dst(lay.bias_pre_attn));
    model::read_f32_vec(st, loader, p + "mhc_bias_post_attn", static_cast<std::size_t>(n), 0.0f, f32_dst(lay.bias_post_attn));
    model::read_f32_vec(st, loader, p + "mhc_bias_res_attn", std::size_t(n) * n, 0.0f, f32_dst(lay.bias_res_attn));
    model::read_f32_vec(st, loader, p + "mhc_bias_pre_mlp", static_cast<std::size_t>(n), 0.0f, f32_dst(lay.bias_pre_mlp));
    model::read_f32_vec(st, loader, p + "mhc_bias_post_mlp", static_cast<std::size_t>(n), 0.0f, f32_dst(lay.bias_post_mlp));
    model::read_f32_vec(st, loader, p + "mhc_bias_res_mlp", std::size_t(n) * n, 0.0f, f32_dst(lay.bias_res_mlp));
    model::read_f32_vec(st, loader, p + "mhc_phi_fused_attn", std::size_t(flat_dim) * mhc_out, 0.0f, f32_dst(lay.phi_attn));
    model::read_f32_vec(st, loader, p + "mhc_phi_fused_mlp", std::size_t(flat_dim) * mhc_out, 0.0f, f32_dst(lay.phi_mlp));
  }

  model::read_f32_vec(st, loader, p + "mlp.pre_norm.weight", std::size_t(lay.mlp_mod) * H, 1.0f, f32_dst(lay.mlp_pre_norm));
  if (lay.kind == BlockKind::mh_moe) {
    const std::size_t flat_e = std::size_t(cfg.moe_heads) * std::size_t(cfg.moe_experts);
    model::read_f32_vec(st, loader, p + "mlp.moe_mlp.gate", flat_e * std::size_t(cfg.moe_d_head), 0.0f, f32_dst(lay.router_gate));
    if (lay.has_expert_bias) {
      model::read_f32_vec(st, loader, expert_bias_key(st, p), flat_e, 0.0f, f32_dst(lay.router_bias));
    }
  }
}

void collect_preview_layer_bulk(const Safetensors& st, PinnedUploader& loader, const BackboneConfig& cfg,
                                const PreviewLayerLayout& lay, int layer_idx, std::byte* dst,
                                std::vector<std::pair<std::size_t, ByteSource>>& slices,
                                std::vector<HostCopy>& host_copies, bool stage_moe_to_host, bool include_moe) {
  const std::string p = layer_pfx(layer_idx);
  model::collect_linear_slices(st, p + "attention.linear_qkv", lay.linear_qkv, slices);
  if (cfg.has_attn_gate) model::collect_linear_slices(st, p + "attention.linear_g", lay.linear_g, slices);
  model::collect_linear_slices(st, p + "attention.linear_proj", lay.linear_proj, slices);
  if (lay.kind == BlockKind::mh_moe) {
    model::collect_linear_slices(st, p + "mlp.split_linear", lay.split_linear, slices);
    model::collect_linear_slices(st, p + "mlp.merge_linear", lay.merge_linear, slices);
    if (cfg.moe_shared_inter > 0) {
      model::collect_linear_slices(st, p + "mlp.shared_expert_fc1", lay.shared_fc1, slices);
      model::collect_linear_slices(st, p + "mlp.shared_expert_fc2", lay.shared_fc2, slices);
    }
    if (cfg.moe_mm_shared_inter > 0) {
      model::collect_linear_slices(st, p + "mlp.modality_specific_shared_expert_fc1", lay.mm_shared_fc1, slices);
      model::collect_linear_slices(st, p + "mlp.modality_specific_shared_expert_fc2", lay.mm_shared_fc2, slices);
    }
    if (!include_moe) return;
    if (stage_moe_to_host) {
      stage_moe_weight_host(st, loader, lay.w_gate, dst, host_copies);
      stage_moe_weight_host(st, loader, lay.w_up, dst, host_copies);
      stage_moe_weight_host(st, loader, lay.w_down, dst, host_copies);
    } else {
      auto add_moe = [&](const MoeWeightOffs& m) {
        slices.push_back({m.weights, st.slice(st.at(m.main_key))});
        if (m.fmt == moe::Format::int8) {
          slices.push_back({m.channel_scale, st.slice(st.at(m.scale_key))});
        } else if (m.fmt == moe::Format::w4a8_signmag) {
          slices.push_back({m.group_scale, st.slice(st.at(m.gs_key))});
          slices.push_back({m.channel_scale, st.slice(st.at(m.cs_key))});
          slices.push_back({m.inv_smooth, st.slice(st.at(m.inv_key))});
        }
      };
      add_moe(lay.w_gate);
      add_moe(lay.w_up);
      add_moe(lay.w_down);
    }
  } else {
    model::collect_linear_slices(st, p + "mlp.up_gate_proj", lay.up_gate_proj, slices);
    model::collect_linear_slices(st, p + "mlp.down_proj", lay.down_proj, slices);
  }
}

std::vector<float> build_preview_positions(int t_tok, int h_tok, int w_tok, const std::vector<RefImageLatent>& refs,
                                           int patch_h, int patch_w, int n_audio, int n_text_prompt) {
  std::vector<float> pos;
  int total = t_tok * h_tok * w_tok + n_audio + n_text_prompt;
  for (const auto& r : refs) total += (r.h / patch_h) * (r.w / patch_w) + 1;
  pos.reserve(std::size_t(total) * 3u);

  const float hc = float(h_tok - 1) * 0.5f;
  const float wc = float(w_tok - 1) * 0.5f;
  for (int t = 0; t < t_tok; ++t) {
    for (int h = 0; h < h_tok; ++h) {
      for (int w = 0; w < w_tok; ++w) {
        pos.push_back(float(t));
        pos.push_back(float(h) - hc);
        pos.push_back(float(w) - wc);
      }
    }
  }
  for (std::size_t k = 0; k < refs.size(); ++k) {
    const int rh = refs[k].h / patch_h;
    const int rw = refs[k].w / patch_w;
    const float t_off = float(t_tok + 2 + static_cast<int>(k));
    const float rhc = float(rh - 1) * 0.5f;
    const float rwc = float(rw - 1) * 0.5f;
    for (int h = 0; h < rh; ++h) {
      for (int w = 0; w < rw; ++w) {
        pos.push_back(t_off);
        pos.push_back(float(h) - rhc);
        pos.push_back(float(w) - rwc);
      }
    }
  }
  if (n_audio > 0) {
    const int magic_ref_t = (n_audio - 1) / 8 + 1;
    const float scale = (n_audio > 1) ? (float(magic_ref_t - 1) / float(n_audio - 1)) : 1.0f;
    for (int i = 0; i < n_audio; ++i) {
      pos.push_back(float(i) * scale);
      pos.push_back(0.0f);
      pos.push_back(0.0f);
    }
  }
  for (int i = 0; i < n_text_prompt; ++i) {
    pos.push_back(n_text_prompt == 1 ? -1.0f : 0.0f);
    pos.push_back(0.0f);
    pos.push_back(0.0f);
  }
  for (std::size_t k = 0; k < refs.size(); ++k) {
    const int rh = refs[k].h / patch_h;
    const int rw = refs[k].w / patch_w;
    const float t_off = float(t_tok + 2 + static_cast<int>(k));
    pos.push_back(t_off);
    pos.push_back(-1.0f - float(rh - 1) * 0.5f);
    pos.push_back(-1.0f - float(rw - 1) * 0.5f);
  }
  return pos;
}

void run_mm_rms_norm(const __nv_bfloat16* x, const float* w, int num_mod, const ModSegs& segs, int cols, float eps,
                     __nv_bfloat16* out, cudaStream_t stream) {
  if (num_mod == 1) {
    if (segs.total > 0) norm::rms_norm(x, w, segs.total, cols, eps, out, stream);
    return;
  }
  for (int m = 0; m < num_mod; ++m) {
    const auto [beg, cnt] = seg_range(segs, m);
    if (cnt <= 0) continue;
    norm::rms_norm(x + std::size_t(beg) * std::size_t(cols), w + std::size_t(m) * std::size_t(cols), cnt, cols, eps,
                   out + std::size_t(beg) * std::size_t(cols), stream);
  }
}

void run_mm_linear(nn::Ctx& c, const model::LinearSlot& full_slot, int num_mod, const ModSegs& segs,
                   const __nv_bfloat16* x, __nv_bfloat16* y) {
  const int in_cols = full_slot.cols;
  const int out_per_mod = full_slot.rows / num_mod;
  if (num_mod == 1) {
    if (segs.total > 0) {
      model::linear_forward(c, full_slot, {x, segs.total, in_cols}, {y, segs.total, out_per_mod});
    }
    return;
  }
  const bool need_stage_y = (out_per_mod & 7) != 0;
  for (int m = 0; m < num_mod; ++m) {
    const auto [beg, cnt] = seg_range(segs, m);
    if (cnt <= 0) continue;
    const model::LinearSlot sub = model::slice_linear_rows(full_slot, m * out_per_mod, out_per_mod);
    const __nv_bfloat16* xm = x ? (x + std::size_t(beg) * std::size_t(in_cols)) : nullptr;
    __nv_bfloat16* ym = y ? (y + std::size_t(beg) * std::size_t(out_per_mod)) : nullptr;
    if (!need_stage_y) {
      model::linear_forward(c, sub, {xm, cnt, in_cols}, {ym, cnt, out_per_mod});
    } else {
      auto sc = c.scope();
      auto tmp = c.alloc<__nv_bfloat16>(cnt, out_per_mod);
      model::linear_forward(c, sub, {xm, cnt, in_cols}, tmp);
      if (!c.is_measuring() && ym != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(ym, tmp.data, std::size_t(cnt) * std::size_t(out_per_mod) * sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToDevice, c.stream));
      }
    }
  }
}

void run_f32_linear(const float* w, const float* x, float* y, const float* bias, int m, int n, int k,
                    cudaStream_t stream) {
  linear::dense_gemm({.w = w,
                      .x = x,
                      .y = y,
                      .bias = bias,
                      .m = m,
                      .n = n,
                      .k = k,
                      .ab_type = CUDA_R_32F,
                      .cd_type = CUDA_R_32F,
                      .compute = CUBLAS_COMPUTE_32F,
                      .trans_w = true},
                     stream);
}

Pieces build_preview_sublayer_pieces(int resident_layers, const BackboneConfig& cfg,
                                     const std::vector<PreviewLayerLayout>& layouts,
                                     const MoeHeadPieceLayout& head_lay, const MoeHeadPieceLayout& tail_lay,
                                     std::size_t slot_bytes, bool direct_stream, const Safetensors* st_direct,
                                     const std::vector<std::vector<std::byte>>& direct_meta,
                                     const std::vector<std::vector<Copy>>& direct_copies, const LayerTable& table,
                                     std::vector<int>& layer_piece_base) {
  Pieces out;
  out.slot_bytes = slot_bytes;
  layer_piece_base.assign(static_cast<std::size_t>(cfg.layers), -1);

  auto append_moe_head_direct = [&](const MoeWeightOffs& full, const MoeWeightOffs& sub, int head_idx,
                                    std::vector<Copy>& dst) {
    auto slice_head = [&](const std::string& key, std::size_t dst_off) {
      const ByteSource s = st_direct->slice(st_direct->at(key));
      const std::size_t hb = s.bytes / static_cast<std::size_t>(cfg.moe_heads);
      dst.push_back(Copy{s.ptr() + std::size_t(head_idx) * hb, dst_off, hb, s.file});
    };
    slice_head(full.main_key, sub.weights);
    if (full.fmt == moe::Format::int8) {
      slice_head(full.scale_key, sub.channel_scale);
    } else if (full.fmt == moe::Format::w4a8_signmag) {
      slice_head(full.gs_key, sub.group_scale);
      slice_head(full.cs_key, sub.channel_scale);
      slice_head(full.inv_key, sub.inv_smooth);
    }
  };

  auto append_moe_head_table = [&](const ByteSource& layer_src, const MoeWeightOffs& full, const MoeWeightOffs& sub,
                                   int head_idx, std::vector<Copy>& dst) {
    const std::size_t e0 = std::size_t(head_idx) * std::size_t(cfg.moe_experts);
    const std::size_t ne = static_cast<std::size_t>(cfg.moe_experts);
    const std::size_t r0 = e0 * std::size_t(full.rows);
    const std::size_t nr = ne * std::size_t(full.rows);
    auto push = [&](std::size_t src_off, std::size_t dst_off, std::size_t bytes) {
      dst.push_back(Copy{layer_src.ptr() + src_off, dst_off, bytes, layer_src.file});
    };
    if (full.fmt == moe::Format::bf16) {
      push(full.weights + r0 * std::size_t(full.cols) * sizeof(__nv_bfloat16), sub.weights,
           nr * std::size_t(full.cols) * sizeof(__nv_bfloat16));
    } else if (full.fmt == moe::Format::int8) {
      const std::size_t groups = full.group_size > 0 ? std::size_t(full.cols / full.group_size) : 1u;
      push(full.weights + r0 * std::size_t(full.cols), sub.weights, nr * std::size_t(full.cols));
      push(full.channel_scale + r0 * groups * sizeof(float), sub.channel_scale, nr * groups * sizeof(float));
    } else {
      push(full.weights + r0 * std::size_t(full.padded_cols / 2), sub.weights, nr * std::size_t(full.padded_cols / 2));
      push(full.group_scale + r0 * std::size_t(full.padded_cols / 16), sub.group_scale,
           nr * std::size_t(full.padded_cols / 16));
      push(full.channel_scale + r0 * sizeof(float), sub.channel_scale, nr * sizeof(float));
      push(full.inv_smooth + e0 * std::size_t(full.padded_cols) * sizeof(float), sub.inv_smooth,
           ne * std::size_t(full.padded_cols) * sizeof(float));
    }
  };

  for (int l = resident_layers; l < cfg.layers; ++l) {
    layer_piece_base[static_cast<std::size_t>(l)] = static_cast<int>(out.copies.size());
    const auto& lay = layouts[static_cast<std::size_t>(l)];
    if (lay.kind != BlockKind::mh_moe) {
      if (direct_stream) {
        out.copies.push_back(direct_copies[static_cast<std::size_t>(l)]);
      } else {
        const ByteSource src = table.source(l);
        out.copies.push_back({Copy{src.ptr(), 0, src.bytes, src.file}});
      }
      continue;
    }

    if (direct_stream) {
      std::vector<Copy> base_cps;
      for (const Copy& cp : direct_copies[static_cast<std::size_t>(l)]) {
        if (cp.offset + cp.bytes <= lay.non_moe_bytes) base_cps.push_back(cp);
      }
      out.copies.push_back(std::move(base_cps));
    } else {
      const ByteSource src = table.source(l);
      out.copies.push_back({Copy{src.ptr(), 0, lay.non_moe_bytes, src.file}});
    }

    const std::string p = layer_pfx(l);
    const std::size_t rg_bytes = std::size_t(cfg.moe_experts) * std::size_t(cfg.moe_d_head) * sizeof(float);
    const std::size_t rb_bytes = std::size_t(cfg.moe_experts) * sizeof(float);
    for (int h = 0; h < cfg.moe_heads; ++h) {
      const bool is_last = (h + 1 == cfg.moe_heads);
      const MoeHeadPieceLayout& hl = is_last ? tail_lay : head_lay;
      std::vector<Copy> cps;
      if (direct_stream) {
        append_moe_head_direct(lay.w_gate, hl.w_gate, h, cps);
        append_moe_head_direct(lay.w_up, hl.w_up, h, cps);
        append_moe_head_direct(lay.w_down, hl.w_down, h, cps);
        const std::byte* mbase = direct_meta[static_cast<std::size_t>(l)].data();
        cps.push_back(Copy{mbase + lay.router_gate + std::size_t(h) * rg_bytes, hl.router_gate, rg_bytes, nullptr});
        if (lay.has_expert_bias) {
          cps.push_back(Copy{mbase + lay.router_bias + std::size_t(h) * rb_bytes, hl.router_bias, rb_bytes, nullptr});
        }
        if (is_last) {
          std::vector<std::pair<std::size_t, ByteSource>> ms;
          model::collect_linear_slices(*st_direct, p + "mlp.merge_linear", hl.merge_linear, ms);
          for (const auto& [off, src] : ms) cps.push_back(Copy{src.ptr(), off, src.bytes, src.file});
          if (cfg.mhc_streams > 1) {
            const std::size_t n = static_cast<std::size_t>(cfg.mhc_streams);
            cps.push_back(Copy{mbase + lay.alpha_post_mlp, hl.alpha_post_mlp, sizeof(float), nullptr});
            cps.push_back(Copy{mbase + lay.alpha_res_mlp, hl.alpha_res_mlp, sizeof(float), nullptr});
            cps.push_back(Copy{mbase + lay.bias_post_mlp, hl.bias_post_mlp, n * sizeof(float), nullptr});
            cps.push_back(Copy{mbase + lay.bias_res_mlp, hl.bias_res_mlp, n * n * sizeof(float), nullptr});
          }
        }
      } else {
        const ByteSource src = table.source(l);
        append_moe_head_table(src, lay.w_gate, hl.w_gate, h, cps);
        append_moe_head_table(src, lay.w_up, hl.w_up, h, cps);
        append_moe_head_table(src, lay.w_down, hl.w_down, h, cps);
        cps.push_back(Copy{src.ptr() + lay.router_gate + std::size_t(h) * rg_bytes, hl.router_gate, rg_bytes, src.file});
        if (lay.has_expert_bias) {
          cps.push_back(Copy{src.ptr() + lay.router_bias + std::size_t(h) * rb_bytes, hl.router_bias, rb_bytes, src.file});
        }
        if (is_last) {
          auto copy_lin = [&](const model::LinearOffs& src_l, const model::LinearOffs& dst_l) {
            const auto& ll = src_l.layout;
            if (ll.kind == model::WeightKind::bf16) {
              cps.push_back(Copy{src.ptr() + src_l.codes, dst_l.codes,
                                 std::size_t(ll.rows) * std::size_t(ll.cols) * sizeof(__nv_bfloat16), src.file});
            } else if (ll.kind == model::WeightKind::int8_per_row) {
              cps.push_back(Copy{src.ptr() + src_l.codes, dst_l.codes, std::size_t(ll.rows) * std::size_t(ll.cols), src.file});
              cps.push_back(Copy{src.ptr() + src_l.scale, dst_l.scale, std::size_t(ll.rows) * sizeof(float), src.file});
            } else if (ll.kind == model::WeightKind::int8_groupwise) {
              cps.push_back(Copy{src.ptr() + src_l.codes, dst_l.codes, std::size_t(ll.rows) * std::size_t(ll.cols), src.file});
              cps.push_back(Copy{src.ptr() + src_l.scale, dst_l.scale,
                                 std::size_t(ll.rows) * std::size_t(ll.cols / ll.group_size) * sizeof(float), src.file});
            } else {
              cps.push_back(Copy{src.ptr() + src_l.codes, dst_l.codes,
                                 std::size_t(ll.rows) * std::size_t(ll.padded_cols / 2), src.file});
              cps.push_back(Copy{src.ptr() + src_l.group_scale, dst_l.group_scale,
                                 std::size_t(ll.rows) * std::size_t(ll.padded_cols / 16), src.file});
              cps.push_back(Copy{src.ptr() + src_l.channel_scale, dst_l.channel_scale,
                                 std::size_t(ll.rows) * sizeof(float), src.file});
              if (ll.has_inv_smooth) {
                cps.push_back(Copy{src.ptr() + src_l.inv_smooth, dst_l.inv_smooth,
                                   std::size_t(ll.padded_cols) * sizeof(float), src.file});
              }
            }
          };
          copy_lin(lay.merge_linear, hl.merge_linear);
          if (cfg.mhc_streams > 1) {
            const std::size_t n = static_cast<std::size_t>(cfg.mhc_streams);
            cps.push_back(Copy{src.ptr() + lay.alpha_post_mlp, hl.alpha_post_mlp, sizeof(float), src.file});
            cps.push_back(Copy{src.ptr() + lay.alpha_res_mlp, hl.alpha_res_mlp, sizeof(float), src.file});
            cps.push_back(Copy{src.ptr() + lay.bias_post_mlp, hl.bias_post_mlp, n * sizeof(float), src.file});
            cps.push_back(Copy{src.ptr() + lay.bias_res_mlp, hl.bias_res_mlp, n * n * sizeof(float), src.file});
          }
        }
      }
      out.copies.push_back(std::move(cps));
    }
  }
  return out;
}

std::size_t build_pinned_host_cache(Pieces& pieces, std::unique_ptr<Pinned>& cache, PinnedUploader& uploader,
                                    const Safetensors* st_direct, int device) {
  cache.reset();
  if (pieces.copies.empty()) return 0;

  bool any_file = false;
  for (const auto& cps : pieces.copies) {
    for (const Copy& cp : cps) {
      if (cp.file != nullptr) {
        any_file = true;
        break;
      }
    }
    if (any_file) break;
  }
  if (!any_file) return 0;

  const os::HostBudget hb = vram::probe_host_budget(device);
  const std::size_t reserve = std::max(os::host_reserve_bytes(hb.total_bytes), os::host_pin_headroom_bytes());
  if (hb.total_bytes > 0 && hb.avail_bytes <= reserve) return 0;
  const std::size_t soft_cap = (hb.total_bytes > 0) ? ((hb.avail_bytes - reserve) * 65u / 100u) : std::size_t(-1);
  if (soft_cap < (std::size_t(256) << 20)) return 0;

  std::vector<std::size_t> piece_spans(pieces.copies.size(), 0);
  std::size_t total_bytes = 0;
  std::size_t count = 0;
  for (std::size_t p = 0; p < pieces.copies.size(); ++p) {
    std::size_t span = 0;
    for (const Copy& cp : pieces.copies[p]) span = std::max(span, cp.offset + cp.bytes);
    span = round_up(span, k_magi2_align_bytes);
    if (span == 0 || total_bytes + span > soft_cap) break;
    const os::HostTier next_tier = os::plan_host_tier(total_bytes + span, total_bytes + span, hb);
    if (next_tier == os::HostTier::disk) break;
    if (hb.allow_pin && next_tier != os::HostTier::host_pinned && count > 0) break;
    piece_spans[p] = span;
    total_bytes += span;
    ++count;
  }
  if (count == 0 || total_bytes == 0) return 0;

  const os::HostTier tier = os::plan_host_tier(total_bytes, total_bytes, hb);
  if (tier == os::HostTier::disk) return 0;

  std::unique_ptr<Pinned> buf = Pinned::unpinned(total_bytes);
  if (tier == os::HostTier::host_pinned) (void)buf->pin(0, total_bytes, 0, "magi2.host_pin_cache");

  std::size_t cursor = 0;
  for (std::size_t p = 0; p < count; ++p) {
    std::byte* dst = buf->data() + cursor;
    std::vector<HostCopy> host_batch;
    host_batch.reserve(pieces.copies[p].size());
    for (const Copy& cp : pieces.copies[p]) {
      if (cp.file) {
        const auto off = cp.file->offset_of(cp.host, cp.bytes);
        TELA_CHECK(off.has_value(), "magi2: host cache slice outside mapped file");
        host_batch.push_back(HostCopy{dst + cp.offset, ByteSource{cp.host, cp.bytes, cp.file, *off}});
      } else {
        std::memcpy(dst + cp.offset, cp.host, cp.bytes);
      }
    }
    if (!host_batch.empty()) uploader.read_host_batch(host_batch);
    pieces.copies[p] = {Copy{dst, 0, piece_spans[p], nullptr}};
    cursor += piece_spans[p];
  }
  if (st_direct) st_direct->drop_pages();
  cache = std::move(buf);
  return total_bytes;
}

void finish_cfg_combine(float* vid_out, const float* uncond_vid, float vid_cfg, std::size_t vid_floats, float* aud_out,
                        const float* uncond_aud, float aud_cfg, std::size_t aud_floats, cudaStream_t stream) {
  model::steps::cfg_combine(vid_out, uncond_vid, vid_cfg, vid_floats, stream);
  if (aud_floats > 0 && aud_out != nullptr && uncond_aud != nullptr) {
    model::steps::cfg_combine(aud_out, uncond_aud, aud_cfg, aud_floats, stream);
  }
}

Pieces build_stream_pieces(int resident_layers, int total_layers, std::size_t slot_bytes, bool direct_stream,
                           const std::vector<std::vector<Copy>>& direct_copies, const LayerTable* table) {
  Pieces p;
  p.slot_bytes = slot_bytes;
  p.copies.reserve(static_cast<std::size_t>(total_layers - resident_layers));
  for (int l = resident_layers; l < total_layers; ++l) {
    if (direct_stream) {
      p.copies.push_back(direct_copies[static_cast<std::size_t>(l)]);
    } else {
      TELA_CHECK(table != nullptr, "build_stream_pieces: null LayerTable for non-direct stream");
      const ByteSource src = table->source(l);
      p.copies.push_back({Copy{src.ptr(), 0, src.bytes, src.file}});
    }
  }
  return p;
}

RefinerLayerLayout build_refiner_layer_layout(const Safetensors& st, const BackboneConfig& cfg, int idx,
                                              bool& any_quant_fallback) {
  RefinerLayerLayout lay{};
  const std::string p = layer_pfx(idx);
  const bool is_mm = (cfg.block_kinds[static_cast<std::size_t>(idx)] == BlockKind::mm_dense);
  lay.attn_mod = is_mm ? 3 : 1;
  lay.mlp_mod = is_mm ? 3 : 1;
  lay.local_attn = (static_cast<std::size_t>(idx) < cfg.local_attn_layers.size())
                       ? (cfg.local_attn_layers[static_cast<std::size_t>(idx)] != 0)
                       : true;

  const int H = cfg.hidden, Q = cfg.q_heads, KV = cfg.kv_heads, D = cfg.head_dim;
  const model::WeightKind exp_kind = cfg.weight_kind;

  Bump bump = Bump::measure();
  lay.attn_pre_norm = model::bump_align_off(bump, std::size_t(lay.attn_mod) * std::size_t(H) * sizeof(float));
  lay.q_norm = model::bump_align_off(bump, std::size_t(lay.attn_mod) * std::size_t(D) * sizeof(float));
  lay.k_norm = model::bump_align_off(bump, std::size_t(lay.attn_mod) * std::size_t(D) * sizeof(float));
  if (cfg.has_sinks) lay.sinks = model::bump_align_off(bump, std::size_t(Q) * sizeof(float));
  lay.mlp_pre_norm = model::bump_align_off(bump, std::size_t(lay.mlp_mod) * std::size_t(H) * sizeof(float));
  lay.meta_bytes = round_up(bump.bytes(), k_magi2_align_bytes);
  (void)bump.alloc<std::byte>(lay.meta_bytes - bump.bytes(), 1);

  auto probe_place = [&](const std::string& stem, int rows, int cols) {
    model::LinearOffs o = model::probe_linear(st, stem, rows, cols, &any_quant_fallback, exp_kind);
    model::place_linear_offs(bump, o);
    return o;
  };
  lay.linear_qkv = probe_place(p + "attention.linear_qkv", lay.attn_mod * (Q * D + 2 * KV * D), H);
  if (cfg.has_attn_gate) {
    const std::string gs = p + "attention.linear_g";
    const TensorView* gv = st.has(gs + ".packed")
                               ? &st.at(gs + ".packed")
                               : (st.has(gs + ".weight") ? &st.at(gs + ".weight")
                                                         : (st.has(gs + ".qweight") ? &st.at(gs + ".qweight") : nullptr));
    const int g_rows = (gv && !gv->shape.empty()) ? static_cast<int>(gv->shape[0]) : (lay.attn_mod * Q);
    lay.headwise_gate = (g_rows == lay.attn_mod * Q);
    lay.linear_g = probe_place(gs, g_rows, H);
  }
  lay.linear_proj = probe_place(p + "attention.linear_proj", lay.attn_mod * H, Q * D);
  lay.up_gate_proj = probe_place(p + "mlp.up_gate_proj", lay.mlp_mod * 2 * cfg.dense_inter, H);
  lay.down_proj = probe_place(p + "mlp.down_proj", lay.mlp_mod * H, cfg.dense_inter);
  lay.total_bytes = round_up(bump.bytes(), k_magi2_align_bytes);
  return lay;
}

void stage_refiner_layer_meta(const Safetensors& st, PinnedUploader& loader, const BackboneConfig& cfg,
                              const RefinerLayerLayout& lay, int layer_idx, std::byte* dst) {
  const std::string p = layer_pfx(layer_idx);
  const auto f32_dst = [&](std::size_t off) { return reinterpret_cast<float*>(dst + off); };
  model::read_f32_vec(st, loader, p + "attention.pre_norm.weight", std::size_t(lay.attn_mod) * cfg.hidden, 1.0f,
                      f32_dst(lay.attn_pre_norm));
  model::read_f32_vec(st, loader, p + "attention.q_norm.weight", std::size_t(lay.attn_mod) * cfg.head_dim, 1.0f,
                      f32_dst(lay.q_norm));
  model::read_f32_vec(st, loader, p + "attention.k_norm.weight", std::size_t(lay.attn_mod) * cfg.head_dim, 1.0f,
                      f32_dst(lay.k_norm));
  if (cfg.has_sinks) {
    model::read_f32_vec(st, loader, p + "attention.sinks", static_cast<std::size_t>(cfg.q_heads), 0.0f, f32_dst(lay.sinks));
  }
  model::read_f32_vec(st, loader, p + "mlp.pre_norm.weight", std::size_t(lay.mlp_mod) * cfg.hidden, 1.0f,
                      f32_dst(lay.mlp_pre_norm));
}

void collect_refiner_layer_slices(const Safetensors& st, const BackboneConfig& cfg, const RefinerLayerLayout& lay,
                                  int layer_idx, std::vector<std::pair<std::size_t, ByteSource>>& slices) {
  const std::string p = layer_pfx(layer_idx);
  model::collect_linear_slices(st, p + "attention.linear_qkv", lay.linear_qkv, slices);
  if (cfg.has_attn_gate) model::collect_linear_slices(st, p + "attention.linear_g", lay.linear_g, slices);
  model::collect_linear_slices(st, p + "attention.linear_proj", lay.linear_proj, slices);
  model::collect_linear_slices(st, p + "mlp.up_gate_proj", lay.up_gate_proj, slices);
  model::collect_linear_slices(st, p + "mlp.down_proj", lay.down_proj, slices);
}

std::vector<float> build_refiner_positions_padded(int t_tok, int h_tok, int w_tok, int block_t, int block_h,
                                                  int block_w, int n_audio, int n_text, int total_padded) {
  const int nt = div_up(t_tok, block_t), nh = div_up(h_tok, block_h), nw = div_up(w_tok, block_w);
  const float hc = float(h_tok - 1) * 0.5f, wc = float(w_tok - 1) * 0.5f;
  std::vector<float> pos(std::size_t(total_padded) * 3u, 0.0f);
  std::size_t out_idx = 0;
  for (int tb = 0; tb < nt; ++tb) {
    for (int hb = 0; hb < nh; ++hb) {
      for (int wb = 0; wb < nw; ++wb) {
        for (int lt = 0; lt < block_t; ++lt) {
          const int gt = tb * block_t + lt;
          for (int lh = 0; lh < block_h; ++lh) {
            const int gh = hb * block_h + lh;
            for (int lw = 0; lw < block_w; ++lw) {
              const int gw = wb * block_w + lw;
              if (gt < t_tok && gh < h_tok && gw < w_tok) {
                pos[out_idx * 3u + 0] = float(gt);
                pos[out_idx * 3u + 1] = float(gh) - hc;
                pos[out_idx * 3u + 2] = float(gw) - wc;
              }
              ++out_idx;
            }
          }
        }
      }
    }
  }
  if (n_audio > 0) {
    const int magic_ref_t = (n_audio - 1) / 8 + 1;
    const float scale = (n_audio > 1) ? (float(magic_ref_t - 1) / float(n_audio - 1)) : 1.0f;
    for (int i = 0; i < n_audio; ++i) {
      pos[out_idx * 3u + 0] = float(i) * scale;
      ++out_idx;
    }
  }
  for (int i = 0; i < n_text; ++i) pos[(out_idx++) * 3u + 0] = (n_text == 1) ? -1.0f : 0.0f;
  return pos;
}

}  // namespace tela::magi2::detail
