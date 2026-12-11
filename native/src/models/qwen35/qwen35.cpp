#include "models/qwen35/qwen35.h"

#include "core/arena.h"
#include "core/bump.h"
#include "core/cast.cuh"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/math.h"
#include "core/os.h"
#include "core/perf.h"
#include "core/pinned_uploader.h"
#include "core/ring.h"
#include "kernels/attn/gqa_prefill.h"
#include "kernels/norm/norm.h"
#include "kernels/rope/rope.h"
#include "models/common/linear_slot.h"
#include "models/common/vram.h"
#include "models/qwen35/kernels/gdn.h"
#include "nn/ctx.h"

#include <cuda_fp16.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tela::qwen35 {
namespace {

namespace fs = std::filesystem;

constexpr std::size_t k_align_bytes = model::k_linear_align_bytes;
constexpr int k_mlp_chunk = 4096;
constexpr double k_pcie_gbps_default = 24.0;
constexpr double k_block_compute_ms_default = 1.5;

std::string_view root_of(KeyPrefix p) noexcept {
  return p == KeyPrefix::model_language_model ? "model.language_model." : "model.";
}

std::optional<KeyPrefix> detect_qwen35_prefix(const Safetensors& st) {
  for (KeyPrefix p : {KeyPrefix::model_language_model, KeyPrefix::model}) {
    const std::string lm(root_of(p));
    if (st.has(lm + "embed_tokens.weight") && st.has(lm + "layers.0.input_layernorm.weight")) return p;
  }
  return std::nullopt;
}

bool has_linear_stem(const Safetensors& st, const std::string& stem) {
  return st.has(stem + ".weight") || st.has(stem + ".packed");
}

void merge_qwen35_json(const fs::path& cfg_path, Config& cfg) {
  if (cfg_path.empty()) return;
  std::error_code ec;
  if (!fs::is_regular_file(cfg_path, ec) || ec) return;
  const os::MappedFile map(cfg_path);
  const std::string_view text(reinterpret_cast<const char*>(map.data()), map.size());
  const nlohmann::json j = nlohmann::json::parse(text.begin(), text.end());
  if (!j.is_object()) return;
  const nlohmann::json& tc = (j.contains("text_config") && j["text_config"].is_object()) ? j["text_config"] : j;

  auto read_i = [](const nlohmann::json& obj, const char* key, int& dst) {
    if (obj.contains(key) && obj[key].is_number_integer()) dst = obj[key].get<int>();
  };
  auto read_f = [](const nlohmann::json& obj, const char* key, float& dst) {
    if (obj.contains(key) && obj[key].is_number()) dst = obj[key].get<float>();
  };

  read_i(tc, "num_hidden_layers", cfg.num_hidden_layers);
  read_f(tc, "rms_norm_eps", cfg.rms_eps);
  read_f(tc, "rope_theta", cfg.rope_theta);
  if (tc.contains("attn_output_gate") && tc["attn_output_gate"].is_boolean()) {
    cfg.has_attn_gate = tc["attn_output_gate"].get<bool>();
  }

  float partial_factor = 0.0f;
  for (const char* rk : {"rope_parameters", "rope_scaling"}) {
    if (tc.contains(rk) && tc[rk].is_object()) {
      read_f(tc[rk], "rope_theta", cfg.rope_theta);
      read_f(tc[rk], "partial_rotary_factor", partial_factor);
    }
  }
  if (partial_factor > 0.0f && partial_factor <= 1.0f && cfg.head_dim > 0) {
    cfg.rotary_dim = static_cast<int>(std::lround(double(cfg.head_dim) * double(partial_factor)));
  }
  read_i(tc, "rotary_dim", cfg.rotary_dim);

  int j_hidden = cfg.hidden;
  read_i(tc, "hidden_size", j_hidden);
  TELA_CHECK(j_hidden == cfg.hidden, cfg_path.string() + ": hidden_size mismatch with weights");

  if (cfg.q_heads > 0) {
    int j_qh = cfg.q_heads, j_kvh = cfg.kv_heads, j_hd = cfg.head_dim;
    read_i(tc, "num_attention_heads", j_qh);
    read_i(tc, "num_key_value_heads", j_kvh);
    read_i(tc, "head_dim", j_hd);
    TELA_CHECK(j_qh == cfg.q_heads && j_kvh == cfg.kv_heads && j_hd == cfg.head_dim,
               cfg_path.string() + ": full-attention dims mismatch with weights");
  }
  if (cfg.linear_v_heads > 0) {
    int j_kh = cfg.linear_k_heads, j_vh = cfg.linear_v_heads;
    int j_khd = cfg.linear_k_head_dim, j_vhd = cfg.linear_v_head_dim, j_ck = cfg.linear_conv_k;
    read_i(tc, "linear_num_key_heads", j_kh);
    read_i(tc, "linear_num_value_heads", j_vh);
    read_i(tc, "linear_key_head_dim", j_khd);
    read_i(tc, "linear_value_head_dim", j_vhd);
    read_i(tc, "linear_conv_kernel_dim", j_ck);
    TELA_CHECK(j_kh == cfg.linear_k_heads && j_vh == cfg.linear_v_heads &&
                   j_khd == cfg.linear_k_head_dim && j_vhd == cfg.linear_v_head_dim && j_ck == cfg.linear_conv_k,
               cfg_path.string() + ": linear-attention dims mismatch with weights");
  }
}

void merge_qwen35_metadata(const Safetensors& st, Config& cfg) {
  const auto& meta = st.metadata();
  if (const auto it = meta.find("rope_theta"); it != meta.end() && !it->second.empty()) cfg.rope_theta = std::stof(it->second);
  if (const auto it = meta.find("rotary_dim"); it != meta.end() && !it->second.empty()) cfg.rotary_dim = std::stoi(it->second);
  if (const auto it = meta.find("rms_eps"); it != meta.end() && !it->second.empty()) cfg.rms_eps = std::stof(it->second);
}

struct LayerLayout {
  LayerKind kind = LayerKind::gated_deltanet;
  std::size_t meta_bytes = 0, bytes = 0, ln1_off = 0, ln2_off = 0;
  model::LinearOffs in_proj_qkv{}, in_proj_z{}, in_proj_a{}, in_proj_b{}, out_proj{};
  std::size_t conv_w_off = 0, a_log_off = 0, dt_bias_off = 0, gdn_norm_off = 0;
  model::LinearOffs q_proj{}, k_proj{}, v_proj{}, o_proj{};
  std::size_t q_norm_off = 0, k_norm_off = 0;
  model::LinearOffs gate_proj{}, up_proj{}, down_proj{};
};

model::LinearOffs probe_and_place(const Safetensors& st, Bump& bump, const std::string& stem, int rows, int cols) {
  model::LinearOffs o = model::probe_linear(st, stem, rows, cols);
  model::place_linear_offs(bump, o, k_align_bytes);
  return o;
}

LayerLayout build_layer_layout(const Safetensors& st, const Config& cfg, int layer_idx) {
  const std::string pfx = std::string(cfg.lm_root()) + "layers." + std::to_string(layer_idx) + ".";
  LayerLayout lay{};
  lay.kind = cfg.layer_kinds[static_cast<std::size_t>(layer_idx)];
  Bump bump = Bump::measure();
  lay.ln1_off = model::bump_align_off(bump, std::size_t(cfg.hidden) * sizeof(float));
  lay.ln2_off = model::bump_align_off(bump, std::size_t(cfg.hidden) * sizeof(float));
  if (lay.kind == LayerKind::gated_deltanet) {
    lay.conv_w_off = model::bump_align_off(bump, std::size_t(cfg.linear_qkv_dim()) * std::size_t(cfg.linear_conv_k) * sizeof(float));
    lay.a_log_off = model::bump_align_off(bump, std::size_t(cfg.linear_v_heads) * sizeof(float));
    lay.dt_bias_off = model::bump_align_off(bump, std::size_t(cfg.linear_v_heads) * sizeof(float));
    lay.gdn_norm_off = model::bump_align_off(bump, std::size_t(cfg.linear_v_head_dim) * sizeof(float));
  } else if (cfg.has_qk_norm) {
    lay.q_norm_off = model::bump_align_off(bump, std::size_t(cfg.head_dim) * sizeof(float));
    lay.k_norm_off = model::bump_align_off(bump, std::size_t(cfg.head_dim) * sizeof(float));
  }
  lay.meta_bytes = round_up(bump.bytes(), k_align_bytes);
  if (lay.meta_bytes > bump.bytes()) (void)bump.alloc<std::byte>(lay.meta_bytes - bump.bytes(), 1);

  if (lay.kind == LayerKind::gated_deltanet) {
    lay.in_proj_qkv = probe_and_place(st, bump, pfx + "linear_attn.in_proj_qkv", cfg.linear_qkv_dim(), cfg.hidden);
    lay.in_proj_z = probe_and_place(st, bump, pfx + "linear_attn.in_proj_z", cfg.linear_value_dim(), cfg.hidden);
    lay.in_proj_a = probe_and_place(st, bump, pfx + "linear_attn.in_proj_a", cfg.linear_v_heads, cfg.hidden);
    lay.in_proj_b = probe_and_place(st, bump, pfx + "linear_attn.in_proj_b", cfg.linear_v_heads, cfg.hidden);
    lay.out_proj = probe_and_place(st, bump, pfx + "linear_attn.out_proj", cfg.hidden, cfg.linear_value_dim());
  } else {
    const int q_rows = cfg.has_attn_gate ? 2 * cfg.q_dim() : cfg.q_dim();
    lay.q_proj = probe_and_place(st, bump, pfx + "self_attn.q_proj", q_rows, cfg.hidden);
    lay.k_proj = probe_and_place(st, bump, pfx + "self_attn.k_proj", cfg.kv_dim(), cfg.hidden);
    lay.v_proj = probe_and_place(st, bump, pfx + "self_attn.v_proj", cfg.kv_dim(), cfg.hidden);
    lay.o_proj = probe_and_place(st, bump, pfx + "self_attn.o_proj", cfg.hidden, cfg.q_dim());
  }
  lay.gate_proj = probe_and_place(st, bump, pfx + "mlp.gate_proj", cfg.ffn, cfg.hidden);
  lay.up_proj = probe_and_place(st, bump, pfx + "mlp.up_proj", cfg.ffn, cfg.hidden);
  lay.down_proj = probe_and_place(st, bump, pfx + "mlp.down_proj", cfg.hidden, cfg.ffn);
  lay.bytes = round_up(bump.bytes(), k_align_bytes);
  return lay;
}

void run_deltanet_mixer(nn::Ctx& c, const Config& cfg, const LayerLayout& lay, const std::byte* base,
                        const __nv_bfloat16* x_norm, __nv_bfloat16* attn_out, int tokens) {
  const auto f32_at = [&](std::size_t off) -> const float* {
    return base ? reinterpret_cast<const float*>(base + off) : nullptr;
  };
  const gdn::Shape shape{
      .k_heads = cfg.linear_k_heads, .v_heads = cfg.linear_v_heads, .head_dim = cfg.linear_v_head_dim,
      .conv_k = cfg.linear_conv_k, .rms_eps = cfg.rms_eps, .head_map = gdn::HeadMap::grouped,
  };
  const int qkv_dim = shape.qkv_dim(), key_dim = shape.key_dim(), val_dim = shape.value_dim();
  auto qkv_raw = c.alloc<__nv_bfloat16>(tokens, qkv_dim);
  auto z = c.alloc<__nv_bfloat16>(tokens, val_dim);
  auto a = c.alloc<__nv_bfloat16>(tokens, shape.v_heads);
  auto b = c.alloc<__nv_bfloat16>(tokens, shape.v_heads);
  model::linear_forward(c, model::bind_linear_slot(base, lay.in_proj_qkv), {x_norm, tokens, cfg.hidden}, qkv_raw);
  model::linear_forward(c, model::bind_linear_slot(base, lay.in_proj_z), {x_norm, tokens, cfg.hidden}, z);
  model::linear_forward(c, model::bind_linear_slot(base, lay.in_proj_a), {x_norm, tokens, cfg.hidden}, a);
  model::linear_forward(c, model::bind_linear_slot(base, lay.in_proj_b), {x_norm, tokens, cfg.hidden}, b);

  auto qkv_conv = c.alloc<__nv_bfloat16>(tokens, qkv_dim);
  auto g_buf = c.alloc<float>(tokens, shape.v_heads);
  auto beta_buf = c.alloc<float>(tokens, shape.v_heads);
  auto core_out = c.alloc<__nv_bfloat16>(tokens, val_dim);
  auto wy_ws = c.alloc_ws(gdn::prefill_workspace_bytes(shape, tokens), k_align_bytes);
  if (!c.is_measuring()) {
    gdn::conv1d_silu(qkv_raw.data, f32_at(lay.conv_w_off), nullptr, nullptr, qkv_conv.data,
                     tokens, qkv_dim, shape.conv_k, c.stream);
    gdn::compute_gates(a.data, b.data, f32_at(lay.a_log_off), f32_at(lay.dt_bias_off), tokens,
                       shape.v_heads, g_buf.data, beta_buf.data, c.stream);
    gdn::prefill(shape, qkv_conv.data, qkv_conv.data + key_dim, qkv_conv.data + 2 * key_dim,
                 qkv_dim, qkv_dim, qkv_dim, g_buf.data, beta_buf.data, nullptr, nullptr,
                 core_out.data, tokens, c.stream, wy_ws.data, wy_ws.bytes);
    gdn::rms_norm_gated_silu(core_out.data, z.data, f32_at(lay.gdn_norm_off), tokens * shape.v_heads,
                             shape.head_dim, shape.rms_eps, core_out.data, c.stream);
  }
  model::linear_forward(c, model::bind_linear_slot(base, lay.out_proj), {core_out.data, tokens, val_dim},
                        {attn_out, tokens, cfg.hidden});
}

void run_gqa_mixer(nn::Ctx& c, const Config& cfg, const LayerLayout& lay, const std::byte* base,
                   const __nv_bfloat16* x_norm, __nv_bfloat16* attn_out, int tokens) {
  const auto f32_at = [&](std::size_t off) -> const float* {
    return base ? reinterpret_cast<const float*>(base + off) : nullptr;
  };
  const int q_dim = cfg.q_dim(), kv_dim = cfg.kv_dim();
  auto q = c.alloc<__nv_bfloat16>(tokens, q_dim);
  auto gate = cfg.has_attn_gate ? c.alloc<__nv_bfloat16>(tokens, q_dim) : nn::Tensor<__nv_bfloat16>{};
  if (cfg.has_attn_gate) {
    auto qg_scope = c.scope();
    auto q_gate = c.alloc<__nv_bfloat16>(tokens, 2 * q_dim);
    model::linear_forward(c, model::bind_linear_slot(base, lay.q_proj), {x_norm, tokens, cfg.hidden}, q_gate);
    if (!c.is_measuring()) gdn::split_q_gate(q_gate.data, q.data, gate.data, tokens, cfg.q_heads, cfg.head_dim, c.stream);
  } else {
    model::linear_forward(c, model::bind_linear_slot(base, lay.q_proj), {x_norm, tokens, cfg.hidden}, q);
  }
  auto k = c.alloc<__nv_bfloat16>(tokens, kv_dim);
  auto v = c.alloc<__nv_bfloat16>(tokens, kv_dim);
  model::linear_forward(c, model::bind_linear_slot(base, lay.k_proj), {x_norm, tokens, cfg.hidden}, k);
  model::linear_forward(c, model::bind_linear_slot(base, lay.v_proj), {x_norm, tokens, cfg.hidden}, v);

  auto attn_core = c.alloc<__nv_bfloat16>(tokens, q_dim);
  if (!c.is_measuring()) {
    if (cfg.has_qk_norm) {
      norm::rms_norm(q.data, f32_at(lay.q_norm_off), tokens * cfg.q_heads, cfg.head_dim, cfg.rms_eps, q.data, c.stream);
      norm::rms_norm(k.data, f32_at(lay.k_norm_off), tokens * cfg.kv_heads, cfg.head_dim, cfg.rms_eps, k.data, c.stream);
    }
    kernels::rope::Args rope_args{};
    rope_args.q = q.data; rope_args.k = k.data; rope_args.tokens = tokens;
    rope_args.q_heads = cfg.q_heads; rope_args.kv_heads = cfg.kv_heads;
    rope_args.q_row_stride = q_dim; rope_args.k_row_stride = kv_dim;
    rope_args.params = {.theta = cfg.rope_theta, .head_dim = cfg.head_dim, .rotary_dim = cfg.rotary_dim};
    kernels::rope::apply_neox(rope_args, c.stream);

    kernels::GqaPrefill gqa{};
    gqa.q = q.data; gqa.k = k.data; gqa.v = v.data; gqa.out = attn_core.data;
    gqa.tokens = tokens; gqa.kv_len = tokens; gqa.q_heads = cfg.q_heads; gqa.kv_heads = cfg.kv_heads;
    gqa.head_dim = cfg.head_dim; gqa.attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
    gqa.causal = true;
    kernels::gqa_prefill(gqa, c.stream);
    if (cfg.has_attn_gate) gdn::mul_sigmoid_inplace(attn_core.data, gate.data, std::size_t(tokens) * std::size_t(q_dim), c.stream);
  }
  model::linear_forward(c, model::bind_linear_slot(base, lay.o_proj), {attn_core.data, tokens, q_dim},
                        {attn_out, tokens, cfg.hidden});
}

void run_layer(nn::Ctx& c, const Config& cfg, const LayerLayout& lay, const std::byte* base,
               __nv_bfloat16* h, int tokens) {
  const auto f32_at = [&](std::size_t off) -> const float* {
    return base ? reinterpret_cast<const float*>(base + off) : nullptr;
  };
  {
    auto attn_scope = c.scope();
    auto x_norm = c.alloc<__nv_bfloat16>(tokens, cfg.hidden);
    auto attn_out = c.alloc<__nv_bfloat16>(tokens, cfg.hidden);
    if (!c.is_measuring()) norm::rms_norm(h, f32_at(lay.ln1_off), tokens, cfg.hidden, cfg.rms_eps, x_norm.data, c.stream);
    if (lay.kind == LayerKind::gated_deltanet) run_deltanet_mixer(c, cfg, lay, base, x_norm.data, attn_out.data, tokens);
    else run_gqa_mixer(c, cfg, lay, base, x_norm.data, attn_out.data, tokens);
    if (!c.is_measuring()) norm::add_inplace(h, attn_out.data, std::size_t(tokens) * std::size_t(cfg.hidden), c.stream);
  }
  {
    auto mlp_scope = c.scope();
    auto x_norm = c.alloc<__nv_bfloat16>(tokens, cfg.hidden);
    if (!c.is_measuring()) norm::rms_norm(h, f32_at(lay.ln2_off), tokens, cfg.hidden, cfg.rms_eps, x_norm.data, c.stream);
    const int max_chunk = std::min(tokens, k_mlp_chunk);
    auto gate = c.alloc<__nv_bfloat16>(max_chunk, cfg.ffn);
    auto up = c.alloc<__nv_bfloat16>(max_chunk, cfg.ffn);
    auto down = c.alloc<__nv_bfloat16>(max_chunk, cfg.hidden);
    for (int r0 = 0; r0 < tokens; r0 += k_mlp_chunk) {
      const int rows = std::min(k_mlp_chunk, tokens - r0);
      const __nv_bfloat16* x_chunk = x_norm.data ? (x_norm.data + std::size_t(r0) * cfg.hidden) : nullptr;
      model::linear_forward(c, model::bind_linear_slot(base, lay.gate_proj), {x_chunk, rows, cfg.hidden},
                            {gate.data, rows, cfg.ffn});
      model::linear_forward(c, model::bind_linear_slot(base, lay.up_proj), {x_chunk, rows, cfg.hidden},
                            {up.data, rows, cfg.ffn});
      if (!c.is_measuring()) gdn::silu_mul(gate.data, up.data, gate.data, std::size_t(rows) * std::size_t(cfg.ffn), c.stream);
      model::linear_forward(c, model::bind_linear_slot(base, lay.down_proj), {gate.data, rows, cfg.ffn},
                            {down.data, rows, cfg.hidden});
      if (!c.is_measuring()) {
        norm::add_inplace(h + std::size_t(r0) * cfg.hidden, down.data, std::size_t(rows) * std::size_t(cfg.hidden), c.stream);
      }
    }
  }
}

void stage_layer_meta(const Safetensors& st, PinnedUploader& loader, const Config& cfg, const LayerLayout& lay,
                      int layer_idx, std::byte* dst) {
  const std::string pfx = std::string(cfg.lm_root()) + "layers." + std::to_string(layer_idx) + ".";
  model::read_f32_vec(st, loader, pfx + "input_layernorm.weight", static_cast<std::size_t>(cfg.hidden),
                      1.0f, reinterpret_cast<float*>(dst + lay.ln1_off));
  model::read_f32_vec(st, loader, pfx + "post_attention_layernorm.weight", static_cast<std::size_t>(cfg.hidden),
                      1.0f, reinterpret_cast<float*>(dst + lay.ln2_off));
  if (lay.kind == LayerKind::gated_deltanet) {
    const std::size_t conv_elems = std::size_t(cfg.linear_qkv_dim()) * std::size_t(cfg.linear_conv_k);
    model::read_f32_vec(st, loader, pfx + "linear_attn.conv1d.weight", conv_elems, 0.0f,
                        reinterpret_cast<float*>(dst + lay.conv_w_off));
    model::read_f32_vec(st, loader, pfx + "linear_attn.A_log", static_cast<std::size_t>(cfg.linear_v_heads),
                        0.0f, reinterpret_cast<float*>(dst + lay.a_log_off));
    model::read_f32_vec(st, loader, pfx + "linear_attn.dt_bias", static_cast<std::size_t>(cfg.linear_v_heads),
                        0.0f, reinterpret_cast<float*>(dst + lay.dt_bias_off));
    model::read_f32_vec(st, loader, pfx + "linear_attn.norm.weight", static_cast<std::size_t>(cfg.linear_v_head_dim),
                        0.0f, reinterpret_cast<float*>(dst + lay.gdn_norm_off));
  } else if (cfg.has_qk_norm) {
    model::read_f32_vec(st, loader, pfx + "self_attn.q_norm.weight", static_cast<std::size_t>(cfg.head_dim),
                        1.0f, reinterpret_cast<float*>(dst + lay.q_norm_off));
    model::read_f32_vec(st, loader, pfx + "self_attn.k_norm.weight", static_cast<std::size_t>(cfg.head_dim),
                        1.0f, reinterpret_cast<float*>(dst + lay.k_norm_off));
  }
}

void collect_layer_slices(const Safetensors& st, const Config& cfg, const LayerLayout& lay, int layer_idx,
                          std::vector<std::pair<std::size_t, ByteSource>>& out) {
  const std::string pfx = std::string(cfg.lm_root()) + "layers." + std::to_string(layer_idx) + ".";
  out.reserve(out.size() + 24);
  if (lay.kind == LayerKind::gated_deltanet) {
    model::collect_linear_slices(st, pfx + "linear_attn.in_proj_qkv", lay.in_proj_qkv, out);
    model::collect_linear_slices(st, pfx + "linear_attn.in_proj_z", lay.in_proj_z, out);
    model::collect_linear_slices(st, pfx + "linear_attn.in_proj_a", lay.in_proj_a, out);
    model::collect_linear_slices(st, pfx + "linear_attn.in_proj_b", lay.in_proj_b, out);
    model::collect_linear_slices(st, pfx + "linear_attn.out_proj", lay.out_proj, out);
  } else {
    model::collect_linear_slices(st, pfx + "self_attn.q_proj", lay.q_proj, out);
    model::collect_linear_slices(st, pfx + "self_attn.k_proj", lay.k_proj, out);
    model::collect_linear_slices(st, pfx + "self_attn.v_proj", lay.v_proj, out);
    model::collect_linear_slices(st, pfx + "self_attn.o_proj", lay.o_proj, out);
  }
  model::collect_linear_slices(st, pfx + "mlp.gate_proj", lay.gate_proj, out);
  model::collect_linear_slices(st, pfx + "mlp.up_proj", lay.up_proj, out);
  model::collect_linear_slices(st, pfx + "mlp.down_proj", lay.down_proj, out);
}

struct EmbedSource {
  os::MappedFile file;
  Dtype dtype = Dtype::bf16;
  std::size_t offset_bytes = 0;
  int vocab = 0, hidden = 0;
  std::vector<float> scales;

  void gather(std::span<const std::int32_t> ids, std::vector<__nv_bfloat16>& out) const {
    const std::size_t tokens = ids.size();
    out.resize(tokens * std::size_t(hidden));
    const std::size_t elem_bytes = dtype == Dtype::i8 ? 1u : (dtype == Dtype::f32 ? 4u : 2u);
    const std::size_t row_bytes = std::size_t(hidden) * elem_bytes;
    std::vector<std::byte> row_buf(row_bytes);
    for (std::size_t t = 0; t < tokens; ++t) {
      const std::int32_t id = ids[t];
      TELA_CHECK(id >= 0 && id < vocab, "qwen35::encode: token id out of vocabulary range");
      const std::size_t off = offset_bytes + std::size_t(id) * row_bytes;
      __nv_bfloat16* dst = out.data() + t * std::size_t(hidden);
      if (dtype == Dtype::bf16) {
        file.read_cached(off, dst, row_bytes);
      } else if (dtype == Dtype::i8) {
        file.read_cached(off, row_buf.data(), row_bytes);
        const auto* src = reinterpret_cast<const std::int8_t*>(row_buf.data());
        const float sc = scales[static_cast<std::size_t>(id)];
        for (int c = 0; c < hidden; ++c) dst[c] = tela::from_f32<__nv_bfloat16>(static_cast<float>(src[c]) * sc);
      } else if (dtype == Dtype::f16) {
        file.read_cached(off, row_buf.data(), row_bytes);
        const auto* src = reinterpret_cast<const __half*>(row_buf.data());
        for (int c = 0; c < hidden; ++c) dst[c] = tela::from_f32<__nv_bfloat16>(tela::to_f32(src[c]));
      } else {
        file.read_cached(off, row_buf.data(), row_bytes);
        const auto* src = reinterpret_cast<const float*>(row_buf.data());
        for (int c = 0; c < hidden; ++c) dst[c] = tela::from_f32<__nv_bfloat16>(src[c]);
      }
    }
  }
};

}  // namespace

bool is_qwen35_checkpoint(const Safetensors& st) {
  const auto pfx = detect_qwen35_prefix(st);
  if (!pfx) return false;
  const std::string lm(root_of(*pfx));
  for (int i = 0; i < 4; ++i) {
    const std::string p = lm + "layers." + std::to_string(i) + ".linear_attn.";
    if (st.has(p + "A_log") || has_linear_stem(st, p + "in_proj_qkv")) return true;
  }
  return false;
}

Config Config::load(const Safetensors& st, const fs::path& config_json) {
  const auto pfx = detect_qwen35_prefix(st);
  TELA_CHECK(pfx.has_value(), st.path().string() + ": not a Qwen3.5 checkpoint");

  Config cfg{};
  cfg.key_prefix = *pfx;
  const std::string lm(cfg.lm_root());
  const TensorView& emb = st.at(lm + "embed_tokens.weight");
  TELA_CHECK(emb.shape.size() == 2, st.path().string() + ": embed_tokens.weight must be rank 2");
  cfg.vocab = static_cast<int>(emb.shape[0]);
  cfg.hidden = static_cast<int>(emb.shape[1]);
  cfg.has_final_norm = st.has(lm + "norm.weight");

  int first_gdn = -1, first_gqa = -1;
  for (int i = 0;; ++i) {
    const std::string p = lm + "layers." + std::to_string(i) + ".";
    if (!st.has(p + "input_layernorm.weight")) break;
    const bool is_gdn = st.has(p + "linear_attn.A_log") || has_linear_stem(st, p + "linear_attn.in_proj_qkv");
    const bool is_gqa = has_linear_stem(st, p + "self_attn.q_proj");
    TELA_CHECK(is_gdn != is_gqa, st.path().string() + ": ambiguous layer " + std::to_string(i));
    cfg.layer_kinds.push_back(is_gdn ? LayerKind::gated_deltanet : LayerKind::full_gqa);
    if (is_gdn && first_gdn < 0) first_gdn = i;
    if (is_gqa && first_gqa < 0) first_gqa = i;
  }
  cfg.layers = static_cast<int>(cfg.layer_kinds.size());
  TELA_CHECK(cfg.layers > 0, st.path().string() + ": zero layers found");

  const model::LinearLayout mlp0 = model::probe_linear(st, lm + "layers.0.mlp.gate_proj", 0, cfg.hidden).layout;
  cfg.ffn = mlp0.rows;
  cfg.weight_kind = mlp0.kind;
  cfg.group_size = mlp0.group_size > 0 ? mlp0.group_size : 64;

  if (first_gdn >= 0) {
    const std::string lp = lm + "layers." + std::to_string(first_gdn) + ".linear_attn.";
    const TensorView& a_log = st.at(lp + "A_log");
    const TensorView& norm_w = st.at(lp + "norm.weight");
    const TensorView& conv_w = st.at(lp + "conv1d.weight");
    TELA_CHECK(a_log.shape.size() == 1 && norm_w.shape.size() == 1, st.path().string() + ": invalid linear_attn shapes");
    TELA_CHECK(conv_w.shape.size() == 2 || conv_w.shape.size() == 3, st.path().string() + ": invalid conv1d rank");
    cfg.linear_v_heads = static_cast<int>(a_log.shape[0]);
    cfg.linear_v_head_dim = static_cast<int>(norm_w.shape[0]);
    cfg.linear_k_head_dim = cfg.linear_v_head_dim;
    cfg.linear_conv_k = static_cast<int>(conv_w.shape.back());
    const int rem = static_cast<int>(conv_w.shape[0]) - cfg.linear_v_heads * cfg.linear_v_head_dim;
    TELA_CHECK(rem > 0 && (rem % (2 * cfg.linear_k_head_dim)) == 0, st.path().string() + ": invalid linear_k_heads");
    cfg.linear_k_heads = rem / (2 * cfg.linear_k_head_dim);
    TELA_CHECK(cfg.linear_v_heads % cfg.linear_k_heads == 0, st.path().string() + ": v_heads not divisible by k_heads");
  }
  if (first_gqa >= 0) {
    const std::string sp = lm + "layers." + std::to_string(first_gqa) + ".self_attn.";
    cfg.has_qk_norm = st.has(sp + "q_norm.weight") && st.has(sp + "k_norm.weight");
    if (cfg.has_qk_norm) cfg.head_dim = static_cast<int>(st.at(sp + "q_norm.weight").shape[0]);
    const model::LinearLayout q_spec = model::probe_linear(st, sp + "q_proj", 0, cfg.hidden).layout;
    const model::LinearLayout k_spec = model::probe_linear(st, sp + "k_proj", 0, cfg.hidden).layout;
    const model::LinearLayout o_spec = model::probe_linear(st, sp + "o_proj", cfg.hidden, 0).layout;
    const int q_dim = o_spec.cols;
    TELA_CHECK(q_dim > 0 && (q_dim % cfg.head_dim) == 0 && k_spec.rows > 0 && (k_spec.rows % cfg.head_dim) == 0,
               st.path().string() + ": invalid full-attention projection dims");
    cfg.has_attn_gate = (q_spec.rows == 2 * q_dim);
    TELA_CHECK(q_spec.rows == q_dim || cfg.has_attn_gate, st.path().string() + ": unexpected q_proj rows");
    cfg.q_heads = q_dim / cfg.head_dim;
    cfg.kv_heads = k_spec.rows / cfg.head_dim;
    TELA_CHECK(cfg.q_heads % cfg.kv_heads == 0, st.path().string() + ": q_heads not divisible by kv_heads");
    cfg.rotary_dim = cfg.head_dim / 4;
  }

  fs::path json_path = config_json;
  if (json_path.empty()) {
    std::error_code ec;
    const fs::path base_dir = fs::is_directory(st.path(), ec) ? st.path() : st.path().parent_path();
    const fs::path cfg_dir = st.config_dir();
    for (const fs::path& dir : {base_dir, cfg_dir}) {
      if (dir.empty()) continue;
      for (const char* name : {"config.json", "qwen35_config.json"}) {
        const fs::path cand = dir / name;
        if (fs::is_regular_file(cand, ec) && !ec) {
          json_path = cand;
          break;
        }
      }
      if (!json_path.empty()) break;
    }
  }
  merge_qwen35_json(json_path, cfg);
  merge_qwen35_metadata(st, cfg);
  if (cfg.num_hidden_layers <= 0) cfg.num_hidden_layers = cfg.layers;
  return cfg;
}

struct Encoder::Impl {
  Config cfg{};
  int device = 0, loaded_layers = 0;
  std::size_t vram_budget_bytes = 0, slot_bytes = 0;
  std::unique_ptr<text_encoder::Tokenizer> tokenizer;
  EmbedSource embed;
  std::vector<float> final_norm_host;
  std::vector<LayerLayout> layouts;
  std::vector<std::size_t> layer_bytes;
  std::unique_ptr<Safetensors> st_direct;
  std::vector<std::vector<std::byte>> direct_meta;
  std::vector<std::vector<Copy>> direct_copies;
  PinnedUploader uploader{"qwen35_upload"};
  Arena weights_arena, scratch_arena, final_norm_arena;
  int resident_layers = 0, ring_slots = 0;

  ~Impl() noexcept { release_vram(); }

  void release_vram() noexcept {
    gpu::NothrowDeviceGuard dg(device);
    uploader.release_gpu();
    weights_arena.release();
    scratch_arena.release();
    final_norm_arena.release();
    resident_layers = 0;
    ring_slots = 0;
  }

  std::size_t measure_scratch(int tokens, int stop_layer, bool apply_final_norm) const {
    nn::Ctx meas = nn::Ctx::measure();
    (void)meas.alloc<__nv_bfloat16>(tokens, cfg.hidden);
    for (int l = 0; l <= stop_layer; ++l) {
      auto s = meas.scope();
      run_layer(meas, cfg, layouts[static_cast<std::size_t>(l)], nullptr, nullptr, tokens);
    }
    if (apply_final_norm) {
      auto s = meas.scope();
      (void)meas.alloc<__nv_bfloat16>(tokens, cfg.hidden);
    }
    return meas.total_bytes(k_align_bytes);
  }

  void ensure_weights_plan(int active_layers, std::size_t scratch_bytes, cudaStream_t stream) {
    const std::size_t fixed_bytes =
        cfg.has_final_norm ? round_up(std::size_t(cfg.hidden) * sizeof(float), k_align_bytes) : 0;
    const std::size_t owned = weights_arena.capacity() + scratch_arena.capacity() + final_norm_arena.capacity();
    const std::size_t avail = vram::usable_bytes(device, owned, vram_budget_bytes, scratch_bytes + fixed_bytes);
    const std::span<const std::size_t> active_sizes(layer_bytes.data(), static_cast<std::size_t>(active_layers));
    const vram::RingPlan plan =
        vram::pick_ring_plan(avail, active_sizes, slot_bytes, k_pcie_gbps_default, k_block_compute_ms_default);
    if (plan.resident_layers < active_layers && avail < slot_bytes) {
      throw std::runtime_error(oom_message(device, "qwen35: insufficient VRAM for a single layer ring slot"));
    }

    const bool need_vram = (plan.resident_layers > 0 || plan.ring_slots > 0) && weights_arena.capacity() == 0;
    if (plan.resident_layers != resident_layers || plan.ring_slots != ring_slots || need_vram) {
      uploader.drain();
      resident_layers = 0;
      ring_slots = 0;
      weights_arena.release();
      std::size_t resident_bytes = 0;
      for (int i = 0; i < plan.resident_layers; ++i) resident_bytes += layer_bytes[static_cast<std::size_t>(i)];
      weights_arena.resize(resident_bytes + std::size_t(plan.ring_slots) * slot_bytes);
      std::size_t off = 0;
      for (int i = 0; i < plan.resident_layers; ++i) {
        model::upload_layer_direct(uploader, direct_copies[static_cast<std::size_t>(i)], weights_arena.at(off), stream);
        off += layer_bytes[static_cast<std::size_t>(i)];
      }
      resident_layers = plan.resident_layers;
      ring_slots = plan.ring_slots;
      if (plan.resident_layers < active_layers) {
        perf::state().note("qwen35.ring_stream", "direct_safetensors_ring");
      }
    }
    if (cfg.has_final_norm && final_norm_arena.capacity() < fixed_bytes) {
      final_norm_arena.resize(fixed_bytes);
      uploader.upload(final_norm_arena.at(0), final_norm_host.data(), final_norm_host.size() * sizeof(float), stream);
    }
  }
};

Encoder::Encoder(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
Encoder::~Encoder() noexcept = default;
Encoder::Encoder(Encoder&& other) noexcept = default;
Encoder& Encoder::operator=(Encoder&& other) noexcept = default;

std::unique_ptr<Encoder> Encoder::open(const fs::path& checkpoint, const fs::path& tokenizer_path,
                                       const OpenOptions& opts) {
  const fs::path resolved = Safetensors::resolve_checkpoint_path(checkpoint);
  auto st = std::make_unique<Safetensors>(resolved, "model.language_model.");
  if (!st->has("model.language_model.embed_tokens.weight")) st = std::make_unique<Safetensors>(resolved, "model.");
  TELA_CHECK(is_qwen35_checkpoint(*st), checkpoint.string() + ": not a Qwen3.5 checkpoint");

  auto impl = std::make_unique<Impl>();
  impl->cfg = Config::load(*st, opts.config_json);
  impl->vram_budget_bytes = opts.vram_budget_bytes;
  if (opts.device >= 0) impl->device = opts.device;
  else CUDA_CHECK(cudaGetDevice(&impl->device));

  const int load_count = (opts.max_layers > 0 && opts.max_layers < impl->cfg.layers) ? opts.max_layers : impl->cfg.layers;
  TELA_CHECK(load_count > 0, "qwen35::open: load_count must be positive");
  impl->loaded_layers = load_count;

  if (!tokenizer_path.empty()) {
    impl->tokenizer = std::make_unique<text_encoder::Tokenizer>(tokenizer_path);
  } else {
    std::error_code ec;
    const fs::path base_dir = fs::is_directory(resolved, ec) ? resolved : resolved.parent_path();
    if (fs::is_regular_file(base_dir / "tokenizer.json", ec) && !ec) {
      impl->tokenizer = std::make_unique<text_encoder::Tokenizer>(base_dir / "tokenizer.json");
    }
  }

  const std::string lm(impl->cfg.lm_root());
  const TensorView& emb_v = st->at(lm + "embed_tokens.weight");
  const ByteSource emb_src = st->slice(emb_v);
  TELA_CHECK(emb_src.file != nullptr, "qwen35::open: embed_tokens has no mapped shard");
  impl->embed.file = os::MappedFile(emb_src.file->path());
  impl->embed.dtype = emb_v.dtype;
  impl->embed.offset_bytes = emb_src.offset_bytes;
  impl->embed.vocab = impl->cfg.vocab;
  impl->embed.hidden = impl->cfg.hidden;
  if (emb_v.dtype == Dtype::i8) {
    impl->embed.scales.resize(static_cast<std::size_t>(impl->cfg.vocab));
    model::read_f32_vec(*st, impl->uploader, lm + "embed_tokens.weight_scale",
                        static_cast<std::size_t>(impl->cfg.vocab), 0.0f, impl->embed.scales.data());
  }
  if (impl->cfg.has_final_norm) {
    impl->final_norm_host.resize(static_cast<std::size_t>(impl->cfg.hidden));
    model::read_f32_vec(*st, impl->uploader, lm + "norm.weight", static_cast<std::size_t>(impl->cfg.hidden),
                        1.0f, impl->final_norm_host.data());
  }

  impl->layouts.reserve(static_cast<std::size_t>(load_count));
  impl->layer_bytes.reserve(static_cast<std::size_t>(load_count));
  for (int i = 0; i < load_count; ++i) {
    LayerLayout lay = build_layer_layout(*st, impl->cfg, i);
    impl->slot_bytes = std::max(impl->slot_bytes, lay.bytes);
    impl->layer_bytes.push_back(lay.bytes);
    impl->layouts.push_back(lay);
  }
  impl->direct_meta.resize(static_cast<std::size_t>(load_count));
  impl->direct_copies.resize(static_cast<std::size_t>(load_count));
  for (int i = 0; i < load_count; ++i) {
    const LayerLayout& lay = impl->layouts[static_cast<std::size_t>(i)];
    auto& meta = impl->direct_meta[static_cast<std::size_t>(i)];
    meta.assign(lay.meta_bytes, std::byte{0});
    stage_layer_meta(*st, impl->uploader, impl->cfg, lay, i, meta.data());

    auto& cps = impl->direct_copies[static_cast<std::size_t>(i)];
    cps.push_back(Copy{meta.data(), 0, meta.size(), nullptr});
    std::vector<std::pair<std::size_t, ByteSource>> slices;
    collect_layer_slices(*st, impl->cfg, lay, i, slices);
    for (const auto& [off, src] : slices) cps.push_back(Copy{src.ptr(), off, src.bytes, src.file});
  }
  st->drop_pages();
  impl->st_direct = std::move(st);
  return std::unique_ptr<Encoder>(new Encoder(std::move(impl)));
}

const Config& Encoder::config() const noexcept { return impl_->cfg; }
int Encoder::loaded_layers() const noexcept { return impl_->loaded_layers; }
bool Encoder::is_direct_stream() const noexcept { return true; }
const text_encoder::Tokenizer* Encoder::tokenizer() const noexcept { return impl_->tokenizer.get(); }

void Encoder::set_vram_budget(std::size_t bytes) {
  gpu::DeviceGuard dg(impl_->device);
  if (bytes != impl_->vram_budget_bytes) {
    impl_->vram_budget_bytes = bytes;
    impl_->release_vram();
  }
}

void Encoder::release_vram() noexcept {
  if (impl_) impl_->release_vram();
}

EncodeResult Encoder::encode(const EncodeRequest& req, cudaStream_t stream) {
  TELA_CHECK(!req.ids.empty(), "qwen35::encode: empty token id span");
  TELA_CHECK(!req.tap_layers.empty(), "qwen35::encode: empty tap_layers span");
  if (req.apply_final_norm) TELA_CHECK(impl_->cfg.has_final_norm, "qwen35::encode: norm.weight is absent");

  int stop_layer = -1;
  for (int tap : req.tap_layers) {
    TELA_CHECK(tap >= 0 && tap < impl_->loaded_layers, "qwen35::encode: tap layer out of loaded range");
    stop_layer = std::max(stop_layer, tap);
  }

  gpu::DeviceGuard dg(impl_->device);
  const int tokens = static_cast<int>(req.ids.size());
  const int active_layers = stop_layer + 1;
  const std::size_t scratch_bytes = impl_->measure_scratch(tokens, stop_layer, req.apply_final_norm);
  impl_->ensure_weights_plan(active_layers, scratch_bytes, stream);
  if (impl_->scratch_arena.capacity() < scratch_bytes) impl_->scratch_arena.resize(scratch_bytes);

  std::vector<__nv_bfloat16> h_embed;
  impl_->embed.gather(req.ids, h_embed);

  nn::Ctx c = nn::Ctx::over(impl_->scratch_arena.at(0), impl_->scratch_arena.capacity(), stream);
  auto h = c.alloc<__nv_bfloat16>(tokens, impl_->cfg.hidden);
  impl_->uploader.upload(h.data, h_embed.data(), h_embed.size() * sizeof(__nv_bfloat16), stream);

  std::size_t resident_bytes = 0;
  for (int i = 0; i < impl_->resident_layers; ++i) resident_bytes += impl_->layer_bytes[static_cast<std::size_t>(i)];

  Pieces stream_pieces;
  stream_pieces.slot_bytes = impl_->slot_bytes;
  std::unique_ptr<Ring> ring;
  if (impl_->resident_layers < active_layers) {
    stream_pieces.copies.reserve(static_cast<std::size_t>(active_layers - impl_->resident_layers));
    for (int l = impl_->resident_layers; l < active_layers; ++l) {
      stream_pieces.copies.push_back(impl_->direct_copies[static_cast<std::size_t>(l)]);
    }
    ring = std::make_unique<Ring>(stream_pieces, impl_->ring_slots,
                                  impl_->weights_arena.at(resident_bytes), stream, &impl_->uploader);
    ring->prefetch();
  }

  EncodeResult result{};
  result.tokens = tokens;
  result.hidden = impl_->cfg.hidden;
  result.taps.resize(req.tap_layers.size());
  const std::size_t out_elems = std::size_t(tokens) * std::size_t(impl_->cfg.hidden);

  std::size_t res_off = 0;
  for (int l = 0; l <= stop_layer; ++l) {
    const LayerLayout& lay = impl_->layouts[static_cast<std::size_t>(l)];
    if (l < impl_->resident_layers) {
      run_layer(c, impl_->cfg, lay, impl_->weights_arena.at(res_off), h.data, tokens);
      res_off += impl_->layer_bytes[static_cast<std::size_t>(l)];
    } else {
      Ring::Guard g = ring->lease(l - impl_->resident_layers);
      run_layer(c, impl_->cfg, lay, g.ptr, h.data, tokens);
      g.release();
    }

    for (std::size_t ti = 0; ti < req.tap_layers.size(); ++ti) {
      if (req.tap_layers[ti] != l) continue;
      result.taps[ti].resize(out_elems);
      const __nv_bfloat16* src_dev = h.data;
      auto tap_scope = c.scope();
      if (req.apply_final_norm && l == stop_layer) {
        auto normed = c.alloc<__nv_bfloat16>(tokens, impl_->cfg.hidden);
        norm::rms_norm(h.data, reinterpret_cast<const float*>(impl_->final_norm_arena.at(0)),
                       tokens, impl_->cfg.hidden, impl_->cfg.rms_eps, normed.data, stream);
        src_dev = normed.data;
      }
      impl_->uploader.download(result.taps[ti].data(), src_dev, out_elems * sizeof(__nv_bfloat16), stream);
    }
  }
  gpu::sync_download(stream);
  return result;
}

}  // namespace tela::qwen35
