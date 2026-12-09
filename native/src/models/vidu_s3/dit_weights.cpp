#include "models/vidu_s3/dit.h"

#include "core/check.h"
#include "core/log.h"
#include "core/math.h"
#include "core/safetensors.h"

#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <string>
#include <utility>
#include <vector>

namespace h3::vidu_s3 {
namespace {

constexpr std::size_t k_align_bytes = LayerTable::k_align_bytes;

std::vector<float> resolve_timesteps(const BackboneConfig& cfg, const DitLoadOptions& opts) {
  std::vector<float> ts = opts.timesteps;
  if (ts.empty()) {
    ts = cfg.is_avatar() ? std::vector<float>{0.0f, 0.75f, 0.953125f, 1.0f} : std::vector<float>{0.0f, 0.75f, 1.0f};
  }
  H3_CHECK(ts.size() >= 2 && ts.front() == 0.0f && ts.back() == 1.0f,
             "vidu_s3: timesteps must start at 0.0 and end at 1.0 with >= 2 points");
  for (std::size_t i = 1; i < ts.size(); ++i) {
    H3_CHECK(std::isfinite(ts[i]) && ts[i] > ts[i - 1], "vidu_s3: timesteps must strictly increase");
  }
  return ts;
}

std::uint64_t compute_weights_hash(const std::filesystem::path& path, const BackboneConfig& cfg,
                                   std::span<const float> schedule, std::span<const std::size_t> layer_sizes) noexcept {
  std::uint64_t h = 0xcbf29ce484222325ull;
  auto mix = [&](std::uint64_t v) { h = (h ^ v) * 0x100000001b3ull; };
  const std::string ps = path.string();
  for (unsigned char c : ps) mix(c);
  mix(static_cast<std::uint64_t>(cfg.task));
  mix(static_cast<std::uint64_t>(cfg.variant));
  mix(static_cast<std::uint64_t>(cfg.weight_kind));
  mix(static_cast<std::uint64_t>(cfg.hidden));
  mix(static_cast<std::uint64_t>(cfg.layers));
  mix(static_cast<std::uint64_t>(cfg.num_experts));
  mix(static_cast<std::uint64_t>(cfg.expert_hidden));
  mix(static_cast<std::uint64_t>(cfg.top_k));
  for (float t : schedule) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &t, sizeof(bits));
    mix(bits);
  }
  for (std::size_t sz : layer_sizes) mix(sz);
  return h;
}

}  // namespace

GlobalWeights bind_global_weights(const GlobalLayout& layout, const std::byte* base, bool measuring) noexcept {
  GlobalWeights g{};
  if (!measuring && base == nullptr) return g;
  auto bind_lin = [&](const LinearLayout& lo) { return measuring ? dummy_linear_slot(lo) : lo.bind(base); };
  g.patch_linear = bind_lin(layout.patch_linear);
  g.c_proj = bind_lin(layout.c_proj);
  if (layout.has_audio) g.a_linear = bind_lin(layout.a_linear);
  g.final_linear = bind_lin(layout.final_linear);
  if (!measuring) {
    g.patch_norm = reinterpret_cast<const __nv_bfloat16*>(base + layout.patch_norm_off);
    if (layout.has_audio) g.a_norm = reinterpret_cast<const __nv_bfloat16*>(base + layout.a_norm_off);
    g.final_scale = reinterpret_cast<const __nv_bfloat16*>(base + layout.final_scale_off);
  }
  return g;
}

LayerWeights bind_layer_weights(const LayerLayout& layout, const std::byte* slot, bool measuring) noexcept {
  LayerWeights l{};
  if (!measuring && slot == nullptr) return l;
  auto bind_lin = [&](const LinearLayout& lo) { return measuring ? dummy_linear_slot(lo) : lo.bind(slot); };
  l.x_qkv = bind_lin(layout.x_qkv);
  l.x_proj = bind_lin(layout.x_proj);
  l.c_qkv = bind_lin(layout.c_qkv);
  l.c_proj = bind_lin(layout.c_proj);
  l.a_qkv = bind_lin(layout.a_qkv);
  l.a_proj = bind_lin(layout.a_proj);
  l.x_fc1 = bind_lin(layout.x_fc1);
  l.x_fc2 = bind_lin(layout.x_fc2);
  l.c_fc1 = bind_lin(layout.c_fc1);
  l.c_fc2 = bind_lin(layout.c_fc2);
  l.a_fc1 = bind_lin(layout.a_fc1);
  l.a_fc2 = bind_lin(layout.a_fc2);
  if (layout.x_moe.present) l.x_moe = measuring ? dummy_moe(layout.x_moe) : bind_moe(layout.x_moe, slot);
  if (!measuring) {
    l.x_mod = reinterpret_cast<const __nv_bfloat16*>(slot + layout.x_mod_off);
    l.c_mod = reinterpret_cast<const __nv_bfloat16*>(slot + layout.c_mod_off);
    if (layout.has_audio) l.a_mod = reinterpret_cast<const __nv_bfloat16*>(slot + layout.a_mod_off);
    l.q_norm = reinterpret_cast<const __nv_bfloat16*>(slot + layout.q_norm_off);
    l.k_norm = reinterpret_cast<const __nv_bfloat16*>(slot + layout.k_norm_off);
    l.c_q_norm = reinterpret_cast<const __nv_bfloat16*>(slot + layout.c_q_norm_off);
    l.c_k_norm = reinterpret_cast<const __nv_bfloat16*>(slot + layout.c_k_norm_off);
    if (layout.has_audio) {
      l.a_q_norm = reinterpret_cast<const __nv_bfloat16*>(slot + layout.a_q_norm_off);
      l.a_k_norm = reinterpret_cast<const __nv_bfloat16*>(slot + layout.a_k_norm_off);
    }
    if (layout.has_r_embed) l.r_embed = reinterpret_cast<const __nv_bfloat16*>(slot + layout.r_embed_off);
  }
  return l;
}

HostWeights load_host_weights(const std::filesystem::path& path, const DitLoadOptions& opts) {
  const auto t0 = std::chrono::steady_clock::now();
  const std::filesystem::path resolved = Safetensors::resolve_checkpoint_path(path);
  Safetensors st(resolved);
  const BackboneConfig cfg = BackboneConfig::load(st, resolved);
  H3_CHECK(!cfg.is_refiner(), "vidu_s3::Dit: checkpoint is a Stage-2 Refiner, not a Stage-1 Backbone");
  if (cfg.is_pro()) {
    H3_CHECK(cfg.num_experts > 0 && cfg.expert_hidden > 0 && cfg.top_k > 0 && cfg.top_k <= cfg.num_experts,
               "vidu_s3::Dit: incomplete Pro MoE dimensions in checkpoint");
  }
  H3_CHECK(cfg.hidden > 0 && cfg.heads > 0 && cfg.head_dim > 0 && cfg.ffn > 0 && cfg.text_dim > 0,
             "vidu_s3::Dit: incomplete backbone dimensions in checkpoint");
  H3_CHECK(std::isfinite(opts.i0_renoise_t) && opts.i0_renoise_t >= 0.0f && opts.i0_renoise_t <= 1.0f,
             "vidu_s3::Dit: i0_renoise_t must be in [0.0, 1.0]");
  H3_CHECK(cfg.is_avatar() || opts.i0_renoise_t == 0.0f, "vidu_s3::Dit: i0_renoise_t is only valid for Avatar");

  HostWeights host;
  host.cfg = cfg;
  host.timesteps = resolve_timesteps(cfg, opts);
  host.schedule = host.timesteps;
  if (cfg.is_avatar() && opts.i0_renoise_t > 0.0f) host.schedule.push_back(opts.i0_renoise_t);

  const auto t_embs = precompute_timestep_embeds(st, host.schedule, cfg.hidden, cfg.fp32_silu);
  const auto final_scale = precompute_final_scale_bf16(st, t_embs, cfg.hidden);
  const std::span<const std::vector<__nv_bfloat16>> t0_span(t_embs.data(), 1);

  GlobalLayout& gl = host.global_layout;
  gl.has_audio = cfg.is_avatar();
  gl.patch_linear = inspect_linear(st, "patch_embed.0", cfg.hidden, cfg.video_channels, true);
  gl.c_proj = inspect_linear(st, "c_embed.y_proj", cfg.hidden, cfg.text_dim, true);
  if (gl.has_audio) {
    gl.a_linear = inspect_linear(st, "a_embed.0", cfg.hidden, cfg.dac_channels + cfg.speech_channels, true);
  }
  gl.final_linear = inspect_linear(st, "final_layer.linear", cfg.video_channels, cfg.hidden, true);

  std::size_t g_cursor = 0;
  place_linear(gl.patch_linear, g_cursor, k_align_bytes);
  gl.patch_norm_off = advance_aligned(g_cursor, std::size_t(cfg.hidden) * sizeof(__nv_bfloat16), k_align_bytes);
  place_linear(gl.c_proj, g_cursor, k_align_bytes);
  if (gl.has_audio) {
    place_linear(gl.a_linear, g_cursor, k_align_bytes);
    gl.a_norm_off = advance_aligned(g_cursor, std::size_t(cfg.hidden) * sizeof(__nv_bfloat16), k_align_bytes);
  }
  place_linear(gl.final_linear, g_cursor, k_align_bytes);
  gl.final_scale_off = advance_aligned(g_cursor, final_scale.size() * sizeof(__nv_bfloat16), k_align_bytes);
  gl.total_bytes = round_up(g_cursor, k_align_bytes);
  host.global_bytes.resize(gl.total_bytes);

  PinnedUploader loader("vidu_dit_load");
  std::vector<HostCopy> copies;
  std::byte* const gbase = host.global_bytes.data();
  queue_linear(st, "patch_embed.0", gl.patch_linear, gbase, copies);
  queue_or_convert<__nv_bfloat16>(st, "patch_embed.1.weight", {cfg.hidden},
                                  reinterpret_cast<__nv_bfloat16*>(gbase + gl.patch_norm_off), copies);
  queue_linear(st, "c_embed.y_proj", gl.c_proj, gbase, copies);
  if (gl.has_audio) {
    queue_linear(st, "a_embed.0", gl.a_linear, gbase, copies);
    queue_or_convert<__nv_bfloat16>(st, "a_embed.1.weight", {cfg.hidden},
                                    reinterpret_cast<__nv_bfloat16*>(gbase + gl.a_norm_off), copies);
  }
  queue_linear(st, "final_layer.linear", gl.final_linear, gbase, copies);
  if (!copies.empty()) loader.read_host_batch(copies);
  std::memcpy(gbase + gl.final_scale_off, final_scale.data(), final_scale.size() * sizeof(__nv_bfloat16));

  host.layer_layouts.resize(static_cast<std::size_t>(cfg.layers));
  std::vector<std::size_t> layer_sizes(static_cast<std::size_t>(cfg.layers));
  const std::size_t x_mod_bytes = host.schedule.size() * 4u * std::size_t(cfg.hidden) * sizeof(__nv_bfloat16);
  const std::size_t single_mod_bytes = 4u * std::size_t(cfg.hidden) * sizeof(__nv_bfloat16);
  const std::size_t qk_norm_bytes = std::size_t(cfg.head_dim) * sizeof(__nv_bfloat16);
  const std::size_t r_emb_bytes =
      std::size_t(cfg.reference_embeddings) * std::size_t(cfg.head_dim) * sizeof(__nv_bfloat16);

  for (int layer = 0; layer < cfg.layers; ++layer) {
    const std::string p = "vidu_blocks." + std::to_string(layer) + ".";
    const bool is_last = (layer == cfg.layers - 1);
    const bool is_moe = cfg.is_pro() && (layer > 0);
    const int x_fc1_rows = cfg.is_pro() ? cfg.ffn : (2 * cfg.ffn);
    const int c_fc1_rows = cfg.is_pro() ? cfg.cond_ffn : (2 * cfg.cond_ffn);
    const int a_fc1_rows = cfg.is_pro() ? cfg.cond_ffn : (2 * cfg.ffn);
    const int a_fc2_cols = cfg.is_pro() ? cfg.cond_ffn : cfg.ffn;
    LayerLayout& ll = host.layer_layouts[static_cast<std::size_t>(layer)];
    ll.has_audio = cfg.is_avatar();
    ll.has_r_embed = cfg.reference_embeddings > 0 && st.has(p + "self_attention.r_embed.weight");

    ll.x_qkv = inspect_linear(st, p + "self_attention.x_qkv", 3 * cfg.hidden, cfg.hidden, true);
    ll.x_proj = inspect_linear(st, p + "self_attention.x_proj", cfg.hidden, cfg.hidden, true);
    ll.c_qkv = inspect_linear(st, p + "self_attention.c_qkv", 3 * cfg.hidden, cfg.hidden, true);
    ll.c_proj = inspect_linear(st, p + "self_attention.c_proj", cfg.hidden, cfg.hidden, !is_last);
    if (is_moe) {
      ll.x_moe = inspect_moe(st, p + "x_mlp", cfg);
    } else {
      ll.x_fc1 = inspect_linear(st, p + "x_mlp.linear_fc1", x_fc1_rows, cfg.hidden, true);
      ll.x_fc2 = inspect_linear(st, p + "x_mlp.linear_fc2", cfg.hidden, cfg.ffn, true);
    }
    ll.c_fc1 = inspect_linear(st, p + "c_mlp.linear_fc1", c_fc1_rows, cfg.hidden, !is_last);
    ll.c_fc2 = inspect_linear(st, p + "c_mlp.linear_fc2", cfg.hidden, cfg.cond_ffn, !is_last);
    if (ll.has_audio) {
      ll.a_qkv = inspect_linear(st, p + "self_attention.a_qkv", 3 * cfg.hidden, cfg.hidden, true);
      ll.a_proj = inspect_linear(st, p + "self_attention.a_proj", cfg.hidden, cfg.hidden, true);
      ll.a_fc1 = inspect_linear(st, p + "a_mlp.linear_fc1", a_fc1_rows, cfg.hidden, true);
      ll.a_fc2 = inspect_linear(st, p + "a_mlp.linear_fc2", cfg.hidden, a_fc2_cols, true);
    }

    std::size_t cursor = 0;
    ll.x_mod_off = advance_aligned(cursor, x_mod_bytes, k_align_bytes);
    ll.c_mod_off = advance_aligned(cursor, single_mod_bytes, k_align_bytes);
    if (ll.has_audio) ll.a_mod_off = advance_aligned(cursor, single_mod_bytes, k_align_bytes);
    ll.q_norm_off = advance_aligned(cursor, qk_norm_bytes, k_align_bytes);
    ll.k_norm_off = advance_aligned(cursor, qk_norm_bytes, k_align_bytes);
    ll.c_q_norm_off = advance_aligned(cursor, qk_norm_bytes, k_align_bytes);
    ll.c_k_norm_off = advance_aligned(cursor, qk_norm_bytes, k_align_bytes);
    if (ll.has_audio) {
      ll.a_q_norm_off = advance_aligned(cursor, qk_norm_bytes, k_align_bytes);
      ll.a_k_norm_off = advance_aligned(cursor, qk_norm_bytes, k_align_bytes);
    }
    if (ll.has_r_embed) ll.r_embed_off = advance_aligned(cursor, r_emb_bytes, k_align_bytes);

    place_linear(ll.x_qkv, cursor, k_align_bytes);
    place_linear(ll.x_proj, cursor, k_align_bytes);
    place_linear(ll.c_qkv, cursor, k_align_bytes);
    place_linear(ll.c_proj, cursor, k_align_bytes);
    if (is_moe) {
      place_moe(ll.x_moe, cursor, k_align_bytes);
    } else {
      place_linear(ll.x_fc1, cursor, k_align_bytes);
      place_linear(ll.x_fc2, cursor, k_align_bytes);
    }
    place_linear(ll.c_fc1, cursor, k_align_bytes);
    place_linear(ll.c_fc2, cursor, k_align_bytes);
    if (ll.has_audio) {
      place_linear(ll.a_qkv, cursor, k_align_bytes);
      place_linear(ll.a_proj, cursor, k_align_bytes);
      place_linear(ll.a_fc1, cursor, k_align_bytes);
      place_linear(ll.a_fc2, cursor, k_align_bytes);
    }
    ll.total_bytes = round_up(cursor, k_align_bytes);
    layer_sizes[static_cast<std::size_t>(layer)] = ll.total_bytes;
  }

  host.store = LayerTable::open(layer_sizes, opts.spill_dir);
  for (int layer = 0; layer < cfg.layers; ++layer) {
    const std::string p = "vidu_blocks." + std::to_string(layer) + ".";
    const LayerLayout& ll = host.layer_layouts[static_cast<std::size_t>(layer)];
    std::byte* dst = host.store.stage(layer);
    copies.clear();

    const auto x_mod = precompute_adaln_bf16(st, p + "x_adamod", t_embs, cfg.hidden, cfg.fp32_silu);
    const auto c_mod = precompute_adaln_bf16(st, p + "c_adamod", t0_span, cfg.hidden, cfg.fp32_silu);
    std::memcpy(dst + ll.x_mod_off, x_mod.data(), x_mod_bytes);
    std::memcpy(dst + ll.c_mod_off, c_mod.data(), single_mod_bytes);
    if (ll.has_audio) {
      const auto a_mod = precompute_adaln_bf16(st, p + "a_adamod", t0_span, cfg.hidden, cfg.fp32_silu);
      std::memcpy(dst + ll.a_mod_off, a_mod.data(), single_mod_bytes);
    }

    queue_or_convert<__nv_bfloat16>(st, p + "self_attention.q_layernorm.weight", {cfg.head_dim},
                                    reinterpret_cast<__nv_bfloat16*>(dst + ll.q_norm_off), copies);
    queue_or_convert<__nv_bfloat16>(st, p + "self_attention.k_layernorm.weight", {cfg.head_dim},
                                    reinterpret_cast<__nv_bfloat16*>(dst + ll.k_norm_off), copies);
    queue_or_convert<__nv_bfloat16>(st, p + "self_attention.c_q_layernorm.weight", {cfg.head_dim},
                                    reinterpret_cast<__nv_bfloat16*>(dst + ll.c_q_norm_off), copies);
    queue_or_convert<__nv_bfloat16>(st, p + "self_attention.c_k_layernorm.weight", {cfg.head_dim},
                                    reinterpret_cast<__nv_bfloat16*>(dst + ll.c_k_norm_off), copies);
    if (ll.has_audio) {
      queue_or_convert<__nv_bfloat16>(st, p + "self_attention.a_q_layernorm.weight", {cfg.head_dim},
                                      reinterpret_cast<__nv_bfloat16*>(dst + ll.a_q_norm_off), copies);
      queue_or_convert<__nv_bfloat16>(st, p + "self_attention.a_k_layernorm.weight", {cfg.head_dim},
                                      reinterpret_cast<__nv_bfloat16*>(dst + ll.a_k_norm_off), copies);
    }
    if (ll.has_r_embed) {
      queue_or_convert<__nv_bfloat16>(st, p + "self_attention.r_embed.weight", {cfg.reference_embeddings, cfg.head_dim},
                                      reinterpret_cast<__nv_bfloat16*>(dst + ll.r_embed_off), copies);
    }

    queue_linear(st, p + "self_attention.x_qkv", ll.x_qkv, dst, copies);
    queue_linear(st, p + "self_attention.x_proj", ll.x_proj, dst, copies);
    queue_linear(st, p + "self_attention.c_qkv", ll.c_qkv, dst, copies);
    queue_linear(st, p + "self_attention.c_proj", ll.c_proj, dst, copies);
    if (ll.x_moe.present) {
      queue_moe(st, p + "x_mlp", ll.x_moe, dst, copies);
    } else {
      queue_linear(st, p + "x_mlp.linear_fc1", ll.x_fc1, dst, copies);
      queue_linear(st, p + "x_mlp.linear_fc2", ll.x_fc2, dst, copies);
    }
    queue_linear(st, p + "c_mlp.linear_fc1", ll.c_fc1, dst, copies);
    queue_linear(st, p + "c_mlp.linear_fc2", ll.c_fc2, dst, copies);
    if (ll.has_audio) {
      queue_linear(st, p + "self_attention.a_qkv", ll.a_qkv, dst, copies);
      queue_linear(st, p + "self_attention.a_proj", ll.a_proj, dst, copies);
      queue_linear(st, p + "a_mlp.linear_fc1", ll.a_fc1, dst, copies);
      queue_linear(st, p + "a_mlp.linear_fc2", ll.a_fc2, dst, copies);
    }
    if (!copies.empty()) loader.read_host_batch(copies);
    host.store.commit(layer);
    if (host.store.spilled() && ((layer + 1) % 4 == 0)) st.drop_pages();
  }
  st.drop_pages();

  if (opts.allow_pin && !host.store.spilled() && !host.store.pin(0, "vidu_dit_weights_unpinned")) {
    log("[tela:perf]", "event=vidu_dit_pin_fallback reason=host_pin_unavailable impact=pageable_stream");
  }
  host.pieces = host.store.pieces();
  host.weights_hash = compute_weights_hash(resolved, cfg, host.schedule, layer_sizes);

  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const char* host_kind = host.store.spilled() ? "spill" : (host.is_pinned() ? "pinned" : "pageable");
  log("vidu_s3",
      std::format("task={} layers={} hidden={} host={} gb={:.2f} slot_mb={:.1f} load_s={:.2f}",
                  cfg.is_avatar() ? "avatar" : "editing", cfg.layers, cfg.hidden, host_kind,
                  static_cast<double>(host.store.total_bytes() + gl.total_bytes) / 1e9,
                  static_cast<double>(host.slot_bytes()) / 1048576.0, sec));
  return host;
}

}  // namespace h3::vidu_s3
