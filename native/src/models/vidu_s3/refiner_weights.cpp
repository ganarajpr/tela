#include "models/vidu_s3/refiner.h"

#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/log.h"
#include "core/math.h"
#include "core/safetensors.h"

#include <array>
#include <chrono>
#include <cstring>
#include <format>
#include <string>
#include <type_traits>
#include <vector>

namespace h3::vidu_s3 {
namespace {

constexpr std::size_t k_align_bytes = LayerTable::k_align_bytes;
constexpr int k_upscaler_gn_groups = 32;

struct StreamSpec {
  const char* attn_pfx;
  const char* qk_pfx;
  const char* mlp_pfx;
  const char* mod_pfx;
  int mod_times;
};

constexpr StreamSpec k_video_stream{"self_attention.x_", "self_attention.", "x_mlp.linear_", "x_adamod", 2};
constexpr StreamSpec k_audio_stream{"self_attention.a_", "self_attention.a_", "a_mlp.linear_", "a_adamod", 1};

template <class ByteT, class Conv3dFn, class Conv2dFn, class GnFn>
void walk_upscaler(ByteT* base, const BackboneConfig& cfg, std::size_t& cursor, Conv3dFn&& on_c3, Conv2dFn&& on_c2,
                   GnFn&& on_gn) {
  using FloatPtr = std::conditional_t<std::is_const_v<ByteT>, const float*, float*>;
  auto alloc_f32 = [&](std::size_t n) -> FloatPtr {
    const std::size_t off = advance_aligned(cursor, n * sizeof(float), k_align_bytes);
    return base ? reinterpret_cast<FloatPtr>(base + off) : nullptr;
  };
  auto do_c3 = [&](int sec, int idx, int sub, int c_in, int c_out) {
    FloatPtr w = alloc_f32(3u * static_cast<std::size_t>(c_out) * static_cast<std::size_t>(c_in) * 9u);
    FloatPtr b = alloc_f32(static_cast<std::size_t>(c_out));
    on_c3(sec, idx, sub, c_in, c_out, w, b);
  };
  auto do_c2 = [&](int c_in, int c_out) {
    FloatPtr w = alloc_f32(static_cast<std::size_t>(c_out) * static_cast<std::size_t>(c_in) * 9u);
    FloatPtr b = alloc_f32(static_cast<std::size_t>(c_out));
    on_c2(c_in, c_out, w, b);
  };
  auto do_gn = [&](int sec, int idx, int sub, int c) {
    FloatPtr w = alloc_f32(static_cast<std::size_t>(c));
    FloatPtr b = alloc_f32(static_cast<std::size_t>(c));
    on_gn(sec, idx, sub, c, w, b);
  };
  auto do_block = [&](int sec, int idx, int c) {
    do_c3(sec, idx, 0, c, c);
    do_gn(sec, idx, 0, c);
    do_c3(sec, idx, 1, c, c);
    do_gn(sec, idx, 1, c);
  };

  const int c_vid = cfg.video_channels;
  const int c_up = cfg.upscaler_channels;
  do_c3(0, 0, 0, c_vid, c_up);
  do_gn(0, 0, 0, c_up);
  for (int i = 0; i < cfg.upscaler_blocks; ++i) do_block(1, i, c_up);
  do_c2(c_up, 4 * c_up);
  for (int i = 0; i < cfg.upscaler_blocks; ++i) do_block(2, i, c_up);
  do_c3(3, 0, 0, c_up, c_vid);
}

void load_conv3d_transposed(const Safetensors& st, const std::string& base, int c_in, int c_out, float* w_kt,
                            float* bias) {
  expect_float(st, base + ".weight", {c_out, c_in, 3, 3, 3});
  expect_float(st, base + ".bias", {c_out});
  const std::vector<float> raw = read_as<float>(st, base + ".weight");
  for (int co = 0; co < c_out; ++co) {
    for (int ci = 0; ci < c_in; ++ci) {
      for (int kt = 0; kt < 3; ++kt) {
        const float* src_k =
            raw.data() +
            ((static_cast<std::size_t>(co) * static_cast<std::size_t>(c_in) + static_cast<std::size_t>(ci)) * 3u +
             static_cast<std::size_t>(kt)) *
                9u;
        float* dst_k = w_kt + ((static_cast<std::size_t>(kt) * static_cast<std::size_t>(c_out) +
                                static_cast<std::size_t>(co)) *
                                   static_cast<std::size_t>(c_in) +
                               static_cast<std::size_t>(ci)) *
                                  9u;
        std::memcpy(dst_k, src_k, 9u * sizeof(float));
      }
    }
  }
  read_into(st, base + ".bias", bias, static_cast<std::size_t>(c_out));
}

void load_conv2d(const Safetensors& st, const std::string& base, int c_in, int c_out, float* w, float* bias) {
  expect_float(st, base + ".weight", {c_out, c_in, 3, 3});
  expect_float(st, base + ".bias", {c_out});
  read_into(st, base + ".weight", w, static_cast<std::size_t>(c_out) * static_cast<std::size_t>(c_in) * 9u);
  read_into(st, base + ".bias", bias, static_cast<std::size_t>(c_out));
}

void load_gn(const Safetensors& st, const std::string& base, int c, float* w, float* bias) {
  expect_float(st, base + ".weight", {c});
  expect_float(st, base + ".bias", {c});
  read_into(st, base + ".weight", w, static_cast<std::size_t>(c));
  read_into(st, base + ".bias", bias, static_cast<std::size_t>(c));
}

std::string upscaler_block_prefix(int sec, int idx) {
  return (sec == 1 ? "upscaler.res_blocks." : "upscaler.post_upsample_res_blocks.") + std::to_string(idx);
}

void load_upscaler_weights(const Safetensors& st, std::byte* base, const BackboneConfig& cfg) {
  std::size_t cursor = 0;
  walk_upscaler(
      base, cfg, cursor,
      [&](int sec, int idx, int sub, int c_in, int c_out, float* w, float* b) {
        const std::string name = sec == 0   ? "upscaler.initial_conv"
                                 : sec == 3 ? "upscaler.final_conv"
                                            : upscaler_block_prefix(sec, idx) + (sub == 0 ? ".conv1" : ".conv2");
        load_conv3d_transposed(st, name, c_in, c_out, w, b);
      },
      [&](int c_in, int c_out, float* w, float* b) { load_conv2d(st, "upscaler.upsampler.conv", c_in, c_out, w, b); },
      [&](int sec, int idx, int sub, int c, float* w, float* b) {
        const std::string name =
            sec == 0 ? "upscaler.initial_norm" : upscaler_block_prefix(sec, idx) + (sub == 0 ? ".norm1" : ".norm2");
        load_gn(st, name, c, w, b);
      });
}

RefinerStreamLayout inspect_stream(const Safetensors& st, const std::string& block_pfx, const StreamSpec& sp,
                                   const BackboneConfig& cfg) {
  const int h = cfg.hidden;
  const int ffn = cfg.ffn;
  RefinerStreamLayout sl{};
  sl.qkv = inspect_linear(st, block_pfx + sp.attn_pfx + "qkv", 3 * h, h, true);
  sl.proj = inspect_linear(st, block_pfx + sp.attn_pfx + "proj", h, h, true);
  sl.fc1 = inspect_linear(st, block_pfx + sp.mlp_pfx + "fc1", 2 * ffn, h, true);
  sl.fc2 = inspect_linear(st, block_pfx + sp.mlp_pfx + "fc2", h, ffn, true);
  return sl;
}

bool same_linear_layout(const LinearLayout& a, const LinearLayout& b) noexcept {
  return a.kind == b.kind && a.rows == b.rows && a.cols == b.cols && a.group_size == b.group_size &&
         a.padded_cols == b.padded_cols && a.num_ranks == b.num_ranks && a.row_sharded == b.row_sharded &&
         a.has_bias == b.has_bias && a.present == b.present;
}

bool same_stream_layout(const RefinerStreamLayout& a, const RefinerStreamLayout& b) noexcept {
  return same_linear_layout(a.qkv, b.qkv) && same_linear_layout(a.proj, b.proj) && same_linear_layout(a.fc1, b.fc1) &&
         same_linear_layout(a.fc2, b.fc2);
}

void place_stream(RefinerStreamLayout& sl, const StreamSpec& sp, const BackboneConfig& cfg,
                  std::size_t& cursor) noexcept {
  const std::size_t qk_bytes = static_cast<std::size_t>(cfg.head_dim) * sizeof(__nv_bfloat16);
  const std::size_t mod_bytes =
      static_cast<std::size_t>(sp.mod_times) * static_cast<std::size_t>(cfg.hidden) * sizeof(float);
  place_linear(sl.qkv, cursor, k_align_bytes);
  place_linear(sl.proj, cursor, k_align_bytes);
  sl.q_ln_off = advance_aligned(cursor, qk_bytes, k_align_bytes);
  sl.k_ln_off = advance_aligned(cursor, qk_bytes, k_align_bytes);
  place_linear(sl.fc1, cursor, k_align_bytes);
  place_linear(sl.fc2, cursor, k_align_bytes);
  sl.scale_off = advance_aligned(cursor, mod_bytes, k_align_bytes);
  sl.gate_off = advance_aligned(cursor, mod_bytes, k_align_bytes);
  sl.mlp_scale_off = advance_aligned(cursor, mod_bytes, k_align_bytes);
  sl.mlp_gate_off = advance_aligned(cursor, mod_bytes, k_align_bytes);
}

RefinerStreamWeights bind_stream(const std::byte* slot, const RefinerStreamLayout& sl, bool measuring) noexcept {
  RefinerStreamWeights sw{};
  auto bind_lin = [&](const LinearLayout& lo) { return measuring ? dummy_linear_slot(lo) : lo.bind(slot); };
  sw.qkv = bind_lin(sl.qkv);
  sw.proj = bind_lin(sl.proj);
  sw.fc1 = bind_lin(sl.fc1);
  sw.fc2 = bind_lin(sl.fc2);
  if (!measuring) {
    sw.q_ln = reinterpret_cast<const __nv_bfloat16*>(slot + sl.q_ln_off);
    sw.k_ln = reinterpret_cast<const __nv_bfloat16*>(slot + sl.k_ln_off);
    sw.scale = reinterpret_cast<const float*>(slot + sl.scale_off);
    sw.gate = reinterpret_cast<const float*>(slot + sl.gate_off);
    sw.mlp_scale = reinterpret_cast<const float*>(slot + sl.mlp_scale_off);
    sw.mlp_gate = reinterpret_cast<const float*>(slot + sl.mlp_gate_off);
  }
  return sw;
}

void copy_stream_mod(const std::vector<float>& flat, int num_times, int hidden, std::byte* slot,
                     const RefinerStreamLayout& sl) {
  const std::size_t h = static_cast<std::size_t>(hidden);
  const std::size_t row_bytes = h * sizeof(float);
  float* dsts[4] = {
      reinterpret_cast<float*>(slot + sl.scale_off),
      reinterpret_cast<float*>(slot + sl.gate_off),
      reinterpret_cast<float*>(slot + sl.mlp_scale_off),
      reinterpret_cast<float*>(slot + sl.mlp_gate_off),
  };
  for (int ti = 0; ti < num_times; ++ti) {
    const float* src_t = flat.data() + static_cast<std::size_t>(ti) * 4u * h;
    for (int part = 0; part < 4; ++part) {
      std::memcpy(dsts[part] + static_cast<std::size_t>(ti) * h, src_t + static_cast<std::size_t>(part) * h, row_bytes);
    }
  }
}

void queue_stream(const Safetensors& st, const std::string& block_pfx, const StreamSpec& sp,
                  const RefinerStreamLayout& sl, const BackboneConfig& cfg,
                  std::span<const std::vector<__nv_bfloat16>> t_embs, std::byte* slot, std::vector<HostCopy>& copies) {
  queue_linear(st, block_pfx + sp.attn_pfx + "qkv", sl.qkv, slot, copies);
  queue_linear(st, block_pfx + sp.attn_pfx + "proj", sl.proj, slot, copies);
  queue_or_convert<__nv_bfloat16>(st, block_pfx + sp.qk_pfx + "q_layernorm.weight", {cfg.head_dim},
                                  reinterpret_cast<__nv_bfloat16*>(slot + sl.q_ln_off), copies);
  queue_or_convert<__nv_bfloat16>(st, block_pfx + sp.qk_pfx + "k_layernorm.weight", {cfg.head_dim},
                                  reinterpret_cast<__nv_bfloat16*>(slot + sl.k_ln_off), copies);
  queue_linear(st, block_pfx + sp.mlp_pfx + "fc1", sl.fc1, slot, copies);
  queue_linear(st, block_pfx + sp.mlp_pfx + "fc2", sl.fc2, slot, copies);
  const std::vector<float> mod = precompute_adaln_refiner_f32(st, block_pfx + sp.mod_pfx, t_embs, cfg.hidden);
  copy_stream_mod(mod, sp.mod_times, cfg.hidden, slot, sl);
}

RefinerFixedLayout build_fixed_layout(const Safetensors& st, const BackboneConfig& cfg) {
  RefinerFixedLayout fl{};
  fl.has_audio = cfg.is_avatar();
  const int c_vid = cfg.video_channels;
  const int h = cfg.hidden;

  std::size_t cursor = 0;
  walk_upscaler(
      static_cast<const std::byte*>(nullptr), cfg, cursor,
      [](int, int, int, int, int, const float*, const float*) {},
      [](int, int, const float*, const float*) {},
      [](int, int, int, int, const float*, const float*) {});

  fl.patch_linear = inspect_linear(st, "patch_embed.0", h, c_vid, true);
  place_linear(fl.patch_linear, cursor, k_align_bytes);
  fl.patch_norm_off = advance_aligned(cursor, static_cast<std::size_t>(h) * sizeof(__nv_bfloat16), k_align_bytes);
  if (fl.has_audio) {
    fl.a_linear = inspect_linear(st, "a_embed.0", h, cfg.dac_channels, true);
    place_linear(fl.a_linear, cursor, k_align_bytes);
    fl.a_norm_off = advance_aligned(cursor, static_cast<std::size_t>(h) * sizeof(__nv_bfloat16), k_align_bytes);
  }
  fl.final_scale_off = advance_aligned(cursor, static_cast<std::size_t>(2) * static_cast<std::size_t>(h) * sizeof(float),
                                       k_align_bytes);
  fl.final_linear = inspect_linear(st, "final_layer.linear", c_vid, h, true);
  place_linear(fl.final_linear, cursor, k_align_bytes);
  fl.total_bytes = round_up(cursor, k_align_bytes);
  return fl;
}

RefinerBlockLayout build_block_layout(const Safetensors& st, const BackboneConfig& cfg) {
  RefinerBlockLayout bl{};
  bl.has_audio = cfg.is_avatar();
  bl.video = inspect_stream(st, "vidu_blocks.0.", k_video_stream, cfg);
  if (bl.has_audio) bl.audio = inspect_stream(st, "vidu_blocks.0.", k_audio_stream, cfg);

  for (int layer = 1; layer < cfg.layers; ++layer) {
    const std::string p = "vidu_blocks." + std::to_string(layer) + ".";
    H3_CHECK(same_stream_layout(bl.video, inspect_stream(st, p, k_video_stream, cfg)),
             st.path().string() + ": refiner video block layout mismatch at layer " + std::to_string(layer));
    if (bl.has_audio) {
      H3_CHECK(same_stream_layout(bl.audio, inspect_stream(st, p, k_audio_stream, cfg)),
               st.path().string() + ": refiner audio block layout mismatch at layer " + std::to_string(layer));
    }
  }

  std::size_t cursor = 0;
  place_stream(bl.video, k_video_stream, cfg, cursor);
  if (bl.has_audio) place_stream(bl.audio, k_audio_stream, cfg, cursor);
  bl.total_bytes = round_up(cursor, k_align_bytes);
  return bl;
}

}  // namespace

RefinerFixedWeights Refiner::bind_fixed_weights(const std::byte* base, const BackboneConfig& cfg,
                                                const RefinerFixedLayout& layout, bool measuring) {
  RefinerFixedWeights fw{};
  auto bind_lin = [&](const LinearLayout& lo) { return measuring ? dummy_linear_slot(lo) : lo.bind(base); };
  fw.patch_linear = bind_lin(layout.patch_linear);
  if (layout.has_audio) fw.a_linear = bind_lin(layout.a_linear);
  fw.final_linear = bind_lin(layout.final_linear);
  if (measuring || base == nullptr) return fw;

  fw.res_blocks.resize(static_cast<std::size_t>(cfg.upscaler_blocks));
  fw.post_res_blocks.resize(static_cast<std::size_t>(cfg.upscaler_blocks));
  std::size_t cursor = 0;
  walk_upscaler(
      base, cfg, cursor,
      [&](int sec, int idx, int sub, int c_in, int c_out, const float* w, const float* b) {
        const RefinerConv3dView v{w, b, c_in, c_out};
        if (sec == 0) fw.initial_conv = v;
        else if (sec == 3) fw.final_conv = v;
        else {
          auto& blk = (sec == 1 ? fw.res_blocks : fw.post_res_blocks)[static_cast<std::size_t>(idx)];
          (sub == 0 ? blk.conv1 : blk.conv2) = v;
        }
      },
      [&](int c_in, int c_out, const float* w, const float* b) { fw.upsampler_conv = {w, b, c_in, c_out}; },
      [&](int sec, int idx, int sub, int, const float* w, const float* b) {
        const RefinerGroupNormView v{w, b};
        if (sec == 0) fw.initial_norm = v;
        else {
          auto& blk = (sec == 1 ? fw.res_blocks : fw.post_res_blocks)[static_cast<std::size_t>(idx)];
          (sub == 0 ? blk.norm1 : blk.norm2) = v;
        }
      });

  fw.patch_norm = reinterpret_cast<const __nv_bfloat16*>(base + layout.patch_norm_off);
  if (layout.has_audio) fw.a_norm = reinterpret_cast<const __nv_bfloat16*>(base + layout.a_norm_off);
  fw.final_scale = reinterpret_cast<const float*>(base + layout.final_scale_off);
  return fw;
}

RefinerBlockWeights Refiner::bind_block_weights(const std::byte* slot, const RefinerBlockLayout& layout,
                                                bool measuring) noexcept {
  RefinerBlockWeights bw{};
  if (!measuring && slot == nullptr) return bw;
  bw.video = bind_stream(slot, layout.video, measuring);
  if (layout.has_audio) bw.audio = bind_stream(slot, layout.audio, measuring);
  return bw;
}

Refiner Refiner::load(const std::filesystem::path& path, std::size_t vram_budget_bytes, cudaStream_t stream,
                      const RefinerLoadOptions& opts) {
  const auto t0 = std::chrono::steady_clock::now();
  const std::filesystem::path ckpt = Safetensors::resolve_checkpoint_path(path);
  const Safetensors st(ckpt);

  Refiner r;
  r.s_.device = opts.device;
  if (r.s_.device < 0) CUDA_CHECK(cudaGetDevice(&r.s_.device));
  gpu::DeviceGuard dg(r.s_.device);

  r.cfg_ = BackboneConfig::load(st, ckpt);
  H3_CHECK(r.cfg_.is_refiner(), "vidu_s3::Refiner::load: checkpoint is not a Vidu-S3 refiner");
  H3_CHECK(r.cfg_.upscaler_channels > 0 && (r.cfg_.upscaler_channels % k_upscaler_gn_groups) == 0,
             "vidu_s3::Refiner::load: upscaler_channels must be positive multiple of 32");
  H3_CHECK(r.cfg_.ffn > 0, "vidu_s3::Refiner::load: invalid ffn size");

  const gpu::Facts facts = gpu::read(r.s_.device);
  r.s_.attn_dev = gpu::device(facts);
  r.s_.sage_path = gpu::pick(facts, {}).precision.dense;
  r.s_.vram_budget_bytes = vram_budget_bytes;

  const int h = r.cfg_.hidden;
  r.fixed_layout_ = build_fixed_layout(st, r.cfg_);
  r.block_layout_ = build_block_layout(st, r.cfg_);
  r.s_.fixed_bytes = r.fixed_layout_.total_bytes;
  r.s_.layer_slot_bytes = r.block_layout_.total_bytes;

  constexpr std::array<float, 2> k_times = {0.0f, 0.5f};
  const auto t_embs = precompute_timestep_embeds(st, k_times, h, false);
  const std::vector<float> final_scale = precompute_final_scale_refiner_f32(st, t_embs, h);

  r.fixed_host_.assign(r.s_.fixed_bytes, std::byte{0});
  std::byte* const fbase = r.fixed_host_.data();
  load_upscaler_weights(st, fbase, r.cfg_);

  PinnedUploader loader("vidu_refiner_load");
  std::vector<HostCopy> copies;
  queue_linear(st, "patch_embed.0", r.fixed_layout_.patch_linear, fbase, copies);
  queue_or_convert<__nv_bfloat16>(st, "patch_embed.1.weight", {h},
                                  reinterpret_cast<__nv_bfloat16*>(fbase + r.fixed_layout_.patch_norm_off), copies);
  if (r.cfg_.is_avatar()) {
    queue_linear(st, "a_embed.0", r.fixed_layout_.a_linear, fbase, copies);
    queue_or_convert<__nv_bfloat16>(st, "a_embed.1.weight", {h},
                                    reinterpret_cast<__nv_bfloat16*>(fbase + r.fixed_layout_.a_norm_off), copies);
  }
  std::memcpy(fbase + r.fixed_layout_.final_scale_off, final_scale.data(), final_scale.size() * sizeof(float));
  queue_linear(st, "final_layer.linear", r.fixed_layout_.final_linear, fbase, copies);
  if (!copies.empty()) loader.read_host_batch(copies);

  r.layer_store_ = LayerTable::open(r.s_.layer_slot_bytes, r.cfg_.layers, opts.spill_dir);
  const std::span<const std::vector<__nv_bfloat16>> t0_only(t_embs.data(), 1);

  for (int layer = 0; layer < r.cfg_.layers; ++layer) {
    std::byte* slot = r.layer_store_.stage(layer);
    const std::string p = "vidu_blocks." + std::to_string(layer) + ".";
    copies.clear();
    queue_stream(st, p, k_video_stream, r.block_layout_.video, r.cfg_, t_embs, slot, copies);
    if (r.cfg_.is_avatar()) queue_stream(st, p, k_audio_stream, r.block_layout_.audio, r.cfg_, t0_only, slot, copies);
    if (!copies.empty()) loader.read_host_batch(copies);
    r.layer_store_.commit(layer);
    if (r.layer_store_.spilled() && ((layer + 1) % 4 == 0)) st.drop_pages();
  }
  st.drop_pages();

  if (opts.allow_pin && !r.layer_store_.spilled() && !r.layer_store_.pin(0, "vidu_refiner_weights_unpinned")) {
    log("[tela:perf]", "event=vidu_refiner_pin_fallback reason=host_pin_unavailable impact=pageable_stream");
  }
  r.layer_pieces_ = r.layer_store_.pieces();
  r.s_.loaded = true;
  if (!opts.defer_upload) r.ensure_device_weights(0, false, stream);

  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  log("vidu_s3",
      std::format("refiner task={} layers={} hidden={} resident={}/{} ring_slots={} slot_mb={:.1f} load_s={:.2f}",
                  r.cfg_.is_avatar() ? "avatar" : "editing", r.cfg_.layers, h, r.s_.resident_layers, r.cfg_.layers,
                  r.s_.ring_slots, static_cast<double>(r.s_.layer_slot_bytes) / 1048576.0, sec));
  return r;
}

}  // namespace h3::vidu_s3
