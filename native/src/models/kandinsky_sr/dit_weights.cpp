#include "models/kandinsky_sr/dit.h"

#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/math.h"
#include "core/parse.h"
#include "core/pinned_uploader.h"
#include "models/common/quantize.h"
#include "models/common/vram.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace h3::models::kandinsky_sr {
namespace {

using linear::Format;

constexpr std::size_t k_align = 256;

Format inspect_linear_format(const Safetensors& st, const std::string& prefix, int rows, int cols, Format target) {
  const std::string w_key = prefix + ".weight";
  if (!st.has(w_key)) throw parse::ValidationError(st.path().string() + ": missing " + w_key);
  const TensorView& w = st.at(w_key);
  const std::int64_t shape[2] = {rows, cols};
  if (w.dtype == Dtype::i8) {
    expect_tensor(st, w_key, Dtype::i8, shape);
    quant::verify_convrot_256(st, prefix, cols);
    return Format::int8;
  }
  expect_float(st, w_key, shape);
  (void)target;
  return Format::bf16;
}

std::string resolve_ff_key(const Safetensors& st, const std::string& blk, bool is_in) {
  const std::string k2d = blk + (is_in ? ".feed_forward.in_layer" : ".feed_forward.out_layer");
  if (st.has(k2d + ".weight")) return k2d;
  const std::string k3d = blk + (is_in ? ".feed_forward.net.0.proj" : ".feed_forward.net.2");
  if (st.has(k3d + ".weight")) return k3d;
  throw parse::ValidationError(st.path().string() + ": missing feed_forward weight under " + blk);
}

void read_raw_bytes(const Safetensors& st, const TensorView& v, void* dst) {
  const ByteSource src = st.slice(v);
  if (src.file) src.file->read_cached(src.offset_bytes, dst, src.bytes);
  else std::memcpy(dst, src.ptr(), src.bytes);
}

void pack_bf16_tensor(const Safetensors& st, const std::string& key, int count, __nv_bfloat16* dst) {
  const TensorView& v = st.at(key);
  if (v.dtype == Dtype::bf16) {
    read_raw_bytes(st, v, dst);
  } else {
    read_into(st, key, dst, static_cast<std::size_t>(count));
  }
}

void pack_linear_into(const Safetensors& st, const std::string& prefix, Format fmt, int rows, int cols,
                      std::byte* base, std::size_t codes_off, std::size_t scale_off, bool has_bias,
                      std::size_t bias_off) {
  const TensorView& w = st.at(prefix + ".weight");
  if (fmt == Format::int8) {
    read_raw_bytes(st, w, base + codes_off);
    quant::read_int8_row_scales(st, prefix, rows, reinterpret_cast<float*>(base + scale_off));
  } else {
    pack_bf16_tensor(st, prefix + ".weight", rows * cols, reinterpret_cast<__nv_bfloat16*>(base + codes_off));
  }
  if (has_bias) {
    pack_bf16_tensor(st, prefix + ".bias", rows, reinterpret_cast<__nv_bfloat16*>(base + bias_off));
  }
}

void pack_fused_qkv_into(const Safetensors& st, const std::string& sa_pfx, Format fmt, int hidden, std::byte* base,
                         std::size_t codes_off, std::size_t scale_off, bool has_bias, std::size_t bias_off) {
  const std::string parts[3] = {sa_pfx + ".to_query", sa_pfx + ".to_key", sa_pfx + ".to_value"};
  const std::size_t elem_size = (fmt == Format::int8) ? sizeof(std::int8_t) : sizeof(__nv_bfloat16);
  const std::size_t part_code_bytes = std::size_t(hidden) * hidden * elem_size;
  for (int p = 0; p < 3; ++p) {
    const TensorView& w = st.at(parts[p] + ".weight");
    if (fmt == Format::int8) {
      read_raw_bytes(st, w, base + codes_off + std::size_t(p) * part_code_bytes);
      quant::read_int8_row_scales(st, parts[p], hidden,
                                  reinterpret_cast<float*>(base + scale_off) + std::size_t(p) * hidden);
    } else {
      pack_bf16_tensor(st, parts[p] + ".weight", hidden * hidden,
                       reinterpret_cast<__nv_bfloat16*>(base + codes_off) + std::size_t(p) * hidden * hidden);
    }
    if (has_bias) {
      pack_bf16_tensor(st, parts[p] + ".bias", hidden,
                       reinterpret_cast<__nv_bfloat16*>(base + bias_off) + std::size_t(p) * hidden);
    }
  }
}

BlockLayout plan_block_layout(const Safetensors& st, const ArchConfig& arch, Format target, int block_idx) {
  const std::string blk = arch.key_prefix + "visual_transformer_blocks." + std::to_string(block_idx);
  const std::string sa = blk + ".self_attention";
  const std::string ff_in = resolve_ff_key(st, blk, true);
  const std::string ff_out = resolve_ff_key(st, blk, false);

  BlockLayout lay;
  const Format fq = inspect_linear_format(st, sa + ".to_query", arch.hidden, arch.hidden, target);
  const Format fk = inspect_linear_format(st, sa + ".to_key", arch.hidden, arch.hidden, target);
  const Format fv = inspect_linear_format(st, sa + ".to_value", arch.hidden, arch.hidden, target);
  const bool bq = st.has(sa + ".to_query.bias");
  const bool bk = st.has(sa + ".to_key.bias");
  const bool bv = st.has(sa + ".to_value.bias");
  if (bq != bk || bk != bv)
    throw parse::ValidationError(st.path().string() + ": inconsistent Q/K/V bias presence in " + sa);

  lay.is_split_qkv = !(fq == fk && fk == fv);
  lay.has_qkv_bias = bq;
  lay.qkv_fmt = fq;
  lay.q_fmt = fq;
  lay.k_fmt = fk;
  lay.v_fmt = fv;
  lay.out_fmt = inspect_linear_format(st, sa + ".out_layer", arch.hidden, arch.hidden, target);
  lay.has_out_bias = st.has(sa + ".out_layer.bias");
  lay.fc1_fmt = inspect_linear_format(st, ff_in, arch.ffn, arch.hidden, target);
  lay.has_fc1_bias = st.has(ff_in + ".bias");
  lay.fc2_fmt = inspect_linear_format(st, ff_out, arch.hidden, arch.ffn, target);
  lay.has_fc2_bias = st.has(ff_out + ".bias");

  if (target == Format::bf16 &&
      (fq == Format::int8 || fk == Format::int8 || fv == Format::int8 || lay.out_fmt == Format::int8 ||
       lay.fc1_fmt == Format::int8 || lay.fc2_fmt == Format::int8)) {
    throw parse::ValidationError(
        st.path().string() +
        ": INT8-ConvRot checkpoint cannot be forced to --quant dit=bf16 (use a BF16 checkpoint or --quant dit=int8)");
  }

  std::size_t off = 0;
  auto alloc = [&](std::size_t bytes) {
    off = round_up(off, k_align);
    const std::size_t at = off;
    off += bytes;
    return at;
  };
  auto alloc_lin = [&](Format fmt, int rows, int cols, bool has_bias, std::size_t& c_off, std::size_t& s_off,
                       std::size_t& b_off) {
    const std::size_t elem = (fmt == Format::int8) ? sizeof(std::int8_t) : sizeof(__nv_bfloat16);
    c_off = alloc(std::size_t(rows) * cols * elem);
    s_off = (fmt == Format::int8) ? alloc(std::size_t(rows) * sizeof(float)) : 0;
    b_off = has_bias ? alloc(std::size_t(rows) * sizeof(__nv_bfloat16)) : 0;
  };

  if (lay.is_split_qkv) {
    alloc_lin(lay.q_fmt, arch.hidden, arch.hidden, lay.has_qkv_bias, lay.q_codes, lay.q_scale, lay.q_bias);
    alloc_lin(lay.k_fmt, arch.hidden, arch.hidden, lay.has_qkv_bias, lay.k_codes, lay.k_scale, lay.k_bias);
    alloc_lin(lay.v_fmt, arch.hidden, arch.hidden, lay.has_qkv_bias, lay.v_codes, lay.v_scale, lay.v_bias);
  } else {
    alloc_lin(lay.qkv_fmt, 3 * arch.hidden, arch.hidden, lay.has_qkv_bias, lay.qkv_codes, lay.qkv_scale, lay.qkv_bias);
  }
  alloc_lin(lay.out_fmt, arch.hidden, arch.hidden, lay.has_out_bias, lay.out_codes, lay.out_scale, lay.out_bias);
  alloc_lin(lay.fc1_fmt, arch.ffn, arch.hidden, lay.has_fc1_bias, lay.fc1_codes, lay.fc1_scale, lay.fc1_bias);
  alloc_lin(lay.fc2_fmt, arch.hidden, arch.ffn, lay.has_fc2_bias, lay.fc2_codes, lay.fc2_scale, lay.fc2_bias);
  lay.q_norm = alloc(std::size_t(arch.head_dim) * sizeof(__nv_bfloat16));
  lay.k_norm = alloc(std::size_t(arch.head_dim) * sizeof(__nv_bfloat16));
  lay.total_bytes = round_up(off, k_align);
  return lay;
}

std::uint64_t hash_checkpoint_identity(const Safetensors& st) noexcept {
  std::uint64_t h = 14695981039346656037ull;
  auto mix = [&](std::uint64_t v) { h = (h ^ v) * 1099511628211ull; };
  for (char ch : st.path().string()) mix(static_cast<unsigned char>(ch));
  mix(st.total_bytes());
  mix(st.names().size());
  return h;
}

}

void KandinskyDit::load_weights(const Safetensors& ckpt, std::size_t vram_budget_bytes,
                                const std::filesystem::path& spill_dir, cudaStream_t stream) {
  gpu::DeviceGuard dg(device_);
  weights_hash_ = hash_checkpoint_identity(ckpt);

  const auto k = [&](std::string_view rel) { return arch_.key_prefix + std::string(rel); };
  const bool emb_has_bias = ckpt.has(k("visual_embeddings.in_layer.bias"));
  const bool out_has_bias = ckpt.has(k("out_layer.out_layer.bias"));

  std::size_t fixed_off = 0;
  auto f_alloc = [&](std::size_t bytes) {
    fixed_off = round_up(fixed_off, k_align);
    const std::size_t at = fixed_off;
    fixed_off += bytes;
    return at;
  };
  const std::size_t emb_w_off = f_alloc(std::size_t(arch_.hidden) * arch_.in_channels * sizeof(__nv_bfloat16));
  const std::size_t emb_b_off = emb_has_bias ? f_alloc(std::size_t(arch_.hidden) * sizeof(__nv_bfloat16)) : 0;
  const std::size_t out_w_off = f_alloc(std::size_t(arch_.out_channels) * arch_.hidden * sizeof(__nv_bfloat16));
  const std::size_t out_b_off = out_has_bias ? f_alloc(std::size_t(arch_.out_channels) * sizeof(__nv_bfloat16)) : 0;
  const std::size_t mod_stg_off = f_alloc(std::size_t(arch_.depth) * 6 * arch_.hidden * sizeof(float));
  const std::size_t xattn_stg_off = f_alloc(std::size_t(arch_.depth) * arch_.hidden * sizeof(float));
  const std::size_t out_mod_stg_off = f_alloc(std::size_t(2) * arch_.hidden * sizeof(float));
  const std::size_t fixed_total = round_up(fixed_off, k_align);

  std::vector<std::byte> fixed_host(fixed_total, std::byte{0});
  pack_bf16_tensor(ckpt, k("visual_embeddings.in_layer.weight"), arch_.hidden * arch_.in_channels,
                   reinterpret_cast<__nv_bfloat16*>(fixed_host.data() + emb_w_off));
  if (emb_has_bias) {
    pack_bf16_tensor(ckpt, k("visual_embeddings.in_layer.bias"), arch_.hidden,
                     reinterpret_cast<__nv_bfloat16*>(fixed_host.data() + emb_b_off));
  }
  pack_bf16_tensor(ckpt, k("out_layer.out_layer.weight"), arch_.out_channels * arch_.hidden,
                   reinterpret_cast<__nv_bfloat16*>(fixed_host.data() + out_w_off));
  if (out_has_bias) {
    pack_bf16_tensor(ckpt, k("out_layer.out_layer.bias"), arch_.out_channels,
                     reinterpret_cast<__nv_bfloat16*>(fixed_host.data() + out_b_off));
  }

  fixed_arena_.resize(fixed_total);
  PinnedUploader uploader("kandinsky_dit_upload", std::size_t(32) << 20);
  uploader.upload(fixed_arena_.at(0), fixed_host.data(), fixed_total, stream);

  std::byte* fbase = fixed_arena_.at(0);
  emb_in_ = {.w = {.codes = fbase + emb_w_off,
                   .scale = nullptr,
                   .bias = emb_has_bias ? reinterpret_cast<const __nv_bfloat16*>(fbase + emb_b_off) : nullptr,
                   .rows = arch_.hidden,
                   .cols = arch_.in_channels},
             .format = Format::bf16,
             .path = linear::Path::base};
  out_proj_ = {.w = {.codes = fbase + out_w_off,
                     .scale = nullptr,
                     .bias = out_has_bias ? reinterpret_cast<const __nv_bfloat16*>(fbase + out_b_off) : nullptr,
                     .rows = arch_.out_channels,
                     .cols = arch_.hidden},
               .format = Format::bf16,
               .path = linear::Path::base};
  step_mod_staging_ = reinterpret_cast<float*>(fbase + mod_stg_off);
  step_xattn_staging_ = reinterpret_cast<float*>(fbase + xattn_stg_off);
  out_mod_staging_ = reinterpret_cast<float*>(fbase + out_mod_stg_off);

  host_mod_.time_embed.resize(std::size_t(arch_.baked_steps) * arch_.time_dim);
  read_into(ckpt, k("time_embed_table"), host_mod_.time_embed.data(), host_mod_.time_embed.size());
  host_mod_.out_mod_w.resize(std::size_t(2) * arch_.hidden * arch_.time_dim);
  read_into(ckpt, k("out_layer.modulation.out_layer.weight"), host_mod_.out_mod_w.data(), host_mod_.out_mod_w.size());
  host_mod_.out_mod_b.resize(std::size_t(2) * arch_.hidden);
  read_into(ckpt, k("out_layer.modulation.out_layer.bias"), host_mod_.out_mod_b.data(), host_mod_.out_mod_b.size());

  host_mod_.xattn_bias.resize(static_cast<std::size_t>(arch_.depth));
  if (arch_.mod == ModSource::baked_table) {
    host_mod_.baked_block_mod.resize(static_cast<std::size_t>(arch_.depth));
  }
  layouts_.resize(static_cast<std::size_t>(arch_.depth));
  block_bytes_.resize(static_cast<std::size_t>(arch_.depth));
  block_offsets_.resize(static_cast<std::size_t>(arch_.depth));
  max_block_bytes_ = 0;

  for (int i = 0; i < arch_.depth; ++i) {
    layouts_[static_cast<std::size_t>(i)] = plan_block_layout(ckpt, arch_, exec_.format, i);
    const std::size_t bsz = layouts_[static_cast<std::size_t>(i)].total_bytes;
    block_bytes_[static_cast<std::size_t>(i)] = bsz;
    max_block_bytes_ = std::max(max_block_bytes_, bsz);

    const std::string blk = k("visual_transformer_blocks." + std::to_string(i));
    host_mod_.xattn_bias[static_cast<std::size_t>(i)].resize(std::size_t(arch_.baked_steps) * arch_.hidden);
    read_into(ckpt, blk + ".xattn_bias_table", host_mod_.xattn_bias[static_cast<std::size_t>(i)].data(),
              host_mod_.xattn_bias[static_cast<std::size_t>(i)].size());
    if (arch_.mod == ModSource::baked_table) {
      auto& mod_vec = host_mod_.baked_block_mod[static_cast<std::size_t>(i)];
      mod_vec.resize(std::size_t(arch_.baked_steps) * 6 * arch_.hidden);
      pack_bf16_tensor(ckpt, blk + ".visual_modulation_table", static_cast<int>(mod_vec.size()), mod_vec.data());
    }
  }

  const int lat_dim = arch_.baked_latent_size;
  const std::size_t rope_bytes =
      round_up(std::size_t(lat_dim / arch_.patch_h) * (lat_dim / arch_.patch_w) * (arch_.head_dim / 2) * sizeof(float2),
               k_align);
  const std::size_t scratch_bytes = measure_forward(lat_dim, lat_dim);
  const std::size_t fixed_plus_rope = fixed_total + rope_bytes;
  const std::size_t avail = vram::usable_bytes_or_fallback(device_, 0, vram_budget_bytes, fixed_plus_rope);
  const std::size_t ring_bytes = 2 * max_block_bytes_;
  const vram::Option opts[2] = {
      {.fixed_bytes = 0, .workspace_bytes = scratch_bytes, .ring_bytes = 0, .allow_graph = true},
      {.fixed_bytes = 0, .workspace_bytes = scratch_bytes, .ring_bytes = ring_bytes, .allow_graph = false},
  };
  const vram::Pick picked = vram::pick(avail, block_bytes_, opts, 12.0, 2.0);
  if (picked.index < 0) {
    const std::size_t min_req = fixed_plus_rope + scratch_bytes + ring_bytes;
    throw std::runtime_error("kandinsky_sr: insufficient VRAM for DiT (need at least " +
                             std::to_string(min_req >> 20) + " MiB, usable " +
                             std::to_string((avail + fixed_plus_rope) >> 20) + " MiB)");
  }
  resident_blocks_ = picked.resident_blocks;

  if (!spill_dir.empty()) blocks_heap_.set_spill_dir(spill_dir);
  const std::size_t gran = blocks_heap_.ensure_granularity();
  std::size_t aligned_blocks_bytes = 0;
  for (std::size_t bsz : block_bytes_) aligned_blocks_bytes += round_up(bsz, gran);
  const std::size_t reserve_bytes = round_up(aligned_blocks_bytes + gran * 2, gran);
  blocks_heap_.reserve(reserve_bytes);
  if (resident_blocks_ < arch_.depth) {
    blocks_heap_.reserve_host(reserve_bytes);
  }

  std::vector<std::byte> stage(max_block_bytes_);
  for (int i = 0; i < arch_.depth; ++i) {
    const BlockLayout& lay = layouts_[static_cast<std::size_t>(i)];
    const std::string blk = k("visual_transformer_blocks." + std::to_string(i));
    const std::string sa = blk + ".self_attention";
    const std::string ff_in = resolve_ff_key(ckpt, blk, true);
    const std::string ff_out = resolve_ff_key(ckpt, blk, false);

    std::memset(stage.data(), 0, lay.total_bytes);
    if (lay.is_split_qkv) {
      pack_linear_into(ckpt, sa + ".to_query", lay.q_fmt, arch_.hidden, arch_.hidden, stage.data(), lay.q_codes,
                       lay.q_scale, lay.has_qkv_bias, lay.q_bias);
      pack_linear_into(ckpt, sa + ".to_key", lay.k_fmt, arch_.hidden, arch_.hidden, stage.data(), lay.k_codes,
                       lay.k_scale, lay.has_qkv_bias, lay.k_bias);
      pack_linear_into(ckpt, sa + ".to_value", lay.v_fmt, arch_.hidden, arch_.hidden, stage.data(), lay.v_codes,
                       lay.v_scale, lay.has_qkv_bias, lay.v_bias);
    } else {
      pack_fused_qkv_into(ckpt, sa, lay.qkv_fmt, arch_.hidden, stage.data(), lay.qkv_codes, lay.qkv_scale,
                          lay.has_qkv_bias, lay.qkv_bias);
    }
    pack_linear_into(ckpt, sa + ".out_layer", lay.out_fmt, arch_.hidden, arch_.hidden, stage.data(), lay.out_codes,
                     lay.out_scale, lay.has_out_bias, lay.out_bias);
    pack_linear_into(ckpt, ff_in, lay.fc1_fmt, arch_.ffn, arch_.hidden, stage.data(), lay.fc1_codes, lay.fc1_scale,
                     lay.has_fc1_bias, lay.fc1_bias);
    pack_linear_into(ckpt, ff_out, lay.fc2_fmt, arch_.hidden, arch_.ffn, stage.data(), lay.fc2_codes, lay.fc2_scale,
                     lay.has_fc2_bias, lay.fc2_bias);
    pack_bf16_tensor(ckpt, sa + ".query_norm.weight", arch_.head_dim,
                     reinterpret_cast<__nv_bfloat16*>(stage.data() + lay.q_norm));
    pack_bf16_tensor(ckpt, sa + ".key_norm.weight", arch_.head_dim,
                     reinterpret_cast<__nv_bfloat16*>(stage.data() + lay.k_norm));

    if (i < resident_blocks_) {
      void* dst = blocks_heap_.alloc(lay.total_bytes, k_align);
      block_offsets_[static_cast<std::size_t>(i)] =
          static_cast<std::size_t>(reinterpret_cast<std::uintptr_t>(dst) - blocks_heap_.base_address());
      uploader.upload(dst, stage.data(), lay.total_bytes, stream);
      blocks_heap_.align_granularity();
    } else {
      void* va = blocks_heap_.alloc_unmapped(lay.total_bytes, k_align);
      const std::size_t off =
          static_cast<std::size_t>(reinterpret_cast<std::uintptr_t>(va) - blocks_heap_.base_address());
      block_offsets_[static_cast<std::size_t>(i)] = off;
      std::byte* host_dst = blocks_heap_.host_mut_at(off, lay.total_bytes);
      std::memcpy(host_dst, stage.data(), lay.total_bytes);
      blocks_heap_.align_granularity();
    }
  }
  if (resident_blocks_ == arch_.depth) {
    blocks_heap_.trim();
  } else {
    blocks_heap_.pin_host_tail(block_offsets_[static_cast<std::size_t>(resident_blocks_)]);
    ring_arena_.resize(2 * max_block_bytes_);
  }
  gpu::sync_setup(stream);
}

}
