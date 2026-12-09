#include "models/vidu_s3/config.h"

#include "core/check.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/flash/flash.h"
#include "kernels/linear/blas.h"
#include "kernels/linear/int8_groupwise.h"
#include "kernels/linear/w4a8_signmag.h"
#include "kernels/norm/norm.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <string>

namespace h3::vidu_s3 {
namespace {

float round_bf16_host(float v) noexcept { return __bfloat162float(__float2bfloat16_rn(v)); }

float silu_f32_host(float v) noexcept { return v / (1.0f + std::exp(-v)); }

float silu_bf16_host(float v) noexcept {
  const float x = round_bf16_host(v);
  return round_bf16_host(x / (1.0f + std::exp(-x)));
}

std::vector<__nv_bfloat16> cpu_linear_bf16(const std::vector<float>& w, const std::vector<float>& b,
                                           std::span<const __nv_bfloat16> x, int out_dim, int in_dim) {
  std::vector<__nv_bfloat16> y(static_cast<std::size_t>(out_dim));
  for (int o = 0; o < out_dim; ++o) {
    double acc = b.empty() ? 0.0 : static_cast<double>(b[static_cast<std::size_t>(o)]);
    const float* wr = w.data() + static_cast<std::size_t>(o) * static_cast<std::size_t>(in_dim);
    for (int i = 0; i < in_dim; ++i) {
      acc += static_cast<double>(wr[i]) * static_cast<double>(__bfloat162float(x[static_cast<std::size_t>(i)]));
    }
    y[static_cast<std::size_t>(o)] = __float2bfloat16_rn(static_cast<float>(acc));
  }
  return y;
}

nlohmann::json read_sibling_json(const std::filesystem::path& ckpt_path) {
  if (ckpt_path.empty()) return nlohmann::json::object();
  std::error_code ec;
  const std::filesystem::path dir =
      std::filesystem::is_directory(ckpt_path, ec) ? ckpt_path : ckpt_path.parent_path();
  const std::filesystem::path cfg_path = dir / "config.json";
  if (!std::filesystem::is_regular_file(cfg_path, ec)) return nlohmann::json::object();
  std::ifstream in(cfg_path);
  H3_CHECK(in.good(), "vidu_s3: failed to open " + cfg_path.string());
  nlohmann::json parsed = nlohmann::json::parse(in);
  H3_CHECK(parsed.is_object(), "vidu_s3: config.json must be a JSON object: " + cfg_path.string());
  return parsed;
}

int count_vidu_blocks(const Safetensors& st) {
  int layers = 0;
  while (st.has("vidu_blocks." + std::to_string(layers) + ".x_adamod.modulate_proj.weight")) ++layers;
  return layers;
}

WeightKind detect_weight_kind(const Safetensors& st) {
  if (st.has("vidu_blocks.0.self_attention.x_qkv.group_scale")) return WeightKind::w4a8_signmag;
  if (st.has("vidu_blocks.0.self_attention.x_qkv.weight_scale")) {
    const auto& ws = st.at("vidu_blocks.0.self_attention.x_qkv.weight_scale");
    const auto& w = st.at("vidu_blocks.0.self_attention.x_qkv.weight");
    if (w.shape.size() == 2 && ws.shape.size() == 2 && ws.shape[1] > 0) {
      const std::int64_t g = w.shape[1] / ws.shape[1];
      return g == 128 ? WeightKind::w8a8_g128 : WeightKind::w8a8_g64;
    }
    return WeightKind::w8a8_g64;
  }
  return WeightKind::bf16;
}

linear::w4a8_signmag::Weight to_w4a8_weight(const LinearSlot& slot) noexcept {
  const int w_rows = slot.row_sharded ? slot.rows : (slot.rows / slot.num_ranks);
  const int w_cols = slot.row_sharded ? (slot.cols / slot.num_ranks) : slot.cols;
  return {
      slot.w4_packed, slot.w4_gs, slot.w4_cs, slot.w4_inv_smooth, w_rows, w_cols,
      slot.padded_cols, slot.num_ranks, slot.row_sharded,
  };
}

struct W4a8Bytes {
  std::size_t codes = 0;
  std::size_t gs = 0;
  std::size_t cs = 0;
  std::size_t smooth = 0;
};

W4a8Bytes w4a8_byte_sizes(const LinearLayout& lo) noexcept {
  const std::size_t ranks = static_cast<std::size_t>(lo.num_ranks);
  const std::size_t per_rank_rows =
      lo.row_sharded ? static_cast<std::size_t>(lo.rows) : static_cast<std::size_t>(lo.rows / lo.num_ranks);
  const std::size_t inv_slices = lo.row_sharded ? ranks : 1u;
  return {
      ranks * per_rank_rows * static_cast<std::size_t>(lo.padded_cols / 2),
      ranks * per_rank_rows * static_cast<std::size_t>(lo.padded_cols / 16),
      ranks * per_rank_rows * sizeof(float),
      inv_slices * static_cast<std::size_t>(lo.padded_cols) * sizeof(float),
  };
}

std::size_t linear_workspace_bytes(int rows, const LinearSlot& slot) noexcept {
  if (rows <= 0 || !slot.present()) return 0;
  if (slot.kind == WeightKind::bf16) return k_blas_ws_bytes;
  if (slot.kind == WeightKind::w8a8_g64 || slot.kind == WeightKind::w8a8_g128) {
    const int gs = slot.group_size > 0 ? slot.group_size : (slot.kind == WeightKind::w8a8_g128 ? 128 : 64);
    return linear::int8_groupwise::coded_bytes(rows, slot.cols, gs);
  }
  return linear::w4a8_signmag::workspace_bytes(rows, to_w4a8_weight(slot));
}

template <class OutT, int Parts>
std::vector<OutT> precompute_modulation(const Safetensors& st, std::string_view prefix,
                                        std::span<const std::vector<__nv_bfloat16>> t_embs, int hidden,
                                        bool fp32_silu) {
  const std::string pfx(prefix);
  const auto w = read_as<float>(st, pfx + ".weight");
  const auto b = read_as<float>(st, pfx + ".bias");
  const std::size_t out_dim = static_cast<std::size_t>(Parts) * static_cast<std::size_t>(hidden);
  H3_CHECK(w.size() == out_dim * static_cast<std::size_t>(hidden) && b.size() == out_dim,
             "vidu_s3: invalid modulation shape for " + pfx);

  std::vector<OutT> out(t_embs.size() * out_dim);
  std::vector<__nv_bfloat16> act(static_cast<std::size_t>(hidden));
  for (std::size_t ti = 0; ti < t_embs.size(); ++ti) {
    for (int i = 0; i < hidden; ++i) {
      const float f = __bfloat162float(t_embs[ti][static_cast<std::size_t>(i)]);
      act[static_cast<std::size_t>(i)] = __float2bfloat16_rn(fp32_silu ? silu_f32_host(f) : silu_bf16_host(f));
    }
    const auto proj = cpu_linear_bf16(w, b, act, Parts * hidden, hidden);
    OutT* dst = out.data() + ti * out_dim;
    for (int p = 0; p < Parts; ++p) {
      const std::size_t base = static_cast<std::size_t>(p) * static_cast<std::size_t>(hidden);
      const bool is_gate = (p & 1) != 0;
      for (int c = 0; c < hidden; ++c) {
        const float pv = __bfloat162float(proj[base + static_cast<std::size_t>(c)]);
        const float v = is_gate ? std::tanh(pv) : (1.0f + pv);
        if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
          dst[base + static_cast<std::size_t>(c)] = __float2bfloat16_rn(v);
        } else {
          dst[base + static_cast<std::size_t>(c)] = is_gate ? round_bf16_host(v) : v;
        }
      }
    }
  }
  return out;
}

}  // namespace

std::size_t advance_aligned(std::size_t& cursor, std::size_t bytes, std::size_t align_bytes) noexcept {
  if (bytes == 0) return 0;
  cursor = round_up(cursor, align_bytes);
  const std::size_t start = cursor;
  cursor += bytes;
  return start;
}

LinearSlot LinearLayout::bind(const std::byte* base) const noexcept {
  if (!present || base == nullptr) return {};
  LinearSlot s{};
  s.kind = kind;
  s.rows = rows;
  s.cols = cols;
  s.group_size = group_size;
  s.padded_cols = padded_cols;
  s.num_ranks = num_ranks;
  s.row_sharded = row_sharded;
  if (kind == WeightKind::bf16) {
    s.bf16_w = reinterpret_cast<const __nv_bfloat16*>(base + codes_off);
  } else if (kind == WeightKind::w8a8_g64 || kind == WeightKind::w8a8_g128) {
    s.i8_codes = reinterpret_cast<const std::int8_t*>(base + codes_off);
    s.w_scale = reinterpret_cast<const float*>(base + scale_off);
  } else {
    s.w4_packed = reinterpret_cast<const std::uint8_t*>(base + codes_off);
    s.w4_gs = reinterpret_cast<const std::uint8_t*>(base + scale_off);
    s.w4_cs = reinterpret_cast<const float*>(base + cs_off);
    s.w4_inv_smooth = reinterpret_cast<const float*>(base + smooth_off);
  }
  if (has_bias) s.bias = reinterpret_cast<const __nv_bfloat16*>(base + bias_off);
  return s;
}

LinearLayout inspect_linear(const Safetensors& st, std::string_view base, int expected_rows, int expected_cols,
                            bool required) {
  const std::string b(base);
  const std::string wname = b + ".weight";
  if (!st.has(wname)) {
    H3_CHECK(!required, st.path().string() + ": missing required tensor " + wname);
    return {};
  }

  LinearLayout lo{};
  lo.present = true;
  lo.has_bias = st.has(b + ".bias");
  const TensorView& wv = st.at(wname);

  if (st.has(b + ".group_scale")) {
    const TensorView& gs = st.at(b + ".group_scale");
    const TensorView& cs = st.at(b + ".channel_scale");
    const TensorView& sm = st.at(b + ".inv_smooth");
    H3_CHECK(wv.dtype == Dtype::u8 && gs.dtype == Dtype::u8 && cs.dtype == Dtype::f32 && sm.dtype == Dtype::f32,
               st.path().string() + ": invalid w4a8 dtypes for " + b);
    const bool is_3d = (wv.shape.size() == 3);
    H3_CHECK(is_3d || wv.shape.size() == 2, st.path().string() + ": invalid w4a8 weight rank for " + b);
    lo.num_ranks = is_3d ? static_cast<int>(wv.shape[0]) : 1;
    H3_CHECK(lo.num_ranks > 0, st.path().string() + ": invalid w4a8 rank count for " + b);
    const int r_rows = static_cast<int>(wv.shape[is_3d ? 1 : 0]);
    lo.padded_cols = static_cast<int>(wv.shape[is_3d ? 2 : 1]) * 2;
    lo.row_sharded = is_3d && (sm.shape.size() == 2);
    lo.rows = lo.row_sharded ? r_rows : (lo.num_ranks * r_rows);
    lo.cols = expected_cols;
    lo.kind = WeightKind::w4a8_signmag;
    if (lo.row_sharded) {
      H3_CHECK(static_cast<int>(sm.shape[0]) == lo.num_ranks && static_cast<int>(sm.shape[1]) == lo.padded_cols,
                 st.path().string() + ": inv_smooth shape mismatch for row-sharded w4a8 " + b);
      H3_CHECK(expected_cols > 0 && (expected_cols % lo.num_ranks) == 0 &&
                     (expected_cols / lo.num_ranks) <= lo.padded_cols,
                 st.path().string() + ": cols mismatch for row-sharded w4a8 " + b);
    } else {
      H3_CHECK(sm.shape.size() == 1 && static_cast<int>(sm.shape[0]) == lo.padded_cols,
                 st.path().string() + ": inv_smooth shape mismatch for w4a8 " + b);
      H3_CHECK(expected_cols > 0 && expected_cols <= lo.padded_cols,
                 st.path().string() + ": cols mismatch for w4a8 " + b);
    }
    H3_CHECK(lo.rows == expected_rows, st.path().string() + ": row mismatch for w4a8 " + b);
    return lo;
  }

  if (st.has(b + ".weight_scale")) {
    const TensorView& sv = st.at(b + ".weight_scale");
    H3_CHECK(wv.dtype == Dtype::i8 && wv.shape.size() == 2,
               st.path().string() + ": expected I8 rank-2 weight for " + wname);
    H3_CHECK(sv.dtype == Dtype::f32 && sv.shape.size() == 2 && sv.shape[0] == wv.shape[0] && sv.shape[1] > 0,
               st.path().string() + ": invalid weight_scale for " + b);
    lo.rows = static_cast<int>(wv.shape[0]);
    lo.cols = static_cast<int>(wv.shape[1]);
    H3_CHECK(lo.rows == expected_rows && lo.cols == expected_cols,
               st.path().string() + ": shape mismatch for w8a8 " + b);
    H3_CHECK(lo.cols % static_cast<int>(sv.shape[1]) == 0,
               st.path().string() + ": weight cols not divisible by scale cols for " + b);
    lo.group_size = lo.cols / static_cast<int>(sv.shape[1]);
    H3_CHECK(lo.group_size == 64 || lo.group_size == 128,
               st.path().string() + ": unsupported w8a8 group_size " + std::to_string(lo.group_size) + " for " + b);
    lo.kind = (lo.group_size == 128) ? WeightKind::w8a8_g128 : WeightKind::w8a8_g64;
    return lo;
  }

  H3_CHECK(is_float_dtype(wv.dtype) && (wv.shape.size() == 2 || wv.shape.size() == 3),
             st.path().string() + ": expected float rank-2 or rank-3 weight for " + wname);
  lo.kind = WeightKind::bf16;
  if (wv.shape.size() == 3) {
    lo.num_ranks = static_cast<int>(wv.shape[0]);
    const int d1 = static_cast<int>(wv.shape[1]);
    const int d2 = static_cast<int>(wv.shape[2]);
    H3_CHECK(lo.num_ranks > 1, st.path().string() + ": invalid rank-3 bf16 num_ranks for " + b);
    if (lo.num_ranks * d1 == expected_rows && d2 == expected_cols) {
      lo.row_sharded = false;
      lo.rows = expected_rows;
      lo.cols = expected_cols;
    } else if (d1 == expected_rows && lo.num_ranks * d2 == expected_cols) {
      lo.row_sharded = true;
      lo.rows = expected_rows;
      lo.cols = expected_cols;
    } else {
      H3_CHECK(false, st.path().string() + ": rank-3 bf16 shape mismatch for " + b);
    }
  } else {
    lo.num_ranks = 1;
    lo.row_sharded = false;
    lo.rows = static_cast<int>(wv.shape[0]);
    lo.cols = static_cast<int>(wv.shape[1]);
    H3_CHECK(lo.rows == expected_rows && lo.cols == expected_cols,
               st.path().string() + ": shape mismatch for bf16 " + b);
  }
  return lo;
}

void place_linear(LinearLayout& lo, std::size_t& cursor, std::size_t align_bytes) noexcept {
  if (!lo.present) return;
  if (lo.kind == WeightKind::bf16) {
    lo.codes_off = advance_aligned(cursor, std::size_t(lo.rows) * std::size_t(lo.cols) * sizeof(__nv_bfloat16),
                                   align_bytes);
  } else if (lo.kind == WeightKind::w8a8_g64 || lo.kind == WeightKind::w8a8_g128) {
    const std::size_t groups = static_cast<std::size_t>(lo.cols / lo.group_size);
    lo.codes_off = advance_aligned(cursor, std::size_t(lo.rows) * std::size_t(lo.cols) * sizeof(std::int8_t),
                                   align_bytes);
    lo.scale_off = advance_aligned(cursor, std::size_t(lo.rows) * groups * sizeof(float), align_bytes);
  } else {
    const W4a8Bytes sz = w4a8_byte_sizes(lo);
    lo.codes_off = advance_aligned(cursor, sz.codes, align_bytes);
    lo.scale_off = advance_aligned(cursor, sz.gs, align_bytes);
    lo.cs_off = advance_aligned(cursor, sz.cs, align_bytes);
    lo.smooth_off = advance_aligned(cursor, sz.smooth, align_bytes);
  }
  if (lo.has_bias) {
    lo.bias_off = advance_aligned(cursor, std::size_t(lo.rows) * sizeof(__nv_bfloat16), align_bytes);
  }
}

void queue_linear(const Safetensors& st, std::string_view base, const LinearLayout& lo, std::byte* dst_base,
                  std::vector<HostCopy>& copies) {
  if (!lo.present) return;
  const std::string b(base);
  if (lo.kind == WeightKind::bf16) {
    auto* dst = reinterpret_cast<__nv_bfloat16*>(dst_base + lo.codes_off);
    if (lo.num_ranks == 1) {
      queue_or_convert<__nv_bfloat16>(st, b + ".weight", {lo.rows, lo.cols}, dst, copies);
    } else if (!lo.row_sharded) {
      queue_or_convert<__nv_bfloat16>(st, b + ".weight", {lo.num_ranks, lo.rows / lo.num_ranks, lo.cols}, dst, copies);
    } else {
      const int r_cols = lo.cols / lo.num_ranks;
      const TensorView& wv = expect_float(st, b + ".weight", {lo.num_ranks, lo.rows, r_cols});
      const auto copy_rows = [&](auto copy_row) {
        for (int r = 0; r < lo.num_ranks; ++r) {
          const std::size_t r_base =
              static_cast<std::size_t>(r) * static_cast<std::size_t>(lo.rows) * static_cast<std::size_t>(r_cols);
          for (int row = 0; row < lo.rows; ++row) {
            copy_row(dst + static_cast<std::size_t>(row) * static_cast<std::size_t>(lo.cols) +
                         static_cast<std::size_t>(r) * static_cast<std::size_t>(r_cols),
                     r_base + static_cast<std::size_t>(row) * static_cast<std::size_t>(r_cols));
          }
        }
      };
      if (wv.dtype == Dtype::bf16) {
        const auto* src = reinterpret_cast<const __nv_bfloat16*>(wv.data);
        copy_rows([&](__nv_bfloat16* d, std::size_t s) {
          std::memcpy(d, src + s, static_cast<std::size_t>(r_cols) * sizeof(__nv_bfloat16));
        });
      } else if (wv.dtype == Dtype::f32) {
        const auto* src = reinterpret_cast<const float*>(wv.data);
        copy_rows([&](__nv_bfloat16* d, std::size_t s) {
          for (int c = 0; c < r_cols; ++c) d[c] = __float2bfloat16_rn(src[s + c]);
        });
      } else {
        const auto* src = reinterpret_cast<const __half*>(wv.data);
        copy_rows([&](__nv_bfloat16* d, std::size_t s) {
          for (int c = 0; c < r_cols; ++c) d[c] = __float2bfloat16_rn(__half2float(src[s + c]));
        });
      }
    }
  } else if (lo.kind == WeightKind::w8a8_g64 || lo.kind == WeightKind::w8a8_g128) {
    const TensorView& wv = expect_tensor(st, b + ".weight", Dtype::i8, {lo.rows, lo.cols});
    const TensorView& sv = expect_tensor(st, b + ".weight_scale", Dtype::f32, {lo.rows, lo.cols / lo.group_size});
    copies.push_back({dst_base + lo.codes_off, st.slice(wv)});
    copies.push_back({dst_base + lo.scale_off, st.slice(sv)});
  } else {
    const W4a8Bytes sz = w4a8_byte_sizes(lo);
    const ByteSource w_src = st.slice(st.at(b + ".weight"));
    const ByteSource gs_src = st.slice(st.at(b + ".group_scale"));
    const ByteSource cs_src = st.slice(st.at(b + ".channel_scale"));
    const ByteSource sm_src = st.slice(st.at(b + ".inv_smooth"));
    H3_CHECK(w_src.bytes == sz.codes && gs_src.bytes == sz.gs && cs_src.bytes == sz.cs && sm_src.bytes == sz.smooth,
               st.path().string() + ": w4a8 byte-size mismatch for " + b);
    copies.push_back({dst_base + lo.codes_off, w_src});
    copies.push_back({dst_base + lo.scale_off, gs_src});
    copies.push_back({dst_base + lo.cs_off, cs_src});
    copies.push_back({dst_base + lo.smooth_off, sm_src});
  }
  if (lo.has_bias) {
    queue_or_convert<__nv_bfloat16>(st, b + ".bias", {lo.rows},
                                    reinterpret_cast<__nv_bfloat16*>(dst_base + lo.bias_off), copies);
  }
}

LinearSlot dummy_linear_slot(const LinearLayout& lo) noexcept {
  if (!lo.present) return {};
  static const std::uint64_t k_sentinel = 0;
  LinearSlot s{};
  s.kind = lo.kind;
  s.rows = lo.rows;
  s.cols = lo.cols;
  s.group_size = lo.group_size;
  s.padded_cols = lo.padded_cols;
  s.num_ranks = lo.num_ranks;
  s.row_sharded = lo.row_sharded;
  if (lo.kind == WeightKind::bf16) {
    s.bf16_w = reinterpret_cast<const __nv_bfloat16*>(&k_sentinel);
  } else if (lo.kind == WeightKind::w8a8_g64 || lo.kind == WeightKind::w8a8_g128) {
    s.i8_codes = reinterpret_cast<const std::int8_t*>(&k_sentinel);
  } else {
    s.w4_packed = reinterpret_cast<const std::uint8_t*>(&k_sentinel);
  }
  return s;
}

BackboneConfig BackboneConfig::load(const Safetensors& st, const std::filesystem::path& ckpt_path) {
  H3_CHECK(st.has("patch_embed.0.weight"), "vidu_s3: missing patch_embed.0.weight");
  H3_CHECK(st.has("vidu_blocks.0.x_adamod.modulate_proj.weight"),
             "vidu_s3: missing vidu_blocks.0.x_adamod.modulate_proj.weight");

  BackboneConfig cfg{};
  const auto& pe = st.at("patch_embed.0.weight");
  H3_CHECK(pe.shape.size() == 2 && pe.shape[0] > 0 && pe.shape[1] > 0, "vidu_s3: invalid patch_embed.0.weight");
  cfg.hidden = static_cast<int>(pe.shape[0]);
  cfg.video_channels = static_cast<int>(pe.shape[1]);
  cfg.layers = count_vidu_blocks(st);
  H3_CHECK(cfg.layers > 0, "vidu_s3: checkpoint has zero vidu_blocks");

  const bool is_refiner = st.has("upscaler.initial_conv.weight");
  const bool is_pro = !is_refiner && st.has("vidu_blocks.1.x_mlp.router.gate.weight");
  cfg.variant = is_refiner ? Variant::refiner : (is_pro ? Variant::pro : Variant::mini);
  cfg.weight_kind = detect_weight_kind(st);

  const nlohmann::json j = read_sibling_json(ckpt_path);
  if (j.contains("task") && j["task"].is_string()) {
    const std::string t = j["task"].get<std::string>();
    H3_CHECK(t == "editing" || t == "avatar", "vidu_s3: unsupported task '" + t + "'");
    cfg.task = (t == "avatar") ? Task::avatar : Task::editing;
  } else {
    cfg.task = st.has("a_embed.0.weight") ? Task::avatar : Task::editing;
  }

  const auto& qln = st.at("vidu_blocks.0.self_attention.q_layernorm.weight");
  H3_CHECK(qln.shape.size() == 1 && qln.shape[0] > 0, "vidu_s3: invalid q_layernorm.weight");
  cfg.head_dim = static_cast<int>(qln.shape[0]);
  H3_CHECK(cfg.hidden % cfg.head_dim == 0 && (cfg.head_dim % 16) == 0,
             "vidu_s3: hidden must be divisible by head_dim (multiple of 16)");
  cfg.heads = cfg.hidden / cfg.head_dim;

  if (st.has("vidu_blocks.0.x_mlp.linear_fc1.weight")) {
    const auto& fc1 = st.at("vidu_blocks.0.x_mlp.linear_fc1.weight");
    const std::int64_t rows = (fc1.shape.size() == 3) ? (fc1.shape[0] * fc1.shape[1]) : fc1.shape[0];
    cfg.ffn = static_cast<int>(is_pro ? rows : (rows / 2));
  }
  if (st.has("vidu_blocks.0.c_mlp.linear_fc1.weight")) {
    const auto& cfc1 = st.at("vidu_blocks.0.c_mlp.linear_fc1.weight");
    const std::int64_t rows = (cfc1.shape.size() == 3) ? (cfc1.shape[0] * cfc1.shape[1]) : cfc1.shape[0];
    cfg.cond_ffn = static_cast<int>(is_pro ? rows : (rows / 2));
  } else {
    cfg.cond_ffn = cfg.ffn;
  }

  if (st.has("c_embed.y_embedding")) {
    const auto& ye = st.at("c_embed.y_embedding");
    H3_CHECK(ye.shape.size() == 2, "vidu_s3: invalid c_embed.y_embedding");
    cfg.caption_length = static_cast<int>(ye.shape[0]);
    cfg.text_dim = static_cast<int>(ye.shape[1]);
  }
  if (cfg.is_avatar() && st.has("a_embed.0.weight")) {
    const auto& ae = st.at("a_embed.0.weight");
    H3_CHECK(ae.shape.size() == 2, "vidu_s3: invalid a_embed.0.weight");
    const int total_a = static_cast<int>(ae.shape[1]);
    cfg.dac_channels = j.value("dac_channels", is_refiner ? total_a : 64);
    cfg.speech_channels = is_refiner ? 0 : j.value("speech_channels", total_a - cfg.dac_channels);
    H3_CHECK(cfg.dac_channels >= 0 && cfg.speech_channels >= 0 && cfg.dac_channels + cfg.speech_channels == total_a,
               "vidu_s3: a_embed input dim mismatch");
  }
  if (st.has("vidu_blocks.0.self_attention.r_embed.weight")) {
    cfg.reference_embeddings = static_cast<int>(st.at("vidu_blocks.0.self_attention.r_embed.weight").shape[0]);
    H3_CHECK(cfg.reference_embeddings == 0 || cfg.reference_embeddings >= 4,
               "vidu_s3: reference_embeddings must be 0 or >= 4");
  }
  if (is_pro) {
    const auto& gate = st.at("vidu_blocks.1.x_mlp.router.gate.weight");
    H3_CHECK(gate.shape.size() == 2 || gate.shape.size() == 3, "vidu_s3: invalid MoE router.gate.weight");
    cfg.num_experts = static_cast<int>(gate.shape.size() == 3 ? gate.shape[1] : gate.shape[0]);
    cfg.top_k = j.value("top_k", 8);
    H3_CHECK(cfg.top_k > 0 && cfg.top_k <= cfg.num_experts, "vidu_s3: top_k must be in [1, num_experts]");
    if (st.has("vidu_blocks.1.x_mlp.experts.linear_fc1.weight")) {
      const auto& ew = st.at("vidu_blocks.1.x_mlp.experts.linear_fc1.weight");
      const bool ew_w4a8 = st.has("vidu_blocks.1.x_mlp.experts.linear_fc1.group_scale");
      if (ew_w4a8) {
        if (ew.shape.size() == 4) {
          cfg.expert_hidden = static_cast<int>(ew.shape[0] * ew.shape[2]);
        } else {
          H3_CHECK(ew.shape.size() == 3, "vidu_s3: invalid W4A8 MoE experts.linear_fc1.weight shape");
          cfg.expert_hidden = static_cast<int>(ew.shape[1]);
        }
      } else {
        if (ew.shape.size() == 4) {
          cfg.expert_hidden = static_cast<int>(ew.shape[0] * ew.shape[3]);
        } else {
          H3_CHECK(ew.shape.size() == 3, "vidu_s3: invalid BF16 MoE experts.linear_fc1.weight shape");
          cfg.expert_hidden = static_cast<int>(ew.shape[2]);
        }
      }
    } else {
      cfg.expert_hidden = j.value("expert_hidden_size", 2048);
    }
  }
  if (is_refiner) {
    const auto& uc = st.at("upscaler.initial_conv.weight");
    cfg.upscaler_channels = static_cast<int>(uc.shape[0]);
    int ub = 0;
    while (st.has("upscaler.res_blocks." + std::to_string(ub) + ".conv1.weight")) ++ub;
    cfg.upscaler_blocks = ub;
    H3_CHECK(cfg.upscaler_blocks > 0, "vidu_s3: refiner upscaler has zero res_blocks");
  }

  cfg.rope_interpolate_factor = j.value("rope_interpolate_factor", cfg.is_avatar() ? (25.0f / 3.0f) : 1.0f);
  H3_CHECK(std::isfinite(cfg.rope_interpolate_factor) && cfg.rope_interpolate_factor > 0.0f,
             "vidu_s3: invalid rope_interpolate_factor");

  if (is_refiner) {
    cfg.rope_mode = kernels::RopeMode::exp;
    cfg.spatial_rotary = kernels::RotaryMode::fp32;
  } else if (is_pro) {
    cfg.rope_mode = cfg.is_avatar() ? kernels::RopeMode::exp : kernels::RopeMode::pow;
    cfg.spatial_rotary = cfg.is_avatar() ? kernels::RotaryMode::fp32 : kernels::RotaryMode::fp32_fma;
    cfg.rms_weight_in_bf16 = true;
    cfg.video_attends_hist_audio = cfg.is_avatar();
    cfg.source_step0_only = !cfg.is_avatar();
  } else {
    cfg.rope_mode = cfg.is_avatar() ? kernels::RopeMode::exp2 : kernels::RopeMode::pow;
    cfg.spatial_rotary = kernels::RotaryMode::fp32;
    cfg.fp32_silu = cfg.is_avatar();
    cfg.bf16_initial_noise = cfg.is_avatar();
  }
  cfg.sink_clean = cfg.is_avatar();
  cfg.chunk_frames = cfg.is_avatar() ? 3 : 1;
  cfg.default_sink_frames = cfg.is_avatar() ? 4 : 1;
  cfg.default_kv_cache_frames = cfg.is_avatar() ? 19 : 7;
  return cfg;
}

std::optional<ProbeSummary> probe_summary(const Safetensors& st) {
  if (st.has("upscaler.initial_conv.weight")) return ProbeSummary{.is_refiner = true};
  if (!st.has("patch_embed.0.weight") || !st.has("vidu_blocks.0.x_adamod.modulate_proj.weight")) {
    return std::nullopt;
  }
  const int layers = count_vidu_blocks(st);
  if (layers <= 0) return std::nullopt;
  const auto& pe = st.at("patch_embed.0.weight");
  if (pe.shape.size() != 2 || pe.shape[1] <= 0) return std::nullopt;
  bool is_avatar = st.has("a_embed.0.weight");
  try {
    const nlohmann::json j = read_sibling_json(st.config_dir());
    if (j.contains("task") && j["task"].is_string()) {
      is_avatar = (j["task"].get<std::string>() == "avatar");
    }
  } catch (...) {}
  return ProbeSummary{
      .is_refiner = false,
      .layers = layers,
      .latent_channels = static_cast<int>(pe.shape[1]),
      .is_avatar = is_avatar,
  };
}

bool resolve_sage_attention(AttnBackend backend, bool default_sage, int head_dim, const char* note_key,
                            const char* note_reason) {
  if (backend == AttnBackend::flash) return false;
  if (backend == AttnBackend::sage) {
    H3_CHECK(head_dim == 128, "vidu_s3: SageAttention requires head_dim == 128");
    return true;
  }
  if (!default_sage) return false;
  if (head_dim == 128) return true;
  perf::state().note(note_key, note_reason);
  return false;
}

void attend_qkv(nn::Ctx& ctx, __nv_bfloat16* q, __nv_bfloat16* k, const __nv_bfloat16* v, int q_rows,
                int kv_rows, int heads, int head_dim, bool use_sage, const attn::Device& attn_dev, attn::Path sage_path,
                __nv_bfloat16* out, cudaStream_t stream) {
  const int hidden = heads * head_dim;
  if (use_sage) {
    H3_CHECK(head_dim == 128, "vidu_s3: SageAttention requires head_dim == 128");
    auto sc = ctx.scope();
    auto ws = ctx.alloc_ws(attn::workspace_bytes(sage_path, q_rows, heads, kv_rows));
    if (ctx.is_measuring()) return;
    attn::Args a{};
    a.q = q;
    a.k = k;
    a.v = v;
    a.rows = q_rows;
    a.heads = heads;
    a.device = attn_dev;
    a.path = sage_path;
    a.workspace = ws.data;
    a.workspace_bytes = ws.bytes;
    a.out = out;
    a.q_row_stride = hidden;
    a.kv_row_stride = hidden;
    a.kv_rows = kv_rows;
    const attn::Plan p{.keys = attn::Keys::all, .rows = {.active_rows = q_rows, .reuse = attn::Reuse::none}};
    attn::attend(a, p, stream);
    return;
  }
  if (ctx.is_measuring()) return;
  flash::Args a{};
  a.q = q;
  a.k = k;
  a.v = v;
  a.row_stride = hidden;
  a.head_stride = head_dim;
  a.rows = q_rows;
  a.q_heads = heads;
  a.kv_heads = heads;
  a.head_dim = head_dim;
  a.norm = flash::Norm::none;
  a.mask = flash::Mask::full;
  a.dtype = flash::Dtype::bf16;
  a.out = out;
  a.kv_rows = kv_rows;
  a.kv_row_stride = hidden;
  a.kv_head_stride = head_dim;
  flash::attend(a, stream);
}

void run_linear(nn::Ctx& c, const LinearSlot& slot, const __nv_bfloat16* x, int rows, __nv_bfloat16* y,
                cudaStream_t stream) {
  H3_CHECK(slot.present(), "vidu_s3::run_linear: empty LinearSlot");
  if (rows == 0) return;
  auto sc = c.scope();
  const std::size_t ws_bytes = linear_workspace_bytes(rows, slot);
  auto ws = c.alloc_ws(ws_bytes);
  if (c.is_measuring()) return;

  if (slot.kind == WeightKind::bf16) {
    linear::dense_gemm(linear::DenseGemm{
                           .w = slot.bf16_w,
                           .x = x,
                           .y = y,
                           .bias = slot.bias,
                           .m = rows,
                           .n = slot.rows,
                           .k = slot.cols,
                           .ab_type = CUDA_R_16BF,
                           .cd_type = CUDA_R_16BF,
                           .compute = CUBLAS_COMPUTE_32F,
                           .beta = 0.0f,
                           .workspace = ws.data,
                           .workspace_bytes = ws.bytes,
                           .trans_w = true,
                           .trans_x = false,
                       },
                       stream);
    return;
  }
  if (slot.kind == WeightKind::w8a8_g64 || slot.kind == WeightKind::w8a8_g128) {
    const int gs = slot.group_size > 0 ? slot.group_size : (slot.kind == WeightKind::w8a8_g128 ? 128 : 64);
    const auto coded = linear::int8_groupwise::quantize(x, rows, slot.cols, gs, ws.data, stream);
    const linear::int8_groupwise::Weight w{slot.i8_codes, slot.w_scale, slot.rows, slot.cols, gs};
    linear::int8_groupwise::multiply(coded, w, y, stream);
  } else {
    linear::w4a8_signmag::multiply(x, rows, to_w4a8_weight(slot), y, ws.data, stream);
  }
  if (slot.bias != nullptr) norm::add_bias(y, slot.bias, rows, slot.rows, stream);
}

void run_gated_mlp(nn::Ctx& c, const LinearSlot& fc1, const LinearSlot& fc2, const __nv_bfloat16* x, int rows,
                   __nv_bfloat16* y, cudaStream_t stream) {
  H3_CHECK(fc1.present() && fc2.present() && (fc1.rows % 2) == 0, "vidu_s3::run_gated_mlp: invalid slots");
  if (rows == 0) return;
  auto sc = c.scope();
  const int inter = fc1.rows / 2;
  auto gate_up = c.alloc<__nv_bfloat16>(rows, fc1.rows);
  run_linear(c, fc1, x, rows, gate_up.data, stream);

  if (fc2.kind == WeightKind::w8a8_g64) {
    auto ws = c.alloc_ws(linear::int8_groupwise::coded_bytes(rows, inter, 64));
    if (c.is_measuring()) return;
    const auto coded = linear::int8_groupwise::swiglu_quantize_g64(gate_up.data, rows, inter, ws.data, stream);
    const linear::int8_groupwise::Weight w{fc2.i8_codes, fc2.w_scale, fc2.rows, fc2.cols, 64};
    linear::int8_groupwise::multiply(coded, w, y, stream);
    if (fc2.bias != nullptr) norm::add_bias(y, fc2.bias, rows, fc2.rows, stream);
    return;
  }

  auto act = c.alloc<__nv_bfloat16>(rows, inter);
  if (!c.is_measuring()) norm::swiglu(gate_up.data, act.data, rows, inter, stream);
  run_linear(c, fc2, act.data, rows, y, stream);
}

void run_gelu_mlp(nn::Ctx& c, const LinearSlot& fc1, const LinearSlot& fc2, const __nv_bfloat16* x, int rows,
                  __nv_bfloat16* y, cudaStream_t stream) {
  H3_CHECK(fc1.present() && fc2.present() && fc1.rows == fc2.cols, "vidu_s3::run_gelu_mlp: invalid slots");
  if (rows == 0) return;
  auto sc = c.scope();
  auto hid = c.alloc<__nv_bfloat16>(rows, fc1.rows);
  run_linear(c, fc1, x, rows, hid.data, stream);
  if (!c.is_measuring()) {
    norm::gelu_exact(hid.data, static_cast<std::size_t>(rows) * static_cast<std::size_t>(fc1.rows), stream);
  }
  run_linear(c, fc2, hid.data, rows, y, stream);
}

std::vector<std::vector<__nv_bfloat16>> precompute_timestep_embeds(const Safetensors& st,
                                                                   std::span<const float> times, int hidden,
                                                                   bool fp32_silu) {
  constexpr int k_freq_dim = 256;
  constexpr int k_half = k_freq_dim / 2;
  const auto w1 = read_as<float>(st, "timestep_embed.linear1.weight");
  const auto b1 = read_as<float>(st, "timestep_embed.linear1.bias");
  const auto w2 = read_as<float>(st, "timestep_embed.linear2.weight");
  const auto b2 = read_as<float>(st, "timestep_embed.linear2.bias");
  H3_CHECK(w1.size() == std::size_t(hidden) * k_freq_dim && b1.size() == std::size_t(hidden),
             "vidu_s3: invalid timestep_embed.linear1 shape");
  H3_CHECK(w2.size() == std::size_t(hidden) * hidden && b2.size() == std::size_t(hidden),
             "vidu_s3: invalid timestep_embed.linear2 shape");

  std::vector<float> freqs(k_half);
  const double log_max = std::log(10000.0);
  for (int i = 0; i < k_half; ++i) freqs[std::size_t(i)] = static_cast<float>(std::exp(-log_max * i / k_half));

  std::vector<std::vector<__nv_bfloat16>> out;
  out.reserve(times.size());
  for (float t : times) {
    std::vector<__nv_bfloat16> feat(k_freq_dim);
    const float t_scaled = round_bf16_host(round_bf16_host(t) * 1000.0f);
    for (int i = 0; i < k_half; ++i) {
      const float phase = t_scaled * freqs[std::size_t(i)];
      feat[std::size_t(i)] = __float2bfloat16_rn(std::cos(phase));
      feat[std::size_t(k_half + i)] = __float2bfloat16_rn(std::sin(phase));
    }
    auto h1 = cpu_linear_bf16(w1, b1, feat, hidden, k_freq_dim);
    for (auto& v : h1) {
      const float f = __bfloat162float(v);
      v = __float2bfloat16_rn(fp32_silu ? silu_f32_host(f) : silu_bf16_host(f));
    }
    out.push_back(cpu_linear_bf16(w2, b2, h1, hidden, hidden));
  }
  return out;
}

std::vector<__nv_bfloat16> precompute_adaln_bf16(const Safetensors& st, std::string_view prefix,
                                                 std::span<const std::vector<__nv_bfloat16>> t_embs, int hidden,
                                                 bool fp32_silu) {
  return precompute_modulation<__nv_bfloat16, 4>(st, std::string(prefix) + ".modulate_proj", t_embs, hidden, fp32_silu);
}

std::vector<float> precompute_adaln_refiner_f32(const Safetensors& st, std::string_view prefix,
                                                std::span<const std::vector<__nv_bfloat16>> t_embs, int hidden) {
  return precompute_modulation<float, 4>(st, std::string(prefix) + ".modulate_proj", t_embs, hidden, false);
}

std::vector<__nv_bfloat16> precompute_final_scale_bf16(const Safetensors& st,
                                                       std::span<const std::vector<__nv_bfloat16>> t_embs, int hidden) {
  return precompute_modulation<__nv_bfloat16, 1>(st, "final_layer.adaln_modulation.1", t_embs, hidden, false);
}

std::vector<float> precompute_final_scale_refiner_f32(const Safetensors& st,
                                                      std::span<const std::vector<__nv_bfloat16>> t_embs, int hidden) {
  return precompute_modulation<float, 1>(st, "final_layer.adaln_modulation.1", t_embs, hidden, false);
}

}  // namespace h3::vidu_s3
