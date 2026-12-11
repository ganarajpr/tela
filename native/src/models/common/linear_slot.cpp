#include "models/common/linear_slot.h"

#include "core/cast.cuh"
#include "core/check.h"
#include "core/math.h"
#include "kernels/linear/blas.h"
#include "kernels/linear/int8_groupwise.h"
#include "kernels/linear/linear.h"
#include "kernels/linear/w4a8_signmag.h"
#include "kernels/norm/norm.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::model {

std::size_t bump_align_off(Bump& bump, std::size_t bytes, std::size_t align) {
  const std::size_t off = round_up(bump.offset, align);
  (void)bump.alloc<std::byte>(bytes, align);
  return off;
}

LinearOffs probe_linear(const Safetensors& st, const std::string& stem, int expected_rows, int expected_cols,
                        bool* any_quant_fallback, WeightKind expected_kind) {
  LinearOffs out{};
  auto& lay = out.layout;
  if (st.has(stem + ".packed") || (st.has(stem + ".qweight") && st.at(stem + ".qweight").dtype == Dtype::u8)) {
    out.use_packed_name = st.has(stem + ".packed");
    out.use_qweight_name = !out.use_packed_name;
    const TensorView& pk = st.at(out.use_packed_name ? (stem + ".packed") : (stem + ".qweight"));
    const TensorView& gs = st.at(stem + ".group_scale");
    const TensorView& cs = st.at(stem + ".channel_scale");
    TELA_CHECK(pk.dtype == Dtype::u8 && pk.shape.size() == 2, stem + ": invalid w4a8 packed tensor");
    TELA_CHECK(gs.dtype == Dtype::u8 && gs.shape.size() == 2, stem + ": invalid w4a8 group_scale tensor");
    TELA_CHECK(cs.dtype == Dtype::f32 && cs.shape.size() == 1, stem + ": invalid w4a8 channel_scale tensor");
    lay.kind = WeightKind::w4a8_signmag;
    lay.rows = static_cast<int>(pk.shape[0]);
    lay.padded_cols = static_cast<int>(pk.shape[1] * 2);
    lay.cols = expected_cols > 0 ? expected_cols : lay.padded_cols;
    TELA_CHECK(static_cast<int>(cs.shape[0]) == lay.rows && static_cast<int>(gs.shape[0]) == lay.rows &&
                   static_cast<int>(gs.shape[1]) == lay.padded_cols / 16,
               stem + ": w4a8 metadata shape mismatch");
    lay.has_inv_smooth = st.has(stem + ".inv_smooth");
    if (lay.has_inv_smooth) {
      const TensorView& iv = st.at(stem + ".inv_smooth");
      TELA_CHECK(iv.dtype == Dtype::f32 && iv.shape.size() == 1 && static_cast<int>(iv.shape[0]) == lay.padded_cols,
                 stem + ": invalid w4a8 inv_smooth tensor");
    }
  } else {
    out.use_qweight_name = st.has(stem + ".qweight");
    const TensorView& w = st.at(out.use_qweight_name ? (stem + ".qweight") : (stem + ".weight"));
    TELA_CHECK(w.shape.size() == 2, stem + ": linear weight must be 2D");
    lay.rows = static_cast<int>(w.shape[0]);
    lay.cols = static_cast<int>(w.shape[1]);
    lay.padded_cols = lay.cols;
    if (w.dtype == Dtype::i8) {
      out.use_scale_short = !st.has(stem + ".weight_scale") && st.has(stem + ".scale");
      const TensorView& sc = st.at(out.use_scale_short ? (stem + ".scale") : (stem + ".weight_scale"));
      TELA_CHECK(sc.dtype == Dtype::f32, stem + ": int8 scale must be F32");
      if (sc.shape.size() == 2 && sc.shape[1] > 1) {
        const int groups = static_cast<int>(sc.shape[1]);
        TELA_CHECK(sc.shape[0] == lay.rows && (lay.cols % groups) == 0, stem + ": invalid groupwise scale shape");
        lay.kind = WeightKind::int8_groupwise;
        lay.group_size = lay.cols / groups;
        TELA_CHECK(lay.group_size == 64 || lay.group_size == 128, stem + ": unsupported int8 group_size");
      } else {
        const bool ok_1d = sc.shape.size() == 1 && sc.shape[0] == lay.rows;
        const bool ok_2d = sc.shape.size() == 2 && sc.shape[0] == lay.rows && sc.shape[1] == 1;
        TELA_CHECK(ok_1d || ok_2d, stem + ": invalid per-row weight_scale shape");
        lay.kind = WeightKind::int8_per_row;
      }
    } else {
      TELA_CHECK(w.dtype == Dtype::bf16, stem + ": linear weight must be BF16, I8, or U8");
      lay.kind = WeightKind::bf16;
      if (any_quant_fallback != nullptr && expected_kind != WeightKind::bf16) *any_quant_fallback = true;
    }
  }
  if (expected_rows > 0) TELA_CHECK(lay.rows == expected_rows, stem + ": row count mismatch");
  if (expected_cols > 0) TELA_CHECK(lay.cols == expected_cols, stem + ": col count mismatch");
  return out;
}

void place_linear_offs(Bump& bump, LinearOffs& o, std::size_t align) {
  const auto& l = o.layout;
  switch (l.kind) {
    case WeightKind::bf16:
      o.codes = bump_align_off(bump, std::size_t(l.rows) * std::size_t(l.cols) * sizeof(__nv_bfloat16), align);
      break;
    case WeightKind::int8_per_row:
      o.codes = bump_align_off(bump, std::size_t(l.rows) * std::size_t(l.cols), align);
      o.scale = bump_align_off(bump, std::size_t(l.rows) * sizeof(float), align);
      break;
    case WeightKind::int8_groupwise:
      o.codes = bump_align_off(bump, std::size_t(l.rows) * std::size_t(l.cols), align);
      o.scale = bump_align_off(bump, std::size_t(l.rows) * std::size_t(l.cols / l.group_size) * sizeof(float), align);
      break;
    case WeightKind::w4a8_signmag:
      o.codes = bump_align_off(bump, std::size_t(l.rows) * std::size_t(l.padded_cols / 2), align);
      o.group_scale = bump_align_off(bump, std::size_t(l.rows) * std::size_t(l.padded_cols / 16), align);
      o.channel_scale = bump_align_off(bump, std::size_t(l.rows) * sizeof(float), align);
      if (l.has_inv_smooth) o.inv_smooth = bump_align_off(bump, std::size_t(l.padded_cols) * sizeof(float), align);
      break;
  }
}

LinearSlot bind_linear_slot(const std::byte* base, const LinearOffs& o) noexcept {
  LinearSlot s{};
  s.kind = o.layout.kind;
  s.rows = o.layout.rows;
  s.cols = o.layout.cols;
  s.group_size = o.layout.group_size;
  s.padded_cols = o.layout.padded_cols;
  s.num_ranks = 1;
  s.row_sharded = false;
  if (!base) return s;
  s.codes = base + o.codes;
  if (s.kind == WeightKind::int8_per_row || s.kind == WeightKind::int8_groupwise) {
    s.scale = reinterpret_cast<const float*>(base + o.scale);
  } else if (s.kind == WeightKind::w4a8_signmag) {
    s.group_scale = reinterpret_cast<const std::uint8_t*>(base + o.group_scale);
    s.channel_scale = reinterpret_cast<const float*>(base + o.channel_scale);
    if (o.layout.has_inv_smooth) s.inv_smooth = reinterpret_cast<const float*>(base + o.inv_smooth);
  }
  return s;
}

LinearSlot slice_linear_rows(const LinearSlot& s, int row_begin, int row_count) noexcept {
  LinearSlot sub = s;
  sub.rows = row_count;
  if (!s.codes) return sub;
  const auto* c = static_cast<const std::byte*>(s.codes);
  switch (s.kind) {
    case WeightKind::bf16:
      sub.codes = c + std::size_t(row_begin) * std::size_t(s.cols) * sizeof(__nv_bfloat16);
      break;
    case WeightKind::int8_per_row:
      sub.codes = c + std::size_t(row_begin) * std::size_t(s.cols);
      sub.scale = s.scale + row_begin;
      break;
    case WeightKind::int8_groupwise:
      sub.codes = c + std::size_t(row_begin) * std::size_t(s.cols);
      sub.scale = s.scale + std::size_t(row_begin) * std::size_t(s.cols / s.group_size);
      break;
    case WeightKind::w4a8_signmag: {
      const int pcols = s.padded_cols > 0 ? s.padded_cols : round_up(s.cols, 128);
      sub.codes = c + std::size_t(row_begin) * std::size_t(pcols / 2);
      sub.group_scale = s.group_scale + std::size_t(row_begin) * std::size_t(pcols / 16);
      sub.channel_scale = s.channel_scale + row_begin;
      break;
    }
  }
  if (s.bias) sub.bias = s.bias + row_begin;
  return sub;
}

void collect_linear_slices(const Safetensors& st, const std::string& stem, const LinearOffs& o,
                           std::vector<std::pair<std::size_t, ByteSource>>& out) {
  const std::string wkey = o.use_packed_name ? (stem + ".packed")
                                             : (o.use_qweight_name ? (stem + ".qweight") : (stem + ".weight"));
  out.push_back({o.codes, st.slice(st.at(wkey))});
  if (o.layout.kind == WeightKind::int8_per_row || o.layout.kind == WeightKind::int8_groupwise) {
    const std::string skey = o.use_scale_short ? (stem + ".scale") : (stem + ".weight_scale");
    out.push_back({o.scale, st.slice(st.at(skey))});
  } else if (o.layout.kind == WeightKind::w4a8_signmag) {
    out.push_back({o.group_scale, st.slice(st.at(stem + ".group_scale"))});
    out.push_back({o.channel_scale, st.slice(st.at(stem + ".channel_scale"))});
    if (o.layout.has_inv_smooth) out.push_back({o.inv_smooth, st.slice(st.at(stem + ".inv_smooth"))});
  }
}

void read_f32_vec(const Safetensors& st, PinnedUploader& loader, const std::string& name, std::size_t expected_elems,
                  float add_bias, float* dst) {
  const TensorView& v = st.at(name);
  std::size_t elems = 1;
  for (std::int64_t d : v.shape) elems *= static_cast<std::size_t>(d);
  TELA_CHECK(elems == expected_elems, name + ": element count mismatch");
  TELA_CHECK(is_float_dtype(v.dtype), name + ": expected float tensor");
  const ByteSource src = st.slice(v);
  if (v.dtype == Dtype::f32) {
    loader.read_host(dst, src);
    if (add_bias != 0.0f) {
      for (std::size_t i = 0; i < elems; ++i) dst[i] += add_bias;
    }
  } else if (v.dtype == Dtype::bf16) {
    std::vector<__nv_bfloat16> tmp(elems);
    loader.read_host(tmp.data(), src);
    for (std::size_t i = 0; i < elems; ++i) dst[i] = tela::to_f32(tmp[i]) + add_bias;
  } else {
    std::vector<__half> tmp(elems);
    loader.read_host(tmp.data(), src);
    for (std::size_t i = 0; i < elems; ++i) dst[i] = tela::to_f32(tmp[i]) + add_bias;
  }
}

void upload_layer_direct(PinnedUploader& uploader, const std::vector<Copy>& copies, std::byte* dst_dev,
                         cudaStream_t stream) {
  std::vector<DevCopy> batch;
  batch.reserve(copies.size());
  for (const Copy& cp : copies) {
    if (cp.file) {
      const auto off = cp.file->offset_of(cp.host, cp.bytes);
      TELA_CHECK(off.has_value(), "upload_layer_direct: direct slice outside mapped shard");
      batch.push_back(DevCopy{dst_dev + cp.offset, {cp.host, cp.bytes, cp.file, *off}});
    } else {
      batch.push_back(DevCopy{dst_dev + cp.offset, {cp.host, cp.bytes, nullptr, 0}});
    }
  }
  uploader.upload_batch(batch, stream);
}

LinearSlot place_linear(Bump& bump, const LinearLayout& layout) {
  TELA_CHECK(layout.rows > 0 && layout.cols > 0, "place_linear: rows and cols must be positive");
  LinearSlot slot{};
  slot.kind = layout.kind;
  slot.rows = layout.rows;
  slot.cols = layout.cols;

  switch (layout.kind) {
    case WeightKind::bf16:
      slot.codes = bump.alloc<__nv_bfloat16>(std::size_t(layout.rows) * std::size_t(layout.cols));
      break;
    case WeightKind::int8_per_row:
      slot.codes = bump.alloc<std::int8_t>(std::size_t(layout.rows) * std::size_t(layout.cols));
      slot.scale = bump.alloc<float>(static_cast<std::size_t>(layout.rows));
      break;
    case WeightKind::int8_groupwise: {
      const int g = layout.group_size > 0 ? layout.group_size : 64;
      TELA_CHECK(g == 64 || g == 128, "place_linear: int8_groupwise requires group_size 64 or 128");
      TELA_CHECK(layout.cols % g == 0, "place_linear: int8_groupwise requires cols divisible by group_size");
      slot.group_size = g;
      slot.codes = bump.alloc<std::int8_t>(std::size_t(layout.rows) * std::size_t(layout.cols));
      slot.scale = bump.alloc<float>(std::size_t(layout.rows) * std::size_t(layout.cols / g));
      break;
    }
    case WeightKind::w4a8_signmag: {
      const int pcols = layout.padded_cols > 0 ? layout.padded_cols : round_up(layout.cols, 128);
      TELA_CHECK(pcols >= layout.cols && pcols % 128 == 0,
               "place_linear: w4a8_signmag padded_cols must be >= cols and multiple of 128");
      const int ranks = std::max(1, layout.num_ranks);
      slot.padded_cols = pcols;
      slot.num_ranks = ranks;
      slot.row_sharded = layout.row_sharded;
      slot.codes = bump.alloc<std::uint8_t>(std::size_t(layout.rows) * std::size_t(pcols / 2));
      slot.group_scale = bump.alloc<std::uint8_t>(std::size_t(layout.rows) * std::size_t(pcols / 16));
      slot.channel_scale = bump.alloc<float>(static_cast<std::size_t>(layout.rows));
      if (layout.has_inv_smooth) slot.inv_smooth = bump.alloc<float>(std::size_t(ranks) * std::size_t(layout.cols));
      break;
    }
  }
  if (layout.has_bias) slot.bias = bump.alloc<__nv_bfloat16>(static_cast<std::size_t>(layout.rows));
  return slot;
}

std::size_t linear_workspace_bytes(int m, const LinearLayout& layout) {
  if (m <= 0) return 0;
  TELA_CHECK(layout.rows > 0 && layout.cols > 0, "linear_workspace_bytes: rows and cols must be positive");
  switch (layout.kind) {
    case WeightKind::bf16: return linear::bf16::coded_bytes(linear::Input::plain, m, layout.cols);
    case WeightKind::int8_per_row: return linear::int8::coded_bytes(linear::Input::plain, m, layout.cols);
    case WeightKind::int8_groupwise: {
      const int g = layout.group_size > 0 ? layout.group_size : 64;
      return linear::int8_groupwise::coded_bytes(m, layout.cols, g);
    }
    case WeightKind::w4a8_signmag: {
      const int pcols = layout.padded_cols > 0 ? layout.padded_cols : round_up(layout.cols, 128);
      return linear::w4a8_signmag::workspace_bytes(static_cast<std::size_t>(m), layout.cols, pcols,
                                                   std::max(1, layout.num_ranks), layout.row_sharded);
    }
  }
  throw std::runtime_error("linear_workspace_bytes: unknown WeightKind");
}

void linear_forward(const LinearSlot& slot, const __nv_bfloat16* x, int m, __nv_bfloat16* y, void* workspace,
                    cudaStream_t stream) {
  if (m == 0) return;
  TELA_CHECK(m > 0 && slot.rows > 0 && slot.cols > 0, "linear_forward: non-positive dimensions");
  TELA_CHECK(x != nullptr && y != nullptr && slot.codes != nullptr, "linear_forward: null tensor or weight");

  switch (slot.kind) {
    case WeightKind::bf16: {
      linear::dense_gemm({.w = slot.codes,
                          .x = x,
                          .y = y,
                          .bias = slot.bias,
                          .m = m,
                          .n = slot.rows,
                          .k = slot.cols,
                          .ab_type = CUDA_R_16BF,
                          .cd_type = CUDA_R_16BF,
                          .compute = CUBLAS_COMPUTE_32F,
                          .min_align = 16},
                         stream);
      return;
    }
    case WeightKind::int8_per_row: {
      TELA_CHECK(workspace != nullptr && slot.scale != nullptr, "linear_forward(int8_per_row): null workspace or scale");
      const linear::Coded cx = linear::int8::quantize(linear::Input::plain, x, m, slot.cols, workspace, stream);
      const linear::Coded cw{.codes = slot.codes, .scale = slot.scale, .rows = slot.rows, .cols = slot.cols};
      linear::int8::multiply(cx, cw, slot.bias, y, stream);
      return;
    }
    case WeightKind::int8_groupwise: {
      TELA_CHECK(workspace != nullptr && slot.scale != nullptr,
               "linear_forward(int8_groupwise): null workspace or scale");
      const int g = slot.group_size > 0 ? slot.group_size : 64;
      const linear::int8_groupwise::Coded cx =
          linear::int8_groupwise::quantize(x, m, slot.cols, g, workspace, stream);
      const linear::int8_groupwise::Weight w{
          static_cast<const std::int8_t*>(slot.codes), slot.scale, slot.rows, slot.cols, g};
      linear::int8_groupwise::multiply(cx, w, y, stream);
      if (slot.bias != nullptr) norm::add_bias(y, slot.bias, m, slot.rows, stream);
      return;
    }
    case WeightKind::w4a8_signmag: {
      TELA_CHECK(workspace != nullptr && slot.group_scale != nullptr && slot.channel_scale != nullptr,
               "linear_forward(w4a8_signmag): null workspace or scales");
      const int pcols = slot.padded_cols > 0 ? slot.padded_cols : round_up(slot.cols, 128);
      const linear::w4a8_signmag::Weight w{
          .packed = static_cast<const std::uint8_t*>(slot.codes),
          .group_scale = slot.group_scale,
          .channel_scale = slot.channel_scale,
          .inv_smooth = slot.inv_smooth,
          .rows = slot.rows,
          .cols = slot.cols,
          .padded_cols = pcols,
          .num_ranks = std::max(1, slot.num_ranks),
          .row_sharded = slot.row_sharded,
      };
      linear::w4a8_signmag::multiply(x, m, w, y, workspace, stream);
      if (slot.bias != nullptr) norm::add_bias(y, slot.bias, m, slot.rows, stream);
      return;
    }
  }
  throw std::runtime_error("linear_forward: unknown WeightKind");
}

void linear_forward(nn::Ctx& c, const LinearSlot& slot, nn::Tensor<const __nv_bfloat16> x,
                    nn::Tensor<__nv_bfloat16> y) {
  TELA_CHECK(x.rows == y.rows && x.cols == slot.cols && y.cols == slot.rows, "linear_forward: tensor shape mismatch");
  const auto scope = c.scope();
  const nn::Workspace ws = c.alloc_ws(linear_workspace_bytes(x.rows, slot));
  if (c.is_measuring()) return;
  linear_forward(slot, x.data, x.rows, y.data, ws.data, c.stream);
}

}  // namespace tela::model
