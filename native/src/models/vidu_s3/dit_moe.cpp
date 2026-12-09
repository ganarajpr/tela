#include "models/vidu_s3/dit.h"

#include "core/check.h"
#include "kernels/linear/blas.h"
#include "kernels/moe/moe.h"
#include "kernels/norm/norm.h"

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

namespace h3::vidu_s3 {
namespace {

template <class Fn>
void dispatch_float_view(const TensorView& v, Fn&& fn) {
  if (v.dtype == Dtype::bf16) {
    const auto* p = reinterpret_cast<const __nv_bfloat16*>(v.data);
    fn([p](std::size_t i) { return p[i]; }, [p](std::size_t i) { return __bfloat162float(p[i]); });
  } else if (v.dtype == Dtype::f32) {
    const auto* p = reinterpret_cast<const float*>(v.data);
    fn([p](std::size_t i) { return __float2bfloat16_rn(p[i]); }, [p](std::size_t i) { return p[i]; });
  } else {
    const auto* p = reinterpret_cast<const __half*>(v.data);
    fn([p](std::size_t i) { return __float2bfloat16_rn(__half2float(p[i])); },
       [p](std::size_t i) { return __half2float(p[i]); });
  }
}

ExpertLayout inspect_expert_weight(const Safetensors& st, std::string_view base, int experts, int expected_rows,
                                   int expected_cols, bool is_down) {
  const std::string b(base);
  const TensorView& wv = st.at(b + ".weight");
  ExpertLayout lo{};
  lo.present = true;
  lo.experts = experts;

  if (st.has(b + ".group_scale")) {
    const TensorView& gs = st.at(b + ".group_scale");
    const TensorView& cs = st.at(b + ".channel_scale");
    const TensorView& sm = st.at(b + ".inv_smooth");
    H3_CHECK(wv.dtype == Dtype::u8 && gs.dtype == Dtype::u8 && cs.dtype == Dtype::f32 && sm.dtype == Dtype::f32,
               st.path().string() + ": invalid w4a8 expert dtypes for " + b);
    lo.fmt = h3::kernels::moe::Format::w4a8_signmag;
    const bool is_4d = (wv.shape.size() == 4);
    H3_CHECK(is_4d || wv.shape.size() == 3, st.path().string() + ": invalid w4a8 expert rank for " + b);
    const std::size_t o = is_4d ? 1u : 0u;
    lo.num_ranks = is_4d ? static_cast<int>(wv.shape[0]) : 1;
    lo.src_ranks = lo.num_ranks;
    H3_CHECK(lo.num_ranks > 0 && static_cast<int>(wv.shape[o]) == experts,
               st.path().string() + ": invalid w4a8 expert rank/count for " + b);
    lo.rows = static_cast<int>(wv.shape[o + 1]);
    lo.padded_cols = static_cast<int>(wv.shape[o + 2]) * 2;
    lo.row_sharded = is_4d && is_down && (lo.num_ranks > 1);
    if (is_down && is_4d) {
      H3_CHECK(lo.rows == expected_rows && (expected_cols % lo.num_ranks) == 0,
                 st.path().string() + ": w4a8 down expert shape mismatch for " + b);
      lo.cols = expected_cols / lo.num_ranks;
      H3_CHECK(sm.shape.size() == 3 && static_cast<int>(sm.shape[0]) == lo.num_ranks &&
                     static_cast<int>(sm.shape[1]) == experts && static_cast<int>(sm.shape[2]) == lo.padded_cols,
                 st.path().string() + ": w4a8 down inv_smooth shape mismatch for " + b);
    } else {
      H3_CHECK(lo.num_ranks * lo.rows == expected_rows,
                 st.path().string() + ": w4a8 expert rows mismatch for " + b);
      lo.cols = expected_cols;
      H3_CHECK(sm.shape.size() == 2 && static_cast<int>(sm.shape[0]) == experts &&
                     static_cast<int>(sm.shape[1]) == lo.padded_cols,
                 st.path().string() + ": w4a8 inv_smooth shape mismatch for " + b);
    }
    const std::size_t expect_rank = o + 3u;
    H3_CHECK(gs.shape.size() == expect_rank && (!is_4d || gs.shape[0] == wv.shape[0]) &&
                   gs.shape[o] == wv.shape[o] && gs.shape[o + 1] == wv.shape[o + 1] &&
                   static_cast<int>(gs.shape[o + 2]) == lo.padded_cols / 16,
               st.path().string() + ": w4a8 expert group_scale shape mismatch for " + b);
    H3_CHECK(cs.shape.size() == expect_rank - 1u && (!is_4d || cs.shape[0] == wv.shape[0]) &&
                   cs.shape[o] == wv.shape[o] && cs.shape[o + 1] == wv.shape[o + 1],
               st.path().string() + ": w4a8 expert channel_scale shape mismatch for " + b);
    H3_CHECK(lo.cols > 0 && lo.cols <= lo.padded_cols && (lo.padded_cols % 128) == 0,
               st.path().string() + ": invalid w4a8 expert cols/padded_cols for " + b);
    return lo;
  }

  H3_CHECK(is_float_dtype(wv.dtype) && (wv.shape.size() == 3 || wv.shape.size() == 4),
             st.path().string() + ": expected float 3D or 4D expert weight for " + b);
  lo.fmt = h3::kernels::moe::Format::bf16;
  lo.num_ranks = 1;
  lo.row_sharded = false;
  lo.rows = expected_rows;
  lo.cols = expected_cols;
  lo.padded_cols = 0;
  H3_CHECK((lo.cols & 7) == 0, st.path().string() + ": bf16 expert cols must be multiple of 8 for " + b);

  if (wv.shape.size() == 4) {
    lo.src_ranks = static_cast<int>(wv.shape[0]);
    H3_CHECK(lo.src_ranks > 1 && static_cast<int>(wv.shape[1]) == experts,
               st.path().string() + ": invalid 4D bf16 expert shape for " + b);
    const int d2 = static_cast<int>(wv.shape[2]);
    const int d3 = static_cast<int>(wv.shape[3]);
    H3_CHECK(is_down ? (lo.src_ranks * d2 == expected_cols && d3 == expected_rows)
                     : (d2 == expected_cols && lo.src_ranks * d3 == expected_rows),
               st.path().string() + ": 4D bf16 expert dims mismatch for " + b);
  } else {
    lo.src_ranks = 1;
    H3_CHECK(static_cast<int>(wv.shape[0]) == experts && static_cast<int>(wv.shape[1]) == expected_cols &&
                   static_cast<int>(wv.shape[2]) == expected_rows,
               st.path().string() + ": 3D bf16 expert dims mismatch for " + b);
  }
  return lo;
}

void place_expert_weight(ExpertLayout& lo, std::size_t& cursor, std::size_t align_bytes) noexcept {
  if (!lo.present) return;
  if (lo.fmt == h3::kernels::moe::Format::bf16) {
    const std::size_t bytes = static_cast<std::size_t>(lo.experts) * static_cast<std::size_t>(lo.rows) *
                              static_cast<std::size_t>(lo.cols) * sizeof(__nv_bfloat16);
    lo.weights_off = advance_aligned(cursor, bytes, align_bytes);
    return;
  }
  const std::size_t slices = static_cast<std::size_t>(lo.num_ranks) * static_cast<std::size_t>(lo.experts);
  const std::size_t inv_slices = static_cast<std::size_t>(lo.row_sharded ? lo.num_ranks : 1) *
                                 static_cast<std::size_t>(lo.experts);
  lo.weights_off = advance_aligned(
      cursor, slices * static_cast<std::size_t>(lo.rows) * static_cast<std::size_t>(lo.padded_cols / 2), align_bytes);
  lo.gs_off = advance_aligned(
      cursor, slices * static_cast<std::size_t>(lo.rows) * static_cast<std::size_t>(lo.padded_cols / 16), align_bytes);
  lo.cs_off = advance_aligned(cursor, slices * static_cast<std::size_t>(lo.rows) * sizeof(float), align_bytes);
  lo.smooth_off = advance_aligned(cursor, inv_slices * static_cast<std::size_t>(lo.padded_cols) * sizeof(float),
                                  align_bytes);
}

void queue_expert_weight(const Safetensors& st, std::string_view base, const ExpertLayout& lo, bool is_down,
                         std::byte* dst_base, std::vector<HostCopy>& copies) {
  if (!lo.present) return;
  const std::string b(base);
  const TensorView& wv = st.at(b + ".weight");
  if (lo.fmt == h3::kernels::moe::Format::w4a8_signmag) {
    copies.push_back({dst_base + lo.weights_off, st.slice(wv)});
    copies.push_back({dst_base + lo.gs_off, st.slice(st.at(b + ".group_scale"))});
    copies.push_back({dst_base + lo.cs_off, st.slice(st.at(b + ".channel_scale"))});
    copies.push_back({dst_base + lo.smooth_off, st.slice(st.at(b + ".inv_smooth"))});
    return;
  }

  auto* dst = reinterpret_cast<__nv_bfloat16*>(dst_base + lo.weights_off);
  const std::size_t exp_n = static_cast<std::size_t>(lo.experts);
  const std::size_t rows = static_cast<std::size_t>(lo.rows);
  const std::size_t cols = static_cast<std::size_t>(lo.cols);
  const std::size_t ranks = static_cast<std::size_t>(lo.src_ranks);
  const std::size_t rows_r = is_down ? rows : (rows / ranks);
  const std::size_t cols_r = is_down ? (cols / ranks) : cols;
  const std::size_t rank_dst_stride = is_down ? cols_r : (rows_r * cols);

  dispatch_float_view(wv, [&](auto read_bf16, auto&&) {
    for (std::size_t r = 0; r < ranks; ++r) {
      for (std::size_t e = 0; e < exp_n; ++e) {
        const std::size_t src_base = (r * exp_n + e) * cols_r * rows_r;
        __nv_bfloat16* d_exp = dst + e * rows * cols + r * rank_dst_stride;
        for (std::size_t k = 0; k < cols_r; ++k) {
          const std::size_t src_row = src_base + k * rows_r;
          for (std::size_t n = 0; n < rows_r; ++n) d_exp[n * cols + k] = read_bf16(src_row + n);
        }
      }
    }
  });
}

h3::kernels::moe::ExpertWeight dummy_expert_weight(const ExpertLayout& lo) noexcept {
  if (!lo.present) return {};
  static const std::uint64_t k_sentinel = 0;
  h3::kernels::moe::ExpertWeight ew{};
  ew.weights = &k_sentinel;
  if (lo.fmt == h3::kernels::moe::Format::w4a8_signmag) {
    ew.group_scale = reinterpret_cast<const std::uint8_t*>(&k_sentinel);
    ew.channel_scale = reinterpret_cast<const float*>(&k_sentinel);
    ew.inv_smooth = reinterpret_cast<const float*>(&k_sentinel);
  }
  ew.rows = lo.rows;
  ew.cols = lo.cols;
  ew.padded_cols = lo.padded_cols;
  ew.num_ranks = lo.num_ranks;
  ew.row_sharded = lo.row_sharded;
  return ew;
}

}  // namespace

h3::kernels::moe::ExpertWeight ExpertLayout::bind(const std::byte* base) const noexcept {
  if (!present || base == nullptr) return {};
  h3::kernels::moe::ExpertWeight ew{};
  ew.weights = base + weights_off;
  if (fmt == h3::kernels::moe::Format::w4a8_signmag) {
    ew.group_scale = reinterpret_cast<const std::uint8_t*>(base + gs_off);
    ew.channel_scale = reinterpret_cast<const float*>(base + cs_off);
    ew.inv_smooth = reinterpret_cast<const float*>(base + smooth_off);
  }
  ew.rows = rows;
  ew.cols = cols;
  ew.padded_cols = padded_cols;
  ew.num_ranks = num_ranks;
  ew.row_sharded = row_sharded;
  return ew;
}

MoeLayout inspect_moe(const Safetensors& st, std::string_view prefix, const BackboneConfig& cfg) {
  const std::string p(prefix);
  MoeLayout mo{};
  mo.present = true;
  mo.router_proj = inspect_linear(st, p + ".router.proj", cfg.hidden, cfg.hidden, true);

  const TensorView& gv = st.at(p + ".router.gate.weight");
  H3_CHECK(is_float_dtype(gv.dtype) && (gv.shape.size() == 2 || gv.shape.size() == 3),
             st.path().string() + ": invalid router.gate.weight for " + p);
  if (gv.shape.size() == 3) {
    mo.gate_src_ranks = static_cast<int>(gv.shape[0]);
    H3_CHECK(mo.gate_src_ranks > 1 && static_cast<int>(gv.shape[1]) == cfg.num_experts &&
                   mo.gate_src_ranks * static_cast<int>(gv.shape[2]) == cfg.hidden,
               st.path().string() + ": 3D router.gate.weight shape mismatch for " + p);
  } else {
    mo.gate_src_ranks = 1;
    H3_CHECK(static_cast<int>(gv.shape[0]) == cfg.num_experts && static_cast<int>(gv.shape[1]) == cfg.hidden,
               st.path().string() + ": 2D router.gate.weight shape mismatch for " + p);
  }

  const TensorView& bv = st.at(p + ".router.expert_bias");
  H3_CHECK(is_float_dtype(bv.dtype) && bv.shape.size() == 1 && static_cast<int>(bv.shape[0]) == cfg.num_experts,
             st.path().string() + ": invalid router.expert_bias for " + p);

  mo.fc1 = inspect_expert_weight(st, p + ".experts.linear_fc1", cfg.num_experts, cfg.expert_hidden, cfg.hidden, false);
  mo.fc2 = inspect_expert_weight(st, p + ".experts.linear_fc2", cfg.num_experts, cfg.hidden, cfg.expert_hidden, true);
  H3_CHECK(mo.fc1.fmt == mo.fc2.fmt, st.path().string() + ": mixed expert weight formats in " + p);

  mo.shape.hidden = cfg.hidden;
  mo.shape.inter = cfg.expert_hidden;
  mo.shape.experts = cfg.num_experts;
  mo.shape.top_k = cfg.top_k;
  mo.shape.fmt = mo.fc1.fmt;
  mo.shape.act = h3::kernels::moe::ActKind::gelu_exact;
  return mo;
}

void place_moe(MoeLayout& mo, std::size_t& cursor, std::size_t align_bytes) noexcept {
  if (!mo.present) return;
  place_linear(mo.router_proj, cursor, align_bytes);
  mo.router_gate_off = advance_aligned(
      cursor, static_cast<std::size_t>(mo.shape.experts) * static_cast<std::size_t>(mo.shape.hidden) * sizeof(float),
      align_bytes);
  mo.expert_bias_off = advance_aligned(cursor, static_cast<std::size_t>(mo.shape.experts) * sizeof(float), align_bytes);
  place_expert_weight(mo.fc1, cursor, align_bytes);
  place_expert_weight(mo.fc2, cursor, align_bytes);
}

void queue_moe(const Safetensors& st, std::string_view prefix, const MoeLayout& mo, std::byte* dst_base,
               std::vector<HostCopy>& copies) {
  if (!mo.present) return;
  const std::string p(prefix);
  queue_linear(st, p + ".router.proj", mo.router_proj, dst_base, copies);

  const TensorView& gv = st.at(p + ".router.gate.weight");
  auto* gate_dst = reinterpret_cast<float*>(dst_base + mo.router_gate_off);
  const std::size_t experts = static_cast<std::size_t>(mo.shape.experts);
  const std::size_t hidden = static_cast<std::size_t>(mo.shape.hidden);
  const std::size_t ranks = static_cast<std::size_t>(mo.gate_src_ranks);
  const std::size_t cols_r = hidden / ranks;
  dispatch_float_view(gv, [&](auto&&, auto read_f32) {
    for (std::size_t r = 0; r < ranks; ++r) {
      for (std::size_t e = 0; e < experts; ++e) {
        const std::size_t src_off = (r * experts + e) * cols_r;
        float* d_row = gate_dst + e * hidden + r * cols_r;
        for (std::size_t c = 0; c < cols_r; ++c) d_row[c] = read_f32(src_off + c);
      }
    }
  });

  queue_or_convert<float>(st, p + ".router.expert_bias", {mo.shape.experts},
                          reinterpret_cast<float*>(dst_base + mo.expert_bias_off), copies);
  queue_expert_weight(st, p + ".experts.linear_fc1", mo.fc1, false, dst_base, copies);
  queue_expert_weight(st, p + ".experts.linear_fc2", mo.fc2, true, dst_base, copies);
}

MoeWeights bind_moe(const MoeLayout& mo, const std::byte* base) noexcept {
  if (!mo.present || base == nullptr) return {};
  MoeWeights w{};
  w.shape = mo.shape;
  w.router_proj = mo.router_proj.bind(base);
  w.router_gate_f32 = reinterpret_cast<const float*>(base + mo.router_gate_off);
  w.expert_bias_f32 = reinterpret_cast<const float*>(base + mo.expert_bias_off);
  w.fc1 = mo.fc1.bind(base);
  w.fc2 = mo.fc2.bind(base);
  return w;
}

MoeWeights dummy_moe(const MoeLayout& mo) noexcept {
  if (!mo.present) return {};
  static const float k_sentinel = 0.0f;
  MoeWeights w{};
  w.shape = mo.shape;
  w.router_proj = dummy_linear_slot(mo.router_proj);
  w.router_gate_f32 = &k_sentinel;
  w.expert_bias_f32 = &k_sentinel;
  w.fc1 = dummy_expert_weight(mo.fc1);
  w.fc2 = dummy_expert_weight(mo.fc2);
  return w;
}

void run_moe_ffn(nn::Ctx& c, const MoeWeights& moe, const __nv_bfloat16* x, int rows, __nv_bfloat16* y,
                 cudaStream_t stream) {
  H3_CHECK(moe.present(), "vidu_s3::run_moe_ffn: empty MoeWeights");
  if (rows == 0) return;

  const h3::kernels::moe::Shape& shape = moe.shape;
  const int hidden = shape.hidden;
  const int experts = shape.experts;
  const int top_k = shape.top_k;
  const bool measuring = c.is_measuring();

  auto sc = c.scope();
  auto idx = c.alloc<std::int32_t>(rows, top_k);
  auto wts = c.alloc<float>(rows, top_k);

  {
    auto rsc = c.scope();
    auto feat_bf16 = c.alloc<__nv_bfloat16>(rows, hidden);
    run_linear(c, moe.router_proj, x, rows, feat_bf16.data, stream);
    const std::size_t feat_elems = static_cast<std::size_t>(rows) * static_cast<std::size_t>(hidden);
    if (!measuring) norm::gelu_exact(feat_bf16.data, feat_elems, stream);

    auto feat_f32 = c.alloc<float>(rows, hidden);
    auto logits_f32 = c.alloc<float>(rows, experts);
    auto blas_ws = c.alloc_ws(k_blas_ws_bytes);
    if (!measuring) {
      norm::bf16_to_f32(feat_bf16.data, feat_f32.data, feat_elems, stream);
      linear::dense_gemm(linear::DenseGemm{
                             .w = moe.router_gate_f32,
                             .x = feat_f32.data,
                             .y = logits_f32.data,
                             .bias = nullptr,
                             .m = rows,
                             .n = experts,
                             .k = hidden,
                             .ab_type = CUDA_R_32F,
                             .cd_type = CUDA_R_32F,
                             .compute = CUBLAS_COMPUTE_32F,
                             .beta = 0.0f,
                             .workspace = blas_ws.data,
                             .workspace_bytes = blas_ws.bytes,
                             .trans_w = true,
                             .trans_x = false,
                         },
                         stream);
      h3::kernels::moe::topk(logits_f32.data, moe.expert_bias_f32, rows, idx.data, wts.data, nullptr, stream, shape, 1.0f);
    }
  }

  const int total_pairs = rows * top_k;
  auto route_ws = c.alloc_ws(h3::kernels::moe::route_bytes(rows, shape));
  auto act = c.alloc<__nv_bfloat16>(total_pairs, shape.inter);
  const std::size_t wg_ws_bytes = std::max(h3::kernels::moe::wgemm_workspace_bytes(rows, shape, moe.fc1),
                                           h3::kernels::moe::wgemm_workspace_bytes(rows, shape, moe.fc2));
  auto wg_ws = c.alloc_ws(wg_ws_bytes);
  auto down = c.alloc<__nv_bfloat16>(total_pairs, hidden);

  if (!measuring) {
    const h3::kernels::moe::RouteWork work = h3::kernels::moe::bind_route_work(route_ws.data, route_ws.bytes, rows, shape);
    h3::kernels::moe::route(idx.data, rows, work, stream);
    h3::kernels::moe::wgemm_up(moe.fc1, x, rows, work, act.data, wg_ws.data, stream);
    h3::kernels::moe::wgemm_down(moe.fc2, act.data, rows, work, down.data, wg_ws.data, stream);
    h3::kernels::moe::combine(down.data, wts.data, rows, y, stream, shape);
  }
}

}  // namespace h3::vidu_s3
