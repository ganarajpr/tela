#include "models/common/quantize.h"
#include "models/h3/dit_weights_internal.h"
#include "models/h3/baked_dwd.h"

#include "core/log.h"
#include "core/math.h"
#include "kernels/linear/calibrate_int4.h"
#include "kernels/linear/hessian_gptq.h"
#include "kernels/linear/nvfp4_format.h"
#include "kernels/linear/nvfp4_internal.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <filesystem>
#include <format>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace h3::model {
namespace {

using bf16 = __nv_bfloat16;
using Clock = std::chrono::steady_clock;

constexpr std::string_view k_h3_probe_layer = "blocks.0.attn.qkv_proj";
constexpr std::array<std::string_view, 2> k_h3_roots = {detail::root, ""};
constexpr int k_nvfp4_cache_schema_version = 4;
constexpr std::string_view k_nvfp4_calib_name = linear::nvfp4::k_calib_name_v2;
constexpr std::string_view k_nvfp4_hess_calib_name = "hessian_nvfp4_schur_r32";
constexpr std::size_t k_fold_gemm_scratch_bytes = std::size_t(64) << 20;

quant::ActScalesSpec h3_act_scales_spec(bool is_image_model) noexcept {
  if (is_image_model) {
    return {.primary_filename = "h3-image-act-scales.safetensors",
            .fallback_filename = "h3-act-scales.safetensors",
            .model_label = "H3-Image"};
  }
  return {.primary_filename = "h3-act-scales.safetensors",
          .fallback_filename = {},
          .model_label = "H3"};
}

template <class T>
std::span<const std::byte> vec_bytes(const std::vector<T>& v) {
  return std::as_bytes(std::span<const T>(v));
}

std::span<const std::byte> view_bytes(const TensorView& v) { return {v.data, v.bytes}; }

struct QuantConfig {
  quant::Format format = quant::Format::w4a4;
  linear::int4::CalibrateOptions int4_opts{};
  int group_size = linear::int4::default_group_size;
  int max_rank = 0;
  int hadamard = 0;
  bool use_hess = false;
  std::string_view tag = "w4a4";
  std::string_view cal_name = {};

  static QuantConfig make(quant::Format fmt, const W4A4LoadOptions& opts) {
    QuantConfig cfg;
    cfg.format = fmt;
    cfg.use_hess = !opts.hessians_dir.empty();
    if (fmt == quant::Format::w4a4) {
      cfg.int4_opts = linear::int4::default_calibrate_options();
      if (cfg.use_hess) cfg.int4_opts.hessians_dir = opts.hessians_dir;
      cfg.group_size = cfg.int4_opts.group_size;
    } else {
      cfg.hadamard = opts.nvfp4_hadamard ? linear::nvfp4::k_block_elems : 0;
      cfg.max_rank = linear::nvfp4::k_default_rank;
      cfg.tag = "nvfp4";
      cfg.cal_name = cfg.use_hess ? k_nvfp4_hess_calib_name : k_nvfp4_calib_name;
    }
    return cfg;
  }

  bool is_nvfp4() const { return format == quant::Format::nvfp4; }
  const char* hadamard_label() const { return hadamard == linear::nvfp4::k_block_elems ? "16" : "none"; }
  std::string nvfp4_schema_tag(std::string_view hess_id) const {
    std::string out = quant::nvfp4_cache_tag(hadamard, max_rank, k_nvfp4_cache_schema_version, cal_name);
    if (use_hess) out += "hess=" + std::string(hess_id) + "|";
    return out;
  }
};

struct LayerPayload {
  std::span<const std::byte> weight, scale, scale2, smooth, lora_up, lora_down;
  int rank = 0;
  int group_size = 0;
};

struct StagingBufs {
  std::size_t ws_bytes = 0, ld_bytes = 0, sm_bytes = 0;
  void* d_ws = nullptr;
  bf16 *d_ld = nullptr, *d_sm = nullptr;

  std::size_t total_bytes() const {
    return round_up(ws_bytes, std::size_t(256)) + round_up(ld_bytes, std::size_t(256)) +
           round_up(sm_bytes, std::size_t(256));
  }

  void alloc(Heap& scratch) {
    if (ws_bytes > 0) d_ws = scratch.alloc(ws_bytes, 256);
    if (ld_bytes > 0) d_ld = static_cast<bf16*>(scratch.alloc(ld_bytes, 256));
    if (sm_bytes > 0) d_sm = static_cast<bf16*>(scratch.alloc(sm_bytes, 256));
  }
};

struct CachePlan {
  std::string key;
  std::filesystem::path path;
  std::string schema_tag;
};

void report_progress(const CalibrateProgress& cb, std::string_view tag, std::string_view verb, int done, int total,
                     Clock::time_point t0, std::string_view key, bool log_periodic) {
  const double elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  if (cb) cb(done, total, elapsed_ms, key);
  else if (log_periodic && done % 10 == 0)
    log(tag, std::format("{} [{}/{}] ({:.1f} s)", verb, done, total, elapsed_ms / 1000.0));
}

void log_load_summary(const QuantConfig& cfg, std::string_view label, const std::filesystem::path& path,
                      std::string_view cache_key, std::span<const LayerPayload> views, double gb, double secs,
                      int resident) {
  if (cfg.is_nvfp4()) {
    const bool smoothed = !views.empty() && !views[0].smooth.empty();
    const int rank = views.empty() ? 0 : views[0].rank;
    log(cfg.tag, std::format("{} ({:.2f} GB · {:.2f} s · r={} · hadamard={} · smooth={} · resident={}/{} · {})", label,
                             gb, secs, rank, cfg.hadamard_label(),
                             smoothed ? "on" : "off", resident, block_count, path.filename().string()));
  } else if (cache_key.empty()) {
    log(cfg.tag, std::format("{} ({:.1f} GB · loaded in {:.2f} s · {})", label, gb, secs, path.filename().string()));
  } else {
    log(cfg.tag, std::format("{} (key={} · {:.1f} GB · loaded in {:.2f} s · {})", label, cache_key, gb, secs,
                             path.filename().string()));
  }
}

void log_cache_miss(const QuantConfig& cfg, std::string_view cache_key, int resident) {
  if (cfg.is_nvfp4()) {
    log(cfg.tag, std::format("cache miss (key={}) · calibrating {} blocks ({} · r={} · hadamard={} · resident={}/{})...",
                             cache_key, block_count, cfg.cal_name, cfg.max_rank,
                             cfg.hadamard_label(), resident, block_count));
  } else {
    log(cfg.tag, std::format("cache miss (key={}) · calibrating {} blocks ({} r={} + Walsh-Had H_{} + group-{} INT4 · resident={}/{})...",
                             cache_key, block_count, cfg.use_hess ? "Full-Hessian GPTQ" : "HSVDQuant DiagGPTQ",
                             cfg.max_rank, cfg.group_size, cfg.group_size, resident, block_count));
  }
}

void log_export_summary(const QuantConfig& cfg, const std::filesystem::path& out_path,
                        const std::filesystem::path& act_scales_path, const lora::Stack& stack, double gb,
                        double secs) {
  if (cfg.is_nvfp4()) {
    const std::size_t folded_loras = static_cast<std::size_t>(std::count_if(
        stack.files.begin(), stack.files.end(), [](const lora::File& lf) { return lf.apply == lora::Apply::fold; }));
    log(cfg.tag,
        std::format("exported self-contained ({:.2f} GB · {} · r={} · hadamard={} · act_scales={} · folded_loras={} · {:.2f} s · {})",
                    gb, cfg.cal_name, cfg.max_rank, cfg.hadamard_label(),
                    act_scales_path.filename().string(), folded_loras, secs, out_path.string()));
  } else {
    log(cfg.tag, std::format("exported self-contained ({:.2f} GB · g={} · r={} · {:.2f} s · {})", gb, cfg.group_size,
                             cfg.max_rank, secs, out_path.string()));
  }
}

std::vector<quant::LinearSpec> build_block_specs(const std::vector<lora::Linear>& linears, QuantConfig& cfg) {
  const std::size_t count = std::size_t(block_count) * 4;
  std::vector<quant::LinearSpec> specs;
  specs.reserve(count);
  for (std::size_t idx = 0; idx < count; ++idx) {
    const int blk = static_cast<int>(idx / 4);
    const int r =
        cfg.is_nvfp4() ? linear::nvfp4::k_default_rank : linear::int4::calibration_rank_for_block(blk, block_count);
    specs.push_back({detail::strip_diffusion_prefix(linears[idx].key), linears[idx].key, linears[idx].rows,
                     linears[idx].cols, blk, r});
  }
  cfg.max_rank = quant::layer_bounds(specs).max_rank;
  return specs;
}

std::size_t layer_weight_bytes(const QuantConfig& cfg, const quant::LinearSpec& sp, int rank, int grp, bool has_smooth) {
  return cfg.is_nvfp4() ? linear::nvfp4::weight_bytes(sp.rows, sp.cols, has_smooth, rank)
                        : linear::int4::weight_bytes(sp.rows, sp.cols, rank, grp);
}

LayerPayload inspect_w4a4_layer(const Safetensors& file, const std::filesystem::path& path, const std::string& pfx,
                                const quant::LinearSpec& sp) {
  const TensorView& lu = file.at(pfx + ".lora_up");
  const TensorView& ws = file.at(pfx + ".w_scale");
  if (lu.shape.size() != 2 || ws.shape.size() != 2)
    throw std::runtime_error(path.string() + ": unexpected tensor rank on " + pfx);
  const std::int64_t r64 = lu.shape[1];
  if (r64 <= 0 || r64 > linear::int4::max_rank || (r64 % 8) != 0)
    throw std::runtime_error(path.string() + ": invalid W4A4 rank " + std::to_string(r64) + " on " + pfx +
                             " (must be 8..64, multiple of 8)");
  const int rank = static_cast<int>(r64);
  const int grp = (ws.shape[1] > 0 && sp.cols % ws.shape[1] == 0) ? static_cast<int>(sp.cols / ws.shape[1]) : 0;
  if (grp != 64 && grp != 128 && grp != 256)
    throw std::runtime_error(path.string() + ": unsupported w_scale group size on " + pfx);
  const TensorView& qw = expect_tensor(file, pfx + ".q_weight", Dtype::u8, {sp.rows, sp.cols / 2});
  expect_tensor(file, pfx + ".w_scale", Dtype::f16, {sp.rows, sp.cols / grp});
  expect_tensor(file, pfx + ".lora_up", Dtype::bf16, {sp.rows, rank});
  const TensorView& ld = expect_tensor(file, pfx + ".lora_down", Dtype::bf16, {rank, sp.cols});
  const TensorView& sm = expect_tensor(file, pfx + ".smooth_scale", Dtype::bf16, {sp.cols});
  return {view_bytes(qw), view_bytes(ws), {}, view_bytes(sm), view_bytes(lu), view_bytes(ld), rank, grp};
}

LayerPayload inspect_nvfp4_layer(const Safetensors& file, const std::filesystem::path& path, const std::string& pfx,
                                 const quant::LinearSpec& sp) {
  if (file.has(pfx + ".comfy_quant")) {
    const TensorView& cq = file.at(pfx + ".comfy_quant");
    if (std::string_view(reinterpret_cast<const char*>(cq.data), cq.bytes).find("nvfp4") != std::string_view::npos) {
      throw std::runtime_error(path.string() + ": unsupported ComfyUI NVFP4 checkpoint (" + pfx +
                               ".comfy_quant uses CUTLASS 128x4 swizzled scales; export linear ModelOpt scales via "
                               "`tela quantize --format nvfp4`)");
    }
  }
  const TensorView& w = expect_tensor(file, pfx + ".weight", Dtype::u8, {sp.rows, sp.cols / 2});
  const TensorView& ws =
      expect_tensor(file, pfx + ".weight_scale", Dtype::f8_e4m3, {sp.rows, sp.cols / linear::nvfp4::k_block_elems});
  const TensorView& ws2 = file.at(pfx + ".weight_scale_2");
  const bool valid_s2 = ws2.shape.empty() || (ws2.shape.size() == 1 && ws2.shape[0] == 1);
  if (ws2.dtype != Dtype::f32 || !valid_s2 || ws2.bytes != sizeof(float))
    throw std::runtime_error(path.string() + ": NVFP4 weight_scale_2 mismatch on " + pfx);
  LayerPayload out{view_bytes(w), view_bytes(ws), view_bytes(ws2), {}, {}, {}, 0, linear::nvfp4::k_block_elems};
  if (file.has(pfx + ".smooth_scale"))
    out.smooth = view_bytes(expect_tensor(file, pfx + ".smooth_scale", Dtype::bf16, {sp.cols}));
  const bool has_lu = file.has(pfx + ".lora_up");
  if (has_lu != file.has(pfx + ".lora_down"))
    throw std::runtime_error(path.string() + ": partial NVFP4 SVDQuant factors on " + pfx);
  if (has_lu) {
    const TensorView& lu = expect_tensor(file, pfx + ".lora_up", Dtype::bf16, {sp.rows, linear::nvfp4::k_default_rank});
    const TensorView& ld =
        expect_tensor(file, pfx + ".lora_down", Dtype::bf16, {linear::nvfp4::k_default_rank, sp.cols});
    out.lora_up = view_bytes(lu);
    out.lora_down = view_bytes(ld);
    out.rank = linear::nvfp4::k_default_rank;
  }
  return out;
}

std::vector<LayerPayload> inspect_layers(QuantConfig& cfg, const Safetensors& file, const std::filesystem::path& path,
                                         std::span<const quant::LinearSpec> specs) {
  if (cfg.is_nvfp4()) cfg.hadamard = quant::detail::parse_nvfp4_hadamard(file, path);
  const auto pfx_opt = quant::detect_block_prefix(file, cfg.format, k_h3_probe_layer, k_h3_roots);
  if (!pfx_opt) {
    throw std::runtime_error(path.string() +
                             (cfg.is_nvfp4() ? ": missing NVFP4 block tensors (blocks.0.attn.qkv_proj.weight_scale_2)"
                                             : ": missing W4A4 block tensors (blocks.0.attn.qkv_proj.q_weight)"));
  }
  std::vector<LayerPayload> views;
  views.reserve(specs.size());
  for (const quant::LinearSpec& sp : specs) {
    const std::string pfx = std::string(*pfx_opt) + sp.key;
    views.push_back(cfg.is_nvfp4() ? inspect_nvfp4_layer(file, path, pfx, sp) : inspect_w4a4_layer(file, path, pfx, sp));
  }
  return views;
}

linear::Weight upload_layer(detail::Load& l, const Safetensors* src_file, const QuantConfig& cfg,
                            const quant::LinearSpec& sp, const LayerPayload& p, const StagingBufs& stage, void* out_mem,
                            std::vector<HostCopy>* host_copies = nullptr, std::byte* host_blk = nullptr,
                            std::uintptr_t stage_base = 0, bool borrow_codes = false) {
  auto slice = [&](std::span<const std::byte> span) {
    return src_file ? src_file->slice(span.data(), span.size())
                    : ByteSource{span.data(), span.size(), nullptr, 0};
  };
  std::vector<DevCopy> batch;
  batch.reserve(6);
  auto enqueue_codes = [&](void* dst_codes) {
    if (borrow_codes) return;
    if (host_copies && host_blk) {
      const std::size_t codes_intra = reinterpret_cast<std::uintptr_t>(dst_codes) - stage_base;
      host_copies->push_back({host_blk + codes_intra, slice(p.weight)});
    } else {
      batch.push_back({dst_codes, slice(p.weight)});
    }
  };

  if (!cfg.is_nvfp4()) {
    linear::Weight out = linear::int4::place_weight(out_mem, sp.rows, sp.cols, p.rank, p.group_size);
    enqueue_codes(out.codes);
    batch.push_back({const_cast<bf16*>(out.lora_up), slice(p.lora_up)});
    batch.push_back({stage.d_ws, slice(p.scale)});
    batch.push_back({stage.d_ld, slice(p.lora_down)});
    batch.push_back({stage.d_sm, slice(p.smooth)});
    detail::upload_batch(l, batch);
    linear::int4::prepare_weight(static_cast<const __half*>(stage.d_ws), stage.d_ld, stage.d_sm, out, l.stream);
    return out;
  }
  const bool has_sm = !p.smooth.empty();
  linear::Weight out = linear::nvfp4::place_weight(out_mem, sp.rows, sp.cols, cfg.hadamard, has_sm, p.rank);
  enqueue_codes(out.codes);
  batch.push_back({stage.d_ws, slice(p.scale)});
  batch.push_back({out.scale, slice(p.scale2)});
  if (has_sm) batch.push_back({const_cast<bf16*>(out.smooth_scale), slice(p.smooth)});
  if (p.rank > 0) {
    batch.push_back({const_cast<bf16*>(out.lora_up), slice(p.lora_up)});
    batch.push_back({stage.d_ld, slice(p.lora_down)});
  }
  detail::upload_batch(l, batch);
  linear::nvfp4::pack_weight_scales(static_cast<const std::uint8_t*>(stage.d_ws),
                                    const_cast<std::uint8_t*>(out.block_scale), sp.rows, sp.cols, l.stream);
  if (p.rank > 0) {
    linear::nvfp4::fold_smooth_lora_down(stage.d_ld, out.smooth_scale, const_cast<bf16*>(out.lora_down), p.rank, sp.cols,
                                         l.stream);
  }
  return out;
}

void write_host_payload(SafetensorsStreamWriter& writer, quant::Format fmt, const LayerPayload& p) {
  writer.write_host(p.weight.data(), p.weight.size());
  writer.write_host(p.scale.data(), p.scale.size());
  if (fmt == quant::Format::nvfp4) {
    writer.write_host(p.scale2.data(), p.scale2.size());
    writer.write_host(p.smooth.data(), p.smooth.size());
    if (!p.lora_up.empty()) {
      writer.write_host(p.lora_up.data(), p.lora_up.size());
      writer.write_host(p.lora_down.data(), p.lora_down.size());
    }
  } else {
    writer.write_host(p.lora_up.data(), p.lora_up.size());
    writer.write_host(p.lora_down.data(), p.lora_down.size());
    writer.write_host(p.smooth.data(), p.smooth.size());
  }
}

void append_layer_specs(const QuantConfig& cfg, std::span<const quant::LinearSpec> specs, std::vector<TensorSpec>& out) {
  if (!cfg.is_nvfp4()) {
    if (cfg.group_size != 64 && cfg.group_size != 128 && cfg.group_size != 256)
      throw std::runtime_error("w4a4 writer: unsupported group_size " + std::to_string(cfg.group_size));
    out.reserve(out.size() + specs.size() * 5);
    for (const quant::LinearSpec& sp : specs) {
      if (sp.cols % cfg.group_size != 0)
        throw std::runtime_error("w4a4 writer: k (" + std::to_string(sp.cols) + ") not divisible by group_size " +
                                 std::to_string(cfg.group_size));
      const int lr = sp.rank > 0 ? sp.rank : cfg.max_rank;
      out.push_back({sp.key + ".q_weight", "U8", {sp.rows, sp.cols / 2}, std::uint64_t(sp.rows) * (sp.cols / 2)});
      out.push_back({sp.key + ".w_scale", "F16", {sp.rows, sp.cols / cfg.group_size},
                     std::uint64_t(sp.rows) * (sp.cols / cfg.group_size) * 2});
      out.push_back({sp.key + ".lora_up", "BF16", {sp.rows, lr}, std::uint64_t(sp.rows) * lr * 2});
      out.push_back({sp.key + ".lora_down", "BF16", {lr, sp.cols}, std::uint64_t(lr) * sp.cols * 2});
      out.push_back({sp.key + ".smooth_scale", "BF16", {sp.cols}, std::uint64_t(sp.cols) * 2});
    }
    return;
  }
  out.reserve(out.size() + specs.size() * (cfg.max_rank > 0 ? 6 : 4));
  for (const quant::LinearSpec& sp : specs) {
    const std::string base = "model." + sp.full_key;
    out.push_back({base + ".weight", "U8", {sp.rows, sp.cols / 2}, std::uint64_t(sp.rows) * (sp.cols / 2)});
    out.push_back({base + ".weight_scale", "F8_E4M3", {sp.rows, sp.cols / linear::nvfp4::k_block_elems},
                   std::uint64_t(sp.rows) * (sp.cols / linear::nvfp4::k_block_elems)});
    out.push_back({base + ".weight_scale_2", "F32", {1}, sizeof(float)});
    out.push_back({base + ".smooth_scale", "BF16", {sp.cols}, std::uint64_t(sp.cols) * sizeof(bf16)});
    if (cfg.max_rank > 0) {
      out.push_back(
          {base + ".lora_up", "BF16", {sp.rows, cfg.max_rank}, std::uint64_t(sp.rows) * cfg.max_rank * sizeof(bf16)});
      out.push_back(
          {base + ".lora_down", "BF16", {cfg.max_rank, sp.cols}, std::uint64_t(cfg.max_rank) * sp.cols * sizeof(bf16)});
    }
  }
}

std::vector<std::pair<std::string, std::string>> build_metadata(const QuantConfig& cfg, bool self_contained,
                                                                const std::filesystem::path& act_scales_path,
                                                                std::string_view schema_tag) {
  if (cfg.is_nvfp4()) {
    return {
        {"format", "nvfp4"},
        {"self_contained", self_contained ? "true" : "false"},
        {"block_size", std::to_string(linear::nvfp4::k_block_elems)},
        {"scale_dtype", "F8_E4M3"},
        {"hadamard", cfg.hadamard_label()},
        {"svd_rank", std::to_string(cfg.max_rank)},
        {"calibration", std::string(cfg.cal_name)},
        {"cache_tag", std::string(schema_tag)},
        {"weight_scale_search", "awq_4over6"},
        {"act_scales", act_scales_path.filename().string()},
    };
  }
  const auto& o = cfg.int4_opts;
  const bool diag_gptq = !cfg.use_hess && o.diag_gptq && o.gamma > 0.f && cfg.group_size == 256;
  std::vector<std::pair<std::string, std::string>> meta = {
      {"calibrator", cfg.use_hess ? "native_full_hessian_gptq"
                                  : (diag_gptq ? "native_hsvd_diag_gptq" : "native_hsvd_rtn")},
      {"clip_w", cfg.use_hess ? "gptq_10pt" : (o.clip_w <= 0.f ? "auto_10pt" : std::format("{:.3g}", o.clip_w))},
      {"damping", std::format("{:.3g}", o.damping)},
      {"diag_gptq", diag_gptq ? "true" : "false"},
      {"format", self_contained ? "tela_w4a4_v1" : "h3_svdquant_w4a4_v1"},
      {"gamma", std::format("{:.3g}", o.gamma)},
      {"group_size", std::to_string(cfg.group_size)},
      {"hadamard", "walsh"},
      {"iters", std::to_string(o.iters)},
      {"rank", std::to_string(cfg.max_rank)},
      {"smooth_alpha", std::format("{:.3g}", o.alpha)},
      {"smooth_stat", "rms"},
      {"symmetric_7", "False"},
  };
  if (cfg.use_hess) meta.emplace_back("group_actorder", "true");
  if (!act_scales_path.empty()) meta.emplace_back("act_scales", act_scales_path.filename().string());
  if (self_contained) meta.emplace_back("self_contained", "true");
  return meta;
}

CachePlan resolve_cache_plan(const QuantConfig& cfg, const std::filesystem::path& checkpoint, const lora::Stack& stack,
                             const std::filesystem::path& act_scales_path, const W4A4LoadOptions& opts) {
  if (!cfg.is_nvfp4()) {
    const std::string key =
        quant::build_cache_key(checkpoint, stack, act_scales_path, opts.adapter_overlay, {}, &cfg.int4_opts);
    return {key, linear::int4::default_cache_path(key), {}};
  }
  const std::string hess_tag = cfg.use_hess ? quant::detail::hash_hessian_manifests(opts.hessians_dir) : std::string{};
  const std::string schema_tag = cfg.nvfp4_schema_tag(hess_tag);
  const std::string cal_key = cfg.use_hess ? (std::string(cfg.cal_name) + ":" + hess_tag) : std::string(cfg.cal_name);
  const std::string key = quant::build_nvfp4_cache_key(checkpoint, stack, act_scales_path, opts.adapter_overlay,
                                                       cfg.hadamard, cfg.max_rank, k_nvfp4_cache_schema_version, cal_key);
  return {key, linear::int4::default_cache_path(key, "nvfp4"), schema_tag};
}

struct CalibSession {
  const QuantConfig& cfg;
  Safetensors act_file;
  quant::LayerBounds bounds;
  bool populate_device = false;
  StagingBufs stage;
  std::optional<detail::HessianSource> hess_src;
  std::unique_ptr<linear::hessian_gptq::Engine> hess_eng;
  std::unique_ptr<linear::int4::Calibrator> int4_cal;
  bf16* d_x_rms = nullptr;
  float* d_tri_f32 = nullptr;
  double* d_h_f64 = nullptr;

  CalibSession(const QuantConfig& c, const quant::LayerBounds& b, const std::filesystem::path& hess_dir,
               const std::filesystem::path& act_path, bool pop_dev)
      : cfg(c), act_file(act_path), bounds(b), populate_device(pop_dev) {
    if (cfg.is_nvfp4()) {
      if (!cfg.use_hess || populate_device) {
        stage.ws_bytes = std::size_t(b.max_rows) * (b.max_cols / linear::nvfp4::k_block_elems);
        stage.ld_bytes = cfg.max_rank > 0 ? std::size_t(cfg.max_rank) * b.max_cols * sizeof(bf16) : 0;
      }
    } else if (cfg.use_hess && populate_device) {
      stage.ws_bytes = std::size_t(b.max_rows) * (b.max_cols / cfg.group_size) * sizeof(__half);
      stage.ld_bytes = std::size_t(b.max_rank) * b.max_cols * sizeof(bf16);
      stage.sm_bytes = std::size_t(b.max_cols) * sizeof(bf16);
    }
    if (cfg.use_hess) {
      hess_src = detail::HessianSource::open(hess_dir);
      const int hr = cfg.is_nvfp4() ? std::max(cfg.max_rank, 32) : cfg.max_rank;
      hess_eng = std::make_unique<linear::hessian_gptq::Engine>(b.max_rows, b.max_cols, hr);
    } else if (!cfg.is_nvfp4()) {
      int4_cal = std::make_unique<linear::int4::Calibrator>(b.max_rows, b.max_cols, b.max_rank, cfg.int4_opts);
    }
  }

  std::size_t scratch_bytes(std::size_t base_bytes) const {
    std::size_t total = base_bytes + round_up(std::size_t(bounds.max_cols) * sizeof(bf16), std::size_t(256)) +
                        stage.total_bytes() + (std::size_t(384) << 20);
    if (hess_eng) {
      total += hess_eng->vram_bytes() + hessian::upper_tri_elems(bounds.max_cols) * sizeof(float) +
               std::size_t(bounds.max_cols) * bounds.max_cols * sizeof(double) + (std::size_t(128) << 20);
    }
    return total;
  }

  void bind_scratch(detail::Load& l, Heap& scratch, std::size_t value_bytes, std::size_t stage_bytes,
                    std::size_t factor_bytes) {
    l.values = static_cast<float*>(scratch.alloc(value_bytes));
    l.stage = scratch.alloc(stage_bytes);
    if (factor_bytes > 0) {
      l.factors = scratch.alloc(factor_bytes);
      l.fold_scratch = scratch.alloc(k_fold_gemm_scratch_bytes, 256);
      l.fold_scratch_bytes = k_fold_gemm_scratch_bytes;
    }
    d_x_rms = static_cast<bf16*>(scratch.alloc(std::size_t(bounds.max_cols) * sizeof(bf16), 256));
    stage.alloc(scratch);
    if (hess_eng) {
      d_tri_f32 = static_cast<float*>(scratch.alloc(hessian::upper_tri_elems(bounds.max_cols) * sizeof(float), 256));
      d_h_f64 = static_cast<double*>(scratch.alloc(std::size_t(bounds.max_cols) * bounds.max_cols * sizeof(double), 256));
    }
  }

  linear::Weight emit_host(detail::Load& l, const quant::LinearSpec& sp, const LayerPayload& payload, void* out_mem,
                           SafetensorsStreamWriter& writer) {
    write_host_payload(writer, cfg.format, payload);
    return populate_device ? upload_layer(l, nullptr, cfg, sp, payload, stage, out_mem) : linear::Weight{};
  }

  linear::Weight calibrate_hessian(detail::Load& l, const quant::LinearSpec& sp, void* out_mem,
                                   SafetensorsStreamWriter& writer) {
    const std::vector<float> tri = hess_src->load_tri(sp.key, sp.cols);
    detail::upload(l, d_tri_f32, tri.data(), tri.size() * sizeof(float));
    hessian::unpack_upper_tri_f64_dev(d_tri_f32, d_h_f64, sp.cols, l.stream);
    if (!cfg.is_nvfp4()) {
      const linear::hessian_gptq::Int4Config hcfg{
          .rank = sp.rank,
          .group_size = cfg.group_size,
          .outer_iters = cfg.int4_opts.iters,
          .damping = cfg.int4_opts.damping,
          .smooth_alpha = cfg.int4_opts.alpha,
          .compute_baseline = false,
      };
      const auto res = hess_eng->calibrate_int4_layer(l.values, d_x_rms, d_h_f64, sp.rows, sp.cols, hcfg, l.stream);
      return emit_host(l, sp,
                       {vec_bytes(res.q_weight), vec_bytes(res.w_scale), {}, vec_bytes(res.smooth_scale),
                        vec_bytes(res.lora_up), vec_bytes(res.lora_down), sp.rank, cfg.group_size},
                       out_mem, writer);
    }
    const linear::hessian_gptq::Nvfp4Config hcfg{
        .rank = cfg.max_rank,
        .outer_iters = cfg.max_rank > 0 ? 2 : 1,
        .damping = 0.01,
        .smooth_alpha = 0.5f,
        .use_smooth = true,
        .hadamard16 = (cfg.hadamard == linear::nvfp4::k_block_elems),
        .group_actorder = true,
        .compute_baseline = false,
    };
    const auto res = hess_eng->calibrate_nvfp4_layer(l.values, d_x_rms, d_h_f64, sp.rows, sp.cols, hcfg, l.stream);
    return emit_host(l, sp,
                     {vec_bytes(res.q_weight), vec_bytes(res.block_scale),
                      std::as_bytes(std::span<const float>(&res.global_scale, 1)), vec_bytes(res.smooth_scale),
                      cfg.max_rank > 0 ? vec_bytes(res.lora_up) : std::span<const std::byte>{},
                      cfg.max_rank > 0 ? vec_bytes(res.lora_down) : std::span<const std::byte>{}, cfg.max_rank,
                      linear::nvfp4::k_block_elems},
                     out_mem, writer);
  }

  linear::Weight calibrate_fast(detail::Load& l, const quant::LinearSpec& sp, int layer_idx, void* out_mem,
                                SafetensorsStreamWriter& writer) {
    if (!cfg.is_nvfp4()) {
      const int lr = sp.rank > 0 ? sp.rank : cfg.max_rank;
      linear::Weight out = linear::int4::place_weight(out_mem, sp.rows, sp.cols, lr, cfg.group_size);
      const auto raw = int4_cal->calibrate_layer(l.values, d_x_rms, sp.rows, sp.cols, layer_idx, out, l.stream);
      writer.write_dev(raw.q_weight, std::size_t(sp.rows) * (sp.cols / 2), l.stream);
      writer.write_dev(raw.w_scale_nk, std::size_t(sp.rows) * (sp.cols / cfg.group_size) * 2, l.stream);
      writer.write_dev(raw.lora_up, std::size_t(sp.rows) * lr * 2, l.stream);
      writer.write_dev(raw.lora_down_raw, std::size_t(lr) * sp.cols * 2, l.stream);
      writer.write_dev(raw.smooth_scale, std::size_t(sp.cols) * 2, l.stream);
      return out;
    }
    const linear::Weight nv_w = linear::nvfp4::place_weight(out_mem, sp.rows, sp.cols, cfg.hadamard, true, cfg.max_rank);
    linear::nvfp4::calibrate_weight(l.values, d_x_rms, nv_w, l.stream, cfg.max_rank > 0 ? stage.d_ld : nullptr);
    linear::nvfp4::unpack_weight_scales(nv_w.block_scale, static_cast<std::uint8_t*>(stage.d_ws), sp.rows, sp.cols,
                                        l.stream);
    writer.write_dev(nv_w.codes, std::size_t(sp.rows) * (sp.cols / 2), l.stream);
    writer.write_dev(stage.d_ws, std::size_t(sp.rows) * (sp.cols / linear::nvfp4::k_block_elems), l.stream);
    writer.write_dev(nv_w.scale, sizeof(float), l.stream);
    writer.write_dev(nv_w.smooth_scale, std::size_t(sp.cols) * sizeof(bf16), l.stream);
    if (cfg.max_rank > 0) {
      writer.write_dev(nv_w.lora_up, std::size_t(sp.rows) * cfg.max_rank * sizeof(bf16), l.stream);
      writer.write_dev(stage.d_ld, std::size_t(cfg.max_rank) * sp.cols * sizeof(bf16), l.stream);
    }
    return nv_w;
  }

  linear::Weight run_layer(detail::Load& l, const lora::Linear& lin, const quant::LinearSpec& sp, int layer_idx,
                           void* out_mem, SafetensorsStreamWriter& writer) {
    detail::load_folded_fp32(l, lin);
    const TensorView& act_v = expect_tensor(act_file, sp.key, Dtype::bf16, {sp.cols});
    detail::upload(l, d_x_rms, act_v.data, act_v.bytes);
    return hess_eng ? calibrate_hessian(l, sp, out_mem, writer) : calibrate_fast(l, sp, layer_idx, out_mem, writer);
  }
};

struct OpenedCache {
  std::shared_ptr<Safetensors> file;
  std::vector<LayerPayload> views;
};

std::optional<OpenedCache> try_open_cache(QuantConfig& cfg, const CachePlan& cache,
                                          std::span<const quant::LinearSpec> specs) {
  std::optional<Safetensors> file = [&]() -> std::optional<Safetensors> {
    if (cfg.is_nvfp4()) {
      return quant::try_open_nvfp4_cache(cache.path, cfg.hadamard, cache.schema_tag,
                                         specs.size() * (cfg.max_rank > 0 ? 6 : 4), k_h3_probe_layer, k_h3_roots);
    }
    if (!std::filesystem::exists(cache.path)) return std::nullopt;
    try {
      return Safetensors(cache.path);
    } catch (const std::exception& err) {
      quant::detail::unlink_corrupt_cache(cfg.tag, cache.path, err.what());
      return std::nullopt;
    }
  }();
  if (!file) return std::nullopt;
  try {
    auto owner = std::make_shared<Safetensors>(std::move(*file));
    auto views = inspect_layers(cfg, *owner, cache.path, specs);
    return OpenedCache{std::move(owner), std::move(views)};
  } catch (const std::exception& err) {
    file.reset();
    quant::detail::unlink_corrupt_cache(cfg.tag, cache.path, err.what());
    return std::nullopt;
  }
}

int load_from_views(const QuantConfig& cfg, Model& model, detail::Load& l,
                    const std::shared_ptr<const Safetensors>& src_owner,
                    const std::filesystem::path& src_path, Heap& scratch, const W4A4LoadOptions& opts,
                    std::span<const quant::LinearSpec> specs, std::span<const LayerPayload> views,
                    std::size_t effective_budget_bytes, Clock::time_point t_load_start, std::string_view label,
                    std::string_view cache_key, std::size_t expected_branch_bytes, std::size_t branch_non_block_bytes) {
  StagingBufs stage;
  for (const LayerPayload& v : views) {
    stage.ws_bytes = std::max(stage.ws_bytes, v.scale.size());
    stage.ld_bytes = std::max(stage.ld_bytes, v.lora_down.size());
    if (!cfg.is_nvfp4()) stage.sm_bytes = std::max(stage.sm_bytes, v.smooth.size());
  }
  const std::size_t tmp_bytes = stage.total_bytes() + (cfg.is_nvfp4() ? 0 : (std::size_t(8) << 20));
  const std::string progress_label = "load:" + src_path.filename().string();
  std::vector<HostCopy> host_copies;
  std::vector<std::pair<std::size_t, std::size_t>> d2h_ranges;
  const int resident = detail::load_dit_blocks(
      model, l, scratch, effective_budget_bytes, tmp_bytes,
      [&](int i, int j) {
        const std::size_t idx = std::size_t(i) * 4 + j;
        return layer_weight_bytes(cfg, specs[idx], views[idx].rank, views[idx].group_size, !views[idx].smooth.empty());
      },
      [&](int) { stage.alloc(scratch); },
      [&](int i, int j, std::size_t idx) {
        const LayerPayload& v = views[idx];
        if (l.block_stage && j == 0) {
          host_copies.clear();
          d2h_ranges.clear();
          const std::size_t hdr_end = model.heap.used() - model.weights.block_offset[i];
          if (hdr_end > 0) d2h_ranges.push_back({0, hdr_end});
          l.block_host_copies = &host_copies;
          l.block_d2h_ranges = &d2h_ranges;
        }
        const std::size_t lbytes = layer_weight_bytes(cfg, specs[idx], v.rank, v.group_size, !v.smooth.empty());
        void* out_mem = l.alloc(lbytes);
        const ByteSource code_src = src_owner->slice(v.weight.data(), v.weight.size());
        const bool borrow_codes = l.block_stage && l.block_borrow && code_src.file != nullptr;
        std::byte* host_blk = (l.block_stage && !borrow_codes) ? model.heap.host_mut_at(model.weights.block_offset[i]) : nullptr;
        const std::uintptr_t stage_base = l.block_stage ? reinterpret_cast<std::uintptr_t>(l.block_stage) : 0;
        const linear::Weight out =
            upload_layer(l, src_owner.get(), cfg, specs[idx], v, stage, out_mem,
                         (l.block_stage && !borrow_codes) ? &host_copies : nullptr, host_blk, stage_base, borrow_codes);
        if (l.block_stage) {
          const std::size_t layer_intra = reinterpret_cast<std::uintptr_t>(out_mem) - stage_base;
          const std::size_t codes_intra = reinterpret_cast<std::uintptr_t>(out.codes) - stage_base;
          const std::size_t codes_end = codes_intra + v.weight.size();
          const std::size_t layer_end = layer_intra + lbytes;
          if (borrow_codes) {
            model.heap.borrow_range(model.weights.block_offset[i] + codes_intra, v.weight.size(),
                                    {src_owner, code_src.file}, code_src.offset_bytes);
          }
          if (codes_intra > layer_intra) d2h_ranges.push_back({layer_intra, codes_intra - layer_intra});
          if (layer_end > codes_end) d2h_ranges.push_back({codes_end, layer_end - codes_end});
        }
        return out;
      },
      [&](int i) {
        report_progress(opts.on_calibrate, cfg.tag, "loading", i + 1, block_count, t_load_start, progress_label, false);
      },
      false, false, expected_branch_bytes, branch_non_block_bytes);
  detail::drain_uploader(l);
  gpu::sync_setup(l.stream);
  const os::HostMemInfo mem = os::host_mem_info();
  const bool drop_page_cache =
      mem.total_bytes > 0 &&
      (mem.total_bytes < (std::size_t(48) << 30) ||
       mem.effective_available_bytes() < src_owner->total_bytes() + (std::size_t(16) << 30));
  if (drop_page_cache) {
    src_owner->advise_dontneed();
    os::trim_working_set(std::size_t(256) << 20);
  }
  const double secs = std::chrono::duration<double>(Clock::now() - t_load_start).count();
  const double gb = double(std::filesystem::file_size(src_path)) / 1e9;
  log_load_summary(cfg, label, src_path, cache_key, views, gb, secs, resident);
  return resident;
}

void validate_export_source(const std::filesystem::path& checkpoint, const Safetensors& file, quant::Format target) {
  const bool is_nvfp4 = target == quant::Format::nvfp4;
  if (is_nvfp4 ? has_w4a4_blocks(file) : has_nvfp4_blocks(file)) {
    throw std::runtime_error(checkpoint.string() +
                             (is_nvfp4 ? ": cannot export NVFP4 from a W4A4 checkpoint; pass an INT8 or BF16 checkpoint"
                                       : ": cannot export W4A4 from an NVFP4 checkpoint; pass an INT8 or BF16 checkpoint"));
  }
  if (is_nvfp4 ? is_self_contained_nvfp4(file) : is_self_contained_w4a4(file)) {
    throw std::runtime_error(checkpoint.string() + (is_nvfp4 ? ": checkpoint is already a self-contained NVFP4 model"
                                                             : ": checkpoint is already a self-contained W4A4 model"));
  }
  if (is_nvfp4 ? has_nvfp4_blocks(file) : has_w4a4_blocks(file)) {
    throw std::runtime_error(checkpoint.string() +
                             (is_nvfp4 ? ": cannot export from an NVFP4 sidecar; pass the base INT8/BF16 checkpoint"
                                       : ": cannot export from a W4A4 sidecar; pass the base INT8/BF16 checkpoint"));
  }
}

constexpr std::array<std::string_view, 4> k_f1_head_rel = {
    "final_layer.adaln_proj.linear.weight", "final_layer.adaln_proj.linear.bias", "final_layer.audio_out.weight",
    "final_layer.audio_out.bias"};

struct F1RefBake {
  bool enabled = false;
  std::filesystem::path src_path;
  std::optional<Safetensors> donor;
  std::optional<Safetensors> no_overlay;
  lora::Stack no_stack;
  Heap heap;
  std::optional<detail::Load> load;
  std::vector<detail::ResolvedTensor> head;
  std::vector<std::size_t> linear_idx;

  void open(const std::filesystem::path& checkpoint, const Safetensors& file, const std::filesystem::path& donor_path,
            const std::vector<lora::Linear>& linears, cudaStream_t stream, std::vector<TensorSpec>& specs) {
    enabled = true;
    src_path = donor_path.empty() ? checkpoint : donor_path;
    if (!donor_path.empty()) donor.emplace(donor_path);
    const Safetensors& src = donor ? *donor : file;
    load.emplace(detail::make_load(src_path, src, no_stack, heap, stream, {}, no_overlay));
    const std::string prefix = std::string(detail::root) + std::string(k_baked_f1_prefix);
    for (std::string_view rel : k_f1_head_rel) {
      detail::ResolvedTensor res = detail::resolve_tensor(*load, rel);
      if (!res.file->has(res.name)) {
        if (rel.ends_with("audio_out.bias")) continue;
        throw std::runtime_error(src_path.string() + ": missing '" + res.name + "' needed to bake the pi-H3 F1 audio reference");
      }
      const TensorView& v = res.file->at(res.name);
      specs.push_back({prefix + std::string(rel), dtype_name(v.dtype), v.shape, v.bytes});
      head.push_back(std::move(res));
    }
    for (int k = 0; k < F1AudioWeights::k_block_count; ++k)
      for (int j = 2; j < 4; ++j) {
        const std::size_t idx = std::size_t(F1AudioWeights::k_first_block + k) * 4 + j;
        const lora::Linear& lin = linears[idx];
        specs.push_back({prefix + detail::strip_diffusion_prefix(lin.key) + ".weight", "BF16", {lin.rows, lin.cols},
                         std::uint64_t(lin.rows) * lin.cols * sizeof(bf16)});
        linear_idx.push_back(idx);
      }
  }

  std::size_t max_bf16_bytes(const std::vector<lora::Linear>& linears) const {
    std::size_t m = 0;
    for (std::size_t idx : linear_idx) m = std::max(m, std::size_t(linears[idx].rows) * linears[idx].cols * sizeof(bf16));
    return m;
  }

  void write(const detail::Load& main, const std::vector<lora::Linear>& linears, void* d_out,
             SafetensorsStreamWriter& writer) {
    load->values = main.values;
    load->stage = main.stage;
    for (const detail::ResolvedTensor& res : head) {
      const TensorView& v = res.file->at(res.name);
      writer.write_host(v.data, v.bytes);
    }
    std::vector<bf16> conv;
    for (std::size_t idx : linear_idx) {
      const detail::Bf16Materialized m = detail::materialize_bf16_linear(*load, linears[idx], d_out, nullptr, conv);
      if (m.kind == detail::Bf16Source::raw_host) writer.write_host(m.raw.ptr(), m.raw.bytes);
      else if (m.kind == detail::Bf16Source::host_buf) writer.write_host(conv.data(), m.bytes);
      else writer.write_dev(m.dev_codes, m.bytes, load->stream);
    }
  }
};

struct RowsBaseBake {
  bool enabled = false;
  std::optional<Safetensors> no_overlay;
  lora::Stack no_stack;
  Heap heap;
  std::optional<detail::Load> load;
  std::vector<detail::ResolvedTensor> verbatim;
  std::vector<std::size_t> linear_idx;

  void open(const std::filesystem::path& checkpoint, const Safetensors& file, const std::vector<lora::Linear>& linears,
            cudaStream_t stream, std::vector<TensorSpec>& specs) {
    enabled = true;
    load.emplace(detail::make_load(checkpoint, file, no_stack, heap, stream, {}, no_overlay));
    const std::string prefix = std::string(detail::root) + std::string(k_baked_rows_prefix);
    std::vector<std::string> rels = {"final_layer.norm.weight"};
    for (int blk = 0; blk < block_count; ++blk) {
      const std::string at = "blocks." + std::to_string(blk) + ".adaln_proj.linear.";
      rels.push_back(at + "weight");
      rels.push_back(at + "bias");
    }
    for (const std::string& rel : rels) {
      detail::ResolvedTensor res = detail::resolve_tensor(*load, rel);
      if (!res.file->has(res.name))
        throw std::runtime_error(checkpoint.string() + ": missing '" + res.name + "' needed to bake the rows-mode base pieces");
      const TensorView& v = res.file->at(res.name);
      specs.push_back({prefix + rel, dtype_name(v.dtype), v.shape, v.bytes});
      verbatim.push_back(std::move(res));
    }
    for (int k = 0; k < F1AudioWeights::k_block_count; ++k) {
      const std::size_t idx = std::size_t(F1AudioWeights::k_first_block + k) * 4 + 1;
      const lora::Linear& lin = linears[idx];
      specs.push_back({prefix + detail::strip_diffusion_prefix(lin.key) + ".weight", "BF16", {lin.rows, lin.cols},
                       std::uint64_t(lin.rows) * lin.cols * sizeof(bf16)});
      linear_idx.push_back(idx);
    }
  }

  std::size_t max_bf16_bytes(const std::vector<lora::Linear>& linears) const {
    std::size_t m = 0;
    for (std::size_t idx : linear_idx) m = std::max(m, std::size_t(linears[idx].rows) * linears[idx].cols * sizeof(bf16));
    return m;
  }

  void write(const detail::Load& main, const std::vector<lora::Linear>& linears, void* d_out,
             SafetensorsStreamWriter& writer) {
    load->values = main.values;
    load->stage = main.stage;
    for (const detail::ResolvedTensor& res : verbatim) {
      const TensorView& v = res.file->at(res.name);
      writer.write_host(v.data, v.bytes);
    }
    std::vector<bf16> conv;
    for (std::size_t idx : linear_idx) {
      const detail::Bf16Materialized m = detail::materialize_bf16_linear(*load, linears[idx], d_out, nullptr, conv);
      if (m.kind == detail::Bf16Source::raw_host) writer.write_host(m.raw.ptr(), m.raw.bytes);
      else if (m.kind == detail::Bf16Source::host_buf) writer.write_host(conv.data(), m.bytes);
      else writer.write_dev(m.dev_codes, m.bytes, load->stream);
    }
  }
};

void export_self_contained(quant::Format format, const std::filesystem::path& checkpoint, const lora::Stack& stack,
                           const std::filesystem::path& out_path, cudaStream_t stream, const W4A4LoadOptions& opts) {
  const auto t0 = Clock::now();
  const Safetensors file(checkpoint);
  validate_export_source(checkpoint, file, format);

  std::optional<Safetensors> overlay_owner;
  Heap dummy_heap;
  detail::Load l = detail::make_load(checkpoint, file, stack, dummy_heap, stream, opts.adapter_overlay, overlay_owner);
  const std::vector<lora::Linear> linears = model::linears();
  detail::ExportPrefix prefix = detail::prepare_export_prefix(l, linears, true);
  const bool has_audio = detail::has_tensor(l, "audio_patch_proj.weight");
  const PddConfig pdd = detail::detect_pdd_config(file, l);
  const auto basis_src = resolve_folded_basis(file, checkpoint, stack, pdd.steps, has_audio);
  basis::ExportData basis_export;
  if (basis_src) {
    const auto streams = basis_streams(has_audio);
    basis::validate_streams(*basis_src->file, basis_src->path, streams, basis_src->strength);
    const auto active = std::span<const basis::StreamSpec>(streams).subspan(0, has_audio ? 2 : 1);
    basis_export = basis::prepare_export(*basis_src->file, basis_src->path, active, basis_src->strength, detail::root);
    prefix.specs.insert(prefix.specs.end(), basis_export.specs.begin(), basis_export.specs.end());
  }
  const auto model_roots = parse::model_search_roots(opts.explicit_models_dir);
  const std::filesystem::path act_scales_path = quant::resolve_act_scales(
      opts.act_scales, checkpoint, h3_act_scales_spec(detail::is_image_checkpoint(file, l)), nullptr, model_roots);

  QuantConfig cfg = QuantConfig::make(format, opts);
  const auto specs = build_block_specs(linears, cfg);
  const bool bake_dwd = !opts.bake_dwd_adapter.empty();
  F1RefBake f1;
  if (bake_dwd && has_audio) f1.open(checkpoint, file, opts.f1_audio_donor, linears, stream, prefix.specs);
  else if (bake_dwd)
    log("nvfp4", "baked DWD: the checkpoint has no audio stream, so no pi-H3 F1 audio reference is baked");
  RowsBaseBake rows;
  if (opts.bake_dwd_rows && !(bake_dwd && f1.enabled))
    throw std::runtime_error(checkpoint.string() + ": a rows bake needs the base checkpoint to have an audio stream (the F1 reference supplies the base blocks 46-49 MLP)");
  if (opts.bake_dwd_rows) rows.open(checkpoint, file, linears, stream, prefix.specs);
  append_layer_specs(cfg, specs, prefix.specs);
  const std::string schema_tag = cfg.is_nvfp4() ? cfg.nvfp4_schema_tag(opts.hessians_dir.filename().string()) : std::string{};
  auto meta = build_metadata(cfg, true, act_scales_path, schema_tag);
  if (bake_dwd) {
    meta.emplace_back(std::string(k_baked_dwd_key), encode_baked_dwd(describe_adapter(opts.bake_dwd_adapter)));
    meta.emplace_back("tela.baked_dwd_base", checkpoint.filename().string());
    if (f1.enabled) meta.emplace_back(std::string(k_baked_f1_key), "true");
    if (rows.enabled) meta.emplace_back(std::string(k_baked_rows_key), "1");
  }
  if (const auto it = file.metadata().find("config"); it != file.metadata().end())
    meta.emplace_back("config", it->second);
  meta.insert(meta.end(), basis_export.metadata.begin(), basis_export.metadata.end());
  SafetensorsStreamWriter writer(out_path, prefix.specs, meta);

  CalibSession session(cfg, quant::layer_bounds(specs), opts.hessians_dir, act_scales_path, false);
  std::size_t max_out_bytes = std::max(prefix.max_ref_bf16_bytes, f1.enabled ? f1.max_bf16_bytes(linears) : std::size_t(0));
  if (rows.enabled) max_out_bytes = std::max(max_out_bytes, rows.max_bf16_bytes(linears));
  if (!cfg.use_hess) {
    for (const quant::LinearSpec& sp : specs)
      max_out_bytes = std::max(max_out_bytes, layer_weight_bytes(cfg, sp, sp.rank, cfg.group_size, true));
  }
  Heap scratch;
  session.bind_scratch(l, scratch, prefix.max_value_bytes, prefix.max_stage_bytes, prefix.max_factor_bytes);
  void* d_out = max_out_bytes > 0 ? scratch.alloc(max_out_bytes, 256) : nullptr;
  detail::write_export_prefix(l, linears, prefix, d_out, writer);
  for (const std::vector<std::byte>& payload : basis_export.payloads)
    writer.write_host(payload.data(), payload.size());
  if (f1.enabled) f1.write(l, linears, d_out, writer);
  if (rows.enabled) rows.write(l, linears, d_out, writer);

  const std::string label = out_path.filename().string();
  const std::string_view verb = (!cfg.is_nvfp4() && cfg.use_hess) ? "exporting Full-Hessian" : "exporting";
  for (int i = 0; i < block_count; ++i) {
    for (int j = 0; j < 4; ++j) {
      const std::size_t idx = std::size_t(i) * 4 + j;
      (void)session.run_layer(l, linears[idx], specs[idx], static_cast<int>(idx), d_out, writer);
    }
    report_progress(opts.on_calibrate, cfg.tag, verb, i + 1, block_count, t0, label, true);
  }

  gpu::sync_setup(stream);
  writer.finish();
  const double secs = std::chrono::duration<double>(Clock::now() - t0).count();
  const double gb = double(std::filesystem::file_size(out_path)) / 1e9;
  log_export_summary(cfg, out_path, act_scales_path, stack, gb, secs);
}

std::vector<std::string> verbatim_non_block_rel_names() {
  std::vector<std::string> names = {
      "adaln_t_table",
      "rope.inv_freq",
      "video_patch_proj.weight",
      "video_patch_proj.bias",
      "audio_patch_proj.weight",
      "audio_patch_proj.bias",
      "final_layer.norm.weight",
      "final_layer.adaln_proj.linear.weight",
      "final_layer.adaln_proj.linear.bias",
      "final_layer.video_out.weight",
      "final_layer.video_out.bias",
      "final_layer.audio_out.weight",
      "final_layer.audio_out.bias",
      "token_refiner.final_norm.weight",
      "condition_proj.bias",
  };
  for (int i = 0; i < refiner_block_count; ++i) {
    const std::string at = "token_refiner.blocks." + std::to_string(i) + ".";
    for (const char* s : {"norm1.weight", "norm2.weight", "attn.q_norm.weight", "attn.k_norm.weight"})
      names.push_back(at + s);
  }
  for (int i = 0; i < block_count; ++i) {
    const std::string at = "blocks." + std::to_string(i) + ".";
    for (const char* s : {"norm1.weight", "norm2.weight", "attn.q_norm.weight", "attn.k_norm.weight",
                          "adaln_proj.linear.weight", "adaln_proj.linear.bias"})
      names.push_back(at + s);
  }
  return names;
}

}

bool has_w4a4_blocks(const Safetensors& file) {
  return quant::has_quant_blocks(file, quant::Format::w4a4, k_h3_probe_layer, k_h3_roots);
}

bool is_self_contained_w4a4(const Safetensors& file) {
  return has_w4a4_blocks(file) && detail::has_non_block_tensors(file);
}

bool has_nvfp4_blocks(const Safetensors& file) {
  return quant::has_quant_blocks(file, quant::Format::nvfp4, k_h3_probe_layer, k_h3_roots);
}

bool is_self_contained_nvfp4(const Safetensors& file) {
  return has_nvfp4_blocks(file) && detail::has_non_block_tensors(file);
}

void export_self_contained_w4a4(const std::filesystem::path& checkpoint, const lora::Stack& stack,
                                const std::filesystem::path& out_path, cudaStream_t stream,
                                const W4A4LoadOptions& w4a4) {
  export_self_contained(quant::Format::w4a4, checkpoint, stack, out_path, stream, w4a4);
}

void export_self_contained_nvfp4(const std::filesystem::path& checkpoint, const lora::Stack& stack,
                                 const std::filesystem::path& out_path, cudaStream_t stream,
                                 const W4A4LoadOptions& opts) {
  export_self_contained(quant::Format::nvfp4, checkpoint, stack, out_path, stream, opts);
}

namespace detail {

HessianSource HessianSource::open(const std::filesystem::path& dir) {
  namespace fs = std::filesystem;
  HessianSource src;
  std::error_code ec;
  if (fs::is_regular_file(dir / "manifest.json", ec) && !ec) {
    src.video_dir = dir;
  } else if (fs::is_regular_file(dir / "video/manifest.json", ec) && !ec) {
    src.video_dir = dir / "video";
    if (fs::is_regular_file(dir / "audio/manifest.json", ec) && !ec) src.audio_dir = dir / "audio";
  } else {
    throw std::runtime_error("hessians: missing manifest.json in " + dir.string() +
                             " (expected block_00.bin..block_49.bin + manifest.json, or video/manifest.json)");
  }
  for (const auto& e : hessian::read_manifest(src.video_dir))
    src.video_entries.emplace(strip_diffusion_prefix(e.name), e);
  if (!src.audio_dir.empty()) {
    for (const auto& e : hessian::read_manifest(src.audio_dir))
      src.audio_entries.emplace(strip_diffusion_prefix(e.name), e);
  }
  return src;
}

std::vector<float> HessianSource::load_tri(std::string_view layer_prefix, int expected_dim) const {
  const std::string key(layer_prefix);
  const auto vit = video_entries.find(key);
  if (vit == video_entries.end())
    throw std::runtime_error("hessians: missing layer '" + key + "' in " + video_dir.string());
  if (vit->second.dim != expected_dim) {
    throw std::runtime_error("hessians: dim mismatch for '" + key + "' (got " + std::to_string(vit->second.dim) +
                             ", expected " + std::to_string(expected_dim) + ")");
  }
  std::vector<float> v_tri = hessian::load_upper_tri(video_dir, vit->second);
  if (const auto ait = audio_entries.find(key); ait != audio_entries.end() && ait->second.dim == expected_dim) {
    constexpr float k_av_hessian_lambda = 0.15f;
    const std::vector<float> a_tri = hessian::load_upper_tri(audio_dir, ait->second);
    std::vector<float> blended;
    hessian::blend_audio_video_hessian(v_tri, a_tri, expected_dim, k_av_hessian_lambda, blended, true);
    return blended;
  }
  return v_tri;
}

ExportPrefix prepare_export_prefix(const Load& l, const std::vector<lora::Linear>& linears, bool inspect_blocks) {
  ExportPrefix out;
  const std::size_t block_linear_count = std::size_t(block_count) * 4;
  for (std::size_t i = 0; i < linears.size(); ++i) {
    if (!inspect_blocks && i < block_linear_count) continue;
    const lora::Linear& lin = linears[i];
    const linear::Format stored = check_linear(l, lin);
    const std::size_t vbytes = std::size_t(lin.rows) * lin.cols * sizeof(float);
    const std::size_t sbytes = linear::weight_bytes(stored, lin.rows, lin.cols);
    const std::size_t fbytes = lora::factor_bytes(l.stack, lora::Apply::fold, lin.key);
    if (i < block_linear_count || fbytes > 0 || stored != linear::Format::bf16) {
      out.max_value_bytes = std::max(out.max_value_bytes, vbytes);
      out.max_stage_bytes = std::max(out.max_stage_bytes, sbytes);
      out.max_factor_bytes = std::max(out.max_factor_bytes, fbytes);
      if (i >= block_linear_count)
        out.max_ref_bf16_bytes = std::max(out.max_ref_bf16_bytes, std::size_t(lin.rows) * lin.cols * sizeof(bf16));
    }
  }

  const std::vector<std::string> verbatim_rel = verbatim_non_block_rel_names();
  out.verbatim.reserve(verbatim_rel.size());
  out.specs.reserve(verbatim_rel.size() + (linears.size() - block_linear_count));
  for (const std::string& rel : verbatim_rel) {
    ResolvedTensor res = resolve_tensor(l, rel);
    if (!res.file->has(res.name) &&
        (rel.starts_with("audio_patch_proj.") || rel.starts_with("final_layer.audio_out.")))
      continue;
    const TensorView& v = res.file->at(res.name);
    out.specs.push_back({std::string(root) + rel, dtype_name(v.dtype), v.shape, v.bytes});
    out.verbatim.push_back(std::move(res));
  }
  for (std::size_t i = block_linear_count; i < linears.size(); ++i) {
    const lora::Linear& lin = linears[i];
    out.specs.push_back({"model." + lin.key + ".weight", "BF16", {lin.rows, lin.cols},
                         std::uint64_t(lin.rows) * lin.cols * sizeof(bf16)});
  }
  return out;
}

void write_export_prefix(Load& l, const std::vector<lora::Linear>& linears, const ExportPrefix& prefix, void* d_ref_out,
                         SafetensorsStreamWriter& writer) {
  for (const ResolvedTensor& res : prefix.verbatim) {
    const TensorView& v = res.file->at(res.name);
    writer.write_host(v.data, v.bytes);
  }
  const std::size_t block_linear_count = std::size_t(block_count) * 4;
  std::vector<bf16> conv;
  for (std::size_t i = block_linear_count; i < linears.size(); ++i) {
    const Bf16Materialized m = materialize_bf16_linear(l, linears[i], d_ref_out, nullptr, conv);
    if (m.kind == Bf16Source::raw_host) writer.write_host(m.raw.ptr(), m.raw.bytes);
    else if (m.kind == Bf16Source::host_buf) writer.write_host(conv.data(), m.bytes);
    else writer.write_dev(m.dev_codes, m.bytes, l.stream);
  }
}

int load_quantized_blocks(quant::Format format, Model& model, Load& l, Heap& scratch,
                          const std::filesystem::path& checkpoint, bool self_contained, const W4A4LoadOptions& opts,
                          const std::vector<lora::Linear>& linears, std::size_t effective_budget_bytes,
                          std::size_t blk_value_bytes, std::size_t blk_stage_bytes, std::size_t blk_factor_bytes,
                          Clock::time_point t_load_start,
                          std::size_t expected_branch_bytes, std::size_t branch_non_block_bytes) {
  QuantConfig cfg = QuantConfig::make(format, opts);
  const auto specs = build_block_specs(linears, cfg);
  if (self_contained) {
    const auto views = inspect_layers(cfg, l.file, checkpoint, specs);
    return load_from_views(cfg, model, l, l.checkpoint_owner, checkpoint, scratch, opts, specs, views, effective_budget_bytes, t_load_start,
                           cfg.is_nvfp4() ? "loaded" : "self-contained", {}, expected_branch_bytes, branch_non_block_bytes);
  }

  const auto t_cal = Clock::now();
  const bool is_image_model = !model.weights.has_audio && model.weights.head.pdd_steps > 1;
  const auto model_roots = parse::model_search_roots(opts.explicit_models_dir);
  const std::filesystem::path act_scales_path =
      quant::resolve_act_scales(opts.act_scales, checkpoint, h3_act_scales_spec(is_image_model), nullptr, model_roots);
  const CachePlan cache = resolve_cache_plan(cfg, checkpoint, l.stack, act_scales_path, opts);
  quant::sweep_stale_temps(cache.path.parent_path(), cfg.tag);

  if (auto hit = try_open_cache(cfg, cache, specs); hit) {
    return load_from_views(cfg, model, l, hit->file, cache.path, scratch, opts, specs, hit->views, effective_budget_bytes,
                           t_load_start, "cache hit", cache.key, expected_branch_bytes, branch_non_block_bytes);
  }

  CalibSession session(cfg, quant::layer_bounds(specs), opts.hessians_dir, act_scales_path, true);
  std::vector<TensorSpec> file_specs;
  append_layer_specs(cfg, specs, file_specs);
  SafetensorsStreamWriter writer(cache.path, file_specs, build_metadata(cfg, false, act_scales_path, cache.schema_tag));

  const std::size_t fold_gemm_bytes = blk_factor_bytes > 0 ? k_fold_gemm_scratch_bytes : 0;
  const int resident = detail::load_dit_blocks(
      model, l, scratch, effective_budget_bytes,
      session.scratch_bytes(blk_value_bytes + blk_stage_bytes + blk_factor_bytes + fold_gemm_bytes),
      [&](int i, int j) {
        const quant::LinearSpec& sp = specs[std::size_t(i) * 4 + j];
        return layer_weight_bytes(cfg, sp, sp.rank, cfg.group_size, true);
      },
      [&](int r) {
        if (!opts.on_calibrate) log_cache_miss(cfg, cache.key, r);
        session.bind_scratch(l, scratch, blk_value_bytes, blk_stage_bytes, blk_factor_bytes);
      },
      [&](int, int, std::size_t idx) {
        const quant::LinearSpec& sp = specs[idx];
        void* out_mem = l.alloc(layer_weight_bytes(cfg, sp, sp.rank, cfg.group_size, true));
        return session.run_layer(l, linears[idx], sp, static_cast<int>(idx), out_mem, writer);
      },
      [&](int i) {
        report_progress(opts.on_calibrate, cfg.tag, "calibrating", i + 1, block_count, t_cal, cache.key, true);
      },
      false, false, expected_branch_bytes, branch_non_block_bytes);

  writer.finish();
  detail::drain_uploader(l);
  gpu::sync_setup(l.stream);
  const double secs = std::chrono::duration<double>(Clock::now() - t_cal).count();
  const double gb = double(std::filesystem::file_size(cache.path)) / 1e9;
  log(cfg.tag, std::format("calibrated & cached (key={} · {:.2f} GB · {:.2f} s · {})", cache.key, gb, secs,
                           cache.path.string()));
  return resident;
}

}

}
