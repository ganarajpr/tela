#include "models/h3/dit_graph.h"
#include "models/h3/baked_dwd.h"
#include "models/h3/dit_weights_internal.h"
#include "models/h3/dit_sampler_internal.h"
#include "models/h3/lora_policy.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/log.h"
#include "core/os.h"
#include "core/math.h"
#include "core/pinned_uploader.h"
#include "core/safetensors.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace h3::model {
namespace detail {
namespace {

using linear::Format;

constexpr std::string_view k_quant_text = R"({"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256})";
constexpr std::int64_t k_adaln_rows = 6 * modalities * hidden;

void upload_linear_stored(const Load& l, const lora::Linear& linear, Format stored, linear::Weight& dst) {
  const std::string rel = strip_diffusion_prefix(linear.key);
  const ResolvedTensor res = resolve_tensor(l, rel + ".weight");
  const TensorView& codes = res.file->at(res.name);
  auto upload_raw = [&](void* to, const TensorView& view) {
    if (!res.swap_row_halves) {
      upload(l, to, res.file->slice(view));
      return;
    }
    if (linear.rows <= 0 || view.bytes % std::size_t(linear.rows) != 0)
      throw std::runtime_error("swap_row_halves: byte size not divisible by rows for " + res.name);
    std::vector<std::byte> swapped(view.bytes);
    std::memcpy(swapped.data(), view.data, view.bytes);
    swap_row_halves(swapped.data(), linear.rows, view.bytes / std::size_t(linear.rows));
    upload(l, to, swapped.data(), swapped.size());
  };
  if (stored == Format::bf16 && codes.dtype != Dtype::bf16) {
    const std::size_t count = std::size_t(linear.rows) * linear.cols;
    std::vector<__nv_bfloat16> converted(count);
    read_into(*res.file, res.name, converted.data(), count);
    if (res.swap_row_halves) swap_row_halves(converted.data(), linear.rows, std::size_t(linear.cols));
    upload(l, dst.codes, converted.data(), count * sizeof(__nv_bfloat16));
  } else if (!res.swap_row_halves && dst.scale && !l.block_host_direct && !l.block_dev_copies && l.uploader) {
    const TensorView& sc = res.file->at(res.name + "_scale");
    const DevCopy pair[2] = {{dst.codes, res.file->slice(codes)}, {dst.scale, res.file->slice(sc)}};
    l.uploader->upload_batch(pair, l.stream);
    return;
  } else {
    upload_raw(dst.codes, codes);
  }
  if (dst.scale) upload_raw(dst.scale, res.file->at(res.name + "_scale"));
}

}

linear::Weight load_linear(const Load& l, const lora::Linear& linear, Format target) {
  const Format stored = check_linear(l, linear);
  const bool is_patched = lora::factor_bytes(l.stack, lora::Apply::fold, linear.key) > 0;
  const bool is_copy = !is_patched && stored == target;
  if (l.block_host_direct && l.block_borrow && is_copy && (target == Format::bf16 || target == Format::int8) &&
      l.checkpoint_owner) {
    const ResolvedTensor res = resolve_tensor(l, strip_diffusion_prefix(linear.key) + ".weight", false);
    const TensorView& codes = res.file->at(res.name);
    if (res.file == l.checkpoint_owner.get() && !res.swap_row_halves) {
      if (target == Format::bf16 && codes.dtype == Dtype::bf16) {
        const ByteSource src = res.file->slice(codes);
        if (src.file) {
          void* va = l.alloc(codes.bytes, 256, {l.checkpoint_owner, src.file}, src.offset_bytes);
          return wrap_weight(va, target, linear.rows, linear.cols);
        }
      } else if (target == Format::int8 && codes.dtype == Dtype::i8) {
        const TensorView& sc = res.file->at(res.name + "_scale");
        const ByteSource c_src = res.file->slice(codes);
        const ByteSource s_src = res.file->slice(sc);
        if (c_src.file && s_src.file && sc.dtype == Dtype::f32) {
          void* c_va = l.alloc(codes.bytes, 256, {l.checkpoint_owner, c_src.file}, c_src.offset_bytes);
          void* s_va = l.alloc(sc.bytes, 256, {l.checkpoint_owner, s_src.file}, s_src.offset_bytes);
          return {.codes = c_va, .scale = static_cast<float*>(s_va), .rows = linear.rows, .cols = linear.cols};
        }
      }
    }
  }
  linear::Weight in = wrap_weight(is_copy ? l.alloc(linear::weight_bytes(stored, linear.rows, linear.cols)) : l.stage,
                                  stored, linear.rows, linear.cols);
  upload_linear_stored(l, linear, stored, in);
  if (is_copy) return in;
  linear::dequantize_weight(stored, in, l.values, l.stream);
  const std::vector<lora::Factors> factors =
      lora::read_factors(l.stack, lora::Apply::fold, linear.key, l.factors, l.stream, l.uploader);
  lora::fold(l.values, linear.rows, linear.cols, factors, l.stream, l.fold_scratch, l.fold_scratch_bytes);
  const linear::Weight out = wrap_weight(l.alloc(linear::weight_bytes(target, linear.rows, linear.cols)), target, linear.rows, linear.cols);
  linear::quantize_weight(target, l.values, is_patched ? std::optional<std::uint64_t>(lora::seed_of(linear.key)) : std::nullopt,
                          out, l.stream);
  return out;
}

namespace {

void load_refiner_pinned(Model& model, const Load& l, const std::vector<lora::Linear>& linears,
                         std::size_t& refiner_idx, void* out_stage) {
  using bf16 = __nv_bfloat16;
  Bump measure = Bump::measure();
  std::size_t idx = refiner_idx;
  for (int i = 0; i < refiner_block_count; ++i) {
    measure.alloc<bf16>(hidden);
    measure.alloc<bf16>(hidden);
    measure.alloc<bf16>(head_dim);
    measure.alloc<bf16>(head_dim);
    for (int j = 0; j < 4; ++j, ++idx)
      measure.alloc<std::byte>(linear::weight_bytes(Format::bf16, linears[idx].rows, linears[idx].cols));
  }
  measure.alloc<std::byte>(linear::weight_bytes(Format::bf16, linears[idx].rows, linears[idx].cols));
  model.refiner_pinned = Pinned::unpinned(measure.bytes());
  Bump host = Bump::over(model.refiner_pinned->data(), model.refiner_pinned->size());
  auto alloc_host = [&](std::size_t b) { return host.alloc<std::byte>(b); };
  std::vector<HostCopy> host_batch;
  auto copy_tensor_to_host = [&](const std::string& name, std::initializer_list<std::int64_t> shape) -> const bf16* {
    const ResolvedTensor res = resolve_tensor(l, name);
    std::size_t count = 1;
    for (std::int64_t d : shape) count *= static_cast<std::size_t>(d);
    auto* dst = reinterpret_cast<bf16*>(alloc_host(count * sizeof(bf16)));
    queue_or_convert(*res.file, res.name, shape, dst, host_batch);
    return dst;
  };

  std::vector<bf16> host_tmp;
  auto load_host_linear = [&](linear::Weight& dst_w) {
    const lora::Linear& lin = linears[refiner_idx++];
    std::byte* dst = alloc_host(linear::weight_bytes(Format::bf16, lin.rows, lin.cols));
    const Bf16Materialized m = materialize_bf16_linear(l, lin, out_stage, reinterpret_cast<bf16*>(dst), host_tmp);
    if (m.kind == Bf16Source::raw_host) {
      host_batch.push_back({dst, m.raw});
    } else if (m.kind == Bf16Source::dev_stage) {
      if (l.uploader) {
        l.uploader->download(dst, m.dev_codes, m.bytes, l.stream);
      } else {
        CUDA_CHECK(cudaMemcpyAsync(dst, m.dev_codes, m.bytes, cudaMemcpyDeviceToHost, l.stream));
        gpu::sync_download(l.stream);
      }
    }
    dst_w = wrap_weight(dst, Format::bf16, lin.rows, lin.cols);
  };
  for (int i = 0; i < refiner_block_count; ++i) {
    const std::string at = "token_refiner.blocks." + std::to_string(i) + ".";
    RefinerBlock& block = model.weights.refiner[i];
    block.norm1 = copy_tensor_to_host(at + "norm1.weight", {hidden});
    block.norm2 = copy_tensor_to_host(at + "norm2.weight", {hidden});
    block.q_norm = copy_tensor_to_host(at + "attn.q_norm.weight", {head_dim});
    block.k_norm = copy_tensor_to_host(at + "attn.k_norm.weight", {head_dim});
    for (linear::Weight* weight : {&block.qkv, &block.out, &block.fc1, &block.fc2}) load_host_linear(*weight);
  }
  load_host_linear(model.weights.condition);
  if (!host_batch.empty()) read_host_batch(l, host_batch);
}

}

std::string_view detect_root(const Safetensors& file) {
  return file.has("adaln_t_table") ? std::string_view("") : detail::root;
}

std::string_view detect_overlay_root(const Safetensors& file) {
  for (const std::string& name : file.names()) {
    if (name.starts_with(detail::root)) return detail::root;
    if (name.starts_with("diffusion_model.")) return "diffusion_model.";
    if (name.starts_with("transformer.")) return "transformer.";
  }
  return "";
}

std::optional<OverlayMatch> resolve_overlay_name(const Safetensors& overlay, std::string_view overlay_root,
                                                 std::string_view rel_name) {
  auto check = [&](std::string_view candidate, bool swap) -> std::optional<OverlayMatch> {
    std::string full;
    full.reserve(overlay_root.size() + candidate.size());
    full.append(overlay_root).append(candidate);
    if (overlay.has(full)) return OverlayMatch{std::move(full), swap};
    return std::nullopt;
  };
  if (auto hit = check(rel_name, false)) return hit;

  constexpr std::pair<std::string_view, std::string_view> k_basic_aliases[] = {
      {"video_patch_proj.weight", "proj_in.weight"},
      {"video_patch_proj.bias", "proj_in.bias"},
      {"audio_patch_proj.weight", "audio_proj_in.weight"},
      {"audio_patch_proj.bias", "audio_proj_in.bias"},
      {"condition_proj.weight", "context_embedder.weight"},
      {"condition_proj.bias", "context_embedder.bias"},
      {"adaln_t_table", "time_embedder.table"},
      {"final_layer.norm.weight", "norm_out.norm.weight"},
      {"final_layer.adaln_proj.linear.weight", "norm_out.linear.weight"},
      {"final_layer.adaln_proj.linear.bias", "norm_out.linear.bias"},
      {"final_layer.adaln_proj.linear.bias", "norm_out.folded_bias"},
      {"final_layer.video_out.weight", "proj_out.weight"},
      {"final_layer.video_out.bias", "proj_out.bias"},
      {"final_layer.audio_out.weight", "audio_proj_out.weight"},
      {"final_layer.audio_out.bias", "audio_proj_out.bias"},
  };
  for (const auto& [canonical, alias] : k_basic_aliases) {
    if (rel_name == canonical) {
      if (auto hit = check(alias, false)) return hit;
    }
  }

  std::string_view diff_prefix;
  std::string_view rest;
  if (rel_name.starts_with("blocks.")) {
    diff_prefix = "transformer_blocks.";
    rest = rel_name.substr(std::string_view("blocks.").size());
  } else if (rel_name.starts_with("token_refiner.blocks.")) {
    diff_prefix = "token_refiner.refiner_blocks.";
    rest = rel_name.substr(std::string_view("token_refiner.blocks.").size());
  } else {
    return std::nullopt;
  }

  const std::size_t dot = rest.find('.');
  if (dot == std::string_view::npos) return std::nullopt;
  const std::string_view idx = rest.substr(0, dot);
  const std::string_view tail = rest.substr(dot);

  auto try_block = [&](std::string_view mapped_tail, bool swap) -> std::optional<OverlayMatch> {
    std::string alias;
    alias.reserve(diff_prefix.size() + idx.size() + mapped_tail.size());
    alias.append(diff_prefix).append(idx).append(mapped_tail);
    return check(alias, swap);
  };

  struct TailAlias { std::string_view canonical, alias; bool swap; };
  constexpr TailAlias k_block_tails[] = {
      {".norm1.weight", ".norm1.weight", false},
      {".norm2.weight", ".norm2.weight", false},
      {".adaln_proj.linear.weight", ".adaln_proj.linear.weight", false},
      {".adaln_proj.linear.bias", ".adaln_proj.linear.bias", false},
      {".adaln_proj.linear.bias", ".adaln_proj.folded_bias", false},
      {".attn.q_norm.weight", ".attn.norm_q.weight", false},
      {".attn.k_norm.weight", ".attn.norm_k.weight", false},
      {".attn.qkv_proj.weight", ".attn.to_qkv.weight", false},
      {".attn.out_proj.weight", ".attn.to_out.0.weight", false},
      {".mlp.fc1.weight", ".ff.net.0.proj.weight", true},
      {".mlp.fc2.weight", ".ff.net.2.weight", false},
  };
  for (const TailAlias& t : k_block_tails)
    if (tail == t.canonical)
      if (auto hit = try_block(t.alias, t.swap)) return hit;
  return std::nullopt;
}

std::string strip_diffusion_prefix(std::string_view key) {
  constexpr std::string_view pfx = "diffusion_model.";
  return std::string(key.starts_with(pfx) ? key.substr(pfx.size()) : key);
}

Load make_load(const std::filesystem::path& checkpoint, const Safetensors& file, const lora::Stack& stack,
               Heap& heap, cudaStream_t stream, const std::filesystem::path& adapter_overlay,
               std::optional<Safetensors>& overlay_owner, ::h3::PinnedUploader* uploader) {
  if (!adapter_overlay.empty()) overlay_owner.emplace(adapter_overlay);
  Load l{
      .path = checkpoint,
      .file = file,
      .stack = stack,
      .heap = heap,
      .stream = stream,
      .uploader = uploader,
      .root = detect_root(file),
      .overlay_path = overlay_owner ? &adapter_overlay : nullptr,
      .overlay = overlay_owner ? &*overlay_owner : nullptr,
      .overlay_root = overlay_owner ? detect_overlay_root(*overlay_owner) : std::string_view(""),
  };
  check_counts(l);
  return l;
}

ResolvedTensor resolve_tensor(const Load& l, std::string_view rel_name, bool count_hit) {
  if (l.overlay != nullptr) {
    if (auto match = resolve_overlay_name(*l.overlay, l.overlay_root, rel_name)) {
      if (count_hit) ++l.overlay_hits;
      return {l.overlay, l.overlay_path, std::move(match->name), match->swap_row_halves};
    }
  }
  return {&l.file, &l.path, std::string(l.root) + std::string(rel_name), false};
}

bool has_tensor(const Load& l, std::string_view rel_name) {
  if (l.overlay != nullptr && resolve_overlay_name(*l.overlay, l.overlay_root, rel_name).has_value()) return true;
  return l.file.has(std::string(l.root) + std::string(rel_name));
}

void upload(const Load& l, void* to, const ByteSource& src) {
  if (src.bytes == 0) return;
  if (l.block_host_direct) {
    if (src.file && l.block_host_copies) l.block_host_copies->push_back({to, src});
    else os::copy_stream(to, src.ptr(), src.bytes);
    return;
  }
  if (l.block_dev_copies && src.file) {
    l.block_dev_copies->push_back({to, src});
    return;
  }
  if (l.uploader) l.uploader->upload(to, src, l.stream);
  else CUDA_CHECK(cudaMemcpyAsync(to, src.ptr(), src.bytes, cudaMemcpyHostToDevice, l.stream));
}

void read_host_batch(const Load& l, std::span<const HostCopy> copies) {
  if (copies.empty()) return;
  if (l.uploader) {
    l.uploader->read_host_batch(copies);
    return;
  }
  for (const HostCopy& c : copies) {
    if (c.src.bytes > 0) os::copy_stream(c.dst_host, c.src.ptr(), c.src.bytes);
  }
}

void upload(const Load& l, void* to, const void* from, std::size_t bytes) {
  upload(l, to, ByteSource{static_cast<const std::byte*>(from), bytes, nullptr, 0});
}

void upload_batch(const Load& l, std::span<const DevCopy> copies) {
  if (copies.empty()) return;
  if (l.uploader) {
    l.uploader->upload_batch(copies, l.stream);
    return;
  }
  for (const DevCopy& c : copies) {
    if (c.src.bytes > 0) CUDA_CHECK(cudaMemcpyAsync(c.dst_dev, c.src.ptr(), c.src.bytes, cudaMemcpyHostToDevice, l.stream));
  }
}

void drain_uploader(const Load& l) {
  if (l.uploader) l.uploader->drain();
}

const float* upload_adaln_bias(const Load& l, const std::string& name, std::int64_t count) {
  const ResolvedTensor res = resolve_tensor(l, name);
  ::h3::expect_float(*res.file, res.name, {count});
  std::vector<float> values(static_cast<std::size_t>(count));
  read_into(*res.file, res.name, values.data(), static_cast<std::size_t>(count));
  for (std::int64_t i = 0; i < count; ++i) values[i] = __bfloat162float(__float2bfloat16_rn(values[i]));
  void* to = l.alloc(static_cast<std::size_t>(count) * sizeof(float));
  upload(l, to, values.data(), static_cast<std::size_t>(count) * sizeof(float));
  return static_cast<const float*>(to);
}

linear::Weight wrap_weight(void* memory, Format format, int rows, int cols) {
  const std::size_t scales = linear::weight_bytes(format, rows, 0);
  const std::size_t codes = linear::weight_bytes(format, rows, cols) - scales;
  auto* bytes = static_cast<std::byte*>(memory);
  return {.codes = bytes, .scale = scales ? reinterpret_cast<float*>(bytes + codes) : nullptr, .rows = rows, .cols = cols};
}

Format check_linear(const Load& l, const lora::Linear& linear) {
  const std::string rel = strip_diffusion_prefix(linear.key);
  const ResolvedTensor res = resolve_tensor(l, rel + ".weight", false);
  const std::string stem = res.name.substr(0, res.name.size() - std::string_view(".weight").size());
  const std::int64_t shape[2] = {linear.rows, linear.cols};
  const Dtype dtype = res.file->at(res.name).dtype;
  if (dtype == Dtype::bf16 || dtype == Dtype::f16 || dtype == Dtype::f32) {
    ::h3::expect_float(*res.file, res.name, shape);
    return Format::bf16;
  }
  ::h3::expect_tensor(*res.file, res.name, Dtype::i8, shape);
  ::h3::expect_tensor(*res.file, stem + ".weight_scale", Dtype::f32, {linear.rows, 1});
  const TensorView& quant = res.file->at(stem + ".comfy_quant");
  if (std::string_view(reinterpret_cast<const char*>(quant.data), quant.bytes) != k_quant_text)
    throw std::runtime_error(res.path->string() + ": " + stem + ".comfy_quant is not " + std::string(k_quant_text));
  return Format::int8;
}

void check_counts(const Load& l) {
  const std::pair<std::string_view, int> counts[] = {{"blocks.", block_count}, {"token_refiner.blocks.", refiner_block_count}};
  for (const auto& [name, count] : counts) {
    const std::string extra = std::string(l.root) + std::string(name) + std::to_string(count) + ".";
    for (const std::string& tensor : l.file.names())
      if (tensor.starts_with(extra))
        throw std::runtime_error(l.path.string() + ": " + tensor + ": the model has " + std::to_string(count) + " of '" +
                                 std::string(name) + "'");
  }
}

void load_folded_fp32(const Load& l, const lora::Linear& linear) {
  const Format stored = check_linear(l, linear);
  linear::Weight in = wrap_weight(l.stage, stored, linear.rows, linear.cols);
  upload_linear_stored(l, linear, stored, in);
  linear::dequantize_weight(stored, in, l.values, l.stream);
  const std::vector<lora::Factors> factors =
      lora::read_factors(l.stack, lora::Apply::fold, linear.key, l.factors, l.stream, l.uploader);
  if (!factors.empty())
    lora::fold(l.values, linear.rows, linear.cols, factors, l.stream, l.fold_scratch, l.fold_scratch_bytes);
}

Bf16Materialized materialize_bf16_linear(const Load& l, const lora::Linear& lin, void* d_out,
                                         __nv_bfloat16* host_dst, std::vector<__nv_bfloat16>& host_tmp) {
  const Format stored = check_linear(l, lin);
  const std::string rel = strip_diffusion_prefix(lin.key);
  const bool is_patched = lora::factor_bytes(l.stack, lora::Apply::fold, lin.key) > 0;
  const std::size_t count = std::size_t(lin.rows) * lin.cols;
  const std::size_t bytes = count * sizeof(__nv_bfloat16);
  if (!is_patched && stored == Format::bf16) {
    const ResolvedTensor res = resolve_tensor(l, rel + ".weight");
    const TensorView& v = res.file->at(res.name);
    if (v.dtype == Dtype::bf16 && !res.swap_row_halves)
      return {Bf16Source::raw_host, res.file->slice(v), nullptr, bytes};
    __nv_bfloat16* dst = host_dst;
    if (!dst) {
      host_tmp.resize(count);
      dst = host_tmp.data();
    }
    read_into(*res.file, res.name, dst, count);
    if (res.swap_row_halves) swap_row_halves(dst, lin.rows, std::size_t(lin.cols));
    return {Bf16Source::host_buf, {}, nullptr, bytes};
  }
  load_folded_fp32(l, lin);
  const linear::Weight dev_out = wrap_weight(d_out, Format::bf16, lin.rows, lin.cols);
  linear::quantize_weight(Format::bf16, l.values,
                          is_patched ? std::optional<std::uint64_t>(lora::seed_of(lin.key)) : std::nullopt,
                          dev_out, l.stream);
  return {Bf16Source::dev_stage, {}, dev_out.codes, bytes};
}

std::size_t block_header_bytes() {
  std::size_t off = 0;
  auto add = [&](std::size_t b) { off = round_up(off, std::size_t(256)) + b; };
  add(std::size_t(hidden) * sizeof(__nv_bfloat16));
  add(std::size_t(hidden) * sizeof(__nv_bfloat16));
  add(std::size_t(head_dim) * sizeof(__nv_bfloat16));
  add(std::size_t(head_dim) * sizeof(__nv_bfloat16));
  add(std::size_t(k_adaln_rows) * curve_dim * sizeof(__nv_bfloat16));
  add(std::size_t(k_adaln_rows) * sizeof(float));
  return off;
}

void load_block_header(const Load& l, int i, Block& block) {
  using bf16 = __nv_bfloat16;
  const std::string at = "blocks." + std::to_string(i) + ".";
  block.norm1 = upload<bf16>(l, at + "norm1.weight", {hidden});
  block.norm2 = upload<bf16>(l, at + "norm2.weight", {hidden});
  block.q_norm = upload<bf16>(l, at + "attn.q_norm.weight", {head_dim});
  block.k_norm = upload<bf16>(l, at + "attn.k_norm.weight", {head_dim});
  block.adaln = upload<bf16>(l, at + "adaln_proj.linear.weight", {k_adaln_rows, curve_dim});
  block.adaln_bias = upload_adaln_bias(l, at + "adaln_proj.linear.bias", k_adaln_rows);
}

void finish_block(Model& model, Load& l, int i, std::byte* stage_buf) {
  Weights& w = model.weights;
  w.block_bytes[i] = model.heap.used() - w.block_offset[i];
  if (l.block_dev_copies && !l.block_dev_copies->empty()) {
    upload_batch(l, *l.block_dev_copies);
    l.block_dev_copies->clear();
    l.block_dev_copies = nullptr;
  }
  if (l.block_host_direct) {
    if (l.block_host_copies && !l.block_host_copies->empty()) {
      read_host_batch(l, *l.block_host_copies);
      l.block_host_copies->clear();
    }
    std::byte* host_blk = model.heap.host_mut_at(w.block_offset[i]);
    w.blocks[i] = rebase_block(w.blocks[i], reinterpret_cast<std::uintptr_t>(host_blk),
                               model.heap.base_address() + w.block_offset[i]);
    l.block_host_direct = false;
    l.block_host_copies = nullptr;
  } else if (l.block_stage) {
    if (l.block_spill && (!l.block_host_copies || l.block_host_copies->empty())) {
      if (l.block_d2h_ranges) {
        for (const auto& [off, len] : *l.block_d2h_ranges) {
          if (len > 0)
            model.heap.spill_device_range(w.block_offset[i] + off, len, stage_buf + off, l.stream);
        }
        l.block_d2h_ranges->clear();
      } else {
        model.heap.spill_device_range(w.block_offset[i], w.block_bytes[i], stage_buf, l.stream);
      }
    } else {
      std::byte* host_blk = model.heap.host_mut_at(w.block_offset[i]);
      if (l.block_d2h_ranges) {
        for (const auto& [off, len] : *l.block_d2h_ranges) {
          if (len == 0) continue;
          if (l.uploader && len >= (std::size_t(4) << 20)) l.uploader->download(host_blk + off, stage_buf + off, len, l.stream);
          else CUDA_CHECK(cudaMemcpyAsync(host_blk + off, stage_buf + off, len, cudaMemcpyDeviceToHost, l.stream));
        }
        l.block_d2h_ranges->clear();
        if (l.block_host_copies && !l.block_host_copies->empty()) {
          try {
            read_host_batch(l, *l.block_host_copies);
          } catch (...) {
            gpu::drain_teardown(l.stream);
            throw;
          }
          l.block_host_copies->clear();
        }
      } else if (l.uploader && w.block_bytes[i] >= (std::size_t(4) << 20)) {
        l.uploader->download(host_blk, stage_buf, w.block_bytes[i], l.stream);
      } else {
        CUDA_CHECK(cudaMemcpyAsync(host_blk, stage_buf, w.block_bytes[i], cudaMemcpyDeviceToHost, l.stream));
      }
      gpu::sync_download(l.stream);
    }
    w.blocks[i] = rebase_block(w.blocks[i], reinterpret_cast<std::uintptr_t>(stage_buf),
                               model.heap.base_address() + w.block_offset[i]);
    l.block_stage = nullptr;
    l.block_d2h_ranges = nullptr;
    l.block_host_copies = nullptr;
  }
}

void download_stage_range(const Load& l, std::byte* host_dst, const std::byte* stage_src, std::size_t bytes) {
  if (bytes == 0) return;
  if (l.uploader && bytes >= (std::size_t(4) << 20)) l.uploader->download(host_dst, stage_src, bytes, l.stream);
  else CUDA_CHECK(cudaMemcpyAsync(host_dst, stage_src, bytes, cudaMemcpyDeviceToHost, l.stream));
  gpu::sync_download(l.stream);
}

void save_stage_range(Model& model, const Load& l, std::size_t heap_off, const std::byte* stage_src,
                      std::size_t bytes) {
  if (bytes == 0) return;
  if (l.block_spill) {
    model.heap.spill_device_range(heap_off, bytes, stage_src, l.stream);
    return;
  }
  download_stage_range(l, model.heap.host_mut_at(heap_off), stage_src, bytes);
}

std::size_t load_arena_floor_bytes(const Model& model) {
  const H3Mode floor_mode{.qkv_chunk = linear::is_quantized(model.profile.precision.weights) ? 2048 : 0,
                          .skip_reuse = true, .ring_mode = RingMode::linear_2slot};
  const DitScratchBytes sc = measure_dit_scratch(model, 8192, 256, 0, {}, 8192, floor_mode);
  return std::size_t(8192) * (std::size_t(hidden) + heads * head_dim) * sizeof(__nv_bfloat16) +
         std::max({sc.attn_scratch, sc.out_scratch, sc.mlp_scratch});
}

}

namespace {

struct ResidencyPlan {
  std::size_t effective_budget_bytes = 0;
  std::size_t expected_branch_bytes = 0;
  std::size_t branch_non_block_bytes = 0;
  bool offload_refiner = false;
  std::size_t ref_value_bytes = 0, ref_stage_bytes = 0, ref_factor_bytes = 0, ref_out_bytes = 0;
  std::size_t blk_value_bytes = 0, blk_stage_bytes = 0, blk_factor_bytes = 0;
  bool blk_needs_fold_or_convert = false;
};

void validate_quantized_checkpoint(const std::filesystem::path& checkpoint, const Safetensors& file, const Model& model,
                                   const lora::Stack& stack, const W4A4LoadOptions& w4a4, bool self_contained_w4a4,
                                   bool self_contained_nvfp4) {
  if (has_w4a4_blocks(file) && !self_contained_w4a4) {
    throw std::runtime_error(
        checkpoint.string() +
        ": this file is a W4A4 block sidecar (missing non-block tensors such as model.diffusion_model.adaln_t_table); "
        "export a self-contained INT4 checkpoint via `tela quantize --format int4`");
  }
  if (has_nvfp4_blocks(file) && !self_contained_nvfp4) {
    throw std::runtime_error(
        checkpoint.string() +
        ": this file is an NVFP4 block sidecar (missing non-block tensors such as model.diffusion_model.adaln_t_table); "
        "export a self-contained NVFP4 checkpoint via `tela quantize --format nvfp4`");
  }
  if (!self_contained_w4a4 && !self_contained_nvfp4) return;
  if (self_contained_w4a4 && model.profile.precision.weights != linear::Format::int4) {
    throw std::runtime_error(
        checkpoint.string() +
        ": checkpoint is a pre-quantized self-contained INT4 model; pass --quant dit=w4a8 or --quant dit=w4a4");
  }
  if (self_contained_nvfp4 && model.profile.precision.weights != linear::Format::nvfp4) {
    throw std::runtime_error(
        checkpoint.string() +
        ": checkpoint is a pre-quantized self-contained NVFP4 model; pass --quant dit=nvfp4 or --quant dit=nvfp4a8");
  }
  std::string fold_name;
  for (const lora::File& lf : stack.files)
    if (lf.apply == lora::Apply::fold) { fold_name = lf.path.filename().string(); break; }
  const char* kind_name = self_contained_nvfp4 ? "NVFP4" : "W4A4";
  if (!fold_name.empty()) {
    throw std::runtime_error(
        checkpoint.string() +
        ": :fold LoRAs cannot be applied to a pre-quantized self-contained " + kind_name + " checkpoint; "
        "use :branch instead (e.g. --lora " + fold_name +
        ":1.0:branch) or pass an unquantized INT8/BF16 base checkpoint for :fold");
  }
  if (!w4a4.adapter_overlay.empty()) {
    throw std::runtime_error(
        checkpoint.string() +
        ": adapter overlays (e.g. pi-H3 DWD) cannot be applied to a pre-quantized self-contained " + kind_name +
        " checkpoint; pass the unquantized INT8/BF16 base checkpoint");
  }
}

void load_output_head(const detail::Load& l, std::string_view prefix, int out_dim, int pdd_steps,
                      const __nv_bfloat16*& weight, const float*& bias, bool allow_missing_bias = false) {
  using bf16 = __nv_bfloat16;
  const std::string w_name = std::string(prefix) + ".weight", b_name = std::string(prefix) + ".bias";
  const bool has_bias = !allow_missing_bias || detail::has_tensor(l, b_name);
  if (pdd_steps <= 1) {
    weight = detail::upload<bf16>(l, w_name, {out_dim, hidden});
    if (has_bias) {
      bias = detail::upload<float>(l, b_name, {out_dim});
    } else {
      const std::vector<float> zeros(std::size_t(out_dim), 0.f);
      void* dev_b = l.alloc(zeros.size() * sizeof(float));
      detail::upload(l, dev_b, zeros.data(), zeros.size() * sizeof(float));
      bias = static_cast<const float*>(dev_b);
    }
    return;
  }
  const std::size_t one_w = std::size_t(out_dim) * hidden, one_b = std::size_t(out_dim);
  const std::size_t total_w = std::size_t(pdd_steps) * one_w, total_b = std::size_t(pdd_steps) * one_b;
  const detail::ResolvedTensor rw = detail::resolve_tensor(l, w_name);
  expect_float(*rw.file, rw.name, {std::int64_t(pdd_steps) * out_dim, hidden});
  std::vector<float> raw_w(total_w), raw_b(total_b, 0.f);
  read_into(*rw.file, rw.name, raw_w.data(), total_w);
  if (has_bias) {
    const detail::ResolvedTensor rb = detail::resolve_tensor(l, b_name);
    expect_float(*rb.file, rb.name, {std::int64_t(pdd_steps) * out_dim});
    read_into(*rb.file, rb.name, raw_b.data(), total_b);
  }
  std::vector<bf16> bank_w(total_w);
  for (int k = 0; k < pdd_steps; ++k) {
    for (std::size_t i = 0; i < one_w; ++i)
      bank_w[std::size_t(k) * one_w + i] =
          __float2bfloat16_rn(k == 0 ? raw_w[i] : raw_w[i] + raw_w[std::size_t(k) * one_w + i]);
    if (k > 0)
      for (std::size_t i = 0; i < one_b; ++i) raw_b[std::size_t(k) * one_b + i] += raw_b[i];
  }
  void *dev_w = l.alloc(total_w * sizeof(bf16)), *dev_b = l.alloc(total_b * sizeof(float));
  detail::upload(l, dev_w, bank_w.data(), total_w * sizeof(bf16));
  detail::upload(l, dev_b, raw_b.data(), total_b * sizeof(float));
  weight = static_cast<const bf16*>(dev_w);
  bias = static_cast<const float*>(dev_b);
}

void load_non_block_weights(const Safetensors& file, const detail::Load& l, Weights& w) {
  using bf16 = __nv_bfloat16;
  w.curve_table = detail::upload<float>(l, "adaln_t_table", {curve_rows, curve_dim});
  w.inv_freq = detail::upload<float>(l, "rope.inv_freq", {rope_freqs});
  w.has_audio = detail::has_tensor(l, "audio_patch_proj.weight");
  const PddConfig pdd = detail::detect_pdd_config(file, l);
  w.head.pdd_steps = pdd.steps;
  w.head.pdd_audio_steps = w.has_audio ? pdd.audio_steps : 1;
  w.head.pdd_sigmas = pdd.sigmas;
  w.video_patch = detail::upload<bf16>(l, "video_patch_proj.weight", {hidden, video_in});
  w.video_patch_bias = detail::upload<float>(l, "video_patch_proj.bias", {hidden});
  if (w.has_audio) {
    w.audio_patch = detail::upload<bf16>(l, "audio_patch_proj.weight", {hidden, audio_in});
    w.audio_patch_bias = detail::upload<float>(l, "audio_patch_proj.bias", {hidden});
  }
  w.head_norm = detail::upload<bf16>(l, "final_layer.norm.weight", {hidden});
  w.head_adaln = detail::upload<bf16>(l, "final_layer.adaln_proj.linear.weight", {2 * hidden, curve_dim});
  w.head_adaln_bias = detail::upload_adaln_bias(l, "final_layer.adaln_proj.linear.bias", 2 * hidden);
  load_output_head(l, "final_layer.video_out", video_in, w.head.pdd_steps, w.head.video_w, w.head.video_b);
  if (w.has_audio)
    load_output_head(l, "final_layer.audio_out", audio_in, w.head.pdd_audio_steps, w.head.audio_w, w.head.audio_b, true);
  if (w.head.pdd_steps > 1) {
    w.head.kind = HeadKind::pdd;
    log("pdd", std::format("loaded PDD head bank: video_steps={} audio_steps={} sigmas={} has_audio={}",
                           w.head.pdd_steps, w.has_audio ? w.head.pdd_audio_steps : 0, w.head.pdd_sigmas.size(),
                           w.has_audio ? "yes" : "no"));
  }
  if (w.head.has_output_head()) {
    if (const auto src = resolve_folded_basis(file, l.path, l.stack, w.head.pdd_steps, w.has_audio))
      load_basis_head(*src, l.heap, w.has_audio, w.head, true, l.stream, l.uploader);
  }
  w.refiner_norm = detail::upload<bf16>(l, "token_refiner.final_norm.weight", {hidden});
}

void load_f1_audio(Model& model, const detail::Load& base, const std::filesystem::path& donor,
                   const std::vector<lora::Linear>& linears, bool load_audio_head, bool load_video_mlp) {
  using linear::Format;
  const Format target = model.profile.precision.weights;
  if (target != Format::int8 && target != Format::bf16)
    throw std::runtime_error("pih3-f1-audio: requires int8 or bf16 DiT weights");
  std::optional<Safetensors> donor_file;
  if (!donor.empty()) donor_file.emplace(donor);
  const Safetensors& src = donor_file ? *donor_file : base.file;
  const std::filesystem::path& src_path = donor_file ? donor : base.path;
  const lora::Stack no_stack;
  std::optional<Safetensors> no_overlay;
  detail::Load l = detail::make_load(src_path, src, no_stack, model.heap, base.stream, {}, no_overlay, base.uploader);
  F1AudioWeights& f1 = model.weights.f1_audio;
  const std::size_t heap_before = model.heap.used();

  if (load_audio_head) {
    f1.head_adaln = detail::upload<__nv_bfloat16>(l, "final_layer.adaln_proj.linear.weight", {2 * hidden, curve_dim});
    f1.head_adaln_bias = detail::upload_adaln_bias(l, "final_layer.adaln_proj.linear.bias", 2 * hidden);
    load_output_head(l, "final_layer.audio_out", audio_in, 1, f1.audio_out_w, f1.audio_out_b, true);
  }

  std::size_t value_bytes = 0, stage_bytes = 0;
  for (int k = 0; k < F1AudioWeights::k_block_count; ++k) {
    for (int j = 2; j < 4; ++j) {
      const lora::Linear& lin = linears[std::size_t(F1AudioWeights::k_first_block + k) * 4 + j];
      const Format stored = detail::check_linear(l, lin);
      if (stored == target) continue;
      value_bytes = std::max(value_bytes, std::size_t(lin.rows) * lin.cols * sizeof(float));
      stage_bytes = std::max(stage_bytes, linear::weight_bytes(stored, lin.rows, lin.cols));
    }
  }
  Heap scratch;
  if (value_bytes > 0) {
    l.values = static_cast<float*>(scratch.alloc(value_bytes));
    l.stage = scratch.alloc(stage_bytes);
  }
  for (int k = 0; k < F1AudioWeights::k_block_count; ++k) {
    const std::size_t at = std::size_t(F1AudioWeights::k_first_block + k) * 4;
    f1.fc1[k] = detail::load_linear(l, linears[at + 2], target);
    f1.fc2[k] = detail::load_linear(l, linears[at + 3], target);
  }
  if (scratch.used() > 0) {
    gpu::sync_setup(base.stream);
    scratch.reset();
  }
  f1.enabled = load_audio_head;
  f1.video_mlp_enabled = load_video_mlp;
  log("f1_audio", std::format("loaded {}blocks {}..{} MLP (audio={}, video_mlp={}) from {} ({:.1f} MB)",
                              load_audio_head ? "head + " : "", F1AudioWeights::k_first_block,
                              F1AudioWeights::k_first_block + F1AudioWeights::k_block_count - 1, load_audio_head,
                              load_video_mlp,
                              src_path.filename().string(), double(model.heap.used() - heap_before) / (1024.0 * 1024.0)));
}

void load_f1_baked(Model& model, const detail::Load& base, const std::vector<lora::Linear>& linears,
                   bool load_audio_head, bool load_video_mlp) {
  using bf16 = __nv_bfloat16;
  const std::string prefix(k_baked_f1_prefix);
  const lora::Linear& probe = linears[std::size_t(F1AudioWeights::k_first_block) * 4 + 2];
  if (!detail::has_tensor(base, prefix + detail::strip_diffusion_prefix(probe.key) + ".weight")) {
    log("f1_audio", "skipped: this checkpoint has no baked pi-H3 F1 reference tensors (it was quantized without them or "
                    "from a base without an audio stream); the pi-H3 audio head runs unmodified, so audio will differ from the INT8 path");
    return;
  }
  const lora::Stack no_stack;
  std::optional<Safetensors> no_overlay;
  detail::Load l = detail::make_load(base.path, base.file, no_stack, model.heap, base.stream, {}, no_overlay, base.uploader);
  F1AudioWeights& f1 = model.weights.f1_audio;
  const std::size_t heap_before = model.heap.used();
  if (load_audio_head) {
    f1.head_adaln = detail::upload<bf16>(l, prefix + "final_layer.adaln_proj.linear.weight", {2 * hidden, curve_dim});
    f1.head_adaln_bias = detail::upload_adaln_bias(l, prefix + "final_layer.adaln_proj.linear.bias", 2 * hidden);
    load_output_head(l, prefix + "final_layer.audio_out", audio_in, 1, f1.audio_out_w, f1.audio_out_b, true);
  }
  for (int k = 0; k < F1AudioWeights::k_block_count; ++k) {
    const std::size_t at = std::size_t(F1AudioWeights::k_first_block + k) * 4;
    for (int j = 2; j < 4; ++j) {
      lora::Linear lin = linears[at + j];
      lin.key = prefix + detail::strip_diffusion_prefix(lin.key);
      (j == 2 ? f1.fc1 : f1.fc2)[k] = detail::load_linear(l, lin, linear::Format::bf16);
    }
  }
  f1.ref_bf16 = true;
  f1.enabled = load_audio_head;
  f1.video_mlp_enabled = load_video_mlp;
  log("f1_audio", std::format("loaded {}baked bf16 reference blocks {}..{} MLP (audio={}, video_mlp={}) ({:.1f} MB)",
                              load_audio_head ? "head + " : "", F1AudioWeights::k_first_block,
                              F1AudioWeights::k_first_block + F1AudioWeights::k_block_count - 1, load_audio_head,
                              load_video_mlp, double(model.heap.used() - heap_before) / (1024.0 * 1024.0)));
}

void load_split_b46(Model& model, const detail::Load& base, const std::filesystem::path& lora_path,
                    const std::vector<lora::Linear>& linears) {
  using linear::Format;
  using bf16 = __nv_bfloat16;
  const Format target = model.profile.precision.weights;
  if (target != Format::int8 && target != Format::bf16)
    throw std::runtime_error("pih3-split-b46-lora: requires int8 or bf16 DiT weights");
  constexpr int k_blocks = SplitB46Weights::k_block_count;
  constexpr std::int64_t k_adaln_rows = 6 * modalities * hidden;
  const lora::Stack no_stack;
  std::optional<Safetensors> no_overlay;
  detail::Load l = detail::make_load(base.path, base.file, no_stack, model.heap, base.stream, {}, no_overlay, base.uploader);
  SplitB46Weights& sb = model.weights.split_b46;
  const std::size_t heap_before = model.heap.used();

  const lora::File lora_file{lora_path, 1.f, lora::Apply::branch};
  const lora::Stack stack = lora::open(std::span<const lora::File>(&lora_file, 1), linears, lora_policy());
  const Safetensors& lora_map = stack.maps.front();

  std::size_t value_bytes = 0, stage_bytes = 0;
  for (int k = 0; k < k_blocks; ++k) {
    for (int j = 1; j < 4; ++j) {
      const lora::Linear& lin = linears[std::size_t(SplitB46Weights::k_first_block + k) * 4 + j];
      const Format stored = detail::check_linear(l, lin);
      if (stored == target) continue;
      value_bytes = std::max(value_bytes, std::size_t(lin.rows) * lin.cols * sizeof(float));
      stage_bytes = std::max(stage_bytes, linear::weight_bytes(stored, lin.rows, lin.cols));
    }
  }
  Heap scratch;
  if (value_bytes > 0) {
    l.values = static_cast<float*>(scratch.alloc(value_bytes));
    l.stage = scratch.alloc(stage_bytes);
  }

  PinnedUploader uploader("split_b46_unpinned");
  std::vector<std::array<std::vector<lora::Factors>, 3>> read(k_blocks);
  std::size_t factor_pairs = 0;
  const std::size_t adaln_count = std::size_t(k_adaln_rows) * curve_dim;
  for (int k = 0; k < k_blocks; ++k) {
    const int blk = SplitB46Weights::k_first_block + k;
    const std::string at = "blocks." + std::to_string(blk) + ".";
    const std::size_t lin_at = std::size_t(blk) * 4;

    const detail::ResolvedTensor rw = detail::resolve_tensor(l, at + "adaln_proj.linear.weight");
    ::h3::expect_float(*rw.file, rw.name, {k_adaln_rows, curve_dim});
    std::vector<float> merged(adaln_count);
    read_into(*rw.file, rw.name, merged.data(), adaln_count);
    std::string diff_name;
    for (const std::string& cand : {"diffusion_model." + at + "adaln_proj.linear.diff", at + "adaln_proj.linear.diff"})
      if (lora_map.has(cand)) { diff_name = cand; break; }
    if (diff_name.empty())
      throw std::runtime_error(lora_path.string() + ": missing '" + at + "adaln_proj.linear.diff' for pih3-split-b46-lora");
    ::h3::expect_float(lora_map, diff_name, {k_adaln_rows, curve_dim});
    std::vector<float> diff(adaln_count);
    read_into(lora_map, diff_name, diff.data(), adaln_count);
    std::vector<bf16> merged_bf(adaln_count);
    for (std::size_t i = 0; i < adaln_count; ++i) merged_bf[i] = __float2bfloat16_rn(merged[i] + diff[i]);
    void* dev_adaln = l.alloc(adaln_count * sizeof(bf16));
    detail::upload(l, dev_adaln, merged_bf.data(), adaln_count * sizeof(bf16));
    sb.adaln[k] = static_cast<const bf16*>(dev_adaln);
    sb.adaln_bias[k] = detail::upload_adaln_bias(l, at + "adaln_proj.linear.bias", k_adaln_rows);

    sb.out[k] = detail::load_linear(l, linears[lin_at + 1], target);
    sb.fc1[k] = detail::load_linear(l, linears[lin_at + 2], target);
    sb.fc2[k] = detail::load_linear(l, linears[lin_at + 3], target);
    for (int j = 0; j < 3; ++j) {
      const std::string& key = linears[lin_at + 1 + j].key;
      const std::size_t bytes = lora::factor_bytes(stack, lora::Apply::branch, key);
      if (bytes == 0) continue;
      void* mem = model.heap.alloc(bytes, 256);
      read[k][j] = lora::read_factors(stack, lora::Apply::branch, key, mem, base.stream, &uploader);
      factor_pairs += read[k][j].size();
    }
  }
  if (factor_pairs == 0)
    throw std::runtime_error(lora_path.string() + ": pih3-split-b46-lora has no blocks.46-49 attn.out_proj / mlp.fc1 / mlp.fc2 factors");
  uploader.drain();
  if (scratch.used() > 0) {
    gpu::sync_setup(base.stream);
    scratch.reset();
  }
  sb.factors.reserve(factor_pairs);
  std::array<std::array<std::pair<std::size_t, std::size_t>, 3>, k_blocks> slices{};
  for (int k = 0; k < k_blocks; ++k)
    for (int j = 0; j < 3; ++j) {
      slices[k][j] = {sb.factors.size(), read[k][j].size()};
      sb.factors.insert(sb.factors.end(), read[k][j].begin(), read[k][j].end());
    }
  const auto span_of = [&](int k, int j) -> std::span<const lora::Factors> {
    const auto [begin, count] = slices[k][j];
    return count == 0 ? std::span<const lora::Factors>{} : std::span<const lora::Factors>{sb.factors.data() + begin, count};
  };
  for (int k = 0; k < k_blocks; ++k) {
    sb.out_branch[k] = span_of(k, 0);
    sb.fc1_branch[k] = span_of(k, 1);
    sb.fc2_branch[k] = span_of(k, 2);
  }
  sb.enabled = true;
  log("dit", std::format("split_b46: loaded base blocks {}..{} adaln + out/fc1/fc2 with {} LoRA factor pairs from {} ({:.1f} MiB)",
                         SplitB46Weights::k_first_block, SplitB46Weights::k_first_block + k_blocks - 1, factor_pairs,
                         lora_path.filename().string(), double(model.heap.used() - heap_before) / (1024.0 * 1024.0)));
}

void load_dwd_rows(Model& model, const detail::Load& base, const std::filesystem::path& adapter,
                   const std::vector<lora::Linear>& linears, bool baked) {
  using linear::Format;
  using bf16 = __nv_bfloat16;
  const DwdRowsProbe& probe = dwd_rows_probe();
  const Format weights = model.profile.precision.weights;
  if (baked ? weights != Format::nvfp4 : (weights != Format::int8 && weights != Format::bf16))
    throw std::runtime_error(baked ? "dwd-adapter-rows video on a rows bake requires --quant dit=nvfp4"
                                   : "dwd-adapter-rows video: requires int8 or bf16 DiT weights");
  const Format target = baked ? Format::bf16 : weights;
  const std::string prefix = baked ? std::string(k_baked_rows_prefix) : std::string{};
  const F1AudioWeights& f1 = model.weights.f1_audio;
  if (!f1.enabled || f1.fc1[0].codes == nullptr)
    throw std::runtime_error("dwd-adapter-rows video: needs --pih3-f1-audio on and an audio stream (it supplies the base blocks 46-49 MLP and audio head)");
  constexpr int k_f1_blocks = F1AudioWeights::k_block_count;
  constexpr std::int64_t k_adaln_rows = 6 * modalities * hidden;
  const lora::Stack no_stack;
  std::optional<Safetensors> no_overlay;
  detail::Load l = detail::make_load(base.path, base.file, no_stack, model.heap, base.stream, {}, no_overlay, base.uploader);
  DwdRowsWeights& dr = model.weights.dwd_rows;
  const std::size_t heap_before = model.heap.used();

  dr.out_bf16 = baked;
  dr.head_norm = detail::upload<bf16>(l, prefix + "final_layer.norm.weight", {hidden});
  for (int blk = 0; blk < block_count; ++blk) {
    const std::string at = prefix + "blocks." + std::to_string(blk) + ".";
    dr.adaln[blk] = detail::upload<bf16>(l, at + "adaln_proj.linear.weight", {k_adaln_rows, curve_dim});
    dr.adaln_bias[blk] = detail::upload_adaln_bias(l, at + "adaln_proj.linear.bias", k_adaln_rows);
  }

  std::size_t value_bytes = 0, stage_bytes = 0;
  for (int k = 0; k < k_f1_blocks; ++k) {
    lora::Linear lin = linears[std::size_t(F1AudioWeights::k_first_block + k) * 4 + 1];
    if (baked) lin.key = prefix + detail::strip_diffusion_prefix(lin.key);
    const Format stored = detail::check_linear(l, lin);
    if (stored == target) continue;
    value_bytes = std::max(value_bytes, std::size_t(lin.rows) * lin.cols * sizeof(float));
    stage_bytes = std::max(stage_bytes, linear::weight_bytes(stored, lin.rows, lin.cols));
  }
  Heap scratch;
  if (value_bytes > 0) {
    l.values = static_cast<float*>(scratch.alloc(value_bytes));
    l.stage = scratch.alloc(stage_bytes);
  }
  for (int k = 0; k < k_f1_blocks; ++k) {
    lora::Linear lin = linears[std::size_t(F1AudioWeights::k_first_block + k) * 4 + 1];
    if (baked) lin.key = prefix + detail::strip_diffusion_prefix(lin.key);
    dr.out[k] = detail::load_linear(l, lin, target);
  }

  const lora::File adapter_file{adapter, 1.f, lora::Apply::branch};
  const lora::Stack stack = lora::open(std::span<const lora::File>(&adapter_file, 1), linears, lora_policy());
  PinnedUploader uploader("dwd_rows_unpinned");
  std::vector<std::array<std::vector<lora::Factors>, 3>> read(block_count);
  std::size_t factor_pairs = 0;
  for (int blk = 0; blk < block_count; ++blk)
    for (int j = 0; j < 3; ++j) {
      const std::string& key = linears[std::size_t(blk) * 4 + 1 + j].key;
      const std::size_t bytes = lora::factor_bytes(stack, lora::Apply::branch, key);
      if (bytes == 0) continue;
      void* mem = model.heap.alloc(bytes, 256);
      read[blk][j] = lora::read_factors(stack, lora::Apply::branch, key, mem, base.stream, &uploader);
      factor_pairs += read[blk][j].size();
    }
  uploader.drain();
  if (scratch.used() > 0) {
    gpu::sync_setup(base.stream);
    scratch.reset();
  }
  dr.factors.reserve(factor_pairs);
  std::array<std::array<std::pair<std::size_t, std::size_t>, 3>, block_count> slices{};
  for (int blk = 0; blk < block_count; ++blk)
    for (int j = 0; j < 3; ++j) {
      slices[blk][j] = {dr.factors.size(), read[blk][j].size()};
      dr.factors.insert(dr.factors.end(), read[blk][j].begin(), read[blk][j].end());
    }
  for (int blk = 0; blk < block_count; ++blk)
    for (int j = 0; j < 3; ++j) {
      const auto [begin, count] = slices[blk][j];
      dr.video_branch[blk][j] = count == 0 ? std::span<const lora::Factors>{}
                                           : std::span<const lora::Factors>{dr.factors.data() + begin, count};
    }
  dr.enabled = true;
  if (probe.blocks_set || !probe.text_base || probe.head_f1)
    log("dwd_rows_probe", std::format("env override: blocks={} text={} head={}",
                                      probe.blocks_set ? std::format("{}-{}", probe.first_block, probe.last_block) : "per option",
                                      probe.text_base ? "base" : "adapter", probe.head_f1 ? "f1" : "base"));
  log("dwd_rows", std::format("video rows only{}: base adaln for all {} blocks, base out_proj for blocks {}..{}, {} adapter LoRA factor pairs as a video-row branch from {} ({:.1f} MiB)",
                              baked ? " (rows bake, base pieces read from the checkpoint)" : "",
                              block_count, F1AudioWeights::k_first_block, block_count - 1, factor_pairs,
                              adapter.filename().string(), double(model.heap.used() - heap_before) / (1024.0 * 1024.0)));
}

ResidencyPlan plan_dit_residency(const Model& model, const detail::Load& l, const std::vector<lora::Linear>& linears,
                                 const lora::Stack& stack, const W4A4LoadOptions& w4a4, bool self_contained) {
  using linear::Format;
  ResidencyPlan plan;
  const std::size_t owned = model.heap.mapped() + model.arena.capacity() + model.branch_heap.mapped();
  plan.effective_budget_bytes = vram::usable_bytes(model.heap.device(), owned, w4a4.vram_budget);

  const std::size_t block_linear_count = std::size_t(block_count) * 4;
  std::size_t total_blocks_est = std::size_t(block_count) * detail::block_header_bytes();
  std::size_t refiner_cond_bytes = 0;
  const Format target = model.profile.precision.weights;
  for (std::size_t i = 0; i < linears.size(); ++i) {
    const lora::Linear& linear = linears[i];
    const std::size_t br_bytes = round_up(lora::factor_bytes(stack, lora::Apply::branch, linear.key), std::size_t(256));
    plan.expected_branch_bytes += br_bytes;
    if (i < block_linear_count) {
      total_blocks_est += linear::weight_bytes(target, linear.rows, linear.cols);
      if (self_contained) continue;
    } else {
      plan.branch_non_block_bytes += br_bytes;
      refiner_cond_bytes += linear::weight_bytes(Format::bf16, linear.rows, linear.cols);
    }
    const Format stored = detail::check_linear(l, linear);
    const std::size_t vbytes = std::size_t(linear.rows) * linear.cols * sizeof(float);
    const std::size_t sbytes = linear::weight_bytes(stored, linear.rows, linear.cols);
    const std::size_t fbytes = lora::factor_bytes(stack, lora::Apply::fold, linear.key);
    if (i < block_linear_count) {
      plan.blk_value_bytes = std::max(plan.blk_value_bytes, vbytes);
      plan.blk_stage_bytes = std::max(plan.blk_stage_bytes, sbytes);
      plan.blk_factor_bytes = std::max(plan.blk_factor_bytes, fbytes);
      if (fbytes > 0 || stored != target) plan.blk_needs_fold_or_convert = true;
    } else if (fbytes > 0 || stored != Format::bf16) {
      plan.ref_value_bytes = std::max(plan.ref_value_bytes, vbytes);
      plan.ref_stage_bytes = std::max(plan.ref_stage_bytes, sbytes);
      plan.ref_factor_bytes = std::max(plan.ref_factor_bytes, fbytes);
      plan.ref_out_bytes = std::max(plan.ref_out_bytes, linear::weight_bytes(Format::bf16, linear.rows, linear.cols));
    }
  }
  const std::size_t arena_floor = detail::load_arena_floor_bytes(model);
  plan.offload_refiner =
      (total_blocks_est + refiner_cond_bytes + plan.expected_branch_bytes + arena_floor) > plan.effective_budget_bytes;
  return plan;
}

void stream_dit_blocks(Model& model, detail::Load& l, Heap& scratch, const std::filesystem::path& checkpoint,
                       bool self_contained_w4a4, bool self_contained_nvfp4, const W4A4LoadOptions& w4a4,
                       const std::vector<lora::Linear>& linears, const ResidencyPlan& plan,
                       std::chrono::steady_clock::time_point t_load_start) {
  using linear::Format;
  Weights& w = model.weights;
  int resident = block_count;
  if (model.profile.precision.weights == Format::int4 || model.profile.precision.weights == Format::nvfp4) {
    const bool is_nvfp4 = model.profile.precision.weights == Format::nvfp4;
    resident = detail::load_quantized_blocks(
        is_nvfp4 ? quant::Format::nvfp4 : quant::Format::w4a4, model, l, scratch, checkpoint,
        is_nvfp4 ? self_contained_nvfp4 : self_contained_w4a4, w4a4, linears, plan.effective_budget_bytes,
        plan.blk_value_bytes, plan.blk_stage_bytes, plan.blk_factor_bytes, t_load_start,
        plan.expected_branch_bytes, plan.branch_non_block_bytes);
  } else {
    const Format target = model.profile.precision.weights;
    constexpr std::size_t k_fold_gemm_scratch = std::size_t(64) << 20;
    const std::size_t fold_gemm_bytes = plan.blk_factor_bytes > 0 ? k_fold_gemm_scratch : 0;
    const std::size_t fold_scratch =
        plan.blk_needs_fold_or_convert
            ? (plan.blk_value_bytes + plan.blk_stage_bytes + plan.blk_factor_bytes + fold_gemm_bytes)
            : 0;
    const std::string load_label = "load:" + checkpoint.filename().string();
    resident = detail::load_dit_blocks(
        model, l, scratch, plan.effective_budget_bytes, fold_scratch,
        [&](int i, int j) {
          const lora::Linear& lin = linears[std::size_t(i) * 4 + j];
          return linear::weight_bytes(target, lin.rows, lin.cols);
        },
        [&](int) {
          if (plan.blk_needs_fold_or_convert) {
            l.values = static_cast<float*>(scratch.alloc(plan.blk_value_bytes));
            l.stage = scratch.alloc(plan.blk_stage_bytes);
            if (plan.blk_factor_bytes > 0) l.factors = scratch.alloc(plan.blk_factor_bytes);
            if (fold_gemm_bytes > 0) {
              l.fold_scratch = scratch.alloc(fold_gemm_bytes);
              l.fold_scratch_bytes = fold_gemm_bytes;
            }
          }
        },
        [&](int, int, std::size_t idx) { return detail::load_linear(l, linears[idx], target); },
        [&](int i) {
          if (w4a4.on_calibrate) {
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_load_start).count();
            w4a4.on_calibrate(i + 1, block_count, ms, load_label);
          }
        },
        !plan.blk_needs_fold_or_convert, plan.blk_needs_fold_or_convert, plan.expected_branch_bytes, plan.branch_non_block_bytes);
  }

  model.resident_blocks = resident;
  model.stream_pieces = {};
  if (resident < block_count) {
    std::size_t max_blk = 0;
    for (int i = 0; i < block_count; ++i) max_blk = std::max(max_blk, w.block_bytes[i]);
    model.stream_pieces.slot_bytes = round_up(max_blk, std::size_t(256));
    model.stream_pieces.copies.reserve(block_count - resident);
    for (int i = resident; i < block_count; ++i)
      model.stream_pieces.copies.push_back(model.heap.host_copies(w.block_offset[i], w.block_bytes[i]));
  }
  if (plan.offload_refiner || resident < block_count) {
    log("dit_load",
        std::format("budget_mib={:.0f} refiner={} resident={}/{} heap_mapped_mib={:.1f} heap_used_mib={:.1f} checkpoint_tail_bytes={}",
                    double(plan.effective_budget_bytes) / (1024.0 * 1024.0), plan.offload_refiner ? "pinned" : "gpu",
                    resident, block_count, double(model.heap.mapped()) / (1024.0 * 1024.0),
                    double(model.heap.used()) / (1024.0 * 1024.0), model.heap.borrowed_bytes()));
  }
}

}

void load(Model& model, const std::filesystem::path& checkpoint, const lora::Stack& stack, cudaStream_t stream,
          const W4A4LoadOptions& w4a4) {
  using bf16 = __nv_bfloat16;
  using linear::Format;

  const auto t_load_start = std::chrono::steady_clock::now();
  auto owner = std::make_shared<Safetensors>(checkpoint);
  const Safetensors& file = *owner;
  const bool self_contained_w4a4 = is_self_contained_w4a4(file);
  const bool self_contained_nvfp4 = is_self_contained_nvfp4(file);
  validate_quantized_checkpoint(checkpoint, file, model, stack, w4a4, self_contained_w4a4, self_contained_nvfp4);

  std::optional<Safetensors> overlay_owner;
  os::AsyncPrefaulter lora_prefaulter;
  if (!stack.maps.empty()) {
    std::vector<os::PrefaultRange> ranges;
    for (const Safetensors& st : stack.maps) {
      for (std::size_t s = 0; s < st.shard_count(); ++s) {
        const os::MappedFile& shard = st.shard(s);
        if (!shard.empty() && !shard.is_cached(0, shard.size())) ranges.push_back({shard.data(), shard.size()});
      }
    }
    if (!ranges.empty()) lora_prefaulter.start(std::move(ranges));
  }
  PinnedUploader uploader("dit_uploader_unpinned");
  detail::Load l =
      detail::make_load(checkpoint, file, stack, model.heap, stream, w4a4.adapter_overlay, overlay_owner, &uploader);
  if (model.graph_cache) model.graph_cache->clear();
  l.checkpoint_owner = std::move(owner);
  l.spill_dir = w4a4.spill_dir;
  model.stream_pieces = {};
  model.heap.reset();
  model.refiner_pinned.reset();
  model.vram_budget = w4a4.vram_budget;
  Weights& w = model.weights = {};

  const std::vector<lora::Linear> linears = model::linears();
  const ResidencyPlan plan =
      plan_dit_residency(model, l, linears, stack, w4a4, self_contained_w4a4 || self_contained_nvfp4);
  load_non_block_weights(file, l, w);
  if (w4a4.enable_f1_audio || w4a4.enable_video_mlp) {
    const bool audio_head = w4a4.enable_f1_audio && w.has_audio;
    if (w4a4.baked_dwd && self_contained_nvfp4) {
      if (!w4a4.f1_audio_donor.empty())
        log("f1_audio", "the F1 donor was fixed when this checkpoint was quantized; ignoring the --pih3-f1-audio donor path");
      if (audio_head || w4a4.enable_video_mlp) load_f1_baked(model, l, linears, audio_head, w4a4.enable_video_mlp);
    } else if (!w4a4.adapter_overlay.empty() && (audio_head || w4a4.enable_video_mlp))
      load_f1_audio(model, l, w4a4.f1_audio_donor, linears, audio_head, w4a4.enable_video_mlp);
    else log("f1_audio", "skipped: needs a pi-H3 adapter overlay (and an audio stream for --pih3-f1-audio)");
  }
  if (w4a4.dwd_rows_video) {
    if (w4a4.baked_dwd) {
      if (!w4a4.baked_dwd_rows || !self_contained_nvfp4 || w4a4.dwd_adapter.empty())
        throw std::runtime_error("dwd-adapter-rows video: this NVFP4 checkpoint is not a rows bake with --dwd-adapter given");
      load_dwd_rows(model, l, w4a4.dwd_adapter, linears, true);
    } else {
      if (w4a4.adapter_overlay.empty())
        throw std::runtime_error("dwd-adapter-rows video: needs a pi-H3 adapter overlay on an unquantized INT8/BF16 checkpoint");
      load_dwd_rows(model, l, w4a4.adapter_overlay, linears, false);
    }
  }
  if (!w4a4.split_b46_lora.empty()) {
    if (w4a4.baked_dwd)
      log("dit", "split_b46: skipped on a baked NVFP4 checkpoint (it needs the pre-overlay INT8/BF16 blocks 46..49); use the INT8 path for --pih3-split-b46-lora");
    else if (!w4a4.adapter_overlay.empty()) load_split_b46(model, l, w4a4.split_b46_lora, linears);
    else log("dit", "split_b46: skipped, needs a pi-H3 adapter overlay (--dwd-adapter)");
  }

  Heap scratch;
  void* ref_out_stage = nullptr;
  if (plan.ref_value_bytes > 0) {
    l.values = static_cast<float*>(scratch.alloc(plan.ref_value_bytes));
    l.stage = scratch.alloc(plan.ref_stage_bytes);
    if (plan.ref_factor_bytes > 0) {
      l.factors = scratch.alloc(plan.ref_factor_bytes);
      l.fold_scratch_bytes = std::size_t(64) << 20;
      l.fold_scratch = scratch.alloc(l.fold_scratch_bytes);
    }
    if (plan.offload_refiner) ref_out_stage = scratch.alloc(plan.ref_out_bytes);
  }

  std::size_t refiner_idx = std::size_t(block_count) * 4;
  if (plan.offload_refiner) {
    detail::load_refiner_pinned(model, l, linears, refiner_idx, ref_out_stage);
  } else {
    for (int i = 0; i < refiner_block_count; ++i) {
      const std::string at = "token_refiner.blocks." + std::to_string(i) + ".";
      RefinerBlock& block = w.refiner[i];
      block.norm1 = detail::upload<bf16>(l, at + "norm1.weight", {hidden});
      block.norm2 = detail::upload<bf16>(l, at + "norm2.weight", {hidden});
      block.q_norm = detail::upload<bf16>(l, at + "attn.q_norm.weight", {head_dim});
      block.k_norm = detail::upload<bf16>(l, at + "attn.k_norm.weight", {head_dim});
      for (linear::Weight* weight : {&block.qkv, &block.out, &block.fc1, &block.fc2})
        *weight = detail::load_linear(l, linears[refiner_idx++], Format::bf16);
    }
    w.condition = detail::load_linear(l, linears[refiner_idx++], Format::bf16);
  }
  w.condition.bias = detail::upload<bf16>(l, "condition_proj.bias", {hidden});

  if (scratch.used() > 0) {
    gpu::sync_setup(stream);
    scratch.reset();
    l.values = nullptr, l.stage = nullptr, l.factors = nullptr;
    l.fold_scratch = nullptr, l.fold_scratch_bytes = 0;
  }

  model.heap.align_granularity();
  w.non_block_bytes = model.heap.used();

  stream_dit_blocks(model, l, scratch, checkpoint, self_contained_w4a4, self_contained_nvfp4, w4a4, linears, plan,
                    t_load_start);
  if (overlay_owner && l.overlay_hits > 0) {
    log("adapter_overlay", std::format("applied {} weight overrides from {}", l.overlay_hits,
                                       w4a4.adapter_overlay.filename().string()));
  }
  uploader.drain();
  gpu::sync_setup(stream);
  const os::HostMemInfo mem = os::host_mem_info();
  const bool drop_page_cache =
      mem.total_bytes > 0 &&
      (mem.total_bytes < (std::size_t(48) << 30) || mem.effective_available_bytes() < file.total_bytes() + (std::size_t(16) << 30));
  if (drop_page_cache) {
    file.advise_dontneed();
    os::trim_working_set(std::size_t(256) << 20);
  }
}

void clear_branches(Model& model, bool release_va) noexcept {
  model.graph_cache.reset();
  Weights& w = model.weights;
  w.branch_factors.clear();
  w.branch_block_offset = {};
  w.branch_block_bytes = {};
  w.branch_non_block_bytes = 0;
  for (int i = 0; i < block_count; ++i) {
    w.blocks[i].branch = {};
    w.block_span[i].branch_offset = {};
    w.block_span[i].branch_bytes = {};
  }
  for (RefinerBlock& blk : w.refiner) blk.branch = {};
  w.condition_branch = {};
  model.branch_resident_blocks = block_count;
  model.branch_rebase_buf.clear();
  if (!w.head.basis_in_main_heap && w.head.kind == HeadKind::horizon_basis) {
    w.head.kind = HeadKind::plain;
    w.head.video_basis = {};
    w.head.audio_basis = {};
    w.head.default_final_step_scale = 0.5f;
    w.head.default_steps = 4;
  }
  if (release_va) model.branch_heap.release_va();
  else model.branch_heap.reset();
}

void attach_branches(Model& model, const lora::Stack& stack, cudaStream_t stream) {
  Weights& w = model.weights;
  const auto branch_basis = resolve_branch_basis(stack, w.head, w.has_audio);
  clear_branches(model, false);

  const std::vector<lora::Linear> linears = model::linears();
  const std::size_t block_linear_count = std::size_t(block_count) * 4;
  struct Slice { std::size_t begin = 0, count = 0; };
  std::vector<Slice> slices(linears.size());
  std::vector<std::size_t> linear_bytes(linears.size(), 0);
  bool any_block_branch = false;
  for (std::size_t i = 0; i < linears.size(); ++i) {
    linear_bytes[i] = lora::factor_bytes(stack, lora::Apply::branch, linears[i].key);
    if (i < block_linear_count && linear_bytes[i] > 0) any_block_branch = true;
  }

  PinnedUploader uploader("lora_branch_unpinned");
  std::size_t total_bytes = 0;
  for (std::size_t i = block_linear_count; i < linears.size(); ++i) {
    const std::size_t bytes = linear_bytes[i];
    if (bytes == 0) continue;
    void* mem = model.branch_heap.alloc(bytes, 256);
    std::vector<lora::Factors> factors =
        lora::read_factors(stack, lora::Apply::branch, linears[i].key, mem, stream, &uploader);
    slices[i] = {w.branch_factors.size(), factors.size()};
    w.branch_factors.insert(w.branch_factors.end(), factors.begin(), factors.end());
    total_bytes += bytes;
  }
  if (branch_basis && w.head.has_output_head()) {
    load_basis_head(*branch_basis, model.branch_heap, w.has_audio, w.head, false, stream, &uploader);
  }
  if (model.branch_heap.used() > 0 || any_block_branch) {
    model.branch_heap.align_granularity();
    w.branch_non_block_bytes = model.branch_heap.used();
  }

  if (any_block_branch) {
    const std::size_t gran = model.branch_heap.ensure_granularity();
    if (gran == 0) throw std::runtime_error("model::attach_branches: branch_heap granularity is zero");
    std::size_t total_logical = w.branch_non_block_bytes;
    for (int i = 0; i < block_count; ++i) {
      std::size_t raw = 0;
      for (int j = 0; j < 4; ++j)
        if (const std::size_t lb = linear_bytes[std::size_t(i) * 4 + j]; lb > 0) raw = round_up(raw, std::size_t(256)) + lb;
      total_logical += round_up(raw, gran);
    }
    const int init_resident = std::clamp(model.resident_blocks, 0, block_count);
    for (int i = 0; i < block_count; ++i) {
      model.branch_heap.align_granularity();
      w.branch_block_offset[i] = model.branch_heap.used();
      if (i == init_resident && total_logical > w.branch_non_block_bytes) model.branch_heap.reserve_host(total_logical);
      for (int j = 0; j < 4; ++j) {
        const std::size_t k = std::size_t(i) * 4 + j, bytes = linear_bytes[k];
        if (bytes == 0) continue;
        void* ptr = (i < init_resident) ? model.branch_heap.alloc(bytes, 256) : model.branch_heap.alloc_unmapped(bytes, 256);
        const std::size_t off_in_heap = reinterpret_cast<std::uintptr_t>(ptr) - model.branch_heap.base_address();
        w.block_span[i].branch_offset[j] = off_in_heap - w.branch_block_offset[i];
        w.block_span[i].branch_bytes[j] = bytes;
        auto factors = (i < init_resident)
            ? lora::read_factors(stack, lora::Apply::branch, linears[k].key, ptr, stream, &uploader)
            : lora::read_factors_host(stack, lora::Apply::branch, linears[k].key,
                                      model.branch_heap.host_mut_at(off_in_heap), reinterpret_cast<std::uintptr_t>(ptr), &uploader);
        slices[k] = {w.branch_factors.size(), factors.size()};
        w.branch_factors.insert(w.branch_factors.end(), factors.begin(), factors.end());
        total_bytes += bytes;
      }
      w.branch_block_bytes[i] = model.branch_heap.used() - w.branch_block_offset[i];
    }
    model.branch_heap.align_granularity();
    model.branch_resident_blocks = init_resident;
  }
  uploader.drain();

  std::size_t idx = 0;
  auto span_at = [&](std::size_t k) -> std::span<const lora::Factors> {
    if (slices[k].count == 0) return {};
    return {w.branch_factors.data() + slices[k].begin, slices[k].count};
  };
  std::size_t max_blk_factors = 0;
  for (int i = 0; i < block_count; ++i) {
    std::size_t cnt = 0;
    for (int j = 0; j < 4; ++j) {
      w.blocks[i].branch[j] = span_at(idx++);
      cnt += w.blocks[i].branch[j].size();
    }
    max_blk_factors = std::max(max_blk_factors, cnt);
  }
  model.branch_rebase_buf.reserve(max_blk_factors);
  for (int i = 0; i < refiner_block_count; ++i)
    for (int j = 0; j < 4; ++j) w.refiner[i].branch[j] = span_at(idx++);
  w.condition_branch = span_at(idx++);

  gpu::sync_setup(stream);
  if (!w.branch_factors.empty()) {
    log("lora_branch", std::format("attached {} factor pairs ({:.1f} MiB, mapped={:.1f} MiB)", w.branch_factors.size(),
                                   double(total_bytes) / (1024.0 * 1024.0),
                                   double(model.branch_heap.mapped()) / (1024.0 * 1024.0)));
  }
}

}
