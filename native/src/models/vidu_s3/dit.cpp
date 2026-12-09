#include "models/vidu_s3/dit.h"

#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/duty.h"
#include "core/log.h"
#include "core/parse.h"
#include "core/perf.h"
#include "kernels/norm/norm.h"
#include "models/common/sampler.h"
#include "models/common/vram.h"

#include <algorithm>
#include <array>
#include <format>
#include <limits>
#include <utility>

namespace h3::vidu_s3 {
namespace {

constexpr int k_max_layers = 64;

kernels::RotaryArgs make_rotary_args(const __nv_bfloat16* in, __nv_bfloat16* out, const float* cos_tab,
                                     const float* sin_tab, int tokens, int heads, int head_dim,
                                     kernels::RotaryMode mode) noexcept {
  const int hidden = heads * head_dim;
  kernels::RotaryArgs args{};
  args.in = in;
  args.out = out;
  args.cos = cos_tab;
  args.sin = sin_tab;
  args.tokens = tokens;
  args.heads = heads;
  args.head_dim = head_dim;
  args.in_row_stride = hidden;
  args.in_head_stride = head_dim;
  args.out_row_stride = hidden;
  args.out_head_stride = head_dim;
  args.mode = mode;
  return args;
}

}  // namespace

Dit::~Dit() noexcept { free_vram(nullptr); }

Dit::Dit(Dit&& other) noexcept
    : host_(std::move(other.host_)),
      s_(std::exchange(other.s_, {})),
      weights_arena_(std::move(other.weights_arena_)),
      uploader_(std::move(other.uploader_)) {
  other.clear_graphs();
}

Dit& Dit::operator=(Dit&& other) noexcept {
  if (this != &other) {
    free_vram(nullptr);
    other.clear_graphs();
    host_ = std::move(other.host_);
    s_ = std::exchange(other.s_, {});
    weights_arena_ = std::move(other.weights_arena_);
    uploader_ = std::move(other.uploader_);
  }
  return *this;
}

void Dit::load(const std::filesystem::path& path, const DitLoadOptions& opts, cudaStream_t stream) {
  int dev = opts.device;
  if (dev < 0) CUDA_CHECK(cudaGetDevice(&dev));

  HostWeights next_host = load_host_weights(path, opts);
  const BackboneConfig& cfg = next_host.cfg;
  const int sink = opts.sink_frames > 0 ? opts.sink_frames : cfg.default_sink_frames;
  const int max_f = opts.kv_cache_frames > 0 ? opts.kv_cache_frames : cfg.default_kv_cache_frames;
  const bool want_sink_clean = opts.sink_clean.value_or(cfg.sink_clean);
  H3_CHECK(sink >= 1 && max_f > sink, "vidu_s3::Dit::load: require 1 <= sink_frames < kv_cache_frames");
  H3_CHECK((sink - 1) % cfg.chunk_frames == 0 && (max_f - sink) % cfg.chunk_frames == 0,
             "vidu_s3::Dit::load: sink_frames and kv_cache_frames must align to chunk_frames");
  H3_CHECK(!want_sink_clean || cfg.is_avatar(),
             "vidu_s3::Dit::load: sink_clean is only supported for Avatar models");

  const bool use_sage =
      resolve_sage_attention(opts.attn_backend, cfg.is_avatar(), cfg.head_dim, "vidu_attn_bf16_fallback", "head_dim!=128");
  gpu::DeviceGuard dev_guard(dev);
  const gpu::Facts facts = gpu::read(dev);
  const attn::Path sage_path = gpu::pick(facts, {}).precision.dense;

  free_vram(stream);
  host_ = std::move(next_host);
  s_ = State{
      .device = dev,
      .gpu_facts = facts,
      .sage_path = sage_path,
      .attn_backend = opts.attn_backend,
      .use_sage = use_sage,
      .cuda_graph_enabled = opts.cuda_graph,
      .vram_budget_bytes = opts.vram_budget_bytes,
      .sink_frames = sink,
      .kv_cache_frames = max_f,
      .i0_renoise_t = opts.i0_renoise_t,
      .sink_clean = want_sink_clean,
  };

  if (!opts.defer_upload) ensure_device_weights(0, 0, false, stream);
}

void Dit::load(const std::filesystem::path& path, std::size_t vram_budget_bytes, cudaStream_t stream) {
  DitLoadOptions opts{};
  opts.vram_budget_bytes = vram_budget_bytes;
  load(path, opts, stream);
}

void Dit::set_vram_budget(std::size_t bytes, cudaStream_t stream) {
  if (bytes == s_.vram_budget_bytes) return;
  s_.vram_budget_bytes = bytes;
  if (!s_.has_gpu_weights && weights_arena_.capacity() == 0) return;
  gpu::DeviceGuard dev_guard(s_.device);
  clear_graphs();
  if (s_.has_gpu_weights) gpu::sync_setup(stream);
  if (uploader_) uploader_->drain();
  weights_arena_.release();
  s_.resident_layers = 0;
  s_.ring_slots = 0;
  s_.has_gpu_weights = false;
  if (loaded()) ensure_device_weights(0, 0, false, stream);
}

void Dit::set_attn_backend(AttnBackend backend) {
  if (s_.attn_backend == backend) return;
  const bool next_sage = loaded() ? resolve_sage_attention(backend, host_.cfg.is_avatar(), host_.cfg.head_dim,
                                                           "vidu_attn_bf16_fallback", "head_dim!=128")
                                  : false;
  s_.attn_backend = backend;
  s_.use_sage = next_sage;
  clear_graphs();
}

void Dit::set_cuda_graph(bool enabled) noexcept {
  if (s_.cuda_graph_enabled == enabled) return;
  s_.cuda_graph_enabled = enabled;
  if (!enabled) clear_graphs();
}

void Dit::clear_graphs() noexcept {
  if (s_.device < 0) return;
  if (!graph_cache_.entries.empty() || !graph_cache_.warmed_shapes.empty()) {
    gpu::NothrowDeviceGuard dev_guard(s_.device);
    graph_cache_.clear();
  }
}

void Dit::free_vram(cudaStream_t stream) noexcept {
  if (s_.device < 0) return;
  gpu::NothrowDeviceGuard dev_guard(s_.device);
  graph_cache_.clear();
  if (stream) gpu::drain_teardown(stream);
  if (uploader_) {
    uploader_->drain();
    uploader_->release_gpu();
  }
  weights_arena_.release();
  s_.resident_layers = 0;
  s_.ring_slots = 0;
  s_.has_gpu_weights = false;
}

KvCacheSpec Dit::make_kv_cache_spec(int h_lat, int w_lat, int ref_tokens, int cap_tokens) const {
  H3_CHECK(loaded(), "vidu_s3::Dit::make_kv_cache_spec: model not loaded");
  const BackboneConfig& cfg = host_.cfg;
  KvCacheSpec spec{};
  spec.task = cfg.task;
  spec.layers = cfg.layers;
  spec.hidden = cfg.hidden;
  spec.heads = cfg.heads;
  spec.head_dim = cfg.head_dim;
  spec.h_lat = h_lat;
  spec.w_lat = w_lat;
  spec.chunk_frames = cfg.chunk_frames;
  spec.sink_frames = s_.sink_frames;
  spec.max_frames = s_.kv_cache_frames;
  spec.ref_tokens = ref_tokens;
  spec.cap_tokens = cap_tokens;
  spec.audio_head_tokens = k_head_audio_tokens;
  spec.audio_body_tokens = k_body_audio_tokens;
  spec.has_pending_i0 = cfg.is_avatar() && s_.i0_renoise_t > 0.0f;
  spec.cache_source_kv = cfg.source_step0_only;
  return spec;
}

void Dit::ensure_device_weights(std::size_t fixed_extra_bytes, std::size_t scratch_need_bytes,
                                bool scratch_preallocated, cudaStream_t stream) {
  H3_CHECK(loaded(), "vidu_s3::Dit: model not loaded");
  if (s_.has_gpu_weights) return;
  const BackboneConfig& cfg = host_.cfg;
  const std::size_t slot_bytes = host_.slot_bytes();
  const std::size_t global_bytes = host_.global_layout.total_bytes;

  std::array<std::size_t, k_max_layers> layer_sizes{};
  H3_CHECK(cfg.layers <= k_max_layers, "vidu_s3::Dit: layers exceed k_max_layers");
  for (int i = 0; i < cfg.layers; ++i) {
    layer_sizes[static_cast<std::size_t>(i)] = host_.layer_layouts[static_cast<std::size_t>(i)].total_bytes;
  }

  const std::size_t cap_bytes = s_.vram_budget_bytes > 0 ? s_.vram_budget_bytes : parse::default_vram_budget_bytes();
  const std::size_t owned_bytes = weights_arena_.capacity();
  const std::size_t prealloc_bytes = vram::sat_add(fixed_extra_bytes, scratch_need_bytes);
  const std::size_t cap_avail =
      cap_bytes > 0 ? vram::sat_sub(vram::budget_from_raw(vram::sat_sub(cap_bytes, vram::k_ctx_overhead_bytes)),
                                    vram::sat_add(global_bytes, prealloc_bytes))
                    : std::numeric_limits<std::size_t>::max();
  const std::size_t hw_fixed = scratch_preallocated ? global_bytes : vram::sat_add(global_bytes, prealloc_bytes);
  const std::size_t avail = std::min(vram::usable_bytes_or_fallback(s_.device, owned_bytes, 0, hw_fixed), cap_avail);
  const vram::RingPlan plan = vram::pick_ring_plan(
      avail, std::span<const std::size_t>(layer_sizes.data(), static_cast<std::size_t>(cfg.layers)), slot_bytes, 22.0,
      2.0);

  clear_graphs();
  if (!uploader_) uploader_ = std::make_unique<PinnedUploader>("vidu_dit_upload");

  std::size_t resident_bytes = 0;
  for (int i = 0; i < plan.resident_layers; ++i) resident_bytes += layer_sizes[static_cast<std::size_t>(i)];
  const std::size_t need_bytes = global_bytes + resident_bytes + std::size_t(plan.ring_slots) * slot_bytes;
  if (weights_arena_.capacity() != need_bytes) weights_arena_.resize(need_bytes);

  uploader_->upload(weights_arena_.at(0), host_.global_bytes.data(), host_.global_bytes.size(), stream);

  std::size_t offset = global_bytes;
  for (int layer = 0; layer < plan.resident_layers; ++layer) {
    std::byte* const dst = weights_arena_.at(offset);
    const ByteSource src = host_.store.source(layer);
    if (host_.is_pinned() && !src.file) {
      CUDA_CHECK(cudaMemcpyAsync(dst, src.ptr(), src.bytes, cudaMemcpyHostToDevice, stream));
    } else {
      uploader_->upload(dst, src, stream);
    }
    offset += layer_sizes[static_cast<std::size_t>(layer)];
  }

  s_.resident_layers = plan.resident_layers;
  s_.ring_slots = plan.ring_slots;
  s_.has_gpu_weights = true;

  if (s_.resident_layers == cfg.layers) {
    uploader_->drain();
    uploader_->release_gpu();
  } else {
    perf::state().note("vidu_dit_ring_stream", "vram_budget_streamed");
    log("[tela:perf]",
        std::format("event=vidu_dit_residency resident={}/{} ring_slots={} slot_mb={:.1f}", s_.resident_layers,
                    cfg.layers, s_.ring_slots, static_cast<double>(slot_bytes) / 1048576.0));
  }
}

GlobalWeights Dit::bind_or_measure_global(bool measuring) const noexcept {
  return bind_global_weights(host_.global_layout, measuring ? nullptr : weights_arena_.at(0), measuring);
}

void Dit::visit_layers(bool measuring, cudaStream_t stream, LayerCallback cb) const {
  if (measuring) {
    cb.call(cb.env, 0, bind_layer_weights(host_.layer_layouts[0], nullptr, true));
    if (host_.cfg.is_pro() && host_.cfg.layers > 1) {
      cb.call(cb.env, 1, bind_layer_weights(host_.layer_layouts[1], nullptr, true));
    }
    return;
  }
  const int total_layers = host_.cfg.layers;
  const std::size_t global_bytes = host_.global_layout.total_bytes;
  gpu::PaceWindow pace_window;
  std::size_t res_off = global_bytes;
  if (s_.resident_layers < total_layers) {
    std::size_t res_total = 0;
    for (int i = 0; i < s_.resident_layers; ++i) {
      res_total += host_.layer_layouts[static_cast<std::size_t>(i)].total_bytes;
    }
    std::byte* const ring_base = weights_arena_.at(global_bytes + res_total);
    Pieces tail_pieces;
    tail_pieces.slot_bytes = host_.slot_bytes();
    tail_pieces.copies.assign(host_.pieces.copies.begin() + s_.resident_layers, host_.pieces.copies.end());
    PinnedUploader* ring_up = host_.is_pinned() ? nullptr : uploader_.get();
    Ring ring(tail_pieces, s_.ring_slots, ring_base, stream, ring_up);
    ring.prefetch();
    for (int layer = 0; layer < s_.resident_layers; ++layer) {
      const LayerLayout& ll = host_.layer_layouts[static_cast<std::size_t>(layer)];
      cb.call(cb.env, layer, bind_layer_weights(ll, weights_arena_.at(res_off)));
      res_off += ll.total_bytes;
      gpu::pace(stream);
    }
    for (int layer = s_.resident_layers; layer < total_layers; ++layer) {
      const LayerLayout& ll = host_.layer_layouts[static_cast<std::size_t>(layer)];
      auto guard = ring.lease(layer - s_.resident_layers);
      cb.call(cb.env, layer, bind_layer_weights(ll, guard.ptr));
      guard.release();
      gpu::pace(stream);
    }
    return;
  }
  for (int layer = 0; layer < total_layers; ++layer) {
    const LayerLayout& ll = host_.layer_layouts[static_cast<std::size_t>(layer)];
    cb.call(cb.env, layer, bind_layer_weights(ll, weights_arena_.at(res_off)));
    res_off += ll.total_bytes;
    gpu::pace(stream);
  }
}

void Dit::run_graphed_step_impl(bool steady_kv, const ViduGraphKey& key, cudaStream_t stream, StepCallback body) {
  const BackboneConfig& cfg = host_.cfg;
  const bool streamed = s_.resident_layers < cfg.layers;
  const bool allow_graph =
      s_.cuda_graph_enabled && !streamed && !cfg.is_pro() && steady_kv && stream != nullptr && !gpu::is_paced();
  if (!allow_graph) {
    const char* reason = !s_.cuda_graph_enabled ? "disabled"
                         : gpu::is_paced()      ? "gpu_limit"
                         : streamed             ? "streamed"
                         : cfg.is_pro()         ? "moe"
                         : !steady_kv           ? "warming_kv"
                                                : "default_stream";
    perf::state().cuda_graph.record_off(reason);
    body.call(body.env);
    return;
  }
  if (!graph_cache_.is_warmed(key.shape)) {
    body.call(body.env);
    graph_cache_.mark_warmed(key.shape);
    return;
  }
  const model::GraphCaptureResult res =
      model::capture_or_replay(graph_cache_, key, stream, [&] { body.call(body.env); });
  if (res.status == model::GraphReplay::hit) {
    perf::state().cuda_graph.record_replay();
  } else if (res.status == model::GraphReplay::captured) {
    perf::state().cuda_graph.record_capture();
  } else {
    perf::state().cuda_graph.record_off("capture_failed", true);
    body.call(body.env);
  }
}

void Dit::embed_refs(nn::Ctx& ctx, const GlobalWeights& gw, std::span<const RefLatentView> refs, int n_ref,
                     __nv_bfloat16* out, cudaStream_t stream) const {
  auto rcat_sc = ctx.scope();
  const BackboneConfig& cfg = host_.cfg;
  const __nv_bfloat16* ref_ptr = refs[0].data;
  nn::Tensor<__nv_bfloat16> ref_cat;
  if (refs.size() > 1) {
    ref_cat = ctx.alloc<__nv_bfloat16>(n_ref, cfg.video_channels);
    if (!ctx.is_measuring()) {
      std::size_t off = 0;
      for (const RefLatentView& r : refs) {
        const std::size_t elems = static_cast<std::size_t>(r.height) * static_cast<std::size_t>(r.width) *
                                  static_cast<std::size_t>(cfg.video_channels);
        gpu::copy_d2d(ref_cat.data + off, r.data, elems * sizeof(__nv_bfloat16), stream);
        off += elems;
      }
    }
    ref_ptr = ref_cat.data;
  }
  run_embed_norm(ctx, gw.patch_linear, gw.patch_norm, ref_ptr, n_ref, cfg.hidden, out, stream);
}

void Dit::project_qkv(nn::Ctx& ctx, const LinearSlot& qkv_slot, const __nv_bfloat16* x, const __nv_bfloat16* scale,
                      const __nv_bfloat16* q_norm, const __nv_bfloat16* k_norm, int tokens, __nv_bfloat16* q_out,
                      __nv_bfloat16* k_out, __nv_bfloat16* v_out, cudaStream_t stream) const {
  const BackboneConfig& cfg = host_.cfg;
  auto qsc = ctx.scope();
  auto mod = ctx.alloc<__nv_bfloat16>(tokens, cfg.hidden);
  auto qkv = ctx.alloc<__nv_bfloat16>(tokens, 3 * cfg.hidden);
  if (!ctx.is_measuring()) kernels::adaln4_modulate(x, scale, tokens, cfg.hidden, k_rms_eps, mod.data, stream);
  run_linear(ctx, qkv_slot, mod.data, tokens, qkv.data, stream);
  if (!ctx.is_measuring()) {
    split_qkv_norm(qkv.data, q_norm, k_norm, tokens, cfg.heads, cfg.head_dim, cfg.rms_weight_in_bf16, q_out, k_out,
                   v_out, stream);
  }
}

void Dit::attend_and_project(nn::Ctx& ctx, const LinearSlot& proj, __nv_bfloat16* q, __nv_bfloat16* k,
                             const __nv_bfloat16* v, int q_rows, int kv_rows, __nv_bfloat16* h,
                             const __nv_bfloat16* gate, cudaStream_t stream) const {
  const BackboneConfig& cfg = host_.cfg;
  auto sc = ctx.scope();
  auto aout = ctx.alloc<__nv_bfloat16>(q_rows, cfg.hidden);
  auto pout = ctx.alloc<__nv_bfloat16>(q_rows, cfg.hidden);
  attend_qkv(ctx, q, k, v, q_rows, kv_rows, cfg.heads, cfg.head_dim, s_.use_sage, gpu::device(s_.gpu_facts),
             s_.sage_path, aout.data, stream);
  run_linear(ctx, proj, aout.data, q_rows, pout.data, stream);
  if (!ctx.is_measuring()) kernels::adaln4_residual(h, pout.data, gate, q_rows, cfg.hidden, k_rms_eps, stream);
}

void Dit::run_final_head(nn::Ctx& ctx, const GlobalWeights& gw, const __nv_bfloat16* h, int t_idx, int tokens,
                         __nv_bfloat16* vel_out, cudaStream_t stream) const {
  const int hidden = host_.cfg.hidden;
  auto fsc = ctx.scope();
  auto final_in = ctx.alloc<__nv_bfloat16>(tokens, hidden);
  if (!ctx.is_measuring()) {
    const __nv_bfloat16* fscale = gw.final_scale + static_cast<std::size_t>(t_idx) * static_cast<std::size_t>(hidden);
    kernels::adaln4_modulate(h, fscale, tokens, hidden, k_rms_eps, final_in.data, stream);
  }
  run_linear(ctx, gw.final_linear, final_in.data, tokens, vel_out, stream);
}

ViduGraphKey Dit::make_graph_key(const nn::Ctx& ctx, const KvCache& kv_cache, int frames, int h_lat, int w_lat,
                                 int kv_rows, int text_rows, int ref_rows, int source_rows, int audio_rows,
                                 int hist_audio_tokens, int t_idx, bool update_cache, const void* x_in,
                                 const void* x_out, const void* source, cudaStream_t run_stream) const noexcept {
  const BackboneConfig& cfg = host_.cfg;
  return ViduGraphKey{
      .shape =
          {
              .device = s_.device,
              .task = static_cast<int>(cfg.task),
              .variant = static_cast<int>(cfg.variant),
              .weight_kind = static_cast<int>(cfg.weight_kind),
              .attn_path = s_.use_sage ? static_cast<int>(s_.sage_path) : -1,
              .h_lat = h_lat,
              .w_lat = w_lat,
              .frames = frames,
              .sink_frames = s_.sink_frames,
              .max_frames = s_.kv_cache_frames,
              .q_rows = frames * h_lat * w_lat,
              .kv_rows = kv_rows,
              .text_rows = text_rows,
              .ref_rows = ref_rows,
              .source_rows = source_rows,
              .audio_rows = audio_rows,
              .hidden = cfg.hidden,
              .num_layers = cfg.layers,
          },
      .stream = reinterpret_cast<std::uintptr_t>(run_stream),
      .arena_ptr = reinterpret_cast<std::uintptr_t>(ctx.scratch.base) + ctx.scratch.offset,
      .weights_ptr = reinterpret_cast<std::uintptr_t>(weights_arena_.at(0)),
      .kv_cache_ptr = kv_cache.base_addr(),
      .x_in_ptr = reinterpret_cast<std::uintptr_t>(x_in),
      .x_out_ptr = reinterpret_cast<std::uintptr_t>(x_out),
      .source_ptr = reinterpret_cast<std::uintptr_t>(source),
      .arena_bytes = ctx.scratch.limit - ctx.scratch.offset,
      .weights_hash = host_.weights_hash,
      .spec_ref_tokens = kv_cache.spec().ref_tokens,
      .spec_cap_tokens = kv_cache.spec().cap_tokens,
      .spec_flags = (kv_cache.spec().has_pending_i0 ? 1 : 0) | (kv_cache.spec().cache_source_kv ? 2 : 0),
      .hist_audio_tokens = hist_audio_tokens,
      .step_idx = t_idx,
      .kv_write_slot = kv_cache.next_video_write_frame(frames),
      .kv_commit = update_cache,
  };
}

void Dit::append_kv(const __nv_bfloat16* k_src, const __nv_bfloat16* v_src, int rows, int hidden, __nv_bfloat16* dst_k,
                    __nv_bfloat16* dst_v, std::size_t& off, cudaStream_t stream) {
  if (rows <= 0) return;
  const std::size_t elems = static_cast<std::size_t>(rows) * static_cast<std::size_t>(hidden);
  gpu::copy_d2d(dst_k + off, k_src, elems * sizeof(__nv_bfloat16), stream);
  gpu::copy_d2d(dst_v + off, v_src, elems * sizeof(__nv_bfloat16), stream);
  off += elems;
}

void Dit::split_qkv_norm(const __nv_bfloat16* qkv, const __nv_bfloat16* q_w, const __nv_bfloat16* k_w, int tokens,
                         int heads, int head_dim, bool weight_in_bf16, __nv_bfloat16* q_out, __nv_bfloat16* k_out,
                         __nv_bfloat16* v_out, cudaStream_t stream) {
  kernels::split_qkv_norm_v_extract(
      {
          .qkv = qkv,
          .q_weight = q_w,
          .k_weight = k_w,
          .q_out = q_out,
          .k_out = k_out,
          .v_out = v_out,
          .tokens = tokens,
          .heads = heads,
          .head_dim = head_dim,
          .eps = k_rms_eps,
          .weight_in_bf16 = weight_in_bf16,
      },
      stream);
}

void Dit::apply_video_rope(const __nv_bfloat16* in, __nv_bfloat16* out, const float* cos_tab, const float* sin_tab,
                           int tokens, int heads, int head_dim, kernels::RotaryMode mode, cudaStream_t stream) {
  kernels::RotaryArgs args = make_rotary_args(in, out, cos_tab, sin_tab, tokens, heads, head_dim, mode);
  args.widths[0] = head_dim / 4;
  args.widths[1] = (3 * head_dim) / 8;
  args.widths[2] = (3 * head_dim) / 8;
  args.axis_count = 3;
  args.broadcast = false;
  kernels::apply_rotary(args, stream);
}

void Dit::apply_temporal_rope(const __nv_bfloat16* in, __nv_bfloat16* out, const float* cos_tab, const float* sin_tab,
                              int tokens, int heads, int head_dim, int rotary_dim, bool broadcast,
                              kernels::RotaryMode mode, cudaStream_t stream) {
  kernels::RotaryArgs args = make_rotary_args(in, out, cos_tab, sin_tab, tokens, heads, head_dim, mode);
  args.widths[0] = rotary_dim;
  args.axis_count = 1;
  args.broadcast = broadcast;
  kernels::apply_rotary(args, stream);
}

void Dit::run_embed_norm(nn::Ctx& c, const LinearSlot& lin, const __nv_bfloat16* norm_w, const __nv_bfloat16* x,
                         int rows, int hidden, __nv_bfloat16* out, cudaStream_t stream) {
  auto sc = c.scope();
  auto tmp = c.alloc<__nv_bfloat16>(rows, hidden);
  run_linear(c, lin, x, rows, tmp.data, stream);
  if (!c.is_measuring()) norm::rms_norm(tmp.data, norm_w, rows, hidden, k_rms_eps, out, stream);
}

void Dit::run_mlp_residual(nn::Ctx& c, const LinearSlot& fc1, const LinearSlot& fc2, bool gelu, __nv_bfloat16* h,
                           const __nv_bfloat16* scale, const __nv_bfloat16* gate, int rows, int hidden,
                           cudaStream_t stream) {
  auto sc = c.scope();
  auto mod = c.alloc<__nv_bfloat16>(rows, hidden);
  auto out = c.alloc<__nv_bfloat16>(rows, hidden);
  if (!c.is_measuring()) kernels::adaln4_modulate(h, scale, rows, hidden, k_rms_eps, mod.data, stream);
  if (gelu) run_gelu_mlp(c, fc1, fc2, mod.data, rows, out.data, stream);
  else run_gated_mlp(c, fc1, fc2, mod.data, rows, out.data, stream);
  if (!c.is_measuring()) kernels::adaln4_residual(h, out.data, gate, rows, hidden, k_rms_eps, stream);
}

void Dit::run_x_mlp(nn::Ctx& c, const LayerWeights& lw, bool is_pro, const __nv_bfloat16* x, int rows,
                    __nv_bfloat16* y, cudaStream_t stream) {
  if (lw.x_moe.present()) {
    run_moe_ffn(c, lw.x_moe, x, rows, y, stream);
  } else if (is_pro) {
    run_gelu_mlp(c, lw.x_fc1, lw.x_fc2, x, rows, y, stream);
  } else {
    run_gated_mlp(c, lw.x_fc1, lw.x_fc2, x, rows, y, stream);
  }
}

void Dit::run_x_mlp_residual(nn::Ctx& c, const LayerWeights& lw, bool is_pro, __nv_bfloat16* h,
                             const __nv_bfloat16* scale, const __nv_bfloat16* gate, int rows, int hidden,
                             cudaStream_t stream) {
  auto sc = c.scope();
  auto mod = c.alloc<__nv_bfloat16>(rows, hidden);
  auto out = c.alloc<__nv_bfloat16>(rows, hidden);
  if (!c.is_measuring()) kernels::adaln4_modulate(h, scale, rows, hidden, k_rms_eps, mod.data, stream);
  run_x_mlp(c, lw, is_pro, mod.data, rows, out.data, stream);
  if (!c.is_measuring()) kernels::adaln4_residual(h, out.data, gate, rows, hidden, k_rms_eps, stream);
}

void Dit::build_grid_list(std::span<const RefLatentView> refs, kernels::GridList& out, int& total_tokens) {
  H3_CHECK(static_cast<int>(refs.size()) <= kernels::k_max_rope_grids, "vidu_s3::Dit: too many reference latents");
  out = {};
  total_tokens = 0;
  for (const RefLatentView& r : refs) {
    H3_CHECK(r.height > 0 && r.width > 0, "vidu_s3::Dit: non-positive reference grid");
    out.items[out.count++] = {1, r.height, r.width};
    total_tokens += r.height * r.width;
  }
}

void Dit::euler_update_f32(nn::Ctx& c, float* x_f32, const __nv_bfloat16* vel_bf16, int rows, int cols, float dt,
                           cudaStream_t stream) {
  auto sc = c.scope();
  auto vel_f32 = c.alloc<float>(rows, cols);
  if (c.is_measuring()) return;
  const std::size_t count = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
  norm::bf16_to_f32(vel_bf16, vel_f32.data, count, stream);
  model::steps::linear(x_f32, vel_f32.data, nullptr, nullptr, nullptr, count, {.c_x = 1.0f, .w0 = dt}, stream);
}

}  // namespace h3::vidu_s3
