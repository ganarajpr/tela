#include "models/vidu_s3/kv_cache.h"

#include "core/check.h"
#include "core/cuda_raii.h"
#include "nn/ctx.h"

#include <limits>
#include <string>
#include <utility>

namespace h3::vidu_s3 {
namespace {

constexpr std::size_t k_align_bytes = 256;

std::size_t checked_mul(std::size_t a, std::size_t b, const char* what) {
  H3_CHECK(a == 0 || b <= std::numeric_limits<std::size_t>::max() / a, std::string(what) + ": byte size overflow");
  return a * b;
}

std::size_t checked_add(std::size_t a, std::size_t b, const char* what) {
  H3_CHECK(a <= std::numeric_limits<std::size_t>::max() - b, std::string(what) + ": byte size overflow");
  return a + b;
}

std::size_t checked_round_up(std::size_t v, const char* what) {
  const std::size_t rem = v % k_align_bytes;
  if (rem == 0) return v;
  return checked_add(v, k_align_bytes - rem, what);
}

std::size_t matrix_bf16_bytes(int rows, int cols, const char* what) {
  if (rows <= 0 || cols <= 0) return 0;
  return checked_mul(checked_mul(static_cast<std::size_t>(rows), static_cast<std::size_t>(cols), what),
                     sizeof(__nv_bfloat16), what);
}

void validate_spec(const KvCacheSpec& spec) {
  H3_CHECK(spec.layers > 0 && spec.hidden > 0 && spec.heads > 0 && spec.head_dim > 0,
             "vidu_s3::KvCache: non-positive model dims");
  H3_CHECK(spec.heads * spec.head_dim == spec.hidden, "vidu_s3::KvCache: heads * head_dim != hidden");
  H3_CHECK(spec.h_lat > 0 && spec.w_lat > 0, "vidu_s3::KvCache: non-positive latent grid");
  H3_CHECK(spec.chunk_frames > 0, "vidu_s3::KvCache: non-positive chunk_frames");
  H3_CHECK(spec.sink_frames >= 1 && spec.max_frames > spec.sink_frames,
             "vidu_s3::KvCache: require 1 <= sink_frames < max_frames");
  H3_CHECK((spec.sink_frames - 1) % spec.chunk_frames == 0 &&
                 (spec.max_frames - spec.sink_frames) % spec.chunk_frames == 0,
             "vidu_s3::KvCache: sink_frames and window_frames must align to chunk_frames");
  H3_CHECK(spec.ref_tokens >= 0 && spec.cap_tokens >= 0, "vidu_s3::KvCache: negative ref or cap tokens");
  if (spec.task == Task::avatar) {
    H3_CHECK(spec.audio_head_tokens > 0 && spec.audio_body_tokens > 0,
               "vidu_s3::KvCache: non-positive avatar audio token counts");
  }
}

void rolling_append_kv(__nv_bfloat16* dst_k, __nv_bfloat16* dst_v, const __nv_bfloat16* src_k,
                       const __nv_bfloat16* src_v, int cur_units, int in_units, int max_units, int sink_units,
                       std::size_t unit_elems, __nv_bfloat16* bounce_k, __nv_bfloat16* bounce_v, cudaStream_t stream) {
  const std::size_t in_bytes = static_cast<std::size_t>(in_units) * unit_elems * sizeof(__nv_bfloat16);
  if (cur_units + in_units <= max_units) {
    const std::size_t dst_off = static_cast<std::size_t>(cur_units) * unit_elems;
    gpu::copy_d2d(dst_k + dst_off, src_k, in_bytes, stream);
    gpu::copy_d2d(dst_v + dst_off, src_v, in_bytes, stream);
    return;
  }
  const int keep_units = (max_units - sink_units) - in_units;
  const std::size_t sink_off = static_cast<std::size_t>(sink_units) * unit_elems;
  const std::size_t shift_elems = static_cast<std::size_t>(in_units) * unit_elems;
  if (keep_units > 0) {
    H3_CHECK(bounce_k != nullptr && bounce_v != nullptr, "vidu_s3::KvCache: null bounce buffer for rolling shift");
    const std::size_t keep_bytes = static_cast<std::size_t>(keep_units) * unit_elems * sizeof(__nv_bfloat16);
    gpu::copy_d2d(bounce_k, dst_k + sink_off + shift_elems, keep_bytes, stream);
    gpu::copy_d2d(dst_k + sink_off, bounce_k, keep_bytes, stream);
    gpu::copy_d2d(bounce_v, dst_v + sink_off + shift_elems, keep_bytes, stream);
    gpu::copy_d2d(dst_v + sink_off, bounce_v, keep_bytes, stream);
  }
  const std::size_t tail_off = sink_off + static_cast<std::size_t>(keep_units) * unit_elems;
  gpu::copy_d2d(dst_k + tail_off, src_k, in_bytes, stream);
  gpu::copy_d2d(dst_v + tail_off, src_v, in_bytes, stream);
}

}  // namespace

KvCache::~KvCache() noexcept { free_vram(); }

KvCache::KvCache(KvCache&& other) noexcept
    : spec_(other.spec_),
      off_(other.off_),
      device_(other.device_),
      arena_(std::move(other.arena_)),
      s_(std::exchange(other.s_, {})) {}

KvCache& KvCache::operator=(KvCache&& other) noexcept {
  if (this != &other) {
    free_vram();
    spec_ = other.spec_;
    off_ = other.off_;
    device_ = other.device_;
    arena_ = std::move(other.arena_);
    s_ = std::exchange(other.s_, {});
  }
  return *this;
}

KvCache::LayerOffsets KvCache::compute_layout(const KvCacheSpec& spec, std::size_t& total_bytes) {
  validate_spec(spec);
  constexpr const char* k_tag = "vidu_s3::KvCache";
  const std::size_t ft = checked_mul(static_cast<std::size_t>(spec.h_lat), static_cast<std::size_t>(spec.w_lat), k_tag);
  const std::size_t video_rows = checked_mul(static_cast<std::size_t>(spec.max_frames), ft, k_tag);
  H3_CHECK(video_rows <= static_cast<std::size_t>(std::numeric_limits<int>::max()),
             "vidu_s3::KvCache: video token count overflow");

  LayerOffsets lo{};
  std::size_t cursor = 0;
  auto alloc_region = [&](std::size_t bytes) -> std::size_t {
    if (bytes == 0) return 0;
    cursor = checked_round_up(cursor, k_tag);
    const std::size_t start = cursor;
    cursor = checked_add(cursor, bytes, k_tag);
    return start;
  };

  const std::size_t video_bytes = matrix_bf16_bytes(static_cast<int>(video_rows), spec.hidden, k_tag);
  lo.video_k = alloc_region(video_bytes);
  lo.video_v = alloc_region(video_bytes);

  const std::size_t ref_bytes = matrix_bf16_bytes(spec.ref_tokens, spec.hidden, k_tag);
  lo.ref_k = alloc_region(ref_bytes);
  lo.ref_v = alloc_region(ref_bytes);

  const std::size_t cap_bytes = matrix_bf16_bytes(spec.cap_tokens, spec.hidden, k_tag);
  lo.cap_k = alloc_region(cap_bytes);
  lo.cap_v = alloc_region(cap_bytes);

  if (spec.task == Task::editing && spec.cache_source_kv) {
    const std::size_t src_bytes = matrix_bf16_bytes(static_cast<int>(ft), spec.hidden, k_tag);
    lo.source_k = alloc_region(src_bytes);
    lo.source_v = alloc_region(src_bytes);
  }

  if (spec.task == Task::avatar) {
    const std::size_t a_hist_bytes = matrix_bf16_bytes(spec.max_audio_tokens(), spec.hidden, k_tag);
    lo.audio_hist_k = alloc_region(a_hist_bytes);
    lo.audio_hist_v = alloc_region(a_hist_bytes);

    const std::size_t a_cur_bytes = matrix_bf16_bytes(spec.max_cur_audio_tokens(), spec.hidden, k_tag);
    lo.audio_cur_k = alloc_region(a_cur_bytes);
    lo.audio_cur_v = alloc_region(a_cur_bytes);
    lo.audio_raw_k = alloc_region(a_cur_bytes);

    if (spec.has_pending_i0) {
      const std::size_t i0_bytes = matrix_bf16_bytes(static_cast<int>(ft), spec.hidden, k_tag);
      lo.pending_i0_k = alloc_region(i0_bytes);
      lo.pending_i0_v = alloc_region(i0_bytes);
    }
  }

  lo.stride_bytes = checked_round_up(cursor, k_tag);
  total_bytes = checked_mul(lo.stride_bytes, static_cast<std::size_t>(spec.layers), k_tag);
  return lo;
}

std::size_t KvCache::vram_bytes(const KvCacheSpec& spec) {
  std::size_t total = 0;
  (void)compute_layout(spec, total);
  return total;
}

void KvCache::allocate(const KvCacheSpec& spec, int device) {
  std::size_t total_bytes = 0;
  const LayerOffsets layout = compute_layout(spec, total_bytes);
  int dev = device;
  if (dev < 0) CUDA_CHECK(cudaGetDevice(&dev));

  if (allocated() && device_ == dev && spec_ == spec && arena_.capacity() >= total_bytes) {
    reset();
    return;
  }

  free_vram();
  gpu::DeviceGuard dev_guard(dev);
  Arena next;
  next.resize(total_bytes);
  spec_ = spec;
  off_ = layout;
  device_ = dev;
  arena_ = std::move(next);
  reset();
}

void KvCache::reset() noexcept {
  s_ = {};
  s_.cur_ref_tokens = spec_.ref_tokens;
  s_.cur_cap_tokens = spec_.cap_tokens;
}

void KvCache::free_vram() noexcept {
  if (arena_.capacity() > 0) {
    gpu::NothrowDeviceGuard dev_guard(device_);
    arena_.release();
  }
  spec_ = {};
  off_ = {};
  reset();
}

std::byte* KvCache::layer_base(int layer) const {
  H3_CHECK(allocated(), "vidu_s3::KvCache: cache not allocated");
  H3_CHECK(layer >= 0 && layer < spec_.layers, "vidu_s3::KvCache: layer index out of bounds");
  return arena_.at(static_cast<std::size_t>(layer) * off_.stride_bytes);
}

KvSlice KvCache::video_sink(int layer) const {
  std::byte* base = layer_base(layer);
  const int rows = sink_frames_filled() * spec_.frame_tokens();
  return {reinterpret_cast<__nv_bfloat16*>(base + off_.video_k),
          reinterpret_cast<__nv_bfloat16*>(base + off_.video_v), rows};
}

KvSlice KvCache::video_window(int layer) const {
  std::byte* base = layer_base(layer);
  const std::size_t sink_elems =
      static_cast<std::size_t>(spec_.sink_frames) * static_cast<std::size_t>(spec_.frame_tokens()) *
      static_cast<std::size_t>(spec_.hidden);
  const int rows = window_frames_filled() * spec_.frame_tokens();
  return {reinterpret_cast<__nv_bfloat16*>(base + off_.video_k) + sink_elems,
          reinterpret_cast<__nv_bfloat16*>(base + off_.video_v) + sink_elems, rows};
}

KvSlice KvCache::video_history(int layer) const {
  std::byte* base = layer_base(layer);
  const int rows = s_.video_frames * spec_.frame_tokens();
  return {reinterpret_cast<__nv_bfloat16*>(base + off_.video_k),
          reinterpret_cast<__nv_bfloat16*>(base + off_.video_v), rows};
}

KvSlice KvCache::ref_kv(int layer) const {
  if (s_.cur_ref_tokens == 0 || spec_.ref_tokens == 0) return {};
  std::byte* base = layer_base(layer);
  return {reinterpret_cast<__nv_bfloat16*>(base + off_.ref_k),
          reinterpret_cast<__nv_bfloat16*>(base + off_.ref_v), s_.cur_ref_tokens};
}

KvSlice KvCache::cap_kv(int layer) const {
  if (s_.cur_cap_tokens == 0 || spec_.cap_tokens == 0) return {};
  std::byte* base = layer_base(layer);
  return {reinterpret_cast<__nv_bfloat16*>(base + off_.cap_k),
          reinterpret_cast<__nv_bfloat16*>(base + off_.cap_v), s_.cur_cap_tokens};
}

KvSlice KvCache::source_kv(int layer) const {
  if (spec_.task != Task::editing || !spec_.cache_source_kv) return {};
  std::byte* base = layer_base(layer);
  return {reinterpret_cast<__nv_bfloat16*>(base + off_.source_k),
          reinterpret_cast<__nv_bfloat16*>(base + off_.source_v), spec_.frame_tokens()};
}

KvSlice KvCache::audio_history(int layer) const {
  if (spec_.task != Task::avatar) return {};
  std::byte* base = layer_base(layer);
  return {reinterpret_cast<__nv_bfloat16*>(base + off_.audio_hist_k),
          reinterpret_cast<__nv_bfloat16*>(base + off_.audio_hist_v), s_.audio_tokens};
}

KvSlice KvCache::audio_cur(int layer) const {
  if (spec_.task != Task::avatar) return {};
  std::byte* base = layer_base(layer);
  return {reinterpret_cast<__nv_bfloat16*>(base + off_.audio_cur_k),
          reinterpret_cast<__nv_bfloat16*>(base + off_.audio_cur_v), s_.cur_audio_tokens};
}

__nv_bfloat16* KvCache::audio_raw_k(int layer) const {
  if (spec_.task != Task::avatar) return nullptr;
  return reinterpret_cast<__nv_bfloat16*>(layer_base(layer) + off_.audio_raw_k);
}

KvSlice KvCache::pending_i0(int layer) const {
  if (spec_.task != Task::avatar || !spec_.has_pending_i0) return {};
  std::byte* base = layer_base(layer);
  return {reinterpret_cast<__nv_bfloat16*>(base + off_.pending_i0_k),
          reinterpret_cast<__nv_bfloat16*>(base + off_.pending_i0_v), spec_.frame_tokens()};
}

void KvCache::write_video_layer(int layer, const __nv_bfloat16* k_src, const __nv_bfloat16* v_src, int frames,
                                __nv_bfloat16* bounce_k, __nv_bfloat16* bounce_v, cudaStream_t stream) {
  H3_CHECK(frames > 0 && frames <= spec_.window_frames(), "vidu_s3::KvCache::write_video_layer: invalid frames");
  H3_CHECK(k_src != nullptr && v_src != nullptr, "vidu_s3::KvCache::write_video_layer: null source");
  if (s_.video_frames + frames > spec_.max_frames) {
    H3_CHECK(s_.video_frames == spec_.max_frames && frames == spec_.chunk_frames,
               "vidu_s3::KvCache::write_video_layer: rolling eviction requires full window and chunk_frames write");
  }
  gpu::DeviceGuard dg(device_);
  std::byte* base = layer_base(layer);
  const std::size_t frame_elems =
      static_cast<std::size_t>(spec_.frame_tokens()) * static_cast<std::size_t>(spec_.hidden);
  rolling_append_kv(reinterpret_cast<__nv_bfloat16*>(base + off_.video_k),
                    reinterpret_cast<__nv_bfloat16*>(base + off_.video_v), k_src, v_src, s_.video_frames, frames,
                    spec_.max_frames, spec_.sink_frames, frame_elems, bounce_k, bounce_v, stream);
}

void KvCache::write_pending_i0_layer(int layer, const __nv_bfloat16* k_src, const __nv_bfloat16* v_src,
                                     cudaStream_t stream) {
  H3_CHECK(spec_.task == Task::avatar && spec_.has_pending_i0,
             "vidu_s3::KvCache::write_pending_i0_layer: pending_i0 not allocated");
  H3_CHECK(k_src != nullptr && v_src != nullptr, "vidu_s3::KvCache::write_pending_i0_layer: null source");
  gpu::DeviceGuard dg(device_);
  const KvSlice dst = pending_i0(layer);
  const std::size_t bytes =
      static_cast<std::size_t>(spec_.frame_tokens()) * static_cast<std::size_t>(spec_.hidden) * sizeof(__nv_bfloat16);
  gpu::copy_d2d(dst.k, k_src, bytes, stream);
  gpu::copy_d2d(dst.v, v_src, bytes, stream);
}

void KvCache::commit_video(int frames) noexcept {
  s_.video_frames = std::min(s_.video_frames + frames, spec_.max_frames);
  ++s_.chunk_index;
  s_.source_frame_idx = -1;
}

void KvCache::apply_pending_i0(cudaStream_t stream) {
  if (!s_.pending_i0_ready) return;
  H3_CHECK(allocated() && spec_.has_pending_i0 && s_.video_frames >= 1,
             "vidu_s3::KvCache::apply_pending_i0: invalid state");
  gpu::DeviceGuard dg(device_);
  const std::size_t bytes =
      static_cast<std::size_t>(spec_.frame_tokens()) * static_cast<std::size_t>(spec_.hidden) * sizeof(__nv_bfloat16);
  for (int layer = 0; layer < spec_.layers; ++layer) {
    std::byte* base = layer_base(layer);
    const KvSlice src = pending_i0(layer);
    gpu::copy_d2d(base + off_.video_k, src.k, bytes, stream);
    gpu::copy_d2d(base + off_.video_v, src.v, bytes, stream);
  }
  s_.pending_i0_ready = false;
}

nn::Tensor<__nv_bfloat16> KvCache::alloc_audio_bounce(nn::Ctx& ctx, const KvCacheSpec& spec, int incoming_tokens) {
  const int keep_audio = spec.audio_window_tokens() - incoming_tokens;
  return keep_audio > 0 ? ctx.alloc<__nv_bfloat16>(keep_audio, spec.hidden) : nn::Tensor<__nv_bfloat16>{};
}

void KvCache::commit_avatar_audio(nn::Ctx& ctx, cudaStream_t stream) {
  H3_CHECK(spec_.task == Task::avatar && s_.cur_audio_tokens > 0,
             "vidu_s3::KvCache::commit_avatar_audio: no current audio tokens");
  const int incoming = s_.cur_audio_tokens;
  const int max_audio = spec_.max_audio_tokens();
  const int sink_audio = spec_.audio_sink_tokens();
  const bool evict = (s_.audio_tokens + incoming > max_audio);

  auto sc = ctx.scope();
  nn::Tensor<__nv_bfloat16> bounce;
  if (evict) bounce = alloc_audio_bounce(ctx, spec_, incoming);
  if (ctx.is_measuring()) return;
  if (evict) {
    H3_CHECK(s_.audio_tokens == max_audio && incoming == spec_.audio_body_tokens,
               "vidu_s3::KvCache::commit_avatar_audio: audio eviction requires full window and body chunk");
  }
  gpu::DeviceGuard dg(device_);
  const std::size_t hidden = static_cast<std::size_t>(spec_.hidden);
  for (int layer = 0; layer < spec_.layers; ++layer) {
    std::byte* base = layer_base(layer);
    rolling_append_kv(reinterpret_cast<__nv_bfloat16*>(base + off_.audio_hist_k),
                      reinterpret_cast<__nv_bfloat16*>(base + off_.audio_hist_v),
                      reinterpret_cast<const __nv_bfloat16*>(base + off_.audio_raw_k),
                      reinterpret_cast<const __nv_bfloat16*>(base + off_.audio_cur_v), s_.audio_tokens, incoming,
                      max_audio, sink_audio, hidden, bounce.data, bounce.data, stream);
  }
  s_.audio_tokens = std::min(s_.audio_tokens + incoming, max_audio);
}

void KvCache::set_cur_audio_tokens(int tokens) {
  H3_CHECK(spec_.task == Task::avatar, "vidu_s3::KvCache::set_cur_audio_tokens: not an avatar cache");
  H3_CHECK(tokens > 0 && tokens <= spec_.max_cur_audio_tokens(),
             "vidu_s3::KvCache::set_cur_audio_tokens: token count out of bounds");
  s_.cur_audio_tokens = tokens;
}

void KvCache::set_cur_ref_tokens(int tokens) {
  H3_CHECK(tokens >= 0 && tokens <= spec_.ref_tokens,
             "vidu_s3::KvCache::set_cur_ref_tokens: token count out of bounds");
  s_.cur_ref_tokens = tokens;
}

void KvCache::set_cur_cap_tokens(int tokens) {
  H3_CHECK(tokens >= 0 && tokens <= spec_.cap_tokens,
             "vidu_s3::KvCache::set_cur_cap_tokens: token count out of bounds");
  s_.cur_cap_tokens = tokens;
}

}  // namespace h3::vidu_s3
