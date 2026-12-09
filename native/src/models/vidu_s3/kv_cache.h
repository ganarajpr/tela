#pragma once

#include "core/arena.h"
#include "models/vidu_s3/config.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace h3::nn {
struct Ctx;
}

namespace h3::vidu_s3 {

struct KvCacheSpec {
  Task task = Task::editing;
  int layers = 0;
  int hidden = 0;
  int heads = 0;
  int head_dim = 0;
  int h_lat = 0;
  int w_lat = 0;
  int chunk_frames = 1;
  int sink_frames = 1;
  int max_frames = 7;
  int ref_tokens = 0;
  int cap_tokens = 0;
  int audio_head_tokens = 8;
  int audio_body_tokens = 25;
  bool has_pending_i0 = false;
  bool cache_source_kv = false;

  constexpr int frame_tokens() const noexcept { return h_lat * w_lat; }
  constexpr int window_frames() const noexcept { return max_frames - sink_frames; }
  constexpr int sink_chunks() const noexcept {
    return chunk_frames > 0 ? (1 + (sink_frames - 1) / chunk_frames) : 0;
  }
  constexpr int window_chunks() const noexcept {
    return chunk_frames > 0 ? ((max_frames - sink_frames) / chunk_frames) : 0;
  }
  constexpr int total_chunks() const noexcept { return sink_chunks() + window_chunks(); }
  constexpr int audio_sink_tokens() const noexcept {
    return task == Task::avatar ? (audio_head_tokens + (sink_chunks() - 1) * audio_body_tokens) : 0;
  }
  constexpr int audio_window_tokens() const noexcept {
    return task == Task::avatar ? (window_chunks() * audio_body_tokens) : 0;
  }
  constexpr int max_audio_tokens() const noexcept { return audio_sink_tokens() + audio_window_tokens(); }
  constexpr int max_cur_audio_tokens() const noexcept {
    return task == Task::avatar ? std::max(audio_head_tokens, audio_body_tokens) : 0;
  }

  bool operator==(const KvCacheSpec&) const = default;
};
static_assert(std::is_trivially_copyable_v<KvCacheSpec>);

struct KvSlice {
  __nv_bfloat16* k = nullptr;
  __nv_bfloat16* v = nullptr;
  int rows = 0;
};

class KvCache {
 public:
  KvCache() = default;
  ~KvCache() noexcept;
  KvCache(const KvCache&) = delete;
  KvCache& operator=(const KvCache&) = delete;
  KvCache(KvCache&& other) noexcept;
  KvCache& operator=(KvCache&& other) noexcept;

  static std::size_t vram_bytes(const KvCacheSpec& spec);

  void allocate(const KvCacheSpec& spec, int device = -1);
  void reset() noexcept;
  void free_vram() noexcept;

  bool allocated() const noexcept { return arena_.capacity() > 0 && spec_.layers > 0; }
  int device() const noexcept { return device_; }
  const KvCacheSpec& spec() const noexcept { return spec_; }
  std::size_t bytes() const noexcept { return arena_.capacity(); }
  std::uintptr_t base_addr() const noexcept { return reinterpret_cast<std::uintptr_t>(arena_.at(0)); }

  int video_frames() const noexcept { return s_.video_frames; }
  int sink_frames_filled() const noexcept { return std::min(s_.video_frames, spec_.sink_frames); }
  int window_frames_filled() const noexcept { return std::max(0, s_.video_frames - spec_.sink_frames); }
  int audio_tokens() const noexcept { return s_.audio_tokens; }
  int cur_audio_tokens() const noexcept { return s_.cur_audio_tokens; }
  int cur_ref_tokens() const noexcept { return s_.cur_ref_tokens; }
  int cur_cap_tokens() const noexcept { return s_.cur_cap_tokens; }
  int chunk_index() const noexcept { return s_.chunk_index; }
  bool is_window_full() const noexcept { return s_.video_frames == spec_.max_frames && spec_.max_frames > 0; }
  bool editing_prefilled() const noexcept { return s_.editing_prefilled; }
  bool avatar_cond_ready() const noexcept { return s_.avatar_cond_ready; }
  bool has_pending_i0_ready() const noexcept { return s_.pending_i0_ready; }
  bool has_source_kv_for(int frame_idx) const noexcept { return s_.source_frame_idx == frame_idx && frame_idx >= 0; }
  int next_video_write_frame(int frames) const noexcept {
    return (s_.video_frames + frames <= spec_.max_frames) ? s_.video_frames : (spec_.max_frames - frames);
  }

  KvSlice video_sink(int layer) const;
  KvSlice video_window(int layer) const;
  KvSlice video_history(int layer) const;
  KvSlice ref_kv(int layer) const;
  KvSlice cap_kv(int layer) const;
  KvSlice source_kv(int layer) const;
  KvSlice audio_history(int layer) const;
  KvSlice audio_cur(int layer) const;
  __nv_bfloat16* audio_raw_k(int layer) const;
  KvSlice pending_i0(int layer) const;

  void write_video_layer(int layer, const __nv_bfloat16* k_src, const __nv_bfloat16* v_src, int frames,
                         __nv_bfloat16* bounce_k, __nv_bfloat16* bounce_v, cudaStream_t stream);
  void write_pending_i0_layer(int layer, const __nv_bfloat16* k_src, const __nv_bfloat16* v_src, cudaStream_t stream);

  void commit_video(int frames) noexcept;
  void commit_pending_i0() noexcept { s_.pending_i0_ready = true; }
  void apply_pending_i0(cudaStream_t stream);
  void commit_avatar_audio(nn::Ctx& ctx, cudaStream_t stream);
  static nn::Tensor<__nv_bfloat16> alloc_audio_bounce(nn::Ctx& ctx, const KvCacheSpec& spec, int incoming_tokens);

  void set_cur_audio_tokens(int tokens);
  void set_cur_ref_tokens(int tokens);
  void set_cur_cap_tokens(int tokens);
  void set_editing_prefilled(bool prefilled) noexcept { s_.editing_prefilled = prefilled; }
  void set_avatar_cond_ready(bool ready) noexcept { s_.avatar_cond_ready = ready; }
  void set_source_kv_frame(int frame_idx) noexcept { s_.source_frame_idx = frame_idx; }

 private:
  struct LayerOffsets {
    std::size_t video_k = 0;
    std::size_t video_v = 0;
    std::size_t ref_k = 0;
    std::size_t ref_v = 0;
    std::size_t cap_k = 0;
    std::size_t cap_v = 0;
    std::size_t source_k = 0;
    std::size_t source_v = 0;
    std::size_t audio_hist_k = 0;
    std::size_t audio_hist_v = 0;
    std::size_t audio_cur_k = 0;
    std::size_t audio_cur_v = 0;
    std::size_t audio_raw_k = 0;
    std::size_t pending_i0_k = 0;
    std::size_t pending_i0_v = 0;
    std::size_t stride_bytes = 0;
  };

  struct State {
    int video_frames = 0;
    int audio_tokens = 0;
    int cur_audio_tokens = 0;
    int cur_ref_tokens = 0;
    int cur_cap_tokens = 0;
    int chunk_index = 0;
    int source_frame_idx = -1;
    bool editing_prefilled = false;
    bool avatar_cond_ready = false;
    bool pending_i0_ready = false;
  };

  static LayerOffsets compute_layout(const KvCacheSpec& spec, std::size_t& total_bytes);
  std::byte* layer_base(int layer) const;

  KvCacheSpec spec_{};
  LayerOffsets off_{};
  int device_ = 0;
  Arena arena_;
  State s_{};
};

}  // namespace h3::vidu_s3
