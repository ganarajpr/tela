#pragma once

#include "engine/pipeline.h"
#include "models/t5gemma/t5gemma.h"
#include "models/vidu_s3/config.h"
#include "models/vidu_s3/dit.h"
#include "models/vidu_s3/options.h"
#include "models/vidu_s3/refiner.h"
#include "models/vidu_s3/timeline.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace h3::vidu_s3 {

inline constexpr float k_fps = 24.0f;
inline constexpr int k_audio_rate_hz = 48000;
inline constexpr int k_audio_samples_per_frame = 2000;
inline constexpr int k_avatar_chunk_samples = 24000;
inline constexpr int k_dac_tail_tokens = 2;
inline constexpr std::size_t k_align_bytes = 256;
inline constexpr int k_max_dim = 4096;
inline constexpr int k_max_body_chunks = 10000;

using Clock = std::chrono::steady_clock;

inline double since_ms(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

struct RenderPlan {
  bool has_refiner = false;
  int h_lr_px = 0;
  int w_lr_px = 0;
  int h_lat = 0;
  int w_lat = 0;
  int out_h = 0;
  int out_w = 0;
  int expected_frames = 0;
  int inference_frames = 0;
  int lat_frames = 0;
  int body_chunks = 0;
  double duration_s = 0.0;
  std::string prompt_source;
  std::vector<PromptSegment> prompt_segments;
  std::vector<RefChange> ref_changes;
  std::vector<h3_picture> sheets;
};

struct EncodedCaption {
  std::vector<__nv_bfloat16> hidden;
  int tokens = 0;
};

struct EncodedRef {
  std::vector<__nv_bfloat16> thwc;
  int h_lat = 0;
  int w_lat = 0;
};

struct Stage0Data {
  std::vector<EncodedCaption> captions;
  std::vector<float> source_latent_cthw;
  std::vector<EncodedRef> editing_refs;
  std::vector<float> head_lr_cthw;
  std::vector<__nv_bfloat16> head_lr_thwc;
  std::vector<float> hr_reference_cthw;
  std::vector<std::pair<int, EncodedRef>> avatar_refs;
  std::vector<__nv_bfloat16> avatar_audio_cond_bf16;
  std::vector<float> avatar_dac_ct_f32;
  int total_audio_tokens = 0;
  std::vector<float> mux_audio_48k;
};

struct RenderHooks {
  const std::atomic<bool>* cancel_flag = nullptr;
  std::size_t* peak_vram_bytes = nullptr;
  h3_progress_fn progress_fn = nullptr;
  void* progress_ctx = nullptr;
  const h3_progress_event* base_ev = nullptr;

  void check_cancelled() const {
    if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
      throw std::runtime_error("render cancelled");
    }
  }

  void sample_peak() const noexcept {
    if (!peak_vram_bytes) return;
    std::size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
      *peak_vram_bytes = std::max(*peak_vram_bytes, total_b - free_b);
    } else {
      (void)cudaGetLastError();
    }
  }

  void emit(h3_stage stage, double stage_ms, int step = 0, int steps = 0,
            const std::uint8_t* preview_rgb = nullptr, int preview_w = 0, int preview_h = 0) const {
    if (!progress_fn || !base_ev) return;
    h3_progress_event ev = *base_ev;
    ev.stage = stage;
    ev.stage_ms = stage_ms;
    ev.step = step;
    ev.steps = steps;
    ev.decoded_rgb = preview_rgb;
    ev.decoded_w = preview_w;
    ev.decoded_h = preview_h;
    progress_fn(progress_ctx, &ev);
  }
};

inline void write_cthw_frames(const float* src, int c, int t_count, std::size_t hw, float* dst, int dst_t,
                              int dst_t_begin) noexcept {
  for (int ch = 0; ch < c; ++ch) {
    float* d =
        dst + (static_cast<std::size_t>(ch) * static_cast<std::size_t>(dst_t) + static_cast<std::size_t>(dst_t_begin)) *
                  hw;
    const float* s = src + static_cast<std::size_t>(ch) * static_cast<std::size_t>(t_count) * hw;
    std::memcpy(d, s, static_cast<std::size_t>(t_count) * hw * sizeof(float));
  }
}

std::pair<int, int> editing_resolution_hw(std::string_view preset, int width, int height);
std::vector<__nv_bfloat16> cthw_frame_to_thwc_bf16(const float* cthw, int c, int t_total, int t_idx, std::size_t hw);

Stage0Data run_stage0(const h3_inputs& in, const RenderPlan& plan, const Options& options, const BackboneConfig& cfg,
                      int device, std::unique_ptr<t5gemma::Encoder>& t5, cudaStream_t stream,
                      const RenderHooks& hooks);

std::vector<float> run_stage1(const RenderPlan& plan, const Stage0Data& s0, const BackboneConfig& cfg, int device,
                              Dit& dit, std::uint64_t seed, cudaStream_t stream, const RenderHooks& hooks,
                              int& streamed_blocks, int& progress_step, int total_steps,
                              std::vector<double>& step_ms);

void run_stage2(const RenderPlan& plan, const Stage0Data& s0, const std::vector<float>& stage1_latents,
                const Options& options, const BackboneConfig& cfg, int device, Refiner& refiner, std::uint64_t seed,
                cudaStream_t stream, const RenderHooks& hooks, int& progress_step, int total_steps,
                double& refiner_dit_ms, engine::RenderResult& out);

}  // namespace h3::vidu_s3
