#include "models/h3/dit_sampler_internal.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/duty.h"
#include "core/log.h"
#include "core/math.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/perf.h"
#include "core/ring.h"
#include "kernels/attn/attn.h"
#include "kernels/attn/chunked.h"
#include "models/common/sampler.h"
#include "models/common/vram.h"
#include "models/h3/dit_graph.h"
#include "models/h3/dit_spectral.h"
#include "models/h3/kernels/spectral_kernels.h"
#include "models/h3/kernels/dit_embed.h"
#include "plan/cache.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <format>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>

namespace h3::model {

namespace detail {

int text_rows(const Request& request) { return int(request.text.size() / text_dim); }

bool is_all(const std::vector<float>& values, float value) {
  return std::all_of(values.begin(), values.end(), [&](float v) { return v == value; });
}

void init_text_tables(Model& model, int n_text, cudaStream_t stream) {
  Buffers& b = model.buffers;
  CUDA_CHECK(cudaMemsetAsync(b.positions, 0, std::size_t(n_text) * 3 * sizeof(double), stream));
  embed::build_rope(b.positions, n_text, model.weights.inv_freq, b.text_rope, stream);
  std::vector<std::int32_t> order(std::size_t(heads) * n_text);
  for (int head = 0; head < heads; ++head)
    std::iota(order.begin() + std::size_t(head) * n_text, order.begin() + std::size_t(head + 1) * n_text, 0);
  upload(b.text_order, order, stream);
  upload(b.text_range, std::vector<norm::Range>{{0, n_text, 0}}, stream);
}

void init_render_tables(Model& model, const Request& request, const plan::Settings& attention, cudaStream_t stream) {
  const layout::Layout& layout = request.active_layout(request.sigmas.front());
  const int steps = int(request.sigmas.size()) - 1;
  Buffers& b = model.buffers;

  upload(b.positions, layout.positions, stream);
  embed::build_rope(b.positions, layout.rows, model.weights.inv_freq, b.rope, stream);
  init_text_tables(model, text_rows(request), stream);

  std::vector<float> t(std::size_t(steps) * b.timesteps, 0.f);
  std::vector<norm::Range> ranges(std::size_t(steps) * b.range_count);
  std::vector<std::int32_t> row_mod(b.row_mod ? std::size_t(steps) * b.row_mod_stride : 0, 0);
  std::vector<std::int32_t> video_head_t(b.video_head_t ? std::size_t(steps) * b.video_head_stride : 0, 0);
  for (int step = 0; step < steps; ++step) {
    const Modulation mod = assign_modulation(request, request.sigmas[step], diff_threshold_for_step(request, step));
    std::copy(mod.timesteps.begin(), mod.timesteps.end(), t.begin() + std::size_t(step) * b.timesteps);
    std::copy(mod.ranges.begin(), mod.ranges.end(), ranges.begin() + std::size_t(step) * b.range_count);
    if (b.row_mod)
      std::copy(mod.row_mod.begin(), mod.row_mod.end(), row_mod.begin() + std::size_t(step) * b.row_mod_stride);
    if (b.video_head_t) {
      auto dst = video_head_t.begin() + std::size_t(step) * b.video_head_stride;
      if (!mod.video_head_t.empty()) std::copy(mod.video_head_t.begin(), mod.video_head_t.end(), dst);
      else std::fill_n(dst, b.video_head_stride, mod.video_t);
    }
  }
  upload(b.curve_t, t, stream);
  embed::sample_curve(model.weights.curve_table, b.curve_t, int(t.size()), b.curve, stream);
  upload(b.ranges, ranges, stream);
  if (b.row_mod) upload(b.row_mod, row_mod, stream);
  if (b.video_head_t) upload(b.video_head_t, video_head_t, stream);
  CUDA_CHECK(cudaMemsetAsync(b.zeros, 0, hidden * sizeof(float), stream));
  upload(b.ones, std::vector<float>(hidden, 1.f), stream);
  plan::begin(attention, layout.plan, k_plan_dims, model.plan, b.plan_state, stream);
  plan::record_ref_cache_perf(attention, layout.plan, steps, model.plan);
}

}

namespace {

float sigma_at(const Request& request, int index) {
  if (index < 0 || std::size_t(index) >= request.sigmas.size())
    throw std::runtime_error("sampler: no sigma " + std::to_string(index) + " (the request has " +
                             std::to_string(request.sigmas.size()) + ")");
  return request.sigmas[index];
}

template <class Fn>
auto max_over_layouts(const Request& r, bool include_uncond, Fn&& fn) {
  auto best = fn(r.layout);
  if (r.layout_no_kf.rows > 0) best = std::max(best, fn(r.layout_no_kf));
  for (const layout::Layout& extra : r.extra_layouts)
    if (extra.rows > 0) best = std::max(best, fn(extra));
  if (include_uncond) {
    best = std::max(best, fn(r.layout_uncond));
    if (r.layout_uncond_no_kf.rows > 0) best = std::max(best, fn(r.layout_uncond_no_kf));
  }
  return best;
}

plan::Settings effective_step_attention(const Request& request, const plan::Settings& attention, bool log_disable) {
  const bool spectral_on = request.spectral.active();
  if (request.layout_no_kf.rows <= 0 && !spectral_on) return attention;
  plan::Settings out = attention;
  const bool dropped = out.ref_cache != plan::RefCache::off || out.reuse_blocks > 0 || out.step_cache != plan::StepCache::off;
  out.ref_cache = plan::RefCache::off;
  out.ref_cache_mask = 0;
  out.reuse_blocks = 0;
  out.reuse_adaptive = false;
  const bool drop_step_cache = out.step_cache == plan::StepCache::reuse ||
                               (spectral_on && (out.step_cache == plan::StepCache::tea || out.step_cache == plan::StepCache::taylor));
  if (drop_step_cache) out.step_cache = plan::StepCache::off;
  if (log_disable && dropped)
    log("[tela:perf]", std::format("event=dynamic_layout_cache_disable reason={} impact=ref_cache_and_reuse_off",
                                   spectral_on ? "spectral_trace" : "keyframe_until"));
  return out;
}

plan::Settings apply_skip_reuse(const plan::Settings& attention, bool skip_reuse) {
  if (!skip_reuse) return attention;
  plan::Settings out = attention;
  out.ref_cache = plan::RefCache::off;
  out.ref_cache_mask = 0;
  out.reuse_blocks = 0;
  out.reuse_adaptive = false;
  if (out.step_cache == plan::StepCache::reuse) out.step_cache = plan::StepCache::off;
  return out;
}

struct StepNoiseStage {
  std::unique_ptr<Pinned> pinned;
  std::array<float*, 2> slots{};
  std::array<gpu::Event, 2> done{};
  std::array<bool, 2> busy{false, false};

  void init(std::size_t floats) {
    if (floats == 0) return;
    const std::size_t stride = round_up(floats, std::size_t(64));
    pinned = try_pin(2 * stride * sizeof(float), os::host_pin_headroom_bytes());
    if (!pinned || !pinned->is_pinned()) {
      pinned.reset();
      return;
    }
    done = {gpu::Event::create(), gpu::Event::create()};
    float* base = reinterpret_cast<float*>(pinned->data());
    slots[0] = base;
    slots[1] = base + stride;
  }

  ~StepNoiseStage() noexcept {
    if (!pinned) return;
    for (int i = 0; i < 2; ++i) {
      if (busy[i]) done[i].sync_nothrow();
    }
  }
};

void stage_step_noise(const Request& request, const Latents& latents, int step, cudaStream_t stream,
                      StepNoiseStage* stage = nullptr) {
  if (latents.step_noise == nullptr)
    throw std::runtime_error("step_sampler: step noise device buffer is missing");
  if (step < 0 || std::size_t(step) >= request.step_noise_video.size())
    throw std::runtime_error("step_sampler: step " + std::to_string(step) + " has no step noise (the request has " +
                             std::to_string(request.step_noise_video.size()) + ")");
  const std::vector<float>& nv = request.step_noise_video[step];
  if (nv.size() != latents.video_floats)
    throw std::runtime_error("step_sampler: step_noise_video[" + std::to_string(step) + "] size mismatch");
  const std::size_t audio_floats = latents.floats - latents.video_floats;
  if (audio_floats > 0 &&
      (std::size_t(step) >= request.step_noise_audio.size() || request.step_noise_audio[step].size() != audio_floats))
    throw std::runtime_error("step_sampler: step_noise_audio[" + std::to_string(step) + "] size mismatch");
  if (stage && stage->pinned) {
    const int slot = step & 1;
    if (stage->busy[slot]) stage->done[slot].sync();
    float* dst = stage->slots[slot];
    std::memcpy(dst, nv.data(), latents.video_floats * sizeof(float));
    if (audio_floats > 0)
      std::memcpy(dst + latents.video_floats, request.step_noise_audio[step].data(), audio_floats * sizeof(float));
    CUDA_CHECK(cudaMemcpyAsync(latents.step_noise, dst, latents.floats * sizeof(float), cudaMemcpyHostToDevice, stream));
    stage->done[slot].record(stream);
    stage->busy[slot] = true;
    return;
  }
  detail::upload(latents.step_noise, nv, stream);
  if (audio_floats > 0)
    detail::upload(latents.step_noise + latents.video_floats, request.step_noise_audio[step], stream);
}

void step_sampler_staged(const Request& request, const Latents& latents, int step, const float* denoised,
                         const float* prev, const float* prev2, float* x, cudaStream_t stream,
                         StepNoiseStage* stage) {
  const StepCoeffs c = step_coeffs(request.sampler, request.sigmas, step, request.shift_video);
  const float* eps = nullptr;
  if (c.c_eps != 0.f) {
    stage_step_noise(request, latents, step, stream, stage);
    eps = latents.step_noise;
  }
  steps::linear(x, denoised, prev, prev2, eps, latents.floats, c, stream);
}

enum Phase : int { setup, refiner, inputs, attention_in, attend, attention_out, mlp, head };

class Slots {
 public:
  template <class T>
  void add(T*& pointer, std::size_t count, Phase first, Phase last) {
    if (count == 0) {
      pointer = nullptr;
      return;
    }
    slots_.push_back({count * sizeof(std::conditional_t<std::is_void_v<T>, std::byte, T>), first, last});
    targets_.push_back([&pointer](std::byte* at) { pointer = static_cast<T*>(static_cast<void*>(at)); });
  }
  std::size_t peak() const { return arena::pack_slots(slots_).peak; }
  void place_into(Arena& arena, std::size_t floor) const {
    const Placement placement = arena::pack_slots(slots_);
    arena.resize(std::max(placement.peak, floor));
    for (std::size_t i = 0; i < slots_.size(); ++i) targets_[i](arena.at(placement.offsets[i]));
  }

 private:
  std::vector<Slot> slots_;
  std::vector<std::function<void(std::byte*)>> targets_;
};

int video_segment_rows(const layout::Layout& layout) {
  const auto it = std::find_if(layout.segments.begin(), layout.segments.end(),
                               [](const layout::Segment& s) { return s.kind == layout::Kind::video; });
  return it != layout.segments.end() ? (it->end - it->begin) : 0;
}

std::size_t dwd_capture_bytes(const layout::Layout& layout, bool enabled) {
  if (!enabled) return 0;
  const int v_rows = video_segment_rows(layout);
  if (v_rows <= 0) return 0;
  Bump dm = Bump::measure();
  dm.alloc<__nv_bfloat16>(std::size_t(v_rows) * hidden, 256);
  dm.alloc<float>(curve_dim, 256);
  return dm.bytes();
}

struct TimerEvents {
  gpu::Event begin = gpu::Event::create(0);
  gpu::Event end = gpu::Event::create(0);

  template <class Fn>
  double elapsed_ms(cudaStream_t stream, Fn&& work) const {
    begin.record(stream);
    work();
    end.record(stream);
    end.sync();
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, begin, end));
    return double(ms);
  }
};

struct CfgGraphGuard {
  Model& model;
  bool active = false;
  CfgGraphGuard(Model& m, bool a) noexcept : model(m), active(a) {}
  ~CfgGraphGuard() noexcept {
    if (active && model.graph_cache) model.graph_cache->evict_branch(1);
  }
  CfgGraphGuard(const CfgGraphGuard&) = delete;
  CfgGraphGuard& operator=(const CfgGraphGuard&) = delete;
};

struct CfgState {
  Arena arena;
  plan::Resources plan;
  bool plan_open = false;
  float* denoised = nullptr;
  __nv_bfloat16* text = nullptr;
  __nv_bfloat16* rope = nullptr;
  norm::Range* ranges = nullptr;
  std::int32_t* row_mod = nullptr;
  void* plan_state = nullptr;
  int range_count = 0;
  int row_mod_stride = 0;
  Request req;

  ~CfgState() {
    if (plan_open) plan::close(plan);
  }
};

struct CfgSwapGuard {
  Model& model;
  CfgState& cfg;
  void swap_all() const noexcept {
    Buffers& b = model.buffers;
    std::swap(b.text, cfg.text);
    std::swap(b.rope, cfg.rope);
    std::swap(b.ranges, cfg.ranges);
    std::swap(b.range_count, cfg.range_count);
    std::swap(b.row_mod, cfg.row_mod);
    std::swap(b.row_mod_stride, cfg.row_mod_stride);
    std::swap(b.plan_state, cfg.plan_state);
    std::swap(model.plan, cfg.plan);
  }
  CfgSwapGuard(Model& m, CfgState& c) noexcept : model(m), cfg(c) {
    swap_all();
    model.buffers.qkv_cfg_branch = 1;
  }
  ~CfgSwapGuard() noexcept {
    model.buffers.qkv_cfg_branch = 0;
    swap_all();
  }
};

void carve_cfg_arena(Bump& b, CfgState& cfg, std::size_t floats, int text_u, int u_rows, int steps,
                     std::size_t plan_state_bytes) {
  cfg.denoised = b.alloc<float>(floats, 256);
  cfg.text = b.alloc<__nv_bfloat16>(std::size_t(text_u) * hidden, 256);
  cfg.rope = b.alloc<__nv_bfloat16>(std::size_t(u_rows) * 3 * rope_freqs * 4, 256);
  cfg.ranges = b.alloc<norm::Range>(std::size_t(steps) * cfg.range_count, 256);
  cfg.row_mod = cfg.row_mod_stride > 0 ? b.alloc<std::int32_t>(std::size_t(steps) * cfg.row_mod_stride, 256) : nullptr;
  cfg.plan_state = b.alloc<std::byte>(plan_state_bytes, 256);
}

std::size_t measure_cfg_arena(const Request& u_req, const plan::Settings& attention, int steps, int text_u,
                              std::size_t floats, int& range_count_out, int& row_mod_stride_out,
                              std::size_t& state_bytes_out) {
  range_count_out = 0;
  bool use_row_mod = false;
  for (int step = 0; step < steps; ++step) {
    const Modulation mod = assign_modulation(u_req, u_req.sigmas[step], diff_threshold_for_step(u_req, step));
    range_count_out = std::max(range_count_out, int(mod.ranges.size()));
    use_row_mod = use_row_mod || mod.use_row_mod;
  }
  state_bytes_out = max_over_layouts(u_req, false, [&](const layout::Layout& l) { return plan::state_bytes(attention, l.plan, k_plan_dims); });
  const int u_rows = std::max(u_req.layout.rows, u_req.layout_no_kf.rows);
  row_mod_stride_out = use_row_mod ? u_rows : 0;
  CfgState probe;
  probe.range_count = range_count_out;
  probe.row_mod_stride = row_mod_stride_out;
  Bump cm = Bump::measure();
  carve_cfg_arena(cm, probe, floats, text_u, u_rows, steps, state_bytes_out);
  return cm.bytes();
}

std::size_t cfg_vram_bytes(const Request& request, const plan::Settings& attention, int steps, std::size_t floats) {
  if (!request.has_cfg()) return 0;
  Request u_req = request;
  u_req.layout = request.layout_uncond;
  u_req.layout_no_kf = request.layout_uncond_no_kf;
  int range_count = 0, row_mod_stride = 0;
  std::size_t u_state = 0;
  const std::size_t arena_b =
      measure_cfg_arena(u_req, attention, steps, int(request.text_uncond.size() / text_dim), floats, range_count,
                        row_mod_stride, u_state);
  const std::size_t u_reblock_stage = max_over_layouts(u_req, false, [&](const layout::Layout& lay) {
    return (attention.variant == plan::Variant::spark && plan::scratch_bytes(attention, lay.plan, heads) > 0)
               ? std::size_t(heads) * plan::spark::sparse_rows(lay.plan) * sizeof(std::int32_t)
               : std::size_t(0);
  });
  return arena_b + u_reblock_stage;
}

void prepare_cfg_state(Model& model, const Request& request, const plan::Settings& attention, int steps, int text_u,
                       std::size_t floats, CfgState& cfg, cudaStream_t stream) {
  using detail::upload;
  cfg.req = request;
  cfg.req.layout = request.layout_uncond;
  cfg.req.layout_no_kf = request.layout_uncond_no_kf;
  cfg.req.text = request.text_uncond;
  const layout::Layout& u_layout = cfg.req.active_layout(request.sigmas.front());

  std::size_t u_plan_state_bytes = 0;
  cfg.arena.resize(measure_cfg_arena(cfg.req, attention, steps, text_u, floats, cfg.range_count, cfg.row_mod_stride,
                                     u_plan_state_bytes));
  Bump ca = Bump::over(cfg.arena.at(0), cfg.arena.capacity());
  carve_cfg_arena(ca, cfg, floats, text_u, std::max(cfg.req.layout.rows, cfg.req.layout_no_kf.rows), steps,
                  u_plan_state_bytes);

  upload(model.buffers.positions, u_layout.positions, stream);
  embed::build_rope(model.buffers.positions, u_layout.rows, model.weights.inv_freq, cfg.rope, stream);
  std::vector<norm::Range> u_ranges(std::size_t(steps) * cfg.range_count);
  std::vector<std::int32_t> u_row_mod(cfg.row_mod ? std::size_t(steps) * cfg.row_mod_stride : 0, 0);
  for (int step = 0; step < steps; ++step) {
    const Modulation mod = assign_modulation(cfg.req, request.sigmas[step], diff_threshold_for_step(cfg.req, step));
    std::copy(mod.ranges.begin(), mod.ranges.end(), u_ranges.begin() + std::size_t(step) * cfg.range_count);
    if (cfg.row_mod)
      std::copy(mod.row_mod.begin(), mod.row_mod.end(), u_row_mod.begin() + std::size_t(step) * cfg.row_mod_stride);
  }
  upload(cfg.ranges, u_ranges, stream);
  if (cfg.row_mod) upload(cfg.row_mod, u_row_mod, stream);
  cfg.plan = plan::open(attention);
  cfg.plan_open = true;
  plan::begin(attention, u_layout.plan, k_plan_dims, cfg.plan, cfg.plan_state, stream);
}

void upload_request_inputs(Model& model, const Request& request, cudaStream_t stream) {
  using detail::upload;
  Buffers& b = model.buffers;
  const Latents& latents = b.latents;
  const std::size_t video_floats = latents.video_floats, floats = latents.floats;
  auto upload_va = [&](float* dst, const std::vector<float>& v, const std::vector<float>& a) {
    upload(dst, v, stream);
    if (floats > video_floats) upload(dst + video_floats, a, stream);
  };
  upload_va(b.x, request.video, request.audio);
  upload_va(latents.noise, request.noise_video, request.noise_audio);
  upload_va(latents.clean, request.clean_video, request.clean_audio);
  if (latents.mask != nullptr) {
    upload_va(latents.mask,
              request.mask_video.empty() ? std::vector<float>(video_floats, 1.f) : request.mask_video,
              request.mask_audio.empty() ? std::vector<float>(floats - video_floats, 1.f) : request.mask_audio);
  }
  upload(b.text_states, request.text, stream);
  upload(b.cond_video, request.cond_video, stream);
  upload(b.cond_audio, request.cond_audio, stream);
}

struct StepCacheRunner {
  bool use_tea = false, use_taylor = false, active = false, cache_audio = false;
  float* prev_dev = nullptr;
  float* prev2_dev = nullptr;
  double* sums_dev = nullptr;
  double h_sums[4] = {};
  std::size_t video_floats = 0, audio_floats = 0, active_floats = 0;
  bool have_prev = false, have_prev2 = false, have_metric = false, pending_metric = false;
  int consec_skips = 0;
  float last_rel_l1 = std::numeric_limits<float>::infinity();
  float last_audio_rel_l1 = 0.f;

  void init(const Model& model, const Request& request, const plan::Settings& attention) {
    use_tea = attention.step_cache == plan::StepCache::tea;
    use_taylor = attention.step_cache == plan::StepCache::taylor;
    active = use_tea || use_taylor;
    if (!active) return;

    video_floats = model.buffers.latents.video_floats;
    const std::size_t total_floats = model.buffers.latents.floats;
    audio_floats = total_floats - video_floats;
    prev_dev = model.plan.step_cache.prev_denoised;
    prev2_dev = use_taylor ? model.plan.step_cache.prev2_denoised : nullptr;
    if (!prev_dev || model.plan.step_cache.video_floats != video_floats)
      throw std::runtime_error("sampler: step_cache device buffer was not prepared");
    if (use_taylor && !prev2_dev)
      throw std::runtime_error("sampler: taylor prev2 device buffer was not prepared");

    sums_dev = reinterpret_cast<double*>(prev_dev + round_up(total_floats, std::size_t(2)));
    const bool audio_forced = !request.mask_audio.empty() && detail::is_all(request.mask_audio, 0.f);
    cache_audio = !audio_forced && audio_floats > 0;
    active_floats = cache_audio ? total_floats : video_floats;
  }

  bool should_skip(const plan::Settings& attention, int step, int steps) const {
    return active && plan::should_skip_step(attention, step, steps, last_rel_l1, have_metric, have_prev2,
                                            consec_skips, last_audio_rel_l1, cache_audio);
  }

  void run_cached_step(const plan::Settings& attention, const Request& request, Buffers& b, detail::StepHistory& hist,
                       int step, int steps, StepNoiseStage* noise_stage, cudaStream_t stream) {
    if (use_tea) {
      CUDA_CHECK(cudaMemcpyAsync(b.denoised, prev_dev, active_floats * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    } else {
      plan::forecast_x0_gpu(prev_dev, prev2_dev, b.denoised, active_floats, attention.taylor_alpha, stream);
    }
    mask_output(request, b.latents, step, b.denoised, stream);
    step_sampler_staged(request, b.latents, step, b.denoised, hist.d1(step), hist.d2(step), b.x, stream, noise_stage);
    if (step + 1 < steps) hist.push(b.denoised, b.latents.floats, stream);
    ++consec_skips;
  }

  void snapshot(const Buffers& b, cudaStream_t stream) {
    if (!active) return;
    if (have_prev) {
      plan::rel_l1_accum_gpu(b.denoised, prev_dev, video_floats, sums_dev, stream);
      if (cache_audio)
        plan::rel_l1_accum_gpu(b.denoised + video_floats, prev_dev + video_floats, audio_floats, sums_dev + 2, stream);
      CUDA_CHECK(cudaMemcpyAsync(h_sums, sums_dev, (cache_audio ? 4 : 2) * sizeof(double), cudaMemcpyDeviceToHost, stream));
      pending_metric = true;
      if (use_taylor) {
        std::swap(prev_dev, prev2_dev);
        have_prev2 = true;
      }
    } else {
      have_prev = true;
    }
    CUDA_CHECK(cudaMemcpyAsync(prev_dev, b.denoised, active_floats * sizeof(float), cudaMemcpyDeviceToDevice, stream));
  }

  void finish_snapshot() {
    if (!pending_metric) return;
    last_rel_l1 = float(h_sums[0] / (h_sums[1] + 1e-8));
    if (cache_audio) last_audio_rel_l1 = float(h_sums[2] / (h_sums[3] + 1e-8));
    have_metric = true;
    pending_metric = false;
  }

  void log_step(const plan::Settings& attention, int step, int steps, bool skip, double ms) const {
    if (!active) return;
    if (skip) {
      log("step_cache",
          use_tea ? std::format("step={}/{} mode=tea action=skip rel_l1={:.4f} thresh={:.4f} ms={:.2f}",
                                step, steps, last_rel_l1, attention.tea_threshold, ms)
                  : std::format("step={}/{} mode=taylor action=forecast alpha={:.3f} ms={:.2f}",
                                step, steps, attention.taylor_alpha, ms));
    } else if (have_metric && step + 1 < steps) {
      log("step_cache",
          std::format("step={}/{} mode={} action=compute v_l1={:.4f} a_l1={:.4f} thresh={:.4f} ms={:.1f}",
                      step, steps, use_tea ? "tea" : "taylor", last_rel_l1, last_audio_rel_l1,
                      attention.tea_threshold, ms));
    }
  }
};

void run_dwd_head(Model& model, const Request& request, const DwdCapture& capture, CfgState& cfg, Result& result,
                  cudaStream_t stream) {
  if (model.graph_cache) model.graph_cache->clear();
  cfg.arena.release();
  model.arena.release();
  std::size_t free_b = 0, total_b = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
  const bool tight_dwd =
      (model.vram_budget > 0 && model.vram_budget <= (std::size_t(12) << 30)) || (free_b < (std::size_t(4) << 30));
  if (tight_dwd) {
    bool parked = false;
    if (model.heap.used() > 0 && !model.heap.is_parked()) { model.heap.park(stream, HostPin::unpinned); parked = true; }
    if (model.branch_heap.used() > 0 && !model.branch_heap.is_parked()) { model.branch_heap.park(stream, HostPin::unpinned); parked = true; }
    if (parked) perf::state().record_heap_park("dwd_vram");
  }
  const std::unique_ptr<SolH3DWDHead> head = SolH3DWDHead::load(request.dwd_adapter, stream);
  DwdOutput dwd = head->decode(capture.video_h, capture.t_emb, request.video_t, request.video_h, request.video_w,
                               model.arena, request.dwd_rgb_fold, stream);
  result.dwd_frames = std::move(dwd.frames);
  result.dwd_frame_count = dwd.frame_count;
  result.dwd_width = dwd.width;
  result.dwd_height = dwd.height;
}

struct DitShape {
  int rows = 0, text = 0, ref_rows = 0, max_sparse_rows = 0;
  int steps = 1, timesteps = 4, range_count = 0, step_ranges_cap = 0, hist = 1, video_head_rows = 0, audio_rows = 0, video_rows = 0;
  std::size_t floats = 0, video_floats = 0, audio_floats = 0, cond_video = 0, cond_audio = 0;
  bool has_mask = false, has_step_noise = false, has_dyn_layout = false, use_row_mod = false, has_cfg = false;
  bool has_spectral = false;
  int full_h = 0, full_w = 0, spectral_slices = 0;
};

struct ModeMetrics {
  std::size_t slot_bytes = 0, ring_bytes = 0, max_hdr_bytes = 0, max_qkv_bytes = 0;
};

constexpr const char* k_ring_names[] = {"none", "block", "linear_2slot"};
constexpr double k_pcie_gbps = 24.0;

ModeMetrics compute_mode_metrics(const Weights& w, const H3Mode& mode) {
  ModeMetrics m;
  for (int i = 0; i < block_count; ++i) {
    const BlockSpan& sp = w.block_span[i];
    m.max_hdr_bytes = std::max(m.max_hdr_bytes, sp.header_bytes);
    m.max_qkv_bytes = std::max(m.max_qkv_bytes, sp.linear_bytes[0]);
    if (mode.ring_mode == RingMode::linear_2slot) {
      for (int j = 0; j < 4; ++j) {
        std::size_t pj = (j == 0 ? round_up(sp.header_bytes, std::size_t(256)) : 0) +
                         round_up(sp.linear_bytes[j], std::size_t(256));
        if (mode.stream_branch && sp.branch_bytes[j] > 0) pj += round_up(sp.branch_bytes[j], std::size_t(256));
        m.slot_bytes = std::max(m.slot_bytes, pj);
      }
    } else {
      std::size_t b_sz = round_up(w.block_bytes[i], std::size_t(256));
      if (mode.stream_branch && w.branch_block_bytes[i] > 0) b_sz += round_up(w.branch_block_bytes[i], std::size_t(256));
      m.slot_bytes = std::max(m.slot_bytes, b_sz);
    }
  }
  m.ring_bytes = 2 * m.slot_bytes;
  return m;
}

bool model_has_block_branch(const Weights& w) noexcept {
  return std::any_of(w.branch_block_bytes.begin(), w.branch_block_bytes.end(), [](std::size_t b) { return b > 0; });
}

std::vector<H3Mode> build_h3_modes(const Model& model, int rows, const plan::Settings& attention,
                                   bool has_block_branch, bool record_notes) {
  const bool fused_quant = linear::is_quantized(model.profile.precision.weights);
  const int l2_default = fused_quant ? plan::resolve_qkv_chunk(attention, rows, model.profile.facts.l2) : 0;
  const bool auto_qkv = attention.qkv_chunk < 0;

  auto can_head_group = [&](int g) -> bool {
    if (!fused_quant || g <= 1 || (heads % g) != 0) return false;
    if (model.ref_lora != nullptr) {
      if (record_notes) perf::state().note("head_groups_capped", "ref_branch");
      return false;
    }
    const int g_dim = (heads / g) * head_dim;
    std::vector<lora::Factors> tmp;
    for (int i = 0; i < block_count; ++i) {
      const auto br = model.weights.blocks[i].branch[0];
      if (br.empty()) continue;
      for (int p = 0; p < 3; ++p)
        if (!lora::try_slice_factors(br, p * heads * head_dim, g_dim, tmp)) {
          if (record_notes) perf::state().note("head_groups_capped", "unslicable_lokr");
          return false;
        }
    }
    return true;
  };

  std::vector<H3Mode> modes;
  auto add = [&](int qkv, int g, bool sb, bool sr, RingMode rm) {
    modes.push_back({qkv, g, sb, sr, rm});
  };
  add(l2_default, 1, false, false, RingMode::block);
  const int q2k = fused_quant ? (auto_qkv ? std::min(rows, 2048) : l2_default) : 0;
  const int q1k = fused_quant ? (auto_qkv ? std::min(rows, 1024) : l2_default) : 0;
  const int q_base = q2k > 0 ? q2k : l2_default;
  if (fused_quant && auto_qkv && q2k > 0 && q2k != l2_default) add(q2k, 1, false, false, RingMode::block);
  if (has_block_branch) add(q_base, 1, true, false, RingMode::block);
  add(q_base, 1, has_block_branch, false, RingMode::linear_2slot);
  if (fused_quant) {
    if (q2k > 0 && can_head_group(2)) add(q2k, 2, has_block_branch, true, RingMode::linear_2slot);
    if (q1k > 0 && can_head_group(4)) add(q1k, 4, has_block_branch, true, RingMode::linear_2slot);
  } else {
    add(0, 1, has_block_branch, true, RingMode::linear_2slot);
  }
  return modes;
}

void fill_vmm_spans(std::size_t used, std::size_t non_block, const std::array<std::size_t, block_count>& off,
                    std::array<std::size_t, block_count>& out) noexcept {
  out.fill(0);
  if (used <= non_block) return;
  for (int i = 0; i < block_count; ++i) {
    const std::size_t end = (i + 1 < block_count) ? off[i + 1] : used;
    out[i] = end > off[i] ? end - off[i] : 0;
  }
}

DitShape make_dit_shape(const Model& model, const Request& request) {
  if (request.video_h % 2 || request.video_w % 2)
    throw std::runtime_error("request: the video latent's h and w must be even");
  DitShape s;
  const spectral::Footprint footprint = spectral::footprint(request);
  s.has_spectral = footprint.active();
  s.full_h = footprint.full_h, s.full_w = footprint.full_w, s.spectral_slices = footprint.slices;
  s.has_cfg = request.has_cfg();
  s.rows = max_over_layouts(request, s.has_cfg, [](const layout::Layout& l) { return l.rows; });
  s.text = s.has_cfg ? std::max(detail::text_rows(request), int(request.text_uncond.size() / text_dim))
                     : detail::text_rows(request);
  s.steps = int(request.sigmas.size()) - 1;
  s.video_floats = request.video.size();
  s.audio_floats = request.audio.size();
  s.floats = s.video_floats + s.audio_floats;
  s.cond_video = request.cond_video.size();
  s.cond_audio = request.cond_audio.size();
  s.has_mask = !request.mask_audio.empty() || !request.mask_video.empty();
  s.has_step_noise = noise_count(request.sampler, request.sigmas) > 0;
  s.has_dyn_layout = request.layout_no_kf.rows > 0;
  s.hist = history_count(request.sampler);
  s.timesteps = request.min_timesteps;
  s.range_count = request.min_ranges;
  s.use_row_mod = request.force_row_mod;
  bool has_video_head_t = request.force_video_head_t;
  for (int step = 0; step < s.steps; ++step) {
    const Modulation mod = assign_modulation(request, request.sigmas[step], diff_threshold_for_step(request, step));
    s.timesteps = std::max(s.timesteps, int(mod.timesteps.size()));
    s.range_count = std::max(s.range_count, int(mod.ranges.size()));
    s.use_row_mod = s.use_row_mod || mod.use_row_mod;
    has_video_head_t = has_video_head_t || !mod.video_head_t.empty();
  }
  if (s.has_spectral) s.timesteps = std::max(s.timesteps + 2, spectral::k_min_timesteps);
  s.step_ranges_cap = s.range_count;
  if (s.has_cfg) {
    Request u_req = request;
    u_req.layout = request.layout_uncond;
    u_req.layout_no_kf = request.layout_uncond_no_kf;
    for (int step = 0; step < s.steps; ++step) {
      const Modulation u_mod = assign_modulation(u_req, request.sigmas[step], diff_threshold_for_step(u_req, step));
      s.step_ranges_cap = std::max(s.step_ranges_cap, int(u_mod.ranges.size()));
      s.use_row_mod = s.use_row_mod || u_mod.use_row_mod;
    }
  }
  if (has_video_head_t) s.video_head_rows = video_segment_rows(request.layout);
  s.ref_rows = std::max(0, max_over_layouts(request, s.has_cfg, [&](const layout::Layout& l) {
                          const RowSpan span = ref_lora_span(model, l);
                          return span.end - span.begin;
                        }));
  if (model.ref_lora != nullptr && model.ref_lora->row_kind() == lora::RowKind::audio)
    log("audio_lora", std::format("anyflow audio-only LoRA active: audio_rows={} of {} total rows, blocks={} slots={}, "
                                  "video rows untouched", s.ref_rows, request.layout.rows,
                                  model.ref_lora->active_block_count(), model.ref_lora->slot_count()));
  s.max_sparse_rows = max_over_layouts(request, s.has_cfg, [](const layout::Layout& l) {
    return plan::spark::sparse_rows(l.plan);
  });
  s.audio_rows = max_over_layouts(request, s.has_cfg, [](const layout::Layout& l) {
    int rows = 0;
    for (const layout::Segment& segment : l.segments)
      if (segment.kind == layout::Kind::audio) rows += segment.end - segment.begin;
    return rows;
  });
  s.video_rows = max_over_layouts(request, s.has_cfg, [](const layout::Layout& l) {
    int rows = 0;
    for (const layout::Segment& segment : l.segments)
      if (segment.kind == layout::Kind::video) rows += segment.end - segment.begin;
    return rows;
  });
  return s;
}

void layout_dit_slots(const Model& model, const DitShape& s, const Request* request, const plan::Settings& attention,
                      const H3Mode& mode, Buffers& b, plan::StepCacheState& step_cache, Slots& slots) {
  const plan::Settings mode_attn = apply_skip_reuse(attention, mode.skip_reuse);
  const detail::DitScratchBytes sc =
      detail::measure_dit_scratch(model, s.rows, s.text, s.ref_rows, mode_attn, s.max_sparse_rows, mode);

  const int inner = heads * head_dim;
  b = {};
  b.timesteps = s.timesteps;
  b.range_count = s.range_count;
  b.step_ranges_cap = s.step_ranges_cap;
  b.swiglu_chunk = sc.swiglu_chunk;
  b.qkv_chunk = sc.qkv_chunk;
  b.head_groups = sc.head_groups;
  b.ring_mode = mode.ring_mode;
  b.branch_streamed = mode.stream_branch;
  b.skip_reuse = mode.skip_reuse;
  b.attn_scratch_bytes = sc.attn_scratch;
  b.out_scratch_bytes = sc.out_scratch;
  b.mlp_scratch_bytes = sc.mlp_scratch;
  b.attn_ws_bytes = sc.attn_ws;
  b.latents.video_floats = s.video_floats;
  b.latents.floats = s.floats;

  slots.add(b.latents.noise, s.floats, setup, head);
  slots.add(b.latents.clean, s.floats, setup, head);
  slots.add(b.latents.mask, s.has_mask ? s.floats : 0, setup, head);
  slots.add(b.latents.step_noise, s.has_step_noise ? s.floats : 0, setup, head);
  slots.add(b.text_states, std::size_t(s.text) * text_dim, setup, inputs);
  slots.add(b.cond_video, s.cond_video, setup, head);
  slots.add(b.cond_audio, s.cond_audio, setup, head);
  slots.add(b.positions, std::size_t(s.rows) * 3, setup,
            detail::slot_outlives_setup(s.has_dyn_layout, s.has_spectral) ? head : setup);
  slots.add(b.curve_t, std::size_t(s.steps) * s.timesteps, setup,
            detail::slot_outlives_setup(false, s.has_spectral) ? head : setup);
  slots.add(b.x, s.floats, setup, head);
  slots.add(b.x_in, s.floats, setup, head);
  slots.add(b.denoised, s.floats, setup, head);
  slots.add(b.res_prev, s.hist >= 1 ? s.floats : 0, setup, head);
  slots.add(b.res_prev2, s.hist >= 2 ? s.floats : 0, setup, head);
  slots.add(b.text, std::size_t(s.text) * hidden, setup, head);
  slots.add(b.rope, std::size_t(s.rows) * 3 * rope_freqs * 4, setup, head);
  slots.add(b.curve, std::size_t(s.steps) * s.timesteps * curve_dim, setup, head);
  slots.add(b.ranges, std::size_t(s.steps) * s.range_count, setup, head);
  slots.add(b.step_curve, std::size_t(s.timesteps) * curve_dim, setup, head);
  slots.add(b.step_ranges, std::size_t(s.step_ranges_cap), setup, head);
  if (s.use_row_mod) {
    b.row_mod_stride = s.rows;
    slots.add(b.row_mod, std::size_t(s.steps) * s.rows, setup, head);
    slots.add(b.step_row_mod, std::size_t(s.rows), setup, head);
  }
  if (s.video_head_rows > 0) {
    b.video_head_stride = s.video_head_rows;
    slots.add(b.video_head_t, std::size_t(s.steps) * s.video_head_rows, setup, head);
  }
  if (request) {
    slots.add(b.plan_state,
              max_over_layouts(*request, false, [&](const layout::Layout& l) { return plan::state_bytes(mode_attn, l.plan, k_plan_dims); }),
              setup, head);
  }
  slots.add(b.text_rope, std::size_t(s.text) * 3 * rope_freqs * 4, setup, head);
  slots.add(b.text_order, std::size_t(heads) * s.text, setup, head);
  slots.add(b.text_range, 1, setup, head);
  slots.add(b.zeros, hidden, setup, head);
  slots.add(b.ones, hidden, setup, head);
  if (b.qkv_chunk > 0) {
    slots.add(b.qkv_stats, std::size_t(block_count * 2) * attn::chunked::stats_floats_per_slot(heads), setup, head);
    slots.add(b.qkv_v_peak_next, std::size_t(heads) * attn::head_dim, attention_in, attend);
  }

  if (s.has_spectral) {
    b.ring_capacity = spectral::ring_capacity(s.full_h, s.full_w);
    slots.add(b.spectral_eps, s.video_floats, setup, head);
    slots.add(b.spectral_scratch, spectral::kernels::scratch_bytes(s.spectral_slices, s.full_h, s.full_w), refiner, refiner);
    slots.add(b.ring_cross, std::size_t(b.ring_capacity), setup, head);
    slots.add(b.ring_power, std::size_t(b.ring_capacity), setup, head);
    slots.add(b.ring_counts, std::size_t(b.ring_capacity), setup, head);
  }

  step_cache = {};
  if (mode_attn.step_cache == plan::StepCache::tea || mode_attn.step_cache == plan::StepCache::taylor) {
    slots.add(step_cache.prev_denoised, round_up(s.floats, std::size_t(2)) + 8, setup, head);
    if (mode_attn.step_cache == plan::StepCache::taylor) slots.add(step_cache.prev2_denoised, s.floats, setup, head);
    step_cache.video_floats = s.video_floats;
  }
  if (model.refiner_pinned != nullptr) {
    b.refiner_stage_bytes =
        round_up(detail::refiner_stage_layout(model.weights).bytes_for(s.text), std::size_t(256)) + sc.refiner_work;
    slots.add(b.refiner_stage, b.refiner_stage_bytes, refiner, refiner);
  }

  slots.add(b.h, std::size_t(s.rows) * hidden, inputs, head);
  slots.add(b.video_rows, s.video_floats, inputs, inputs);
  slots.add(b.audio_rows, s.audio_floats, inputs, inputs);
  slots.add(b.adaln, std::size_t(s.timesteps) * (model.weights.dwd_rows.enabled ? 2 : 1) * modalities * 6 * hidden,
            attention_in, mlp);
  if (request) {
    slots.add(b.plan_scratch,
              max_over_layouts(*request, s.has_cfg, [&](const layout::Layout& l) { return plan::scratch_bytes(mode_attn, l.plan, heads); }),
              attention_in, attend);
  }
  slots.add(b.attn, std::size_t(s.rows) * inner, attend, attention_out);
  slots.add(b.y, std::size_t(sc.needs_full_y ? s.rows : s.text) * hidden, attention_out, mlp);
  slots.add(b.attn_scratch, std::max<std::size_t>(b.attn_scratch_bytes, 256), inputs, attend);
  slots.add(b.out_scratch, std::max<std::size_t>(b.out_scratch_bytes, 256), attention_out, attention_out);
  slots.add(b.mlp_scratch, std::max<std::size_t>(b.mlp_scratch_bytes, 256), mlp, mlp);
  slots.add(b.ref_branch_scratch, model.ref_lora ? model.ref_lora->scratch_bytes(s.ref_rows) : 0, attention_in, mlp);
  if (mode.ring_mode == RingMode::linear_2slot) {
    if (const std::size_t hdr = compute_mode_metrics(model.weights, mode).max_hdr_bytes; hdr > 0)
      slots.add(b.block_hdr_stage, hdr, attention_in, mlp);
  }
  slots.add(b.head_adaln, std::size_t(s.timesteps) * 2 * hidden, head, head);
  const bool has_f1 = model.weights.f1_audio.enabled;
  const bool has_vmlp = model.weights.f1_audio.video_mlp_enabled;
  const std::size_t f1_audio_rows = has_f1 ? std::size_t(s.audio_rows) : 0;
  const std::size_t f1_video_rows = has_vmlp ? std::size_t(std::min(s.video_rows, k_video_mlp_chunk)) : 0;
  slots.add(b.f1_h_pre, (f1_audio_rows + f1_video_rows) * hidden, setup, head);
  slots.add(b.f1_m_ref, std::max(f1_audio_rows, f1_video_rows) * hidden, setup, head);
  slots.add(b.f1_ranges, (has_f1 || has_vmlp) ? std::size_t(s.step_ranges_cap) : 0, setup, head);
  slots.add(b.f1_head_adaln, has_f1 ? std::size_t(2) * hidden : 0, setup, head);
  slots.add(b.head_rows, std::max(s.video_floats, s.audio_floats), head, head);
  if (model.weights.head.is_dynamic()) {
    slots.add(b.head_scratch.dyn_w, model.weights.head.dyn_weight_elems(), head, head);
    slots.add(b.head_scratch.dyn_b, model.weights.head.dyn_bias_elems(), head, head);
    b.head_scratch.scratch_bytes = model.weights.head.scratch_bytes();
    slots.add(b.head_scratch.scratch, b.head_scratch.scratch_bytes, head, head);
  }
}

double mode_extra_ms(const H3Mode& mode, const plan::Settings& attention, double block_compute_ms) noexcept {
  const double step_ms = double(block_count) * block_compute_ms;
  double extra = mode.head_groups == 4 ? 0.04 * step_ms
                 : mode.head_groups == 2 ? 0.015 * step_ms
                 : mode.qkv_chunk > 0 ? 0.005 * step_ms : 0.0;
  if (mode.stream_branch) extra += 0.002 * step_ms;
  if (mode.skip_reuse &&
      (attention.reuse_blocks > 0 || attention.step_cache == plan::StepCache::reuse ||
       attention.ref_cache != plan::RefCache::off))
    extra += 0.15 * step_ms;
  return extra;
}

void append_copies(std::vector<Copy>& dst, std::vector<Copy> src, std::size_t dst_offset) {
  for (Copy& c : src) { c.offset += dst_offset; dst.push_back(c); }
}

struct DitPlanPick {
  vram::Pick picked;
  std::vector<H3Mode> modes;
  std::vector<vram::Option> opts;
  std::vector<std::size_t> extra_vram;
  std::size_t budget = 0;
  bool has_blocks = false, has_block_branch = false;
};

template <class ExtraVramFn>
DitPlanPick eval_dit_modes(const Model& model, const DitShape& shape, const Request* request,
                           const plan::Settings& attention, bool record_notes, ExtraVramFn&& extra_vram_fn) {
  const Weights& w = model.weights;
  DitPlanPick out;
  out.has_block_branch = model_has_block_branch(w);
  out.has_blocks = model.heap.used() > w.non_block_bytes;
  out.modes = build_h3_modes(model, shape.rows, attention, out.has_block_branch, record_notes);

  std::array<std::size_t, block_count> block_vmm{}, branch_vmm{};
  fill_vmm_spans(model.heap.used(), w.non_block_bytes, w.block_offset, block_vmm);
  if (out.has_block_branch)
    fill_vmm_spans(model.branch_heap.used(), w.branch_non_block_bytes, w.branch_block_offset, branch_vmm);

  int device = 0;
  CUDA_CHECK(cudaGetDevice(&device));
  out.budget = vram::usable_bytes(device, model.arena.capacity() + model.heap.mapped() + model.branch_heap.mapped(),
                                  model.vram_budget);
  const double blk_ms = std::max(0.5, (double(std::max(shape.rows, 1)) / 30000.0) *
                                          (128.0 / double(std::max(1, model.profile.facts.sms))) * 8.0);
  out.opts.reserve(out.modes.size());
  out.extra_vram.reserve(out.modes.size());
  for (const H3Mode& mode : out.modes) {
    const ModeMetrics mm = compute_mode_metrics(w, mode);
    Buffers tmp_buf;
    plan::StepCacheState tmp_sc;
    Slots tmp_slots;
    layout_dit_slots(model, shape, request, attention, mode, tmp_buf, tmp_sc, tmp_slots);
    const std::size_t extra = extra_vram_fn(apply_skip_reuse(attention, mode.skip_reuse));
    out.extra_vram.push_back(extra);
    vram::Option o{
        .fixed_bytes = w.non_block_bytes +
                       (mode.stream_branch && out.has_block_branch ? w.branch_non_block_bytes : model.branch_heap.used()) +
                       extra,
        .workspace_bytes = tmp_slots.peak(),
        .ring_bytes = out.has_blocks ? mm.ring_bytes : 0,
        .extra_block_bytes = (out.has_blocks && mode.stream_branch && out.has_block_branch)
                                 ? std::span<const std::size_t>(branch_vmm)
                                 : std::span<const std::size_t>{},
        .extra_ms = mode_extra_ms(mode, attention, blk_ms),
        .non_overlap_ms = mode.ring_mode == RingMode::linear_2slot
                              ? std::clamp(double(mm.max_qkv_bytes) / (k_pcie_gbps * 1e6), 0.5, 4.0) : 0.0,
        .allow_graph = !mode.stream_branch,
    };
    out.opts.push_back(o);
  }
  const std::span<const std::size_t> block_span =
      out.has_blocks ? std::span<const std::size_t>(block_vmm) : std::span<const std::size_t>{};
  out.picked = vram::pick(out.budget, block_span, out.opts, k_pcie_gbps, blk_ms);
  return out;
}

void prepare_dit_plan(Model& model, const Request& request, const plan::Settings& attention, std::size_t stage_bytes,
                      cudaStream_t stream) {
  const Weights& w = model.weights;
  const DitShape shape = make_dit_shape(model, request);
  const DitPlanPick plan = eval_dit_modes(model, shape, &request, attention, true, [&](const plan::Settings& ma) {
    return cfg_vram_bytes(request, ma, shape.steps, shape.floats) +
           dwd_capture_bytes(request.layout, !request.dwd_adapter.empty());
  });

  int chosen_idx = plan.picked.index;
  int resident = plan.has_blocks ? plan.picked.resident_blocks : block_count;
  if (chosen_idx < 0) {
    chosen_idx = 0;
    std::size_t best_peak = std::numeric_limits<std::size_t>::max();
    for (std::size_t i = 0; i < plan.opts.size(); ++i) {
      const std::size_t pk = plan.opts[i].fixed_bytes + plan.opts[i].workspace_bytes + plan.opts[i].ring_bytes;
      if (pk < best_peak) { best_peak = pk; chosen_idx = int(i); }
    }
    resident = plan.has_blocks ? 0 : block_count;
    log("dit_stream",
        std::format("warning: tight VRAM even at resident=0 (peak_mib={:.1f} usable_mib={:.1f})",
                    double(best_peak) / (1024.0 * 1024.0), double(plan.budget) / (1024.0 * 1024.0)));
  }

  const bool streaming = plan.has_blocks && resident < block_count;
  H3Mode chosen = plan.modes[std::size_t(chosen_idx)];
  if (!streaming) { chosen.ring_mode = RingMode::none; chosen.stream_branch = false; }

  const auto prev_shape = std::tuple{model.buffers.qkv_chunk, model.buffers.head_groups,
                                     model.buffers.ring_mode, model.buffers.branch_streamed};
  Slots final_slots;
  layout_dit_slots(model, shape, &request, attention, chosen, model.buffers, model.plan.step_cache, final_slots);

  std::size_t floor_bytes = 0, slot_bytes = 0;
  if (streaming) {
    slot_bytes = compute_mode_metrics(w, chosen).slot_bytes;
    final_slots.add(model.buffers.stream_ring, 2 * slot_bytes, attention_in, mlp);
  } else if (chosen_idx == 0 && stage_bytes > final_slots.peak() &&
             model.heap.used() + model.branch_heap.used() + plan.extra_vram[0] + stage_bytes <= plan.budget) {
    floor_bytes = stage_bytes;
  }

  const std::size_t heap_used = model.heap.used(), branch_used = model.branch_heap.used();
  const std::size_t keep_bytes = streaming ? (resident > 0 ? w.block_offset[resident] : w.non_block_bytes) : heap_used;
  const std::size_t branch_keep = (streaming && chosen.stream_branch && plan.has_block_branch)
                                      ? (resident > 0 ? w.branch_block_offset[resident] : w.branch_non_block_bytes)
                                      : branch_used;
  auto changed = [](const Heap& h, std::size_t keep, std::size_t used) {
    return (keep == used) ? (h.mapped() < used) : (h.mapped() != keep);
  };
  const bool heap_changed = changed(model.heap, keep_bytes, heap_used);
  const bool branch_changed = changed(model.branch_heap, branch_keep, branch_used);
  const auto cur_shape = std::tuple{model.buffers.qkv_chunk, model.buffers.head_groups,
                                    model.buffers.ring_mode, model.buffers.branch_streamed};
  if (model.graph_cache &&
      (heap_changed || branch_changed || model.arena.capacity() != std::max(final_slots.peak(), floor_bytes) ||
       prev_shape != cur_shape))
    model.graph_cache->clear();

  if (heap_changed || branch_changed) {
    model.arena.release();
    if (heap_changed && heap_used > 0) model.heap.set_resident(keep_bytes, stream, HostPin::unpinned);
    if (branch_changed && branch_used > 0) model.branch_heap.set_resident(branch_keep, stream, HostPin::unpinned);
    gpu::sync_setup(stream);
  }
  if (heap_used > 0) model.heap.pin_host_tail(keep_bytes);
  if (branch_used > 0) model.branch_heap.pin_host_tail(branch_keep);
  final_slots.place_into(model.arena, floor_bytes);

  model.resident_blocks = resident;
  model.branch_resident_blocks = (streaming && chosen.stream_branch && plan.has_block_branch) ? resident : block_count;
  model.stream_pieces = {};
  if (streaming) {
    model.stream_pieces.slot_bytes = slot_bytes;
    const int n_streamed = block_count - resident;
    if (chosen.ring_mode == RingMode::linear_2slot) {
      model.stream_pieces.copies.reserve(std::size_t(n_streamed) * 4);
      for (int blk = resident; blk < block_count; ++blk) {
        const BlockSpan& sp = w.block_span[blk];
        for (int j = 0; j < 4; ++j) {
          std::vector<Copy> pj;
          const std::size_t lin_off = j == 0 ? round_up(sp.header_bytes, std::size_t(256)) : 0;
          if (j == 0) append_copies(pj, model.heap.host_copies(w.block_offset[blk], sp.header_bytes), 0);
          append_copies(pj, model.heap.host_copies(w.block_offset[blk] + sp.linear_offset[j], sp.linear_bytes[j]), lin_off);
          if (chosen.stream_branch && sp.branch_bytes[j] > 0) {
            append_copies(pj, model.branch_heap.host_copies(w.branch_block_offset[blk] + sp.branch_offset[j], sp.branch_bytes[j]),
                          round_up(lin_off + sp.linear_bytes[j], std::size_t(256)));
          }
          model.stream_pieces.copies.push_back(std::move(pj));
        }
      }
    } else {
      model.stream_pieces.copies.reserve(std::size_t(n_streamed));
      for (int blk = resident; blk < block_count; ++blk) {
        std::vector<Copy> pb = model.heap.host_copies(w.block_offset[blk], w.block_bytes[blk]);
        if (chosen.stream_branch && w.branch_block_bytes[blk] > 0)
          append_copies(pb, model.branch_heap.host_copies(w.branch_block_offset[blk], w.branch_block_bytes[blk]),
                        round_up(w.block_bytes[blk], std::size_t(256)));
        model.stream_pieces.copies.push_back(std::move(pb));
      }
    }
    log("dit_stream",
        std::format("resident={}/{} streamed={} ring={} ring_mib={:.1f} arena_mib={:.1f} heap_mib={:.1f} branch_mib={:.1f}",
                    resident, block_count, n_streamed, k_ring_names[int(chosen.ring_mode)],
                    double(2 * slot_bytes) / (1024.0 * 1024.0), double(model.arena.capacity()) / (1024.0 * 1024.0),
                    double(model.heap.mapped()) / (1024.0 * 1024.0),
                    double(model.branch_heap.mapped()) / (1024.0 * 1024.0)));
  }

  const std::size_t peak_mib =
      (keep_bytes + branch_keep + model.arena.capacity() + plan.extra_vram[std::size_t(chosen_idx)] + vram::k_ctx_overhead_bytes) >> 20;
  perf::state().set_vram_plan(std::format(
      "resident={}/{},ring={},qkv_chunk={},head_groups={},branch_stream={},peak_mib={}",
      resident, block_count, k_ring_names[int(model.buffers.ring_mode)], model.buffers.qkv_chunk,
      model.buffers.head_groups, model.buffers.branch_streamed ? "on" : "off", peak_mib));
}

void rebind_layout(Model& model, const plan::Settings& attention, const layout::Layout& lay, __nv_bfloat16* rope,
                   plan::Resources& res, void* state, cudaStream_t stream) {
  Buffers& b = model.buffers;
  detail::upload(b.positions, lay.positions, stream);
  embed::build_rope(b.positions, lay.rows, model.weights.inv_freq, rope, stream);
  plan::release_caches(res);
  plan::begin(attention, lay.plan, k_plan_dims, res, state, stream);
}

struct SpectralRun {
  spectral::RunPlan plan;
  int h = 0, w = 0, hist_reset = 0, slices = 0;
  float video_sigma = 0.f;
  std::vector<float> video_sigmas;
  layout::Layout layout, layout_uncond;

  explicit SpectralRun(const Request& request)
      : plan(spectral::make_run_plan(request)), slices(plan.channels * plan.frames), video_sigma(request.sigmas.front()),
        video_sigmas(request.sigmas) {
    std::tie(h, w) = spectral::initial_size(plan);
  }
  bool coarse() const noexcept { return h != plan.full_h || w != plan.full_w; }
  std::size_t floats_at(int rows_h, int rows_w) const noexcept { return std::size_t(slices) * rows_h * rows_w; }
  StepView view(const Request& request, const layout::Layout& lay, int step) const {
    const float next = request.sigmas[std::size_t(step) + 1];
    return {&lay, h, w, {video_sigma, request.sigmas[std::size_t(step)], next, next}};
  }
};

void bind_spectral_size(Model& model, const Request& request, const plan::Settings& attention, bool has_cfg,
                        CfgState& cfg, SpectralRun& sp, cudaStream_t stream) {
  Buffers& b = model.buffers;
  sp.layout = layout::resize_video(request.layout, sp.h, sp.w);
  rebind_layout(model, attention, sp.layout, b.rope, model.plan, b.plan_state, stream);
  if (has_cfg) {
    sp.layout_uncond = layout::resize_video(request.layout_uncond, sp.h, sp.w);
    rebind_layout(model, attention, sp.layout_uncond, cfg.rope, cfg.plan, cfg.plan_state, stream);
  }
  if (model.graph_cache) model.graph_cache->clear();
}

struct ModulationSlot {
  norm::Range* ranges = nullptr;
  int range_count = 0;
  std::int32_t* row_mod = nullptr;
  int row_mod_stride = 0;
  bool is_main = false;
};

void upload_modulation_slot(Model& model, const Request& request, const StepView& view, int step,
                            const ModulationSlot& slot, cudaStream_t stream) {
  using detail::upload;
  Buffers& b = model.buffers;
  const Modulation mod = assign_modulation(request, view, diff_threshold_for_step(request, step));
  if (int(mod.ranges.size()) > slot.range_count || int(mod.timesteps.size()) > b.timesteps)
    throw std::runtime_error("spectral: a resized layout needs more modulation slots than were planned");
  std::vector<norm::Range> ranges(std::size_t(slot.range_count));
  std::copy(mod.ranges.begin(), mod.ranges.end(), ranges.begin());
  upload(slot.ranges + std::size_t(step) * slot.range_count, ranges, stream);
  if (slot.row_mod) {
    std::vector<std::int32_t> row_mod(std::size_t(slot.row_mod_stride), 0);
    std::copy(mod.row_mod.begin(), mod.row_mod.begin() + std::min(mod.row_mod.size(), row_mod.size()), row_mod.begin());
    upload(slot.row_mod + std::size_t(step) * slot.row_mod_stride, row_mod, stream);
  }
  if (!slot.is_main) return;
  std::vector<float> t(std::size_t(b.timesteps), 0.f);
  std::copy(mod.timesteps.begin(), mod.timesteps.end(), t.begin());
  float* t_dev = b.curve_t + std::size_t(step) * b.timesteps;
  upload(t_dev, t, stream);
  embed::sample_curve(model.weights.curve_table, t_dev, b.timesteps,
                      b.curve + std::size_t(step) * b.timesteps * curve_dim, stream);
  if (b.video_head_t) {
    std::vector<std::int32_t> head_t(std::size_t(b.video_head_stride), mod.video_t);
    if (!mod.video_head_t.empty()) std::copy(mod.video_head_t.begin(), mod.video_head_t.end(), head_t.begin());
    upload(b.video_head_t + std::size_t(step) * b.video_head_stride, head_t, stream);
  }
}

void refresh_spectral_step(Model& model, const Request& request, bool has_cfg, CfgState& cfg, const SpectralRun& sp,
                           int step, cudaStream_t stream) {
  const Buffers& b = model.buffers;
  upload_modulation_slot(model, request, sp.view(request, sp.layout, step), step,
                         {b.ranges, b.range_count, b.row_mod, b.row_mod_stride, true}, stream);
  if (has_cfg)
    upload_modulation_slot(model, cfg.req, sp.view(request, sp.layout_uncond, step), step,
                           {cfg.ranges, cfg.range_count, cfg.row_mod, cfg.row_mod_stride, false}, stream);
}

spectral::RingStats observe_rings(const Buffers& b, const SpectralRun& sp, cudaStream_t stream) {
  const int rings = std::min(b.ring_capacity, spectral::kernels::k_max_spectral_rings);
  spectral::kernels::ring_stats(b.x, b.denoised, b.ring_cross, b.ring_power, b.ring_counts, rings, b.spectral_scratch,
                                sp.slices, sp.h, sp.w, stream);
  std::vector<double> cross(std::size_t(rings), 0.0);
  std::vector<double> power(std::size_t(rings), 0.0);
  std::vector<int> counts(std::size_t(rings), 0);
  CUDA_CHECK(cudaMemcpyAsync(cross.data(), b.ring_cross, cross.size() * sizeof(double), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(power.data(), b.ring_power, power.size() * sizeof(double), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(counts.data(), b.ring_counts, counts.size() * sizeof(int), cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
  for (std::size_t ring = 0; ring < counts.size(); ++ring) {
    const double samples = double(counts[ring]) * sp.slices;
    cross[ring] = samples > 0.0 ? cross[ring] / samples : 0.0;
    power[ring] = samples > 0.0 ? power[ring] / samples : 0.0;
  }
  return {std::move(cross), std::move(power), std::move(counts)};
}

const float* fit_noise(const Buffers& b, const SpectralRun& sp, const float* full_noise, int h, int w, float* coarse_out,
                       cudaStream_t stream) {
  if (h == sp.plan.full_h && w == sp.plan.full_w) return full_noise;
  spectral::kernels::init_coarse(full_noise, nullptr, coarse_out, b.spectral_scratch, sp.slices, sp.plan.full_h,
                                 sp.plan.full_w, h, w, stream);
  return coarse_out;
}

void step_audio_spectral(const Buffers& b, const Request& request, int step, const float* step_noise, const detail::StepHistory& hist,
                         cudaStream_t stream) {
  const Latents& latents = b.latents;
  const std::size_t audio_floats = latents.floats - latents.video_floats;
  if (audio_floats == 0) return;
  const auto at_audio = [&](const float* p) { return p ? p + latents.video_floats : nullptr; };
  const StepCoeffs audio_c = step_coeffs(request.sampler, request.sigmas, step, request.shift_video);
  const float* audio_eps = audio_c.c_eps != 0.f ? at_audio(step_noise) : nullptr;
  steps::linear(b.x + latents.video_floats, b.denoised + latents.video_floats, at_audio(hist.d1(step)),
                at_audio(hist.d2(step)), audio_eps, audio_floats, audio_c, stream);
}

void step_video_spectral(const Buffers& b, const Request& request, int step, const SpectralRun& sp, const float* step_noise,
                         const detail::StepHistory& hist, cudaStream_t stream) {
  std::vector<float> sub(sp.video_sigmas.begin() + sp.hist_reset, sp.video_sigmas.end());
  const int rel = step - sp.hist_reset;
  sub[std::size_t(rel)] = sp.video_sigma;
  const StepCoeffs video_c = step_coeffs(request.sampler, sub, rel, request.shift_video);
  const float* video_eps = nullptr;
  if (video_c.c_eps != 0.f) {
    if (step_noise == nullptr) throw std::runtime_error("spectral: the sampler needs step noise but none was staged");
    video_eps = fit_noise(b, sp, step_noise, sp.h, sp.w, b.x_in, stream);
  }
  steps::linear(b.x, b.denoised, hist.d1(rel), hist.d2(rel), video_eps, sp.floats_at(sp.h, sp.w), video_c, stream);
}

void grow_spectral(Buffers& b, const Request& request, SpectralRun& sp, int step, std::pair<int, int> next,
                   cudaStream_t stream) {
  const float t_next = request.sigmas[std::size_t(step) + 1];
  const double ratio = spectral::effective_ratio(sp.h, sp.w, next.first, next.second);
  const float scale = float(spectral::kappa(t_next, ratio));
  const float t_aligned = float(spectral::align_timestep(t_next, ratio));
  spectral::kernels::expand_and_align(b.x, b.spectral_eps, b.x_in, b.spectral_scratch, sp.slices, sp.plan.full_h,
                                      sp.plan.full_w, sp.h, sp.w, next.first, next.second, t_next, scale, stream);
  CUDA_CHECK(cudaMemcpyAsync(b.x, b.x_in, sp.floats_at(next.first, next.second) * sizeof(float),
                             cudaMemcpyDeviceToDevice, stream));
  log("spectral", std::format("step={} {}x{}->{}x{} r={:.3f} tv={:.4f}->{:.4f} ta={:.4f}", step, sp.h, sp.w, next.first,
                              next.second, ratio, sp.video_sigma, t_aligned, t_next));
  sp.h = next.first, sp.w = next.second;
  sp.video_sigma = t_aligned;
  sp.video_sigmas[std::size_t(step) + 1] = t_aligned;
  sp.hist_reset = step + 1;
}

void grow_spectral_lcm(const Buffers& b, const Request& request, SpectralRun& sp, int step, std::pair<int, int> next,
                       const float* step_noise, cudaStream_t stream) {
  const float t_next = request.sigmas[std::size_t(step) + 1];
  const double ratio = spectral::effective_ratio(sp.h, sp.w, next.first, next.second);
  spectral::kernels::expand_and_align(b.denoised, b.spectral_eps, b.x, b.spectral_scratch, sp.slices, sp.plan.full_h,
                                      sp.plan.full_w, sp.h, sp.w, next.first, next.second, 0.f, float(ratio), stream);
  if (t_next > 0.f) {
    if (step_noise == nullptr) throw std::runtime_error("spectral: the sampler needs step noise but none was staged");
    const float* eps = fit_noise(b, sp, step_noise, next.first, next.second, b.x_in, stream);
    steps::linear(b.x, nullptr, nullptr, nullptr, eps, sp.floats_at(next.first, next.second),
                  {1.f - t_next, 0.f, 0.f, 0.f, t_next}, stream);
  }
  log("spectral", std::format("step={} {}x{}->{}x{} r={:.3f} lcm tv={:.4f}->{:.4f} ta={:.4f}", step, sp.h, sp.w, next.first,
                              next.second, ratio, sp.video_sigma, t_next, t_next));
  sp.h = next.first, sp.w = next.second;
  sp.video_sigma = t_next;
  sp.video_sigmas[std::size_t(step) + 1] = t_next;
  sp.hist_reset = step + 1;
}

constexpr float k_max_observed_sigma = 0.90f;

constexpr int k_tone_phases = 5;

bool read_tone_anchor(const std::filesystem::path& path, std::vector<double>& ref) {
  std::error_code ec;
  if (!std::filesystem::exists(path, ec)) return false;
  const std::string name = path.string();
  std::ifstream in(path);
  std::string header;
  if (!in || !std::getline(in, header))
    throw parse::ValidationError("tone-anchor: cannot read " + name, "tone-anchor");
  const std::string want = std::format("tela-tone-anchor v1 channels={} phases={}", latent_channels, k_tone_phases);
  while (!header.empty() && (header.back() == '\r' || header.back() == ' ')) header.pop_back();
  if (header != want)
    throw parse::ValidationError("tone-anchor: " + name + " has header '" + header + "', expected '" + want + "'", "tone-anchor");
  ref.assign(std::size_t(latent_channels) * k_tone_phases, 0.0);
  for (double& v : ref)
    if (!(in >> v) || !std::isfinite(v))
      throw parse::ValidationError("tone-anchor: " + name + " is malformed (expected " +
                                       std::to_string(ref.size()) + " finite values)", "tone-anchor");
  std::string extra;
  if (in >> extra) throw parse::ValidationError("tone-anchor: " + name + " has trailing data", "tone-anchor");
  return true;
}

void write_tone_anchor(const std::filesystem::path& path, const std::vector<double>& ref) {
  std::filesystem::path tmp = path;
  tmp += ".tmp";
  {
    std::ofstream out(tmp, std::ios::trunc);
    out << std::format("tela-tone-anchor v1 channels={} phases={}\n", latent_channels, k_tone_phases);
    char buf[64];
    for (const double v : ref) {
      std::snprintf(buf, sizeof buf, "%.9g\n", v);
      out << buf;
    }
    out.flush();
    if (!out) throw std::runtime_error("tone-anchor: cannot write " + tmp.string());
  }
  std::error_code ec;
  std::filesystem::rename(tmp, path, ec);
  if (ec) throw std::runtime_error("tone-anchor: cannot rename " + tmp.string() + " to " + path.string() + ": " + ec.message());
}

void apply_tone_anchor(const Request& request, float* denoised, int h, int w, int step, int steps, cudaStream_t stream) {
  if (request.tone_anchor.empty()) return;
  const int max_step = steps - 2;
  if (steps < 3) {
    static bool logged = false;
    if (!logged) log("tone-anchor", std::format("needs >= 3 steps, got {}; skipped", steps)), logged = true;
    return;
  }
  const int t = request.video_t;
  if (step > max_step || t <= 0) return;
  constexpr int P = k_tone_phases;
  const std::size_t plane = std::size_t(h) * w, total = std::size_t(latent_channels) * t * plane;
  std::vector<float> host(total);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  CUDA_CHECK(cudaMemcpy(host.data(), denoised, total * sizeof(float), cudaMemcpyDeviceToHost));
  std::vector<double> mean(std::size_t(latent_channels) * t);
  for (int c = 0; c < latent_channels; ++c)
    for (int f = 0; f < t; ++f) {
      const float* p = host.data() + (std::size_t(c) * t + f) * plane;
      double sum = 0.0;
      for (std::size_t i = 0; i < plane; ++i) sum += p[i];
      mean[std::size_t(c) * t + f] = sum / double(plane);
    }
  std::vector<double> ref;
  const bool from_file = read_tone_anchor(request.tone_anchor, ref);
  if (!from_file) {
    ref.assign(std::size_t(latent_channels) * P, 0.0);
    for (int c = 0; c < latent_channels; ++c)
      for (int p = 0; p < P; ++p) {
        int n = 0;
        for (int f = p; f < t; f += P) ref[std::size_t(c) * P + p] += mean[std::size_t(c) * t + f], ++n;
        if (n > 0) ref[std::size_t(c) * P + p] /= n;
      }
    if (step == max_step) write_tone_anchor(request.tone_anchor, ref);
  }
  if (step < max_step)
    for (int c = 0; c < latent_channels; ++c) {
      double level = 0.0;
      for (int f = 0; f < t; ++f) level += ref[std::size_t(c) * P + f % P] / t;
      for (int p = 0; p < P; ++p) ref[std::size_t(c) * P + p] = level;
    }
  const int apply_from = from_file ? std::clamp(request.tone_anchor_skip_t, 0, t) : 0;
  double max_dev = 0.0;
  for (int c = 0; c < latent_channels; ++c)
    for (int f = apply_from; f < t; ++f) {
      float* p = host.data() + (std::size_t(c) * t + f) * plane;
      const double shift = ref[std::size_t(c) * P + f % P] - mean[std::size_t(c) * t + f];
      max_dev = std::max(max_dev, std::abs(shift));
      for (std::size_t i = 0; i < plane; ++i) p[i] = float(p[i] + shift);
    }
  CUDA_CHECK(cudaMemcpy(denoised, host.data(), total * sizeof(float), cudaMemcpyHostToDevice));
  log("tone-anchor", std::format("step={} {}x{} ref={} skip_t={} max_dev={:.4f}", step, h, w, from_file ? "file" : "self", apply_from, max_dev));
}

constexpr int k_x0_tail_max_t = 17;

struct X0Tail {
  Arena arena;
  float* dev = nullptr;
  int t = 0;
  bool captured = false;

  void reserve(const Request& request) {
    if (!request.capture_x0_prev || request.sigmas.size() < 3) return;
    t = std::min(request.video_t, k_x0_tail_max_t);
    arena.resize(std::size_t(latent_channels) * t * request.video_h * request.video_w * sizeof(float));
    dev = reinterpret_cast<float*>(arena.at(0));
  }

  void capture(const Request& request, const float* denoised, int h, int w, cudaStream_t stream) {
    if (h != request.video_h || w != request.video_w) {
      log("context", std::format("save-x0-tail: step N-1 ran at {}x{} (not full {}x{}), tail not captured", w * 16, h * 16,
                                 request.video_w * 16, request.video_h * 16));
      return;
    }
    const std::size_t plane = std::size_t(h) * w, run = std::size_t(t) * plane * sizeof(float);
    CUDA_CHECK(cudaMemcpy2DAsync(dev, run, denoised + std::size_t(request.video_t - t) * plane,
                                 std::size_t(request.video_t) * plane * sizeof(float), run, latent_channels,
                                 cudaMemcpyDeviceToDevice, stream));
    captured = true;
  }

  void download(const Request& request, Result& result, cudaStream_t stream) const {
    if (!captured) return;
    result.x0_prev_video.resize(std::size_t(latent_channels) * t * request.video_h * request.video_w);
    CUDA_CHECK(cudaMemcpyAsync(result.x0_prev_video.data(), dev, result.x0_prev_video.size() * sizeof(float),
                               cudaMemcpyDeviceToHost, stream));
    result.x0_prev_t = t, result.x0_prev_h = request.video_h, result.x0_prev_w = request.video_w;
  }
};

void run_denoise_loop(Model& model, const Request& request, const plan::Settings& planned_attention, bool has_cfg, bool has_dwd,
                      CfgState& cfg, Arena& dwd_cap_arena, DwdCapture& dwd_capture, X0Tail& x0_tail, Result& result,
                      const TimerEvents& timer, cudaStream_t stream) {
  const plan::Settings attention = spectral::stage_attention(request, planned_attention);
  if (has_dwd && has_cfg)
    throw std::runtime_error("dwd_adapter: --dwd-adapter does not support CFG (--cfg > 1.0); use --cfg 1.0 or omit --dwd-adapter");
  Buffers& b = model.buffers;
  const int steps = int(request.sigmas.size()) - 1;
  const int dwd_video_rows = video_segment_rows(request.layout);
  const std::size_t floats = b.latents.floats;

  StepCacheRunner cache;
  cache.init(model, request, attention);
  detail::StepHistory hist{b.res_prev, b.res_prev2};
  StepNoiseStage noise_stage;
  if (b.latents.step_noise != nullptr && noise_count(request.sampler, request.sigmas) > 0) noise_stage.init(floats);

  std::optional<SpectralRun> coarse_run;
  if (request.spectral.active()) {
    coarse_run.emplace(request);
    if (!coarse_run->coarse()) {
      coarse_run.reset();
    } else {
      spectral::kernels::init_coarse(b.latents.noise, b.spectral_eps, b.x, b.spectral_scratch, coarse_run->slices,
                                     coarse_run->plan.full_h, coarse_run->plan.full_w, coarse_run->h, coarse_run->w, stream);
      bind_spectral_size(model, request, attention, has_cfg, cfg, *coarse_run, stream);
    }
  }

  auto run_one_step = [&](int step, bool skip) {
    if (step > 0 && request.use_no_kf_layout(request.sigmas[step]) != request.use_no_kf_layout(request.sigmas[step - 1])) {
      auto rebind = [&](const layout::Layout& lay, __nv_bfloat16* rope, plan::Resources& res, void* state) {
        rebind_layout(model, attention, lay, rope, res, state, stream);
      };
      if (has_cfg && cfg.req.layout_no_kf.rows > 0)
        rebind(cfg.req.active_layout(request.sigmas[step]), cfg.rope, cfg.plan, cfg.plan_state);
      rebind(request.active_layout(request.sigmas[step]), b.rope, model.plan, b.plan_state);
      b.qkv_stats_valid.fill(false);
    }
    const auto capture_x0 = [&] {
      if (x0_tail.dev != nullptr && step == steps - 2)
        x0_tail.capture(request, b.denoised, coarse_run ? coarse_run->h : request.video_h,
                        coarse_run ? coarse_run->w : request.video_w, stream);
    };
    if (skip) {
      cache.run_cached_step(attention, request, b, hist, step, steps, &noise_stage, stream);
      capture_x0();
      return;
    }
    if (coarse_run) refresh_spectral_step(model, request, has_cfg, cfg, *coarse_run, step, stream);
    mask_input(request, b.latents, step, b.x, b.x_in, stream);
    const DwdCapture* cap_ptr = nullptr;
    if (has_dwd && step == steps - 1 && dwd_video_rows > 0) {
      dwd_cap_arena.resize(dwd_capture_bytes(request.layout, true));
      Bump da = Bump::over(dwd_cap_arena.at(0), dwd_cap_arena.capacity());
      dwd_capture.video_h = da.alloc<__nv_bfloat16>(std::size_t(dwd_video_rows) * hidden, 256);
      dwd_capture.t_emb = da.alloc<float>(curve_dim, 256);
      cap_ptr = &dwd_capture;
    }
    const StepView main_view = coarse_run ? coarse_run->view(request, coarse_run->layout, step) : StepView{};
    const StepView* main_ptr = coarse_run ? &main_view : nullptr;
    evaluate_with_capture(model, request, step, attention, b.x_in, b.denoised, cap_ptr, stream, main_ptr);
    if (has_cfg) {
      {
        CfgSwapGuard guard(model, cfg);
        const StepView uncond_view = coarse_run ? coarse_run->view(request, coarse_run->layout_uncond, step) : StepView{};
        evaluate(model, cfg.req, step, attention, b.x_in, cfg.denoised, stream, coarse_run ? &uncond_view : nullptr);
      }
      if (coarse_run) {
        const std::size_t audio_floats = floats - b.latents.video_floats;
        steps::cfg_combine(b.denoised, cfg.denoised, request.cfg_scale, coarse_run->floats_at(coarse_run->h, coarse_run->w), stream);
        steps::cfg_combine(b.denoised + b.latents.video_floats, cfg.denoised + b.latents.video_floats,
                           request.cfg_scale, audio_floats, stream);
      } else {
        steps::cfg_combine(b.denoised, cfg.denoised, request.cfg_scale, floats, stream);
      }
    }
    mask_output(request, b.latents, step, b.denoised, stream);
    apply_tone_anchor(request, b.denoised, coarse_run ? coarse_run->h : request.video_h, coarse_run ? coarse_run->w : request.video_w, step, steps, stream);
    capture_x0();
    if (step + 1 < steps) cache.snapshot(b, stream);
    if (!coarse_run) {
      step_sampler_staged(request, b.latents, step, b.denoised, hist.d1(step), hist.d2(step), b.x, stream, &noise_stage);
    } else {
      const float* step_noise = nullptr;
      if (request.sampler == Sampler::lcm && request.sigmas[std::size_t(step) + 1] > 0.f) {
        stage_step_noise(request, b.latents, step, stream, &noise_stage);
        step_noise = b.latents.step_noise;
      }
      std::pair<int, int> next{coarse_run->h, coarse_run->w};
      const bool at_full = !coarse_run->coarse();
      if (!at_full && step + 1 < steps) {
        const bool online = coarse_run->plan.config.mode == spectral::Mode::online && step + 2 < steps;
        const bool observed = online && is_posterior_mean_sampler(request.sampler) && coarse_run->video_sigma <= k_max_observed_sigma;
        const spectral::RingStats stats = observed ? observe_rings(b, *coarse_run, stream) : spectral::RingStats{};
        next = spectral::next_size(coarse_run->plan, step, coarse_run->video_sigma, coarse_run->h, coarse_run->w,
                                   observed ? &stats : nullptr);
      }
      const bool grows = next.first != coarse_run->h || next.second != coarse_run->w;
      step_audio_spectral(b, request, step, step_noise, hist, stream);
      if (grows && request.sampler == Sampler::lcm) {
        grow_spectral_lcm(b, request, *coarse_run, step, next, step_noise, stream);
        bind_spectral_size(model, request, attention, has_cfg, cfg, *coarse_run, stream);
        cache.consec_skips = 0;
        return;
      }
      step_video_spectral(b, request, step, *coarse_run, step_noise, hist, stream);
      if (step + 1 < steps && history_count(request.sampler) > 0) hist.push(b.denoised, floats, stream);
      if (grows) {
        grow_spectral(b, request, *coarse_run, step, next, stream);
        bind_spectral_size(model, request, attention, has_cfg, cfg, *coarse_run, stream);
      } else if (step + 1 < steps) {
        coarse_run->video_sigma = request.sigmas[std::size_t(step) + 1];
      }
      cache.consec_skips = 0;
      return;
    }
    if (step + 1 < steps) hist.push(b.denoised, floats, stream);
    cache.consec_skips = 0;
  };

  const bool defer_sync = steps > 1 && !cache.active && !coarse_run && request.layout_no_kf.rows == 0 &&
                          !(model.progress && model.progress->on_step_x0) && !gpu::is_paced();
  if (defer_sync) {
    std::vector<gpu::Event> marks;
    marks.reserve(std::size_t(steps + 1));
    for (int i = 0; i <= steps; ++i) marks.push_back(gpu::Event::create(0));
    marks[0].record(stream);
    for (int step = 0; step < steps; ++step) {
      perf::Range nvtx_step("dit_step");
      run_one_step(step, false);
      marks[std::size_t(step + 1)].record(stream);
    }
    marks[std::size_t(steps)].sync();
    result.step_ms.reserve(std::size_t(steps));
    for (int step = 0; step < steps; ++step) {
      float ms = 0.f;
      CUDA_CHECK(cudaEventElapsedTime(&ms, marks[std::size_t(step)], marks[std::size_t(step + 1)]));
      result.step_ms.push_back(double(ms));
    }
    return;
  }

  for (int step = 0; step < steps; ++step) {
    perf::Range nvtx_step("dit_step");
    const bool skip = cache.should_skip(attention, step, steps);
    const int eval_h = coarse_run ? coarse_run->h : request.video_h, eval_w = coarse_run ? coarse_run->w : request.video_w;
    result.step_ms.push_back(timer.elapsed_ms(stream, [&] { run_one_step(step, skip); }));
    cache.finish_snapshot();
    if (model.progress && model.progress->on_step_x0) {
      model.progress->on_step_x0(model.progress->ctx, step, steps, b.denoised, true,
                                 request.video_t, eval_h, eval_w, result.step_ms.back(), stream);
    }
    cache.log_step(attention, step, steps, skip, result.step_ms.back());
  }
}

}

void mask_input(const Request& request, const Latents& latents, int step, const float* x, float* x_in,
                cudaStream_t stream) {
  float audio_factor = 1.f;
  if (latents.mask != nullptr) {
    const float sigma = sigma_at(request, step);
    if (request.audio_scale != 1.f) {
      const float sigma_v = std::max(sigma, 1e-6f);
      audio_factor = (sigma_v / shift_sigma(sigma_v, request.shift_video, request.shift_audio)) / request.audio_scale;
    }
  }
  steps::mask_input(x, latents.noise, latents.clean, latents.mask, x_in, latents.video_floats, latents.floats,
                    request.visual_aug, audio_factor, stream, diff_threshold_for_step(request, step, false));
}

void mask_output(const Latents& latents, float* denoised, cudaStream_t stream) {
  steps::mask_output(latents.clean, latents.mask, denoised, latents.floats, stream);
}

void mask_output(const Request& request, const Latents& latents, int step, float* denoised, cudaStream_t stream) {
  steps::mask_output(latents.clean, latents.mask, denoised, latents.floats, stream,
                     diff_threshold_for_step(request, step, true), latents.video_floats);
}

void step_sampler(const Request& request, const Latents& latents, int step, const float* denoised, const float* prev,
                  const float* prev2, float* x, cudaStream_t stream) {
  step_sampler_staged(request, latents, step, denoised, prev, prev2, x, stream, nullptr);
}

FitEstimate estimate_fit(const Model& model, int rows, int text, int ref_rows, int max_sparse_rows,
                         std::size_t floats, int steps, const plan::Settings& attention,
                         bool has_cfg, bool has_dwd) {
  const DitShape shape{.rows = rows, .text = std::max(1, text), .ref_rows = ref_rows,
                       .max_sparse_rows = max_sparse_rows, .steps = std::max(1, steps),
                       .timesteps = 4, .hist = 1, .floats = floats, .video_floats = floats, .has_mask = true};
  const DitPlanPick r = eval_dit_modes(model, shape, nullptr, attention, false, [&](const plan::Settings& ma) {
    std::size_t extra = has_dwd ? std::size_t(rows) * hidden * sizeof(__nv_bfloat16) : 0;
    if (has_cfg)
      extra += floats * sizeof(float) + std::size_t(shape.text) * hidden * sizeof(__nv_bfloat16) +
               std::size_t(rows) * 3 * rope_freqs * 4 * sizeof(__nv_bfloat16);
    if (ma.reuse_blocks > 0 || ma.step_cache == plan::StepCache::reuse)
      extra += std::size_t(rows) * heads * head_dim * sizeof(__nv_bfloat16);
    return extra;
  });
  return {r.picked.index >= 0, r.picked.peak_bytes + vram::k_ctx_overhead_bytes};
}

void prepare(Model& model, const Request& request, const plan::Settings& attention, std::size_t stage_bytes,
             cudaStream_t stream) {
  const plan::Settings eff_attn = effective_step_attention(request, attention, false);
  prepare_dit_plan(model, request, eff_attn, stage_bytes, stream);
}

Result render(Model& model, const Request& request, const plan::Settings& attention, cudaStream_t stream) {
  const plan::Settings eff_attn = apply_skip_reuse(effective_step_attention(request, attention, true),
                                                   model.buffers.skip_reuse);
  const int text = detail::text_rows(request);
  const int steps = int(request.sigmas.size()) - 1;
  const bool has_cfg = request.has_cfg();
  const int text_u = has_cfg ? int(request.text_uncond.size() / text_dim) : 0;
  const bool has_dwd = !request.dwd_adapter.empty();

  CfgState cfg;
  CfgGraphGuard cfg_graph_guard{model, has_cfg};
  Buffers& b = model.buffers;
  b.qkv_stats_valid.fill(false);
  b.qkv_cfg_branch = 0;
  upload_request_inputs(model, request, stream);
  detail::init_render_tables(model, request, eff_attn, stream);
  if (has_cfg) prepare_cfg_state(model, request, eff_attn, steps, text_u, b.latents.floats, cfg, stream);

  const std::size_t video_floats = b.latents.video_floats, floats = b.latents.floats;
  Result result;
  TimerEvents timer;
  result.refiner_ms = timer.elapsed_ms(stream, [&] {
    run_refiner(model, b.text_states, text, b.text, stream);
    if (has_cfg) {
      if (text_u != text) detail::init_text_tables(model, text_u, stream);
      CUDA_CHECK(cudaMemcpyAsync(b.text_states, request.text_uncond.data(),
                                 request.text_uncond.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
      run_refiner(model, b.text_states, text_u, cfg.text, stream);
    }
  });

  Arena dwd_cap_arena;
  DwdCapture dwd_capture{};
  X0Tail x0_tail;
  x0_tail.reserve(request);
  run_denoise_loop(model, request, eff_attn, has_cfg, has_dwd, cfg, dwd_cap_arena, dwd_capture, x0_tail, result, timer, stream);

  result.video.resize(video_floats);
  result.audio.resize(floats - video_floats);
  {
    gpu::StreamSyncGuard d2h_guard{stream};
    CUDA_CHECK(cudaMemcpyAsync(result.video.data(), b.x, video_floats * sizeof(float), cudaMemcpyDeviceToHost, stream));
    x0_tail.download(request, result, stream);
    if (!result.audio.empty())
      CUDA_CHECK(cudaMemcpyAsync(result.audio.data(), b.x + video_floats, result.audio.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    plan::sync(model.plan);
    if (model.ref_lora) model.ref_lora->sync();
    gpu::sync_download(stream);
    d2h_guard.dismiss();
  }

  if (has_dwd && dwd_capture.video_h != nullptr)
    run_dwd_head(model, request, dwd_capture, cfg, result, stream);
  return result;
}

}
