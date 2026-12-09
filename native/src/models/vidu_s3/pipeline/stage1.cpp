#include "models/vidu_s3/pipeline/types.h"

#include "core/arena.h"
#include "core/check.h"
#include "core/math.h"
#include "models/vidu_s3/kv_cache.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numbers>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace h3::vidu_s3 {
namespace {

struct CpuNormalRng {
  std::mt19937_64 eng;
  explicit CpuNormalRng(std::uint64_t seed) : eng(seed) {}

  void fill(float* out, std::size_t count) {
    std::size_t i = 0;
    while (i < count) {
      const double u1 = std::max(static_cast<double>(eng() >> 11) * 0x1p-53, 1e-30);
      const double u2 = static_cast<double>(eng() >> 11) * 0x1p-53;
      const double r = std::sqrt(-2.0 * std::log(u1));
      const double theta = 2.0 * std::numbers::pi * u2;
      out[i++] = static_cast<float>(r * std::cos(theta));
      if (i < count) out[i++] = static_cast<float>(r * std::sin(theta));
    }
  }
};

void write_thwc_f32_into_cthw(const float* thwc, int frames, std::size_t hw, int c, float* cthw, int t_total,
                              int t_begin) {
  for (int f = 0; f < frames; ++f) {
    for (std::size_t p = 0; p < hw; ++p) {
      const float* row = thwc + (static_cast<std::size_t>(f) * hw + p) * static_cast<std::size_t>(c);
      for (int ch = 0; ch < c; ++ch) {
        const std::size_t dst_idx =
            (static_cast<std::size_t>(ch) * static_cast<std::size_t>(t_total) + static_cast<std::size_t>(t_begin + f)) *
                hw +
            p;
        cthw[dst_idx] = row[ch];
      }
    }
  }
}

}  // namespace

std::vector<__nv_bfloat16> cthw_frame_to_thwc_bf16(const float* cthw, int c, int t_total, int t_idx, std::size_t hw) {
  std::vector<__nv_bfloat16> out(hw * static_cast<std::size_t>(c));
  for (int ch = 0; ch < c; ++ch) {
    const float* plane =
        cthw + (static_cast<std::size_t>(ch) * static_cast<std::size_t>(t_total) + static_cast<std::size_t>(t_idx)) * hw;
    for (std::size_t p = 0; p < hw; ++p) {
      out[p * static_cast<std::size_t>(c) + static_cast<std::size_t>(ch)] = __float2bfloat16_rn(plane[p]);
    }
  }
  return out;
}

std::vector<float> run_stage1(const RenderPlan& plan, const Stage0Data& s0, const BackboneConfig& cfg, int device,
                              Dit& dit, std::uint64_t seed, cudaStream_t stream, const RenderHooks& hooks,
                              int& streamed_blocks, int& progress_step, int total_steps,
                              std::vector<double>& step_ms) {
  ScopeGuard dit_guard{[&] { dit.free_vram(stream); }};
  KvCache kv;
  ScopeGuard kv_guard{[&] { kv.free_vram(); }};

  const int c_vid = cfg.video_channels;
  const std::size_t hw = static_cast<std::size_t>(plan.h_lat) * static_cast<std::size_t>(plan.w_lat);
  const int steps_per_chunk = std::max(1, static_cast<int>(dit.timesteps().size()) - 1);
  std::vector<float> latents_cthw(std::size_t(c_vid) * std::size_t(plan.lat_frames) * hw, 0.0f);
  CpuNormalRng rng(seed);

  if (!cfg.is_avatar()) {
    const EncodedCaption& cap = s0.captions[0];
    std::vector<kernels::Grid3D> ref_grids;
    int total_ref_tok = 0;
    for (const EncodedRef& r : s0.editing_refs) {
      ref_grids.push_back({1, r.h_lat, r.w_lat});
      total_ref_tok += r.h_lat * r.w_lat;
    }

    const KvCacheSpec kv_spec = dit.make_kv_cache_spec(plan.h_lat, plan.w_lat, total_ref_tok, cap.tokens);
    kv.allocate(kv_spec, device);

    const std::size_t sc_prefill = dit.prefill_editing_scratch_bytes(ref_grids, cap.tokens);
    const std::size_t sc_step = dit.step_editing_scratch_bytes(plan.h_lat, plan.w_lat, total_ref_tok, cap.tokens);
    Arena scratch;
    scratch.resize(std::max(sc_prefill, sc_step));

    const std::size_t ref_bytes =
        round_up(std::size_t(total_ref_tok) * std::size_t(c_vid) * sizeof(__nv_bfloat16), k_align_bytes);
    const std::size_t cap_bytes = round_up(cap.hidden.size() * sizeof(__nv_bfloat16), k_align_bytes);
    const std::size_t target_bytes = round_up(hw * std::size_t(c_vid) * sizeof(float), k_align_bytes);
    const std::size_t source_bytes = round_up(hw * std::size_t(c_vid) * sizeof(__nv_bfloat16), k_align_bytes);
    Arena io;
    io.resize(ref_bytes + cap_bytes + target_bytes + source_bytes);

    auto* ref_dev = reinterpret_cast<__nv_bfloat16*>(io.at(0));
    auto* cap_dev = reinterpret_cast<__nv_bfloat16*>(io.at(ref_bytes));
    auto* target_dev = reinterpret_cast<float*>(io.at(ref_bytes + cap_bytes));
    auto* source_dev = reinterpret_cast<__nv_bfloat16*>(io.at(ref_bytes + cap_bytes + target_bytes));

    std::vector<RefLatentView> ref_views;
    std::size_t ref_off = 0;
    for (const EncodedRef& r : s0.editing_refs) {
      CUDA_CHECK(cudaMemcpyAsync(ref_dev + ref_off, r.thwc.data(), r.thwc.size() * sizeof(__nv_bfloat16),
                                 cudaMemcpyHostToDevice, stream));
      ref_views.push_back({ref_dev + ref_off, r.h_lat, r.w_lat});
      ref_off += r.thwc.size();
    }
    CUDA_CHECK(cudaMemcpyAsync(cap_dev, cap.hidden.data(), cap.hidden.size() * sizeof(__nv_bfloat16),
                               cudaMemcpyHostToDevice, stream));

    nn::Ctx ctx = nn::Ctx::over(scratch.at(0), scratch.capacity(), stream);
    dit.prefill_editing(ctx, ref_views, cap_dev, cap.tokens, kv, stream);
    hooks.sample_peak();

    std::vector<float> host_target(hw * std::size_t(c_vid));
    for (int chunk = 0; chunk < plan.lat_frames; ++chunk) {
      hooks.check_cancelled();
      const auto c_t0 = Clock::now();
      rng.fill(host_target.data(), host_target.size());
      const std::vector<__nv_bfloat16> host_source =
          cthw_frame_to_thwc_bf16(s0.source_latent_cthw.data(), c_vid, plan.lat_frames, chunk, hw);
      CUDA_CHECK(cudaMemcpyAsync(target_dev, host_target.data(), host_target.size() * sizeof(float),
                                 cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(source_dev, host_source.data(), host_source.size() * sizeof(__nv_bfloat16),
                                 cudaMemcpyHostToDevice, stream));

      ctx = nn::Ctx::over(scratch.at(0), scratch.capacity(), stream);
      dit.denoise_editing_chunk(ctx, target_dev, source_dev, chunk, plan.h_lat, plan.w_lat, kv, nullptr, stream);
      CUDA_CHECK(cudaMemcpyAsync(host_target.data(), target_dev, host_target.size() * sizeof(float),
                                 cudaMemcpyDeviceToHost, stream));
      gpu::sync_download(stream);
      write_thwc_f32_into_cthw(host_target.data(), 1, hw, c_vid, latents_cthw.data(), plan.lat_frames, chunk);
      hooks.sample_peak();

      const double ms = since_ms(c_t0);
      step_ms.push_back(ms);
      progress_step += steps_per_chunk;
      hooks.emit(H3_STAGE_STEP_X0, ms, progress_step, total_steps);
    }
    streamed_blocks = cfg.layers - dit.resident_layers();
    return latents_cthw;
  }

  int max_cap_tok = 0;
  for (const EncodedCaption& c : s0.captions) max_cap_tok = std::max(max_cap_tok, c.tokens);
  auto find_avatar_ref = [&](int sheet_idx) -> const EncodedRef& {
    for (const auto& [id, r] : s0.avatar_refs)
      if (id == sheet_idx) return r;
    throw std::runtime_error("Vidu-S3 Avatar missing encoded reference for sheet index " + std::to_string(sheet_idx));
  };

  int max_ref_tok = 0;
  std::vector<kernels::Grid3D> max_ref_grids;
  for (const RefChange& rc : plan.ref_changes) {
    int sum_tok = 0;
    std::vector<kernels::Grid3D> grids;
    for (int idx : rc.sheet_indices) {
      const EncodedRef& r = find_avatar_ref(idx);
      sum_tok += r.h_lat * r.w_lat;
      grids.push_back({1, r.h_lat, r.w_lat});
    }
    if (sum_tok > max_ref_tok) {
      max_ref_tok = sum_tok;
      max_ref_grids = std::move(grids);
    }
  }

  const KvCacheSpec kv_spec = dit.make_kv_cache_spec(plan.h_lat, plan.w_lat, max_ref_tok, max_cap_tok);
  kv.allocate(kv_spec, device);

  const std::size_t sc_prep = dit.prepare_avatar_scratch_bytes(max_ref_grids, max_cap_tok, k_body_audio_tokens);
  const std::size_t sc_step1 =
      dit.step_avatar_scratch_bytes(1, plan.h_lat, plan.w_lat, max_ref_tok, max_cap_tok, k_head_audio_tokens);
  const std::size_t sc_step3 =
      dit.step_avatar_scratch_bytes(3, plan.h_lat, plan.w_lat, max_ref_tok, max_cap_tok, k_body_audio_tokens);
  Arena scratch;
  scratch.resize(std::max({sc_prep, sc_step1, sc_step3}));

  const int audio_c = cfg.dac_channels + cfg.speech_channels;
  const std::size_t head_bytes = round_up(s0.head_lr_thwc.size() * sizeof(__nv_bfloat16), k_align_bytes);
  const std::size_t renoise_bytes = dit.i0_renoise_t() > 0.0f ? head_bytes : 0;
  const std::size_t cap_bytes =
      round_up(std::size_t(max_cap_tok) * std::size_t(cfg.text_dim) * sizeof(__nv_bfloat16), k_align_bytes);
  const std::size_t ref_bytes =
      round_up(std::size_t(max_ref_tok) * std::size_t(c_vid) * sizeof(__nv_bfloat16), k_align_bytes);
  const std::size_t aud_bytes =
      round_up(std::size_t(k_body_audio_tokens) * std::size_t(audio_c) * sizeof(__nv_bfloat16), k_align_bytes);
  const std::size_t chunk_f32_bytes =
      round_up(std::size_t(3) * hw * std::size_t(c_vid) * sizeof(float), k_align_bytes);
  Arena io;
  io.resize(head_bytes + renoise_bytes + cap_bytes + ref_bytes + aud_bytes + chunk_f32_bytes);

  std::size_t io_cur = 0;
  auto* head_dev = reinterpret_cast<__nv_bfloat16*>(io.at(io_cur));
  io_cur += head_bytes;
  auto* renoise_dev = renoise_bytes > 0 ? reinterpret_cast<__nv_bfloat16*>(io.at(io_cur)) : nullptr;
  io_cur += renoise_bytes;
  auto* cap_dev = reinterpret_cast<__nv_bfloat16*>(io.at(io_cur));
  io_cur += cap_bytes;
  auto* ref_dev = ref_bytes > 0 ? reinterpret_cast<__nv_bfloat16*>(io.at(io_cur)) : nullptr;
  io_cur += ref_bytes;
  auto* aud_dev = reinterpret_cast<__nv_bfloat16*>(io.at(io_cur));
  io_cur += aud_bytes;
  auto* chunk_dev = reinterpret_cast<float*>(io.at(io_cur));

  CUDA_CHECK(cudaMemcpyAsync(head_dev, s0.head_lr_thwc.data(), s0.head_lr_thwc.size() * sizeof(__nv_bfloat16),
                             cudaMemcpyHostToDevice, stream));
  if (renoise_dev != nullptr) {
    CpuNormalRng head_rng(seed + 1ull);
    std::vector<float> noise(s0.head_lr_thwc.size());
    head_rng.fill(noise.data(), noise.size());
    const float t_rn = dit.i0_renoise_t();
    std::vector<__nv_bfloat16> head_rn(noise.size());
    for (std::size_t p = 0; p < hw; ++p) {
      for (int ch = 0; ch < c_vid; ++ch) {
        const std::size_t idx = p * std::size_t(c_vid) + std::size_t(ch);
        const float clean = s0.head_lr_cthw[std::size_t(ch) * hw + p];
        head_rn[idx] = __float2bfloat16_rn((1.0f - t_rn) * clean + t_rn * noise[idx]);
      }
    }
    CUDA_CHECK(cudaMemcpyAsync(renoise_dev, head_rn.data(), head_rn.size() * sizeof(__nv_bfloat16),
                               cudaMemcpyHostToDevice, stream));
    gpu::sync_setup(stream);
  }

  int cap_idx = 0;
  int uploaded_cap = -1;
  std::size_t ref_cursor = 0;
  std::vector<int> active_sheet_ids;
  std::vector<RefLatentView> active_ref_views;

  auto sync_conditions = [&](double body_time) {
    while (cap_idx + 1 < static_cast<int>(plan.prompt_segments.size()) &&
           plan.prompt_segments[static_cast<std::size_t>(cap_idx + 1)].start <= body_time + 1e-9) {
      ++cap_idx;
    }
    if (uploaded_cap != cap_idx) {
      const EncodedCaption& cap = s0.captions[static_cast<std::size_t>(cap_idx)];
      CUDA_CHECK(cudaMemcpyAsync(cap_dev, cap.hidden.data(), cap.hidden.size() * sizeof(__nv_bfloat16),
                                 cudaMemcpyHostToDevice, stream));
      uploaded_cap = cap_idx;
    }
    bool refs_dirty = false;
    while (ref_cursor < plan.ref_changes.size() && plan.ref_changes[ref_cursor].start <= body_time + 1e-9) {
      active_sheet_ids = plan.ref_changes[ref_cursor].sheet_indices;
      refs_dirty = true;
      ++ref_cursor;
    }
    if (refs_dirty) {
      active_ref_views.clear();
      std::size_t off = 0;
      for (int sid : active_sheet_ids) {
        const EncodedRef& r = find_avatar_ref(sid);
        CUDA_CHECK(cudaMemcpyAsync(ref_dev + off, r.thwc.data(), r.thwc.size() * sizeof(__nv_bfloat16),
                                   cudaMemcpyHostToDevice, stream));
        active_ref_views.push_back({ref_dev + off, r.h_lat, r.w_lat});
        off += r.thwc.size();
      }
    }
  };

  sync_conditions(0.0);
  CUDA_CHECK(cudaMemcpyAsync(aud_dev, s0.avatar_audio_cond_bf16.data(),
                             std::size_t(k_head_audio_tokens) * std::size_t(audio_c) * sizeof(__nv_bfloat16),
                             cudaMemcpyHostToDevice, stream));
  nn::Ctx ctx = nn::Ctx::over(scratch.at(0), scratch.capacity(), stream);
  dit.prefill_avatar(ctx, head_dev, renoise_dev, active_ref_views, cap_dev,
                     s0.captions[static_cast<std::size_t>(cap_idx)].tokens, aud_dev, k_head_audio_tokens, plan.h_lat,
                     plan.w_lat, kv, stream);
  hooks.sample_peak();

  write_cthw_frames(s0.head_lr_cthw.data(), c_vid, 1, hw, latents_cthw.data(), plan.lat_frames, 0);

  std::vector<float> host_chunk(std::size_t(3) * hw * std::size_t(c_vid));
  for (int body = 0; body < plan.body_chunks; ++body) {
    hooks.check_cancelled();
    const auto c_t0 = Clock::now();
    sync_conditions(0.5 * double(body));
    const std::size_t aud_start =
        static_cast<std::size_t>(k_head_audio_tokens) + static_cast<std::size_t>(body) * std::size_t(k_body_audio_tokens);
    CUDA_CHECK(cudaMemcpyAsync(aud_dev, s0.avatar_audio_cond_bf16.data() + aud_start * std::size_t(audio_c),
                               std::size_t(k_body_audio_tokens) * std::size_t(audio_c) * sizeof(__nv_bfloat16),
                               cudaMemcpyHostToDevice, stream));
    rng.fill(host_chunk.data(), host_chunk.size());
    CUDA_CHECK(cudaMemcpyAsync(chunk_dev, host_chunk.data(), host_chunk.size() * sizeof(float), cudaMemcpyHostToDevice,
                               stream));

    ctx = nn::Ctx::over(scratch.at(0), scratch.capacity(), stream);
    dit.denoise_avatar_chunk(ctx, chunk_dev, active_ref_views, cap_dev,
                             s0.captions[static_cast<std::size_t>(cap_idx)].tokens, aud_dev, k_body_audio_tokens, 3,
                             plan.h_lat, plan.w_lat, kv, nullptr, stream);
    CUDA_CHECK(cudaMemcpyAsync(host_chunk.data(), chunk_dev, host_chunk.size() * sizeof(float), cudaMemcpyDeviceToHost,
                               stream));
    gpu::sync_download(stream);
    write_thwc_f32_into_cthw(host_chunk.data(), 3, hw, c_vid, latents_cthw.data(), plan.lat_frames, 1 + 3 * body);
    hooks.sample_peak();

    const double ms = since_ms(c_t0);
    step_ms.push_back(ms);
    progress_step += steps_per_chunk;
    hooks.emit(H3_STAGE_STEP_X0, ms, progress_step, total_steps);
  }
  streamed_blocks = cfg.layers - dit.resident_layers();
  return latents_cthw;
}

}  // namespace h3::vidu_s3
