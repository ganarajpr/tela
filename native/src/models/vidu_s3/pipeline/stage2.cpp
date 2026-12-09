#include "models/vidu_s3/pipeline/types.h"

#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/math.h"
#include "core/perf.h"
#include "models/wan_vae/wan_vae.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace h3::vidu_s3 {
namespace {

void extract_cthw_frames(const float* src, int c, int src_t, int t_begin, int t_count, std::size_t hw, float* dst) {
  for (int ch = 0; ch < c; ++ch) {
    const float* s =
        src + (static_cast<std::size_t>(ch) * static_cast<std::size_t>(src_t) + static_cast<std::size_t>(t_begin)) * hw;
    float* d = dst + static_cast<std::size_t>(ch) * static_cast<std::size_t>(t_count) * hw;
    std::memcpy(d, s, static_cast<std::size_t>(t_count) * hw * sizeof(float));
  }
}

void tchw_f32_to_rgb24(const float* src, int frames, int h, int w, std::uint8_t* dst) {
  const std::size_t plane = static_cast<std::size_t>(h) * static_cast<std::size_t>(w);
  for (int f = 0; f < frames; ++f) {
    const float* frame = src + static_cast<std::size_t>(f) * 3u * plane;
    std::uint8_t* out = dst + static_cast<std::size_t>(f) * 3u * plane;
    for (std::size_t i = 0; i < plane; ++i) {
      for (int c = 0; c < 3; ++c) {
        const float clamped = std::clamp(frame[static_cast<std::size_t>(c) * plane + i], -1.0f, 1.0f);
        const int v = static_cast<int>(std::lround((clamped + 1.0f) * 127.5f));
        out[i * 3u + static_cast<std::size_t>(c)] = static_cast<std::uint8_t>(std::clamp(v, 0, 255));
      }
    }
  }
}

}  // namespace

void run_stage2(const RenderPlan& plan, const Stage0Data& s0, const std::vector<float>& stage1_latents,
                const Options& options, const BackboneConfig& cfg, int device, Refiner& refiner, std::uint64_t seed,
                cudaStream_t stream, const RenderHooks& hooks, int& progress_step, int total_steps,
                double& refiner_dit_ms, engine::RenderResult& out) {
  auto light_dec = wan_vae::Decoder::load(options.lightvae, stream);
  ScopeGuard dec_guard{[&] {
    if (light_dec) light_dec->free_vram(stream);
  }};
  wan_vae::StreamState dec_state;
  ScopeGuard st_guard{[&] { dec_state.release(stream); }};

  const int c_vid = cfg.video_channels;
  const std::size_t out_frame_rgb_bytes = std::size_t(plan.out_w) * std::size_t(plan.out_h) * 3u;
  std::vector<std::uint8_t> decoded_rgb;
  decoded_rgb.reserve(std::size_t(plan.inference_frames) * out_frame_rgb_bytes);

  if (!plan.has_refiner) {
    perf::state().note("vidu_lr_only", "refiner disabled or unavailable; decoding Stage-1 LR latents");
    const std::size_t hw = static_cast<std::size_t>(plan.h_lat) * static_cast<std::size_t>(plan.w_lat);
    const int max_t = cfg.is_avatar() ? 4 : 1;
    const std::size_t lat_bytes = round_up(std::size_t(c_vid) * std::size_t(max_t) * hw * sizeof(float), k_align_bytes);
    const std::size_t max_px_frames = static_cast<std::size_t>(max_t * 4);
    const std::size_t rgb_bytes = round_up(max_px_frames * out_frame_rgb_bytes * sizeof(float), k_align_bytes);
    Arena io;
    io.resize(lat_bytes + rgb_bytes);
    Arena scratch;
    scratch.resize(light_dec->scratch_bytes(max_t, plan.h_lat, plan.w_lat, true));
    auto* lat_dev = reinterpret_cast<float*>(io.at(0));
    auto* rgb_dev = reinterpret_cast<float*>(io.at(lat_bytes));
    std::vector<float> host_lat;
    std::vector<float> host_rgb;

    const int num_chunks = cfg.is_avatar() ? plan.body_chunks : plan.lat_frames;
    int lat_cursor = 0;
    for (int idx = 0; idx < num_chunks; ++idx) {
      hooks.check_cancelled();
      const int t_lat = cfg.is_avatar() ? (idx == 0 ? 4 : 3) : 1;
      host_lat.resize(std::size_t(c_vid) * std::size_t(t_lat) * hw);
      extract_cthw_frames(stage1_latents.data(), c_vid, plan.lat_frames, lat_cursor, t_lat, hw, host_lat.data());
      lat_cursor += t_lat;

      CUDA_CHECK(cudaMemcpyAsync(lat_dev, host_lat.data(), host_lat.size() * sizeof(float), cudaMemcpyHostToDevice,
                                 stream));
      const int px_frames = wan_vae::Decoder::output_frames(t_lat, &dec_state);
      nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity(), stream);
      light_dec->decode(c, lat_dev, t_lat, plan.h_lat, plan.w_lat, rgb_dev, &dec_state, stream);
      host_rgb.resize(std::size_t(px_frames) * out_frame_rgb_bytes);
      CUDA_CHECK(cudaMemcpyAsync(host_rgb.data(), rgb_dev, host_rgb.size() * sizeof(float), cudaMemcpyDeviceToHost,
                                 stream));
      gpu::sync_download(stream);
      const std::size_t prev_sz = decoded_rgb.size();
      decoded_rgb.resize(prev_sz + std::size_t(px_frames) * out_frame_rgb_bytes);
      tchw_f32_to_rgb24(host_rgb.data(), px_frames, plan.out_h, plan.out_w, decoded_rgb.data() + prev_sz);
      hooks.sample_peak();
    }
    decoded_rgb.resize(std::size_t(plan.expected_frames) * out_frame_rgb_bytes);
    out.frames = std::move(decoded_rgb);
    out.latent = stage1_latents;
    return;
  }

  if (!refiner.loaded()) {
    RefinerLoadOptions ropt{};
    ropt.device = device;
    ropt.allow_pin = true;
    ropt.defer_upload = true;
    ropt.spill_dir = options.spill_dir;
    refiner = Refiner::load(options.refiner, options.vram_budget_bytes, stream, ropt);
  }
  ScopeGuard ref_guard{[&] {
    refiner.free_vram(stream);
    if (options.is_oneshot) refiner = Refiner{};
  }};
  auto wan_enc = wan_vae::Encoder::load(options.video_vae, stream);
  ScopeGuard wan_guard{[&] {
    if (wan_enc) wan_enc->free_vram(stream);
  }};

  const int h_hr = plan.h_lat * 2;
  const int w_hr = plan.w_lat * 2;
  const std::size_t hw_lr = static_cast<std::size_t>(plan.h_lat) * static_cast<std::size_t>(plan.w_lat);
  const std::size_t hw_hr = static_cast<std::size_t>(h_hr) * static_cast<std::size_t>(w_hr);
  const int max_t_win = cfg.is_avatar() ? 4 : 2;
  const int max_hr_out_t = cfg.is_avatar() ? 4 : 1;
  const int max_px_frames = cfg.is_avatar() ? 13 : 4;
  const int max_ref_audio = cfg.is_avatar() ? (k_body_audio_tokens + k_dac_tail_tokens) : 0;

  std::size_t need_scratch = 0;
  if (cfg.is_avatar()) {
    need_scratch = std::max(
        need_scratch, refiner.scratch_bytes({4, plan.h_lat, plan.w_lat, 1, k_body_audio_tokens, options.attn_backend}));
    need_scratch = std::max(need_scratch,
                            refiner.scratch_bytes({4, plan.h_lat, plan.w_lat, 1,
                                                   k_body_audio_tokens + k_dac_tail_tokens, options.attn_backend}));
  } else {
    need_scratch =
        std::max(need_scratch, refiner.scratch_bytes({1, plan.h_lat, plan.w_lat, 0, 0, options.attn_backend}));
    need_scratch =
        std::max(need_scratch, refiner.scratch_bytes({2, plan.h_lat, plan.w_lat, 1, 0, options.attn_backend}));
  }
  need_scratch = std::max(need_scratch, light_dec->scratch_bytes(max_hr_out_t, h_hr, w_hr, true));
  need_scratch = std::max(need_scratch, wan_enc->frame_scratch_bytes(plan.out_h, plan.out_w));

  Arena scratch;
  scratch.resize(need_scratch);

  const std::size_t lr_bytes =
      round_up(std::size_t(c_vid) * std::size_t(max_t_win) * hw_lr * sizeof(float), k_align_bytes);
  const std::size_t hr_out_bytes =
      round_up(std::size_t(c_vid) * std::size_t(max_hr_out_t) * hw_hr * sizeof(float), k_align_bytes);
  const std::size_t fb_bytes = round_up(std::size_t(c_vid) * hw_hr * sizeof(float), k_align_bytes);
  const std::size_t aud_bytes =
      cfg.is_avatar() ? round_up(std::size_t(cfg.dac_channels) * std::size_t(max_ref_audio) * sizeof(float), k_align_bytes)
                      : 0;
  const std::size_t rgb_bytes = round_up(std::size_t(max_px_frames) * out_frame_rgb_bytes * sizeof(float), k_align_bytes);

  Arena io;
  io.resize(lr_bytes + hr_out_bytes + fb_bytes + aud_bytes + rgb_bytes);
  std::size_t io_cur = 0;
  auto* lr_dev = reinterpret_cast<float*>(io.at(io_cur));
  io_cur += lr_bytes;
  auto* hr_out_dev = reinterpret_cast<float*>(io.at(io_cur));
  io_cur += hr_out_bytes;
  auto* fb_dev = reinterpret_cast<float*>(io.at(io_cur));
  io_cur += fb_bytes;
  auto* aud_dev = aud_bytes > 0 ? reinterpret_cast<float*>(io.at(io_cur)) : nullptr;
  io_cur += aud_bytes;
  auto* rgb_dev = reinterpret_cast<float*>(io.at(io_cur));

  if (cfg.is_avatar()) {
    CUDA_CHECK(cudaMemcpyAsync(fb_dev, s0.hr_reference_cthw.data(), s0.hr_reference_cthw.size() * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
  }

  const int num_windows = cfg.is_avatar() ? plan.body_chunks : plan.lat_frames;
  std::vector<float> hr_latents_cthw(std::size_t(c_vid) * std::size_t(plan.lat_frames) * hw_hr, 0.0f);
  std::vector<float> host_lr;
  std::vector<float> host_hr_chunk;
  std::vector<float> host_rgb;
  std::vector<float> host_dac;
  gpu::Event ev_ref_start = gpu::Event::create(cudaEventDefault);
  gpu::Event ev_ref_end = gpu::Event::create(cudaEventDefault);

  for (int win = 0; win < num_windows; ++win) {
    hooks.check_cancelled();
    const auto w_t0 = Clock::now();
    WindowInput wi{};
    wi.h_lr = plan.h_lat;
    wi.w_lr = plan.w_lat;
    wi.seed = seed;
    wi.attn = options.attn_backend;

    int out_t = 0;
    int hr_write_begin = 0;
    if (!cfg.is_avatar()) {
      if (win == 0) {
        wi.t_window = 1;
        wi.prefix_frames = 0;
        wi.reference_hr_f32 = nullptr;
        wi.first_new_frame_idx = 0;
        wi.return_full_window = true;
        host_lr.resize(std::size_t(c_vid) * hw_lr);
        extract_cthw_frames(stage1_latents.data(), c_vid, plan.lat_frames, 0, 1, hw_lr, host_lr.data());
      } else {
        wi.t_window = 2;
        wi.prefix_frames = 1;
        wi.reference_hr_f32 = fb_dev;
        wi.first_new_frame_idx = win;
        wi.return_full_window = false;
        host_lr.resize(std::size_t(c_vid) * 2u * hw_lr);
        extract_cthw_frames(stage1_latents.data(), c_vid, plan.lat_frames, win - 1, 2, hw_lr, host_lr.data());
      }
      out_t = 1;
      hr_write_begin = win;
    } else {
      wi.t_window = 4;
      wi.prefix_frames = 1;
      wi.reference_hr_f32 = fb_dev;
      wi.first_new_frame_idx = 1 + 3 * win;
      wi.return_full_window = (win == 0);
      const int src_begin = (win == 0) ? 0 : (3 * win);
      host_lr.resize(std::size_t(c_vid) * 4u * hw_lr);
      extract_cthw_frames(stage1_latents.data(), c_vid, plan.lat_frames, src_begin, 4, hw_lr, host_lr.data());

      const std::size_t dac_begin = static_cast<std::size_t>(k_head_audio_tokens) +
                                    static_cast<std::size_t>(win) * std::size_t(k_body_audio_tokens) -
                                    static_cast<std::size_t>(win > 0 ? k_dac_tail_tokens : 0);
      const int dac_len = k_body_audio_tokens + (win > 0 ? k_dac_tail_tokens : 0);
      host_dac.resize(std::size_t(cfg.dac_channels) * std::size_t(dac_len));
      for (int ch = 0; ch < cfg.dac_channels; ++ch) {
        const float* src =
            s0.avatar_dac_ct_f32.data() + std::size_t(ch) * std::size_t(s0.total_audio_tokens) + dac_begin;
        std::memcpy(host_dac.data() + std::size_t(ch) * std::size_t(dac_len), src,
                    std::size_t(dac_len) * sizeof(float));
      }
      CUDA_CHECK(cudaMemcpyAsync(aud_dev, host_dac.data(), host_dac.size() * sizeof(float), cudaMemcpyHostToDevice,
                                 stream));
      wi.audio_dac_f32 = aud_dev;
      wi.audio_tokens = dac_len;
      out_t = (win == 0) ? 4 : 3;
      hr_write_begin = (win == 0) ? 0 : (1 + 3 * win);
    }

    CUDA_CHECK(cudaMemcpyAsync(lr_dev, host_lr.data(), host_lr.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    wi.lr_window_f32 = lr_dev;

    CUDA_CHECK(cudaEventRecord(ev_ref_start, stream));
    nn::Ctx ctx = nn::Ctx::over(scratch.at(0), scratch.capacity(), stream);
    refiner.refine_window(ctx, wi, hr_out_dev, stream);
    CUDA_CHECK(cudaEventRecord(ev_ref_end, stream));

    host_hr_chunk.resize(std::size_t(c_vid) * std::size_t(out_t) * hw_hr);
    CUDA_CHECK(cudaMemcpyAsync(host_hr_chunk.data(), hr_out_dev, host_hr_chunk.size() * sizeof(float),
                               cudaMemcpyDeviceToHost, stream));

    const int px_frames = wan_vae::Decoder::output_frames(out_t, &dec_state);
    ctx = nn::Ctx::over(scratch.at(0), scratch.capacity(), stream);
    light_dec->decode(ctx, hr_out_dev, out_t, h_hr, w_hr, rgb_dev, &dec_state, stream);

    if (win + 1 < num_windows) {
      const float* last_rgb_dev = rgb_dev + std::size_t(px_frames - 1) * out_frame_rgb_bytes;
      ctx = nn::Ctx::over(scratch.at(0), scratch.capacity(), stream);
      wan_enc->encode_frame(ctx, last_rgb_dev, plan.out_h, plan.out_w, fb_dev, stream);
    }

    host_rgb.resize(std::size_t(px_frames) * out_frame_rgb_bytes);
    CUDA_CHECK(cudaMemcpyAsync(host_rgb.data(), rgb_dev, host_rgb.size() * sizeof(float), cudaMemcpyDeviceToHost,
                               stream));
    gpu::sync_download(stream);
    float win_ref_ms = 0.0f;
    if (cudaEventElapsedTime(&win_ref_ms, ev_ref_start, ev_ref_end) == cudaSuccess) {
      refiner_dit_ms += static_cast<double>(win_ref_ms);
    } else {
      (void)cudaGetLastError();
    }
    hooks.sample_peak();

    write_cthw_frames(host_hr_chunk.data(), c_vid, out_t, hw_hr, hr_latents_cthw.data(), plan.lat_frames,
                      hr_write_begin);

    const std::size_t prev_sz = decoded_rgb.size();
    decoded_rgb.resize(prev_sz + std::size_t(px_frames) * out_frame_rgb_bytes);
    tchw_f32_to_rgb24(host_rgb.data(), px_frames, plan.out_h, plan.out_w, decoded_rgb.data() + prev_sz);

    ++progress_step;
    const std::uint8_t* preview_ptr = decoded_rgb.data() + prev_sz + std::size_t(px_frames - 1) * out_frame_rgb_bytes;
    hooks.emit(H3_STAGE_STEP_X0, since_ms(w_t0), progress_step, total_steps, preview_ptr, plan.out_w, plan.out_h);
  }

  decoded_rgb.resize(std::size_t(plan.expected_frames) * out_frame_rgb_bytes);
  out.frames = std::move(decoded_rgb);
  out.latent = std::move(hr_latents_cthw);
}

}  // namespace h3::vidu_s3
