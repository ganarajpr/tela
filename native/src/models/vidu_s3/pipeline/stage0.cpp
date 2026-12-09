#include "models/vidu_s3/pipeline/types.h"

#include "core/arena.h"
#include "core/check.h"
#include "core/math.h"
#include "models/common/resample.h"
#include "models/vidu_s3/dac_vae.h"
#include "models/vidu_s3/wav2vec.h"
#include "models/wan_vae/wan_vae.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace h3::vidu_s3 {
namespace {

struct BilinearTaps {
  std::vector<int> first;
  std::vector<int> count;
  std::vector<float> weights;
  int max_taps = 0;
};

BilinearTaps make_bilinear_taps(int in_len, int out_len, bool antialias) {
  BilinearTaps t;
  t.first.resize(static_cast<std::size_t>(out_len));
  t.count.resize(static_cast<std::size_t>(out_len));
  const double scale = static_cast<double>(in_len) / static_cast<double>(out_len);
  const double support = (antialias && scale > 1.0) ? scale : 1.0;
  const double inv_support = 1.0 / support;
  t.max_taps = static_cast<int>(std::ceil(support)) * 2 + 2;
  t.weights.assign(static_cast<std::size_t>(out_len) * static_cast<std::size_t>(t.max_taps), 0.0f);
  for (int i = 0; i < out_len; ++i) {
    const double center = (static_cast<double>(i) + 0.5) * scale - 0.5;
    const int lo = std::max(0, static_cast<int>(std::floor(center - support)) + 1);
    const int hi = std::min(in_len - 1, static_cast<int>(std::ceil(center + support)) - 1);
    int n = hi >= lo ? (hi - lo + 1) : 1;
    const int base_lo = hi >= lo ? lo : std::clamp(static_cast<int>(std::lround(center)), 0, in_len - 1);
    if (n > t.max_taps) n = t.max_taps;
    double sum = 0.0;
    float* w = t.weights.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(t.max_taps);
    for (int k = 0; k < n; ++k) {
      const double d = std::abs(static_cast<double>(base_lo + k) - center) * inv_support;
      const double val = std::max(0.0, 1.0 - d);
      w[k] = static_cast<float>(val);
      sum += val;
    }
    if (sum > 0.0) {
      const float inv = static_cast<float>(1.0 / sum);
      for (int k = 0; k < n; ++k) w[k] *= inv;
    } else {
      w[0] = 1.0f;
      n = 1;
    }
    t.first[static_cast<std::size_t>(i)] = base_lo;
    t.count[static_cast<std::size_t>(i)] = n;
  }
  return t;
}

class BilinearResizer {
 public:
  BilinearResizer(int src_w, int src_h, int dst_w, int dst_h, bool antialias)
      : src_w_(src_w), src_h_(src_h), dst_w_(dst_w), dst_h_(dst_h) {
    if (src_w_ != dst_w_ || src_h_ != dst_h_) {
      tx_ = make_bilinear_taps(src_w_, dst_w_, antialias);
      ty_ = make_bilinear_taps(src_h_, dst_h_, antialias);
      tmp_.resize(static_cast<std::size_t>(src_h_) * static_cast<std::size_t>(dst_w_) * 3u);
    }
  }

  void run(const std::uint8_t* src, float* dst_chw) {
    const std::size_t plane = static_cast<std::size_t>(dst_h_) * static_cast<std::size_t>(dst_w_);
    if (src_w_ == dst_w_ && src_h_ == dst_h_) {
      for (std::size_t i = 0; i < plane; ++i) {
        dst_chw[i] = static_cast<float>(src[i * 3u + 0u]) / 127.5f - 1.0f;
        dst_chw[plane + i] = static_cast<float>(src[i * 3u + 1u]) / 127.5f - 1.0f;
        dst_chw[2u * plane + i] = static_cast<float>(src[i * 3u + 2u]) / 127.5f - 1.0f;
      }
      return;
    }
    for (int y = 0; y < src_h_; ++y) {
      const std::uint8_t* srow = src + static_cast<std::size_t>(y) * static_cast<std::size_t>(src_w_) * 3u;
      float* trow = tmp_.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(dst_w_) * 3u;
      for (int x = 0; x < dst_w_; ++x) {
        const int x0 = tx_.first[static_cast<std::size_t>(x)];
        const int xn = tx_.count[static_cast<std::size_t>(x)];
        const float* w = tx_.weights.data() + static_cast<std::size_t>(x) * static_cast<std::size_t>(tx_.max_taps);
        float r = 0.0f, g = 0.0f, b = 0.0f;
        for (int k = 0; k < xn; ++k) {
          const std::uint8_t* p = srow + static_cast<std::size_t>(x0 + k) * 3u;
          r += w[k] * static_cast<float>(p[0]);
          g += w[k] * static_cast<float>(p[1]);
          b += w[k] * static_cast<float>(p[2]);
        }
        trow[static_cast<std::size_t>(x) * 3u + 0u] = r;
        trow[static_cast<std::size_t>(x) * 3u + 1u] = g;
        trow[static_cast<std::size_t>(x) * 3u + 2u] = b;
      }
    }
    for (int y = 0; y < dst_h_; ++y) {
      const int y0 = ty_.first[static_cast<std::size_t>(y)];
      const int yn = ty_.count[static_cast<std::size_t>(y)];
      const float* w = ty_.weights.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(ty_.max_taps);
      const std::size_t row_off = static_cast<std::size_t>(y) * static_cast<std::size_t>(dst_w_);
      for (int x = 0; x < dst_w_; ++x) {
        float r = 0.0f, g = 0.0f, b = 0.0f;
        for (int k = 0; k < yn; ++k) {
          const float* p = tmp_.data() + (static_cast<std::size_t>(y0 + k) * static_cast<std::size_t>(dst_w_) +
                                          static_cast<std::size_t>(x)) *
                                             3u;
          r += w[k] * p[0];
          g += w[k] * p[1];
          b += w[k] * p[2];
        }
        dst_chw[row_off + static_cast<std::size_t>(x)] = r / 127.5f - 1.0f;
        dst_chw[plane + row_off + static_cast<std::size_t>(x)] = g / 127.5f - 1.0f;
        dst_chw[2u * plane + row_off + static_cast<std::size_t>(x)] = b / 127.5f - 1.0f;
      }
    }
  }

 private:
  int src_w_ = 0;
  int src_h_ = 0;
  int dst_w_ = 0;
  int dst_h_ = 0;
  BilinearTaps tx_;
  BilinearTaps ty_;
  std::vector<float> tmp_;
};

std::pair<int, int> model_ref_resolution_hw(int width, int height, int side) {
  const double ratio = std::sqrt(double(side) * side / (double(width) * height));
  const int h = std::max(1, static_cast<int>(std::llround(double(height) * ratio / 16.0))) * 16;
  const int w = std::max(1, static_cast<int>(std::llround(double(width) * ratio / 16.0))) * 16;
  return {h, w};
}

std::vector<float> prepare_avatar_body_48k(const h3_inputs& in, int body_chunks) {
  const std::size_t target_samples = static_cast<std::size_t>(body_chunks) * static_cast<std::size_t>(k_avatar_chunk_samples);
  std::vector<float> body(target_samples * 2u, 0.0f);
  if (in.audio_rate != k_audio_rate_hz || in.audio_channels != 2) {
    const media::ResampledAudio r =
        media::resample_polyphase(in.audio, in.audio_samples, in.audio_channels, in.audio_rate, 2, k_audio_rate_hz);
    const std::size_t src_count = static_cast<std::size_t>(r.count);
    const std::size_t copy_n = std::min(src_count, target_samples);
    for (std::size_t i = 0; i < copy_n; ++i) {
      body[i * 2u + 0u] = std::clamp(r.samples[i], -1.0f, 1.0f);
      body[i * 2u + 1u] = std::clamp(r.samples[src_count + i], -1.0f, 1.0f);
    }
    return body;
  }
  const std::size_t copy_n = std::min(static_cast<std::size_t>(in.audio_samples), target_samples);
  for (std::size_t i = 0; i < copy_n * 2u; ++i) {
    body[i] = std::clamp(in.audio[i], -1.0f, 1.0f);
  }
  return body;
}

}  // namespace

Stage0Data run_stage0(const h3_inputs& in, const RenderPlan& plan, const Options& options, const BackboneConfig& cfg,
                      int device, std::unique_ptr<t5gemma::Encoder>& t5, cudaStream_t stream,
                      const RenderHooks& hooks) {
  Stage0Data out{};
  const int cap_limit = cfg.caption_length > 0 ? cfg.caption_length : t5gemma::k_default_max_tokens;
  {
    hooks.check_cancelled();
    if (!t5) {
      t5gemma::OpenOptions topt{};
      topt.precision = options.text_precision;
      topt.allow_pin = true;
      topt.device = device;
      topt.vram_budget_bytes = options.vram_budget_bytes;
      topt.tokenizer_path = options.tokenizer;
      topt.spill_dir = options.spill_dir;
      t5 = std::make_unique<t5gemma::Encoder>(t5gemma::Encoder::open(options.text_encoder, topt));
    }
    ScopeGuard t5_guard{[&] {
      if (t5) {
        t5->free_vram(stream);
        if (options.is_oneshot) t5.reset();
      }
    }};
    out.captions.reserve(plan.prompt_segments.size());
    for (const PromptSegment& seg : plan.prompt_segments) {
      hooks.check_cancelled();
      std::vector<std::int32_t> ids;
      std::vector<__nv_bfloat16> hidden =
          t5->encode_text(seg.prompt, stream, static_cast<std::size_t>(cap_limit), &ids);
      H3_CHECK(!ids.empty(), "T5Gemma produced zero tokens for prompt segment");
      out.captions.push_back({std::move(hidden), static_cast<int>(ids.size())});
      hooks.sample_peak();
    }
  }

  {
    hooks.check_cancelled();
    auto wan_enc = wan_vae::Encoder::load(options.video_vae, stream);
    ScopeGuard wan_guard{[&] {
      if (wan_enc) wan_enc->free_vram(stream);
    }};
    Arena scratch;
    Arena io;
    auto encode_single = [&](const std::uint8_t* rgb, int sw, int sh, int dw, int dh,
                             bool antialias) -> std::vector<float> {
      const std::size_t rgb_elems = std::size_t(3) * std::size_t(dw) * std::size_t(dh);
      const std::size_t lat_elems =
          std::size_t(cfg.video_channels) * std::size_t(dw / 16) * std::size_t(dh / 16);
      std::vector<float> host_rgb(rgb_elems);
      BilinearResizer resizer(sw, sh, dw, dh, antialias);
      resizer.run(rgb, host_rgb.data());
      const std::size_t rgb_bytes = round_up(rgb_elems * sizeof(float), k_align_bytes);
      const std::size_t lat_bytes = round_up(lat_elems * sizeof(float), k_align_bytes);
      if (io.capacity() < rgb_bytes + lat_bytes) io.resize(rgb_bytes + lat_bytes);
      const std::size_t need_sc = wan_enc->frame_scratch_bytes(dh, dw);
      if (scratch.capacity() < need_sc) scratch.resize(need_sc);
      auto* rgb_dev = reinterpret_cast<float*>(io.at(0));
      auto* lat_dev = reinterpret_cast<float*>(io.at(rgb_bytes));
      CUDA_CHECK(cudaMemcpyAsync(rgb_dev, host_rgb.data(), rgb_elems * sizeof(float), cudaMemcpyHostToDevice, stream));
      nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity(), stream);
      wan_enc->encode_frame(c, rgb_dev, dh, dw, lat_dev, stream);
      std::vector<float> host_lat(lat_elems);
      CUDA_CHECK(cudaMemcpyAsync(host_lat.data(), lat_dev, lat_elems * sizeof(float), cudaMemcpyDeviceToHost, stream));
      gpu::sync_download(stream);
      hooks.sample_peak();
      return host_lat;
    };

    if (!cfg.is_avatar()) {
      const std::size_t frame_rgb_elems = std::size_t(3) * std::size_t(plan.h_lr_px) * std::size_t(plan.w_lr_px);
      const std::size_t lat_hw = std::size_t(plan.h_lat) * std::size_t(plan.w_lat);
      out.source_latent_cthw.assign(std::size_t(cfg.video_channels) * std::size_t(plan.lat_frames) * lat_hw, 0.0f);

      const std::size_t max_chunk_rgb_bytes = round_up(4u * frame_rgb_elems * sizeof(float), k_align_bytes);
      const std::size_t one_lat_bytes =
          round_up(std::size_t(cfg.video_channels) * lat_hw * sizeof(float), k_align_bytes);
      io.resize(max_chunk_rgb_bytes + one_lat_bytes);
      const std::size_t sc1 = wan_enc->scratch_bytes(1, plan.h_lr_px, plan.w_lr_px, true);
      const std::size_t sc4 = wan_enc->scratch_bytes(4, plan.h_lr_px, plan.w_lr_px, true);
      scratch.resize(std::max(sc1, sc4));

      wan_vae::StreamState enc_state;
      ScopeGuard st_guard{[&] { enc_state.release(stream); }};
      std::vector<float> chunk_rgb(4u * frame_rgb_elems);
      std::vector<float> chunk_lat(std::size_t(cfg.video_channels) * lat_hw);
      auto* rgb_dev = reinterpret_cast<float*>(io.at(0));
      auto* lat_dev = reinterpret_cast<float*>(io.at(max_chunk_rgb_bytes));
      const std::size_t src_frame_bytes = std::size_t(in.guide_width) * std::size_t(in.guide_height) * 3u;
      BilinearResizer guide_resizer(in.guide_width, in.guide_height, plan.w_lr_px, plan.h_lr_px, true);

      int src_cursor = 0;
      for (int lf = 0; lf < plan.lat_frames; ++lf) {
        hooks.check_cancelled();
        const int t_in = (lf == 0) ? 1 : 4;
        for (int k = 0; k < t_in; ++k) {
          const int src_idx = std::min(src_cursor + k, plan.expected_frames - 1);
          guide_resizer.run(in.guide + std::size_t(src_idx) * src_frame_bytes,
                            chunk_rgb.data() + std::size_t(k) * frame_rgb_elems);
        }
        src_cursor += t_in;
        CUDA_CHECK(cudaMemcpyAsync(rgb_dev, chunk_rgb.data(),
                                   std::size_t(t_in) * frame_rgb_elems * sizeof(float), cudaMemcpyHostToDevice,
                                   stream));
        nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity(), stream);
        wan_enc->encode(c, rgb_dev, t_in, plan.h_lr_px, plan.w_lr_px, lat_dev, &enc_state, stream);
        CUDA_CHECK(cudaMemcpyAsync(chunk_lat.data(), lat_dev, chunk_lat.size() * sizeof(float), cudaMemcpyDeviceToHost,
                                   stream));
        gpu::sync_download(stream);
        write_cthw_frames(chunk_lat.data(), cfg.video_channels, 1, lat_hw, out.source_latent_cthw.data(),
                          plan.lat_frames, lf);
        hooks.sample_peak();
      }

      if (plan.sheets.empty()) {
        out.editing_refs.push_back(
            {cthw_frame_to_thwc_bf16(out.source_latent_cthw.data(), cfg.video_channels, plan.lat_frames, 0, lat_hw),
             plan.h_lat, plan.w_lat});
      } else {
        for (const h3_picture& pic : plan.sheets) {
          hooks.check_cancelled();
          const auto [rh, rw] = editing_resolution_hw(options.resolution, pic.width, pic.height);
          const std::vector<float> rlat = encode_single(pic.rgb, pic.width, pic.height, rw, rh, true);
          const std::size_t r_hw = std::size_t(rh / 16) * std::size_t(rw / 16);
          out.editing_refs.push_back(
              {cthw_frame_to_thwc_bf16(rlat.data(), cfg.video_channels, 1, 0, r_hw), rh / 16, rw / 16});
        }
      }
    } else {
      const h3_picture& portrait = plan.sheets[0];
      const std::size_t lat_hw = std::size_t(plan.h_lat) * std::size_t(plan.w_lat);
      out.head_lr_cthw =
          encode_single(portrait.rgb, portrait.width, portrait.height, plan.w_lr_px, plan.h_lr_px, true);
      out.head_lr_thwc = cthw_frame_to_thwc_bf16(out.head_lr_cthw.data(), cfg.video_channels, 1, 0, lat_hw);
      if (plan.has_refiner) {
        out.hr_reference_cthw =
            encode_single(portrait.rgb, portrait.width, portrait.height, plan.w_lr_px * 2, plan.h_lr_px * 2, true);
      }
      const int side = resolution_preset_side(options.resolution);
      std::vector<int> unique_sheet_ids;
      for (const RefChange& rc : plan.ref_changes) {
        for (int idx : rc.sheet_indices) {
          if (std::find(unique_sheet_ids.begin(), unique_sheet_ids.end(), idx) == unique_sheet_ids.end()) {
            unique_sheet_ids.push_back(idx);
          }
        }
      }
      for (int idx : unique_sheet_ids) {
        hooks.check_cancelled();
        const h3_picture& pic = plan.sheets[static_cast<std::size_t>(idx)];
        const auto [rh, rw] = model_ref_resolution_hw(pic.width, pic.height, side);
        H3_CHECK(std::int64_t(rh) * rw <= 2LL * side * side,
                   "Avatar reference image aspect ratio exceeds Backbone grid capacity");
        const std::vector<float> rlat = encode_single(pic.rgb, pic.width, pic.height, rw, rh, false);
        const std::size_t r_hw = std::size_t(rh / 16) * std::size_t(rw / 16);
        out.avatar_refs.push_back(
            {idx, {cthw_frame_to_thwc_bf16(rlat.data(), cfg.video_channels, 1, 0, r_hw), rh / 16, rw / 16}});
      }
    }
  }

  if (cfg.is_avatar()) {
    hooks.check_cancelled();
    const std::vector<float> body_48k = prepare_avatar_body_48k(in, plan.body_chunks);
    const std::int64_t body_samples_i64 = std::int64_t(plan.body_chunks) * std::int64_t(k_avatar_chunk_samples);
    const std::int64_t mux_target_i64 = std::int64_t(plan.expected_frames) * std::int64_t(k_audio_samples_per_frame);
    const std::int64_t full_samples_i64 = std::int64_t(DacVae::k_avatar_head_samples) + body_samples_i64;
    H3_CHECK(body_samples_i64 <= std::numeric_limits<int>::max() &&
                   mux_target_i64 <= std::numeric_limits<int>::max() &&
                   full_samples_i64 <= std::numeric_limits<int>::max(),
               "Vidu-S3 Avatar audio length exceeds 32-bit sample count limit");
    const int body_samples = static_cast<int>(body_samples_i64);
    const int full_samples = static_cast<int>(full_samples_i64);
    out.mux_audio_48k =
        DacVae::prepend_mux_lead(body_48k, 2, DacVae::k_mux_lead_samples, static_cast<int>(mux_target_i64));

    std::vector<float> dac_tc_f32;
    int dac_tokens = 0;
    {
      auto dac = DacVae::load(options.audio_vae, stream);
      ScopeGuard dac_guard{[&] {
        if (dac) dac->free_vram(stream);
      }};
      nn::Ctx dac_m = nn::Ctx::measure();
      (void)dac->encode_avatar(dac_m, nullptr, body_samples, k_audio_rate_hz, 2, plan.body_chunks, nullptr, nullptr);
      Arena dac_scratch;
      dac_scratch.resize(dac_m.total_bytes());
      nn::Ctx c = nn::Ctx::over(dac_scratch.at(0), dac_scratch.capacity(), stream);
      dac_tc_f32 = dac->encode_avatar(c, body_48k.data(), body_samples, k_audio_rate_hz, 2, plan.body_chunks, stream,
                                      &dac_tokens);
      hooks.sample_peak();
    }

    std::vector<__nv_bfloat16> speech_tc_bf16;
    int speech_tokens = 0;
    {
      hooks.check_cancelled();
      auto w2v = Wav2Vec2::load(options.wav2vec, stream);
      ScopeGuard w2v_guard{[&] {
        if (w2v) w2v->free_vram(stream);
      }};
      std::vector<float> full_48k(static_cast<std::size_t>(full_samples_i64) * 2u, 0.0f);
      std::memcpy(full_48k.data() + std::size_t(DacVae::k_avatar_head_samples) * 2u, body_48k.data(),
                  body_48k.size() * sizeof(float));
      const int target_tok = Wav2Vec2::target_tokens(full_samples, k_audio_rate_hz);
      const std::size_t out_elems = std::size_t(target_tok) * std::size_t(w2v->config().hidden_size);
      const std::size_t out_bytes = round_up(out_elems * sizeof(__nv_bfloat16), k_align_bytes);
      const std::size_t sc_bytes = w2v->scratch_bytes(full_samples, k_audio_rate_hz);
      Arena w2v_arena;
      w2v_arena.resize(out_bytes + sc_bytes);
      auto* out_dev = reinterpret_cast<__nv_bfloat16*>(w2v_arena.at(0));
      nn::Ctx c = nn::Ctx::over(w2v_arena.at(out_bytes), sc_bytes, stream);
      w2v->encode(c, full_48k.data(), full_samples, k_audio_rate_hz, 2, out_dev, &speech_tokens, stream);
      speech_tc_bf16.resize(out_elems);
      CUDA_CHECK(cudaMemcpyAsync(speech_tc_bf16.data(), out_dev, out_elems * sizeof(__nv_bfloat16),
                                 cudaMemcpyDeviceToHost, stream));
      gpu::sync_download(stream);
      hooks.sample_peak();
    }

    H3_CHECK(dac_tokens == speech_tokens && dac_tokens == k_head_audio_tokens + plan.body_chunks * k_body_audio_tokens,
               "Vidu-S3 Avatar audio token count mismatch between DAC and Wav2Vec2");
    const int dac_c = cfg.dac_channels;
    const int speech_c = cfg.speech_channels;
    const int total_c = dac_c + speech_c;
    out.total_audio_tokens = dac_tokens;
    out.avatar_audio_cond_bf16.resize(std::size_t(dac_tokens) * std::size_t(total_c));
    out.avatar_dac_ct_f32.resize(std::size_t(dac_c) * std::size_t(dac_tokens));
    for (int t = 0; t < dac_tokens; ++t) {
      __nv_bfloat16* dst_row = out.avatar_audio_cond_bf16.data() + std::size_t(t) * std::size_t(total_c);
      const float* dac_row = dac_tc_f32.data() + std::size_t(t) * std::size_t(dac_c);
      const __nv_bfloat16* sp_row = speech_tc_bf16.data() + std::size_t(t) * std::size_t(speech_c);
      for (int c = 0; c < dac_c; ++c) {
        dst_row[c] = __float2bfloat16_rn(dac_row[c]);
        out.avatar_dac_ct_f32[std::size_t(c) * std::size_t(dac_tokens) + std::size_t(t)] = dac_row[c];
      }
      std::memcpy(dst_row + dac_c, sp_row, std::size_t(speech_c) * sizeof(__nv_bfloat16));
    }
  }

  return out;
}

}  // namespace h3::vidu_s3
