#include "models/h3/cache.h"

#include "core/log.h"
#include "core/perf.h"
#include "core/sha256.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <exception>
#include <future>
#include <stdexcept>
#include <string>
#include <thread>

namespace h3::engine {
namespace {

using Clock = std::chrono::steady_clock;
using Digest = std::array<std::uint8_t, 32>;

void hash_bulk(Sha256& out, const void* data, std::size_t bytes) {
  if (bytes < (std::size_t(4) << 20)) { out.update(data, bytes); return; }
  constexpr int k_threads = 8;
  const auto* p = static_cast<const std::uint8_t*>(data);
  std::array<Digest, k_threads> parts{};
  const std::size_t stride = (bytes + k_threads - 1) / k_threads;
  {
    std::vector<std::jthread> pool;
    pool.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
      const std::size_t off = std::min(bytes, std::size_t(t) * stride);
      const std::size_t len = std::min(stride, bytes - off);
      pool.emplace_back([&, t, off, len] { parts[t] = Sha256::bytes(p + off, len); });
    }
  }
  out.update_val(bytes);
  for (const Digest& d : parts) out.update_val(d);
}

std::size_t picture_bytes(int width, int height) { return std::size_t(width) * height * 3; }

Digest context_digest(const Digest& base, const Geometry& g, const KeyframeInputs* kf) {
  Sha256 ch;
  ch.update_val(base).update_val(g.context_video_frames).update_val(g.context_audio_frames)
    .update_val(g.context_video_t).update_val(g.context_audio_t);
  if (!kf) return ch.digest();
  const h3_video& cv = kf->context_video;
  ch.update_val(cv.width).update_val(cv.height);
  const std::uint8_t has_latent = kf->has_context_latent() ? 1 : 0;
  ch.update_val(has_latent);
  if (has_latent) hash_bulk(ch, kf->context_video_latent.data(), kf->context_video_latent.size() * sizeof(float));
  if (cv.rgb) hash_bulk(ch, cv.rgb, std::size_t(g.context_video_frames) * picture_bytes(cv.width, cv.height));
  if (g.context_audio_t <= 0) return ch.digest();
  const h3_audio_ref& ca = kf->context_audio;
  const bool from_file = ca.pcm != nullptr && ca.samples > 0;
  const float* pcm = from_file ? ca.pcm : cv.audio;
  const int samples = from_file ? ca.samples : cv.audio_samples;
  const int channels = from_file ? ca.channels : cv.audio_channels;
  const int rate = from_file ? ca.rate : cv.audio_rate;
  ch.update_val(samples).update_val(channels).update_val(rate);
  if (pcm && samples > 0) hash_bulk(ch, pcm, std::size_t(samples) * std::max(0, channels) * sizeof(float));
  return ch.digest();
}

}

std::array<Cache::Digest, Cache::piece_count> Cache::compute_piece_digests(
    const h3_inputs& in, const Geometry& g, const std::vector<h3_picture>& pics,
    const std::vector<h3_video>& guides_in, const std::vector<h3_audio_ref>& audios_in,
    const KeyframeInputs* kf, PromptCacheKey pk) const {
  std::array<Digest, piece_count> wanted{};
  Sha256 sh, gd, sd, kh;
  sh.update_len_str(identity_).update_val(pics.size());
  for (std::size_t i = 0; i < pics.size(); ++i) {
    sh.update_val(g.sheets[i].width).update_val(g.sheets[i].height).update_val(g.sheets[i].vision_width)
      .update_val(g.sheets[i].vision_height).update_val(pics[i].width).update_val(pics[i].height);
    hash_bulk(sh, pics[i].rgb, picture_bytes(pics[i].width, pics[i].height));
  }
  wanted[sheet] = sh.digest();

  const std::uint8_t is_remake = g.is_remake ? 1 : 0;
  gd.update_len_str(identity_).update_val(is_remake).update_val(g.guides.size());
  for (std::size_t i = 0; i < g.guides.size(); ++i) {
    const GuideGeometry& gg = g.guides[i];
    const h3_video& v = guides_in[i];
    gd.update_val(gg.frames).update_val(gg.feed_width).update_val(gg.feed_height)
      .update_val(gg.width).update_val(gg.height).update_val(v.width).update_val(v.height);
    const std::size_t rgb_bytes =
        (gg.frames > 0 && v.rgb) ? std::size_t(gg.frames) * picture_bytes(v.width, v.height) : 0;
    if (rgb_bytes > 0) hash_bulk(gd, v.rgb, rgb_bytes);
  }
  wanted[guide] = gd.digest();

  auto hash_audio = [&](const AudioGeometry& ag, const float* pcm, int rate, int channels) {
    sd.update_val(ag.cut).update_val(ag.samples).update_val(ag.reference_t).update_val(ag.reference_offset)
      .update_val(rate).update_val(channels);
    const std::size_t bytes = (pcm && ag.cut > 0) ? std::size_t(ag.cut) * std::max(0, channels) * sizeof(float) : 0;
    if (bytes > 0) hash_bulk(sd, pcm, bytes);
  };
  sd.update_len_str(identity_).update_val(is_remake).update_val(g.audio_t).update_val(g.target_audio_samples)
    .update_val(g.guides.size());
  for (std::size_t i = 0; i < g.guides.size(); ++i)
    hash_audio(g.guides[i].audio, guides_in[i].audio, guides_in[i].audio_rate, guides_in[i].audio_channels);
  sd.update_val(g.standalone_audios.size());
  for (std::size_t i = 0; i < g.standalone_audios.size(); ++i)
    hash_audio(g.standalone_audios[i], audios_in[i].pcm, audios_in[i].rate, audios_in[i].channels);
  wanted[sound] = sd.digest();

  const std::uint8_t has_first = g.has_first_frame ? 1 : 0;
  const std::uint8_t has_last = g.has_last_frame ? 1 : 0;
  kh.update_len_str(identity_).update_val(is_remake).update_val(g.width).update_val(g.height).update_val(g.frames)
    .update_val(has_first).update_val(has_last).update_val(g.pins.size());
  for (int pin : g.pins) kh.update_val(pin);
  for (int pinned : g.pinned_sheets) kh.update_val(pinned);
  if (!g.pins.empty()) kh.update_val(wanted[sheet]);
  if (g.has_first_frame && kf && kf->first.rgb) {
    kh.update_val(kf->first.width).update_val(kf->first.height);
    hash_bulk(kh, kf->first.rgb, picture_bytes(kf->first.width, kf->first.height));
  }
  if (g.has_last_frame && kf && kf->last.rgb) {
    kh.update_val(kf->last.width).update_val(kf->last.height);
    hash_bulk(kh, kf->last.rgb, picture_bytes(kf->last.width, kf->last.height));
  }
  const Digest prompt_keyframes = kh.digest();
  wanted[keyframes] = g.context_video_t > 0 ? context_digest(prompt_keyframes, g, kf) : prompt_keyframes;

  Sha256 pr;
  pr.update_len_str(identity_).update_val(is_remake).update_len_str(in.prompt)
    .update_val(g.width).update_val(g.height).update_val(g.frames).update_val(g.guides.size());
  for (std::size_t i = 0; i < g.guides.size(); ++i) {
    const std::uint8_t has_st = (!g.is_remake && guides_in[i].audio != nullptr && g.guides[i].audio.cut > 0) ? 1 : 0;
    pr.update_val(has_st);
  }
  int sa_count = 0;
  if (!g.is_remake)
    for (std::size_t i = 0; i < g.standalone_audios.size(); ++i)
      if (audios_in[i].pcm != nullptr && g.standalone_audios[i].cut > 0) ++sa_count;
  const std::uint8_t use_gazes = pk.use_gazes ? 1 : 0;
  const std::uint8_t capture_sal = pk.capture_saliency ? 1 : 0;
  pr.update_val(sa_count).update_val(pk.prompt_frames).update_val(use_gazes).update_val(capture_sal);
  if (g.is_remake) pr.update_val(pics.size() + std::size_t(g.visual_refmod_count));
  else pr.update_val(wanted[sheet]).update_val(wanted[guide]).update_val(prompt_keyframes);
  wanted[prompt] = pr.digest();
  return wanted;
}

std::array<double, Cache::piece_count> Cache::load_or_encode_pieces(
    const h3_inputs& in, const Geometry& g, const KeyframeInputs* kf, const std::array<bool, piece_count>& need_piece,
    const std::array<bool, piece_count>& cached, const std::array<Digest, piece_count>& wanted,
    bool is_bypass, bool run_overlap, const Encoders& enc) {
  auto commit_piece = [&](int piece) {
    if (is_bypass) keys_[piece].reset();
    else keys_[piece] = wanted[piece];
  };

  std::array<double, piece_count> piece_ms{};
  auto encode_piece = [&](int piece) {
    const auto t0 = Clock::now();
    switch (piece) {
      case prompt:
        if (!enc.prompt) throw std::runtime_error("cache: prompt encoder is not bound");
        encoded_.prompt = enc.prompt(in, g);
        break;
      case sheet:
        if (!need_piece[sheet]) { encoded_.sheets.clear(); encoded_.sheet = {}; }
        else {
          if (!enc.sheets) throw std::runtime_error("cache: sheet encoder is not bound");
          encoded_.sheets = enc.sheets(in, g);
        }
        break;
      case guide:
        if (!need_piece[guide]) { encoded_.guides.clear(); }
        else {
          if (!enc.guides) throw std::runtime_error("cache: guide encoder is not bound");
          encoded_.guides = enc.guides(in, g);
        }
        break;
      case sound:
        if (!need_piece[sound]) { encoded_.sound = {}; }
        else {
          if (!enc.sound) throw std::runtime_error("cache: sound encoder is not bound");
          encoded_.sound = enc.sound(in, g);
        }
        break;
      case keyframes:
        if (!need_piece[keyframes]) { encoded_.keyframes.clear(), encoded_.audio_keyframes.clear(); }
        else {
          if (!enc.keyframes) throw std::runtime_error("cache: keyframes encoder is not bound");
          const KeyframeInputs empty_kf{};
          const KeyframeInputs& inputs = kf ? *kf : empty_kf;
          encoded_.keyframes = enc.keyframes(inputs, g);
          encoded_.audio_keyframes = (g.context_audio_t > 0 && enc.context_audio) ? enc.context_audio(inputs, g)
                                                                                  : std::vector<AudioKeyframe>{};
        }
        break;
    }
    piece_ms[piece] = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    commit_piece(piece);
  };

  if (!run_overlap) {
    for (int piece = 0; piece < piece_count; ++piece)
      if (!cached[piece]) encode_piece(piece);
    return piece_ms;
  }

  perf::state().overlap_encode = true;
  if (!enc.prompt) throw std::runtime_error("cache: prompt encoder is not bound");
  int dev = 0;
  const bool has_dev = (cudaGetDevice(&dev) == cudaSuccess);
  struct OverlapGuard {
    const std::function<void(bool)>& set_overlap;
    explicit OverlapGuard(const std::function<void(bool)>& fn) : set_overlap(fn) {
      if (set_overlap) set_overlap(true);
    }
    ~OverlapGuard() {
      if (set_overlap) set_overlap(false);
    }
  } guard(enc.set_overlap);

  double prompt_dur_ms = 0.0;
  auto prompt_fut = std::async(std::launch::async, [&] {
    if (has_dev) cudaSetDevice(dev);
    const auto t0 = Clock::now();
    Prompt res = enc.prompt(in, g);
    prompt_dur_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return res;
  });

  std::exception_ptr vae_err;
  try {
    for (int piece : {sheet, guide, sound, keyframes}) if (!cached[piece]) encode_piece(piece);
  } catch (...) {
    vae_err = std::current_exception();
  }

  try {
    encoded_.prompt = prompt_fut.get();
    piece_ms[prompt] = prompt_dur_ms;
    commit_piece(prompt);
  } catch (...) {
    if (vae_err) std::rethrow_exception(vae_err);
    throw;
  }
  if (vae_err) std::rethrow_exception(vae_err);
  return piece_ms;
}

Cache::Result Cache::refresh(const h3_inputs& in, const Geometry& g, bool is_bypass, const KeyframeInputs* kf,
                             PromptCacheKey pk, const Encoders* encoders) {
  const Encoders& enc = encoders ? *encoders : encoders_;
  const std::vector<h3_picture> pics = input_sheets(in);
  const std::vector<h3_video> guides_in = g.guides.empty() ? std::vector<h3_video>{} : input_guides(in, g.audio_mode);
  const std::vector<h3_audio_ref> audios_in =
      g.standalone_audios.empty() ? std::vector<h3_audio_ref>{} : standalone_audios(in, g.audio_mode);
  if (!in.prompt) throw std::runtime_error("cache: the prompt is required");
  if (guides_in.size() != g.guides.size()) throw std::runtime_error("cache: guide count does not match geometry");
  if (audios_in.size() != g.standalone_audios.size())
    throw std::runtime_error("cache: standalone audio count does not match geometry");
  for (std::size_t i = 0; i < guides_in.size(); ++i)
    if (g.guides[i].frames > 0 && !guides_in[i].rgb)
      throw std::runtime_error("cache: guide pixels are NULL with positive guide_frames");
  if (pics.size() != g.sheets.size()) throw std::runtime_error("cache: sheet count does not match geometry");
  for (std::size_t i = 0; i < pics.size(); ++i)
    if (!pics[i].rgb || pics[i].width <= 0 || pics[i].height <= 0)
      throw std::runtime_error("cache: every input sheet needs RGB pixels and positive size");
  if (g.has_first_frame && (!kf || !kf->first.rgb || kf->first.width <= 0 || kf->first.height <= 0))
    throw std::runtime_error("cache: first_frame needs RGB pixels and positive size");
  if (g.context_video_t > 0 &&
      (!kf || (!kf->has_context_latent() && !kf->context_video.rgb) || kf->context_video.frames != g.context_video_frames))
    throw std::runtime_error("cache: context_video needs RGB pixels or an x0 latent matching the geometry");
  if (g.has_last_frame && (!kf || !kf->last.rgb || kf->last.width <= 0 || kf->last.height <= 0))
    throw std::runtime_error("cache: last_frame needs RGB pixels and positive size");

  std::array<bool, piece_count> cached{};
  std::array<Digest, piece_count> wanted{};
  if (!is_bypass) {
    wanted = compute_piece_digests(in, g, pics, guides_in, audios_in, kf, pk);
    for (int p = 0; p < piece_count; ++p) cached[p] = keys_[p] && *keys_[p] == wanted[p];
  }

  const bool has_sheets = !pics.empty();
  const bool has_guide = !g.guides.empty();
  const bool has_sound = g.is_remake ? (g.audio_t > 0 && g.target_audio_samples > 0) : g.has_any_audio();
  const bool has_keyframes = g.has_keyframes();
  const std::array<bool, piece_count> need_piece = {true, has_sheets, has_guide, has_sound, has_keyframes};
  const bool miss_prompt = !cached[prompt];
  const bool miss_sheet = has_sheets && !cached[sheet];
  const bool miss_guide = has_guide && !cached[guide];
  const bool miss_sound = has_sound && !cached[sound];
  const bool miss_keyframes = has_keyframes && !cached[keyframes];
  if ((miss_prompt || miss_sheet || miss_guide || miss_sound || miss_keyframes) && enc.prepare)
    enc.prepare(in, g, miss_prompt, miss_sheet, miss_guide, miss_sound, miss_keyframes);

  const bool run_overlap = enc.prepare && enc.should_overlap && miss_prompt &&
                           (miss_sheet || miss_guide || miss_sound || miss_keyframes) && enc.should_overlap();
  const auto piece_ms = load_or_encode_pieces(in, g, kf, need_piece, cached, wanted, is_bypass, run_overlap, enc);

  const std::array<const char*, piece_count> names = {"prompt", "sheet", "guide", "sound", "keyframes"};
  std::string line;
  bool is_hit = true;
  for (int piece = 0; piece < piece_count; ++piece) {
    is_hit = is_hit && cached[piece];
    if (piece == keyframes && !has_keyframes) continue;
    line += std::string(line.empty() ? "" : " ") + names[piece] + "=" + (cached[piece] ? "hit" : "miss");
  }
  if (run_overlap) line += " overlap=on";
  log("cache", line);
  return {encoded_, is_hit, piece_ms[prompt], piece_ms[sheet], piece_ms[guide], piece_ms[sound], piece_ms[keyframes]};
}

}
