#include "models/recavsr/finish/finish_c.h"

#include "models/recavsr/finish/compat.h"
#include "models/recavsr/finish/finish.h"

#include <cstdio>
#include <exception>
#include <memory>

struct tela_rtx_finish {
  std::unique_ptr<recavsr::finish::Finish> impl;
};

namespace {

namespace fin = ::recavsr::finish;

template <class Fn>
int guarded(char* error, std::size_t error_bytes, Fn&& fn) {
  try {
    fn();
    return 0;
  } catch (const std::exception& e) {
    if (error && error_bytes) std::snprintf(error, error_bytes, "%s", e.what());
  } catch (...) {
    if (error && error_bytes) std::snprintf(error, error_bytes, "unknown error");
  }
  return -1;
}

std::filesystem::path path_of(const char* utf8) { return utf8 ? recavsr::finish::path_from_utf8(utf8) : std::filesystem::path(); }

}  // namespace

extern "C" {

tela_rtx_finish_config tela_rtx_finish_default_config(void) {
  const fin::FinishConfig d;
  return {d.out_width, d.out_height, d.source_fps, d.fps_multiplier, d.hdr_single_run ? 1 : 0, d.hdr ? 1 : 0, d.crop_align == fin::CropAlign::top_left ? 1 : 0, d.nits, d.bitrate_bps, d.max_bitrate_bps, d.gop_frames, d.segment_frames, d.encode_lanes,
          d.lookahead_frames, d.hold_last_frame ? 1 : 0, d.light.max_cll_nits, d.light.max_fall_nits, d.device, nullptr, nullptr, nullptr};
}

int tela_rtx_finish_open(const tela_rtx_finish_config* c, tela_rtx_finish** out, char* error, size_t error_bytes) {
  return guarded(error, error_bytes, [&] {
    fin::FinishConfig cfg;
    cfg.out_width = c->out_width;
    cfg.out_height = c->out_height;
    cfg.source_fps = c->source_fps;
    cfg.fps_multiplier = c->fps_multiplier;
    cfg.hdr = c->hdr != 0;
    cfg.hdr_single_run = c->hdr_single_run != 0;
    cfg.crop_align = c->crop_top_left ? fin::CropAlign::top_left : fin::CropAlign::center;
    cfg.nits = c->nits;
    cfg.bitrate_bps = c->bitrate_bps;
    cfg.max_bitrate_bps = c->max_bitrate_bps;
    cfg.gop_frames = c->gop_frames;
    cfg.segment_frames = c->segment_frames;
    cfg.encode_lanes = c->encode_lanes;
    cfg.lookahead_frames = c->lookahead_frames;
    cfg.hold_last_frame = c->hold_last_frame != 0;
    cfg.light = {std::uint16_t(c->max_cll_nits), std::uint16_t(c->max_fall_nits)};
    cfg.device = c->device;
    cfg.workdir = path_of(c->workdir);
    cfg.ffmpeg = path_of(c->ffmpeg);
    cfg.vfx_dir = path_of(c->vfx_dir);
    auto handle = std::make_unique<tela_rtx_finish>();
    handle->impl = std::make_unique<fin::Finish>(cfg);
    *out = handle.release();
  });
}

int tela_rtx_finish_push(tela_rtx_finish* f, const void* device_rgb, int layout, int width, int height, size_t pitch_bytes, void* cuda_stream,
                         char* error, size_t error_bytes) {
  return guarded(error, error_bytes, [&] {
    f->impl->push({.device = device_rgb,
                   .layout = static_cast<fin::PixelLayout>(layout),
                   .width = width,
                   .height = height,
                   .pitch_bytes = pitch_bytes,
                   .stream = static_cast<cudaStream_t>(cuda_stream)});
  });
}

int tela_rtx_finish_close(tela_rtx_finish* f, const char* mp4_path, const char* audio_from_path, int* frames_out, char* error, size_t error_bytes) {
  return guarded(error, error_bytes, [&] {
    const fin::FinishStats stats = f->impl->close(path_of(mp4_path), path_of(audio_from_path));
    if (frames_out) *frames_out = stats.frames_out;
  });
}

void tela_rtx_finish_destroy(tela_rtx_finish* f) { delete f; }

}
