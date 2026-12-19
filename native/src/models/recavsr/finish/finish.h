#pragma once

#include "models/recavsr/finish/hdr10.h"
#include "models/recavsr/finish/kernels.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <filesystem>
#include <memory>

namespace recavsr::finish {

enum class CropAlign { center, top_left };

struct FinishConfig {
  int out_width = 3840;
  int out_height = 2160;
  int source_fps = 24;
  int fps_multiplier = 2;  // 2: VideoFrameGeneration x2; 1: keep the source rate
  bool hdr = true;  // true: TrueHDR + HDR10 SEI (10-bit BT.2020 PQ); false: 8-bit BT.709 SDR
  // One TrueHDR run per frame instead of two. About 8 s faster on a 15 s clip, but a few percent of frames come out
  // as a neighbouring frame (min PSNR vs the exact path about 29 dB); the exact path is bit-stable.
  bool hdr_single_run = false;
  CropAlign crop_align = CropAlign::center;
  int nits = 1000;
  std::uint32_t bitrate_bps = 27'000'000;
  std::uint32_t max_bitrate_bps = 40'000'000;
  int gop_frames = 120;
  int segment_frames = 120;
  int encode_lanes = 2;
  int lookahead_frames = 32;
  bool hold_last_frame = false;
  ContentLight light;
  int device = 0;
  std::filesystem::path workdir;
  std::filesystem::path ffmpeg;
  std::filesystem::path vfx_dir;
};

struct FrameView {
  const void* device = nullptr;
  PixelLayout layout = PixelLayout::rgb_u8_packed;
  int width = 0;
  int height = 0;
  std::size_t pitch_bytes = 0;  // 0 = tight rows
  cudaStream_t stream = nullptr;
};

struct FinishStats {
  int frames_in = 0;
  int frames_out = 0;
  double encode_wait_s = 0.0;
};

// Source-rate RGB frames on the GPU in, an HEVC mp4 out. The two stages are independent:
//   fps_multiplier 2: VideoFrameGeneration x2 (2N-1 frames out for N in)
//   hdr: TrueHDR (BT.2020 PQ) -> P010 -> NVENC Main10 -> HDR10 SEI; otherwise NV12 BT.709 -> NVENC Main, no SEI
// At least one of the two must be on. Frames must be at least out_width wide and out_height tall and are cropped
// to the output size (centred or from the top-left, see CropAlign).
class Finish {
 public:
  explicit Finish(const FinishConfig& config);
  ~Finish();
  Finish(const Finish&) = delete;
  Finish& operator=(const Finish&) = delete;

  // Returns once the frame has been copied out of `frame`, so the caller may reuse its buffer.
  void push(const FrameView& frame);

  // Drains the encoders and writes `mp4`; `audio_from` (optional) lends its audio track by stream copy.
  FinishStats close(const std::filesystem::path& mp4, const std::filesystem::path& audio_from = {});

 private:
  struct State;
  std::unique_ptr<State> state_;
};

}  // namespace recavsr::finish
