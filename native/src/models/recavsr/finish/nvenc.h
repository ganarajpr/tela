#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <vector>

namespace recavsr::finish::nvenc {

struct Params {
  int width = 3840;
  int height = 2160;
  int fps = 48;
  std::uint32_t bitrate_bps = 27'000'000;
  std::uint32_t max_bitrate_bps = 40'000'000;
  int gop = 120;
  int lookahead = 32;
  bool hdr10 = true;  // true: P010, Main10, BT.2020 PQ tags. false: NV12, Main, BT.709 tags.
};

// Frames the encoder may hold before it hands back the oldest one: lookahead plus a small pipeline margin.
int in_flight_frames(const Params& params) noexcept;

// One NVENC HEVC Main10 session that encodes one closed-GOP segment of P010 device frames into an Annex-B stream.
class Encoder {
 public:
  Encoder(const Params& params, std::FILE* out);
  ~Encoder();
  Encoder(const Encoder&) = delete;
  Encoder& operator=(const Encoder&) = delete;

  // `frame` is a device pointer (P010 or NV12 per Params::hdr10), luma plane then chroma plane, `pitch_bytes` apart rows. The frame must stay untouched
  // until its `tag` appears in take_released().
  void submit(void* frame, std::size_t pitch_bytes, std::uint64_t tag);
  void flush();
  std::vector<std::uint64_t> take_released();

 private:
  struct Impl;
  Impl* impl_;
};

}  // namespace recavsr::finish::nvenc
