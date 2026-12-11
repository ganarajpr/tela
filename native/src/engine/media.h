#pragma once

#include "h3/engine.h"

#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace h3::engine {

inline constexpr int k_default_video_crf = 16;

struct VideoEncodeOptions {
  int crf = k_default_video_crf;
  std::string pix_fmt = "yuv420p";
};

struct Clip {
  std::vector<std::uint8_t> frames;
  int count = 0;
  int width = 0;
  int height = 0;
  double fps = 0.0;
  std::vector<float> audio;
  int audio_samples = 0;
  int audio_rate = 0;
};

struct Picture {
  std::vector<std::uint8_t> rgb;
  int width = 0;
  int height = 0;
};

struct Latent {
  std::vector<float> data;
  int c = 0, t = 0, h = 0, w = 0;
};

struct Pcm {
  std::vector<float> samples;
  int count = 0;
  int rate = 0;
};

void check_file(const std::filesystem::path& file, const char* what);
void validate_video_encode(const VideoEncodeOptions& opt);
int default_video_crf();

Clip read_clip(const std::filesystem::path& video, int max_frames = 0, double target_fps = 24.0);
Clip read_clip_tail(const std::filesystem::path& video, int tail_frames, bool read_audio, double target_fps = 24.0);
Picture read_picture(const std::filesystem::path& image);
Pcm read_pcm(const std::filesystem::path& file);
Pcm read_pcm_tail(const std::filesystem::path& file, int tail_samples_32k, int default_raw_rate = 32000);

void write_clip(const h3_outputs& outputs, const std::filesystem::path& mp4,
                const VideoEncodeOptions& encode = {}, double fps = 24.0);
void write_image(const h3_outputs& outputs, const std::filesystem::path& image);
Latent read_latent(const std::filesystem::path& file);
void write_latent(const std::filesystem::path& file, std::span<const float> data, int c, int t, int h, int w);
inline constexpr std::string_view k_x0_tail_tensor = "x0_video";
Latent read_x0_tail(const std::filesystem::path& file);
void write_x0_tail(const std::filesystem::path& file, std::span<const float> data, int c, int t, int h, int w);
std::vector<float> latent_tail(std::span<const float> data, int c, int t, int h, int w, int take);
void write_pcm(const std::filesystem::path& file, std::span<const float> interleaved_stereo);
void write_png_fast(const std::uint8_t* rgb, int width, int height, const std::filesystem::path& path);
void concat_clips(std::span<const std::filesystem::path> inputs, const std::filesystem::path& mp4,
                  const VideoEncodeOptions& encode = {});
bool convert_openai_rgba_mask(const std::filesystem::path& src, const std::filesystem::path& dst);

}
