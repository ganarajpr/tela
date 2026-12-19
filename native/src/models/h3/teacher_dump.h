#pragma once

#include "models/h3/video_h_dump.h"

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace tela::model {

struct TeacherStep {
  int step = 0;
  float sigma_video = 0.f, sigma_audio = 0.f, next_video = 0.f, next_audio = 0.f;
  std::vector<std::uint16_t> x_in_video, x0_video;
  std::vector<float> x_in_audio, x0_audio;
};

struct TeacherDump {
  int video_t = 0, latent_h = 0, latent_w = 0, audio_t = 0;
  std::span<const float> noise_video, noise_audio, cond_video;
  std::span<const TeacherStep> steps;
  const VideoHDump* video_h = nullptr;
  std::vector<std::pair<std::string, std::string>> metadata;
};

inline std::uint16_t f32_to_bf16(float f) noexcept {
  std::uint32_t u;
  std::memcpy(&u, &f, sizeof u);
  if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
  u += 0x7fffu + ((u >> 16) & 1u);
  return std::uint16_t(u >> 16);
}

void write_teacher_dump(const std::filesystem::path& file, const TeacherDump& dump);

}
