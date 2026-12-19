#pragma once

#include "core/safetensors.h"

#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace tela::model {

struct VideoHDump {
  std::span<const std::uint16_t> video_h_bf16;
  std::span<const float> t_emb;
  int video_t = 0, latent_h = 0, latent_w = 0;
  float sigma_last = 0.f;
  std::string checkpoint;
};

void add_video_h_tensors(const VideoHDump& dump, std::vector<std::pair<std::string, TensorView>>& tensors);

void write_video_h_dump(const std::filesystem::path& file, const VideoHDump& dump);

}
