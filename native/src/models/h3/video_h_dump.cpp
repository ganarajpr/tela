#include "models/h3/video_h_dump.h"

#include "core/safetensors.h"
#include "models/h3/config.h"

#include <cstddef>
#include <format>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tela::model {

void add_video_h_tensors(const VideoHDump& dump, std::vector<std::pair<std::string, TensorView>>& tensors) {
  const std::int64_t ph = dump.latent_h / 2, pw = dump.latent_w / 2;
  const std::int64_t rows = std::int64_t(dump.video_t) * ph * pw;
  if (dump.video_t <= 0 || ph <= 0 || pw <= 0 || std::size_t(rows) * hidden != dump.video_h_bf16.size())
    throw std::runtime_error(std::format("dump-video-h: {} bf16 values do not match video_t={} {}x{} patches x {}",
                                         dump.video_h_bf16.size(), dump.video_t, ph, pw, int(hidden)));
  if (dump.t_emb.size() != std::size_t(curve_dim))
    throw std::runtime_error(std::format("dump-video-h: t_emb has {} values, expected {}", dump.t_emb.size(), int(curve_dim)));
  tensors.push_back({"video_h", {.dtype = Dtype::bf16, .shape = {dump.video_t, ph, pw, std::int64_t(hidden)},
                                 .data = reinterpret_cast<const std::byte*>(dump.video_h_bf16.data()),
                                 .bytes = dump.video_h_bf16.size() * sizeof(std::uint16_t)}});
  tensors.push_back({"t_emb", {.dtype = Dtype::f32, .shape = {std::int64_t(curve_dim)},
                               .data = reinterpret_cast<const std::byte*>(dump.t_emb.data()), .bytes = dump.t_emb.size() * sizeof(float)}});
}

void write_video_h_dump(const std::filesystem::path& file, const VideoHDump& dump) {
  std::vector<std::pair<std::string, TensorView>> tensors;
  add_video_h_tensors(dump, tensors);
  if (file.has_parent_path()) std::filesystem::create_directories(file.parent_path());
  const std::int64_t ph = dump.latent_h / 2, pw = dump.latent_w / 2;
  const std::vector<std::pair<std::string, std::string>> metadata{
      {"video_t", std::to_string(dump.video_t)},     {"video_h_lat", std::to_string(dump.latent_h)},
      {"video_w_lat", std::to_string(dump.latent_w)}, {"ph", std::to_string(ph)},
      {"pw", std::to_string(pw)},                     {"sigma_last", std::format("{}", dump.sigma_last)},
      {"checkpoint", dump.checkpoint},
  };
  write_safetensors(file, tensors, metadata);
}

}
