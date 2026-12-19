#include "models/h3/teacher_dump.h"

#include "core/safetensors.h"
#include "models/h3/config.h"

#include <cstddef>
#include <format>
#include <stdexcept>

namespace tela::model {

namespace {

TensorView f32_view(std::span<const float> v, std::vector<std::int64_t> shape) {
  return {.dtype = Dtype::f32, .shape = std::move(shape), .data = reinterpret_cast<const std::byte*>(v.data()), .bytes = v.size() * sizeof(float)};
}

TensorView bf16_view(std::span<const std::uint16_t> v, std::vector<std::int64_t> shape) {
  return {.dtype = Dtype::bf16, .shape = std::move(shape), .data = reinterpret_cast<const std::byte*>(v.data()), .bytes = v.size() * sizeof(std::uint16_t)};
}

}

void write_teacher_dump(const std::filesystem::path& file, const TeacherDump& d) {
  const std::int64_t T = d.video_t, H = d.latent_h, W = d.latent_w, C = latent_channels;
  const std::size_t video_n = std::size_t(C * T * H * W);
  const std::size_t audio_n = std::size_t(audio_streams) * std::size_t(d.audio_t) * audio_in;
  const auto bad = [](const std::string& what) { throw std::runtime_error("dump-teacher: " + what); };
  if (T <= 0 || H <= 0 || W <= 0 || d.steps.empty()) bad("empty geometry or no captured steps");
  if (d.noise_video.size() != video_n) bad(std::format("noise_video has {} values, expected {}", d.noise_video.size(), video_n));
  if (!d.noise_audio.empty() && d.noise_audio.size() != audio_n) bad("noise_audio size does not match audio_t");

  const std::vector<std::int64_t> vshape{C, T, H, W}, ashape{audio_streams, d.audio_t, audio_in};
  std::vector<std::pair<std::string, TensorView>> tensors;
  std::vector<float> sigmas;
  tensors.push_back({"noise_video", f32_view(d.noise_video, vshape)});
  if (!d.noise_audio.empty()) tensors.push_back({"noise_audio", f32_view(d.noise_audio, ashape)});
  if (!d.cond_video.empty()) {
    if (d.cond_video.size() % video_in != 0) bad("cond_video is not a whole number of patch rows");
    tensors.push_back({"cond_video", f32_view(d.cond_video, {std::int64_t(d.cond_video.size() / video_in), video_in})});
  }
  std::string ids;
  for (const TeacherStep& s : d.steps) {
    if (s.x_in_video.size() != video_n || s.x0_video.size() != video_n) bad(std::format("step {} video size mismatch", s.step));
    const bool audio = !s.x0_audio.empty();
    if (audio && (s.x_in_audio.size() != audio_n || s.x0_audio.size() != audio_n)) bad(std::format("step {} audio size mismatch", s.step));
    tensors.push_back({std::format("x_in_video.{}", s.step), bf16_view(s.x_in_video, vshape)});
    tensors.push_back({std::format("x0_video.{}", s.step), bf16_view(s.x0_video, vshape)});
    if (audio) {
      tensors.push_back({std::format("x_in_audio.{}", s.step), f32_view(s.x_in_audio, ashape)});
      tensors.push_back({std::format("x0_audio.{}", s.step), f32_view(s.x0_audio, ashape)});
    }
    sigmas.insert(sigmas.end(), {s.sigma_video, s.sigma_audio, s.next_video, s.next_audio});
    ids += (ids.empty() ? "" : ",") + std::to_string(s.step);
  }
  tensors.push_back({"sigmas", f32_view(sigmas, {std::int64_t(d.steps.size()), 4})});
  if (d.video_h) add_video_h_tensors(*d.video_h, tensors);

  std::vector<std::pair<std::string, std::string>> metadata{
      {"format", "tela-teacher-dump v1"},
      {"video_t", std::to_string(d.video_t)},
      {"video_h_lat", std::to_string(d.latent_h)},
      {"video_w_lat", std::to_string(d.latent_w)},
      {"ph", std::to_string(d.latent_h / 2)},
      {"pw", std::to_string(d.latent_w / 2)},
      {"audio_t", std::to_string(d.audio_t)},
      {"video_layout", "C,T,H,W (x_in/x0/noise cover the generated target frames only; context latents are separate cond tokens in cond_video)"},
      {"audio_layout", "streams,audio_t,audio_in"},
      {"sigmas_layout", "per dumped step: sigma_video, sigma_audio, next_video, next_audio"},
      {"steps_dumped", ids},
  };
  metadata.insert(metadata.end(), d.metadata.begin(), d.metadata.end());
  if (file.has_parent_path()) std::filesystem::create_directories(file.parent_path());
  write_safetensors(file, tensors, metadata);
}

}
