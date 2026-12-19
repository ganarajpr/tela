#include "check.h"
#include "core/safetensors.h"
#include "models/h3/config.h"
#include "models/h3/teacher_dump.h"

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

using namespace tela;
using check::require;

int main() {
  return check::run("model_teacher_dump", [] {
    require(model::f32_to_bf16(1.f) == 0x3f80 && model::f32_to_bf16(-2.f) == 0xc000, "bf16 of exact values");
    require(model::f32_to_bf16(1.f + 1.f / 256.f) == 0x3f80, "bf16 ties round to even");
    require(model::f32_to_bf16(1.f + 3.f / 256.f) == 0x3f82, "bf16 rounds up past the tie");

    constexpr int t = 2, lh = 4, lw = 6, at = 3, steps = 2;
    constexpr std::size_t vn = std::size_t(model::latent_channels) * t * lh * lw;
    constexpr std::size_t an = std::size_t(model::audio_streams) * at * model::audio_in;
    std::vector<float> nv(vn), na(an), cond(std::size_t(5) * model::video_in);
    for (std::size_t i = 0; i < nv.size(); ++i) nv[i] = 0.01f * float(i);
    for (std::size_t i = 0; i < na.size(); ++i) na[i] = -0.02f * float(i);
    for (std::size_t i = 0; i < cond.size(); ++i) cond[i] = float(i);
    std::vector<model::TeacherStep> st(steps);
    for (int k = 0; k < steps; ++k) {
      st[k].step = k;
      st[k].sigma_video = 1.f - 0.25f * float(k), st[k].next_video = st[k].sigma_video - 0.25f;
      st[k].sigma_audio = st[k].sigma_video, st[k].next_audio = st[k].next_video;
      st[k].x_in_video.assign(vn, std::uint16_t(100 + k));
      st[k].x0_video.assign(vn, std::uint16_t(200 + k));
      st[k].x_in_audio.assign(an, float(k));
      st[k].x0_audio.assign(an, float(k) + 0.5f);
    }
    std::vector<std::uint16_t> vh(std::size_t(t) * (lh / 2) * (lw / 2) * model::hidden, 7);
    std::vector<float> te(model::curve_dim, 0.5f);
    const model::VideoHDump hd{.video_h_bf16 = vh, .t_emb = te, .video_t = t, .latent_h = lh, .latent_w = lw, .sigma_last = 0.25f};
    const auto file = check::scratch("teacher_dump/dump.safetensors");
    model::write_teacher_dump(file, {.video_t = t, .latent_h = lh, .latent_w = lw, .audio_t = at, .noise_video = nv,
                                     .noise_audio = na, .cond_video = cond, .steps = st, .video_h = &hd,
                                     .metadata = {{"seed", "42"}}});

    const Safetensors f(file);
    const TensorView& n = f.at("noise_video");
    require(n.dtype == Dtype::f32 && n.shape == std::vector<std::int64_t>({model::latent_channels, t, lh, lw}), "noise_video is f32 [C,T,H,W]");
    require(std::memcmp(n.data, nv.data(), n.bytes) == 0, "noise_video round-trips");
    require(f.at("noise_audio").shape == std::vector<std::int64_t>({model::audio_streams, at, model::audio_in}), "noise_audio shape");
    require(f.at("cond_video").shape == std::vector<std::int64_t>({5, model::video_in}), "cond_video shape");
    const TensorView& x0 = f.at("x0_video.1");
    require(x0.dtype == Dtype::bf16 && x0.bytes == vn * 2 && reinterpret_cast<const std::uint16_t*>(x0.data)[0] == 201, "x0_video.1 is bf16 and round-trips");
    require(reinterpret_cast<const std::uint16_t*>(f.at("x_in_video.0").data)[vn - 1] == 100, "x_in_video.0 round-trips");
    require(reinterpret_cast<const float*>(f.at("x0_audio.0").data)[0] == 0.5f, "x0_audio.0 round-trips");
    const TensorView& sg = f.at("sigmas");
    require(sg.shape == std::vector<std::int64_t>({steps, 4}) && reinterpret_cast<const float*>(sg.data)[4] == 0.75f, "sigmas [steps,4]");
    require(f.at("video_h").shape == std::vector<std::int64_t>({t, lh / 2, lw / 2, model::hidden}) && f.has("t_emb"), "video_h and t_emb ride along");
    const auto& md = f.metadata();
    require(md.at("steps_dumped") == "0,1" && md.at("seed") == "42" && md.at("video_t") == "2" && md.at("audio_t") == "3", "metadata");

    st[0].x0_video.pop_back();
    require(!check::error_of([&] {
              model::write_teacher_dump(file, {.video_t = t, .latent_h = lh, .latent_w = lw, .audio_t = at, .noise_video = nv, .steps = st});
            }).empty(), "a wrong-sized step is rejected");
  });
}
