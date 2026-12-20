#include "check.h"
#include "core/parse.h"
#include "engine/media.h"
#include "models/h3/stages.h"
#include "models/h3/dit_spectral.h"
#include "models/h3/layout.h"
#include "models/h3/options.h"
#include "models/h3/pack.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

using namespace tela;
using layout::Kind;
using check::require;

namespace {

model::Options parse(std::vector<std::string_view> pairs, model::Options options = {}) {
  return model::parse(pairs, options);
}

void test_split_path_frames() {
  const auto plain = parse::split_path_frames("/tmp/a.mp4");
  require(plain.path == "/tmp/a.mp4" && !plain.has_frames, "a bare path has no frame suffix");
  const auto frames = parse::split_path_frames("/tmp/a.mp4:22");
  require(frames.path == "/tmp/a.mp4" && frames.has_frames && frames.frames == 22, "a :22 suffix splits off");
  const auto drive = parse::split_path_frames("C:\\dir\\a.mp4");
  require(drive.path == "C:\\dir\\a.mp4" && !drive.has_frames, "the drive colon is not a frame suffix");
  const auto drive_frames = parse::split_path_frames("C:\\dir\\a.mp4:22");
  require(drive_frames.path == "C:\\dir\\a.mp4" && drive_frames.frames == 22, "a drive path takes a frame suffix");
  require(!parse::split_path_frames("a.mp4:").has_frames && !parse::split_path_frames("a.mp4:2x").has_frames,
          "an empty or non-digit suffix stays part of the path");
}

void test_context_options() {
  const model::Options video = parse({"context-video=/tmp/a.mp4"});
  require(video.context_video == "/tmp/a.mp4" && video.context_video_frames == 22, "context-video defaults to 22 frames");
  const model::Options win = parse({"context-video=C:\\dir\\a.mp4:39"});
  require(win.context_video == "C:\\dir\\a.mp4" && win.context_video_frames == 39, "a Windows path takes :39");
  require(parse({"context-video=C:\\dir\\a.mp4"}).context_video_frames == 22, "a Windows path without a suffix");
  const model::Options off = parse({"context-video=off"}, video);
  require(off.context_video.empty() && off.context_video_frames == 0, "context-video=off clears the clip and frames");
  require(!check::error_of([&] { parse({"context-video=a.mp4:10"}); }).empty(), "10 frames is not on the 17k+5 grid");
  require(!check::error_of([&] { parse({"context-video=a.mp4:4"}); }).empty(), "4 frames is below the 5-frame minimum");

  require(parse({}).context_audio_mode == model::ContextAudioMode::auto_, "context audio defaults to auto");
  require(parse({"context-audio=off"}).context_audio_mode == model::ContextAudioMode::off, "context-audio=off");
  require(parse({"context-audio=none"}).context_audio_mode == model::ContextAudioMode::off, "context-audio=none");
  const model::Options autoN = parse({"context-audio=auto:22"});
  require(autoN.context_audio_mode == model::ContextAudioMode::auto_ && autoN.context_audio_frames == 22 &&
              autoN.context_audio.empty(),
          "context-audio=auto:22 keeps the clip's audio with 22 frames");
  const model::Options file = parse({"context-audio=C:\\dir\\a.f32:22"});
  require(file.context_audio_mode == model::ContextAudioMode::file && file.context_audio == "C:\\dir\\a.f32" &&
              file.context_audio_frames == 22,
          "context-audio=<path>:22 selects the file");

  const model::Options dirty = parse({"context-video=/tmp/a.mp4:39", "context-audio=/tmp/a.f32:22"});
  const model::Options clean = parse({"reset=on"}, dirty);
  require(clean.context_video.empty() && clean.context_video_frames == 0 &&
              clean.context_audio_mode == model::ContextAudioMode::auto_ && clean.context_audio.empty() &&
              clean.context_audio_frames == 0,
          "reset=on clears every context field");
}

constexpr int k_text = 8, k_side = 64, k_lat = 4, k_frames = 73, k_ctx_t = 7, k_ctx_audio = 37, k_ref_audio = 40;

engine::Encoded make_encoded(const engine::Geometry& g) {
  engine::Encoded e;
  e.prompt.tags.assign(k_text, 1);
  e.prompt.states.resize(std::size_t(k_text) * model::text_dim);
  e.sheet = {std::vector<float>(std::size_t(model::latent_channels) * k_lat * k_lat, 0.25f), k_lat, k_lat, {}};
  e.keyframes = {{0, std::vector<float>(std::size_t(model::latent_channels) * k_ctx_t * k_lat * k_lat, 0.5f), k_ctx_t, k_lat, k_lat}};
  const std::size_t per_step = std::size_t(model::audio_in) * model::audio_streams;
  e.audio_keyframes = {{0.0, std::vector<float>(per_step * k_ctx_audio, 0.75f), k_ctx_audio}};
  e.sound.standalone_refs = {{std::vector<float>(per_step * k_ref_audio, -0.5f), k_ref_audio}};
  require(g.context_video_t == k_ctx_t && g.context_audio_t == k_ctx_audio, "geometry carries the context grid");
  return e;
}

void test_pack_layout() {
  std::vector<std::uint8_t> sheet_rgb(std::size_t(k_side) * k_side * 3, 128);
  std::vector<float> pcm(std::size_t(32000) * 2, 0.f);
  tela_inputs in{};
  in.sheet = sheet_rgb.data(), in.sheet_width = k_side, in.sheet_height = k_side;
  in.audio = pcm.data(), in.audio_samples = 32000, in.audio_rate = 32000, in.audio_channels = 2;
  in.width = k_side, in.height = k_side, in.frames = k_frames, in.seed = 7;
  in.prompt = "motion context";
  engine::PackSettings settings;
  settings.knots = {1.f, 0.972973f, 0.923077f, 0.8f, 0.571429f, 0.333333f, 0.f};
  settings.audio_mode = engine::AudioMode::generate;

  std::vector<std::uint8_t> ctx_rgb(std::size_t(22) * k_side * k_side * 3, 0);
  std::vector<float> ctx_pcm(std::size_t(32000) * 2, 0.f);
  engine::KeyframeInputs kf;
  kf.context_video = {ctx_rgb.data(), 22, k_side, k_side, 24.f, 0.0, ctx_pcm.data(), 32000, 32000, 2, 0};
  const engine::Geometry g = engine::geometry(in, settings, &kf);
  engine::Encoded e = make_encoded(g);

  const model::Request r = engine::pack(e, in, settings);
  std::vector<Kind> kinds;
  for (const layout::Segment& s : r.layout.segments) kinds.push_back(s.kind);
  const std::vector<Kind> want = {Kind::text, Kind::cond, Kind::cond_audio, Kind::ref_img, Kind::ref_audio, Kind::audio, Kind::video};
  require(kinds == want, "context cond + cond_audio come before the reference sheet and audio");
  require(r.layout.segments[1].end - r.layout.segments[1].begin == k_ctx_t * 4, "7 latent frames of 2x2 patches");
  require(r.layout.segments[2].end - r.layout.segments[2].begin == k_ctx_audio * model::audio_streams, "37 steps x 2 streams");

  const auto pos = [&](int row) { return r.layout.positions.data() + std::size_t(r.layout.engine_row[row]) * 3; };
  constexpr double k_rescale = 5.0 / 3.0, k_cursor = 49.0;
  constexpr std::array<int, 7> k_frame_start = {0, 1, 5, 9, 13, 17, 18};
  for (int k = 0; k < k_ctx_t; ++k)
    require(pos(k_text + k * 4)[0] == k_cursor + k_rescale * k_frame_start[k], "cond RoPE time for latent frame " + std::to_string(k));
  const int audio_begin = k_text + k_ctx_t * 4;
  for (int k = 0; k < k_ctx_audio; ++k)
    require(pos(audio_begin + k)[0] == k_cursor + k && pos(audio_begin + k_ctx_audio + k)[0] == k_cursor + k,
            "cond_audio RoPE time at target_cursor + " + std::to_string(k));

  const std::size_t ctx_rows = std::size_t(k_ctx_audio) * model::audio_streams;
  require(r.cond_audio.size() == (ctx_rows + std::size_t(k_ref_audio) * model::audio_streams) * model::audio_in,
          "cond_audio holds the context rows then the reference rows");
  require(r.cond_audio.front() == 0.75f && r.cond_audio[ctx_rows * model::audio_in] == -0.5f,
          "cond_audio rows: context first, then the standalone reference");

  const layout::Layout coarse = model::coarse::resize_layout(r.layout, 2, 2);
  bool kept = coarse.segments.size() == r.layout.segments.size();
  for (std::size_t i = 0; kept && i < coarse.segments.size(); ++i) kept = coarse.segments[i].kind == r.layout.segments[i].kind;
  const auto rows_of = [](const layout::Segment& s) { return s.end - s.begin; };
  require(kept && rows_of(coarse.segments[0]) == rows_of(r.layout.segments[0]) &&
              rows_of(coarse.segments[2]) == rows_of(r.layout.segments[2]) &&
              coarse.segments[1].h == 1 && coarse.segments[1].w == 1 && coarse.segments[6].kind == Kind::video,
          "Spectral resize shrinks the target-grid cond with the video and leaves cond_audio untouched");

  engine::PackSettings drop = settings;
  drop.keyframe_until = 0.5f;
  const model::Request rk = engine::pack(e, in, drop);
  require(rk.cond_audio_no_kf_rows == int(ctx_rows) && rk.cond_video_no_kf_rows == k_ctx_t * 4,
          "keyframe-until drops the context rows from both streams");
}


void test_x0_options() {
  const model::Options defaults = parse({});
  require(defaults.save_x0_tail.empty() && defaults.context_x0.empty() && defaults.pih3_split_b46_lora.empty(),
          "x0 context and split-b46 options default to off");
  const model::Options on = parse({"save-x0-tail=/tmp/x0.safetensors", "context-x0=/tmp/prev.safetensors",
                                   "pih3-split-b46-lora=kijai_1_5.safetensors", "context-video-frames=39"});
  require(on.save_x0_tail == "/tmp/x0.safetensors" && on.context_x0 == "/tmp/prev.safetensors" &&
              on.pih3_split_b46_lora == "kijai_1_5.safetensors" && on.context_video_frames == 39 &&
              on.context_video.empty(),
          "save-x0-tail, context-x0, pih3-split-b46-lora and context-video-frames parse");
  const model::Options off = parse({"save-x0-tail=off", "context-x0=none", "pih3-split-b46-lora=off"}, on);
  require(off.save_x0_tail.empty() && off.context_x0.empty() && off.pih3_split_b46_lora.empty(), "off clears the new paths");
  require(defaults.tone_anchor.empty(), "tone-anchor defaults to off");
  const model::Options anchored = parse({"tone-anchor=/tmp/tone.txt"});
  require(anchored.tone_anchor == "/tmp/tone.txt", "tone-anchor parses");
  require(parse({"tone-anchor=off"}, anchored).tone_anchor.empty(), "tone-anchor=off clears the path");
  require(!check::error_of([&] { parse({"tone-anchor="}); }).empty(), "an empty tone-anchor path is rejected");
  require(defaults.dump_video_h.empty(), "dump-video-h defaults to off");
  const model::Options dumped = parse({"dump-video-h=/tmp/vh.safetensors"});
  require(dumped.dump_video_h == "/tmp/vh.safetensors", "dump-video-h parses");
  require(parse({"dump-video-h=off"}, dumped).dump_video_h.empty(), "dump-video-h=off clears the path");
  require(!check::error_of([&] { parse({"dump-video-h="}); }).empty(), "an empty dump-video-h path is rejected");
  require(defaults.dump_teacher.empty(), "dump-teacher defaults to off");
  const model::Options teacher = parse({"dump-teacher=/tmp/td.safetensors"});
  require(teacher.dump_teacher == "/tmp/td.safetensors", "dump-teacher parses");
  require(parse({"dump-teacher=off"}, teacher).dump_teacher.empty(), "dump-teacher=off clears the path");
  require(!check::error_of([&] { parse({"context-video-frames=10"}); }).empty(), "context-video-frames must be 17k + 5");
  require(!check::error_of([&] { parse({"save-x0-tail="}); }).empty(), "an empty save-x0-tail path is rejected");
  require(parse({"reset=on"}, on).context_x0.empty() && parse({"reset=on"}, on).pih3_split_b46_lora.empty(),
          "reset=on clears the x0 options");
}

void test_x0_tail_file() {
  constexpr int c = 3, t = 5, h = 2, w = 4;
  std::vector<float> data(std::size_t(c) * t * h * w);
  for (std::size_t i = 0; i < data.size(); ++i) data[i] = float(i);
  const std::vector<float> tail = engine::latent_tail(data, c, t, h, w, 2);
  require(tail.size() == std::size_t(c) * 2 * h * w, "latent_tail keeps C * take * H * W floats");
  bool exact = true;
  for (int ch = 0; ch < c; ++ch)
    for (int f = 0; f < 2; ++f)
      for (int p = 0; p < h * w; ++p)
        exact = exact && tail[(std::size_t(ch) * 2 + f) * h * w + p] == data[(std::size_t(ch) * t + (t - 2 + f)) * h * w + p];
  require(exact, "latent_tail is the last frames of every channel in [C, T, H, W] order");
  require(engine::latent_tail(data, c, t, h, w, t) == data, "taking every frame is the identity");
  require(!check::error_of([&] { engine::latent_tail(data, c, t, h, w, t + 1); }).empty(), "taking more frames than saved fails");

  const std::filesystem::path dir = std::filesystem::temp_directory_path() / "tela_x0_tail_test";
  std::filesystem::create_directories(dir);
  const std::filesystem::path file = dir / "x0.safetensors";
  engine::write_x0_tail(file, data, c, t, h, w);
  require(!std::filesystem::exists(file.string() + ".tmp"), "write_x0_tail leaves no .tmp file");
  const engine::Latent back = engine::read_x0_tail(file);
  require(back.c == c && back.t == t && back.h == h && back.w == w && back.data == data, "x0 tail round-trips exactly");
  require(!check::error_of([&] { engine::read_latent(file); }).empty(), "x0 files carry 'x0_video', not 'video'");
  std::filesystem::remove_all(dir);

  constexpr int saved_t = 17;
  std::vector<float> big(std::size_t(model::latent_channels) * saved_t * 2 * 2);
  for (std::size_t i = 0; i < big.size(); ++i) big[i] = float(i);
  const int need = engine::latent_frames(22);
  const std::vector<float> ctx = engine::latent_tail(big, model::latent_channels, saved_t, 2, 2, need);
  require(need == 7 && ctx.size() == std::size_t(model::latent_channels) * 7 * 4 &&
              ctx[0] == big[std::size_t(saved_t - 7) * 4],
          "17 saved latent frames slice to the last 7 for 22 context frames");
}

void test_x0_geometry() {
  tela_inputs in{};
  in.prompt = "x0 geometry";
  in.width = k_side, in.height = k_side, in.frames = k_frames;
  engine::PackSettings settings;
  settings.audio_mode = engine::AudioMode::none;

  engine::KeyframeInputs x0;
  x0.context_video.frames = 22, x0.context_video.width = k_side, x0.context_video.height = k_side;
  x0.context_video_latent.assign(std::size_t(model::latent_channels) * 7 * k_lat * k_lat, 0.5f);
  const engine::Geometry g = engine::geometry(in, settings, &x0);
  require(g.context_from_latent && g.context_video_t == 7 && g.context_video_frames == 22 && g.has_keyframes(),
          "context_x0 alone gives a 7-step context grid without pixels");

  std::vector<std::uint8_t> rgb(std::size_t(22) * k_side * k_side * 3, 0);
  engine::KeyframeInputs both = x0;
  both.context_video.rgb = rgb.data();
  const engine::Geometry gb = engine::geometry(in, settings, &both);
  require(gb.context_from_latent && gb.context_video_t == g.context_video_t, "context_x0 plus a clip keeps the same grid");

  engine::KeyframeInputs clip;
  clip.context_video = {rgb.data(), 22, k_side, k_side, 24.f, 0.0, nullptr, 0, 0, 0, 0};
  require(!engine::geometry(in, settings, &clip).context_from_latent, "a plain context clip still encodes through the VAE");

  engine::KeyframeInputs bare;
  bare.context_video.frames = 22, bare.context_video.width = k_side, bare.context_video.height = k_side;
  require(!check::error_of([&] { engine::geometry(in, settings, &bare); }).empty(),
          "a context with neither pixels nor an x0 latent is rejected");
}

void test_split_b46_gate() {
  model::Weights w;
  require(!model::split_b46_active(w, true, 0, 4), "split_b46_active needs the loaded weights");
  w.split_b46.enabled = true;
  require(model::split_b46_active(w, true, 0, 4) && model::split_b46_active(w, true, 1, 4) &&
              model::split_b46_active(w, true, 2, 4) && !model::split_b46_active(w, true, 3, 4),
          "split_b46_active covers steps 1-3 of 4 and not the final step");
  require(!model::split_b46_active(w, false, 0, 4), "split_b46_active needs the request flag");
  require(!model::split_b46_active(w, true, 0, 1) && !model::split_b46_active(w, true, 0, 0),
          "split_b46_active is never on for a single-step render");
  require(model::split_b46_active(w, true, 0, 2) && !model::split_b46_active(w, true, 1, 2), "two steps: only step 1 splits");
  for (int block = 0; block < model::block_count; ++block)
    require(model::SplitB46Weights::covers(block) == (block >= 46 && block <= 49),
            "SplitB46Weights covers blocks 46..49 only");
}

}

int main() {
  return check::run("motion_context", [] {
    test_split_path_frames();
    test_context_options();
    test_pack_layout();
    test_x0_options();
    test_x0_tail_file();
    test_x0_geometry();
    test_split_b46_gate();
  });
}
