#include "test_gpu_utils.h"

#include "models/recavsr/finish/compat.h"
#include "models/recavsr/finish/finish.h"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace tela;
using recavsr::finish::path_from_utf8;
using recavsr::finish::utf8_from_path;

std::string run_capture(const std::string& command) {
  const std::string shell = os::k_is_windows ? "\"" + command + "\"" : command;
  std::FILE* pipe = os::popen_cmd(shell.c_str(), "rb");
  check::require(pipe != nullptr, "cannot run " + command);
  std::string out;
  char buf[256];
  while (std::size_t n = std::fread(buf, 1, sizeof buf, pipe)) out.append(buf, n);
  os::pclose_cmd(pipe);
  return out;
}

fs::path env_path(const char* name) {
  const std::string value = os::env_var(name);
  return value.empty() ? fs::path() : path_from_utf8(value);
}

}  // namespace

int main() {
  return test_gpu::run("recavsr_finish", [] {
    const fs::path input = env_path("TELA_RTX_FINISH_INPUT");
    const fs::path output = env_path("TELA_RTX_FINISH_OUTPUT");
    if (input.empty() || output.empty() || !fs::exists(input)) throw check::Skip{"set TELA_RTX_FINISH_INPUT (an SDR mp4) and TELA_RTX_FINISH_OUTPUT"};
    const fs::path ffmpeg = env_path("TELA_FFMPEG").empty() ? fs::path("ffmpeg") : env_path("TELA_FFMPEG");
    const fs::path ffprobe = ffmpeg.has_parent_path() ? ffmpeg.parent_path() / (os::k_is_windows ? "ffprobe.exe" : "ffprobe") : fs::path("ffprobe");
    int width = 0, height = 0, fps_num = 0, fps_den = 1;
    const std::string info = run_capture("\"" + utf8_from_path(ffprobe) + "\" -v error -select_streams v:0 -show_entries stream=width,height,r_frame_rate -of csv=p=0 \"" +
                                         utf8_from_path(input) + "\"");
    check::require(std::sscanf(info.c_str(), "%d,%d,%d/%d", &width, &height, &fps_num, &fps_den) == 4, "ffprobe gave: " + info);
    struct {
      int width, height;
      double fps;
    } probe{width, height, double(fps_num) / fps_den};

    recavsr::finish::FinishConfig cfg;
    cfg.source_fps = int(probe.fps + 0.5);
    cfg.workdir = env_path("TELA_RTX_FINISH_WORKDIR");
    if (cfg.workdir.empty()) cfg.workdir = output.parent_path() / "finish_work";
    cfg.ffmpeg = ffmpeg;
    if (const std::string v = os::env_var("TELA_RTX_FINISH_FPS_MULT"); !v.empty()) cfg.fps_multiplier = std::stoi(v);
    if (const std::string v = os::env_var("TELA_RTX_FINISH_HDR_SINGLE"); !v.empty()) cfg.hdr_single_run = v != "0";
    if (const std::string v = os::env_var("TELA_RTX_FINISH_HDR"); !v.empty()) cfg.hdr = v != "0";
    if (const std::string lanes = os::env_var("TELA_RTX_FINISH_LANES"); !lanes.empty()) cfg.encode_lanes = std::stoi(lanes);

    const std::size_t frame_bytes = std::size_t(probe.width) * std::size_t(probe.height) * 3;
    const std::string command = "\"" + utf8_from_path(cfg.ffmpeg) + "\" -v error -nostdin -i \"" + utf8_from_path(input) +
                                "\" -an -vf scale=in_color_matrix=bt709:in_range=tv:out_range=pc:flags=bilinear+accurate_rnd+full_chroma_int -f rawvideo -pix_fmt rgb24 -";
    const std::string shell_command = os::k_is_windows ? "\"" + command + "\"" : command;
    std::FILE* pipe = os::popen_cmd(shell_command.c_str(), "rb");
    check::require(pipe != nullptr, "cannot start ffmpeg");
    std::vector<std::vector<std::uint8_t>> decoded;
    for (;;) {
      std::vector<std::uint8_t> frame(frame_bytes);
      if (std::fread(frame.data(), 1, frame_bytes, pipe) != frame_bytes) break;
      decoded.push_back(std::move(frame));
      if (!os::env_var("TELA_RTX_FINISH_MAXFRAMES").empty() && int(decoded.size()) >= std::stoi(os::env_var("TELA_RTX_FINISH_MAXFRAMES"))) break;
    }
    os::pclose_cmd(pipe);
    const int frames = int(decoded.size());
    void* device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, frame_bytes));
    const auto seconds = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
    const auto t_open = std::chrono::steady_clock::now();
    recavsr::finish::Finish finish(cfg);
    const auto t0 = std::chrono::steady_clock::now();
    for (const auto& frame : decoded) {
      CUDA_CHECK(cudaMemcpy(device, frame.data(), frame_bytes, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaDeviceSynchronize());
      finish.push({.device = device, .layout = recavsr::finish::PixelLayout::rgb_u8_packed, .width = probe.width, .height = probe.height});
    }
    check::require(frames > 1, "ffmpeg produced no frames");
    const auto t_close = std::chrono::steady_clock::now();
    const recavsr::finish::FinishStats stats = finish.close(output, input);
    const auto t_end = std::chrono::steady_clock::now();
    cudaFree(device);
    std::printf("recavsr_finish: %d frames in, %d frames out, open %.2f s, push %.2f s, close+mux %.2f s, total %.2f s (decode excluded)\n", stats.frames_in,
                stats.frames_out, seconds(t_open, t0), seconds(t0, t_close), seconds(t_close, t_end), seconds(t_open, t_end));
    std::fflush(stdout);
    check::require(stats.frames_out == (cfg.fps_multiplier == 2 ? 2 * stats.frames_in - 1 : stats.frames_in), "unexpected output frame count");
    check::require(fs::file_size(output) > 0, "no output written");
  });
}
