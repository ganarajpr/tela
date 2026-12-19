#include "cli.h"
#include "vsr.h"

#include "core/arena.h"
#include "core/check.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/safetensors.h"
#include "models/recavsr/config.h"
#include "models/recavsr/decoder.h"
#ifdef TELA_RTX_FINISH
#include "models/recavsr/finish/finish.h"
#endif
#include "models/recavsr/kernels/stem.h"
#include "models/recavsr/upscale.h"

#include <nlohmann/json.hpp>

#include <chrono>
#include <cstdio>
#include <format>
#include <fstream>
#include <future>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace tela::cli::vsr {
namespace {

namespace fs = std::filesystem;
using bf16 = __nv_bfloat16;

// The finish stage fits (centre crop) to UHD, as the ComfyUI RTX node does: 3840x2208 -> 3840x2160.
constexpr int k_uhd_w = 3840, k_uhd_h = 2160;

struct VsrCli {
  fs::path input, output, models;
  int scale = 3;
  std::uint64_t seed = 42;
  linear::Format format = linear::Format::int8;
  bool fps48 = false, hdr = false;
  int frames = 0;
  int crf = 16;
};

VsrCli parse_args(const std::vector<std::string>& args) {
  VsrCli cli;
  for (FlagCursor cur{args, 0, true}; !cur.done();) {
    auto [key, eq] = cur.next();
    const std::string k = ascii_lower(key);
    if (k == "in" || k == "input") cli.input = cur.need(key, eq);
    else if (k == "output") cli.output = cur.need(key, eq);
    else if (k == "models") cli.models = cur.need(key, eq);
    else if (k == "scale") cli.scale = parse_flag_int<int>(key, cur.need(key, eq));
    else if (k == "seed") cli.seed = parse_flag_int<std::uint64_t>(key, cur.need(key, eq));
    else if (k == "frames") cli.frames = parse_flag_int<int>(key, cur.need(key, eq));
    else if (k == "crf") cli.crf = parse_flag_int<int>(key, cur.need(key, eq));
    else if (k == "fps48") cli.fps48 = parse::toggle(key, cur.opt(eq));
    else if (k == "hdr") cli.hdr = parse::toggle(key, cur.opt(eq));
    else if (k == "quant") {
      const std::string v = ascii_lower(cur.need(key, eq));
      if (v == "int8") cli.format = linear::Format::int8;
      else if (v == "bf16") cli.format = linear::Format::bf16;
      else usage("--quant for vsr is int8 or bf16");
    } else usage("unknown vsr flag --" + key);
  }
  if (cli.input.empty() || cli.output.empty()) usage("tela vsr needs --in <video> and -o <out.mp4>");
  if (cli.scale < 1 || cli.scale > 4) usage("--scale must be 1..4");
  return cli;
}

fs::path find_models(const fs::path& given) {
  for (const parse::ModelRoot& root : parse::model_search_roots(given))
    if (fs::exists(root.dir / "recavsr" / "transformer.safetensors")) return root.dir;
  throw std::runtime_error("vsr: no recavsr/transformer.safetensors under any model root (pass --models <dir>)");
}

recavsr::flash::Normalization read_normalization(const fs::path& file) {
  std::ifstream in(file);
  if (!in) throw std::runtime_error("vsr: cannot read " + file.string());
  const nlohmann::json j = nlohmann::json::parse(in);
  recavsr::flash::Normalization n;
  const auto& mean = j.at("latents_mean");
  const auto& std = j.at("latents_std");
  if (mean.size() != n.mean.size() || std.size() != n.std.size())
    throw std::runtime_error("vsr: vae_config.json latents_mean/std are not 48 values");
  for (std::size_t i = 0; i < n.mean.size(); ++i) n.mean[i] = mean[i].get<float>(), n.std[i] = std[i].get<float>();
  return n;
}

// Layout: SDR sink, packed rgb24 [frames, out_h, out_w, 3] piped to ffmpeg (x264, BT.709 tags); the source's audio
// is stream-copied when it has any.
class SdrSink {
 public:
  SdrSink(const VsrCli& cli, const recavsr::Geometry& g)
      : process_({"ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                  std::to_string(g.out_w) + "x" + std::to_string(g.out_h), "-r", std::format("{:.6g}", g.fps), "-i",
                  "-", "-i", cli.input.string(), "-map", "0:v", "-map", "1:a?", "-c:a", "copy", "-c:v", "libx264",
                  "-preset", "fast", "-crf", std::to_string(cli.crf), "-pix_fmt", "yuv420p", "-colorspace", "bt709",
                  "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart",
                  cli.output.string()},
                 true, false) {}
  void write(const void* data, std::size_t bytes) { process_.write_all(data, bytes); }
  void close() {
    const int rc = process_.finish();
    if (rc != 0) throw std::runtime_error("vsr: ffmpeg failed (status " + std::to_string(rc) + ")");
  }

 private:
  os::Process process_;
};

}

int run(const std::vector<std::string>& args) {
  const VsrCli cli = parse_args(args);
  const fs::path models = find_models(cli.models);
  const auto started = std::chrono::steady_clock::now();
  const Safetensors decoder_file(models / "recavsr" / "flashdecoder.safetensors");

  std::optional<recavsr::flash::Weights> decoder_weights;
  std::optional<recavsr::flash::Decoder> decoder;
  std::optional<SdrSink> sdr;
#ifdef TELA_RTX_FINISH
  std::unique_ptr<::recavsr::finish::Finish> finish;
#else
  std::unique_ptr<int> finish;
#endif
  recavsr::Geometry geometry;
  Arena rgb_dev;
  std::vector<std::byte*> host(2, nullptr);
  std::size_t host_bytes = 0;
  std::future<void> pending;
  int written = 0;
  using clock = std::chrono::steady_clock;
  const auto since = [](clock::time_point t) { return std::chrono::duration<double>(clock::now() - t).count(); };
  clock::time_point loaded, first_done;
  std::size_t peak_used = 0;  // device-wide, sampled after each block
  const auto sample_vram = [&] {
    std::size_t free = 0, total = 0;
    CUDA_CHECK(cudaMemGetInfo(&free, &total));
    peak_used = std::max(peak_used, total - free);
  };

  const auto ready = [&](const recavsr::Geometry& g, cudaStream_t stream) {
    geometry = g;
    decoder_weights.emplace(recavsr::flash::Weights::load(
        decoder_file, read_normalization(models / "recavsr" / "vae_config.json"), stream));
    decoder.emplace(*decoder_weights, g.height / recavsr::vae_stride, g.width / recavsr::vae_stride,
                    recavsr::prefix_latents, stream);
    const std::size_t frame_bytes = std::size_t(g.out_h) * g.out_w * 3;
    host_bytes = frame_bytes * recavsr::prefix_rgb;
    if (cli.fps48 || cli.hdr) {
#ifndef TELA_RTX_FINISH
      throw std::runtime_error("vsr: --fps48/--hdr need the RTX finish stage (a Windows build with TELA_RTX_FINISH)");
#else
      ::recavsr::finish::FinishConfig config;
      config.crop_align = ::recavsr::finish::CropAlign::center;  // as the ComfyUI RTX node: 3840x2208 -> rows 24..2183
      config.out_width = std::min(g.out_w, k_uhd_w), config.out_height = std::min(g.out_h, k_uhd_h);
      config.source_fps = int(std::lround(g.fps));
      config.fps_multiplier = cli.fps48 ? 2 : 1;
      config.hdr = cli.hdr;
      config.workdir = fs::path(cli.output).replace_extension(".work");
      finish = std::make_unique<::recavsr::finish::Finish>(config);
#endif
    } else {
      sdr.emplace(cli, g);
      for (auto& h : host) h = static_cast<std::byte*>(os::alloc_host(host_bytes));
      rgb_dev.resize(host_bytes);
    }
    sample_vram();
    loaded = clock::now();
    std::fprintf(stderr, "[tela] vsr %s %dx%d -> %dx%d, %d frames at %.3g fps\n", cli.input.string().c_str(),
                 g.out_w / cli.scale, g.out_h / cli.scale, g.out_w, g.out_h, g.frames, g.fps);
  };

  const auto on_block = [&](const recavsr::Chunk& chunk, cudaStream_t stream) {
    const recavsr::flash::Frames frames = decoder->decode({.latents = chunk.latents,
                                                           .type = recavsr::flash::kernels::Latent::f32,
                                                           .frames = chunk.latent_frames,
                                                           .lq = chunk.lq,
                                                           .lq_frames = chunk.first_frame == 0
                                                                            ? 4 * chunk.latent_frames - 3
                                                                            : 4 * chunk.latent_frames});
    const int take = std::min(frames.count, chunk.valid);
#ifdef TELA_RTX_FINISH
    if (finish) {
      const std::size_t frame = std::size_t(frames.height) * frames.width * 3;
      for (int i = 0; i < take; ++i)
        finish->push({.device = frames.data + i * frame,
                      .layout = ::recavsr::finish::PixelLayout::rgb_bf16_nhwc_signed,
                      .width = frames.width,
                      .height = frames.height,
                      .stream = stream});
    } else
#endif
    {
      auto* dev = reinterpret_cast<unsigned char*>(rgb_dev.at(0));
      recavsr::kernels::to_rgb8(frames.data, take, frames.height, frames.width, geometry.out_h, geometry.out_w, dev,
                                stream);
      const std::size_t bytes = std::size_t(take) * geometry.out_h * geometry.out_w * 3;
      std::byte* buf = host[std::size_t(written & 1)];
      if (pending.valid()) pending.get();  // the other buffer's write must finish before its reuse two blocks on
      CUDA_CHECK(cudaMemcpyAsync(buf, dev, bytes, cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      pending = std::async(std::launch::async, [&sink = *sdr, buf, bytes] { sink.write(buf, bytes); });
    }
    written += 1;
    sample_vram();
    if (written == 1) first_done = clock::now();
    std::fprintf(stderr, "[tela] vsr frames %d/%d\n", chunk.first_frame + take, geometry.frames);
  };

  recavsr::upscale({.input = cli.input, .models = models, .scale = cli.scale, .seed = cli.seed, .format = cli.format,
                    .max_frames = cli.frames},
                   ready, on_block);
  const auto blocks_done = clock::now();
  if (pending.valid()) pending.get();
  if (sdr) sdr->close();
#ifdef TELA_RTX_FINISH
  if (finish) {
    finish->close(cli.output, cli.input);
    std::error_code ec;
    fs::remove_all(fs::path(cli.output).replace_extension(".work"), ec);
  }
#endif
  for (auto* h : host)
    if (h) os::free_host(h, host_bytes);
  const double seconds = since(started);
  const auto span = [](clock::time_point a, clock::time_point b) { return std::chrono::duration<double>(b - a).count(); };
  std::fprintf(stderr,
               "[tela] vsr stages load_s=%.2f first_block_s=%.2f body_blocks_s=%.2f (%d blocks, %.0f ms each) "
               "drain_s=%.2f peak_vram_gb=%.2f\n",
               span(started, loaded), span(loaded, first_done), span(first_done, blocks_done), written - 1,
               written > 1 ? 1000.0 * span(first_done, blocks_done) / (written - 1) : 0.0, since(blocks_done),
               double(peak_used) / (1u << 30));
  std::fprintf(stderr, "[tela] saved %s (%d frames, %.1f s)\n", cli.output.string().c_str(), geometry.frames, seconds);
  return 0;
}

}
