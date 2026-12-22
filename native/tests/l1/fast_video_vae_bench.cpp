// Video VAE decode benchmark on a saved latent, for any checkpoint vae::Decoder loads.
//
//   test_fast_video_vae_bench <vae.safetensors> <latent.lat.safetensors>
//       [--prec int8|fp16] [--warmup 1] [--iters 3] [--out-u8 <raw rgb24 path>]
//
// Exits 77 (skipped) when run without arguments.

#include "check.h"
#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/safetensors.h"
#include "models/h3/video_vae.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using namespace tela;
using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

constexpr double k_mib = 1024.0 * 1024.0;

std::size_t gpu_free_bytes() {
  std::size_t free_bytes = 0, total = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total));
  return free_bytes;
}

// Lowest free GPU memory seen while alive, so allocations freed inside decode() still count.
class FreeSampler {
 public:
  FreeSampler() : min_free_(gpu_free_bytes()), thread_([this] { run(); }) {}
  ~FreeSampler() { stop(); }
  std::size_t stop() {
    done_ = true;
    if (thread_.joinable()) thread_.join();
    return min_free_;
  }

 private:
  void run() {
    while (!done_) {
      min_free_ = std::min(min_free_.load(), gpu_free_bytes());
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
  }
  std::atomic<bool> done_{false};
  std::atomic<std::size_t> min_free_;
  std::thread thread_;
};

struct Event {
  cudaEvent_t e = nullptr;
  Event() { CUDA_CHECK(cudaEventCreate(&e)); }
  ~Event() { cudaEventDestroy(e); }
  Event(const Event&) = delete;
  Event& operator=(const Event&) = delete;
};

int run(int argc, char** argv) {
  const std::filesystem::path vae_path = argv[1], lat_path = argv[2];
  auto precision = vae::DecodePrecision::int8;
  int warmup = 1, iters = 3;
  std::filesystem::path out_u8;
  for (int i = 3; i + 1 < argc; i += 2) {
    const std::string_view key = argv[i], value = argv[i + 1];
    if (key == "--prec") precision = value == "fp16" ? vae::DecodePrecision::fp16 : vae::DecodePrecision::int8;
    else if (key == "--warmup") warmup = std::atoi(argv[i + 1]);
    else if (key == "--iters") iters = std::max(1, std::atoi(argv[i + 1]));
    else if (key == "--out-u8") out_u8 = argv[i + 1];
    else check::require(false, "unknown option " + std::string(key));
  }

  std::vector<float> latent;
  int t = 0, h = 0, w = 0;
  {
    const Safetensors st(lat_path);
    const auto& info = st.at("video");
    const auto& s = info.shape;
    const std::size_t d = s.size();
    check::require((d == 4 || (d == 5 && s[0] == 1)) && s[d - 4] == 24, "video must be [24,T,H,W] or [1,24,T,H,W]");
    t = int(s[d - 3]);
    h = int(s[d - 2]);
    w = int(s[d - 1]);
    latent.resize(std::size_t(24) * t * h * w);
    read_into(st, "video", latent.data(), latent.size());
  }

  int device = 0;
  CUDA_CHECK(cudaGetDevice(&device));
  cudaStream_t stream = nullptr;
  CUDA_CHECK(cudaStreamCreate(&stream));
  const std::size_t free_before = gpu_free_bytes();

  const auto load_start = Clock::now();
  const auto dec = vae::Decoder::load(vae_path, precision);
  const double load_ms = ms_since(load_start);
  const std::size_t need = dec->scratch_bytes(t, h, w);
  Arena arena;
  arena.resize(need);

  FreeSampler sampler;
  std::vector<std::uint8_t> rgb;
  for (int i = 0; i < warmup; ++i) rgb = dec->decode(latent.data(), t, h, w, arena.at(0), need, stream);

  Event start, stop;
  std::vector<double> gpu_ms, wall_ms;
  for (int i = 0; i < iters; ++i) {
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto wall_start = Clock::now();
    CUDA_CHECK(cudaEventRecord(start.e, stream));
    rgb = dec->decode(latent.data(), t, h, w, arena.at(0), need, stream);
    CUDA_CHECK(cudaEventRecord(stop.e, stream));
    CUDA_CHECK(cudaEventSynchronize(stop.e));
    wall_ms.push_back(ms_since(wall_start));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start.e, stop.e));
    gpu_ms.push_back(ms);
  }
  const std::size_t min_free = sampler.stop();

  const int frames = vae::Decoder::output_frames(t);
  check::require(rgb.size() == std::size_t(frames) * h * 16 * w * 16 * 3, "unexpected decode output size");
  std::sort(gpu_ms.begin(), gpu_ms.end());
  std::sort(wall_ms.begin(), wall_ms.end());
  double mean = 0;
  for (double v : gpu_ms) mean += v / double(gpu_ms.size());
  const double median = gpu_ms[gpu_ms.size() / 2];

  std::printf(
      "BENCH vae=%s latent=%s t=%d h=%d w=%d frames=%d load_ms=%.1f scratch_mib=%.0f gpu_used_mib=%.0f "
      "decode_ms_min=%.1f decode_ms_median=%.1f decode_ms_mean=%.1f wall_ms_median=%.1f fps=%.1f\n",
      vae_path.filename().string().c_str(), lat_path.filename().string().c_str(), t, h, w, frames, load_ms,
      double(need) / k_mib, double(free_before - std::min(min_free, free_before)) / k_mib, gpu_ms.front(), median,
      mean, wall_ms[wall_ms.size() / 2], 1000.0 * frames / median);

  if (!out_u8.empty()) {
    std::ofstream f(out_u8, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(rgb.data()), std::streamsize(rgb.size()));
    check::require(bool(f), "cannot write " + out_u8.string());
  }
  dec->release_gpu();
  arena.release();
  CUDA_CHECK(cudaStreamDestroy(stream));
  return 0;
}

}

int main(int argc, char** argv) {
  if (argc < 3) {
    std::puts("usage: test_fast_video_vae_bench <vae> <latent> [--prec int8|fp16] [--warmup n] [--iters n] [--out-u8 path]");
    return 77;
  }
  try {
    return run(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "fast_video_vae_bench: %s\n", e.what());
    return 1;
  }
}
