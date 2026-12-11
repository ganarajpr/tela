#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "test_gpu_utils.h"
#include "core/check.h"
#include "models/h3/kernels/spectral_kernels.h"
#include "models/h3/spectral_trace.h"

namespace {

using check::require;
using test_gpu::DeviceBuf;
namespace spectral = tela::model::spectral;
namespace kernels = tela::model::spectral::kernels;

constexpr double k_abs_tol = 1e-4;
constexpr double k_rel_tol = 1e-4;
constexpr int k_slices = 4;
constexpr int k_full_h = 68;
constexpr int k_full_w = 120;
constexpr int k_max_rings = 128;
constexpr float k_t_transition = 0.6f;
constexpr double k_x0_mix = 0.7;
constexpr double k_noise_mix = 0.3;
constexpr std::uint64_t k_seed = 0x5eed5eedull;

struct Shape {
  int h;
  int w;
};

struct Hop {
  Shape from;
  Shape to;
};

constexpr Hop k_hops[] = {{{30, 54}, {46, 80}}, {{46, 80}, {68, 120}}};

std::vector<float> gaussian(std::mt19937_64& rng, std::size_t count) {
  std::normal_distribution<float> normal(0.f, 1.f);
  std::vector<float> values(count);
  for (float& value : values) value = normal(rng);
  return values;
}

double worst_excess(const std::vector<double>& got, const std::vector<double>& want) {
  double worst = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i)
    worst = std::max(worst, std::abs(got[i] - want[i]) - k_rel_tol * std::abs(want[i]));
  return worst;
}

std::vector<double> widen(const std::vector<float>& values) { return std::vector<double>(values.begin(), values.end()); }

void expect_close(const char* name, const std::vector<double>& got, const std::vector<double>& want) {
  require(got.size() == want.size(), std::string(name) + ": size differs");
  const double excess = worst_excess(got, want);
  std::printf("%-24s worst excess over %.0e + %.0e*|ref|: %.3e%s\n", name, k_abs_tol, k_rel_tol, excess,
              excess <= k_abs_tol ? "" : "  FAIL");
  require(excess <= k_abs_tol, std::string(name) + ": GPU differs from the CPU reference");
}

void test_init_coarse(std::mt19937_64& rng, const Shape& coarse) {
  const std::size_t full_count = std::size_t(k_slices) * k_full_h * k_full_w;
  const std::size_t coarse_count = std::size_t(k_slices) * coarse.h * coarse.w;
  const auto noise = gaussian(rng, full_count);
  std::vector<float> want_eps(full_count), want_coarse(coarse_count);
  spectral::init_coarse_cpu(noise.data(), want_eps.data(), want_coarse.data(), k_slices, k_full_h, k_full_w,
                            coarse.h, coarse.w);
  const DeviceBuf<float> d_noise(noise);
  DeviceBuf<float> d_eps(full_count), d_coarse(coarse_count);
  DeviceBuf<std::uint8_t> scratch(kernels::scratch_bytes(k_slices, k_full_h, k_full_w));
  kernels::init_coarse(d_noise.ptr, d_eps.ptr, d_coarse.ptr, scratch.ptr, k_slices, k_full_h, k_full_w, coarse.h,
                       coarse.w, nullptr);
  const std::string tag = std::to_string(coarse.h) + "x" + std::to_string(coarse.w);
  expect_close(("init eps_dct " + tag).c_str(), widen(d_eps.download()), widen(want_eps));
  expect_close(("init coarse " + tag).c_str(), widen(d_coarse.download()), widen(want_coarse));
}

void test_expand(std::mt19937_64& rng, const Hop& hop) {
  const std::size_t full_count = std::size_t(k_slices) * k_full_h * k_full_w;
  const std::size_t cur_count = std::size_t(k_slices) * hop.from.h * hop.from.w;
  const std::size_t next_count = std::size_t(k_slices) * hop.to.h * hop.to.w;
  const auto x_cur = gaussian(rng, cur_count), eps = gaussian(rng, full_count);
  std::vector<float> want(next_count);
  spectral::expand_and_align_cpu(x_cur.data(), eps.data(), want.data(), k_slices, k_full_h, k_full_w, hop.from.h,
                                 hop.from.w, hop.to.h, hop.to.w, k_t_transition);
  const double ratio = spectral::effective_ratio(hop.from.h, hop.from.w, hop.to.h, hop.to.w);
  const float scale_kappa = float(spectral::kappa(k_t_transition, ratio));
  const DeviceBuf<float> d_cur(x_cur), d_eps(eps);
  DeviceBuf<float> d_next(next_count);
  DeviceBuf<std::uint8_t> scratch(kernels::scratch_bytes(k_slices, k_full_h, k_full_w));
  kernels::expand_and_align(d_cur.ptr, d_eps.ptr, d_next.ptr, scratch.ptr, k_slices, k_full_h, k_full_w, hop.from.h,
                            hop.from.w, hop.to.h, hop.to.w, k_t_transition, scale_kappa, nullptr);
  const std::string tag = std::to_string(hop.from.h) + "x" + std::to_string(hop.from.w) + "->" +
                          std::to_string(hop.to.h) + "x" + std::to_string(hop.to.w);
  expect_close(("expand " + tag).c_str(), widen(d_next.download()), widen(want));
}

void test_ring_stats(std::mt19937_64& rng, const Shape& shape) {
  const std::size_t count = std::size_t(k_slices) * shape.h * shape.w;
  const auto x0 = gaussian(rng, count), noise = gaussian(rng, count);
  std::vector<float> x_t(count);
  for (std::size_t i = 0; i < count; ++i) x_t[i] = float(k_x0_mix * x0[i] + k_noise_mix * noise[i]);
  const spectral::RingStats want = spectral::ring_stats_cpu(x_t.data(), x0.data(), k_slices, shape.h, shape.w);
  const int rings = int(want.counts.size());
  require(rings <= k_max_rings, "ring_stats: CPU rings exceed the test ring budget");
  const DeviceBuf<float> d_t(x_t), d_x0(x0);
  DeviceBuf<double> d_cross(k_max_rings), d_pow(k_max_rings);
  DeviceBuf<int> d_counts(k_max_rings);
  DeviceBuf<std::uint8_t> scratch(kernels::scratch_bytes(k_slices, k_full_h, k_full_w));
  kernels::ring_stats(d_t.ptr, d_x0.ptr, d_cross.ptr, d_pow.ptr, d_counts.ptr, k_max_rings, scratch.ptr, k_slices,
                      shape.h, shape.w, nullptr);
  const auto cross = d_cross.download(), power = d_pow.download();
  const auto counts = d_counts.download();
  std::vector<double> got_cross(rings, 0.0), got_power(rings, 0.0);
  for (int r = 0; r < rings; ++r) {
    require(counts[r] == want.counts[r], "ring_stats: ring pixel count differs from the CPU reference");
    if (counts[r] == 0) continue;
    const double samples = double(counts[r]) * k_slices;
    got_cross[r] = cross[r] / samples;
    got_power[r] = power[r] / samples;
  }
  for (int r = rings; r < k_max_rings; ++r) require(counts[r] == 0, "ring_stats: pixels counted past the last ring");
  const std::string tag = std::to_string(shape.h) + "x" + std::to_string(shape.w);
  expect_close(("ring cross " + tag).c_str(), got_cross, want.cross_re);
  expect_close(("ring x0 power " + tag).c_str(), got_power, want.x0_power);
}

void test_validation() {
  DeviceBuf<float> a(16), b(16);
  DeviceBuf<std::uint8_t> scratch(kernels::scratch_bytes(1, 4, 4));
  require(!check::error_of([&] {
            kernels::expand_and_align(a.ptr, b.ptr, a.ptr, scratch.ptr, 1, 4, 4, 4, 4, 4, 4, 0.5f, 1.f, nullptr);
          }).empty(),
          "expand_and_align must reject x_next aliasing x_cur");
  require(!check::error_of([&] {
            kernels::init_coarse(a.ptr, b.ptr, nullptr, scratch.ptr, 1, 4, 4, 2, 2, nullptr);
          }).empty(),
          "init_coarse must reject a null pointer");
  require(!check::error_of([&] {
            kernels::ring_stats(a.ptr, b.ptr, nullptr, nullptr, nullptr, 0, scratch.ptr, 1, 4, 4, nullptr);
          }).empty(),
          "ring_stats must reject null outputs");
}

}

int main() {
  return test_gpu::run("kernels_spectral", [] {
    std::mt19937_64 rng(k_seed);
    for (const Hop& hop : k_hops) {
      test_init_coarse(rng, hop.from);
      test_expand(rng, hop);
    }
    test_ring_stats(rng, k_hops[0].to);
    test_ring_stats(rng, k_hops[1].to);
    test_validation();
    CUDA_CHECK(cudaDeviceSynchronize());
    std::printf("spectral kernels ok\n");
  });
}
