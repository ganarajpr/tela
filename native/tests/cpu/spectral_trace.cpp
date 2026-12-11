#include "check.h"
#include "core/os.h"
#include "core/parse.h"
#include "models/common/spectral.h"
#include "models/h3/dit_spectral.h"
#include "spectral_oracle.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace tela::spectral;
using namespace tela::model::coarse;
namespace model = tela::model;
namespace os = tela::os;
namespace parse = tela::parse;

namespace {

std::vector<float> gaussian(std::mt19937_64& rng, std::size_t count, double scale = 1.0) {
  std::normal_distribution<double> dist(0.0, scale);
  std::vector<float> out(count);
  for (float& v : out) v = float(dist(rng));
  return out;
}

double mean_square(const std::vector<float>& v) {
  double sum = 0.0;
  for (float x : v) sum += double(x) * x;
  return sum / double(v.size());
}

void require_near(double got, double want, double tol, const std::string& what) {
  check::require(std::abs(got - want) <= tol,
                 what + ": got " + std::to_string(got) + ", want " + std::to_string(want) + " +- " + std::to_string(tol));
}

void require_throw(auto&& call, const std::string& part, const std::string& what) {
  const std::string message = check::error_of(call);
  check::require(!message.empty() && message.find(part) != std::string::npos,
                 what + ": expected a throw naming \"" + part + "\", got \"" + message + "\"");
}

void test_noise_floor() {
  for (const double delta : {0.001, 0.01, 0.05}) {
    for (double power = 1e-6; power <= 1.0; power *= 3.0) {
      if (power >= delta) break;
      const double t = transition_time(power, delta);
      check::require(t > 0.0 && t < 1.0, "transition time lies in (0,1)");
      require_near(noise_floor(t, delta) / power, 1.0, 1e-6, "F(T(P))/P");
    }
  }
  check::require(noise_floor(0.0, 0.01) == 0.0 && noise_floor(-0.5, 0.01) == 0.0, "floor is 0 at t<=0");
  check::require(std::isinf(noise_floor(1.0, 0.01)) && std::isinf(noise_floor(1.5, 0.01)), "floor is inf at t>=1");
  check::require(noise_floor(0.3, 0.01) < noise_floor(0.6, 0.01), "floor grows with t");
}

void test_kappa() {
  for (const double t : {0.05, 0.3, 0.5, 0.9, 1.0})
    for (const double r : {1.0, 1.2, 1.7, 2.5}) {
      const double k = kappa(t, r), tilde = align_timestep(t, r);
      require_near(k * (1.0 - t) / r, 1.0 - tilde, 1e-12, "kappa(1-t)/r == 1-t_tilde");
      require_near(k * t, tilde, 1e-12, "kappa t == t_tilde");
    }
  require_near(effective_ratio(30, 54, 60, 108), 2.0, 1e-12, "effective ratio");
}

void test_dct() {
  std::mt19937_64 rng(11);
  for (const auto [h, w] : {std::pair{32, 32}, std::pair{30, 54}, std::pair{46, 80}}) {
    const std::size_t count = std::size_t(h) * w * 3;
    const std::vector<float> x = gaussian(rng, count);
    std::vector<float> freq(count), back(count);
    oracle::dct2d_ortho(x.data(), freq.data(), 3, h, w);
    oracle::idct2d_ortho(freq.data(), back.data(), 3, h, w);
    check::require(check::rel_l2(back, x) < 1e-5, "dct round trip " + std::to_string(h) + "x" + std::to_string(w));
    require_near(mean_square(freq) / mean_square(x), 1.0, 1e-5, "Parseval");
  }
}

void test_expand_pure_noise() {
  std::mt19937_64 rng(21);
  const int slices = 16, full_h = 64, full_w = 112, h0 = 30, w0 = 54, h1 = 46, w1 = 80;
  const std::vector<float> noise = gaussian(rng, std::size_t(slices) * full_h * full_w);
  std::vector<float> eps_dct(noise.size()), coarse(std::size_t(slices) * h0 * w0), next(std::size_t(slices) * h1 * w1);
  oracle::init_coarse(noise.data(), eps_dct.data(), coarse.data(), slices, full_h, full_w, h0, w0);
  require_near(mean_square(coarse), 1.0, 0.06, "coarse noise variance");
  oracle::expand_and_align(coarse.data(), eps_dct.data(), next.data(), slices, full_h, full_w, h0, w0, h1, w1, 1.0f);
  require_near(mean_square(next), 1.0, 0.06, "expanded noise variance");
  std::vector<float> freq_cur(coarse.size()), freq_next(next.size());
  oracle::dct2d_ortho(coarse.data(), freq_cur.data(), slices, h0, w0);
  oracle::dct2d_ortho(next.data(), freq_next.data(), slices, h1, w1);
  double worst = 0.0;
  for (int s = 0; s < slices; ++s)
    for (int y = 0; y < h0; ++y)
      for (int x = 0; x < w0; ++x)
        worst = std::max(worst, std::abs(double(freq_next[(std::size_t(s) * h1 + y) * w1 + x]) - freq_cur[(std::size_t(s) * h0 + y) * w0 + x]));
  check::require(worst < 1e-4, "low band of the expanded noise equals x_cur: " + std::to_string(worst));
}

void test_expand_signal() {
  std::mt19937_64 rng(31);
  const int slices = 4, full_h = 64, full_w = 112, h0 = 30, w0 = 54, h1 = 46, w1 = 80;
  const double t = 0.6;
  const std::vector<float> noise = gaussian(rng, std::size_t(slices) * full_h * full_w);
  std::vector<float> eps_dct(noise.size()), eps_cur(std::size_t(slices) * h0 * w0);
  oracle::init_coarse(noise.data(), eps_dct.data(), eps_cur.data(), slices, full_h, full_w, h0, w0);
  std::vector<float> x0_freq_cur(eps_cur.size(), 0.f), x0_freq_next(std::size_t(slices) * h1 * w1, 0.f);
  const std::vector<float> low = gaussian(rng, std::size_t(slices) * 6 * 8, 4.0);
  for (int s = 0; s < slices; ++s)
    for (int y = 0; y < 6; ++y)
      for (int x = 0; x < 8; ++x) {
        const float v = low[(std::size_t(s) * 6 + y) * 8 + x];
        x0_freq_cur[(std::size_t(s) * h0 + y) * w0 + x] = v;
        x0_freq_next[(std::size_t(s) * h1 + y) * w1 + x] = v;
      }
  std::vector<float> x0_cur(eps_cur.size()), x0_next(x0_freq_next.size()), x_cur(eps_cur.size());
  oracle::idct2d_ortho(x0_freq_cur.data(), x0_cur.data(), slices, h0, w0);
  oracle::idct2d_ortho(x0_freq_next.data(), x0_next.data(), slices, h1, w1);
  for (std::size_t i = 0; i < x_cur.size(); ++i) x_cur[i] = float((1.0 - t) * x0_cur[i] + t * eps_cur[i]);
  std::vector<float> got(x0_next.size()), eps_freq_next(x0_next.size(), 0.f), eps_next(x0_next.size());
  oracle::expand_and_align(x_cur.data(), eps_dct.data(), got.data(), slices, full_h, full_w, h0, w0, h1, w1, float(t));
  for (int s = 0; s < slices; ++s)
    for (int y = 0; y < h1; ++y)
      for (int x = 0; x < w1; ++x)
        eps_freq_next[(std::size_t(s) * h1 + y) * w1 + x] = eps_dct[(std::size_t(s) * full_h + y) * full_w + x];
  oracle::idct2d_ortho(eps_freq_next.data(), eps_next.data(), slices, h1, w1);
  const double r = effective_ratio(h0, w0, h1, w1), tilde = align_timestep(float(t), r);
  std::vector<float> want(got.size());
  for (std::size_t i = 0; i < want.size(); ++i) want[i] = float((1.0 - tilde) * r * x0_next[i] + tilde * eps_next[i]);
  check::require(check::rel_l2(got, want) < 1e-5, "expanded latent == (1-t~) r x0 + t~ eps");
}

void test_ring_stats() {
  std::mt19937_64 rng(41);
  const int slices = 64, h = 32, w = 32;
  const std::size_t count = std::size_t(slices) * h * w;
  const std::vector<float> noise = gaussian(rng, count);
  const RingStats white = oracle::ring_stats(noise.data(), noise.data(), slices, h, w);
  check::require(white.counts.size() == white.cross_re.size() && white.counts.size() == white.x0_power.size(), "ring vectors share a size");
  int total = 0;
  for (std::size_t ring = 0; ring < white.counts.size(); ++ring) {
    total += white.counts[ring];
    const double tol = 6.0 * std::sqrt(4.0 / (double(white.counts[ring]) * slices));
    require_near(white.x0_power[ring], 1.0, tol, "white ring power " + std::to_string(ring));
    require_near(white.cross_re[ring], white.x0_power[ring], 1e-9, "x_t == x0 cross equals power");
  }
  check::require(total == h * w, "counts cover every pixel once per slice");

  const std::vector<float> x0 = gaussian(rng, count, 2.0), eps = gaussian(rng, count);
  const double t = 0.6;
  std::vector<float> x_t(count), clean(count);
  for (std::size_t i = 0; i < count; ++i) {
    x_t[i] = float((1.0 - t) * x0[i] + t * eps[i]);
    clean[i] = float((1.0 - t) * x0[i]);
  }
  const RingStats mixed = oracle::ring_stats(x_t.data(), x0.data(), slices, h, w);
  const RingStats exact = oracle::ring_stats(clean.data(), x0.data(), slices, h, w);
  for (std::size_t ring = 0; ring < mixed.counts.size(); ++ring) {
    require_near(exact.cross_re[ring] / (1.0 - t), exact.x0_power[ring], 1e-6 * exact.x0_power[ring], "noise-free C_w == x0 power");
    const double n = double(mixed.counts[ring]) * slices;
    const double tol = 6.0 * (t / (1.0 - t)) * std::sqrt(2.0 * mixed.x0_power[ring] / n);
    require_near(mixed.cross_re[ring] / (1.0 - t), mixed.x0_power[ring], tol, "unbiased cross power ring " + std::to_string(ring));
  }
}

Calib markov_calib() {
  Calib calib;
  calib.full_h = 64;
  calib.full_w = 112;
  calib.full_side = 64;
  calib.delta_step = 2;
  for (int w = 0; w <= 32; ++w) {
    calib.m_omega.push_back(2.0 - 0.35 * w);
    calib.sigma_omega.push_back(1.0);
    calib.ell.push_back(8.0);
  }
  SideCalib side;
  side.side = 16;
  for (int w = 0; w <= 8; ++w) side.w_rings.push_back(w);
  const std::size_t n = side.w_rings.size();
  side.a.assign(n, 0.0);
  side.lambda.assign(n, 1.0);
  side.r_cov.assign(n * n, 0.0);
  for (std::size_t i = 0; i < n; ++i) side.r_cov[i * n + i] = 0.01;
  calib.sides.push_back(side);
  return calib;
}

RingStats markov_stats(const Calib& calib, double t, double log_scale) {
  RingStats stats;
  for (int w = 0; w <= 8; ++w) {
    const double power = std::exp(calib.m_omega[w] + log_scale);
    stats.x0_power.push_back(power);
    stats.cross_re.push_back(power * (1.0 - t));
    stats.counts.push_back(8 * std::max(w, 1));
  }
  return stats;
}

void test_growth() {
  const Calib calib = markov_calib();
  const double t_cur = 0.5, t_next = 0.4, delta = 0.01;
  const RingStats high = markov_stats(calib, t_cur, 1.5), low = markov_stats(calib, t_cur, -1.5);
  const PowerEstimate est_high = estimate_ring_power(calib, high, t_cur, 16, 20, 4, 3);
  const PowerEstimate est_low = estimate_ring_power(calib, low, t_cur, 16, 20, 4, 3);
  check::require(est_high.valid && est_low.valid, "estimates are valid");
  check::require(est_high.mode > est_low.mode * 4.0, "high-power sample has a higher mode");
  check::require(est_high.eta > 0.0 && est_high.eta < 1.0, "posterior std is finite and small");
  check::require(!estimate_ring_power(calib, high, t_cur, 99, 20, 4, 3).valid, "unknown side is invalid");
  check::require(!estimate_ring_power(calib, high, 1.0, 16, 20, 4, 3).valid, "t=1 is invalid");
  check::require(!estimate_ring_power(calib, high, t_cur, 16, 400, 4, 3).valid, "target ring out of range is invalid");
  check::require(!estimate_ring_power(calib, RingStats{}, t_cur, 16, 20, 4, 3).valid, "empty stats are invalid");

  const GrowthDecision g_high = choose_next_size(calib, high, t_cur, t_next, delta, 16, 28, 64, 112, 4, 3);
  const GrowthDecision g_low = choose_next_size(calib, low, t_cur, t_next, delta, 16, 28, 64, 112, 4, 3);
  check::require(g_high.grow, "high-power sample grows");
  check::require(g_high.next_side > g_low.next_side, "high-power sample grows further than low-power sample");
  check::require(g_high.next_h >= 16 && g_high.next_w >= 28 && g_low.next_h >= 16 && g_low.next_w >= 28, "growth is monotonic");
  require_near(g_high.floor_val, noise_floor(t_next, delta), 1e-15, "decision carries the floor");

  const GrowthDecision last = choose_next_size(calib, low, t_cur, 0.0, delta, 16, 28, 64, 112, 4, 3);
  check::require(last.next_h == 64 && last.next_w == 112 && last.grow, "t_next<=0 goes to full");
  const GrowthDecision at_full = choose_next_size(calib, low, t_cur, 0.0, delta, 64, 112, 64, 112, 4, 3);
  check::require(!at_full.grow, "already full does not grow");

  const auto prior_mode = [&](int ring) { return std::exp(calib.m_omega[ring] - calib.sigma_omega[ring] * calib.sigma_omega[ring]); };
  const double t_hi = 0.97, t_lo = 0.8;
  check::require(prior_mode(16 / 2) < noise_floor(t_hi, delta), "setup: the prior is below the floor at t_next=0.97");
  const GrowthDecision pure_noise_hi = choose_next_size(calib, high, 1.0, t_hi, delta, 16, 28, 64, 112, 4, 3);
  check::require(!pure_noise_hi.grow && pure_noise_hi.next_h == 16 && pure_noise_hi.next_w == 28,
                 "t_cur=1 with a high t_next stays at the current size");
  check::require(prior_mode(16 / 2) >= noise_floor(t_lo, delta) && prior_mode(18 / 2) < noise_floor(t_lo, delta),
                 "setup: the prior crosses the floor at side 18 for t_next=0.8");
  const GrowthDecision pure_noise_lo = choose_next_size(calib, high, 1.0, t_lo, delta, 16, 28, 64, 112, 4, 3);
  check::require(pure_noise_lo.grow && pure_noise_lo.next_side == 18 && pure_noise_lo.next_side < 64,
                 "t_cur=1 with a lower t_next grows to the intermediate side the prior picks");
  const GrowthDecision empty_stats = choose_next_size(calib, RingStats{}, 0.95, 0.90, delta, 16, 28, 64, 112, 4, 3);
  check::require(!empty_stats.grow && empty_stats.next_side == 16, "empty stats fall back to the prior, not to full");
  require_near(empty_stats.nyquist_power, prior_mode(16 / 2), 1e-12, "empty stats report the prior mode");
}

nlohmann::json calib_json() {
  nlohmann::json root;
  root["version"] = 1;
  root["model_tag"] = "test";
  root["full_h"] = 64;
  root["full_w"] = 112;
  root["full_side"] = 64;
  root["delta_step"] = 2;
  root["m_omega"] = {1.0, 0.5, 0.0};
  root["sigma_omega"] = {1.0, 1.0, 1.0};
  root["ell"] = {4.0, 4.0, 4.0};
  nlohmann::json big = {{"side", 32}, {"w_rings", {0, 1}}, {"a", {0.1, 0.2}}, {"lambda", {1.0, 1.0}}, {"r_cov", {1.0, 0.0, 0.0, 1.0}}};
  nlohmann::json small = {{"side", 16}, {"w_rings", {1}}, {"a", {0.3}}, {"lambda", {0.5}}, {"r_cov", {0.25}}};
  root["sides"] = {big, small};
  return root;
}

void test_calib_io() {
  const std::string text = calib_json().dump();
  const Calib calib = Calib::parse_json(text);
  check::require(calib.model_tag == "test" && calib.full_h == 64 && calib.full_w == 112 && calib.delta_step == 2, "scalar fields");
  check::require(calib.sides.size() == 2 && calib.sides[0].side == 16 && calib.sides[1].side == 32, "sides are sorted");
  check::require(calib.find_side(32) && calib.find_side(32)->r_cov.size() == 4 && calib.find_side(16)->lambda[0] == 0.5, "find_side");
  check::require(!calib.find_side(24) && !calib.find_side(99), "missing side is null");
  const std::filesystem::path path = std::filesystem::temp_directory_path() / "tela-spectral-calib-test.json";
  std::FILE* file = os::open_file_write(path);
  check::require(file != nullptr, "calibration scratch file opens");
  check::require(std::fwrite(text.data(), 1, text.size(), file) == text.size(), "calibration scratch file writes");
  std::fclose(file);
  const Calib loaded = Calib::load_json(path);
  std::filesystem::remove(path);
  check::require(loaded.m_omega == calib.m_omega && loaded.sides[1].a == calib.sides[1].a, "load round trip");
  require_throw([&] { Calib::load_json(path); }, parse::utf8_from_path(path), "missing file");
  require_throw([] { Calib::parse_json("{not json"); }, "malformed", "bad json");
  nlohmann::json missing = calib_json();
  missing.erase("m_omega");
  require_throw([&] { Calib::parse_json(missing.dump()); }, "m_omega", "missing key");
  nlohmann::json bad_cov = calib_json();
  bad_cov["sides"][0]["r_cov"] = {1.0};
  require_throw([&] { Calib::parse_json(bad_cov.dump()); }, "sizes", "r_cov size");
  nlohmann::json bad_dim = calib_json();
  bad_dim["full_h"] = 0;
  require_throw([&] { Calib::parse_json(bad_dim.dump()); }, "positive", "full dims");
}

void test_schedule() {
  const auto sized = parse_schedule("30x54@0, 38x68@1 ,46x80@2", 64, 112, 4);
  check::require(sized.size() == 3 && sized[0].h == 30 && sized[0].w == 54 && sized[2].step == 2 && sized[2].w == 80, "HxW@step");
  const auto scaled = parse_schedule("0.5@0,1.0@2", 64, 112, 4);
  check::require(scaled.size() == 2 && scaled[0].h == 32 && scaled[0].w == 56 && scaled[1].h == 64 && scaled[1].w == 112, "scale@step");
  const auto unordered = parse_schedule("46x80@2,30x54@0", 64, 112, 4);
  check::require(unordered[0].step == 0 && unordered[1].step == 2, "stages sorted by step");
  require_throw([] { parse_schedule("31x54@0", 64, 112, 4); }, "even", "odd height");
  require_throw([] { parse_schedule("30x55@0", 64, 112, 4); }, "even", "odd width");
  require_throw([] { parse_schedule("46x80@0,30x54@1", 64, 112, 4); }, "shrink", "decreasing size");
  require_throw([] { parse_schedule("66x54@0", 64, 112, 4); }, "exceeds", "height over full");
  require_throw([] { parse_schedule("30x54@4", 64, 112, 4); }, "step", "step out of range");
  require_throw([] { parse_schedule("30x54@-1", 64, 112, 4); }, "step", "negative step");
  require_throw([] { parse_schedule("30x54@1,32x56@1", 64, 112, 4); }, "duplicate", "duplicate step");
  require_throw([] { parse_schedule("30x54", 64, 112, 4); }, "@", "missing step");
  require_throw([] { parse_schedule("", 64, 112, 4); }, "empty", "empty spec");
  require_throw([] { parse_schedule("1.5@0", 64, 112, 4); }, "scale", "scale over one");
  require_throw([] { parse_schedule("abcx54@0", 64, 112, 4); }, "bad", "garbage number");
}

void test_size_for_side() {
  check::require(size_for_side(32, 64, 112) == std::pair(32, 56), "aspect preserved");
  check::require(size_for_side(33, 64, 112) == std::pair(34, 60), "rounded to even");
  check::require(size_for_side(500, 64, 112) == std::pair(64, 112), "clamped to full");
  check::require(size_for_side(32, 112, 64) == std::pair(56, 32), "portrait");
  check::require(size_for_side(0, 64, 112) == std::pair(2, 4), "clamped to the step multiple");
}

model::Request valid_request() {
  model::Request request;
  request.spectral.mode = Mode::fixed;
  request.spectral.schedule_spec = "30x54@0,64x112@2";
  request.sampler = model::Sampler::euler;
  request.sigmas = {1.f, 0.75f, 0.5f, 0.25f, 0.f};
  request.video_t = 4;
  request.video_h = 64;
  request.video_w = 112;
  return request;
}

void require_rejected(const std::string& part, const std::string& what, auto&& mutate) {
  model::Request request = valid_request();
  mutate(request);
  require_throw([&] { check_request(request); }, part, what);
}

void test_lcm_upsample() {
  const int slices = 2, h0 = 12, w0 = 20, h1 = 24, w1 = 40, full_h = 24, full_w = 40;
  const std::vector<float> ones(std::size_t(slices) * h0 * w0, 1.f), eps(std::size_t(slices) * full_h * full_w, 3.f);
  std::vector<float> up(std::size_t(slices) * h1 * w1);
  oracle::expand_and_align(ones.data(), eps.data(), up.data(), slices, full_h, full_w, h0, w0, h1, w1, 0.f);
  for (const float v : up) require_near(v, 1.0, 1e-5, "a constant field keeps its amplitude through the t=0 upsample");
  std::mt19937_64 rng(7);
  const std::vector<float> x = gaussian(rng, ones.size());
  std::vector<float> freq(x.size()), padded(up.size(), 0.f), want(up.size());
  oracle::dct2d_ortho(x.data(), freq.data(), slices, h0, w0);
  const double ratio = effective_ratio(h0, w0, h1, w1);
  for (int s = 0; s < slices; ++s)
    for (int y = 0; y < h0; ++y)
      for (int xx = 0; xx < w0; ++xx)
        padded[(std::size_t(s) * h1 + y) * w1 + xx] = float(ratio * freq[(std::size_t(s) * h0 + y) * w0 + xx]);
  oracle::idct2d_ortho(padded.data(), want.data(), slices, h1, w1);
  oracle::expand_and_align(x.data(), eps.data(), up.data(), slices, full_h, full_w, h0, w0, h1, w1, 0.f);
  for (std::size_t i = 0; i < up.size(); ++i) require_near(up[i], want[i], 1e-5, "t=0 expand is the exact zero-padded DCT upsample");
}

void test_request_guards() {
  check_request(valid_request());
  model::Request large = valid_request();
  large.video_h = 222;
  large.video_w = 296;
  large.spectral.schedule_spec = "100x134@0,222x296@2";
  check_request(large);
  model::Request off = valid_request();
  off.spectral.mode = Mode::off;
  off.sampler = model::Sampler::res_2s;
  off.stop_after_step = 2;
  check_request(off);
  check::require(!footprint(off).active() && footprint(valid_request()).active(), "footprint is active only when spectral is on");

  for (const model::Sampler ok : {model::Sampler::lcm, model::Sampler::euler, model::Sampler::piflow, model::Sampler::res_multistep,
                                  model::Sampler::dpmpp_2m}) {
    model::Request accepted = valid_request();
    accepted.sampler = ok;
    check_request(accepted);
  }
  for (const model::Sampler bad : {model::Sampler::res_2s, model::Sampler::euler_ancestral, model::Sampler::er_sde,
                                   model::Sampler::dpmpp_2m_sde, model::Sampler::dpmpp_3m_sde})
    require_rejected("single-stage sampler", "unsupported sampler", [bad](model::Request& r) { r.sampler = bad; });
  require_rejected("--stop-after-step", "early stop", [](model::Request& r) { r.stop_after_step = 2; });
  require_rejected("mask", "video mask", [](model::Request& r) { r.mask_video = {0.f}; });
  require_rejected("diff-diffusion", "diff-diffusion", [](model::Request& r) { r.diff_diffusion = true; });
  require_rejected("windowed", "windowed", [](model::Request& r) { r.extra_layouts.resize(1); });
  require_rejected("keyframe-until", "keyframe-until", [](model::Request& r) { r.layout_no_kf.rows = 8; });
  require_rejected("pure-noise", "partial-noise start", [](model::Request& r) { r.sigmas.front() = 0.6f; });
  require_rejected("denoise step", "single sigma", [](model::Request& r) { r.sigmas = {1.f}; });
  require_rejected("even", "odd latent", [](model::Request& r) { r.video_h = 63; });
  require_rejected("at most", "latent over the kernel limit", [](model::Request& r) { r.video_w = 514; });
  require_rejected("--controlnet", "controlnet", [](model::Request& r) { r.control_latent = {0.f}; });
  require_rejected("at most", "no frames", [](model::Request& r) { r.video_t = 0; });
}

void test_stage_attention() {
  model::Request on = valid_request();
  tela::plan::Settings spark;
  spark.variant = tela::plan::Variant::spark;
  check::require(stage_attention(on, spark).variant == tela::plan::Variant::dense,
                 "a workspace without Spark scratch stays dense across spectral stages");
  on.spectral.mode = Mode::off;
  check::require(stage_attention(on, spark).variant == tela::plan::Variant::spark, "spectral off leaves the attention plan alone");
  tela::plan::Settings dense;
  dense.variant = tela::plan::Variant::dense;
  const auto in_spark_range = [](model::Request& r, bool is_uncond) {
    tela::plan::Layout& plan = is_uncond ? r.layout_uncond.plan : r.layout.plan;
    plan.rows = 1 << 15;
    plan.segments = {{0, 1 << 15, true}};
  };
  model::Request cfg = valid_request();
  in_spark_range(cfg, false);
  check::require(stage_attention(cfg, spark).variant == tela::plan::Variant::spark, "a Spark-sized layout keeps Spark");
  cfg.cfg_scale = 2.f;
  cfg.text_uncond.resize(1);
  cfg.layout_uncond.rows = 1;
  check::require(cfg.has_cfg() && stage_attention(cfg, spark).variant == tela::plan::Variant::dense,
                 "a dense-only uncond layout forces dense even when the cond layout fits Spark");
  in_spark_range(cfg, true);
  check::require(stage_attention(cfg, spark).variant == tela::plan::Variant::spark, "Spark stays when cond and uncond both fit");
  check::require(stage_attention(valid_request(), dense).variant == tela::plan::Variant::dense, "dense stays dense");
}

void test_bundled_calibration() {
  namespace fs = std::filesystem;
  static constexpr std::array<std::string_view, 2> k_names = {"h3-spectral-calib.json", "h3-spectral-calib-720p.json"};
  Config config;
  config.mode = Mode::online;
  const Config resolved = resolve_config(config, {}, false, k_names);
  check::require(!resolved.calib_path.empty() && fs::is_regular_file(resolved.calib_path), "online mode finds a calibration file");
  const Calib found = Calib::load_json(resolved.calib_path);
  check::require(!found.sides.empty() && found.full_side > 0, "the discovered calibration loads");
  const fs::path bundled = fs::path(__FILE__).parent_path() / "../../assets/h3-spectral-calib-720p.json";
  const Calib shipped = Calib::load_json(bundled);
  check::require(shipped.model_tag == "h3_video_vae_720p" && !shipped.sides.empty(), "the bundled 720p calibration loads");
  Config explicit_path = config;
  explicit_path.calib_path = "custom.json";
  check::require(resolve_config(explicit_path, {}, false, k_names).calib_path == "custom.json", "an explicit path is kept");
  config.mode = Mode::fixed;
  check::require(resolve_config(config, {}, false, k_names).calib_path.empty(), "fixed mode needs no calibration");
}

void test_online_needs_calibration() {
  model::Request request = valid_request();
  request.spectral.mode = Mode::online;
  request.spectral.schedule_spec.clear();
  require_throw([&] { make_run_plan(request); }, "calibration", "online without a calibration file");
  request.spectral.mode = Mode::fixed;
  request.spectral.schedule_spec = "30x54@1,64x112@2";
  require_throw([&] { make_run_plan(request); }, "step 0", "fixed schedule must open at step 0");
  const RunPlan plan = [] {
    model::Request ok = valid_request();
    return make_run_plan(ok);
  }();
  check::require(initial_size(plan) == std::pair(30, 54), "the fixed plan opens at its first stage");
  check::require(next_size(plan, 0, 1.f, 30, 54, nullptr) == std::pair(30, 54), "no growth before the next stage");
  check::require(next_size(plan, 2, 0.5f, 30, 54, nullptr) == std::pair(64, 112), "the last two steps run at full size");
}

}

int main() {
  return check::run("spectral_trace", [] {
    test_noise_floor();
    test_kappa();
    test_size_for_side();
    test_dct();
    test_expand_pure_noise();
    test_expand_signal();
    test_ring_stats();
    test_growth();
    test_calib_io();
    test_schedule();
    test_lcm_upsample();
    test_request_guards();
    test_stage_attention();
    test_bundled_calibration();
    test_online_needs_calibration();
  });
}
