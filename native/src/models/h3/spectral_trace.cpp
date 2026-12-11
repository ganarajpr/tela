#include "models/h3/spectral_trace.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <numbers>
#include <sstream>
#include <stdexcept>

namespace tela::model::spectral {

namespace {

constexpr double k_pi = std::numbers::pi;

[[noreturn]] void fail(const std::string& message) { throw std::runtime_error("spectral: " + message); }

void require_dims(bool pointers_ok, int slices, int h, int w) {
  if (!pointers_ok || slices <= 0 || h <= 0 || w <= 0) fail("invalid plane arguments");
}

int round_to_multiple(double value, int multiple) { return int(std::lround(value / multiple)) * multiple; }

std::vector<double> dct_basis(int n) {
  std::vector<double> basis(std::size_t(n) * n);
  for (int k = 0; k < n; ++k) {
    const double alpha = std::sqrt((k == 0 ? 1.0 : 2.0) / n);
    for (int i = 0; i < n; ++i) basis[std::size_t(k) * n + i] = alpha * std::cos(k_pi * (i + 0.5) * k / n);
  }
  return basis;
}

double coefficient(const std::vector<double>& basis, int n, int k, int i, bool inverse) {
  return inverse ? basis[std::size_t(i) * n + k] : basis[std::size_t(k) * n + i];
}

void transform_plane(std::vector<double>& plane, int h, int w, bool inverse) {
  const std::vector<double> basis_w = dct_basis(w), basis_h = dct_basis(h);
  std::vector<double> rows(plane.size());
  for (int y = 0; y < h; ++y)
    for (int k = 0; k < w; ++k) {
      double sum = 0.0;
      for (int i = 0; i < w; ++i) sum += coefficient(basis_w, w, k, i, inverse) * plane[std::size_t(y) * w + i];
      rows[std::size_t(y) * w + k] = sum;
    }
  for (int x = 0; x < w; ++x)
    for (int k = 0; k < h; ++k) {
      double sum = 0.0;
      for (int i = 0; i < h; ++i) sum += coefficient(basis_h, h, k, i, inverse) * rows[std::size_t(i) * w + x];
      plane[std::size_t(k) * w + x] = sum;
    }
}

std::vector<double> load_plane(const float* src, std::size_t count) { return std::vector<double>(src, src + count); }

void store_plane(const std::vector<double>& plane, float* dst) {
  for (std::size_t i = 0; i < plane.size(); ++i) dst[i] = float(plane[i]);
}

void dct_slices(const float* src, float* dst, int slices, int h, int w, bool inverse) {
  require_dims(src && dst, slices, h, w);
  const std::size_t count = std::size_t(h) * w;
  for (int s = 0; s < slices; ++s) {
    std::vector<double> plane = load_plane(src + s * count, count);
    transform_plane(plane, h, w, inverse);
    store_plane(plane, dst + s * count);
  }
}

bool cholesky(std::vector<double>& a, int n) {
  for (int j = 0; j < n; ++j) {
    double diag = a[std::size_t(j) * n + j];
    for (int k = 0; k < j; ++k) diag -= a[std::size_t(j) * n + k] * a[std::size_t(j) * n + k];
    if (!(diag > 0.0) || !std::isfinite(diag)) return false;
    const double root = std::sqrt(diag);
    a[std::size_t(j) * n + j] = root;
    for (int i = j + 1; i < n; ++i) {
      double sum = a[std::size_t(i) * n + j];
      for (int k = 0; k < j; ++k) sum -= a[std::size_t(i) * n + k] * a[std::size_t(j) * n + k];
      a[std::size_t(i) * n + j] = sum / root;
    }
  }
  return true;
}

std::vector<double> cholesky_solve(const std::vector<double>& l, int n, std::vector<double> rhs) {
  for (int i = 0; i < n; ++i) {
    for (int k = 0; k < i; ++k) rhs[i] -= l[std::size_t(i) * n + k] * rhs[k];
    rhs[i] /= l[std::size_t(i) * n + i];
  }
  for (int i = n - 1; i >= 0; --i) {
    for (int k = i + 1; k < n; ++k) rhs[i] -= l[std::size_t(k) * n + i] * rhs[k];
    rhs[i] /= l[std::size_t(i) * n + i];
  }
  return rhs;
}

bool factor_with_jitter(const std::vector<double>& sigma, int n, std::vector<double>& factor) {
  for (const double jitter : {0.0, 1e-12, 1e-9, 1e-6}) {
    factor = sigma;
    for (int i = 0; i < n; ++i) factor[std::size_t(i) * n + i] += jitter;
    if (cholesky(factor, n)) return true;
  }
  return false;
}

double dot(const std::vector<double>& a, const std::vector<double>& b) {
  double sum = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) sum += a[i] * b[i];
  return sum;
}

struct Observations {
  std::vector<int> pos;
  std::vector<int> ring;
  std::vector<double> y;
  std::vector<double> noise_var;
};

bool ring_usable(const Calib& calib, const SideCalib& side, const RingStats& stats, int pos) {
  const std::size_t w = std::size_t(side.w_rings[pos]);
  return side.w_rings[pos] >= 0 && w < stats.counts.size() && w < stats.cross_re.size() && w < stats.x0_power.size() &&
         w < calib.m_omega.size() && w < calib.sigma_omega.size() && stats.counts[w] > 0;
}

Observations collect_observations(const Calib& calib, const SideCalib& side, const RingStats& stats, double t,
                                  int channels, int frames) {
  Observations obs;
  const double q = ((1.0 - t) / t) * ((1.0 - t) / t);
  for (int pos = 0; pos < int(side.w_rings.size()); ++pos) {
    if (!ring_usable(calib, side, stats, pos)) continue;
    const std::size_t w = std::size_t(side.w_rings[pos]);
    const double cross = stats.cross_re[w] / (1.0 - t);
    if (!(cross > 0.0)) continue;
    const double mean_log = calib.m_omega[w] + side.a[pos];
    const double bar = std::exp(mean_log);
    const double samples = double(channels) * frames * stats.counts[w];
    obs.pos.push_back(pos);
    obs.ring.push_back(int(w));
    obs.y.push_back(std::log(cross) - mean_log);
    obs.noise_var.push_back(std::max(stats.x0_power[w], 0.0) / (samples * q * bar * bar));
  }
  return obs;
}

double ring_kernel(const Calib& calib, int target, int w1, int w2) {
  const double log1 = std::log(std::max(double(w1), 0.5)), log2 = std::log(std::max(double(w2), 0.5));
  return calib.sigma_omega[w1] * calib.sigma_omega[w2] * std::exp(-std::abs(log1 - log2) / calib.ell[target]);
}

struct Posterior {
  std::vector<double> sigma;
  std::vector<double> b;
};

Posterior build_posterior(const Calib& calib, const SideCalib& side, const Observations& obs, int target) {
  const int n = int(obs.pos.size());
  const int full_n = int(side.w_rings.size());
  const double k_tt = ring_kernel(calib, target, target, target);
  Posterior post{std::vector<double>(std::size_t(n) * n), std::vector<double>(n)};
  for (int i = 0; i < n; ++i) {
    const double lambda_i = side.lambda[obs.pos[i]];
    const double k_it = ring_kernel(calib, target, obs.ring[i], target);
    post.b[i] = lambda_i * k_it / k_tt;
    for (int j = 0; j < n; ++j) {
      const double k_jt = ring_kernel(calib, target, obs.ring[j], target);
      const double cov = ring_kernel(calib, target, obs.ring[i], obs.ring[j]) - k_it * k_jt / k_tt;
      double value = lambda_i * side.lambda[obs.pos[j]] * cov + side.r_cov[std::size_t(obs.pos[i]) * full_n + obs.pos[j]];
      if (i == j) value += obs.noise_var[i];
      post.sigma[std::size_t(i) * n + j] = value;
    }
  }
  return post;
}

bool side_consistent(const SideCalib& side) {
  const std::size_t n = side.w_rings.size();
  return side.a.size() == n && side.lambda.size() == n && side.r_cov.size() == n * n;
}

bool target_in_range(const Calib& calib, int target_ring) {
  const std::size_t t = std::size_t(target_ring);
  return target_ring >= 0 && t < calib.m_omega.size() && t < calib.sigma_omega.size() && t < calib.ell.size();
}

PowerEstimate prior_ring_power(const Calib& calib, int target_ring) {
  if (!target_in_range(calib, target_ring)) return {};
  PowerEstimate out;
  out.mu = calib.m_omega[target_ring];
  out.eta = calib.sigma_omega[target_ring];
  out.mode = std::exp(out.mu - out.eta * out.eta);
  out.valid = true;
  return out;
}

struct Item {
  int step = 0;
  int h = 0;
  int w = 0;
};

std::string trim(std::string_view text) {
  const auto first = text.find_first_not_of(" \t\r\n");
  if (first == std::string_view::npos) return "";
  const auto last = text.find_last_not_of(" \t\r\n");
  return std::string(text.substr(first, last - first + 1));
}

int parse_int(const std::string& text, const std::string& what) {
  char* end = nullptr;
  const long value = std::strtol(text.c_str(), &end, 10);
  if (text.empty() || end != text.c_str() + text.size()) fail("schedule: bad integer for " + what + ": '" + text + "'");
  return int(value);
}

double parse_real(const std::string& text, const std::string& what) {
  char* end = nullptr;
  const double value = std::strtod(text.c_str(), &end);
  if (text.empty() || end != text.c_str() + text.size() || !std::isfinite(value))
    fail("schedule: bad number for " + what + ": '" + text + "'");
  return value;
}

Item parse_item(const std::string& item, int full_h, int full_w) {
  const auto at = item.find('@');
  if (at == std::string::npos) fail("schedule: item '" + item + "' is missing '@step'");
  const std::string size_text = trim(item.substr(0, at));
  Item out;
  out.step = parse_int(trim(item.substr(at + 1)), "step of '" + item + "'");
  if (const auto cross = size_text.find('x'); cross != std::string::npos) {
    out.h = parse_int(trim(size_text.substr(0, cross)), "height of '" + item + "'");
    out.w = parse_int(trim(size_text.substr(cross + 1)), "width of '" + item + "'");
    return out;
  }
  const double scale = parse_real(size_text, "scale of '" + item + "'");
  if (!(scale > 0.0 && scale <= 1.0)) fail("schedule: scale in '" + item + "' must be in (0, 1]");
  const auto size = size_for_side(int(std::lround(scale * std::min(full_h, full_w))), full_h, full_w);
  out.h = size.first;
  out.w = size.second;
  return out;
}

void validate_stage(const Item& item, int full_h, int full_w, int steps) {
  const std::string name = std::to_string(item.h) + "x" + std::to_string(item.w) + "@" + std::to_string(item.step);
  if (item.h <= 0 || item.w <= 0 || item.h % 2 != 0 || item.w % 2 != 0)
    fail("schedule: size must be positive and even in " + name);
  if (item.h > full_h || item.w > full_w) fail("schedule: " + name + " exceeds the full size");
  if (item.step < 0 || item.step >= steps) fail("schedule: step out of range in " + name);
}

nlohmann::json read_json_text(std::string_view text) {
  return nlohmann::json::parse(text.begin(), text.end());
}

SideCalib parse_side(const nlohmann::json& node) {
  SideCalib side;
  side.side = node.at("side").get<int>();
  side.w_rings = node.at("w_rings").get<std::vector<int>>();
  side.a = node.at("a").get<std::vector<double>>();
  side.lambda = node.at("lambda").get<std::vector<double>>();
  side.r_cov = node.at("r_cov").get<std::vector<double>>();
  if (side.side <= 0) fail("side must be positive");
  if (!side_consistent(side)) fail("side " + std::to_string(side.side) + ": a/lambda/r_cov sizes do not match w_rings");
  return side;
}

void parse_calib_fields(const nlohmann::json& root, Calib& calib) {
  calib.version = root.value("version", 1);
  calib.model_tag = root.value("model_tag", std::string());
  calib.full_h = root.at("full_h").get<int>();
  calib.full_w = root.at("full_w").get<int>();
  calib.full_side = root.at("full_side").get<int>();
  calib.delta_step = root.value("delta_step", 2);
  calib.m_omega = root.at("m_omega").get<std::vector<double>>();
  calib.sigma_omega = root.at("sigma_omega").get<std::vector<double>>();
  calib.ell = root.at("ell").get<std::vector<double>>();
  if (calib.full_h <= 0 || calib.full_w <= 0 || calib.full_side <= 0) fail("full_h/full_w/full_side must be positive");
  if (calib.delta_step <= 0) fail("delta_step must be positive");
  for (const auto& node : root.at("sides")) calib.sides.push_back(parse_side(node));
  std::sort(calib.sides.begin(), calib.sides.end(), [](const SideCalib& a, const SideCalib& b) { return a.side < b.side; });
  for (std::size_t i = 1; i < calib.sides.size(); ++i)
    if (calib.sides[i].side == calib.sides[i - 1].side) fail("duplicate side " + std::to_string(calib.sides[i].side));
}

std::vector<double> twiddle(int n, bool is_sin) {
  std::vector<double> table(n);
  for (int i = 0; i < n; ++i) table[i] = is_sin ? std::sin(2.0 * k_pi * i / n) : std::cos(2.0 * k_pi * i / n);
  return table;
}

struct Spectrum {
  std::vector<double> re;
  std::vector<double> im;
};

Spectrum dft_plane(const float* x, int h, int w) {
  const std::vector<double> cw = twiddle(w, false), sw = twiddle(w, true), ch = twiddle(h, false), sh = twiddle(h, true);
  Spectrum rows{std::vector<double>(std::size_t(h) * w), std::vector<double>(std::size_t(h) * w)};
  for (int y = 0; y < h; ++y)
    for (int k = 0; k < w; ++k) {
      double re = 0.0, im = 0.0;
      for (int n = 0; n < w; ++n) {
        const int idx = int((std::int64_t(k) * n) % w);
        re += x[std::size_t(y) * w + n] * cw[idx];
        im -= x[std::size_t(y) * w + n] * sw[idx];
      }
      rows.re[std::size_t(y) * w + k] = re;
      rows.im[std::size_t(y) * w + k] = im;
    }
  Spectrum out{std::vector<double>(rows.re.size()), std::vector<double>(rows.re.size())};
  const double scale = 1.0 / std::sqrt(double(h) * w);
  for (int xk = 0; xk < w; ++xk)
    for (int k = 0; k < h; ++k) {
      double re = 0.0, im = 0.0;
      for (int n = 0; n < h; ++n) {
        const int idx = int((std::int64_t(k) * n) % h);
        const double a = rows.re[std::size_t(n) * w + xk], b = rows.im[std::size_t(n) * w + xk];
        re += a * ch[idx] + b * sh[idx];
        im += b * ch[idx] - a * sh[idx];
      }
      out.re[std::size_t(k) * w + xk] = re * scale;
      out.im[std::size_t(k) * w + xk] = im * scale;
    }
  return out;
}

int ring_of(int y, int x, int h, int w) {
  const int fy = (y < (h + 1) / 2) ? y : y - h;
  const int fx = (x < (w + 1) / 2) ? x : x - w;
  return int(std::lround(std::hypot(double(fy), double(fx))));
}

}

double noise_floor(double t, double delta) noexcept {
  if (t >= 1.0) return std::numeric_limits<double>::infinity();
  if (t <= 0.0) return 0.0;
  const double q = ((1.0 - t) / t) * ((1.0 - t) / t);
  return 0.5 * (std::sqrt((1.0 - delta) * (1.0 - delta) + 4.0 * delta / q) - (1.0 - delta));
}

double transition_time(double power, double delta) noexcept {
  return 1.0 / (1.0 + std::sqrt(delta / (power * (1.0 + power - delta))));
}

double kappa(double t, double r) noexcept { return r / (1.0 + (r - 1.0) * t); }

double align_timestep(double t, double r) noexcept { return t * kappa(t, r); }

double effective_ratio(int h_cur, int w_cur, int h_next, int w_next) noexcept {
  return std::sqrt((double(h_next) * w_next) / (double(h_cur) * w_cur));
}

std::pair<int, int> size_for_side(int side, int full_h, int full_w, int step_multiple) noexcept {
  const int short_full = std::min(full_h, full_w), long_full = std::max(full_h, full_w);
  if (side >= short_full) return {full_h, full_w};
  const int short_side = std::clamp(round_to_multiple(side, step_multiple), step_multiple, short_full);
  const double long_exact = double(short_side) * long_full / short_full;
  const int long_side = std::clamp(round_to_multiple(long_exact, step_multiple), step_multiple, long_full);
  return full_h <= full_w ? std::pair{short_side, long_side} : std::pair{long_side, short_side};
}

const SideCalib* Calib::find_side(int side) const noexcept {
  const auto it = std::lower_bound(sides.begin(), sides.end(), side, [](const SideCalib& s, int value) { return s.side < value; });
  return it != sides.end() && it->side == side ? &*it : nullptr;
}

Calib Calib::parse_json(std::string_view text) {
  Calib calib;
  try {
    parse_calib_fields(read_json_text(text), calib);
  } catch (const nlohmann::json::exception& error) {
    fail(std::string("malformed calibration json: ") + error.what());
  }
  return calib;
}

Calib Calib::load_json(const std::filesystem::path& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) throw std::runtime_error("spectral: cannot open calibration " + path.string());
  std::ostringstream text;
  text << file.rdbuf();
  try {
    return parse_json(text.str());
  } catch (const std::runtime_error& error) {
    throw std::runtime_error(path.string() + ": " + error.what());
  }
}

PowerEstimate estimate_ring_power(const Calib& calib, const RingStats& stats, double t, int cur_side,
                                  int target_ring, int channels, int frames) {
  const SideCalib* side = calib.find_side(cur_side);
  if (!side || !(t > 0.0 && t < 1.0) || !target_in_range(calib, target_ring) || !side_consistent(*side)) return {};
  const Observations obs = collect_observations(calib, *side, stats, t, channels, frames);
  const int n = int(obs.pos.size());
  if (n == 0) return {};
  const Posterior post = build_posterior(calib, *side, obs, target_ring);
  std::vector<double> factor;
  if (!factor_with_jitter(post.sigma, n, factor)) return {};
  const double info = dot(post.b, cholesky_solve(factor, n, post.b));
  if (!(info > 0.0) || !std::isfinite(info)) return {};
  PowerEstimate out;
  out.mu = calib.m_omega[target_ring] + dot(post.b, cholesky_solve(factor, n, obs.y)) / info;
  out.eta = 1.0 / std::sqrt(info);
  out.mode = std::exp(out.mu - out.eta * out.eta);
  out.valid = true;
  return out;
}

GrowthDecision choose_next_size(const Calib& calib, const RingStats& stats, double t_cur, double t_next,
                                double delta, int cur_h, int cur_w, int full_h, int full_w, int channels,
                                int frames, bool force_full) {
  const bool at_full = cur_h == full_h && cur_w == full_w;
  if (force_full || t_next <= 0.0) return {full_h, full_w, std::min(full_h, full_w), 0.0, 0.0, !at_full};
  const int cur_side = std::min(cur_h, cur_w);
  GrowthDecision out;
  out.floor_val = noise_floor(t_next, delta);
  int chosen = 0;
  for (int m = cur_side; m <= calib.full_side; m += calib.delta_step) {
    PowerEstimate est = estimate_ring_power(calib, stats, t_cur, cur_side, m / 2, channels, frames);
    if (!est.valid) est = prior_ring_power(calib, m / 2);
    if (est.valid) out.nyquist_power = est.mode;
    if (est.valid && est.mode < out.floor_val) {
      chosen = m;
      break;
    }
  }
  if (chosen == cur_side) {
    out.next_h = cur_h;
    out.next_w = cur_w;
    out.next_side = cur_side;
    return out;
  }
  const auto size = chosen > 0 ? size_for_side(chosen, full_h, full_w) : std::pair{full_h, full_w};
  out.next_h = std::max(size.first, cur_h);
  out.next_w = std::max(size.second, cur_w);
  out.next_side = std::min(out.next_h, out.next_w);
  out.grow = out.next_h != cur_h || out.next_w != cur_w;
  return out;
}

std::vector<Stage> parse_schedule(std::string_view spec, int full_h, int full_w, int steps) {
  std::vector<Item> items;
  std::istringstream stream{std::string(spec)};
  std::string piece;
  while (std::getline(stream, piece, ',')) {
    const std::string item = trim(piece);
    if (item.empty()) fail("schedule: empty item");
    items.push_back(parse_item(item, full_h, full_w));
  }
  if (items.empty()) fail("schedule: empty specification");
  std::stable_sort(items.begin(), items.end(), [](const Item& a, const Item& b) { return a.step < b.step; });
  std::vector<Stage> stages;
  for (const Item& item : items) {
    validate_stage(item, full_h, full_w, steps);
    if (!stages.empty() && item.step == stages.back().step) fail("schedule: duplicate step " + std::to_string(item.step));
    if (!stages.empty() && (item.h < stages.back().h || item.w < stages.back().w))
      fail("schedule: sizes must not shrink at step " + std::to_string(item.step));
    stages.push_back({item.step, item.h, item.w});
  }
  return stages;
}

void dct2d_ortho_cpu(const float* src, float* dst, int slices, int h, int w) {
  dct_slices(src, dst, slices, h, w, false);
}

void idct2d_ortho_cpu(const float* src, float* dst, int slices, int h, int w) {
  dct_slices(src, dst, slices, h, w, true);
}

void init_coarse_cpu(const float* full_noise, float* eps_dct_out, float* coarse_out, int slices, int full_h,
                     int full_w, int h0, int w0) {
  require_dims(full_noise && eps_dct_out && coarse_out, slices, full_h, full_w);
  if (h0 <= 0 || w0 <= 0 || h0 > full_h || w0 > full_w) fail("init_coarse: crop outside the full size");
  const std::size_t full_count = std::size_t(full_h) * full_w, coarse_count = std::size_t(h0) * w0;
  for (int s = 0; s < slices; ++s) {
    std::vector<double> plane = load_plane(full_noise + s * full_count, full_count);
    transform_plane(plane, full_h, full_w, false);
    store_plane(plane, eps_dct_out + s * full_count);
    std::vector<double> crop(coarse_count);
    for (int y = 0; y < h0; ++y)
      for (int x = 0; x < w0; ++x) crop[std::size_t(y) * w0 + x] = plane[std::size_t(y) * full_w + x];
    transform_plane(crop, h0, w0, true);
    store_plane(crop, coarse_out + s * coarse_count);
  }
}

void expand_and_align_cpu(const float* x_cur, const float* eps_dct, float* x_next, int slices, int full_h,
                          int full_w, int h_cur, int w_cur, int h_next, int w_next, float t_transition) {
  require_dims(x_cur && eps_dct && x_next, slices, full_h, full_w);
  if (h_cur <= 0 || w_cur <= 0 || h_next < h_cur || w_next < w_cur || h_next > full_h || w_next > full_w)
    fail("expand_and_align: sizes must satisfy 0 < cur <= next <= full");
  const double r = effective_ratio(h_cur, w_cur, h_next, w_next);
  const double scale_low = kappa(t_transition, r), scale_high = t_transition * scale_low;
  const std::size_t cur_count = std::size_t(h_cur) * w_cur, next_count = std::size_t(h_next) * w_next;
  const std::size_t full_count = std::size_t(full_h) * full_w;
  for (int s = 0; s < slices; ++s) {
    std::vector<double> low = load_plane(x_cur + s * cur_count, cur_count);
    transform_plane(low, h_cur, w_cur, false);
    const float* eps = eps_dct + s * full_count;
    std::vector<double> grid(next_count);
    for (int y = 0; y < h_next; ++y)
      for (int x = 0; x < w_next; ++x) {
        const bool in_low = y < h_cur && x < w_cur;
        grid[std::size_t(y) * w_next + x] =
            in_low ? scale_low * low[std::size_t(y) * w_cur + x] : scale_high * eps[std::size_t(y) * full_w + x];
      }
    transform_plane(grid, h_next, w_next, true);
    store_plane(grid, x_next + s * next_count);
  }
}

RingStats ring_stats_cpu(const float* x_t, const float* x0_hat, int slices, int h, int w) {
  require_dims(x_t && x0_hat, slices, h, w);
  int max_ring = 0;
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) max_ring = std::max(max_ring, ring_of(y, x, h, w));
  RingStats stats{std::vector<double>(max_ring + 1), std::vector<double>(max_ring + 1), std::vector<int>(max_ring + 1)};
  const std::size_t count = std::size_t(h) * w;
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) ++stats.counts[ring_of(y, x, h, w)];
  for (int s = 0; s < slices; ++s) {
    const Spectrum xt = dft_plane(x_t + s * count, h, w), x0 = dft_plane(x0_hat + s * count, h, w);
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x) {
        const std::size_t i = std::size_t(y) * w + x;
        const int ring = ring_of(y, x, h, w);
        stats.cross_re[ring] += xt.re[i] * x0.re[i] + xt.im[i] * x0.im[i];
        stats.x0_power[ring] += x0.re[i] * x0.re[i] + x0.im[i] * x0.im[i];
      }
  }
  for (int ring = 0; ring <= max_ring; ++ring) {
    if (stats.counts[ring] == 0) continue;
    const double samples = double(stats.counts[ring]) * slices;
    stats.cross_re[ring] /= samples;
    stats.x0_power[ring] /= samples;
  }
  return stats;
}

}
