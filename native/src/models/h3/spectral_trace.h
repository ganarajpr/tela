#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::model::spectral {

enum class Mode : std::uint8_t { off, online, fixed };

struct Stage {
  int step = 0;
  int h = 0;
  int w = 0;
};

struct Config {
  Mode mode = Mode::off;
  float delta = 0.01f;
  float min_scale = 0.f;
  std::filesystem::path calib_path;
  std::string schedule_spec;

  bool active() const noexcept { return mode != Mode::off; }
};

struct SideCalib {
  int side = 0;
  std::vector<int> w_rings;
  std::vector<double> a;
  std::vector<double> lambda;
  std::vector<double> r_cov;
};

struct Calib {
  int version = 1;
  std::string model_tag;
  int full_h = 0, full_w = 0, full_side = 0, delta_step = 2;
  std::vector<double> m_omega;
  std::vector<double> sigma_omega;
  std::vector<double> ell;
  std::vector<SideCalib> sides;

  const SideCalib* find_side(int side) const noexcept;
  static Calib load_json(const std::filesystem::path& path);
  static Calib parse_json(std::string_view text);
};

double noise_floor(double t, double delta) noexcept;
double transition_time(double power, double delta) noexcept;
double kappa(double t, double r) noexcept;
double align_timestep(double t, double r) noexcept;
double effective_ratio(int h_cur, int w_cur, int h_next, int w_next) noexcept;
std::pair<int, int> size_for_side(int side, int full_h, int full_w, int step_multiple = 2) noexcept;

struct PowerEstimate {
  double mu = 0.0;
  double eta = 0.0;
  double mode = 0.0;
  bool valid = false;
};

struct RingStats {
  std::vector<double> cross_re;
  std::vector<double> x0_power;
  std::vector<int> counts;
};

PowerEstimate estimate_ring_power(const Calib& calib, const RingStats& stats, double t, int cur_side,
                                  int target_ring, int channels, int frames);

struct GrowthDecision {
  int next_h = 0;
  int next_w = 0;
  int next_side = 0;
  double nyquist_power = 0.0;
  double floor_val = 0.0;
  bool grow = false;
};

GrowthDecision choose_next_size(const Calib& calib, const RingStats& stats, double t_cur, double t_next,
                                double delta, int cur_h, int cur_w, int full_h, int full_w, int channels,
                                int frames, bool force_full);

std::vector<Stage> parse_schedule(std::string_view spec, int full_h, int full_w, int steps);

void dct2d_ortho_cpu(const float* src, float* dst, int slices, int h, int w);
void idct2d_ortho_cpu(const float* src, float* dst, int slices, int h, int w);
void init_coarse_cpu(const float* full_noise, float* eps_dct_out, float* coarse_out, int slices, int full_h,
                     int full_w, int h0, int w0);
void expand_and_align_cpu(const float* x_cur, const float* eps_dct, float* x_next, int slices, int full_h,
                          int full_w, int h_cur, int w_cur, int h_next, int w_next, float t_transition);
RingStats ring_stats_cpu(const float* x_t, const float* x0_hat, int slices, int h, int w);

}
