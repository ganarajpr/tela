#include "check.h"
#include "core/parse.h"
#include "models/common/sampler.h"
#include "models/h3/dit_sampler.h"
#include "models/h3/pack.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

using namespace tela;
using namespace tela::model;

namespace {

std::vector<float> make_shifted_sigmas(int steps, float shift) {
  std::vector<float> out;
  out.reserve(std::size_t(steps) + 1);
  for (int i = 0; i < steps; ++i) {
    const float t = 1.f - float(i) / float(steps);
    out.push_back((shift * t) / (1.f + (shift - 1.f) * t));
  }
  out.push_back(0.f);
  return out;
}

std::vector<float> make_log_uniform_sigmas(int steps, double sigma_start, double sigma_end) {
  std::vector<float> out;
  out.reserve(std::size_t(steps) + 1);
  const double t0 = -std::log(sigma_start);
  const double t1 = -std::log(sigma_end);
  for (int i = 0; i <= steps; ++i) {
    const double t = t0 + (t1 - t0) * (double(i) / double(steps));
    out.push_back(float(std::exp(-t)));
  }
  return out;
}

void check_close(const char* label, double got, double want, double tol) {
  check::require(std::isfinite(got), std::string(label) + " is not finite");
  check::require(std::fabs(got - want) <= tol,
                 std::string(label) + ": got " + std::to_string(got) + ", want " + std::to_string(want) +
                     " (diff=" + std::to_string(std::fabs(got - want)) + ", tol=" + std::to_string(tol) + ")");
}

template <class DenoiserFn>
double integrate_scalar_ode(Sampler sampler, std::span<const float> sigmas, double x0, DenoiserFn&& denoiser,
                            float shift = 3.f, std::span<const double> step_noise = {}) {
  const int steps = int(sigmas.size()) - 1;
  double x = x0;
  double prev1 = 0.0, prev2 = 0.0;
  for (int i = 0; i < steps; ++i) {
    const double d0 = denoiser(x, double(sigmas[i]));
    if (has_substep(sampler, sigmas, i)) {
      const StepCoeffs sc = substep_coeffs(sampler, sigmas, i);
      const double x_mid = double(sc.c_x) * x + double(sc.w0) * d0;
      const double s_mid = double(substep_sigma(sampler, sigmas, i));
      const double d_mid = denoiser(x_mid, s_mid);
      const StepCoeffs c = step_coeffs(sampler, sigmas, i, shift);
      x = double(c.c_x) * x + double(c.w0) * d_mid + double(c.w1) * d0;
    } else {
      const StepCoeffs c = step_coeffs(sampler, sigmas, i, shift);
      double next = c.c_x != 0.f ? double(c.c_x) * x : 0.0;
      if (c.w0 != 0.f) next += double(c.w0) * d0;
      if (c.w1 != 0.f) next += double(c.w1) * prev1;
      if (c.w2 != 0.f) next += double(c.w2) * prev2;
      if (c.c_eps != 0.f && std::size_t(i) < step_noise.size()) next += double(c.c_eps) * step_noise[i];
      x = next;
      if (history_count(sampler) >= 1) {
        if (history_count(sampler) >= 2) prev2 = prev1;
        prev1 = d0;
      }
    }
  }
  return x;
}

double rk4_ode_oracle(double x0, double t0, double t1, int substeps, auto&& denoiser_t) {
  const double h = (t1 - t0) / double(substeps);
  double x = x0;
  for (int i = 0; i < substeps; ++i) {
    const double t = t0 + double(i) * h;
    auto f = [&](double xv, double tv) { return -xv + denoiser_t(xv, tv); };
    const double k1 = f(x, t);
    const double k2 = f(x + 0.5 * h * k1, t + 0.5 * h);
    const double k3 = f(x + 0.5 * h * k2, t + 0.5 * h);
    const double k4 = f(x + h * k3, t + h);
    x += (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
  }
  return x;
}

void check_all_samplers_registry_and_nfe() {
  check::require(std::size(sampler_names) == 11, "expected 11 registered samplers");
  const std::vector<float> s6_zero{1.0f, 0.972973f, 0.923077f, 0.8f, 0.571429f, 0.333333f, 0.0f};
  const std::vector<float> s3_nonzero{1.0f, 0.7f, 0.4f, 0.2f};
  const std::vector<float> s1_zero{1.0f, 0.0f};
  const std::vector<float> s1_nonzero{1.0f, 0.5f};

  for (const auto& [name, smp] : sampler_names) {
    const int st = stage_count(smp);
    check::require(st == (smp == Sampler::res_2s ? 2 : 1), std::string("stage_count mismatch for ") + std::string(name));
    check::require(nfe_count(smp, s6_zero) == (st == 2 ? 11 : 6),
                   std::string("nfe_count(6-step zero) mismatch for ") + std::string(name));
    check::require(nfe_count(smp, s3_nonzero) == (st == 2 ? 6 : 3),
                   std::string("nfe_count(3-step nonzero) mismatch for ") + std::string(name));
    check::require(nfe_count(smp, s1_zero) == 1,
                   std::string("nfe_count(1-step zero) mismatch for ") + std::string(name));
    check::require(nfe_count(smp, s1_nonzero) == st,
                   std::string("nfe_count(1-step nonzero) mismatch for ") + std::string(name));

    const std::vector<EvalPoint> evs = eval_schedule(smp, s6_zero);
    check::require(int(evs.size()) == nfe_count(smp, s6_zero),
                   std::string("eval_schedule size != nfe_count for ") + std::string(name));
    for (std::size_t i = 1; i < evs.size(); ++i)
      check::require(evs[i].sigma < evs[i - 1].sigma,
                     std::string("eval_schedule sigmas must strictly decrease for ") + std::string(name));
  }

  const std::vector<EvalPoint> res2s_evs = eval_schedule(Sampler::res_2s, s6_zero);
  check::require(res2s_evs.size() == 11, "res_2s 6-step zero schedule must have 11 NFEs");
  for (int i = 0; i < 5; ++i) {
    const EvalPoint& e0 = res2s_evs[std::size_t(2 * i)];
    const EvalPoint& e1 = res2s_evs[std::size_t(2 * i + 1)];
    check::require(e0.step == i && e0.stage == 0 && e0.sigma == s6_zero[i] && e0.sigma_next == s6_zero[i + 1],
                   "res_2s stage 0 eval point mismatch");
    const float want_mid = float(std::sqrt(double(s6_zero[i]) * double(s6_zero[i + 1])));
    check::require(e1.step == i && e1.stage == 1 && e1.sigma_next == s6_zero[i + 1],
                   "res_2s stage 1 eval point metadata mismatch");
    check_close("res_2s midpoint sigma", double(e1.sigma), double(want_mid), 1e-6);
  }
  check::require(res2s_evs[10].step == 5 && res2s_evs[10].stage == 0 && res2s_evs[10].sigma == s6_zero[5] &&
                     res2s_evs[10].sigma_next == 0.f,
                 "res_2s terminal sigma=0 step must be single-stage Euler");
}

void check_constant_flow_exactness_all_samplers() {
  const std::vector<float> sigs = make_shifted_sigmas(6, 3.f);
  const double x_star = 1.75;
  const double z0 = -0.85;
  auto const_denoiser = [&](double, double) { return x_star; };

  for (const auto& [name, smp] : sampler_names) {
    if (!needs_step_noise(smp)) {
      const double got_final = integrate_scalar_ode(smp, sigs, z0, const_denoiser, 3.f);
      check_close((std::string(name) + " final x0").c_str(), got_final, x_star, 1e-5);

      const std::vector<float> prefix(sigs.begin(), sigs.begin() + 5);
      const double got_mid = integrate_scalar_ode(smp, prefix, z0, const_denoiser, 3.f);
      const double want_mid = (1.0 - double(prefix.back())) * x_star + double(prefix.back()) * z0;
      check_close((std::string(name) + " intermediate linear path").c_str(), got_mid, want_mid, 1e-4);
    } else {
      constexpr int n_samples = 64;
      const int steps = int(sigs.size()) - 1;
      std::vector<double> xs(n_samples);
      for (int k = 0; k < n_samples; ++k) xs[k] = (k % 2 == 0 ? 1.0 : -1.0) * (0.5 + 0.03 * double(k / 2));
      const double zero_mean_check = std::accumulate(xs.begin(), xs.end(), 0.0) / double(n_samples);
      check_close("initial zero mean", zero_mean_check, 0.0, 1e-12);

      std::vector<double> step_mean(std::size_t(steps), 0.0);
      for (int k = 0; k < n_samples; ++k) {
        std::vector<double> eps(std::size_t(steps - 1));
        for (int s = 0; s < steps - 1; ++s) eps[s] = (k % 2 == 0 ? 1.0 : -1.0) * (0.7 + 0.1 * double((k / 2 + s) % 5));
        const double final_x = integrate_scalar_ode(smp, sigs, xs[k], const_denoiser, 3.f, eps);
        check_close((std::string(name) + " terminal x0").c_str(), final_x, x_star, 1e-5);

        const std::vector<float> prefix(sigs.begin(), sigs.begin() + 4);
        const double mid_x = integrate_scalar_ode(smp, prefix, xs[k], const_denoiser, 3.f, eps);
        step_mean[3] += mid_x / double(n_samples);
      }
      const double want_mean = (1.0 - double(sigs[3])) * x_star;
      check_close((std::string(name) + " stochastic mean preservation").c_str(), step_mean[3], want_mean, 1e-4);
    }
  }
}

void check_res2s_exact_from_step_one() {
  const std::vector<float> single_step{1.0f, 0.25f};
  const double t0 = -std::log(1.0);
  const double t1 = -std::log(0.25);
  const double a = 0.6, b = 1.4, x0 = -0.3;
  auto affine_in_log_sigma = [&](double, double sigma) {
    const double t = -std::log(sigma);
    return a + b * t;
  };
  const double h = t1 - t0;
  const double exact = std::exp(-h) * x0 + a * (1.0 - std::exp(-h)) + b * (t1 - 1.0 - (t0 - 1.0) * std::exp(-h));

  const double got_res2s = integrate_scalar_ode(Sampler::res_2s, single_step, x0, affine_in_log_sigma);
  const double got_euler = integrate_scalar_ode(Sampler::euler, single_step, x0, affine_in_log_sigma);
  const double got_res_ms = integrate_scalar_ode(Sampler::res_multistep, single_step, x0, affine_in_log_sigma);
  check_close("res_2s 1-step exactness on affine log-sigma", got_res2s, exact, 1e-5);
  check::require(std::fabs(got_euler - exact) > 0.2, "euler must exhibit 1st-order error on 1-step affine log-sigma");
  check_close("res_multistep step-0 falls back to euler", got_res_ms, got_euler, 1e-6);

  const std::vector<float> multi_step = make_log_uniform_sigmas(5, 1.0, 0.15);
  const double t_end = -std::log(double(multi_step.back()));
  const double exact_multi =
      std::exp(-t_end) * x0 + a * (1.0 - std::exp(-t_end)) + b * (t_end - 1.0 + std::exp(-t_end));
  const double got_multi_res2s = integrate_scalar_ode(Sampler::res_2s, multi_step, x0, affine_in_log_sigma);
  check_close("res_2s multi-step exactness on affine log-sigma", got_multi_res2s, exact_multi, 1e-5);
}

void check_convergence_orders_on_nonlinear_ode() {
  const double sigma_start = 1.0;
  const double sigma_end = std::exp(-2.0);
  const double x0 = 0.85;
  auto denoiser_t = [](double x, double t) { return 0.25 * x + 0.7 * std::sin(1.7 * t) + 0.4 * std::cos(1.1 * t); };
  auto denoiser_sigma = [&](double x, double sigma) { return denoiser_t(x, -std::log(sigma)); };
  const double exact = rk4_ode_oracle(x0, 0.0, 2.0, 4096, denoiser_t);

  struct OrderSpec {
    Sampler sampler;
    const char* name;
    double min_order;
    double max_order;
  };
  const OrderSpec specs[] = {
      {Sampler::euler, "euler", 0.90, 1.15},
      {Sampler::piflow, "piflow", 0.90, 1.15},
      {Sampler::res_2s, "res_2s", 1.90, 2.15},
      {Sampler::res_multistep, "res_multistep", 1.85, 2.15},
      {Sampler::dpmpp_2m, "dpmpp_2m", 1.85, 2.15},
  };

  double err8_euler = 0.0, err8_res_ms = 0.0, err8_res2s = 0.0;
  for (const OrderSpec& sp : specs) {
    const std::array<int, 4> ns = {8, 16, 32, 64};
    std::array<double, 4> errs{};
    for (std::size_t k = 0; k < ns.size(); ++k) {
      const std::vector<float> sigs = make_log_uniform_sigmas(ns[k], sigma_start, sigma_end);
      const double got = integrate_scalar_ode(sp.sampler, sigs, x0, denoiser_sigma);
      errs[k] = std::fabs(got - exact);
      check::require(errs[k] > 0.0 && std::isfinite(errs[k]), std::string(sp.name) + " error invalid");
    }
    const double order_16_32 = std::log2(errs[1] / errs[2]);
    const double order_32_64 = std::log2(errs[2] / errs[3]);
    std::printf("ode order %-14s err[8]=%.3e err[16]=%.3e err[32]=%.3e err[64]=%.3e p=%.2f/%.2f\n",
                sp.name, errs[0], errs[1], errs[2], errs[3], order_16_32, order_32_64);
    check::require(order_16_32 >= sp.min_order && order_16_32 <= sp.max_order,
                   std::string(sp.name) + " observed order(16->32)=" + std::to_string(order_16_32));
    check::require(order_32_64 >= sp.min_order && order_32_64 <= sp.max_order,
                   std::string(sp.name) + " observed order(32->64)=" + std::to_string(order_32_64));
    if (sp.sampler == Sampler::euler) err8_euler = errs[0];
    if (sp.sampler == Sampler::res_multistep) err8_res_ms = errs[0];
    if (sp.sampler == Sampler::res_2s) err8_res2s = errs[0];
  }
  check::require(err8_res2s < err8_euler * 0.15, "res_2s must beat euler by >6x at 8 steps");
  check::require(err8_res2s < err8_res_ms, "res_2s must beat res_multistep at 8 steps (2nd-order from step 1)");
}

void check_quadratic_sigma_flow_trajectory() {
  const double sigma_start = 1.0, sigma_end = 0.05;
  const double x0 = -0.4;
  auto quad_t = [](double, double t) {
    const double s = std::exp(-t);
    return 1.2 - 0.8 * s + 0.5 * s * s;
  };
  auto quad_sigma = [](double, double s) { return 1.2 - 0.8 * s + 0.5 * s * s; };
  const double exact = rk4_ode_oracle(x0, -std::log(sigma_start), -std::log(sigma_end), 4096, quad_t);

  const std::vector<float> sigs16 = make_log_uniform_sigmas(16, sigma_start, sigma_end);
  const double err_euler = std::fabs(integrate_scalar_ode(Sampler::euler, sigs16, x0, quad_sigma) - exact);
  const double err_res2s = std::fabs(integrate_scalar_ode(Sampler::res_2s, sigs16, x0, quad_sigma) - exact);
  check::require(err_res2s < err_euler * 0.1, "res_2s must beat euler by >10x on quadratic sigma flow at 16 steps");

  std::vector<float> sigs_term = sigs16;
  sigs_term.push_back(0.f);
  const double final_res2s = integrate_scalar_ode(Sampler::res_2s, sigs_term, x0, quad_sigma);
  const double want_term = quad_sigma(0.0, double(sigma_end));
  check_close("res_2s terminal sigma=0 exactness on quadratic flow", final_res2s, want_term, 1e-5);
}

void check_res4lyf_golden_parity_and_small_h() {
  const std::vector<float> sigs = make_shifted_sigmas(5, 3.f);
  struct Res2sGolden {
    int step;
    float s_mid;
    StepCoeffs sub;
    StepCoeffs fin;
  };
  const Res2sGolden res2s_rows[] = {
      {0, 9.607689252e-01f, {9.607689252e-01f, 3.923107478e-02f, 0.f, 0.f, 0.f},
       {9.230769277e-01f, 7.794915121e-02f, -1.026078875e-03f, 0.f, 0.f}},
      {1, 8.690481885e-01f, {9.414688662e-01f, 5.853113376e-02f, 0.f, 0.f, 0.f},
       {8.863636261e-01f, 1.159204414e-01f, -2.284067536e-03f, 0.f, 0.f}},
      {2, 7.385489544e-01f, {9.026709503e-01f, 9.732904971e-02f, 0.f, 0.f, 0.f},
       {8.148148445e-01f, 1.915015547e-01f, -6.316399149e-03f, 0.f, 0.f}},
      {3, 5.345224944e-01f, {8.017837178e-01f, 1.982162822e-01f, 0.f, 0.f, 0.f},
       {6.428571301e-01f, 3.833572680e-01f, -2.621439813e-02f, 0.f, 0.f}},
  };
  for (const Res2sGolden& g : res2s_rows) {
    check_close("res_2s s_mid", double(substep_sigma(Sampler::res_2s, sigs, g.step)), double(g.s_mid), 1e-6);
    const StepCoeffs sub = substep_coeffs(Sampler::res_2s, sigs, g.step);
    check_close("res_2s sub.c_x", double(sub.c_x), double(g.sub.c_x), 1e-6);
    check_close("res_2s sub.w0", double(sub.w0), double(g.sub.w0), 1e-6);
    check::require(sub.w1 == 0.f && sub.w2 == 0.f && sub.c_eps == 0.f, "res_2s sub unused coeffs must be 0");
    const StepCoeffs fin = step_coeffs(Sampler::res_2s, sigs, g.step, 3.f);
    check_close("res_2s fin.c_x", double(fin.c_x), double(g.fin.c_x), 1e-6);
    check_close("res_2s fin.w0", double(fin.w0), double(g.fin.w0), 1e-6);
    check_close("res_2s fin.w1", double(fin.w1), double(g.fin.w1), 1e-6);
    check::require(fin.w2 == 0.f && fin.c_eps == 0.f, "res_2s fin unused coeffs must be 0");
  }
  const StepCoeffs term = step_coeffs(Sampler::res_2s, sigs, 4, 3.f);
  check::require(term.c_x == 0.f && term.w0 == 1.f && term.w1 == 0.f && term.w2 == 0.f && term.c_eps == 0.f,
                 "res_2s terminal step must be exact Euler");

  struct ResMsGolden {
    int step;
    StepCoeffs want;
  };
  const ResMsGolden ms_rows[] = {
      {0, {9.230769277e-01f, 7.692307234e-02f, 0.f, 0.f, 0.f}},
      {1, {8.863636261e-01f, 2.009850670e-01f, -8.734869305e-02f, 0.f, 0.f}},
      {2, {8.148148445e-01f, 3.477446012e-01f, -1.625594457e-01f, 0.f, 0.f}},
      {3, {6.428571301e-01f, 7.706791388e-01f, -4.135362689e-01f, 0.f, 0.f}},
  };
  for (const ResMsGolden& g : ms_rows) {
    const StepCoeffs got = step_coeffs(Sampler::res_multistep, sigs, g.step, 3.f);
    check_close("res_multistep c_x", double(got.c_x), double(g.want.c_x), 1e-6);
    check_close("res_multistep w0", double(got.w0), double(g.want.w0), 1e-6);
    check_close("res_multistep w1", double(got.w1), double(g.want.w1), 1e-6);
  }

  for (const float eps_h : {1e-3f, 1e-5f, 1e-6f}) {
    const std::vector<float> tiny{0.5f, 0.5f * std::exp(-eps_h), 0.f};
    const StepCoeffs c = step_coeffs(Sampler::res_2s, tiny, 0);
    check::require(std::isfinite(c.c_x) && std::isfinite(c.w0) && std::isfinite(c.w1),
                   "res_2s tiny-h coeffs must be finite");
    check_close("res_2s tiny-h partition of unity", double(c.c_x) + double(c.w0) + double(c.w1), 1.0, 1e-6);
    check::require(std::fabs(c.w1) < std::fabs(c.w0), "res_2s tiny-h must approach midpoint weight w1 -> 0");
  }
}

void check_guards_and_interactions() {
  const std::vector<float> bad_inc{0.5f, 0.6f, 0.0f};
  const std::vector<float> bad_eq{0.5f, 0.5f, 0.0f};
  const std::vector<float> valid{1.0f, 0.5f, 0.0f};
  check::require(!check::error_of([&] { (void)step_coeffs(Sampler::res_2s, bad_inc, 0); }).empty(),
                 "res_2s must reject increasing sigmas");
  check::require(!check::error_of([&] { (void)step_coeffs(Sampler::res_2s, bad_eq, 0); }).empty(),
                 "res_2s must reject equal sigmas");
  check::require(!check::error_of([&] { (void)substep_sigma(Sampler::res_2s, valid, 1); }).empty(),
                 "res_2s substep_sigma must reject terminal sigma=0 step");
  check::require(!check::error_of([&] { (void)substep_sigma(Sampler::euler, valid, 0); }).empty(),
                 "substep_sigma must reject single-stage sampler");
  check::require(!check::error_of([&] { (void)substep_coeffs(Sampler::res_multistep, valid, 0); }).empty(),
                 "substep_coeffs must reject single-stage sampler");

  Request req;
  req.sampler = Sampler::res_2s;
  plan::Settings tea{};
  tea.step_cache = plan::StepCache::tea;
  tea.variant = plan::Variant::spark;
  tea.ref_cache = plan::RefCache::on;
  const plan::Settings tea_eff = effective_step_attention(req, tea, false);
  check::require(tea_eff.step_cache == plan::StepCache::off, "res_2s must disable tea step_cache");
  check::require(tea_eff.variant == plan::Variant::spark && tea_eff.ref_cache == plan::RefCache::on,
                 "res_2s must preserve spark and ref_cache");

  plan::Settings taylor{};
  taylor.step_cache = plan::StepCache::taylor;
  check::require(effective_step_attention(req, taylor, false).step_cache == plan::StepCache::off,
                 "res_2s must disable taylor step_cache");

  plan::Settings reuse{};
  reuse.step_cache = plan::StepCache::reuse;
  reuse.reuse_blocks = 30;
  const plan::Settings reuse_eff = effective_step_attention(req, reuse, false);
  check::require(reuse_eff.step_cache == plan::StepCache::reuse && reuse_eff.reuse_blocks == 30,
                 "res_2s must preserve block-level reuse cache");

  req.sampler = Sampler::euler;
  check::require(effective_step_attention(req, tea, false).step_cache == plan::StepCache::tea,
                 "single-stage sampler must keep tea step_cache");

  engine::Geometry g{};
  g.video_t = 37;
  g.audio_t = 200;
  engine::WindowPlan win;
  win.window_t = 22;
  win.windows.resize(2);
  for (const engine::WindowBlendMode m : {engine::WindowBlendMode::auto_, engine::WindowBlendMode::average,
                                          engine::WindowBlendMode::pin, engine::WindowBlendMode::warmup}) {
    const std::string err = check::error_of([&] {
      engine::check_render_compat(g, win,
                                  {.audio_mode = engine::AudioMode::generate,
                                   .sampler = Sampler::res_2s,
                                   .window_blend = {m, m == engine::WindowBlendMode::warmup ? 3 : 0, 0},
                                   .steps = 6});
    });
    check::require(err.empty(), "res_2s must be allowed on all window_blend modes, got: " + err);
  }
}

}

int main() {
  return check::run("sampler_oracle", [] {
    check_all_samplers_registry_and_nfe();
    check_constant_flow_exactness_all_samplers();
    check_res2s_exact_from_step_one();
    check_convergence_orders_on_nonlinear_ode();
    check_quadratic_sigma_flow_trajectory();
    check_res4lyf_golden_parity_and_small_h();
    check_guards_and_interactions();
  });
}
