#include "models/h3/dit_spectral.h"

#include "models/common/sampler.h"
#include "models/h3/kernels/spectral_kernels.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace h3::model::spectral {

namespace {

constexpr float k_min_start_sigma = 0.999f;
constexpr float k_auto_min_scale = 0.65f;

[[noreturn]] void reject(const std::string& what) { throw std::runtime_error("spectral: " + what); }

std::pair<int, int> online_start(const RunPlan& plan) {
  const float scale = plan.config.min_scale > 0.f ? plan.config.min_scale : k_auto_min_scale;
  const int full_side = std::min(plan.full_h, plan.full_w);
  return size_for_side(int(std::lround(scale * full_side)), plan.full_h, plan.full_w);
}

std::pair<int, int> fixed_size_at(const RunPlan& plan, int step) {
  std::pair<int, int> size{plan.stages.front().h, plan.stages.front().w};
  for (const Stage& stage : plan.stages)
    if (stage.step <= step) size = {stage.h, stage.w};
  return size;
}

}

void check_request(const Request& request) {
  if (!request.spectral.active()) return;
  if (!request.mask_video.empty()) reject("is incompatible with a video mask (inpainting)");
  if (request.diff_diffusion) reject("is incompatible with diff-diffusion");
  if (!request.extra_layouts.empty()) reject("is incompatible with windowed mode");
  if (request.layout_no_kf.rows > 0) reject("is incompatible with keyframe-until");
  if (request.sigmas.size() < 2) reject("needs at least one denoise step");
  if (request.sigmas.front() < k_min_start_sigma)
    reject("needs a pure-noise start (the first sigma is " + std::to_string(request.sigmas.front()) +
           "); it is incompatible with --init-latent / partial-noise starts");
  if (!supports_spectral_trace(request.sampler))
    reject("needs a supported single-stage sampler (lcm, euler, piflow, res_multistep or dpmpp_2m)");
  const int max_dim = kernels::k_max_spectral_dim;
  if (request.video_t <= 0 || request.video_h % patch || request.video_w % patch || request.video_h > max_dim ||
      request.video_w > max_dim)
    reject("the video latent " + std::to_string(request.video_h) + "x" + std::to_string(request.video_w) +
           " must be even and at most " + std::to_string(max_dim));
  if (ring_capacity(request.video_h, request.video_w) > kernels::k_max_spectral_rings)
    reject("the video latent has too many frequency rings");
}

RunPlan make_run_plan(const Request& request) {
  check_request(request);
  RunPlan plan;
  plan.config = request.spectral;
  plan.sigmas = request.sigmas;
  plan.full_h = request.video_h, plan.full_w = request.video_w;
  plan.steps = int(request.sigmas.size()) - 1;
  plan.channels = latent_channels, plan.frames = request.video_t;
  if (plan.config.mode == Mode::fixed) {
    plan.stages = parse_schedule(plan.config.schedule_spec, plan.full_h, plan.full_w, plan.steps);
    if (plan.stages.front().step != 0) reject("the fixed schedule must start at step 0");
  }
  return plan;
}

std::pair<int, int> initial_size(const RunPlan& plan) {
  if (plan.steps <= 1) return {plan.full_h, plan.full_w};
  return plan.config.mode == Mode::fixed ? fixed_size_at(plan, 0) : online_start(plan);
}

std::pair<int, int> next_size(const RunPlan& plan, int step, float t_cur, int cur_h, int cur_w,
                              const RingStats* stats) {
  const int next = step + 1;
  const std::pair<int, int> full{plan.full_h, plan.full_w};
  if (next >= plan.steps - 1) return full;
  if (plan.config.mode == Mode::fixed) {
    const auto [h, w] = fixed_size_at(plan, next);
    return {std::max(h, cur_h), std::max(w, cur_w)};
  }
  const GrowthDecision d = choose_next_size(stats, double(t_cur), double(plan.sigmas[std::size_t(next) + 1]),
                                            double(plan.config.delta), cur_h, cur_w, plan.full_h, plan.full_w,
                                            plan.channels, plan.frames);
  return {d.next_h, d.next_w};
}

Footprint footprint(const Request& request) {
  if (!request.spectral.active()) return {};
  check_request(request);
  return {latent_channels * request.video_t, request.video_h, request.video_w};
}

plan::Settings stage_attention(const Request& request, const plan::Settings& planned) {
  plan::Settings out = planned;
  if (!request.spectral.active() || out.variant != plan::Variant::spark) return out;
  const bool is_dense_only =
      plan::scratch_bytes(out, request.layout.plan, heads) == 0 ||
      (request.has_cfg() && plan::scratch_bytes(out, request.layout_uncond.plan, heads) == 0);
  if (is_dense_only) out.variant = plan::Variant::dense;
  return out;
}

}
