#include "models/h3/dit_spectral.h"

#include "core/parse.h"
#include "models/common/sampler.h"
#include "models/h3/kernels/spectral_kernels.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::model::spectral {

namespace {

constexpr float k_min_start_sigma = 0.999f;
constexpr float k_auto_video_scale = 0.65f;
constexpr float k_auto_image_scale = 0.25f;

[[noreturn]] void reject(const std::string& what) { throw std::runtime_error("spectral-trace: " + what); }

int smallest_side_from(const Calib& calib, int side) {
  for (const SideCalib& s : calib.sides)
    if (s.side >= side) return s.side;
  reject("the calibration has no side >= " + std::to_string(side));
}

std::pair<int, int> online_start(const RunPlan& plan) {
  const float scale = plan.config.min_scale > 0.f ? plan.config.min_scale
                      : plan.frames > 1           ? k_auto_video_scale
                                                  : k_auto_image_scale;
  const int full_side = std::min(plan.full_h, plan.full_w);
  const int wanted = std::max(int(std::lround(scale * full_side)), plan.calib.sides.front().side);
  return size_for_side(smallest_side_from(plan.calib, wanted), plan.full_h, plan.full_w);
}

std::pair<int, int> fixed_size_at(const RunPlan& plan, int step) {
  std::pair<int, int> size{plan.stages.front().h, plan.stages.front().w};
  for (const Stage& stage : plan.stages)
    if (stage.step <= step) size = {stage.h, stage.w};
  return size;
}

}

Config resolve_config(Config config, const std::filesystem::path& models_dir, bool has_explicit_models) {
  if (config.mode != Mode::online || !config.calib_path.empty()) return config;
  namespace fs = std::filesystem;
  constexpr const char* k_calib_names[] = {"h3-spectral-calib.json", "h3-spectral-calib-720p.json"};
  std::vector<fs::path> candidates;
  const auto add_dir = [&](const fs::path& dir) {
    for (const char* name : k_calib_names) candidates.push_back(dir / name);
  };
#ifdef TELA_ASSETS_DIR
  add_dir(TELA_ASSETS_DIR);
#endif
  for (const parse::ModelRoot& root : parse::model_search_roots(has_explicit_models ? models_dir : fs::path{}))
    add_dir(root.dir);
  std::error_code ec;
  for (const fs::path& candidate : candidates) {
    if (fs::is_regular_file(candidate, ec)) {
      config.calib_path = candidate;
      return config;
    }
  }
  reject(std::string("--spectral-trace on found no ") + k_calib_names[0] + " in the assets or model roots; pass --spectral-calib <path>");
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
           "); it is incompatible with partial-noise starts");
  if (stage_count(request.sampler) > 1) reject("is incompatible with a multi-stage sampler (res_2s)");
  if (request.stop_after_step > 0) reject("is incompatible with an early stop (--stop-after-step)");
  if (noise_count(request.sampler, request.sigmas) > 0)
    reject("needs a deterministic sampler (euler, piflow, res_multistep or dpmpp_2m), not one that injects step noise");
  const int max_dim = kernels::k_max_spectral_dim;
  if (request.video_t <= 0 || request.video_h % patch || request.video_w % patch || request.video_h > max_dim ||
      request.video_w > max_dim)
    reject("the video latent " + std::to_string(request.video_h) + "x" + std::to_string(request.video_w) +
           " must be even and at most " + std::to_string(max_dim));
  if (ring_capacity(request.video_h, request.video_w) > kernels::k_max_spectral_rings)
    reject("the video latent has too many frequency rings");
}

int ring_capacity(int full_h, int full_w) noexcept {
  return int(std::lround(std::hypot(double(full_h) / 2, double(full_w) / 2))) + 2;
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
  } else {
    if (plan.config.calib_path.empty()) reject("--spectral-trace on needs a calibration file");
    plan.calib = Calib::load_json(plan.config.calib_path);
    if (plan.calib.sides.empty()) reject("the calibration has no sides");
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
  if (stats == nullptr) reject("online growth needs ring statistics");
  const GrowthDecision d = choose_next_size(plan.calib, *stats, double(t_cur), double(plan.sigmas[next]),
                                            double(plan.config.delta), cur_h, cur_w, plan.full_h, plan.full_w,
                                            plan.channels, plan.frames, false);
  return d.grow ? std::pair<int, int>{d.next_h, d.next_w} : std::pair<int, int>{cur_h, cur_w};
}

}
