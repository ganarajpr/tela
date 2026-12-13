#pragma once

#include "models/h3/dit.h"

#include <utility>
#include <vector>

namespace h3::model::spectral {

inline constexpr int k_min_timesteps = 4;

struct RunPlan {
  Config config;
  std::vector<Stage> stages;
  std::vector<float> sigmas;
  int full_h = 0, full_w = 0, steps = 0, channels = 0, frames = 0;
};

void check_request(const Request& request);
RunPlan make_run_plan(const Request& request);
std::pair<int, int> initial_size(const RunPlan& plan);
std::pair<int, int> next_size(const RunPlan& plan, int step, float t_cur, int cur_h, int cur_w,
                              const RingStats* stats);
struct Footprint {
  int slices = 0, full_h = 0, full_w = 0;
  bool active() const noexcept { return slices > 0; }
};

Footprint footprint(const Request& request);
plan::Settings stage_attention(const Request& request, const plan::Settings& planned);

}
