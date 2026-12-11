#pragma once

#include "models/h3/dit.h"

#include <filesystem>
#include <utility>
#include <vector>

namespace tela::model::spectral {

struct RunPlan {
  Config config;
  Calib calib;
  std::vector<Stage> stages;
  std::vector<float> sigmas;
  int full_h = 0, full_w = 0, steps = 0, channels = 0, frames = 0;
};

Config resolve_config(Config config, const std::filesystem::path& models_dir, bool has_explicit_models);
void check_request(const Request& request);
RunPlan make_run_plan(const Request& request);
std::pair<int, int> initial_size(const RunPlan& plan);
std::pair<int, int> next_size(const RunPlan& plan, int step, float t_cur, int cur_h, int cur_w,
                              const RingStats* stats);
int ring_capacity(int full_h, int full_w) noexcept;

}
