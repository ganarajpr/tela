#pragma once

#include "engine/pipeline.h"

#include <cstdint>
#include <vector>

namespace h3::models::kandinsky_sr {

struct TileGrid {
  int orig_h = 0;
  int orig_w = 0;
  int padded_h = 0;
  int padded_w = 0;
  int out_h = 0;
  int out_w = 0;
  int crop_h = 0;
  int crop_w = 0;
  int scale = 1;
  int tile_size = 1024;
  int lq_tile = 1024;
  int stride = 768;
  std::vector<int> tops;
  std::vector<int> lefts;

  int tile_count() const noexcept { return static_cast<int>(tops.size() * lefts.size()); }
};

std::vector<int> tile_positions(int length, int tile, int stride);
TileGrid compute_tile_grid(int height, int width, int scale, int tile_size, float overlap);
std::vector<float> boundary_aware_hann_1d(int length, bool start_border, bool end_border);
void accumulate_tile_host(const float* tile_rgb_hwc, int tile_h, int tile_w, int top_hr, int left_hr, bool is_top,
                          bool is_bottom, bool is_left, bool is_right, float* acc_rgb_hwc, float* weight_hw, int out_h,
                          int out_w);
void finalize_accumulated_rgb_u8(const float* acc_rgb_hwc, const float* weight_hw, int out_h, int out_w, int crop_h,
                                 int crop_w, std::uint8_t* dst_rgb_u8);

engine::Family family();

}
