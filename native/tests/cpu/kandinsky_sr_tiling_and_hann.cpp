#include "check.h"

#include "models/kandinsky_sr/pipeline.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace {

using check::error_of;
using check::require;
using namespace h3::models::kandinsky_sr;

void verify_constant_field(int h, int w, int scale, int tile_size, float overlap) {
  const TileGrid g = compute_tile_grid(h, w, scale, tile_size, overlap);
  require(g.crop_h == h * scale && g.crop_w == w * scale, "crop dimensions match h*scale x w*scale");
  require(g.out_h >= g.crop_h && g.out_w >= g.crop_w, "padded out covers crop");
  require(!g.tops.empty() && !g.lefts.empty(), "non-empty tile grid");
  require(g.tops.back() + g.lq_tile == g.padded_h, "last row tile snaps to padded_h");
  require(g.lefts.back() + g.lq_tile == g.padded_w, "last col tile snaps to padded_w");

  const std::size_t out_pix = std::size_t(g.out_h) * std::size_t(g.out_w);
  std::vector<float> acc(out_pix * 3, 0.0f);
  std::vector<float> wt(out_pix, 0.0f);
  const std::vector<float> ones(std::size_t(tile_size) * tile_size * 3, 1.0f);

  for (std::size_t r = 0; r < g.tops.size(); ++r) {
    for (std::size_t c = 0; c < g.lefts.size(); ++c) {
      const bool no_top_ov = (r == 0) || (g.tops[r] >= g.tops[r - 1] + g.lq_tile);
      const bool no_bot_ov = (r + 1 == g.tops.size()) || (g.tops[r] + g.lq_tile <= g.tops[r + 1]);
      const bool no_left_ov = (c == 0) || (g.lefts[c] >= g.lefts[c - 1] + g.lq_tile);
      const bool no_right_ov = (c + 1 == g.lefts.size()) || (g.lefts[c] + g.lq_tile <= g.lefts[c + 1]);
      accumulate_tile_host(ones.data(), tile_size, tile_size, g.tops[r] * scale, g.lefts[c] * scale, no_top_ov,
                           no_bot_ov, no_left_ov, no_right_ov, acc.data(), wt.data(), g.out_h, g.out_w);
    }
  }

  float max_abs = 0.0f;
  for (int y = 0; y < g.crop_h; ++y) {
    for (int x = 0; x < g.crop_w; ++x) {
      const std::size_t p = std::size_t(y) * std::size_t(g.out_w) + std::size_t(x);
      require(wt[p] > 1e-4f, "every output pixel must have positive Hann weight");
      for (int ch = 0; ch < 3; ++ch) {
        const float val = acc[p * 3 + std::size_t(ch)] / wt[p];
        max_abs = std::max(max_abs, std::abs(val - 1.0f));
      }
    }
  }
  require(max_abs < 1e-6f, "constant-field reconstruction error must be < 1e-6");

  std::vector<std::uint8_t> u8(std::size_t(g.crop_h) * g.crop_w * 3, 0);
  finalize_accumulated_rgb_u8(acc.data(), wt.data(), g.out_h, g.out_w, g.crop_h, g.crop_w, u8.data());
  for (std::uint8_t v : u8) require(v == 255u, "constant 1.0 field must finalize to 255");
}

void test_tiling_and_hann() {
  const std::vector<float> w_mid = boundary_aware_hann_1d(64, false, false);
  require(std::abs(w_mid[0]) < 1e-6f && std::abs(w_mid[32] - 1.0f) < 1e-6f, "periodic Hann endpoints/peak");
  const std::vector<float> w_top = boundary_aware_hann_1d(64, true, false);
  for (int i = 0; i < 32; ++i) require(w_top[static_cast<std::size_t>(i)] == 1.0f, "top border clamps first half to 1");
  const std::vector<float> w_bot = boundary_aware_hann_1d(64, false, true);
  for (int i = 32; i < 64; ++i)
    require(w_bot[static_cast<std::size_t>(i)] == 1.0f, "bottom border clamps second half to 1");

  const std::pair<int, int> small_cases[] = {{13, 17}, {128, 96}, {200, 150}};
  for (auto [h, w] : small_cases) {
    for (int scale : {1, 2, 4}) {
      for (float ov : {0.0f, 0.25f, 0.45f}) {
        verify_constant_field(h, w, scale, 128, ov);
      }
    }
  }

  verify_constant_field(1000, 750, 1, 1024, 0.25f);
  verify_constant_field(1024, 1024, 2, 1024, 0.25f);

  const TileGrid g4k = compute_tile_grid(2160, 4096, 2, 1024, 0.25f);
  require(g4k.out_h == 4320 && g4k.out_w == 8192 && g4k.tile_count() > 1, "4K->8K grid geometry");

  require(!error_of([] { (void)compute_tile_grid(10000, 10000, 2, 1024, 0.25f); }).empty(),
          "output exceeding 16384x16384 pixel cap must fail");
  require(!error_of([] { (void)compute_tile_grid(512, 512, 2, 1024, 0.5f); }).empty(),
          "overlap == 0.5 must fail");
}

}

int main() {
  return check::run("kandinsky_sr_tiling_and_hann", [] { test_tiling_and_hann(); });
}
