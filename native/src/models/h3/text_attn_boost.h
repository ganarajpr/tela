#pragma once

#include <cstdint>

namespace tela::model {

inline constexpr int k_text_boost_blocks = 50;

struct TextAttnBoost {
  std::uint64_t blocks = 0;
  float k_scale = 1.f, v_scale = 1.f;
  double sigma_min = 0.85;

  bool active() const noexcept { return blocks != 0 && (k_scale != 1.f || v_scale != 1.f); }
  bool at_sigma(float sigma) const noexcept { return active() && double(sigma) >= sigma_min; }
  bool covers(int block) const noexcept { return block >= 0 && block < k_text_boost_blocks && ((blocks >> block) & 1u); }
};

}
