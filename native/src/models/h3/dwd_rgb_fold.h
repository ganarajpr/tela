#pragma once

#if defined(__CUDACC__)
#define TELA_DWD_FOLD_FN __host__ __device__ inline
#else
#define TELA_DWD_FOLD_FN inline
#endif

namespace tela::model {

inline constexpr float k_dwd_fold_contrast_min = 0.2f, k_dwd_fold_contrast_max = 2.0f;
inline constexpr float k_dwd_fold_lift_min = -0.5f, k_dwd_fold_lift_max = 0.5f;
inline constexpr float k_dwd_fold_sat_min = 0.0f, k_dwd_fold_sat_max = 2.0f;

struct DwdRgbFold {
  float contrast = 1.0f;
  float lift = 0.0f;
  float sat = 1.0f;

  constexpr bool is_identity() const noexcept { return contrast == 1.0f && lift == 0.0f && sat == 1.0f; }
  constexpr bool operator==(const DwdRgbFold&) const noexcept = default;
};

TELA_DWD_FOLD_FN void fold_rgb(float& r, float& g, float& b, float contrast, float lift, float sat) {
  constexpr float lr = 0.2126f, lg = 0.7152f, lb = 0.0722f;
  const float dr = r - 0.5f, dg = g - 0.5f, db = b - 0.5f;
  const float luma = lr * dr + lg * dg + lb * db;
  const float k = 1.0f - sat;
  r = contrast * (sat * dr + k * luma) + 0.5f + lift;
  g = contrast * (sat * dg + k * luma) + 0.5f + lift;
  b = contrast * (sat * db + k * luma) + 0.5f + lift;
}

}
