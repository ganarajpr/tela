#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

namespace h3::vidu_s3::kernels {

enum class RopeMode : std::uint8_t { exp2, pow, exp };
enum class RotaryMode : std::uint8_t { fp32, fp32_fma, bf16 };

struct Grid3D {
  int frames = 0;
  int height = 0;
  int width = 0;
};

constexpr int k_max_rope_grids = 16;

struct GridList {
  Grid3D items[k_max_rope_grids]{};
  int count = 0;
};

struct RotaryArgs {
  const __nv_bfloat16* in = nullptr;
  __nv_bfloat16* out = nullptr;
  const float* cos = nullptr;
  const float* sin = nullptr;
  int tokens = 0;
  int heads = 0;
  int head_dim = 0;
  long long in_row_stride = 0;
  long long in_head_stride = 0;
  long long out_row_stride = 0;
  long long out_head_stride = 0;
  int widths[3] = {0, 0, 0};
  int axis_count = 1;
  bool broadcast = false;
  RotaryMode mode = RotaryMode::fp32;
};

struct QkNormRopeArgs {
  const __nv_bfloat16* in = nullptr;
  __nv_bfloat16* out = nullptr;
  const __nv_bfloat16* weight = nullptr;
  const float* cos = nullptr;
  const float* sin = nullptr;
  int tokens = 0;
  int heads = 0;
  int head_dim = 0;
  long long in_row_stride = 0;
  long long in_head_stride = 0;
  long long out_row_stride = 0;
  long long out_head_stride = 0;
  int widths[3] = {0, 0, 0};
  int axis_count = 1;
  float eps = 1e-6f;
  bool broadcast = false;
  bool fused = false;
};

struct HeadRmsNormArgs {
  const __nv_bfloat16* in = nullptr;
  __nv_bfloat16* out = nullptr;
  const __nv_bfloat16* weight = nullptr;
  int tokens = 0;
  int heads = 0;
  int head_dim = 0;
  long long in_row_stride = 0;
  long long in_head_stride = 0;
  long long out_row_stride = 0;
  long long out_head_stride = 0;
  float eps = 1e-6f;
  bool weight_in_bf16 = false;
};

struct SplitQkvNormArgs {
  const __nv_bfloat16* qkv = nullptr;
  const __nv_bfloat16* q_weight = nullptr;
  const __nv_bfloat16* k_weight = nullptr;
  __nv_bfloat16* q_out = nullptr;
  __nv_bfloat16* k_out = nullptr;
  __nv_bfloat16* v_out = nullptr;
  int tokens = 0;
  int heads = 0;
  int head_dim = 0;
  float eps = 1e-6f;
  bool weight_in_bf16 = false;
};

static_assert(std::is_trivially_copyable_v<Grid3D>);
static_assert(std::is_trivially_copyable_v<GridList>);
static_assert(std::is_trivially_copyable_v<RotaryArgs>);
static_assert(std::is_trivially_copyable_v<QkNormRopeArgs>);
static_assert(std::is_trivially_copyable_v<HeadRmsNormArgs>);
static_assert(std::is_trivially_copyable_v<SplitQkvNormArgs>);

void build_video_phases(const GridList& grids, int start_frame, int head_dim, RopeMode mode, bool pinned,
                        float* cos_out, float* sin_out, cudaStream_t stream);

void build_temporal_phases(int start, int length, int rotary_dim, RopeMode mode, float interpolation,
                           bool quantize_bf16, float* cos_out, float* sin_out, cudaStream_t stream);

void apply_rotary(const RotaryArgs& args, cudaStream_t stream);

void qk_norm_rope_fp32(const QkNormRopeArgs& args, cudaStream_t stream);

void rms_norm_heads(const HeadRmsNormArgs& args, cudaStream_t stream);

void extract_v_interleaved_bf16(const __nv_bfloat16* qkv, __nv_bfloat16* v_out, int tokens, int heads, int head_dim,
                                cudaStream_t stream);

void split_qkv_norm_v_extract(const SplitQkvNormArgs& args, cudaStream_t stream);

void add_r_embed(__nv_bfloat16* x, const __nv_bfloat16* table, const std::int32_t* token_ids, int fixed_id,
                 int tokens, int heads, int head_dim, long long row_stride, long long head_stride,
                 cudaStream_t stream);

void adaln4_modulate(const __nv_bfloat16* x, const __nv_bfloat16* scale, int rows, int hidden, float eps,
                     __nv_bfloat16* out, cudaStream_t stream);

void adaln4_residual(__nv_bfloat16* residual, const __nv_bfloat16* x, const __nv_bfloat16* gate, int rows,
                     int hidden, float eps, cudaStream_t stream, __nv_bfloat16* out = nullptr);

void refiner_affine(const __nv_bfloat16* x, const float* modulation, const __nv_bfloat16* residual,
                    const std::int32_t* selector, int rows, int hidden, float eps, __nv_bfloat16* out,
                    cudaStream_t stream);

}  // namespace h3::vidu_s3::kernels
