#pragma once

#include "core/bump.h"
#include "core/pinned_uploader.h"
#include "core/ring.h"
#include "core/safetensors.h"
#include "nn/ctx.h"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::model {

inline constexpr std::size_t k_linear_align_bytes = 256;

enum class WeightKind : std::uint8_t {
  bf16,
  int8_per_row,
  int8_groupwise,
  w4a8_signmag,
};

inline constexpr std::pair<std::string_view, WeightKind> weight_kind_names[] = {
    {"bf16", WeightKind::bf16},
    {"int8_per_row", WeightKind::int8_per_row},
    {"int8_groupwise", WeightKind::int8_groupwise},
    {"w4a8_signmag", WeightKind::w4a8_signmag},
};

struct LinearLayout {
  WeightKind kind = WeightKind::bf16;
  int rows = 0;
  int cols = 0;
  int group_size = 0;
  int padded_cols = 0;
  int num_ranks = 1;
  bool row_sharded = false;
  bool has_bias = false;
  bool has_inv_smooth = false;
};

struct LinearSlot {
  WeightKind kind = WeightKind::bf16;
  int rows = 0;
  int cols = 0;
  const void* codes = nullptr;
  const float* scale = nullptr;
  const std::uint8_t* group_scale = nullptr;
  const float* channel_scale = nullptr;
  const float* inv_smooth = nullptr;
  const __nv_bfloat16* bias = nullptr;
  int group_size = 0;
  int padded_cols = 0;
  int num_ranks = 1;
  bool row_sharded = false;

  LinearLayout layout() const noexcept {
    return {kind, rows, cols, group_size, padded_cols, num_ranks, row_sharded, bias != nullptr, inv_smooth != nullptr};
  }
};

struct LinearOffs {
  LinearLayout layout{};
  std::size_t codes = 0;
  std::size_t scale = 0;
  std::size_t group_scale = 0;
  std::size_t channel_scale = 0;
  std::size_t inv_smooth = 0;
  std::size_t bias = 0;
  bool use_packed_name = false;
  bool use_qweight_name = false;
  bool use_scale_short = false;
};

std::size_t bump_align_off(Bump& bump, std::size_t bytes, std::size_t align = k_linear_align_bytes);

LinearOffs probe_linear(const Safetensors& st, const std::string& stem, int expected_rows = 0, int expected_cols = 0,
                        bool* any_quant_fallback = nullptr, WeightKind expected_kind = WeightKind::bf16);
void place_linear_offs(Bump& bump, LinearOffs& o, std::size_t align = k_linear_align_bytes);
LinearSlot bind_linear_slot(const std::byte* base, const LinearOffs& o) noexcept;
LinearSlot slice_linear_rows(const LinearSlot& s, int row_begin, int row_count) noexcept;
void collect_linear_slices(const Safetensors& st, const std::string& stem, const LinearOffs& o,
                           std::vector<std::pair<std::size_t, ByteSource>>& out);

void read_f32_vec(const Safetensors& st, PinnedUploader& loader, const std::string& name, std::size_t expected_elems,
                  float add_bias, float* dst);
void upload_layer_direct(PinnedUploader& uploader, const std::vector<Copy>& copies, std::byte* dst_dev,
                         cudaStream_t stream);

LinearSlot place_linear(Bump& bump, const LinearLayout& layout);
std::size_t linear_workspace_bytes(int m, const LinearLayout& layout);
inline std::size_t linear_workspace_bytes(int m, const LinearSlot& slot) {
  return linear_workspace_bytes(m, slot.layout());
}

void linear_forward(const LinearSlot& slot, const __nv_bfloat16* x, int m, __nv_bfloat16* y, void* workspace,
                    cudaStream_t stream);
void linear_forward(nn::Ctx& c, const LinearSlot& slot, nn::Tensor<const __nv_bfloat16> x,
                    nn::Tensor<__nv_bfloat16> y);

}  // namespace tela::model
