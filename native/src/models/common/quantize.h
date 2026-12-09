#pragma once

#include "core/parse.h"
#include "core/safetensors.h"
#include "kernels/linear/calibrate_int4.h"
#include "kernels/linear/linear.h"
#include "lora/lora.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace h3::quant {

enum class Format : std::uint8_t { w4a4, nvfp4 };

struct LinearSpec {
  std::string key;
  std::string full_key;
  int rows = 0;
  int cols = 0;
  int block_idx = 0;
  int rank = 0;
};

struct LayerBounds {
  int max_rows = 0;
  int max_cols = 0;
  int max_rank = 0;
};

LayerBounds layer_bounds(std::span<const LinearSpec> specs);

std::optional<std::string_view> detect_block_prefix(const Safetensors& file, Format format,
                                                    std::string_view probe_layer,
                                                    std::span<const std::string_view> candidate_roots);

bool has_quant_blocks(const Safetensors& file, Format format, std::string_view probe_layer,
                      std::span<const std::string_view> candidate_roots);

struct ActScalesSpec {
  std::string_view primary_filename;
  std::string_view fallback_filename;
  std::string_view model_label;
};

std::filesystem::path resolve_act_scales(const std::filesystem::path& explicit_path,
                                         const std::filesystem::path& checkpoint, const ActScalesSpec& spec,
                                         bool* used_fallback = nullptr,
                                         std::span<const parse::ModelRoot> model_roots = {});

std::string build_cache_key(const std::filesystem::path& checkpoint, const lora::Stack& stack,
                            const std::filesystem::path& act_scales_path,
                            const std::filesystem::path& adapter_overlay, std::string_view tag_override = {},
                            const linear::int4::CalibrateOptions* opts_override = nullptr);

std::string nvfp4_cache_tag(int hadamard, int svd_rank, int schema_version, std::string_view calibration);

std::string build_nvfp4_cache_key(const std::filesystem::path& checkpoint, const lora::Stack& stack,
                                  const std::filesystem::path& act_scales_path,
                                  const std::filesystem::path& adapter_overlay, int hadamard, int svd_rank,
                                  int schema_version, std::string_view calibration);

std::optional<Safetensors> try_open_nvfp4_cache(const std::filesystem::path& cache_path, int expected_hadamard,
                                                std::string_view expected_cache_tag, std::size_t expected_tensors,
                                                std::string_view probe_layer,
                                                std::span<const std::string_view> candidate_roots);

std::size_t sweep_stale_temps(const std::filesystem::path& cache_dir, std::string_view log_tag = "nvfp4") noexcept;

void verify_convrot_256(const Safetensors& st, std::string_view prefix, int cols);
void read_int8_row_scales(const Safetensors& st, std::string_view prefix, int rows, float* dst);

namespace detail {

void unlink_corrupt_cache(std::string_view tag, const std::filesystem::path& cache_path,
                          std::string_view reason) noexcept;
int parse_nvfp4_hadamard(const Safetensors& file, const std::filesystem::path& path);
std::string hash_hessian_manifests(const std::filesystem::path& dir);

}

}
