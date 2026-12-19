#pragma once

#include "core/safetensors.h"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

namespace tela::model {

inline constexpr std::string_view k_baked_dwd_key = "tela.baked_dwd_adapter";
inline constexpr std::string_view k_baked_f1_key = "tela.baked_f1_ref";
inline constexpr std::string_view k_baked_f1_prefix = "tela_f1_ref.";
inline constexpr std::string_view k_baked_rows_key = "tela.baked_dwd_rows";
inline constexpr std::string_view k_baked_rows_prefix = "tela_rows_base.";

struct BakedDwd {
  std::string name;
  std::uint64_t size = 0;
  std::string hash;
  bool has_f1_ref = false;
  bool is_rows = false;
};

BakedDwd describe_adapter(const std::filesystem::path& adapter);
std::string encode_baked_dwd(const BakedDwd& info);
std::optional<BakedDwd> parse_baked_dwd(std::string_view value, std::string_view f1_flag = {},
                                        std::string_view rows_flag = {});
std::optional<BakedDwd> read_baked_dwd(const Safetensors& checkpoint);
std::optional<BakedDwd> read_baked_dwd(const std::filesystem::path& checkpoint);
void check_baked_dwd_matches(const BakedDwd& baked, const std::filesystem::path& adapter,
                             const std::filesystem::path& checkpoint);

void check_baked_dwd_rows_mode(const BakedDwd& baked, bool rows_requested, bool adapter_given,
                               const std::filesystem::path& checkpoint);

struct DwdLoadPlan {
  bool fold_adapter = false;
  bool overlay_adapter = false;
};

DwdLoadPlan plan_dwd_load(bool adapter_has_dit_tensors, bool adapter_has_overlay_tensors, bool checkpoint_baked);

}
