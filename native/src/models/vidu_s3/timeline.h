#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace h3::vidu_s3 {

inline constexpr std::size_t k_max_timeline_bytes = std::size_t(1) << 20;

struct PromptSegment {
  double start = 0.0;
  double end = 0.0;
  std::string prompt;
};

struct RefChange {
  double start = 0.0;
  std::vector<int> sheet_indices;
};

std::vector<PromptSegment> parse_prompts(std::string_view input,
                                         std::optional<double> duration = std::nullopt);

std::vector<RefChange> parse_refs(std::string_view input, int sheet_count = -1,
                                  std::optional<double> duration = std::nullopt);

}  // namespace h3::vidu_s3
