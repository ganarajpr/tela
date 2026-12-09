#include "models/vidu_s3/timeline.h"

#include "core/parse.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>

namespace h3::vidu_s3 {
namespace {

[[noreturn]] void fail_timeline(std::string_view param, const std::string& msg) {
  throw parse::ValidationError(std::string(param) + ": " + msg, std::string(param));
}

double require_finite_number(std::string_view param, const nlohmann::json& j, const char* what) {
  if (!j.is_number() || j.is_boolean()) fail_timeline(param, std::string(what) + " must be a number");
  const double v = j.get<double>();
  if (!std::isfinite(v)) fail_timeline(param, std::string(what) + " must be finite");
  return v;
}

std::string stringify_prompt_field(const nlohmann::json& v) {
  if (v.is_string()) return v.get<std::string>();
  return v.dump();
}

PromptSegment parse_prompt_item(const nlohmann::json& item, std::size_t idx) {
  const std::string tag = "item " + std::to_string(idx);
  if (item.is_object()) {
    if (item.contains("start") && item.contains("end") && item.contains("prompt")) {
      const double s = require_finite_number("prompt-timeline", item["start"], "start");
      const double e = require_finite_number("prompt-timeline", item["end"], "end");
      return {s, e, stringify_prompt_field(item["prompt"])};
    }
    if (item.contains("time_range")) {
      const auto& tr = item["time_range"];
      if (!tr.is_array() || tr.size() != 2) fail_timeline("prompt-timeline", tag + " time_range must have 2 numbers");
      const double s = require_finite_number("prompt-timeline", tr[0], "time_range[0]");
      const double e = require_finite_number("prompt-timeline", tr[1], "time_range[1]");
      nlohmann::json rest = item;
      rest.erase("time_range");
      std::string text;
      if (rest.size() == 1 && rest.contains("prompt")) {
        text = stringify_prompt_field(rest["prompt"]);
      } else {
        text = rest.dump();
      }
      return {s, e, std::move(text)};
    }
    fail_timeline("prompt-timeline", tag + " needs start/end/prompt or time_range");
  }
  if (item.is_array() && item.size() == 3) {
    const double s = require_finite_number("prompt-timeline", item[0], "start");
    const double e = require_finite_number("prompt-timeline", item[1], "end");
    return {s, e, stringify_prompt_field(item[2])};
  }
  fail_timeline("prompt-timeline", tag + " has unsupported shape");
}

}  // namespace

std::vector<PromptSegment> parse_prompts(std::string_view input, std::optional<double> duration) {
  if (input.size() > k_max_timeline_bytes) fail_timeline("prompt-timeline", "exceeds 1 MiB limit");
  const std::string_view trimmed = parse::trim(input);
  if (trimmed.empty()) fail_timeline("prompt-timeline", "must not be empty");
  if (trimmed.front() == '@') fail_timeline("prompt-timeline", "expected inline text or JSON, not an @file path");

  std::vector<PromptSegment> segments;
  if (trimmed.front() != '[' && trimmed.front() != '{') {
    segments.push_back({0.0, duration.value_or(1.0), std::string(input)});
  } else {
    nlohmann::json data;
    try {
      data = nlohmann::json::parse(trimmed.begin(), trimmed.end());
    } catch (const nlohmann::json::parse_error& e) {
      fail_timeline("prompt-timeline", std::string("invalid JSON: ") + e.what());
    }
    if (data.is_object()) {
      const bool has_time_range = data.contains("time_range");
      const bool has_triplet = data.contains("start") && data.contains("end") && data.contains("prompt");
      if (!has_time_range && !has_triplet) {
        segments.push_back({0.0, duration.value_or(1.0), data.dump()});
      } else {
        segments.push_back(parse_prompt_item(data, 0));
      }
    } else if (data.is_array()) {
      if (data.empty()) fail_timeline("prompt-timeline", "must be a non-empty JSON list");
      segments.reserve(data.size());
      for (std::size_t i = 0; i < data.size(); ++i) segments.push_back(parse_prompt_item(data[i], i));
    } else {
      fail_timeline("prompt-timeline", "must be a non-empty JSON list");
    }
  }

  std::optional<double> prev_end;
  for (std::size_t i = 0; i < segments.size(); ++i) {
    const PromptSegment& seg = segments[i];
    if (!std::isfinite(seg.start) || !std::isfinite(seg.end)) {
      fail_timeline("prompt-timeline", "item " + std::to_string(i) + " has non-finite times");
    }
    if (seg.start < 0.0 || seg.end <= seg.start) {
      fail_timeline("prompt-timeline", "item " + std::to_string(i) + " has invalid range");
    }
    if (prev_end && seg.start < *prev_end - 1e-6) {
      fail_timeline("prompt-timeline", "item " + std::to_string(i) + " overlaps the previous segment");
    }
    prev_end = seg.end;
  }

  if (duration) {
    if (!std::isfinite(*duration) || *duration <= 0.0) fail_timeline("prompt-timeline", "duration must be positive");
    if (segments.back().end < *duration) segments.back().end = *duration;
    std::vector<PromptSegment> clipped;
    for (const PromptSegment& seg : segments) {
      if (seg.start < *duration) clipped.push_back({seg.start, std::min(seg.end, *duration), seg.prompt});
    }
    if (clipped.empty()) fail_timeline("prompt-timeline", "no segment covers requested duration");
    segments = std::move(clipped);
  }
  return segments;
}

std::vector<RefChange> parse_refs(std::string_view input, int sheet_count, std::optional<double> duration) {
  if (input.size() > k_max_timeline_bytes) fail_timeline("ref-timeline", "exceeds 1 MiB limit");
  const std::string_view trimmed = parse::trim(input);
  if (trimmed.empty()) fail_timeline("ref-timeline", "must not be empty");
  if (trimmed.front() == '@') fail_timeline("ref-timeline", "expected inline JSON array, not an @file path");

  nlohmann::json items;
  try {
    items = nlohmann::json::parse(trimmed.begin(), trimmed.end());
  } catch (const nlohmann::json::parse_error& e) {
    fail_timeline("ref-timeline", std::string("invalid JSON: ") + e.what());
  }
  if (!items.is_array()) fail_timeline("ref-timeline", "must be a JSON array");

  std::vector<RefChange> out;
  double prev_start = -1.0;
  for (std::size_t i = 0; i < items.size(); ++i) {
    const auto& item = items[i];
    const std::string tag = "entry " + std::to_string(i);
    if (!item.is_object() || item.size() != 2 || !item.contains("start") || !item.contains("images")) {
      fail_timeline("ref-timeline", tag + " needs exact keys 'start' and 'images'");
    }
    const double start = require_finite_number("ref-timeline", item["start"], "start");
    if (start < 0.0 || start <= prev_start) {
      fail_timeline("ref-timeline", tag + " must have a nonnegative, strictly increasing start time");
    }
    const auto& imgs = item["images"];
    if (!imgs.is_array() || imgs.size() > 3) {
      fail_timeline("ref-timeline", tag + " 'images' must be an array of at most 3 0-based sheet indices");
    }
    std::vector<int> indices;
    indices.reserve(imgs.size());
    for (const auto& entry : imgs) {
      if (!entry.is_number_integer() || entry.is_boolean()) {
        fail_timeline("ref-timeline", tag + " 'images' entries must be 0-based integer sheet indices");
      }
      const std::int64_t idx = entry.get<std::int64_t>();
      if (idx < 0 || idx > std::numeric_limits<int>::max() || (sheet_count >= 0 && idx >= sheet_count)) {
        fail_timeline("ref-timeline", tag + " sheet index " + std::to_string(idx) + " is out of range");
      }
      indices.push_back(static_cast<int>(idx));
    }
    prev_start = start;
    if (!duration || start < *duration) out.push_back({start, std::move(indices)});
  }
  return out;
}

}  // namespace h3::vidu_s3
