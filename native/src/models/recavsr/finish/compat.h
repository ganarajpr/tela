#pragma once

#include "core/check.h"
#include "core/os.h"
#include <filesystem>
#include <string>
#include <string_view>

// The h3-namespace fork spells the core namespace `h3` and the check macro `H3_CHECK`.
#ifdef H3_CHECK
#ifndef TELA_CHECK
#define TELA_CHECK H3_CHECK
#endif
namespace tela = ::h3;
#endif

namespace recavsr::finish {
namespace gpu = ::tela::gpu;
namespace os = ::tela::os;

inline std::string utf8_from_path(const std::filesystem::path& p) {
  const std::u8string u = p.u8string();
  return std::string(u.begin(), u.end());
}

inline std::filesystem::path path_from_utf8(std::string_view s) { return std::filesystem::path(std::u8string(s.begin(), s.end())); }
}  // namespace recavsr::finish
