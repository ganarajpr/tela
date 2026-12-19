#pragma once

#include <cstdint>
#include <span>
#include <vector>

namespace recavsr::finish {

struct ContentLight {
  std::uint16_t max_cll_nits = 1000;
  std::uint16_t max_fall_nits = 400;
};

// Annex-B HEVC in, Annex-B HEVC out with a prefix SEI (BT.2020 mastering display, 1000 nits, plus MaxCLL/MaxFALL)
// placed before the first slice of every IRAP picture.
std::vector<std::uint8_t> with_hdr10_sei(std::span<const std::uint8_t> annexb, ContentLight light);

}  // namespace recavsr::finish
