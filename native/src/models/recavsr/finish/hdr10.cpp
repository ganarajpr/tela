#include "models/recavsr/finish/hdr10.h"

#include <array>
#include <cstddef>

namespace recavsr::finish {

namespace {

constexpr int k_nal_irap_first = 16;
constexpr int k_nal_irap_last = 21;
constexpr std::uint8_t k_sei_prefix_header[2] = {39 << 1, 1};
constexpr std::uint8_t k_sei_mastering_display = 137;
constexpr std::uint8_t k_sei_content_light = 144;

void put_u16(std::vector<std::uint8_t>& out, unsigned v) {
  out.push_back(std::uint8_t(v >> 8));
  out.push_back(std::uint8_t(v));
}

void put_u32(std::vector<std::uint8_t>& out, std::uint32_t v) {
  put_u16(out, v >> 16);
  put_u16(out, v & 0xFFFF);
}

std::vector<std::uint8_t> sei_nal(ContentLight light) {
  std::vector<std::uint8_t> body = {k_sei_mastering_display, 24};
  for (unsigned v : {13250u, 34500u, 7500u, 3000u, 34000u, 16000u, 15635u, 16450u}) put_u16(body, v);
  put_u32(body, 10'000'000);
  put_u32(body, 1);
  body.insert(body.end(), {k_sei_content_light, 4});
  put_u16(body, light.max_cll_nits);
  put_u16(body, light.max_fall_nits);
  body.push_back(0x80);

  std::vector<std::uint8_t> nal = {0, 0, 0, 1, k_sei_prefix_header[0], k_sei_prefix_header[1]};
  int zeros = 0;
  for (std::uint8_t b : body) {
    if (zeros >= 2 && b <= 3) {
      nal.push_back(3);
      zeros = 0;
    }
    nal.push_back(b);
    zeros = b == 0 ? zeros + 1 : 0;
  }
  return nal;
}

bool starts_nal(std::span<const std::uint8_t> s, std::size_t i) { return i + 3 <= s.size() && s[i] == 0 && s[i + 1] == 0 && s[i + 2] == 1; }

}  // namespace

std::vector<std::uint8_t> with_hdr10_sei(std::span<const std::uint8_t> in, ContentLight light) {
  const std::vector<std::uint8_t> sei = sei_nal(light);
  std::vector<std::uint8_t> out;
  out.reserve(in.size() + 4096);
  std::size_t copied = 0;
  for (std::size_t i = 0; i + 3 <= in.size();) {
    if (!starts_nal(in, i)) {
      ++i;
      continue;
    }
    const std::size_t header = i + 3;
    if (header + 3 > in.size()) break;
    const int type = (in[header] >> 1) & 0x3F;
    const bool first_slice = (in[header + 2] & 0x80) != 0;
    if (type >= k_nal_irap_first && type <= k_nal_irap_last && first_slice) {
      std::size_t start = i;
      if (start > 0 && in[start - 1] == 0) --start;
      out.insert(out.end(), in.begin() + std::ptrdiff_t(copied), in.begin() + std::ptrdiff_t(start));
      out.insert(out.end(), sei.begin(), sei.end());
      copied = start;
    }
    i = header;
  }
  out.insert(out.end(), in.begin() + std::ptrdiff_t(copied), in.end());
  return out;
}

}  // namespace recavsr::finish
