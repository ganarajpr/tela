#include "models/h3/baked_dwd.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <format>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace tela::model {
namespace {

constexpr std::uint64_t k_fnv_offset = 1469598103934665603ull;
constexpr std::uint64_t k_fnv_prime = 1099511628211ull;
constexpr std::uint64_t k_sample_bytes = std::uint64_t(64) << 10;
constexpr int k_sample_count = 16;

void mix(std::uint64_t& h, const void* data, std::size_t bytes) {
  const auto* p = static_cast<const unsigned char*>(data);
  for (std::size_t i = 0; i < bytes; ++i) h = (h ^ p[i]) * k_fnv_prime;
}

std::string content_hash(const std::filesystem::path& path, std::uint64_t size) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open " + path.string());
  std::uint64_t h = k_fnv_offset;
  mix(h, &size, sizeof(size));
  std::array<unsigned char, 8> len{};
  in.read(reinterpret_cast<char*>(len.data()), len.size());
  if (std::size_t(in.gcount()) != len.size()) throw std::runtime_error(path.string() + ": truncated safetensors file");
  std::uint64_t header = 0;
  for (int i = 7; i >= 0; --i) header = (header << 8) | len[std::size_t(i)];
  if (header > size) throw std::runtime_error(path.string() + ": invalid safetensors header length");
  mix(h, len.data(), len.size());
  std::vector<char> buf(std::size_t(std::max<std::uint64_t>(header, k_sample_bytes)));
  in.read(buf.data(), std::streamsize(header));
  mix(h, buf.data(), std::size_t(in.gcount()));
  const std::uint64_t body = 8 + header;
  if (size - body <= k_sample_bytes * k_sample_count) {
    for (std::uint64_t at = body; at < size; at += k_sample_bytes) {
      in.read(buf.data(), std::streamsize(std::min(k_sample_bytes, size - at)));
      mix(h, buf.data(), std::size_t(in.gcount()));
    }
  } else {
    const std::uint64_t span = size - body - k_sample_bytes;
    for (int i = 0; i < k_sample_count; ++i) {
      const std::uint64_t at = body + (span / (k_sample_count - 1)) * std::uint64_t(i);
      in.clear();
      in.seekg(std::streamoff(at));
      in.read(buf.data(), std::streamsize(k_sample_bytes));
      mix(h, buf.data(), std::size_t(in.gcount()));
    }
  }
  return std::format("{:016x}", h);
}

std::string field(std::string_view value, std::string_view key) {
  const std::string needle = std::string(key) + "=";
  std::size_t at = 0;
  while (at <= value.size()) {
    const std::size_t end = std::min(value.find(';', at), value.size());
    const std::string_view part = value.substr(at, end - at);
    if (part.starts_with(needle)) return std::string(part.substr(needle.size()));
    at = end + 1;
  }
  return {};
}

}

BakedDwd describe_adapter(const std::filesystem::path& adapter) {
  std::error_code ec;
  const std::uint64_t size = std::filesystem::file_size(adapter, ec);
  if (ec) throw std::runtime_error("cannot stat DWD adapter " + adapter.string() + ": " + ec.message());
  return {.name = adapter.filename().string(), .size = size, .hash = content_hash(adapter, size)};
}

std::string encode_baked_dwd(const BakedDwd& info) {
  return std::format("name={};size={};hash={}", info.name, info.size, info.hash);
}

std::optional<BakedDwd> parse_baked_dwd(std::string_view value, std::string_view f1_flag, std::string_view rows_flag) {
  if (value.empty()) return std::nullopt;
  BakedDwd out;
  out.name = field(value, "name");
  const std::string size = field(value, "size");
  out.hash = field(value, "hash");
  if (out.name.empty() || size.empty() || out.hash.empty())
    throw std::runtime_error(std::string(k_baked_dwd_key) + ": malformed metadata '" + std::string(value) + "'");
  try {
    out.size = std::stoull(size);
  } catch (const std::exception&) {
    throw std::runtime_error(std::string(k_baked_dwd_key) + ": malformed size in '" + std::string(value) + "'");
  }
  out.has_f1_ref = f1_flag == "true";
  out.is_rows = rows_flag == "1";
  return out;
}

std::optional<BakedDwd> read_baked_dwd(const Safetensors& checkpoint) {
  const auto& meta = checkpoint.metadata();
  const auto it = meta.find(std::string(k_baked_dwd_key));
  if (it == meta.end()) return std::nullopt;
  const auto f1 = meta.find(std::string(k_baked_f1_key));
  const auto rows = meta.find(std::string(k_baked_rows_key));
  return parse_baked_dwd(it->second, f1 == meta.end() ? std::string_view{} : std::string_view(f1->second),
                         rows == meta.end() ? std::string_view{} : std::string_view(rows->second));
}

std::optional<BakedDwd> read_baked_dwd(const std::filesystem::path& checkpoint) {
  return read_baked_dwd(Safetensors(checkpoint));
}

void check_baked_dwd_matches(const BakedDwd& baked, const std::filesystem::path& adapter,
                             const std::filesystem::path& checkpoint) {
  const BakedDwd given = describe_adapter(adapter);
  if (given.size == baked.size && given.hash == baked.hash) return;
  throw std::runtime_error(std::format(
      "{}: DWD adapter mismatch: this checkpoint has '{}' ({} bytes, hash {}) baked into its DiT weights, but --dwd-adapter "
      "is '{}' ({} bytes, hash {}); pass the same adapter, or re-run `tela quantize --dwd-adapter {}` for the adapter you want",
      checkpoint.filename().string(), baked.name, baked.size, baked.hash, given.name, given.size, given.hash,
      given.name));
}

void check_baked_dwd_rows_mode(const BakedDwd& baked, bool rows_requested, bool adapter_given,
                               const std::filesystem::path& checkpoint) {
  const std::string file = checkpoint.filename().string();
  if (baked.is_rows && !adapter_given)
    throw std::runtime_error(file + ": this is a rows bake (its DiT blocks are not folded), so it needs --dwd-adapter " +
                             baked.name + " and --dwd-adapter-rows video[:<a-b>]");
  if (baked.is_rows && !rows_requested)
    throw std::runtime_error(file + ": this is a rows bake (the adapter LoRA is not folded into its blocks), so it must be "
                                    "rendered with --dwd-adapter-rows video[:<a-b>]; for a plain render use a checkpoint "
                                    "made by `tela quantize --dwd-adapter` without --dwd-adapter-rows");
  if (!baked.is_rows && rows_requested)
    throw std::runtime_error(file + ": --dwd-adapter-rows video needs a rows bake (`tela quantize --format nvfp4 --dwd-adapter " +
                             baked.name + " --dwd-adapter-rows video`) or an unquantized INT8/BF16 checkpoint; this NVFP4 "
                                          "checkpoint has the adapter LoRA folded into every block");
}

DwdLoadPlan plan_dwd_load(bool adapter_has_dit_tensors, bool adapter_has_overlay_tensors, bool checkpoint_baked) {
  if (checkpoint_baked) return {};
  return {.fold_adapter = adapter_has_dit_tensors, .overlay_adapter = adapter_has_overlay_tensors};
}

}
