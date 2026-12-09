#include "check.h"

#include "core/safetensors.h"
#include "models/common/quantize.h"

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
using check::error_of;
using check::require;
using namespace h3;

struct TempDir {
  fs::path dir;
  explicit TempDir(const char* name) {
    dir = fs::temp_directory_path() /
          (std::string("tela_test_") + name + "_" +
           std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
};

struct TensorBuf {
  std::string name;
  Dtype dtype;
  std::vector<std::int64_t> shape;
  std::vector<std::byte> bytes;
};

void write_pack(const fs::path& path, const std::vector<TensorBuf>& bufs) {
  std::vector<std::pair<std::string, TensorView>> views;
  for (const TensorBuf& b : bufs)
    views.emplace_back(b.name, TensorView{b.dtype, b.shape, b.bytes.data(), b.bytes.size()});
  write_safetensors(path, views);
}

TensorBuf u8_buf(std::string name, std::string_view s) {
  std::vector<std::byte> b(s.size());
  std::memcpy(b.data(), s.data(), s.size());
  return {std::move(name), Dtype::u8, {static_cast<std::int64_t>(s.size())}, std::move(b)};
}

TensorBuf f32_buf(std::string name, std::vector<std::int64_t> shape, const std::vector<float>& vals) {
  std::vector<std::byte> b(vals.size() * sizeof(float));
  std::memcpy(b.data(), vals.data(), b.size());
  return {std::move(name), Dtype::f32, std::move(shape), std::move(b)};
}

void test_convrot_ssot() {
  TempDir td("convrot_ssot");

  {
    const fs::path p = td.dir / "valid_reordered.safetensors";
    write_pack(p, {
                      u8_buf("layer.comfy_quant",
                             R"({"convrot_groupsize": 256, "convrot": true, "format": "int8_tensorwise"})"),
                  });
    const Safetensors st(p);
    quant::verify_convrot_256(st, "layer", 2560);
    require(!error_of([&] { quant::verify_convrot_256(st, "layer", 300); }).empty(), "cols % 256 != 0 must fail");
  }

  {
    const fs::path p = td.dir / "bad_variants.safetensors";
    write_pack(
        p,
        {
            u8_buf("w4a8.comfy_quant", R"({"format":"asym_w4a8_int8","convrot":true,"convrot_groupsize":256})"),
            u8_buf("no_rot.comfy_quant", R"({"format":"int8_tensorwise","convrot":false,"convrot_groupsize":256})"),
            u8_buf("bad_gs.comfy_quant", R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":128})"),
            u8_buf("bad_json.comfy_quant", "{not json"),
            u8_buf("huge.comfy_quant", std::string(5000, ' ')),
        });
    const Safetensors st(p);
    const std::string w4a8_err = error_of([&] { quant::verify_convrot_256(st, "w4a8", 256); });
    require(w4a8_err.find("asym_w4a8_int8") != std::string::npos, "asym_w4a8_int8 must produce explicit error");
    require(!error_of([&] { quant::verify_convrot_256(st, "no_rot", 256); }).empty(), "convrot=false must fail");
    require(!error_of([&] { quant::verify_convrot_256(st, "bad_gs", 256); }).empty(), "groupsize=128 must fail");
    require(!error_of([&] { quant::verify_convrot_256(st, "bad_json", 256); }).empty(), "invalid JSON must fail");
    require(!error_of([&] { quant::verify_convrot_256(st, "huge", 256); }).empty(), ">4096 bytes must fail");
  }

  {
    const fs::path p = td.dir / "scales.safetensors";
    constexpr int k_d = 4;
    write_pack(
        p, {
               f32_buf("s0.weight_scale", {}, {0.25f}),
               f32_buf("s1.weight_scale", {1}, {0.5f}),
               f32_buf("s11.weight_scale", {1, 1}, {0.75f}),
               f32_buf("r1d.weight_scale", {k_d}, {0.1f, 0.2f, 0.3f, 0.4f}),
               f32_buf("r2d.weight_scale", {k_d, 1}, {1.1f, 1.2f, 1.3f, 1.4f}),
               f32_buf("bad_zero.weight_scale", {1}, {0.0f}),
               f32_buf("bad_neg.weight_scale", {k_d, 1}, {1.0f, -0.5f, 1.0f, 1.0f}),
               f32_buf("bad_nan.weight_scale", {1}, {std::numeric_limits<float>::quiet_NaN()}),
               f32_buf("bad_inf.weight_scale", {1}, {std::numeric_limits<float>::infinity()}),
           });
    const Safetensors st(p);

    std::vector<float> fused(3 * k_d, 0.0f);
    quant::read_int8_row_scales(st, "s0", k_d, fused.data());
    quant::read_int8_row_scales(st, "s1", k_d, fused.data() + k_d);
    quant::read_int8_row_scales(st, "r2d", k_d, fused.data() + 2 * k_d);
    for (int i = 0; i < k_d; ++i) {
      require(std::abs(fused[static_cast<std::size_t>(i)] - 0.25f) < 1e-7f, "scalar 0D expansion");
      require(std::abs(fused[static_cast<std::size_t>(k_d + i)] - 0.5f) < 1e-7f, "scalar {1} expansion");
      require(std::abs(fused[static_cast<std::size_t>(2 * k_d + i)] - (1.1f + 0.1f * float(i))) < 1e-6f,
              "rowwise {D,1} read");
    }

    std::vector<float> tmp(k_d, 0.0f);
    quant::read_int8_row_scales(st, "s11", k_d, tmp.data());
    for (float v : tmp) require(std::abs(v - 0.75f) < 1e-7f, "scalar {1,1} expansion");
    quant::read_int8_row_scales(st, "r1d", k_d, tmp.data());
    for (int i = 0; i < k_d; ++i) require(std::abs(tmp[static_cast<std::size_t>(i)] - 0.1f * float(i + 1)) < 1e-6f,
                                          "rowwise {D} read");

    require(!error_of([&] { quant::read_int8_row_scales(st, "bad_zero", k_d, tmp.data()); }).empty(), "0 scale fails");
    require(!error_of([&] { quant::read_int8_row_scales(st, "bad_neg", k_d, tmp.data()); }).empty(), "<0 scale fails");
    require(!error_of([&] { quant::read_int8_row_scales(st, "bad_nan", k_d, tmp.data()); }).empty(), "NaN scale fails");
    require(!error_of([&] { quant::read_int8_row_scales(st, "bad_inf", k_d, tmp.data()); }).empty(), "Inf scale fails");
  }
}

}

int main() {
  return check::run("convrot_quant_ssot", [] { test_convrot_ssot(); });
}
