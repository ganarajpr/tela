#include "core/cuda_raii.h"
#include "engine/engine_internal.h"
#include "kernels/linear/nvfp4_format.h"
#include "models/h3/codecopsd.h"
#include "models/h3/pipeline.h"
#include "models/h3/refmod.h"
#include "models/qwen3vl/qwen3vl.h"
#include "models/t5gemma/t5gemma.h"
#include "models/vidu_s3/pipeline.h"

#include <stdexcept>
#include <string_view>

namespace h3::engine {

bool codec_gazer_available() {
  return has_codec_gazer();
}

std::optional<float> parse_refmod_retention(std::string_view text) {
  return refmod::parse_retention_preset(text);
}

RefModSummary build_refmod(const RefModBuild& req) {
  return refmod::build_bundle(req);
}

namespace detail {

namespace {

struct EncoderQuantizer {
  const char* name = "";
  std::string_view key_prefix = {};
  bool (*matches)(const Safetensors& st) = nullptr;
  void (*export_quant)(const Options& opts, const std::filesystem::path& out, h3_progress_fn fn, void* ctx) = nullptr;
};

void export_qwen3vl(const Options& opts, const std::filesystem::path& out_path, h3_progress_fn, void*) {
  if (opts.quantize_format != linear::Format::int4 && opts.quantize_format != linear::Format::nvfp4)
    throw std::runtime_error("tela quantize: Qwen-VL text encoder supports --format int4 or --format nvfp4");
  if (!opts.loras.empty())
    throw std::runtime_error("tela quantize: --lora is not supported for Qwen-VL text encoders");
  gpu::Stream stream = gpu::open_device_stream(opts.device);
  if (opts.quantize_format == linear::Format::nvfp4) {
    const int hadamard = opts.is_nvfp4_hadamard ? linear::nvfp4::k_block_elems : 0;
    text_encoder::export_nvfp4(opts.checkpoint, out_path, stream, hadamard, true);
  } else {
    text_encoder::W4A8ExportOptions w4a8_opts;
    w4a8_opts.act_scales = opts.act_scales;
    w4a8_opts.hessians_dir = opts.hessians;
    text_encoder::export_w4a8(opts.checkpoint, out_path, stream, w4a8_opts);
  }
  gpu::sync_download(stream);
}

void export_t5gemma(const Options& opts, const std::filesystem::path&, h3_progress_fn, void*) {
  if (!opts.loras.empty())
    throw std::runtime_error("tela quantize: --lora is not supported for T5Gemma text encoders");
  throw std::runtime_error(
      "tela quantize: T5Gemma uses on-the-fly INT8 quantization (--quant text=int8); offline export is not required");
}

}  // namespace

std::span<const Family> builtin_families() {
  static const Family k_families[] = {
      models::h3::family(),
      models::vidu_s3::family(),
  };
  return k_families;
}

bool try_quantize_encoder(const Options& opts, const std::filesystem::path& out_path, h3_progress_fn fn, void* ctx) {
  static constexpr EncoderQuantizer k_encoders[] = {
      {"qwen3vl", "", &text_encoder::is_qwen3vl_checkpoint, &export_qwen3vl},
      {"t5gemma", t5gemma::k_encoder_prefix, &t5gemma::is_checkpoint, &export_t5gemma},
  };
  for (const EncoderQuantizer& enc : k_encoders) {
    bool matched = false;
    try {
      const Safetensors probe(opts.checkpoint, enc.key_prefix);
      matched = enc.matches && enc.matches(probe);
    } catch (...) {
      matched = false;
    }
    if (!matched) continue;
    enc.export_quant(opts, out_path, fn, ctx);
    return true;
  }
  return false;
}

}
}
