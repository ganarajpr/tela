#include "jpeg_codec.h"

#include "core/check.h"
#include "core/math.h"
#include "engine.h"

#include <stdexcept>
#include <string>

namespace h3::live {
namespace {

constexpr std::size_t k_align_bytes = 256;

void check_nvjpeg(nvjpegStatus_t st, const char* op) {
  if (st == NVJPEG_STATUS_SUCCESS) return;
  if (st == NVJPEG_STATUS_ALLOCATOR_FAILURE) {
    throw LiveError(ErrorKind::oom, "nvjpeg_oom", std::string(op) + ": nvJPEG allocator failure", true);
  }
  switch (st) {
    case NVJPEG_STATUS_BAD_JPEG:
    case NVJPEG_STATUS_JPEG_NOT_SUPPORTED:
    case NVJPEG_STATUS_INCOMPLETE_BITSTREAM:
    case NVJPEG_STATUS_INVALID_PARAMETER:
      throw LiveError(ErrorKind::invalid_input, "invalid_jpeg",
                      std::string(op) + ": invalid or unsupported JPEG (status=" +
                          std::to_string(static_cast<int>(st)) + ")",
                      false);
    default:
      throw std::runtime_error(std::string(op) + ": nvJPEG error " + std::to_string(static_cast<int>(st)));
  }
}

}  // namespace

NvJpegCodec::~NvJpegCodec() noexcept { release(); }

void NvJpegCodec::init(cudaStream_t stream, int quality) {
  if (handle_) return;
  if (quality < 1 || quality > 100) {
    throw LiveError(ErrorKind::invalid_input, "invalid_jpeg_quality", "JPEG quality must be in [1, 100]", false);
  }
  nvjpegHandle_t h = nullptr;
  nvjpegJpegState_t dec = nullptr;
  nvjpegEncoderState_t enc = nullptr;
  nvjpegEncoderParams_t params = nullptr;
  auto guard = h3::ScopeGuard([&] {
    if (params) nvjpegEncoderParamsDestroy(params);
    if (enc) nvjpegEncoderStateDestroy(enc);
    if (dec) nvjpegJpegStateDestroy(dec);
    if (h) nvjpegDestroy(h);
  });
  check_nvjpeg(nvjpegCreateSimple(&h), "nvjpegCreateSimple");
  check_nvjpeg(nvjpegJpegStateCreate(h, &dec), "nvjpegJpegStateCreate");
  check_nvjpeg(nvjpegEncoderStateCreate(h, &enc, stream), "nvjpegEncoderStateCreate");
  check_nvjpeg(nvjpegEncoderParamsCreate(h, &params, stream), "nvjpegEncoderParamsCreate");
  check_nvjpeg(nvjpegEncoderParamsSetQuality(params, quality, stream), "nvjpegEncoderParamsSetQuality");
  check_nvjpeg(nvjpegEncoderParamsSetSamplingFactors(params, NVJPEG_CSS_420, stream),
               "nvjpegEncoderParamsSetSamplingFactors");
  guard.dismiss();
  handle_ = h;
  dec_state_ = dec;
  enc_state_ = enc;
  enc_params_ = params;
}

void NvJpegCodec::release() noexcept {
  buf_.release();
  if (enc_params_) {
    nvjpegEncoderParamsDestroy(enc_params_);
    enc_params_ = nullptr;
  }
  if (enc_state_) {
    nvjpegEncoderStateDestroy(enc_state_);
    enc_state_ = nullptr;
  }
  if (dec_state_) {
    nvjpegJpegStateDestroy(dec_state_);
    dec_state_ = nullptr;
  }
  if (handle_) {
    nvjpegDestroy(handle_);
    handle_ = nullptr;
  }
}

void NvJpegCodec::release_buf() noexcept { buf_.release(); }

void NvJpegCodec::decode_rgb(const std::uint8_t* data, std::size_t bytes, std::vector<std::uint8_t>& out, int& out_w,
                             int& out_h, cudaStream_t stream) {
  if (!handle_ || !dec_state_) {
    throw LiveError(ErrorKind::internal, "nvjpeg_uninitialized", "nvJPEG decoder is not initialized", false);
  }
  if (!data || bytes == 0u) {
    throw LiveError(ErrorKind::invalid_input, "empty_jpeg", "empty JPEG payload", false);
  }
  int comps = 0;
  nvjpegChromaSubsampling_t subs = NVJPEG_CSS_UNKNOWN;
  int widths[NVJPEG_MAX_COMPONENT]{};
  int heights[NVJPEG_MAX_COMPONENT]{};
  check_nvjpeg(nvjpegGetImageInfo(handle_, data, bytes, &comps, &subs, widths, heights), "nvjpegGetImageInfo");
  if (widths[0] <= 0 || heights[0] <= 0 || widths[0] > k_max_dim || heights[0] > k_max_dim) {
    throw LiveError(ErrorKind::invalid_input, "invalid_jpeg", "invalid or oversized JPEG image", false);
  }
  out_w = widths[0];
  out_h = heights[0];
  const std::size_t rgb_bytes = std::size_t(out_w) * std::size_t(out_h) * 3u;
  if (buf_.capacity() < rgb_bytes) buf_.resize(round_up(rgb_bytes, k_align_bytes));

  nvjpegImage_t dst{};
  dst.channel[0] = reinterpret_cast<unsigned char*>(buf_.at(0));
  dst.pitch[0] = std::size_t(out_w) * 3u;
  check_nvjpeg(nvjpegDecode(handle_, dec_state_, data, bytes, NVJPEG_OUTPUT_RGBI, &dst, stream), "nvjpegDecode");

  out.resize(rgb_bytes);
  CUDA_CHECK(cudaMemcpyAsync(out.data(), buf_.at(0), rgb_bytes, cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
}

std::vector<std::uint8_t> NvJpegCodec::decode_rgb(const std::uint8_t* data, std::size_t bytes, int& out_w, int& out_h,
                                                  cudaStream_t stream) {
  std::vector<std::uint8_t> out;
  decode_rgb(data, bytes, out, out_w, out_h, stream);
  return out;
}

std::vector<std::uint8_t> NvJpegCodec::encode_rgb(const std::uint8_t* rgb, int w, int h, cudaStream_t stream) {
  if (!handle_ || !enc_state_ || !enc_params_) {
    throw LiveError(ErrorKind::internal, "nvjpeg_uninitialized", "nvJPEG encoder is not initialized", false);
  }
  if (!rgb || w <= 0 || h <= 0 || w > k_max_dim || h > k_max_dim) {
    throw LiveError(ErrorKind::invalid_input, "invalid_rgb", "invalid RGB buffer or dimensions for JPEG encode", false);
  }
  const std::size_t rgb_bytes = std::size_t(w) * std::size_t(h) * 3u;
  if (buf_.capacity() < rgb_bytes) buf_.resize(round_up(rgb_bytes, k_align_bytes));
  CUDA_CHECK(cudaMemcpyAsync(buf_.at(0), rgb, rgb_bytes, cudaMemcpyHostToDevice, stream));

  nvjpegImage_t src{};
  src.channel[0] = reinterpret_cast<unsigned char*>(buf_.at(0));
  src.pitch[0] = std::size_t(w) * 3u;
  check_nvjpeg(nvjpegEncodeImage(handle_, enc_state_, enc_params_, &src, NVJPEG_INPUT_RGBI, w, h, stream),
               "nvjpegEncodeImage");

  std::size_t out_len = 0;
  check_nvjpeg(nvjpegEncodeRetrieveBitstream(handle_, enc_state_, nullptr, &out_len, stream),
               "nvjpegEncodeRetrieveBitstream");
  std::vector<std::uint8_t> jpeg(out_len);
  if (out_len > 0u) {
    check_nvjpeg(nvjpegEncodeRetrieveBitstream(handle_, enc_state_, jpeg.data(), &out_len, stream),
                 "nvjpegEncodeRetrieveBitstream");
    jpeg.resize(out_len);
  }
  return jpeg;
}

}  // namespace h3::live
