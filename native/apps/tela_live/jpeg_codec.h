#pragma once

#include "core/arena.h"

#include <cuda_runtime.h>
#include <nvjpeg.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace h3::live {

class NvJpegCodec {
 public:
  static constexpr int k_default_quality = 76;
  static constexpr int k_max_dim = 4096;

  NvJpegCodec() = default;
  ~NvJpegCodec() noexcept;
  NvJpegCodec(const NvJpegCodec&) = delete;
  NvJpegCodec& operator=(const NvJpegCodec&) = delete;

  void init(cudaStream_t stream, int quality = k_default_quality);
  void release() noexcept;
  void release_buf() noexcept;

  void decode_rgb(const std::uint8_t* data, std::size_t bytes, std::vector<std::uint8_t>& out, int& out_w, int& out_h,
                  cudaStream_t stream);
  std::vector<std::uint8_t> decode_rgb(const std::uint8_t* data, std::size_t bytes, int& out_w, int& out_h,
                                       cudaStream_t stream);
  std::vector<std::uint8_t> encode_rgb(const std::uint8_t* rgb, int w, int h, cudaStream_t stream);

 private:
  nvjpegHandle_t handle_ = nullptr;
  nvjpegJpegState_t dec_state_ = nullptr;
  nvjpegEncoderState_t enc_state_ = nullptr;
  nvjpegEncoderParams_t enc_params_ = nullptr;
  Arena buf_;
};

}  // namespace h3::live
