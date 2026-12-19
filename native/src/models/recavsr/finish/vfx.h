#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <filesystem>
#include <string>

namespace recavsr::finish::vfx {

enum class Encoding { rgba_u8, rgb10a2 };

// Mirrors the field layout of NVIDIA's public NvCVImage descriptor; filled only by NvCVImage_Init.
struct ImageDesc {
  unsigned width = 0;
  unsigned height = 0;
  int pitch = 0;
  int pixel_format = 0;
  int component_type = 0;
  unsigned char pixel_bytes = 0;
  unsigned char component_bytes = 0;
  unsigned char num_components = 0;
  unsigned char planar = 0;
  unsigned char gpu_mem = 0;
  unsigned char colorspace = 0;
  unsigned char reserved[2] = {0, 0};
  void* pixels = nullptr;
  void* delete_ptr = nullptr;
  void (*delete_proc)(void*) = nullptr;
  unsigned long long buffer_bytes = 0;
};

struct Runtime;

// Loads NVVideoEffects.dll and NVCVImage.dll from `dir` (or TELA_VFX_DIR, or the default nvidia-vfx wheel location).
// The libraries stay loaded for the life of the process.
const Runtime& runtime(const std::filesystem::path& dir = {});

// A device image bound by pointer; the memory is owned by the caller.
class Image {
 public:
  Image() = default;
  Image(const Runtime& rt, void* device_ptr, int width, int height, std::size_t pitch_bytes, Encoding encoding);
  ImageDesc* get() noexcept { return &desc_; }

 private:
  ImageDesc desc_;
};

// Never destroys its NVIDIA handle: the SDK deadlocks closing an effect while other effects run on other streams,
// so every effect lives until the process exits.
class Effect {
 public:
  Effect(const Runtime& rt, const char* selector);
  Effect(Effect&&) noexcept;
  Effect& operator=(Effect&&) = delete;
  Effect(const Effect&) = delete;
  Effect& operator=(const Effect&) = delete;

  void set_u32(const char* name, std::uint32_t value);
  void set_stream(cudaStream_t stream);
  void sync_stream();
  void bind(const char* name, Image& image);
  void load();
  void run();

 private:
  const Runtime* rt_;
  void* handle_ = nullptr;
  std::string selector_;
  cudaStream_t stream_ = nullptr;
};

}  // namespace recavsr::finish::vfx
