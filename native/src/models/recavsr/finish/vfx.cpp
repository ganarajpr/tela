#include "models/recavsr/finish/vfx.h"

#include "models/recavsr/finish/compat.h"
#include "core/parse.h"

#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <utility>

#ifdef _WIN32
#include <windows.h>
#endif

namespace recavsr::finish::vfx {

namespace {

namespace fs = std::filesystem;

constexpr int k_pixel_rgba = 6;
constexpr int k_pixel_rgb10a2 = 13;
constexpr int k_type_u8 = 1;
constexpr int k_type_p32 = 11;
constexpr unsigned k_layout_chunky = 0;
constexpr unsigned k_mem_cuda = 1;

using CreateFn = int (*)(const char*, void**);
using SetU32Fn = int (*)(void*, const char*, unsigned);
using SetImageFn = int (*)(void*, const char*, ImageDesc*);
using SetStreamFn = int (*)(void*, const char*, void*);
using LoadFn = int (*)(void*);
using RunFn = int (*)(void*, int);
using InitFn = int (*)(ImageDesc*, unsigned, unsigned, int, void*, int, int, unsigned, unsigned);

fs::path default_vfx_dir() {
  if (const std::string env = os::env_var("TELA_VFX_DIR"); !env.empty()) return path_from_utf8(env);
  return path_from_utf8("C:/Users/user/work/vfx_venv/Lib/site-packages/nvvfx/libs");
}

void* need_library(const fs::path& dir, const char* file) {
  void* lib = os::load_library(utf8_from_path(dir / file).c_str());
  if (!lib) throw std::runtime_error(std::string("rtx finish: cannot load ") + file + " from " + utf8_from_path(dir) + " (set TELA_VFX_DIR)");
  return lib;
}

template <class Fn>
Fn need_symbol(void* lib, const char* name) {
  void* symbol = os::load_symbol(lib, name);
  if (!symbol) throw std::runtime_error(std::string("rtx finish: missing symbol ") + name);
  return reinterpret_cast<Fn>(symbol);
}

}  // namespace

struct Runtime {
  CreateFn create = nullptr;
  SetU32Fn set_u32 = nullptr;
  SetImageFn set_image = nullptr;
  SetStreamFn set_stream = nullptr;
  LoadFn load = nullptr;
  RunFn run = nullptr;
  InitFn init_image = nullptr;
};

const Runtime& runtime(const fs::path& dir_override) {
  static std::once_flag once;
  static Runtime rt;
  std::call_once(once, [&] {
    const fs::path dir = dir_override.empty() ? default_vfx_dir() : dir_override;
#ifdef _WIN32
    SetDllDirectoryW(dir.wstring().c_str());
#endif
    void* cv = need_library(dir, "NVCVImage.dll");
    void* fx = need_library(dir, "NVVideoEffects.dll");
    rt.create = need_symbol<CreateFn>(fx, "NvVFX_CreateEffect");
    rt.set_u32 = need_symbol<SetU32Fn>(fx, "NvVFX_SetU32");
    rt.set_image = need_symbol<SetImageFn>(fx, "NvVFX_SetImage");
    rt.set_stream = need_symbol<SetStreamFn>(fx, "NvVFX_SetCudaStream");
    rt.load = need_symbol<LoadFn>(fx, "NvVFX_Load");
    rt.run = need_symbol<RunFn>(fx, "NvVFX_Run");
    rt.init_image = need_symbol<InitFn>(cv, "NvCVImage_Init");
  });
  return rt;
}

namespace {

void check_status(int status, const std::string& what) {
  if (status != 0) throw std::runtime_error("rtx finish: " + what + " failed with NvCV status " + std::to_string(status));
}

}  // namespace

Image::Image(const Runtime& rt, void* device_ptr, int width, int height, std::size_t pitch_bytes, Encoding encoding) {
  const bool packed10 = encoding == Encoding::rgb10a2;
  check_status(rt.init_image(&desc_, unsigned(width), unsigned(height), int(pitch_bytes), device_ptr,
                             packed10 ? k_pixel_rgb10a2 : k_pixel_rgba, packed10 ? k_type_p32 : k_type_u8, k_layout_chunky, k_mem_cuda),
               "NvCVImage_Init");
}

Effect::Effect(const Runtime& rt, const char* selector) : rt_(&rt), selector_(selector) {
  check_status(rt.create(selector, &handle_), "NvVFX_CreateEffect(" + selector_ + ")");
}

Effect::Effect(Effect&& other) noexcept : rt_(other.rt_), handle_(std::exchange(other.handle_, nullptr)), selector_(std::move(other.selector_)) {}

void Effect::set_u32(const char* name, std::uint32_t value) {
  check_status(rt_->set_u32(handle_, name, value), selector_ + " set " + name);
}

void Effect::set_stream(cudaStream_t stream) {
  stream_ = stream;
  check_status(rt_->set_stream(handle_, "CudaStream", stream), selector_ + " set CudaStream");
}

void Effect::bind(const char* name, Image& image) {
  check_status(rt_->set_image(handle_, name, image.get()), selector_ + " bind " + name);
}

void Effect::load() { check_status(rt_->load(handle_), selector_ + " load"); }

void Effect::sync_stream() { CUDA_CHECK(cudaStreamSynchronize(stream_)); }  // perf-lint-ok: orders our input copy before the effect reads it

void Effect::run() {
  static const bool legacy = os::env_var("TELA_RTX_SYNC") != "device";
  check_status(rt_->run(handle_, 0), selector_ + " run");
  // The effects run on blocking internal streams, so the legacy stream waits for exactly their work and not for
  // kernels other threads have queued on non-blocking streams.
  if (legacy) CUDA_CHECK(cudaStreamSynchronize(cudaStreamLegacy));  // perf-lint-ok: waits for the effect's own work
  else CUDA_CHECK(cudaDeviceSynchronize());  // perf-lint-ok: diagnostic fallback
}

}  // namespace recavsr::finish::vfx
