#pragma once

#include "core/check.h"
#include "engine/options.h"
#include "engine/pipeline.h"
#include "h3/engine.h"

#include <cuda_runtime.h>

#include <atomic>
#include <memory>
#include <span>
#include <string>
#include <vector>

struct h3_engine {
  h3::engine::Options options;
  const h3::engine::Family* family = nullptr;
  std::unique_ptr<h3::engine::Pipeline> pipeline;
  h3::gpu::Profile profile{};
  cudaStream_t stream = nullptr;
  std::string gpu_name;
  h3_progress_fn progress_fn = nullptr;
  void* progress_ctx = nullptr;
  std::string error;
  h3::engine::RenderResult last_result;
  h3::engine::RenderMeta last_meta;
  h3_output_spec last_spec{};
  const h3::engine::Family* upscaler_family = nullptr;
  h3::engine::ModelSpec upscaler_spec{};
  h3::engine::Options upscaler_options;
  bool is_ready = false;
  bool needs_reconfigure = false;
  std::atomic<bool> cancelled{false};

  h3_engine() = default;
  h3_engine(const h3_engine&) = delete;
  h3_engine& operator=(const h3_engine&) = delete;
  ~h3_engine() {
    if (cudaSetDevice(options.device) != cudaSuccess) (void)cudaGetLastError();
    if (pipeline && stream) pipeline->release_vram(stream);
    if (stream) h3::gpu::drain_teardown(stream);
    pipeline.reset();
    if (stream) {
      (void)cudaStreamDestroy(stream);
      stream = nullptr;
    }
  }
};

namespace h3::engine::detail {

std::span<const Family> builtin_families();
bool try_quantize_encoder(const Options& opts, const std::filesystem::path& out_path,
                          cudaStream_t stream, h3_progress_fn fn, void* ctx);

h3_engine* open(const char* const* options, int count, h3_progress_fn fn, void* ctx);
void set(h3_engine& e, const char* const* options, int count);
void render(h3_engine& e, const h3_inputs& in, h3_outputs& out);
void free_vram(h3_engine& e);
void quantize_checkpoint(const char* const* options, int count, const char* out_path, h3_progress_fn fn, void* ctx);

}
