#include "models/recavsr/upscale.h"

#include "core/arena.h"
#include "core/check.h"
#include "core/math.h"
#include "core/cuda_raii.h"
#include "core/safetensors.h"
#include "engine/media.h"
#include "models/recavsr/config.h"
#include "models/recavsr/kernels/stem.h"
#include "models/recavsr/stream.h"
#include "models/recavsr/weights.h"
#include "nn/ctx.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::recavsr {
namespace {

using bf16 = __nv_bfloat16;

int scaled(int size, int scale) { return int(std::floor(double(size) * scale + 0.5)); }
int padded(int size) { return (size + token_stride - 1) / token_stride * token_stride; }

std::vector<__nv_bfloat16> read_prompt(const std::filesystem::path& file) {
  const Safetensors prompt(file);
  const TensorView& view = prompt.at("positive");
  if (view.dtype != Dtype::bf16) throw std::runtime_error("recavsr: prompt.safetensors 'positive' is not bf16");
  const auto* data = reinterpret_cast<const bf16*>(view.data);
  return {data, data + view.bytes / sizeof(bf16)};
}

}

void upscale(const UpscaleSpec& spec, const std::function<void(const Geometry&, cudaStream_t)>& ready,
             const std::function<void(const Chunk&, cudaStream_t)>& on_block) {
  if (spec.scale < 1 || spec.scale > 4) throw std::invalid_argument("recavsr: --scale must be 1..4");
  const engine::Clip clip = engine::read_clip(spec.input, spec.max_frames, spec.fps);
  if (clip.count < 1) throw std::runtime_error("recavsr: " + spec.input.string() + " has no frames");
  Geometry g{.frames = clip.count, .fps = clip.fps, .out_h = scaled(clip.height, spec.scale),
             .out_w = scaled(clip.width, spec.scale)};
  g.height = padded(g.out_h), g.width = padded(g.out_w);

  gpu::Stream stream(true);
  const Safetensors file(spec.models / "recavsr" / "transformer.safetensors");
  std::vector<int> layers(block_count);
  std::iota(layers.begin(), layers.end(), 0);
  const Weights weights = Weights::load(file, layers, spec.format, stream.get());
  Session session = Session::create(weights, read_prompt(spec.models / "recavsr" / "prompt.safetensors"), g.height,
                                    g.width, stream.get());

  const std::size_t in_frame = std::size_t(clip.width) * clip.height * 3;
  const std::size_t latent_plane = std::size_t(g.height / vae_stride) * (g.width / vae_stride);
  const std::size_t rgb_bytes = round_up(in_frame * prefix_rgb, 256);
  const std::size_t lq_bytes = round_up(3 * std::size_t(prefix_rgb) * g.height * g.width * sizeof(bf16), 256);
  const std::size_t lat_bytes = round_up(latent_channels * prefix_latents * latent_plane * sizeof(float), 256);
  Arena io, scratch;
  io.resize(rgb_bytes + lq_bytes + 2 * lat_bytes);
  auto* rgb = reinterpret_cast<unsigned char*>(io.at(0));
  auto* lq = reinterpret_cast<bf16*>(io.at(rgb_bytes));
  auto* noise = reinterpret_cast<float*>(io.at(rgb_bytes + lq_bytes));
  auto* latents = reinterpret_cast<float*>(io.at(rgb_bytes + lq_bytes + lat_bytes));
  {
    nn::Ctx measure = nn::Ctx::measure();
    step(measure, session, lq, noise, latents);
    scratch.resize(measure.total_bytes());
  }
  ready(g, stream.get());

  std::uint64_t noise_offset = 0;
  for (int start = 0; start < clip.count;) {
    const int block = next_rgb(session), frames = next_latents(session);
    const int valid = std::min(block, clip.count - start);
    CUDA_CHECK(cudaMemcpyAsync(rgb, clip.frames.data() + std::size_t(start) * in_frame, in_frame * valid,
                               cudaMemcpyHostToDevice, stream.get()));
    kernels::prepare_lq(rgb, valid, clip.height, clip.width, g.out_h, g.out_w, block, g.height, g.width, lq,
                        stream.get());
    const std::size_t count = latent_channels * std::size_t(frames) * latent_plane;
    kernels::gaussian(noise, count, spec.seed, noise_offset, stream.get());
    noise_offset += round_up(count, 4);
    nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity(), stream.get());
    step(c, session, lq, noise, latents);
    on_block({.latents = latents, .latent_frames = frames, .lq = lq, .rgb_frames = block, .valid = valid,
              .first_frame = start},
             stream.get());
    start += valid;
  }
  CUDA_CHECK(cudaStreamSynchronize(stream.get()));
}

}
