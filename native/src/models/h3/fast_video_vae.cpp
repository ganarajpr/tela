#include "models/h3/fast_video_vae.h"

#include "core/arena.h"
#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/duty.h"
#include "core/log.h"
#include "core/os.h"
#include "core/pinned_uploader.h"
#include "core/ring.h"
#include "core/safetensors.h"
#include "models/h3/fast_video_vae_internal.h"
#include "models/h3/kernels/dwd_kernels.h"
#include "models/h3/kernels/fast_video_vae_kernels.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <format>
#include <stdexcept>
#include <string>
#include <utility>

namespace tela::model::fastvae {
namespace {

using Act = __nv_bfloat16;
using dwd::k_block_t;
using dwd::k_dim;
using dwd::k_global;

// Pixel frames per pass through the detail head; the causal state makes any split give the same result.
constexpr int k_piece_frames = 2;
constexpr int k_still_latents = k_block_t;

template <class T>
void copy_to_device(T* dst, const std::vector<T>& src, cudaStream_t stream) {
  if (!src.empty())
    CUDA_CHECK(cudaMemcpyAsync(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
}

// Same schedule as SolH3DWDHead, with the two anchor taps: before layer tap_at and after the last layer.
void run_blocks(nn::Ctx& c, const Config& cfg, const Weights& w, const dwd::DwdGeometry& geo, nn::Tensor<Act> x,
                nn::Tensor<const Act> anchor) {
  auto phase = c.scope();
  const int hw = geo.h * geo.w;
  const int ring_rows = dwd::k_ring * geo.slot_rows;
  auto q_ring = c.alloc<Act>(ring_rows, k_dim);
  auto key_ring = c.alloc<Act>(ring_rows, k_dim);
  auto v_ring = c.alloc<Act>(ring_rows, k_dim);
  auto out_ring = c.alloc<Act>(ring_rows, k_dim);

  struct StepViews {
    const int* q_idx = nullptr;
    const int* k_idx = nullptr;
    const dwd::WindowDesc* descs = nullptr;
    const int* tile_win = nullptr;
    const int* tile_q0 = nullptr;
    int tiles = 0;
  };
  std::array<std::vector<StepViews>, 2> gpu_shifts;
  for (int si = 0; si < 2; ++si) {
    const auto& sched = geo.shifts[si];
    gpu_shifts[si].resize(geo.nb);
    std::vector<int> h_q, h_k, h_tw, h_tq;
    std::vector<dwd::WindowDesc> h_d;
    std::vector<std::array<std::size_t, 5>> offs(geo.nb);
    for (int b = 0; b < geo.nb; ++b) {
      const auto& st = sched.steps[b];
      offs[b] = {h_q.size(), h_k.size(), h_d.size(), h_tw.size(), h_tq.size()};
      h_q.insert(h_q.end(), st.q_idx.begin(), st.q_idx.end());
      h_k.insert(h_k.end(), st.k_idx.begin(), st.k_idx.end());
      h_d.insert(h_d.end(), st.descs.begin(), st.descs.end());
      h_tw.insert(h_tw.end(), st.tile_win.begin(), st.tile_win.end());
      h_tq.insert(h_tq.end(), st.tile_q0.begin(), st.tile_q0.end());
    }
    auto d_q = c.alloc<int>(int(h_q.size()), 1);
    auto d_k = c.alloc<int>(int(h_k.size()), 1);
    auto d_d = c.alloc<dwd::WindowDesc>(int(h_d.size()), 1);
    auto d_tw = c.alloc<int>(int(h_tw.size()), 1);
    auto d_tq = c.alloc<int>(int(h_tq.size()), 1);
    if (!c.is_measuring()) {
      copy_to_device(d_q.data, h_q, c.stream);
      copy_to_device(d_k.data, h_k, c.stream);
      copy_to_device(d_d.data, h_d, c.stream);
      copy_to_device(d_tw.data, h_tw, c.stream);
      copy_to_device(d_tq.data, h_tq, c.stream);
      for (int b = 0; b < geo.nb; ++b) {
        gpu_shifts[si][b] = {d_q.data + offs[b][0], d_k.data + offs[b][1], d_d.data + offs[b][2],
                             d_tw.data + offs[b][3], d_tq.data + offs[b][4], int(sched.steps[b].tile_win.size())};
      }
    }
  }

  for (int li = 0; li < cfg.layers; ++li) {
    if (cfg.use_anchor && li == cfg.tap_at) run_tap(c, w, 0, geo, x, anchor);
    const Block& blk = w.blocks[std::size_t(li)];
    const auto& sched = geo.shifts[li & 1];
    for (int b = 0; b < geo.nb; ++b) {
      const int r0 = geo.row_start[b];
      const int len_b = geo.row_start[b + 1] - r0;
      const int n_b = (len_b - k_global) / hw;
      const int s0 = (b % dwd::k_ring) * geo.slot_rows;
      {
        auto s = c.scope();
        auto x_norm = blk.norm1(c, x.slice(r0, len_b));
        auto qkv = blk.qkv(c, x_norm);
        auto rope = c.alloc<float2>(len_b, dwd::k_rope_pairs);
        if (!c.is_measuring()) {
          dwd::build_block_rope(b * k_block_t, n_b, geo.h, geo.w, sched.shift_s, sched.shift_t, rope.data, c.stream);
          dwd::split_rms_rope_qkv(qkv.data, rope.data, len_b, q_ring.row(s0), key_ring.row(s0), v_ring.row(s0),
                                  c.stream);
        }
      }

      const StepViews& view = gpu_shifts[li & 1][b];
      if (view.tiles > 0 && !c.is_measuring()) {
        dwd::indexed_attend(q_ring.data, key_ring.data, v_ring.data, view.q_idx, view.k_idx, view.descs,
                            view.tile_win, view.tile_q0, view.tiles, out_ring.data, c.stream);
      }

      for (int c_blk : sched.steps[b].blocks_done) {
        auto s = c.scope();
        const int c0 = geo.row_start[c_blk];
        const int len_c = geo.row_start[c_blk + 1] - c0;
        const int cs = (c_blk % dwd::k_ring) * geo.slot_rows;
        auto xc = x.slice(c0, len_c);
        blk.out.add_to(c, out_ring.slice(cs, len_c), nn::Gate::make(xc, blk.scale1));
        auto x_norm = blk.norm2(c, xc);
        auto y_mlp = blk.ff(c, x_norm);
        nn::add_gated(c, nn::Gate::make(xc, blk.scale2), y_mlp);
      }
    }
    if (!c.is_measuring()) gpu::pace(c.stream);
  }
  if (cfg.use_anchor) run_tap(c, w, 1, geo, x, anchor);
}

struct Sink {
  std::uint8_t* u8 = nullptr;
  float* f32 = nullptr;
  int frames = 0;
};

// proj_out + detail head, one latent frame at a time, straight to host RGB.
void emit_frames(nn::Ctx& c, const Config& cfg, const Weights& w, const dwd::DwdGeometry& geo,
                 nn::Tensor<const Act> x, const Sink& sink) {
  auto phase = c.scope();
  const int hw = geo.h * geo.w;
  const int px = geo.h * 16 * geo.w * 16;
  DetailState state = alloc_detail_state(c, cfg, geo.h, geo.w);
  int written = 0;
  for (int b = 0; b < geo.nb && written < sink.frames; ++b) {
    const int r0 = geo.row_start[b];
    const int n_b = (geo.row_start[b + 1] - r0 - k_global) / hw;
    for (int tl = 0; tl < n_b && written < sink.frames; ++tl) {
      auto s = c.scope();
      auto u = w.norm_out(c, x.slice(r0 + tl * hw, hw));
      auto rgb_patches = w.proj_out(c, u);
      nn::Tensor<Act> detail_patches{};
      if (cfg.use_detail) detail_patches = w.detail_in(c, u);
      // Every block drops its first 3 pixel frames, all of them from its first latent frame.
      for (int pf = tl == 0 ? 3 : 0; pf < 4 && written < sink.frames; pf += k_piece_frames) {
        auto piece = c.scope();
        const int frames = std::min(k_piece_frames, 4 - pf);
        auto base = c.alloc<float>(frames * px, 3);
        if (!c.is_measuring()) unpatchify_base(rgb_patches.data, geo.h, geo.w, pf, frames, base.data, c.stream);
        nn::Tensor<Act> delta{};
        if (cfg.use_detail) {
          delta = c.alloc<Act>(frames * px, k_delta_c);
          run_detail(c, w, cfg, state, written == 0, detail_patches.data, base.data, pf, frames, geo.h, geo.w,
                     delta);
        }
        const int keep = std::min(frames, sink.frames - written);
        auto u8 = c.alloc<std::uint8_t>(frames * px, 3);
        auto f32 = c.alloc<float>(frames * px, 3);
        if (!c.is_measuring()) {
          finalize_rgb(base.data, delta.data, k_delta_c, std::int64_t(keep) * px, u8.data,
                       sink.f32 ? f32.data : nullptr, c.stream);
          const std::size_t offset = std::size_t(written) * px * 3;
          const std::size_t count = std::size_t(keep) * px * 3;
          CUDA_CHECK(cudaMemcpyAsync(sink.u8 + offset, u8.data, count, cudaMemcpyDeviceToHost, c.stream));
          if (sink.f32)
            CUDA_CHECK(cudaMemcpyAsync(sink.f32 + offset, f32.data, count * sizeof(float), cudaMemcpyDeviceToHost,
                                       c.stream));
          gpu::pace(c.stream);
        }
        written += keep;
      }
    }
  }
}

}

struct FastVideoDecoder::Impl {
  Config cfg;
  std::unique_ptr<Pinned> host;
  std::size_t weight_bytes = 0;
  mutable PinnedUploader uploader;

  explicit Impl(int threads) : uploader("fast_vae_uploader", std::size_t(32) << 20, threads) {}

  static std::size_t measure_weights(const Config& cfg) {
    Weights w;
    Bump m = Bump::measure();
    place_weights(w, m, cfg, nullptr);
    return m.bytes();
  }

  static void run(nn::Ctx& c, const Config& cfg, std::size_t weight_bytes, const std::byte* host,
                  PinnedUploader* uploader, const dwd::DwdGeometry& geo, const float* latent, int t_src,
                  const Sink& sink) {
    const int hw = geo.h * geo.w;
    auto weight_ws = c.alloc_ws(weight_bytes);
    Weights w;
    Bump bump = c.is_measuring() ? Bump::measure() : Bump::over(weight_ws.data, weight_ws.bytes);
    place_weights(w, bump, cfg, nullptr);
    auto lat = c.alloc<float>(k_latent_c * t_src, hw);
    if (!c.is_measuring()) {
      uploader->upload(weight_ws.data, host, weight_bytes, c.stream);
      CUDA_CHECK(cudaMemcpyAsync(lat.data, latent, lat.bytes(), cudaMemcpyHostToDevice, c.stream));
    }

    auto x = c.alloc<Act>(geo.total_rows, k_dim);
    for (int b = 0; b < geo.nb; ++b) {
      auto s = c.scope();
      const int t0 = b * k_block_t;
      const int n_b = std::min(k_block_t, geo.t - t0);
      const int r0 = geo.row_start[b], r1 = geo.row_start[b + 1];
      auto z = c.alloc<Act>(n_b * hw, k_latent_c);
      if (!c.is_measuring())
        embed_latent(lat.data, t_src, t0, n_b, geo.h, geo.w, w.mean, w.stdv, w.pq_w, w.pq_b, z.data, c.stream);
      w.x_embedder.forward(c, z, x.slice(r0, n_b * hw));
      if (!c.is_measuring()) {
        Act* global = x.row(r1 - k_global);
        const std::size_t reg_bytes = std::size_t(dwd::k_reg_tokens) * k_dim * sizeof(Act);
        CUDA_CHECK(cudaMemcpyAsync(global, w.reg_tokens, reg_bytes, cudaMemcpyDeviceToDevice, c.stream));
        CUDA_CHECK(cudaMemsetAsync(global + std::size_t(dwd::k_reg_tokens) * k_dim, 0,
                                   std::size_t(k_dim) * sizeof(Act), c.stream));
      }
    }

    nn::Tensor<Act> anchor{};
    if (cfg.use_anchor) {
      anchor = c.alloc<Act>(hw, k_anchor_c);
      run_anchor(c, w, geo, x, anchor);
    }
    gpu::PaceWindow pace_window;
    run_blocks(c, cfg, w, geo, x, anchor);
    emit_frames(c, cfg, w, geo, x, sink);
  }

  static std::size_t measure(const Config& cfg, std::size_t weight_bytes, int t, int h_lat, int w_lat) {
    if (t <= 0 || h_lat <= 0 || w_lat <= 0) throw std::invalid_argument("fast_video_vae: invalid latent shape");
    const dwd::DwdGeometry geo = dwd::build_geometry(t == 1 ? k_still_latents : t, h_lat, w_lat);
    nn::Ctx m = nn::Ctx::measure();
    run(m, cfg, weight_bytes, nullptr, nullptr, geo, nullptr, t, Sink{nullptr, nullptr, output_frames(t)});
    return m.total_bytes();
  }
};

FastVideoDecoder::FastVideoDecoder(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
FastVideoDecoder::~FastVideoDecoder() = default;

bool FastVideoDecoder::is_fast_checkpoint(const Safetensors& st) noexcept {
  return st.has("blocks.0.norm1.weight") && st.has("x_embedder.weight");
}

int FastVideoDecoder::output_frames(int latent_t) {
  if (latent_t <= 0) throw std::invalid_argument("fast_video_vae: latent_t must be positive");
  if (latent_t == 1) return 1;
  return latent_t * 4 - 3 * ((latent_t + k_block_t - 1) / k_block_t);
}

std::size_t FastVideoDecoder::scratch_bytes(const std::filesystem::path& checkpoint, int t, int h_lat, int w_lat) {
  const Safetensors st(checkpoint);
  const Config cfg = probe_config(st);
  return Impl::measure(cfg, Impl::measure_weights(cfg), t, h_lat, w_lat);
}

std::unique_ptr<FastVideoDecoder> FastVideoDecoder::load(const std::filesystem::path& checkpoint, int threads,
                                                         const std::atomic<bool>* cancel) {
  auto cancelled = [&] { return cancel && cancel->load(std::memory_order_acquire); };
  if (cancelled()) return nullptr;
  const Safetensors st(checkpoint);
  auto impl = std::make_unique<Impl>(threads > 0 ? threads : PinnedUploader::k_default_threads);
  impl->cfg = probe_config(st);
  impl->weight_bytes = Impl::measure_weights(impl->cfg);
  impl->host = Pinned::unpinned(impl->weight_bytes);
  Weights w;
  Bump fill = Bump::over(impl->host->data(), impl->weight_bytes);
  place_weights(w, fill, impl->cfg, &st);
  st.advise_dontneed();
  os::trim_working_set(std::size_t(256) << 20);
  if (cancelled()) return nullptr;
  const Config& cfg = impl->cfg;
  log("video_vae",
      std::format("loaded FastVideoDecoder file={} layers={} format={} anchor={} detail={} tap_at={} host_mib={:.0f}",
                  checkpoint.filename().string(), cfg.layers, cfg.any_int8() ? "int8_convrot" : "bf16",
                  cfg.use_anchor ? 1 : 0, cfg.use_detail ? 1 : 0, cfg.tap_at,
                  double(impl->weight_bytes) / (1024.0 * 1024.0)));
  return std::unique_ptr<FastVideoDecoder>(new FastVideoDecoder(std::move(impl)));
}

std::size_t FastVideoDecoder::scratch_bytes(int t, int h_lat, int w_lat) const {
  return Impl::measure(impl_->cfg, impl_->weight_bytes, t, h_lat, w_lat);
}

std::size_t FastVideoDecoder::host_bytes() const noexcept { return impl_->weight_bytes; }

void FastVideoDecoder::release_gpu() const noexcept { impl_->uploader.release_gpu(); }

std::vector<std::uint8_t> FastVideoDecoder::decode(const float* latent, int t, int h_lat, int w_lat, void* scratch,
                                                   std::size_t scratch_bytes, cudaStream_t stream,
                                                   std::vector<float>* frames_f32) const {
  const std::size_t need = this->scratch_bytes(t, h_lat, w_lat);
  if (!latent || !scratch || scratch_bytes < need)
    throw std::runtime_error(std::format("fast_video_vae: decode of t={} {}x{} needs {} MiB of scratch, got {} MiB", t,
                                         w_lat * 16, h_lat * 16, need >> 20, scratch_bytes >> 20));
  const dwd::DwdGeometry geo = dwd::build_geometry(t == 1 ? k_still_latents : t, h_lat, w_lat);
  const int frames = output_frames(t);
  const std::size_t values = std::size_t(frames) * (h_lat * 16) * (w_lat * 16) * 3;
  std::vector<std::uint8_t> out(values);
  if (frames_f32) frames_f32->resize(values);

  gpu::StreamSyncGuard stream_guard{stream};
  PinnedUploader::DrainGuard drain_guard(impl_->uploader);
  nn::Ctx c = nn::Ctx::over(scratch, scratch_bytes, stream);
  Impl::run(c, impl_->cfg, impl_->weight_bytes, impl_->host->data(), &impl_->uploader, geo, latent, t,
            Sink{out.data(), frames_f32 ? frames_f32->data() : nullptr, frames});
  gpu::sync_download(stream);
  impl_->uploader.drain();
  stream_guard.dismiss();
  return out;
}

}
