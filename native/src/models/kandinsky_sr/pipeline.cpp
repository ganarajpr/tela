#include "models/kandinsky_sr/pipeline.h"

#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/log.h"
#include "core/math.h"
#include "core/parse.h"
#include "core/perf.h"
#include "core/ring.h"
#include "core/safetensors.h"
#include "engine/options.h"
#include "models/common/vram.h"
#include "models/kandinsky_sr/config.h"
#include "models/kandinsky_sr/dit.h"
#include "models/kandinsky_sr/flux_vae.h"
#include "models/kandinsky_sr/kernels/ops.h"
#include "models/kandinsky_sr/options.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace h3::models::kandinsky_sr {
namespace {

namespace fs = std::filesystem;

constexpr float k_pi = 3.14159265358979323846f;
constexpr std::size_t k_align = 256;
constexpr std::size_t k_flux_vae_approx_weights_bytes = std::size_t(175) << 20;
constexpr std::size_t k_flux_vae_1024_scratch_bytes = std::size_t(1600) << 20;

enum class WeightAction : std::uint8_t { keep, reload_same_device, reload_new_device };

void check_cancelled(const std::atomic<bool>* flag) {
  if (flag && flag->load(std::memory_order_acquire)) throw std::runtime_error("cancelled");
}

void emit_progress(h3_progress_fn fn, void* ctx, h3_stage stage, int step, int total, const char* label = nullptr) noexcept {
  if (!fn) return;
  h3_progress_event ev{};
  ev.stage = stage;
  ev.step = step;
  ev.steps = total;
  ev.encode_ms = -1.0;
  ev.dit_ms = -1.0;
  ev.decode_ms = -1.0;
  ev.label = label;
  fn(ctx, &ev);
}

linear::Format detect_checkpoint_format(const Safetensors& ckpt, const ArchConfig& arch,
                                        const engine::Options& base) {
  const std::string probe = arch.key_prefix + "visual_transformer_blocks.0.self_attention.to_value.weight";
  const bool is_int8_ckpt = ckpt.has(probe) && ckpt.at(probe).dtype == Dtype::i8;
  if (base.overrides.weights.has_value()) {
    const linear::Format req = *base.overrides.weights;
    if (req == linear::Format::bf16 && is_int8_ckpt)
      throw parse::ValidationError("kandinsky_sr: cannot run INT8-ConvRot checkpoint with --quant dit=bf16");
    if (req == linear::Format::int8 && !is_int8_ckpt)
      throw parse::ValidationError("kandinsky_sr: cannot run BF16 checkpoint with --quant dit=int8");
    return req;
  }
  return is_int8_ckpt ? linear::Format::int8 : linear::Format::bf16;
}

void extract_padded_lq_tile_f32(const std::uint8_t* src_rgb_u8, int orig_h, int orig_w, int top, int left, int lq_tile,
                                float* dst_hwc) {
  constexpr float k_inv_255 = 1.0f / 255.0f;
  for (int y = 0; y < lq_tile; ++y) {
    const int sy = std::min(top + y, orig_h - 1);
    const std::uint8_t* srow = src_rgb_u8 + std::size_t(sy) * orig_w * 3;
    float* drow = dst_hwc + std::size_t(y) * lq_tile * 3;
    for (int x = 0; x < lq_tile; ++x) {
      const int sx = std::min(left + x, orig_w - 1);
      drow[std::size_t(x) * 3 + 0] = float(srow[std::size_t(sx) * 3 + 0]) * k_inv_255;
      drow[std::size_t(x) * 3 + 1] = float(srow[std::size_t(sx) * 3 + 1]) * k_inv_255;
      drow[std::size_t(x) * 3 + 2] = float(srow[std::size_t(sx) * 3 + 2]) * k_inv_255;
    }
  }
}

struct ConfigurePlan {
  fs::path ckpt_path;
  fs::path vae_path;
  fs::path spill_dir;
  int device = 0;
  std::size_t vram_budget_bytes = 0;
  plan::CudaGraph cuda_graph = plan::CudaGraph::auto_;
  ArchConfig arch{};
  ExecConfig exec{};
  Options sr_opts{};
  WeightAction action = WeightAction::reload_new_device;
  bool stage_swap = false;
  std::uint64_t dit_approx_bytes = 0;
};

class KandinskySrPipeline final : public engine::Pipeline {
 public:
  KandinskySrPipeline() = default;
  ~KandinskySrPipeline() noexcept override {
    if (device_ >= 0) release_vram(nullptr);
  }

  engine::ModelSpec spec() const override {
    return {.family = "kandinsky_sr",
            .total_blocks = arch_.depth,
            .spatial_multiple = 16,
            .latent_channels = arch_.latent_channels > 0 ? arch_.latent_channels : 16,
            .default_fps = 0.f,
            .supports_video = (arch_.variant == Variant::video_3d),
            .supports_audio = false,
            .requires_prompt = false,
            .is_upscaler = true};
  }

  engine::RenderMeta meta() const override {
    return {.family = "kandinsky_sr",
            .model = (arch_.variant == Variant::image_2d) ? "kandinsky-imagesr-2.0" : "kandinsky-vsr-2.0",
            .quant = (exec_.format == linear::Format::int8) ? "int8" : "bf16"};
  }

  void set_cancel_flag(const std::atomic<bool>* flag) noexcept override { cancel_flag_ = flag; }

  void configure(const engine::Options& opts, const gpu::Profile& profile, cudaStream_t stream, h3_progress_fn fn,
                 void* ctx) override {
    (void)profile;
    ConfigurePlan plan = build_plan(opts);

    if (plan.action == WeightAction::keep) {
      sr_opts_ = plan.sr_opts;
      cuda_graph_ = plan.cuda_graph;
      if (dit_ && dit_->resident_blocks() == arch_.depth && !stage_swap_) dit_->restore(stream);
      return;
    }

    if (plan.action == WeightAction::reload_same_device || plan.action == WeightAction::reload_new_device) {
      release_vram(stream);
    }

    gpu::DeviceGuard dg(plan.device);
    device_ = plan.device;
    ScopeGuard rollback([&] { release_vram(stream); });

    if (!plan.stage_swap) {
      emit_progress(fn, ctx, H3_STAGE_ENCODE_START, 0, 2, "load_vae");
      vae_ = FluxVae::load(plan.vae_path, plan.device, stream);
      emit_progress(fn, ctx, H3_STAGE_ENCODE_START, 1, 2, "load_dit");
      dit_ = KandinskyDit::load(plan.ckpt_path, plan.arch, plan.exec, plan.device, plan.vram_budget_bytes,
                                plan.spill_dir, stream);
      emit_progress(fn, ctx, H3_STAGE_ENCODE_DONE, 2, 2, "ready");
    } else {
      emit_progress(fn, ctx, H3_STAGE_ENCODE_DONE, 1, 1, "ready");
    }

    rollback.dismiss();
    ckpt_path_ = std::move(plan.ckpt_path);
    vae_path_ = std::move(plan.vae_path);
    spill_dir_ = std::move(plan.spill_dir);
    vram_budget_bytes_ = plan.vram_budget_bytes;
    cuda_graph_ = plan.cuda_graph;
    arch_ = std::move(plan.arch);
    exec_ = plan.exec;
    sr_opts_ = plan.sr_opts;
    stage_swap_ = plan.stage_swap;
    is_configured_ = true;
  }

  engine::RenderResult render(const h3_inputs& in, cudaStream_t stream, h3_progress_fn fn, void* ctx) override {
    if (!is_configured_) throw std::runtime_error("kandinsky_sr: pipeline is not configured");
    if (arch_.variant != Variant::image_2d)
      throw parse::ValidationError("kandinsky_sr: 3D Video SR (Phase 2) is not yet enabled");

    if (in.sheet_count > 1)
      throw parse::ValidationError("kandinsky_sr: 2D ImageSR accepts exactly one input image (got " +
                                   std::to_string(in.sheet_count) + ")");
    const h3_picture pic =
        (in.sheet_count > 0 && in.sheets) ? in.sheets[0] : h3_picture{in.sheet, in.sheet_width, in.sheet_height, 0, 0};
    if (!pic.rgb || pic.width <= 0 || pic.height <= 0)
      throw parse::ValidationError("kandinsky_sr: missing input image (pass --ref <image> or --sheet <image>)");

    const int scale_i = static_cast<int>(std::lround(sr_opts_.scale));
    const int tile_size = sr_opts_.has_explicit_tile_size ? sr_opts_.tile_size : (arch_.baked_latent_size * 8);
    float timestep = 0.0f;
    const int t_index =
        resolve_timestep_index(arch_, sr_opts_.scale, sr_opts_.creativity, sr_opts_.timestep, timestep);
    const TileGrid grid = compute_tile_grid(pic.height, pic.width, scale_i, tile_size, sr_opts_.overlap);
    const int lat_dim = tile_size / 8;

    gpu::DeviceGuard dg(device_);
    check_cancelled(cancel_flag_);

    using Clock = std::chrono::steady_clock;
    const auto t_start = Clock::now();
    double encode_ms = 0.0;
    double dit_ms = 0.0;
    double decode_ms = 0.0;

    const std::size_t out_pix = std::size_t(grid.out_h) * std::size_t(grid.out_w);
    std::vector<float> acc_rgb(out_pix * 3, 0.0f);
    std::vector<float> acc_w(out_pix, 0.0f);

    const std::size_t tile_rgb_bytes = std::size_t(tile_size) * tile_size * 3 * sizeof(float);
    const std::size_t lq_rgb_bytes = std::size_t(grid.lq_tile) * grid.lq_tile * 3 * sizeof(float);
    const std::size_t lat_f32_bytes = std::size_t(lat_dim) * lat_dim * 16 * sizeof(float);
    const std::size_t lat_bf16_bytes = std::size_t(lat_dim) * lat_dim * 16 * sizeof(__nv_bfloat16);
    const int total_tiles = grid.tile_count();

    int streamed_blocks_reported = 0;

    if (!stage_swap_) {
      if (!vae_) vae_ = FluxVae::load(vae_path_, device_, stream);
      if (!dit_) dit_ = KandinskyDit::load(ckpt_path_, arch_, exec_, device_, vram_budget_bytes_, spill_dir_, stream);
      dit_->restore(stream);
      streamed_blocks_reported = dit_->streamed_blocks();

      const std::size_t vae_ws_bytes = std::max(vae_->measure_encode(tile_size, tile_size),
                                                vae_->measure_decode(lat_dim, lat_dim));
      if (vae_scratch_.capacity() < vae_ws_bytes) vae_scratch_.resize(vae_ws_bytes);

      const std::size_t io_bytes = round_up(lq_rgb_bytes, k_align) + round_up(tile_rgb_bytes, k_align) +
                                   round_up(lat_f32_bytes, k_align) + round_up(lat_bf16_bytes, k_align) +
                                   round_up(lat_bf16_bytes, k_align);
      if (io_arena_.capacity() < io_bytes) io_arena_.resize(io_bytes);

      std::byte* io_base = io_arena_.at(0);
      std::size_t off = 0;
      auto take = [&](std::size_t b) {
        std::byte* p = io_base + off;
        off += round_up(b, k_align);
        return p;
      };
      auto* d_lq_rgb = reinterpret_cast<float*>(take(lq_rgb_bytes));
      auto* d_hr_rgb = reinterpret_cast<float*>(take(tile_rgb_bytes));
      auto* d_lat_f32 = reinterpret_cast<float*>(take(lat_f32_bytes));
      auto* d_lat_bf16 = reinterpret_cast<__nv_bfloat16*>(take(lat_bf16_bytes));
      auto* d_pred_tok = reinterpret_cast<__nv_bfloat16*>(take(lat_bf16_bytes));

      std::vector<float> h_lq_tile(std::size_t(grid.lq_tile) * grid.lq_tile * 3);
      std::vector<float> h_hr_tile(std::size_t(tile_size) * tile_size * 3);
      gpu::StreamSyncGuard sync_guard(stream);

      int tile_idx = 0;
      for (int r = 0; r < static_cast<int>(grid.tops.size()); ++r) {
        for (int c = 0; c < static_cast<int>(grid.lefts.size()); ++c, ++tile_idx) {
          check_cancelled(cancel_flag_);
          emit_progress(fn, ctx, H3_STAGE_SAMPLE_START, tile_idx, total_tiles, "upscale");
          extract_padded_lq_tile_f32(pic.rgb, pic.height, pic.width, grid.tops[static_cast<std::size_t>(r)],
                                     grid.lefts[static_cast<std::size_t>(c)], grid.lq_tile, h_lq_tile.data());

          const auto t0 = Clock::now();
          if (scale_i == 1) {
            CUDA_CHECK(cudaMemcpyAsync(d_hr_rgb, h_lq_tile.data(), tile_rgb_bytes, cudaMemcpyHostToDevice, stream));
          } else {
            CUDA_CHECK(cudaMemcpyAsync(d_lq_rgb, h_lq_tile.data(), lq_rgb_bytes, cudaMemcpyHostToDevice, stream));
            ops::bicubic_resize_rgb_f32(d_lq_rgb, d_hr_rgb, grid.lq_tile, grid.lq_tile, tile_size, tile_size, true,
                                        stream);
          }
          {
            nn::Ctx vctx = nn::Ctx::over(vae_scratch_.at(0), vae_scratch_.capacity(), stream);
            vae_->encode(vctx, d_hr_rgb, tile_size, tile_size, d_lat_f32);
          }
          ops::affine_f32_to_bf16(d_lat_f32, d_lat_bf16, 1.0f, 0.0f, std::size_t(lat_dim) * lat_dim * 16, stream);
          gpu::sync_setup(stream);
          const auto t1 = Clock::now();
          encode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();

          check_cancelled(cancel_flag_);
          dit_->forward_2d(d_lat_bf16, d_pred_tok, lat_dim, lat_dim, t_index, cuda_graph_, cancel_flag_, stream);
          ops::unpatchify_2d_flow_step(d_pred_tok, d_lat_f32, timestep, 1.0f / k_flux_vae_scaling_factor, d_lat_bf16,
                                       lat_dim, lat_dim, 16, arch_.patch_h, arch_.patch_w, stream);
          gpu::sync_setup(stream);
          const auto t2 = Clock::now();
          dit_ms += std::chrono::duration<double, std::milli>(t2 - t1).count();

          check_cancelled(cancel_flag_);
          {
            nn::Ctx vctx = nn::Ctx::over(vae_scratch_.at(0), vae_scratch_.capacity(), stream);
            vae_->decode(vctx, d_lat_bf16, lat_dim, lat_dim, d_hr_rgb);
          }
          CUDA_CHECK(cudaMemcpyAsync(h_hr_tile.data(), d_hr_rgb, tile_rgb_bytes, cudaMemcpyDeviceToHost, stream));
          gpu::sync_download(stream);
          const auto t3 = Clock::now();
          decode_ms += std::chrono::duration<double, std::milli>(t3 - t2).count();

          const bool no_top_ov = (r == 0) || (grid.tops[static_cast<std::size_t>(r)] >=
                                              grid.tops[static_cast<std::size_t>(r - 1)] + grid.lq_tile);
          const bool no_bot_ov = (r + 1 == static_cast<int>(grid.tops.size())) ||
                                 (grid.tops[static_cast<std::size_t>(r)] + grid.lq_tile <=
                                  grid.tops[static_cast<std::size_t>(r + 1)]);
          const bool no_left_ov = (c == 0) || (grid.lefts[static_cast<std::size_t>(c)] >=
                                               grid.lefts[static_cast<std::size_t>(c - 1)] + grid.lq_tile);
          const bool no_right_ov = (c + 1 == static_cast<int>(grid.lefts.size())) ||
                                   (grid.lefts[static_cast<std::size_t>(c)] + grid.lq_tile <=
                                    grid.lefts[static_cast<std::size_t>(c + 1)]);
          accumulate_tile_host(h_hr_tile.data(), tile_size, tile_size,
                               grid.tops[static_cast<std::size_t>(r)] * scale_i,
                               grid.lefts[static_cast<std::size_t>(c)] * scale_i, no_top_ov, no_bot_ov, no_left_ov,
                               no_right_ov, acc_rgb.data(), acc_w.data(), grid.out_h, grid.out_w);
        }
      }
      sync_guard.dismiss();
    } else {
      std::vector<std::vector<float>> host_lq_latents(static_cast<std::size_t>(total_tiles));
      std::vector<std::vector<__nv_bfloat16>> host_hr_latents(static_cast<std::size_t>(total_tiles));
      const std::size_t lat_elems = std::size_t(lat_dim) * lat_dim * 16;

      {
        const auto t0 = Clock::now();
        ScopeGuard vae_enc_cleanup([&] {
          vae_scratch_.release();
          io_arena_.release();
          if (vae_) {
            vae_->release_vram(stream);
            vae_.reset();
          }
        });
        vae_ = FluxVae::load(vae_path_, device_, stream);
        vae_scratch_.resize(vae_->measure_encode(tile_size, tile_size));
        io_arena_.resize(round_up(lq_rgb_bytes, k_align) + round_up(tile_rgb_bytes, k_align) +
                         round_up(lat_f32_bytes, k_align));
        std::byte* base = io_arena_.at(0);
        auto* d_lq_rgb = reinterpret_cast<float*>(base);
        auto* d_hr_rgb = reinterpret_cast<float*>(base + round_up(lq_rgb_bytes, k_align));
        auto* d_lat_f32 =
            reinterpret_cast<float*>(base + round_up(lq_rgb_bytes, k_align) + round_up(tile_rgb_bytes, k_align));

        std::vector<float> h_lq_tile(std::size_t(grid.lq_tile) * grid.lq_tile * 3);
        gpu::StreamSyncGuard sync_guard(stream);
        int idx = 0;
        for (int r = 0; r < static_cast<int>(grid.tops.size()); ++r) {
          for (int c = 0; c < static_cast<int>(grid.lefts.size()); ++c, ++idx) {
            check_cancelled(cancel_flag_);
            emit_progress(fn, ctx, H3_STAGE_ENCODE_START, idx, total_tiles, "encode");
            extract_padded_lq_tile_f32(pic.rgb, pic.height, pic.width, grid.tops[static_cast<std::size_t>(r)],
                                       grid.lefts[static_cast<std::size_t>(c)], grid.lq_tile, h_lq_tile.data());
            if (scale_i == 1) {
              CUDA_CHECK(cudaMemcpyAsync(d_hr_rgb, h_lq_tile.data(), tile_rgb_bytes, cudaMemcpyHostToDevice, stream));
            } else {
              CUDA_CHECK(cudaMemcpyAsync(d_lq_rgb, h_lq_tile.data(), lq_rgb_bytes, cudaMemcpyHostToDevice, stream));
              ops::bicubic_resize_rgb_f32(d_lq_rgb, d_hr_rgb, grid.lq_tile, grid.lq_tile, tile_size, tile_size, true,
                                          stream);
            }
            nn::Ctx vctx = nn::Ctx::over(vae_scratch_.at(0), vae_scratch_.capacity(), stream);
            vae_->encode(vctx, d_hr_rgb, tile_size, tile_size, d_lat_f32);
            host_lq_latents[static_cast<std::size_t>(idx)].resize(lat_elems);
            CUDA_CHECK(cudaMemcpyAsync(host_lq_latents[static_cast<std::size_t>(idx)].data(), d_lat_f32, lat_f32_bytes,
                                       cudaMemcpyDeviceToHost, stream));
            gpu::sync_download(stream);
          }
        }
        sync_guard.dismiss();
        encode_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
      }

      {
        const auto t1 = Clock::now();
        ScopeGuard dit_cleanup([&] {
          io_arena_.release();
          if (dit_) {
            dit_->release_vram(stream);
            dit_.reset();
          }
        });
        dit_ = KandinskyDit::load(ckpt_path_, arch_, exec_, device_, vram_budget_bytes_, spill_dir_, stream);
        streamed_blocks_reported = dit_->streamed_blocks();
        io_arena_.resize(round_up(lat_f32_bytes, k_align) + round_up(lat_bf16_bytes, k_align) +
                         round_up(lat_bf16_bytes, k_align));
        std::byte* base = io_arena_.at(0);
        auto* d_lat_f32 = reinterpret_cast<float*>(base);
        auto* d_lat_bf16 = reinterpret_cast<__nv_bfloat16*>(base + round_up(lat_f32_bytes, k_align));
        auto* d_pred_tok =
            reinterpret_cast<__nv_bfloat16*>(base + round_up(lat_f32_bytes, k_align) + round_up(lat_bf16_bytes, k_align));

        gpu::StreamSyncGuard sync_guard(stream);
        for (int idx = 0; idx < total_tiles; ++idx) {
          check_cancelled(cancel_flag_);
          emit_progress(fn, ctx, H3_STAGE_SAMPLE_START, idx, total_tiles, "denoise");
          CUDA_CHECK(cudaMemcpyAsync(d_lat_f32, host_lq_latents[static_cast<std::size_t>(idx)].data(), lat_f32_bytes,
                                     cudaMemcpyHostToDevice, stream));
          ops::affine_f32_to_bf16(d_lat_f32, d_lat_bf16, 1.0f, 0.0f, lat_elems, stream);
          dit_->forward_2d(d_lat_bf16, d_pred_tok, lat_dim, lat_dim, t_index, cuda_graph_, cancel_flag_, stream);
          ops::unpatchify_2d_flow_step(d_pred_tok, d_lat_f32, timestep, 1.0f / k_flux_vae_scaling_factor, d_lat_bf16,
                                       lat_dim, lat_dim, 16, arch_.patch_h, arch_.patch_w, stream);
          host_hr_latents[static_cast<std::size_t>(idx)].resize(lat_elems);
          CUDA_CHECK(cudaMemcpyAsync(host_hr_latents[static_cast<std::size_t>(idx)].data(), d_lat_bf16, lat_bf16_bytes,
                                     cudaMemcpyDeviceToHost, stream));
          gpu::sync_download(stream);
          host_lq_latents[static_cast<std::size_t>(idx)].clear();
          host_lq_latents[static_cast<std::size_t>(idx)].shrink_to_fit();
        }
        sync_guard.dismiss();
        dit_ms = std::chrono::duration<double, std::milli>(Clock::now() - t1).count();
      }

      {
        const auto t2 = Clock::now();
        ScopeGuard vae_dec_cleanup([&] {
          vae_scratch_.release();
          io_arena_.release();
          if (vae_) {
            vae_->release_vram(stream);
            vae_.reset();
          }
        });
        vae_ = FluxVae::load(vae_path_, device_, stream);
        vae_scratch_.resize(vae_->measure_decode(lat_dim, lat_dim));
        io_arena_.resize(round_up(lat_bf16_bytes, k_align) + round_up(tile_rgb_bytes, k_align));
        std::byte* base = io_arena_.at(0);
        auto* d_lat_bf16 = reinterpret_cast<__nv_bfloat16*>(base);
        auto* d_hr_rgb = reinterpret_cast<float*>(base + round_up(lat_bf16_bytes, k_align));

        std::vector<float> h_hr_tile(std::size_t(tile_size) * tile_size * 3);
        gpu::StreamSyncGuard sync_guard(stream);
        int idx = 0;
        for (int r = 0; r < static_cast<int>(grid.tops.size()); ++r) {
          for (int c = 0; c < static_cast<int>(grid.lefts.size()); ++c, ++idx) {
            check_cancelled(cancel_flag_);
            emit_progress(fn, ctx, H3_STAGE_DECODE_START, idx, total_tiles, "decode");
            CUDA_CHECK(cudaMemcpyAsync(d_lat_bf16, host_hr_latents[static_cast<std::size_t>(idx)].data(),
                                       lat_bf16_bytes, cudaMemcpyHostToDevice, stream));
            nn::Ctx vctx = nn::Ctx::over(vae_scratch_.at(0), vae_scratch_.capacity(), stream);
            vae_->decode(vctx, d_lat_bf16, lat_dim, lat_dim, d_hr_rgb);
            CUDA_CHECK(cudaMemcpyAsync(h_hr_tile.data(), d_hr_rgb, tile_rgb_bytes, cudaMemcpyDeviceToHost, stream));
            gpu::sync_download(stream);
            const bool no_top_ov = (r == 0) || (grid.tops[static_cast<std::size_t>(r)] >=
                                                grid.tops[static_cast<std::size_t>(r - 1)] + grid.lq_tile);
            const bool no_bot_ov = (r + 1 == static_cast<int>(grid.tops.size())) ||
                                   (grid.tops[static_cast<std::size_t>(r)] + grid.lq_tile <=
                                    grid.tops[static_cast<std::size_t>(r + 1)]);
            const bool no_left_ov = (c == 0) || (grid.lefts[static_cast<std::size_t>(c)] >=
                                                 grid.lefts[static_cast<std::size_t>(c - 1)] + grid.lq_tile);
            const bool no_right_ov = (c + 1 == static_cast<int>(grid.lefts.size())) ||
                                     (grid.lefts[static_cast<std::size_t>(c)] + grid.lq_tile <=
                                      grid.lefts[static_cast<std::size_t>(c + 1)]);
            accumulate_tile_host(h_hr_tile.data(), tile_size, tile_size,
                                 grid.tops[static_cast<std::size_t>(r)] * scale_i,
                                 grid.lefts[static_cast<std::size_t>(c)] * scale_i, no_top_ov, no_bot_ov, no_left_ov,
                                 no_right_ov, acc_rgb.data(), acc_w.data(), grid.out_h, grid.out_w);
          }
        }
        sync_guard.dismiss();
        decode_ms = std::chrono::duration<double, std::milli>(Clock::now() - t2).count();
      }
    }

    emit_progress(fn, ctx, H3_STAGE_DONE, total_tiles, total_tiles, "done");

    engine::RenderResult result;
    result.frame_count = 1;
    result.width = grid.crop_w;
    result.height = grid.crop_h;
    result.frames.resize(std::size_t(grid.crop_h) * std::size_t(grid.crop_w) * 3);
    finalize_accumulated_rgb_u8(acc_rgb.data(), acc_w.data(), grid.out_h, grid.out_w, grid.crop_h, grid.crop_w,
                                result.frames.data());
    result.encode_ms = encode_ms;
    result.sample_ms = dit_ms;
    result.decode_ms = decode_ms;
    result.step_ms = {dit_ms};

    const double total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
    perf::state().emit(streamed_blocks_reported, arch_.depth, encode_ms, dit_ms, decode_ms, total_ms);
    return result;
  }

  void free_vram(cudaStream_t stream) override {
    if (device_ < 0) return;
    gpu::DeviceGuard dg(device_);
    if (stream) gpu::sync_setup(stream);
    vae_scratch_.release();
    io_arena_.release();
    if (vae_) {
      vae_->release_vram(stream);
      vae_.reset();
    }
    if (dit_) {
      dit_->park(stream, HostPin::unpinned);
    }
  }

  void release_vram(cudaStream_t stream) noexcept override {
    if (device_ < 0) return;
    gpu::NothrowDeviceGuard dg(device_);
    if (stream) gpu::drain_teardown(stream);
    vae_scratch_.release();
    io_arena_.release();
    if (vae_) {
      vae_->release_vram(stream);
      vae_.reset();
    }
    if (dit_) {
      dit_->release_vram(stream);
      dit_.reset();
    }
  }

 private:
  ConfigurePlan build_plan(const engine::Options& opts) const {
    ConfigurePlan plan;
    plan.ckpt_path = opts.checkpoint;
    plan.spill_dir = opts.spill_dir;
    plan.device = opts.device;
    plan.vram_budget_bytes = opts.vram_budget_bytes;
    plan.cuda_graph = opts.cuda_graph.value_or(plan::CudaGraph::auto_);
    plan.sr_opts = parse_sr(opts);

    const Safetensors ckpt(opts.checkpoint);
    plan.arch = load_arch(ckpt);
    validate_against_arch(plan.sr_opts, opts, plan.arch);
    plan.vae_path = resolve_vae_path(plan.sr_opts, opts, plan.arch);
    {
      const Safetensors vae_st(plan.vae_path);
      FluxVae::validate_checkpoint(vae_st);
    }

    plan.exec.format = detect_checkpoint_format(ckpt, plan.arch, opts);
    plan.exec.path = linear::Path::base;
    plan.exec.attn = AttnKind::dense;
    plan.dit_approx_bytes = static_cast<std::uint64_t>(ckpt.total_bytes());

    const std::size_t usable = vram::usable_bytes_or_fallback(opts.device, 0, opts.vram_budget_bytes);
    const std::size_t coresident_need =
        plan.dit_approx_bytes + k_flux_vae_approx_weights_bytes + k_flux_vae_1024_scratch_bytes + (std::size_t(128) << 20);
    plan.stage_swap = (usable < coresident_need);

    if (!is_configured_ || device_ != plan.device) {
      plan.action = WeightAction::reload_new_device;
    } else if (ckpt_path_ != plan.ckpt_path || vae_path_ != plan.vae_path || exec_.format != plan.exec.format ||
               vram_budget_bytes_ != plan.vram_budget_bytes || stage_swap_ != plan.stage_swap) {
      plan.action = WeightAction::reload_same_device;
    } else {
      plan.action = WeightAction::keep;
    }
    return plan;
  }

  bool is_configured_ = false;
  int device_ = -1;
  fs::path ckpt_path_;
  fs::path vae_path_;
  fs::path spill_dir_;
  std::size_t vram_budget_bytes_ = 0;
  plan::CudaGraph cuda_graph_ = plan::CudaGraph::auto_;
  ArchConfig arch_{};
  ExecConfig exec_{};
  Options sr_opts_{};
  bool stage_swap_ = false;
  const std::atomic<bool>* cancel_flag_ = nullptr;

  std::unique_ptr<FluxVae> vae_;
  std::unique_ptr<KandinskyDit> dit_;
  Arena vae_scratch_;
  Arena io_arena_;
};

std::optional<engine::ModelSpec> probe_checkpoint(const Safetensors& ckpt) {
  const auto arch = probe_arch(ckpt);
  if (!arch) return std::nullopt;
  return engine::ModelSpec{
      .family = "kandinsky_sr",
      .total_blocks = arch->depth,
      .spatial_multiple = 16,
      .latent_channels = arch->latent_channels,
      .default_fps = 0.f,
      .supports_video = (arch->variant == Variant::video_3d),
      .supports_audio = false,
      .requires_prompt = false,
      .is_upscaler = true,
  };
}

fs::path find_default_ckpt(std::span<const parse::ModelRoot>, bool) { return {}; }

std::unique_ptr<engine::Pipeline> create_pipeline() { return std::make_unique<KandinskySrPipeline>(); }

void reject_quantize(const engine::Options&, const fs::path&, cudaStream_t, h3_progress_fn, void*) {
  throw parse::ValidationError("kandinsky_sr: use pre-quantized INT8-ConvRot or BF16 checkpoints");
}

}

std::vector<int> tile_positions(int length, int tile, int stride) {
  H3_CHECK(length > 0 && tile > 0 && stride > 0, "tile_positions: invalid dims");
  if (length <= tile) return {0};
  std::vector<int> pos;
  for (int p = 0; p < length - tile; p += stride) pos.push_back(p);
  if (pos.empty() || pos.back() + tile < length) pos.push_back(length - tile);
  return pos;
}

TileGrid compute_tile_grid(int height, int width, int scale, int tile_size, float overlap) {
  H3_CHECK(height > 0 && width > 0, "compute_tile_grid: image dims must be positive");
  H3_CHECK(scale == 1 || scale == 2 || scale == 4, "compute_tile_grid: scale must be 1, 2, or 4");
  H3_CHECK(tile_size > 0 && (tile_size % scale) == 0 && (tile_size % 16) == 0,
           "compute_tile_grid: tile_size must be a positive multiple of 16 and scale");
  H3_CHECK(std::isfinite(overlap) && overlap >= 0.f && overlap < 0.5f,
           "compute_tile_grid: overlap must lie in [0.0, 0.5)");

  TileGrid g;
  g.orig_h = height;
  g.orig_w = width;
  g.scale = scale;
  g.tile_size = tile_size;
  g.lq_tile = tile_size / scale;
  g.stride = std::max(1, static_cast<int>(double(g.lq_tile) * (1.0 - double(overlap))));
  g.padded_h = std::max(height, g.lq_tile);
  g.padded_w = std::max(width, g.lq_tile);
  g.out_h = g.padded_h * scale;
  g.out_w = g.padded_w * scale;
  g.crop_h = height * scale;
  g.crop_w = width * scale;

  const std::uint64_t total_out_pixels = std::uint64_t(g.out_h) * std::uint64_t(g.out_w);
  if (total_out_pixels > k_max_sr_pixels) {
    throw parse::ValidationError(std::format("kandinsky_sr: output resolution {}x{} exceeds 16384x16384 limit",
                                             g.out_w, g.out_h));
  }
  g.tops = tile_positions(g.padded_h, g.lq_tile, g.stride);
  g.lefts = tile_positions(g.padded_w, g.lq_tile, g.stride);
  return g;
}

std::vector<float> boundary_aware_hann_1d(int length, bool start_border, bool end_border) {
  H3_CHECK(length > 0, "boundary_aware_hann_1d: length must be positive");
  std::vector<float> w(static_cast<std::size_t>(length));
  const double two_pi_over_n = (2.0 * double(k_pi)) / double(length);
  for (int i = 0; i < length; ++i) {
    w[static_cast<std::size_t>(i)] = static_cast<float>(0.5 - 0.5 * std::cos(two_pi_over_n * double(i)));
  }
  const int half = length / 2;
  if (start_border) {
    for (int i = 0; i < half; ++i) w[static_cast<std::size_t>(i)] = 1.0f;
  }
  if (end_border) {
    for (int i = half; i < length; ++i) w[static_cast<std::size_t>(i)] = 1.0f;
  }
  return w;
}

void accumulate_tile_host(const float* tile_rgb_hwc, int tile_h, int tile_w, int top_hr, int left_hr, bool is_top,
                          bool is_bottom, bool is_left, bool is_right, float* acc_rgb_hwc, float* weight_hw, int out_h,
                          int out_w) {
  H3_CHECK(tile_rgb_hwc && acc_rgb_hwc && weight_hw, "accumulate_tile_host: null pointer");
  H3_CHECK(top_hr >= 0 && left_hr >= 0 && top_hr + tile_h <= out_h && left_hr + tile_w <= out_w,
           "accumulate_tile_host: tile out of bounds");
  const std::vector<float> wy = boundary_aware_hann_1d(tile_h, is_top, is_bottom);
  const std::vector<float> wx = boundary_aware_hann_1d(tile_w, is_left, is_right);

  for (int y = 0; y < tile_h; ++y) {
    const float w_y = wy[static_cast<std::size_t>(y)];
    const std::size_t src_row = std::size_t(y) * std::size_t(tile_w);
    const std::size_t dst_row = std::size_t(top_hr + y) * std::size_t(out_w) + std::size_t(left_hr);
    for (int x = 0; x < tile_w; ++x) {
      const float w = w_y * wx[static_cast<std::size_t>(x)];
      const std::size_t si = (src_row + std::size_t(x)) * 3;
      const std::size_t di = (dst_row + std::size_t(x)) * 3;
      acc_rgb_hwc[di + 0] += tile_rgb_hwc[si + 0] * w;
      acc_rgb_hwc[di + 1] += tile_rgb_hwc[si + 1] * w;
      acc_rgb_hwc[di + 2] += tile_rgb_hwc[si + 2] * w;
      weight_hw[dst_row + std::size_t(x)] += w;
    }
  }
}

void finalize_accumulated_rgb_u8(const float* acc_rgb_hwc, const float* weight_hw, int out_h, int out_w, int crop_h,
                                 int crop_w, std::uint8_t* dst_rgb_u8) {
  H3_CHECK(acc_rgb_hwc && weight_hw && dst_rgb_u8, "finalize_accumulated_rgb_u8: null pointer");
  H3_CHECK(crop_h > 0 && crop_w > 0 && crop_h <= out_h && crop_w <= out_w,
           "finalize_accumulated_rgb_u8: invalid crop");
  for (int y = 0; y < crop_h; ++y) {
    const std::size_t src_row = std::size_t(y) * std::size_t(out_w);
    const std::size_t dst_row = std::size_t(y) * std::size_t(crop_w);
    for (int x = 0; x < crop_w; ++x) {
      const float inv_w = 1.0f / std::max(weight_hw[src_row + std::size_t(x)], 1e-6f);
      const std::size_t si = (src_row + std::size_t(x)) * 3;
      const std::size_t di = (dst_row + std::size_t(x)) * 3;
      for (int ch = 0; ch < 3; ++ch) {
        const float v = std::clamp(acc_rgb_hwc[si + std::size_t(ch)] * inv_w, 0.0f, 1.0f);
        dst_rgb_u8[di + std::size_t(ch)] = static_cast<std::uint8_t>(std::lround(v * 255.0f));
      }
    }
  }
}

engine::Family family() {
  return engine::Family{
      .name = "kandinsky_sr",
      .probe = probe_checkpoint,
      .options = option_defs,
      .validate = validate,
      .find_default_ckpt = find_default_ckpt,
      .create = create_pipeline,
      .quantize = reject_quantize,
  };
}

}
