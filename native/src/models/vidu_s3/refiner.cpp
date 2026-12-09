#include "models/vidu_s3/refiner.h"

#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/duty.h"
#include "core/log.h"
#include "core/parse.h"
#include "core/perf.h"
#include "core/sha256.h"
#include "kernels/linear/blas.h"
#include "kernels/norm/norm.h"
#include "models/common/vram.h"
#include "models/vidu_s3/kernels/rope_adaln.h"
#include "models/vidu_s3/kernels/upscaler.h"

#include <algorithm>
#include <array>
#include <format>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace h3::vidu_s3 {
namespace {

constexpr int k_upscaler_gn_groups = 32;
constexpr float k_upscaler_gn_eps = 1e-5f;
constexpr float k_rms_eps = 1e-6f;

void run_conv3d_k3_f32(const RefinerConv3dView& conv, const float* x_cthw, int t, int h, int w, float* y_cthw,
                       float* col, const nn::Workspace& blas_ws, cudaStream_t stream) {
  const int hw = h * w;
  const int k = conv.c_in * 9;
  const std::size_t tap_elems = static_cast<std::size_t>(conv.c_out) * static_cast<std::size_t>(k);
  const int ldc = t * hw;
  for (int t_in = 0; t_in < t; ++t_in) {
    kernels::im2col_2d_f32(x_cthw, col, conv.c_in, t, t_in, h, w, stream);
    for (int kt = 0; kt < 3; ++kt) {
      const int t_out = t_in + 1 - kt;
      if (t_out < 0 || t_out >= t) continue;
      const float beta = (t_in == std::max(0, t_out - 1)) ? 0.0f : 1.0f;
      const float* w_kt = conv.w_kt + static_cast<std::size_t>(kt) * tap_elems;
      float* y_frame = y_cthw + static_cast<std::size_t>(t_out) * static_cast<std::size_t>(hw);
      linear::sgemm_rm(false, false, conv.c_out, hw, k, 1.0f, w_kt, k, col, hw, beta, y_frame, ldc, false,
                       blas_ws.data, blas_ws.bytes, stream);
    }
  }
}

void run_upscale_block(const RefinerUpscaleBlockView& blk, const float* x_in, int t, int h, int w, int c, float* tmp,
                       float* out, float* col, const nn::Workspace& blas_ws, cudaStream_t stream) {
  run_conv3d_k3_f32(blk.conv1, x_in, t, h, w, tmp, col, blas_ws, stream);
  kernels::group_norm_silu_f32(tmp, blk.conv1.bias, blk.norm1.weight, blk.norm1.bias, nullptr, out, c, t, h, w,
                               k_upscaler_gn_groups, k_upscaler_gn_eps, stream);
  run_conv3d_k3_f32(blk.conv2, out, t, h, w, tmp, col, blas_ws, stream);
  kernels::group_norm_silu_f32(tmp, blk.conv2.bias, blk.norm2.weight, blk.norm2.bias, x_in, out, c, t, h, w,
                               k_upscaler_gn_groups, k_upscaler_gn_eps, stream);
}

void project_qkv_rope(nn::Ctx& ctx, const RefinerStreamWeights& sw, const __nv_bfloat16* x, const float* scale,
                      const std::int32_t* selector, const float* cos, const float* sin, int tokens, int heads,
                      int head_dim, const std::array<int, 3>& widths, int axis_count, __nv_bfloat16* q_out,
                      __nv_bfloat16* k_out, __nv_bfloat16* v_out, cudaStream_t stream) {
  const int hidden = heads * head_dim;
  auto sc = ctx.scope();
  auto x_mod = ctx.alloc<__nv_bfloat16>(tokens, hidden);
  auto qkv = ctx.alloc<__nv_bfloat16>(tokens, 3 * hidden);
  if (!ctx.is_measuring()) {
    kernels::refiner_affine(x, scale, nullptr, selector, tokens, hidden, k_rms_eps, x_mod.data, stream);
  }
  run_linear(ctx, sw.qkv, x_mod.data, tokens, qkv.data, stream);
  if (ctx.is_measuring()) return;
  const kernels::QkNormRopeArgs base{.in = qkv.data,
                                     .out = q_out,
                                     .weight = sw.q_ln,
                                     .cos = cos,
                                     .sin = sin,
                                     .tokens = tokens,
                                     .heads = heads,
                                     .head_dim = head_dim,
                                     .in_row_stride = 3LL * hidden,
                                     .in_head_stride = 3LL * head_dim,
                                     .out_row_stride = hidden,
                                     .out_head_stride = head_dim,
                                     .widths = {widths[0], widths[1], widths[2]},
                                     .axis_count = axis_count,
                                     .eps = k_rms_eps,
                                     .broadcast = false,
                                     .fused = false};
  kernels::qk_norm_rope_fp32(base, stream);
  kernels::QkNormRopeArgs k_args = base;
  k_args.in = qkv.data + head_dim;
  k_args.out = k_out;
  k_args.weight = sw.k_ln;
  kernels::qk_norm_rope_fp32(k_args, stream);
  kernels::extract_v_interleaved_bf16(qkv.data, v_out, tokens, heads, head_dim, stream);
}

void run_proj_gate(nn::Ctx& ctx, const LinearSlot& proj, const __nv_bfloat16* attn_slice, __nv_bfloat16* stream_x,
                   const float* gate, const std::int32_t* selector, int tokens, int hidden, cudaStream_t stream) {
  auto sc = ctx.scope();
  auto out = ctx.alloc<__nv_bfloat16>(tokens, hidden);
  run_linear(ctx, proj, attn_slice, tokens, out.data, stream);
  if (!ctx.is_measuring()) {
    kernels::refiner_affine(out.data, gate, stream_x, selector, tokens, hidden, k_rms_eps, stream_x, stream);
  }
}

void run_mlp_gate(nn::Ctx& ctx, const RefinerStreamWeights& sw, __nv_bfloat16* stream_x, const float* mlp_scale,
                  const float* mlp_gate, const std::int32_t* selector, int tokens, int hidden, cudaStream_t stream) {
  auto sc = ctx.scope();
  auto in = ctx.alloc<__nv_bfloat16>(tokens, hidden);
  auto upd = ctx.alloc<__nv_bfloat16>(tokens, hidden);
  if (!ctx.is_measuring()) {
    kernels::refiner_affine(stream_x, mlp_scale, nullptr, selector, tokens, hidden, k_rms_eps, in.data, stream);
  }
  run_gated_mlp(ctx, sw.fc1, sw.fc2, in.data, tokens, upd.data, stream);
  if (!ctx.is_measuring()) {
    kernels::refiner_affine(upd.data, mlp_gate, stream_x, selector, tokens, hidden, k_rms_eps, stream_x, stream);
  }
}

void run_refiner_block(nn::Ctx& ctx, const BackboneConfig& cfg, const RefinerBlockWeights& bw, __nv_bfloat16* video,
                       __nv_bfloat16* audio, int tokens_v, int tokens_a, const std::int32_t* selector,
                       int fixed_mod_idx, const float* cos_v, const float* sin_v, const float* cos_a,
                       const float* sin_a, bool use_sage, const attn::Device& attn_dev, attn::Path sage_path,
                       cudaStream_t stream) {
  const int hidden = cfg.hidden;
  const int heads = cfg.heads;
  const int head_dim = cfg.head_dim;
  const int tokens_total = tokens_v + tokens_a;
  const std::size_t mod_off =
      selector ? std::size_t{0} : (static_cast<std::size_t>(fixed_mod_idx) * static_cast<std::size_t>(hidden));
  const float* x_scale = bw.video.scale ? (bw.video.scale + mod_off) : nullptr;
  const float* x_gate = bw.video.gate ? (bw.video.gate + mod_off) : nullptr;
  const float* x_mlp_scale = bw.video.mlp_scale ? (bw.video.mlp_scale + mod_off) : nullptr;
  const float* x_mlp_gate = bw.video.mlp_gate ? (bw.video.mlp_gate + mod_off) : nullptr;

  {
    auto attn_sc = ctx.scope();
    auto attn_out = ctx.alloc<__nv_bfloat16>(tokens_total, hidden);
    {
      auto qkv_sc = ctx.scope();
      auto q_joint = ctx.alloc<__nv_bfloat16>(tokens_total, hidden);
      auto k_joint = ctx.alloc<__nv_bfloat16>(tokens_total, hidden);
      auto v_joint = ctx.alloc<__nv_bfloat16>(tokens_total, hidden);

      const std::array<int, 3> v_widths = {head_dim >> 2, (3 * head_dim) >> 3, (3 * head_dim) >> 3};
      project_qkv_rope(ctx, bw.video, video, x_scale, selector, cos_v, sin_v, tokens_v, heads, head_dim, v_widths, 3,
                       q_joint.data, k_joint.data, v_joint.data, stream);
      if (tokens_a > 0) {
        const std::size_t a_off = static_cast<std::size_t>(tokens_v) * static_cast<std::size_t>(hidden);
        const std::array<int, 3> a_widths = {head_dim >> 2, 0, 0};
        project_qkv_rope(ctx, bw.audio, audio, bw.audio.scale, nullptr, cos_a, sin_a, tokens_a, heads, head_dim,
                         a_widths, 1, q_joint.data + a_off, k_joint.data + a_off, v_joint.data + a_off, stream);
      }

      attend_qkv(ctx, q_joint.data, k_joint.data, v_joint.data, tokens_total, tokens_total, heads, head_dim, use_sage,
                 attn_dev, sage_path, attn_out.data, stream);
    }

    run_proj_gate(ctx, bw.video.proj, attn_out.data, video, x_gate, selector, tokens_v, hidden, stream);
    if (tokens_a > 0) {
      const std::size_t a_off = static_cast<std::size_t>(tokens_v) * static_cast<std::size_t>(hidden);
      run_proj_gate(ctx, bw.audio.proj, attn_out.data + a_off, audio, bw.audio.gate, nullptr, tokens_a, hidden, stream);
    }
  }

  run_mlp_gate(ctx, bw.video, video, x_mlp_scale, x_mlp_gate, selector, tokens_v, hidden, stream);
  if (tokens_a > 0) {
    run_mlp_gate(ctx, bw.audio, audio, bw.audio.mlp_scale, bw.audio.mlp_gate, nullptr, tokens_a, hidden, stream);
  }
}

}  // namespace

std::uint64_t frame_noise_seed(std::uint64_t seed, int frame_idx) {
  const std::string key = "astra-windowed-refiner-v1:" + std::to_string(seed) + ":" + std::to_string(frame_idx);
  const std::array<std::uint8_t, 32> digest = Sha256::bytes(key.data(), key.size());
  std::uint64_t v = 0;
  for (int i = 0; i < 8; ++i) v |= (static_cast<std::uint64_t>(digest[static_cast<std::size_t>(i)]) << (8 * i));
  return v & 0x7FFFFFFFFFFFFFFFULL;
}

Refiner::~Refiner() noexcept { free_vram(nullptr); }

Refiner::Refiner(Refiner&& other) noexcept
    : cfg_(other.cfg_),
      fixed_layout_(other.fixed_layout_),
      block_layout_(other.block_layout_),
      s_(std::exchange(other.s_, {})),
      fixed_host_(std::move(other.fixed_host_)),
      layer_store_(std::move(other.layer_store_)),
      layer_pieces_(std::move(other.layer_pieces_)),
      fixed_arena_(std::move(other.fixed_arena_)),
      blocks_arena_(std::move(other.blocks_arena_)),
      uploader_(std::move(other.uploader_)) {}

Refiner& Refiner::operator=(Refiner&& other) noexcept {
  if (this != &other) {
    free_vram(nullptr);
    cfg_ = other.cfg_;
    fixed_layout_ = other.fixed_layout_;
    block_layout_ = other.block_layout_;
    s_ = std::exchange(other.s_, {});
    fixed_host_ = std::move(other.fixed_host_);
    layer_store_ = std::move(other.layer_store_);
    layer_pieces_ = std::move(other.layer_pieces_);
    fixed_arena_ = std::move(other.fixed_arena_);
    blocks_arena_ = std::move(other.blocks_arena_);
    uploader_ = std::move(other.uploader_);
  }
  return *this;
}

void Refiner::set_vram_budget(std::size_t bytes, cudaStream_t stream) {
  if (bytes == s_.vram_budget_bytes) return;
  s_.vram_budget_bytes = bytes;
  if (!s_.has_gpu_weights && blocks_arena_.capacity() == 0) return;
  gpu::DeviceGuard dg(s_.device);
  if (s_.has_gpu_weights) gpu::sync_setup(stream);
  if (uploader_) uploader_->drain();
  blocks_arena_.release();
  s_.resident_layers = 0;
  s_.ring_slots = 0;
  s_.has_gpu_weights = false;
}

void Refiner::free_vram(cudaStream_t stream) noexcept {
  if (s_.device < 0) return;
  gpu::NothrowDeviceGuard dg(s_.device);
  if (stream) gpu::drain_teardown(stream);
  if (uploader_) {
    uploader_->drain();
    uploader_->release_gpu();
  }
  blocks_arena_.release();
  fixed_arena_.release();
  s_.resident_layers = 0;
  s_.ring_slots = 0;
  s_.has_gpu_weights = false;
  s_.fixed_uploaded = false;
}

void Refiner::ensure_device_weights(std::size_t scratch_need_bytes, bool scratch_preallocated, cudaStream_t stream) {
  if (s_.has_gpu_weights) return;
  const std::size_t cap_bytes = s_.vram_budget_bytes > 0 ? s_.vram_budget_bytes : parse::default_vram_budget_bytes();
  const std::size_t owned_bytes = fixed_arena_.capacity() + blocks_arena_.capacity();
  const std::size_t cap_avail =
      cap_bytes > 0 ? vram::sat_sub(vram::budget_from_raw(vram::sat_sub(cap_bytes, vram::k_ctx_overhead_bytes)),
                                    vram::sat_add(s_.fixed_bytes, scratch_need_bytes))
                    : std::numeric_limits<std::size_t>::max();
  const std::size_t hw_fixed = scratch_preallocated ? s_.fixed_bytes : vram::sat_add(s_.fixed_bytes, scratch_need_bytes);
  const std::size_t avail = std::min(vram::usable_bytes_or_fallback(s_.device, owned_bytes, 0, hw_fixed), cap_avail);
  std::vector<std::size_t> block_bytes(static_cast<std::size_t>(cfg_.layers), s_.layer_slot_bytes);
  const vram::RingPlan plan = vram::pick_ring_plan(avail, block_bytes, s_.layer_slot_bytes, 22.0, 1.0);

  if (!uploader_) uploader_ = std::make_unique<PinnedUploader>("vidu_refiner_upload");

  if (!s_.fixed_uploaded || fixed_arena_.capacity() != s_.fixed_bytes) {
    s_.fixed_uploaded = false;
    fixed_arena_.resize(s_.fixed_bytes);
    uploader_->upload(fixed_arena_.at(0), fixed_host_.data(), s_.fixed_bytes, stream);
    s_.fixed_uploaded = true;
  }

  const std::size_t blocks_need = static_cast<std::size_t>(plan.resident_layers + plan.ring_slots) * s_.layer_slot_bytes;
  if (blocks_arena_.capacity() != blocks_need) blocks_arena_.resize(blocks_need);

  for (int layer = 0; layer < plan.resident_layers; ++layer) {
    std::byte* const dst = blocks_arena_.at(static_cast<std::size_t>(layer) * s_.layer_slot_bytes);
    const ByteSource src = layer_store_.source(layer);
    if (layer_store_.is_pinned() && !src.file) {
      CUDA_CHECK(cudaMemcpyAsync(dst, src.ptr(), src.bytes, cudaMemcpyHostToDevice, stream));
    } else {
      uploader_->upload(dst, src, stream);
    }
  }

  s_.resident_layers = plan.resident_layers;
  s_.ring_slots = plan.ring_slots;
  s_.has_gpu_weights = true;

  if (s_.resident_layers == cfg_.layers) {
    uploader_->drain();
    uploader_->release_gpu();
  } else {
    perf::state().note("vidu_refiner_ring_stream", "vram_budget_streamed");
    log("[tela:perf]",
        std::format("event=vidu_refiner_residency resident={}/{} ring_slots={} slot_mb={:.1f}", s_.resident_layers,
                    cfg_.layers, s_.ring_slots, static_cast<double>(s_.layer_slot_bytes) / 1048576.0));
  }
}

std::size_t Refiner::upscale_scratch_bytes(int t, int h_lr, int w_lr) const {
  H3_CHECK(s_.loaded, "vidu_s3::Refiner::upscale_scratch_bytes: refiner not loaded");
  nn::Ctx m = nn::Ctx::measure();
  upscale_impl(m, nullptr, t, h_lr, w_lr, nullptr, nullptr);
  return m.total_bytes();
}

void Refiner::upscale(nn::Ctx& ctx, const float* lr_latent_f32, int t, int h_lr, int w_lr, float* hr_out_f32,
                      cudaStream_t stream) {
  H3_CHECK(s_.loaded, "vidu_s3::Refiner::upscale: refiner not loaded");
  if (ctx.is_measuring()) {
    upscale_impl(ctx, nullptr, t, h_lr, w_lr, nullptr, nullptr);
    return;
  }
  H3_CHECK(lr_latent_f32 != nullptr && hr_out_f32 != nullptr, "vidu_s3::Refiner::upscale: null buffer");
  const cudaStream_t run_stream = stream ? stream : ctx.stream;
  gpu::DeviceGuard dg(s_.device);
  ensure_device_weights(ctx.scratch.limit, ctx.scratch.base != nullptr, run_stream);
  upscale_impl(ctx, lr_latent_f32, t, h_lr, w_lr, hr_out_f32, run_stream);
}

void Refiner::upscale_impl(nn::Ctx& ctx, const float* lr_latent_f32, int t, int h_lr, int w_lr, float* hr_out_f32,
                           cudaStream_t stream) const {
  H3_CHECK(t > 0 && h_lr > 0 && w_lr > 0, "vidu_s3::Refiner::upscale: invalid dims");
  const int c_in = cfg_.video_channels;
  const int c_up = cfg_.upscaler_channels;
  const int h_hr = h_lr * 2;
  const int w_hr = w_lr * 2;
  const int hw_lr = h_lr * w_lr;
  const int hw_hr = h_hr * w_hr;

  const RefinerFixedWeights fw =
      bind_fixed_weights(ctx.is_measuring() ? nullptr : fixed_arena_.at(0), cfg_, fixed_layout_, ctx.is_measuring());

  auto outer = ctx.scope();
  auto blas_ws = ctx.alloc_ws(k_blas_ws_bytes);
  auto hr_ping = ctx.alloc<float>(c_up * t, hw_hr);

  {
    auto lr_sc = ctx.scope();
    auto lr_a = ctx.alloc<float>(c_up * t, hw_lr);
    auto lr_b = ctx.alloc<float>(c_up * t, hw_lr);
    auto lr_c = ctx.alloc<float>(c_up * t, hw_lr);
    auto col_lr = ctx.alloc<float>(std::max(c_in, c_up) * 9, hw_lr);
    auto up_frame = ctx.alloc<float>(4 * c_up, hw_lr);

    if (!ctx.is_measuring()) {
      run_conv3d_k3_f32(fw.initial_conv, lr_latent_f32, t, h_lr, w_lr, lr_b.data, col_lr.data, blas_ws, stream);
      kernels::group_norm_silu_f32(lr_b.data, fw.initial_conv.bias, fw.initial_norm.weight, fw.initial_norm.bias,
                                   nullptr, lr_a.data, c_up, t, h_lr, w_lr, k_upscaler_gn_groups, k_upscaler_gn_eps,
                                   stream);
      float* cur = lr_a.data;
      float* tmp = lr_b.data;
      float* nxt = lr_c.data;
      for (int i = 0; i < cfg_.upscaler_blocks; ++i) {
        run_upscale_block(fw.res_blocks[static_cast<std::size_t>(i)], cur, t, h_lr, w_lr, c_up, tmp, nxt, col_lr.data,
                          blas_ws, stream);
        std::swap(cur, nxt);
      }
      const int k_up = c_up * 9;
      for (int ti = 0; ti < t; ++ti) {
        kernels::im2col_2d_f32(cur, col_lr.data, c_up, t, ti, h_lr, w_lr, stream);
        linear::sgemm_rm(false, false, 4 * c_up, hw_lr, k_up, 1.0f, fw.upsampler_conv.w, k_up, col_lr.data, hw_lr,
                         0.0f, up_frame.data, hw_lr, false, blas_ws.data, blas_ws.bytes, stream);
        kernels::pixel_shuffle_2x_f32(up_frame.data, fw.upsampler_conv.bias, hr_ping.data, c_up, t, ti, h_lr, w_lr,
                                      stream);
      }
    }
  }

  {
    auto hr_sc = ctx.scope();
    auto hr_b = ctx.alloc<float>(c_up * t, hw_hr);
    auto hr_c = ctx.alloc<float>(c_up * t, hw_hr);
    auto col_hr = ctx.alloc<float>(c_up * 9, hw_hr);
    if (!ctx.is_measuring()) {
      float* cur = hr_ping.data;
      float* tmp = hr_b.data;
      float* nxt = hr_c.data;
      for (int i = 0; i < cfg_.upscaler_blocks; ++i) {
        run_upscale_block(fw.post_res_blocks[static_cast<std::size_t>(i)], cur, t, h_hr, w_hr, c_up, tmp, nxt,
                          col_hr.data, blas_ws, stream);
        std::swap(cur, nxt);
      }
      run_conv3d_k3_f32(fw.final_conv, cur, t, h_hr, w_hr, hr_out_f32, col_hr.data, blas_ws, stream);
      kernels::bilinear_2x_add_f32(lr_latent_f32, fw.final_conv.bias, hr_out_f32, c_in, t, h_lr, w_lr, stream);
    }
  }
}

std::size_t Refiner::scratch_bytes(const WindowShape& shape) const {
  H3_CHECK(s_.loaded, "vidu_s3::Refiner::scratch_bytes: refiner not loaded");
  WindowInput dummy{};
  dummy.t_window = shape.t_window;
  dummy.h_lr = shape.h_lr;
  dummy.w_lr = shape.w_lr;
  dummy.prefix_frames = shape.prefix_frames;
  dummy.audio_tokens = shape.audio_tokens;
  dummy.attn = shape.attn;
  nn::Ctx m = nn::Ctx::measure();
  refine_impl(m, dummy, nullptr, nullptr);
  return m.total_bytes();
}

void Refiner::refine_window(nn::Ctx& ctx, const WindowInput& in, float* hr_out_f32, cudaStream_t stream) {
  H3_CHECK(s_.loaded, "vidu_s3::Refiner::refine_window: refiner not loaded");
  if (ctx.is_measuring()) {
    refine_impl(ctx, in, nullptr, nullptr);
    return;
  }
  H3_CHECK(in.lr_window_f32 != nullptr && hr_out_f32 != nullptr, "vidu_s3::Refiner::refine_window: null I/O buffer");
  const cudaStream_t run_stream = stream ? stream : ctx.stream;
  gpu::DeviceGuard dg(s_.device);
  perf::Range nvtx_range("vidu_refiner_window");
  ensure_device_weights(ctx.scratch.limit, ctx.scratch.base != nullptr, run_stream);
  refine_impl(ctx, in, hr_out_f32, run_stream);
}

void Refiner::refine_impl(nn::Ctx& ctx, const WindowInput& in, float* hr_out_f32, cudaStream_t stream) const {
  H3_CHECK(in.t_window > 0 && in.h_lr > 0 && in.w_lr > 0, "vidu_s3::Refiner: invalid window dims");
  H3_CHECK(in.prefix_frames == 0 || in.prefix_frames == 1, "vidu_s3::Refiner: prefix_frames must be 0 or 1");
  const int t_new = in.t_window - in.prefix_frames;
  H3_CHECK(t_new > 0, "vidu_s3::Refiner: t_window must exceed prefix_frames");
  if (cfg_.is_avatar()) {
    H3_CHECK(in.audio_tokens > 0, "vidu_s3::Refiner: avatar refiner requires audio_tokens > 0");
    if (!ctx.is_measuring()) {
      H3_CHECK(in.audio_dac_f32 != nullptr, "vidu_s3::Refiner: avatar refiner requires audio_dac_f32");
    }
  } else {
    H3_CHECK(in.audio_tokens == 0, "vidu_s3::Refiner: editing refiner does not accept audio tokens");
  }
  if (!ctx.is_measuring()) {
    if (in.prefix_frames == 1) {
      H3_CHECK(in.reference_hr_f32 != nullptr, "vidu_s3::Refiner: prefix_frames == 1 requires reference_hr_f32");
    } else {
      H3_CHECK(in.reference_hr_f32 == nullptr, "vidu_s3::Refiner: prefix_frames == 0 forbids reference_hr_f32");
    }
  }

  const int c_vid = cfg_.video_channels;
  const int hidden = cfg_.hidden;
  const int head_dim = cfg_.head_dim;
  const int h_hr = in.h_lr * 2;
  const int w_hr = in.w_lr * 2;
  const int hw_hr = h_hr * w_hr;
  const int tokens_v = in.t_window * hw_hr;
  const int tokens_a = in.audio_tokens;
  const bool use_sage =
      resolve_sage_attention(in.attn, true, head_dim, "vidu_refiner_attn", "flash_fallback_head_dim");

  const RefinerFixedWeights fw =
      bind_fixed_weights(ctx.is_measuring() ? nullptr : fixed_arena_.at(0), cfg_, fixed_layout_, ctx.is_measuring());

  auto outer = ctx.scope();
  auto state_hr = ctx.alloc<float>(c_vid * in.t_window, hw_hr);

  upscale_impl(ctx, in.lr_window_f32, in.t_window, in.h_lr, in.w_lr, state_hr.data, stream);

  if (!ctx.is_measuring() && in.prefix_frames == 1) {
    kernels::copy_frames_cthw_f32(in.reference_hr_f32, 1, 0, state_hr.data, in.t_window, 0, c_vid, 1, hw_hr, stream);
  }

  {
    auto noise_sc = ctx.scope();
    auto noise_frame = (in.noise_f32 == nullptr) ? ctx.alloc<float>(c_vid, hw_hr) : nn::Tensor<float>{};
    if (!ctx.is_measuring()) {
      for (int off = 0; off < t_new; ++off) {
        if (in.noise_f32 != nullptr) {
          kernels::mix_noise_frame_cthw_f32(state_hr.data, in.noise_f32, c_vid, in.t_window, in.prefix_frames + off,
                                            t_new, off, hw_hr, 0.5f, 0.5f, stream);
        } else {
          const std::uint64_t fseed = frame_noise_seed(in.seed, in.first_new_frame_idx + off);
          kernels::fill_normal_philox_f32(noise_frame.data,
                                          static_cast<std::size_t>(c_vid) * static_cast<std::size_t>(hw_hr), fseed, 0,
                                          stream);
          kernels::mix_noise_frame_cthw_f32(state_hr.data, noise_frame.data, c_vid, in.t_window, in.prefix_frames + off,
                                            1, 0, hw_hr, 0.5f, 0.5f, stream);
        }
      }
    }
  }

  auto cos_v = ctx.alloc<float>(tokens_v, head_dim >> 1);
  auto sin_v = ctx.alloc<float>(tokens_v, head_dim >> 1);
  auto cos_a = (tokens_a > 0) ? ctx.alloc<float>(tokens_a, head_dim >> 3) : nn::Tensor<float>{};
  auto sin_a = (tokens_a > 0) ? ctx.alloc<float>(tokens_a, head_dim >> 3) : nn::Tensor<float>{};
  const bool need_selector = (in.prefix_frames > 0 && in.prefix_frames < in.t_window);
  auto selector = need_selector ? ctx.alloc<std::int32_t>(tokens_v, 1) : nn::Tensor<std::int32_t>{};
  const int fixed_mod_idx = (in.prefix_frames == 0) ? 1 : 0;

  if (!ctx.is_measuring()) {
    kernels::GridList grids{};
    grids.items[0] = {in.t_window, h_hr, w_hr};
    grids.count = 1;
    kernels::build_video_phases(grids, 0, head_dim, kernels::RopeMode::exp, false, cos_v.data, sin_v.data, stream);
    if (tokens_a > 0) {
      kernels::build_temporal_phases(0, tokens_a, head_dim >> 2, kernels::RopeMode::exp, cfg_.rope_interpolate_factor,
                                     false, cos_a.data, sin_a.data, stream);
    }
    if (need_selector) {
      kernels::fill_refiner_selector(selector.data, tokens_v, in.prefix_frames * hw_hr, stream);
    }
  }

  auto video = ctx.alloc<__nv_bfloat16>(tokens_v, hidden);
  auto audio = (tokens_a > 0) ? ctx.alloc<__nv_bfloat16>(tokens_a, hidden) : nn::Tensor<__nv_bfloat16>{};

  {
    auto emb_sc = ctx.scope();
    auto v_in = ctx.alloc<__nv_bfloat16>(tokens_v, c_vid);
    auto v_proj = ctx.alloc<__nv_bfloat16>(tokens_v, hidden);
    if (!ctx.is_measuring()) {
      kernels::cthw_f32_to_thwc_bf16(state_hr.data, v_in.data, c_vid, in.t_window, hw_hr, stream);
    }
    run_linear(ctx, fw.patch_linear, v_in.data, tokens_v, v_proj.data, stream);
    if (!ctx.is_measuring()) {
      norm::rms_norm(v_proj.data, fw.patch_norm, tokens_v, hidden, k_rms_eps, video.data, stream);
    }
  }

  if (tokens_a > 0) {
    auto emb_sc = ctx.scope();
    auto a_in = ctx.alloc<__nv_bfloat16>(tokens_a, cfg_.dac_channels);
    auto a_proj = ctx.alloc<__nv_bfloat16>(tokens_a, hidden);
    if (!ctx.is_measuring()) {
      kernels::cthw_f32_to_thwc_bf16(in.audio_dac_f32, a_in.data, cfg_.dac_channels, 1, tokens_a, stream);
    }
    run_linear(ctx, fw.a_linear, a_in.data, tokens_a, a_proj.data, stream);
    if (!ctx.is_measuring()) {
      norm::rms_norm(a_proj.data, fw.a_norm, tokens_a, hidden, k_rms_eps, audio.data, stream);
    }
  }

  auto run_layer = [&](const RefinerBlockWeights& bw) {
    run_refiner_block(ctx, cfg_, bw, video.data, audio.data, tokens_v, tokens_a, selector.data, fixed_mod_idx,
                      cos_v.data, sin_v.data, cos_a.data, sin_a.data, use_sage, s_.attn_dev, s_.sage_path, stream);
  };

  if (ctx.is_measuring()) {
    run_layer(bind_block_weights(nullptr, block_layout_, true));
  } else {
    gpu::PaceWindow pace_window;
    const std::byte* const resident_base = s_.resident_layers > 0 ? blocks_arena_.at(0) : nullptr;
    if (s_.resident_layers < cfg_.layers) {
      std::byte* const ring_base =
          blocks_arena_.at(static_cast<std::size_t>(s_.resident_layers) * s_.layer_slot_bytes);
      Pieces tail_pieces;
      tail_pieces.slot_bytes = s_.layer_slot_bytes;
      tail_pieces.copies.assign(layer_pieces_.copies.begin() + s_.resident_layers, layer_pieces_.copies.end());
      PinnedUploader* ring_uploader = layer_store_.is_pinned() ? nullptr : uploader_.get();
      Ring ring(tail_pieces, s_.ring_slots, ring_base, stream, ring_uploader);
      ring.prefetch();
      for (int layer = 0; layer < s_.resident_layers; ++layer) {
        run_layer(bind_block_weights(resident_base + static_cast<std::size_t>(layer) * s_.layer_slot_bytes,
                                     block_layout_));
        gpu::pace(stream);
      }
      for (int layer = s_.resident_layers; layer < cfg_.layers; ++layer) {
        auto guard = ring.lease(layer - s_.resident_layers);
        run_layer(bind_block_weights(guard.ptr, block_layout_));
        guard.release();
        gpu::pace(stream);
      }
    } else {
      for (int layer = 0; layer < cfg_.layers; ++layer) {
        run_layer(bind_block_weights(resident_base + static_cast<std::size_t>(layer) * s_.layer_slot_bytes,
                                     block_layout_));
        gpu::pace(stream);
      }
    }
  }

  {
    auto fin_sc = ctx.scope();
    auto v_norm = ctx.alloc<__nv_bfloat16>(tokens_v, hidden);
    auto vel_thwc = ctx.alloc<__nv_bfloat16>(tokens_v, c_vid);
    auto vel_cthw = ctx.alloc<float>(c_vid * in.t_window, hw_hr);
    if (!ctx.is_measuring()) {
      const std::size_t f_off =
          need_selector ? std::size_t{0} : (static_cast<std::size_t>(fixed_mod_idx) * static_cast<std::size_t>(hidden));
      kernels::refiner_affine(video.data, fw.final_scale + f_off, nullptr, selector.data, tokens_v, hidden, k_rms_eps,
                              v_norm.data, stream);
    }
    run_linear(ctx, fw.final_linear, v_norm.data, tokens_v, vel_thwc.data, stream);
    if (!ctx.is_measuring()) {
      kernels::thwc_bf16_to_cthw_f32(vel_thwc.data, vel_cthw.data, c_vid, in.t_window, hw_hr, stream);
      kernels::euler_sub_cthw_f32(state_hr.data, vel_cthw.data, c_vid, in.t_window, in.prefix_frames, hw_hr, 0.5f,
                                  stream);
    }
  }

  if (!ctx.is_measuring()) {
    if (in.return_full_window || in.prefix_frames == 0) {
      gpu::copy_d2d(hr_out_f32, state_hr.data, state_hr.bytes(), stream);
    } else {
      kernels::copy_frames_cthw_f32(state_hr.data, in.t_window, in.prefix_frames, hr_out_f32, t_new, 0, c_vid, t_new,
                                    hw_hr, stream);
    }
  }
}

}  // namespace h3::vidu_s3
