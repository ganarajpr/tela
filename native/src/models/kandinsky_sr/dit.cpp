#include "models/kandinsky_sr/dit.h"

#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/math.h"
#include "core/perf.h"
#include "core/pinned_uploader.h"
#include "core/ring.h"
#include "models/kandinsky_sr/kernels/ops.h"
#include "nn/flash.h"
#include "nn/mlp.h"
#include "nn/norm.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace h3::models::kandinsky_sr {
namespace {

constexpr std::size_t k_align = 256;

float bf16_to_f32_host(__nv_bfloat16 v) noexcept {
  std::uint16_t raw = 0;
  std::memcpy(&raw, &v, sizeof(raw));
  const std::uint32_t bits = std::uint32_t(raw) << 16;
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

float round_f32_through_bf16_host(float v) noexcept {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  const std::uint32_t lsb = (bits >> 16) & 1u;
  bits += 0x7fffu + lsb;
  bits &= 0xffff0000u;
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

void compute_linear_f32_host(const float* x, const float* w, const float* b, float* y, int out_dim, int in_dim) {
  for (int r = 0; r < out_dim; ++r) {
    const float* wr = w + std::size_t(r) * in_dim;
    float acc = b ? b[r] : 0.0f;
    for (int c = 0; c < in_dim; ++c) acc += wr[c] * x[c];
    y[r] = acc;
  }
}

void check_cancelled(const std::atomic<bool>* flag) {
  if (flag && flag->load(std::memory_order_acquire)) throw std::runtime_error("cancelled");
}

}

void run_block(nn::Ctx& ctx, const BlockWeights& w, const StepModView& mod, const float2* rope, const ArchConfig& arch,
               const ExecConfig& exec, nn::Tensor<__nv_bfloat16> x) {
  (void)exec;
  const int rows = x.rows;
  const int d = arch.hidden;

  {
    auto sc = ctx.scope();
    const nn::AdaNorm ada1 = nn::AdaNorm::layer(nullptr, arch.norm_eps, mod.shift1, mod.scale1);
    auto attn_out = ctx.alloc<__nv_bfloat16>(rows, d);

    if (!w.is_split_qkv) {
      auto qkv = ctx.alloc<__nv_bfloat16>(rows, 3 * d);
      w.qkv.forward(ctx, ada1, x, qkv);
      if (!ctx.is_measuring()) {
        ops::qk_rmsnorm_interleaved_rope_3d(qkv.data, qkv.data + d, 3 * d, 3 * d, w.q_norm, w.k_norm, rope, rows,
                                            arch.heads, arch.head_dim, ctx.stream);
      }
      const flash::Args fa = nn::packed_qkv(qkv, attn_out, arch.heads, arch.heads, arch.head_dim);
      nn::attend(ctx, fa);
    } else {
      auto x_norm = ctx.alloc<__nv_bfloat16>(rows, d);
      ada1.forward(ctx, x, x_norm);
      auto q = ctx.alloc<__nv_bfloat16>(rows, d);
      auto k = ctx.alloc<__nv_bfloat16>(rows, d);
      auto v = ctx.alloc<__nv_bfloat16>(rows, d);
      w.q.forward(ctx, x_norm, q);
      w.k.forward(ctx, x_norm, k);
      w.v.forward(ctx, x_norm, v);
      if (!ctx.is_measuring()) {
        ops::qk_rmsnorm_interleaved_rope_3d(q.data, k.data, d, d, w.q_norm, w.k_norm, rope, rows, arch.heads,
                                            arch.head_dim, ctx.stream);
      }
      flash::Args fa{};
      fa.q = q.data;
      fa.k = k.data;
      fa.v = v.data;
      fa.row_stride = d;
      fa.head_stride = arch.head_dim;
      fa.rows = rows;
      fa.q_heads = arch.heads;
      fa.kv_heads = arch.heads;
      fa.head_dim = arch.head_dim;
      fa.mask = flash::Mask::full;
      fa.out = attn_out.data;
      nn::attend(ctx, fa);
    }
    w.out.add_to(ctx, attn_out, nn::Gate::make(x, mod.gate1));
  }

  if (mod.xattn_bias != nullptr && !ctx.is_measuring()) {
    ops::add_row_f32_to_bf16(x.data, mod.xattn_bias, rows, d, ctx.stream);
  }

  {
    auto sc = ctx.scope();
    const nn::AdaNorm ada2 = nn::AdaNorm::layer(nullptr, arch.norm_eps, mod.shift2, mod.scale2);
    const nn::Mlp mlp{w.fc1, w.fc2, nn::Activation::gelu_exact};
    mlp.add_to(ctx, ada2, nn::Gate::make(x, mod.gate2));
  }
}

KandinskyDit::~KandinskyDit() noexcept {
  if (device_ >= 0) {
    gpu::NothrowDeviceGuard dg(device_);
    graph_cache_.clear();
    scratch_arena_.release();
    ring_arena_.release();
    rope_arena_.release();
    fixed_arena_.release();
    blocks_heap_.release();
  }
}

std::unique_ptr<KandinskyDit> KandinskyDit::load(const std::filesystem::path& path, const ArchConfig& arch,
                                                 const ExecConfig& exec, int device, std::size_t vram_budget_bytes,
                                                 const std::filesystem::path& spill_dir, cudaStream_t stream) {
  const Safetensors ckpt(path);
  auto dit = std::make_unique<KandinskyDit>();
  dit->ckpt_path_ = path;
  dit->arch_ = arch;
  dit->exec_ = exec;
  dit->device_ = device;
  dit->load_weights(ckpt, vram_budget_bytes, spill_dir, stream);
  return dit;
}

BlockWeights KandinskyDit::bind_block(const std::byte* base, const BlockLayout& lay) const noexcept {
  auto make_lin = [&](linear::Format fmt, int rows, int cols, std::size_t c_off, std::size_t s_off, bool has_b,
                      std::size_t b_off) -> nn::Linear {
    return {.w = {.codes = const_cast<std::byte*>(base + c_off),
                  .scale = (fmt == linear::Format::int8) ? reinterpret_cast<float*>(const_cast<std::byte*>(base + s_off))
                                                         : nullptr,
                  .bias = has_b ? reinterpret_cast<const __nv_bfloat16*>(base + b_off) : nullptr,
                  .rows = rows,
                  .cols = cols},
            .format = fmt,
            .path = exec_.path};
  };
  BlockWeights bw;
  bw.is_split_qkv = lay.is_split_qkv;
  if (lay.is_split_qkv) {
    bw.q = make_lin(lay.q_fmt, arch_.hidden, arch_.hidden, lay.q_codes, lay.q_scale, lay.has_qkv_bias, lay.q_bias);
    bw.k = make_lin(lay.k_fmt, arch_.hidden, arch_.hidden, lay.k_codes, lay.k_scale, lay.has_qkv_bias, lay.k_bias);
    bw.v = make_lin(lay.v_fmt, arch_.hidden, arch_.hidden, lay.v_codes, lay.v_scale, lay.has_qkv_bias, lay.v_bias);
  } else {
    bw.qkv = make_lin(lay.qkv_fmt, 3 * arch_.hidden, arch_.hidden, lay.qkv_codes, lay.qkv_scale, lay.has_qkv_bias,
                      lay.qkv_bias);
  }
  bw.out =
      make_lin(lay.out_fmt, arch_.hidden, arch_.hidden, lay.out_codes, lay.out_scale, lay.has_out_bias, lay.out_bias);
  bw.fc1 = make_lin(lay.fc1_fmt, arch_.ffn, arch_.hidden, lay.fc1_codes, lay.fc1_scale, lay.has_fc1_bias, lay.fc1_bias);
  bw.fc2 = make_lin(lay.fc2_fmt, arch_.hidden, arch_.ffn, lay.fc2_codes, lay.fc2_scale, lay.has_fc2_bias, lay.fc2_bias);
  bw.q_norm = reinterpret_cast<const __nv_bfloat16*>(base + lay.q_norm);
  bw.k_norm = reinterpret_cast<const __nv_bfloat16*>(base + lay.k_norm);
  return bw;
}

std::size_t KandinskyDit::measure_forward(int lat_h, int lat_w) const {
  nn::Ctx m = nn::Ctx::measure();
  const int rows = (lat_h / arch_.patch_h) * (lat_w / arch_.patch_w);
  auto sc = m.scope();
  auto tokens_in = m.alloc<__nv_bfloat16>(rows, arch_.in_channels);
  auto x = m.alloc<__nv_bfloat16>(rows, arch_.hidden);
  emb_in_.forward(m, tokens_in, x);

  BlockWeights probe{};
  if (!layouts_.empty()) {
    probe = bind_block(nullptr, layouts_[0]);
  } else {
    probe.qkv = {.w = {.rows = 3 * arch_.hidden, .cols = arch_.hidden}, .format = exec_.format, .path = exec_.path};
    probe.out = {.w = {.rows = arch_.hidden, .cols = arch_.hidden}, .format = exec_.format, .path = exec_.path};
    probe.fc1 = {.w = {.rows = arch_.ffn, .cols = arch_.hidden}, .format = exec_.format, .path = exec_.path};
    probe.fc2 = {.w = {.rows = arch_.hidden, .cols = arch_.ffn}, .format = exec_.format, .path = exec_.path};
  }
  StepModView mod{};
  run_block(m, probe, mod, nullptr, arch_, exec_, x);

  const nn::AdaNorm out_ada = nn::AdaNorm::layer(nullptr, arch_.norm_eps, nullptr, nullptr);
  auto pred_out = m.alloc<__nv_bfloat16>(rows, arch_.out_channels);
  out_proj_.forward(m, out_ada, x, pred_out);
  return m.total_bytes();
}

void KandinskyDit::set_resident_blocks(int resident_blocks, cudaStream_t stream) {
  gpu::DeviceGuard dg(device_);
  const int clamped = std::clamp(resident_blocks, 0, arch_.depth);
  if (clamped == resident_blocks_) return;
  graph_cache_.clear();
  const std::size_t keep_bytes =
      (clamped >= arch_.depth) ? blocks_heap_.used_bytes() : block_offsets_[static_cast<std::size_t>(clamped)];
  blocks_heap_.set_resident(keep_bytes, stream, clamped < arch_.depth ? HostPin::tail : HostPin::unpinned);
  resident_blocks_ = clamped;
  if (resident_blocks_ < arch_.depth) {
    const std::size_t want_ring = 2 * max_block_bytes_;
    if (ring_arena_.capacity() < want_ring) ring_arena_.resize(want_ring);
  } else {
    ring_arena_.release();
  }
}

void KandinskyDit::ensure_rope(int t_dim, int h_dim, int w_dim, cudaStream_t stream) {
  gpu::DeviceGuard dg(device_);
  if (rope_dev_ && rope_t_ == t_dim && rope_h_ == h_dim && rope_w_ == w_dim) return;
  std::vector<float2> host_rope;
  ops::build_rope_3d_host(t_dim, h_dim, w_dim, arch_.rope_axes, arch_.rope_scale, host_rope);
  const std::size_t bytes = round_up(host_rope.size() * sizeof(float2), k_align);
  if (rope_arena_.capacity() < bytes) {
    graph_cache_.clear();
    rope_arena_.resize(bytes);
  }
  rope_dev_ = reinterpret_cast<float2*>(rope_arena_.at(0));
  CUDA_CHECK(cudaMemcpyAsync(rope_dev_, host_rope.data(), host_rope.size() * sizeof(float2), cudaMemcpyHostToDevice,
                             stream));
  gpu::sync_setup(stream);
  rope_t_ = t_dim;
  rope_h_ = h_dim;
  rope_w_ = w_dim;
}

void KandinskyDit::stage_timestep(int t_index, cudaStream_t stream) {
  H3_CHECK(t_index >= 0 && t_index < arch_.baked_steps, "KandinskyDit::stage_timestep: t_index out of range");
  if (staged_t_index_ == t_index) return;
  gpu::DeviceGuard dg(device_);

  const int d = arch_.hidden;
  std::vector<float> silu_t(static_cast<std::size_t>(arch_.time_dim));
  const float* t_row = host_mod_.time_embed.data() + std::size_t(t_index) * arch_.time_dim;
  for (int i = 0; i < arch_.time_dim; ++i) {
    const float v = t_row[i];
    silu_t[static_cast<std::size_t>(i)] = round_f32_through_bf16_host(v / (1.0f + std::exp(-v)));
  }

  std::vector<float> out_mod(std::size_t(2) * d);
  compute_linear_f32_host(silu_t.data(), host_mod_.out_mod_w.data(), host_mod_.out_mod_b.data(), out_mod.data(), 2 * d,
                          arch_.time_dim);

  std::vector<float> block_mods(std::size_t(arch_.depth) * 6 * d);
  std::vector<float> block_xattn(std::size_t(arch_.depth) * d);

  std::unique_ptr<Safetensors> unbaked_ckpt;
  std::vector<float> mod_w_buf;
  std::vector<float> mod_b_buf;
  std::vector<float> mod_9d_buf;
  if (arch_.mod == ModSource::table_mlp) {
    unbaked_ckpt = std::make_unique<Safetensors>(ckpt_path_);
    mod_w_buf.resize(std::size_t(9) * d * arch_.time_dim);
    mod_b_buf.resize(std::size_t(9) * d);
    mod_9d_buf.resize(std::size_t(9) * d);
  }

  for (int b = 0; b < arch_.depth; ++b) {
    float* dst_m = block_mods.data() + std::size_t(b) * 6 * d;
    if (arch_.mod == ModSource::baked_table) {
      const __nv_bfloat16* src =
          host_mod_.baked_block_mod[static_cast<std::size_t>(b)].data() + std::size_t(t_index) * 6 * d;
      for (int i = 0; i < 6 * d; ++i) dst_m[i] = bf16_to_f32_host(src[i]);
    } else {
      const std::string pfx = arch_.key_prefix + "visual_transformer_blocks." + std::to_string(b) +
                              ".visual_modulation.out_layer";
      read_into(*unbaked_ckpt, pfx + ".weight", mod_w_buf.data(), mod_w_buf.size());
      read_into(*unbaked_ckpt, pfx + ".bias", mod_b_buf.data(), mod_b_buf.size());
      compute_linear_f32_host(silu_t.data(), mod_w_buf.data(), mod_b_buf.data(), mod_9d_buf.data(), 9 * d,
                              arch_.time_dim);
      std::memcpy(dst_m, mod_9d_buf.data(), std::size_t(3) * d * sizeof(float));
      std::memcpy(dst_m + std::size_t(3) * d, mod_9d_buf.data() + std::size_t(6) * d,
                  std::size_t(3) * d * sizeof(float));
    }

    const float* src_x = host_mod_.xattn_bias[static_cast<std::size_t>(b)].data() + std::size_t(t_index) * d;
    std::memcpy(block_xattn.data() + std::size_t(b) * d, src_x, std::size_t(d) * sizeof(float));
  }

  CUDA_CHECK(cudaMemcpyAsync(step_mod_staging_, block_mods.data(), block_mods.size() * sizeof(float),
                             cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(step_xattn_staging_, block_xattn.data(), block_xattn.size() * sizeof(float),
                             cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(out_mod_staging_, out_mod.data(), out_mod.size() * sizeof(float), cudaMemcpyHostToDevice,
                             stream));
  gpu::sync_setup(stream);
  staged_t_index_ = t_index;
}

void KandinskyDit::ensure_scratch(int lat_h, int lat_w, cudaStream_t stream) {
  (void)stream;
  const std::size_t need = measure_forward(lat_h, lat_w);
  if (scratch_arena_.capacity() < need) {
    graph_cache_.clear();
    scratch_arena_.resize(need);
  }
}

void KandinskyDit::run_transformer_body(nn::Ctx& ctx, const __nv_bfloat16* lat_hwc, __nv_bfloat16* pred_tokens_out,
                                        int lat_h, int lat_w, const std::atomic<bool>* cancel_flag) {
  const int rows = (lat_h / arch_.patch_h) * (lat_w / arch_.patch_w);
  const int d = arch_.hidden;
  auto sc = ctx.scope();

  auto tokens_in = ctx.alloc<__nv_bfloat16>(rows, arch_.in_channels);
  ops::patchify_2d_hwc_to_tokens(lat_hwc, tokens_in.data, lat_h, lat_w, arch_.latent_channels, arch_.patch_h,
                                 arch_.patch_w, ctx.stream);

  auto x = ctx.alloc<__nv_bfloat16>(rows, d);
  const bool prev_record_perf = ctx.record_perf;
  ctx.record_perf = false;
  emb_in_.forward(ctx, tokens_in, x);
  ctx.record_perf = prev_record_perf;

  auto mod_for = [&](int b) -> StepModView {
    const float* m = step_mod_staging_ + std::size_t(b) * 6 * d;
    return {m, m + d, m + 2 * d, m + 3 * d, m + 4 * d, m + 5 * d, step_xattn_staging_ + std::size_t(b) * d};
  };

  const auto* heap_base = static_cast<const std::byte*>(blocks_heap_.base());
  for (int b = 0; b < resident_blocks_; ++b) {
    check_cancelled(cancel_flag);
    const BlockWeights bw = bind_block(heap_base + block_offsets_[static_cast<std::size_t>(b)],
                                       layouts_[static_cast<std::size_t>(b)]);
    run_block(ctx, bw, mod_for(b), rope_dev_, arch_, exec_, x);
  }

  const int streamed = arch_.depth - resident_blocks_;
  if (streamed > 0) {
    Pieces pieces;
    pieces.slot_bytes = max_block_bytes_;
    pieces.copies.reserve(static_cast<std::size_t>(streamed));
    for (int b = resident_blocks_; b < arch_.depth; ++b) {
      pieces.copies.push_back(blocks_heap_.host_copies(block_offsets_[static_cast<std::size_t>(b)],
                                                       block_bytes_[static_cast<std::size_t>(b)]));
    }
    Ring ring(pieces, 2, ring_arena_.at(0), ctx.stream, blocks_heap_.stream_uploader());
    ring.prefetch();

    int idx = 0;
    while (idx + 1 < streamed) {
      check_cancelled(cancel_flag);
      auto pair = ring.lease_pair(idx, idx + 1);
      const int b0 = resident_blocks_ + idx;
      const int b1 = b0 + 1;
      run_block(ctx, bind_block(pair.first, layouts_[static_cast<std::size_t>(b0)]), mod_for(b0), rope_dev_, arch_,
                exec_, x);
      check_cancelled(cancel_flag);
      run_block(ctx, bind_block(pair.second, layouts_[static_cast<std::size_t>(b1)]), mod_for(b1), rope_dev_, arch_,
                exec_, x);
      pair.release();
      idx += 2;
    }
    if (idx < streamed) {
      check_cancelled(cancel_flag);
      auto g = ring.lease(idx);
      const int b = resident_blocks_ + idx;
      run_block(ctx, bind_block(g.ptr, layouts_[static_cast<std::size_t>(b)]), mod_for(b), rope_dev_, arch_, exec_, x);
      g.release();
    }
  }

  const nn::AdaNorm out_ada = nn::AdaNorm::layer(nullptr, arch_.norm_eps, out_mod_staging_, out_mod_staging_ + d);
  const nn::Tensor<__nv_bfloat16> out_view{pred_tokens_out, rows, arch_.out_channels};
  ctx.record_perf = false;
  out_proj_.forward(ctx, out_ada, x, out_view);
  ctx.record_perf = prev_record_perf;
}

void KandinskyDit::forward_2d(const __nv_bfloat16* lat_hwc, __nv_bfloat16* pred_tokens_out, int lat_h, int lat_w,
                              int t_index, plan::CudaGraph graph_mode, const std::atomic<bool>* cancel_flag,
                              cudaStream_t stream) {
  H3_CHECK(lat_hwc && pred_tokens_out && lat_h > 0 && lat_w > 0, "KandinskyDit::forward_2d: invalid args");
  H3_CHECK((lat_h % arch_.patch_h) == 0 && (lat_w % arch_.patch_w) == 0,
           "KandinskyDit::forward_2d: latent shape not divisible by patch size");
  gpu::DeviceGuard dg(device_);
  check_cancelled(cancel_flag);

  ensure_rope(1, lat_h / arch_.patch_h, lat_w / arch_.patch_w, stream);
  stage_timestep(t_index, stream);
  ensure_scratch(lat_h, lat_w, stream);

  const int rows = (lat_h / arch_.patch_h) * (lat_w / arch_.patch_w);
  const bool can_graph = (graph_mode != plan::CudaGraph::off) && (resident_blocks_ == arch_.depth);
  if (!can_graph) {
    perf::state().cuda_graph.record_off(resident_blocks_ < arch_.depth ? "streamed" : "user", false);
    nn::Ctx ctx = nn::Ctx::over(scratch_arena_.at(0), scratch_arena_.capacity(), stream, {}, true);
    run_transformer_body(ctx, lat_hwc, pred_tokens_out, lat_h, lat_w, cancel_flag);
    return;
  }

  const WarmShapeKey warm{device_, rows, arch_.variant, exec_.format, exec_.path, exec_.attn};
  if (!graph_cache_.is_warmed(warm)) {
    nn::Ctx ctx = nn::Ctx::over(scratch_arena_.at(0), scratch_arena_.capacity(), stream, {}, true);
    run_transformer_body(ctx, lat_hwc, pred_tokens_out, lat_h, lat_w, cancel_flag);
    graph_cache_.mark_warmed(warm);
    return;
  }

  const GraphKey gkey{
      .shape = warm,
      .weights_hash = weights_hash_,
      .x_ptr = reinterpret_cast<std::uintptr_t>(lat_hwc),
      .out_ptr = reinterpret_cast<std::uintptr_t>(pred_tokens_out),
      .mod_staging_ptr = reinterpret_cast<std::uintptr_t>(step_mod_staging_),
      .xattn_staging_ptr = reinterpret_cast<std::uintptr_t>(step_xattn_staging_),
      .rope_ptr = reinterpret_cast<std::uintptr_t>(rope_dev_),
      .scratch_ptr = reinterpret_cast<std::uintptr_t>(scratch_arena_.at(0)),
      .scratch_bytes = scratch_arena_.capacity(),
      .stream = reinterpret_cast<std::uintptr_t>(stream),
  };

  const model::GraphCaptureResult res = model::capture_or_replay(graph_cache_, gkey, stream, [&] {
    nn::Ctx ctx = nn::Ctx::over(scratch_arena_.at(0), scratch_arena_.capacity(), stream, {}, false);
    run_transformer_body(ctx, lat_hwc, pred_tokens_out, lat_h, lat_w, nullptr);
  });
  if (res.status == model::GraphReplay::hit) {
    perf::state().cuda_graph.record_replay();
  } else if (res.status == model::GraphReplay::captured) {
    perf::state().cuda_graph.record_capture();
  } else {
    perf::state().cuda_graph.record_off(res.error ? res.error : "capture_failed", true);
    nn::Ctx ctx = nn::Ctx::over(scratch_arena_.at(0), scratch_arena_.capacity(), stream, {}, true);
    run_transformer_body(ctx, lat_hwc, pred_tokens_out, lat_h, lat_w, cancel_flag);
  }
}

void KandinskyDit::park(cudaStream_t stream, HostPin pin) {
  if (device_ < 0) return;
  gpu::DeviceGuard dg(device_);
  graph_cache_.clear();
  scratch_arena_.release();
  ring_arena_.release();
  if (blocks_heap_.mapped_bytes() > 0) blocks_heap_.park(stream, pin);
}

void KandinskyDit::restore(cudaStream_t stream) {
  if (device_ < 0) return;
  gpu::DeviceGuard dg(device_);
  graph_cache_.clear();
  if (resident_blocks_ > 0 && blocks_heap_.is_parked()) {
    const std::size_t keep_bytes =
        (resident_blocks_ >= arch_.depth) ? blocks_heap_.used_bytes()
                                          : block_offsets_[static_cast<std::size_t>(resident_blocks_)];
    blocks_heap_.set_resident(keep_bytes, stream, resident_blocks_ < arch_.depth ? HostPin::tail : HostPin::unpinned);
  }
  if (resident_blocks_ < arch_.depth && ring_arena_.capacity() < 2 * max_block_bytes_) {
    ring_arena_.resize(2 * max_block_bytes_);
  }
}

void KandinskyDit::release_vram(cudaStream_t stream) noexcept {
  if (device_ < 0) return;
  gpu::NothrowDeviceGuard dg(device_);
  if (stream) gpu::drain_teardown(stream);
  graph_cache_.clear();
  scratch_arena_.release();
  ring_arena_.release();
  rope_arena_.release();
  fixed_arena_.release();
  blocks_heap_.release();
  rope_dev_ = nullptr;
  step_mod_staging_ = nullptr;
  step_xattn_staging_ = nullptr;
  out_mod_staging_ = nullptr;
  staged_t_index_ = -1;
}

}
