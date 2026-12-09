#include "models/vidu_s3/dit.h"

#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/perf.h"
#include "kernels/norm/norm.h"

#include <algorithm>
#include <vector>

namespace h3::vidu_s3 {

std::size_t Dit::prefill_editing_scratch_bytes(std::span<const kernels::Grid3D> ref_grids, int cap_len) const {
  H3_CHECK(loaded() && !host_.cfg.is_avatar(), "vidu_s3::Dit::prefill_editing_scratch_bytes: not an Editing model");
  std::vector<RefLatentView> views(ref_grids.size());
  for (std::size_t i = 0; i < ref_grids.size(); ++i) {
    views[i] = {nullptr, ref_grids[i].height, ref_grids[i].width};
  }
  nn::Ctx m = nn::Ctx::measure();
  prefill_editing_body(m, views, nullptr, cap_len, nullptr, nullptr);
  return m.total_bytes();
}

std::size_t Dit::step_editing_scratch_bytes(int h_lat, int w_lat, int ref_tokens, int cap_tokens,
                                            int max_kv_frames) const {
  H3_CHECK(loaded() && !host_.cfg.is_avatar(), "vidu_s3::Dit::step_editing_scratch_bytes: not an Editing model");
  H3_CHECK(h_lat > 0 && w_lat > 0 && ref_tokens >= 0 && cap_tokens >= 0,
             "vidu_s3::Dit::step_editing_scratch_bytes: invalid dims");
  const int eff_kv = max_kv_frames > 0 ? max_kv_frames : s_.kv_cache_frames;
  const int sink_f = std::min(s_.sink_frames, eff_kv);
  const int win_f = std::max(0, eff_kv - sink_f);
  const int n_tok = h_lat * w_lat;
  const BackboneConfig& cfg = host_.cfg;

  nn::Ctx m = nn::Ctx::measure();
  auto sc = m.scope();
  auto x_bf16 = m.alloc<__nv_bfloat16>(n_tok, cfg.video_channels);
  auto vel_bf16 = m.alloc<__nv_bfloat16>(n_tok, cfg.video_channels);
  static __nv_bfloat16 k_vel_sentinel{};
  const EditingStepDims dims{sink_f, win_f, ref_tokens, cap_tokens};
  step_editing_body(m, dims, x_bf16.data, nullptr, 0, eff_kv, h_lat, w_lat, nullptr, &k_vel_sentinel, false, nullptr);
  euler_update_f32(m, nullptr, vel_bf16.data, n_tok, cfg.video_channels, 0.0f, nullptr);
  return m.total_bytes();
}

void Dit::prefill_editing_body(nn::Ctx& ctx, std::span<const RefLatentView> refs,
                               const __nv_bfloat16* caption_hidden_bf16, int caption_valid_len, KvCache* kv_cache,
                               cudaStream_t stream) const {
  H3_CHECK(refs.size() == 1 || refs.size() == 2,
             "vidu_s3::Dit::prefill_editing: requires 1 or 2 reference latents");
  H3_CHECK(caption_valid_len > 0 &&
                 (host_.cfg.caption_length == 0 || caption_valid_len <= host_.cfg.caption_length),
             "vidu_s3::Dit::prefill_editing: invalid caption_valid_len");

  kernels::GridList ref_grids{};
  int n_ref = 0;
  build_grid_list(refs, ref_grids, n_ref);

  const BackboneConfig& cfg = host_.cfg;
  const int hidden = cfg.hidden;
  const int head_dim = cfg.head_dim;
  const int cap_len = caption_valid_len;
  const int half_d = head_dim / 2;
  const bool measuring = ctx.is_measuring();

  auto sc = ctx.scope();
  const GlobalWeights gw = bind_or_measure_global(measuring);

  auto ref_cos = ctx.alloc<float>(n_ref, half_d);
  auto ref_sin = ctx.alloc<float>(n_ref, half_d);
  auto seg_cos = ctx.alloc<float>(1, half_d);
  auto seg_sin = ctx.alloc<float>(1, half_d);
  auto ref_h = ctx.alloc<__nv_bfloat16>(n_ref, hidden);
  auto cap_h = ctx.alloc<__nv_bfloat16>(cap_len, hidden);

  if (!measuring) {
    kernels::build_video_phases(ref_grids, 0, head_dim, cfg.rope_mode, refs.size() > 1, ref_cos.data, ref_sin.data,
                                stream);
    kernels::build_temporal_phases(2, 1, head_dim, cfg.rope_mode, 1.0f, true, seg_cos.data, seg_sin.data, stream);
  }
  embed_refs(ctx, gw, refs, n_ref, ref_h.data, stream);
  run_linear(ctx, gw.c_proj, caption_hidden_bf16, cap_len, cap_h.data, stream);

  for_each_layer(measuring, stream, [&](int layer, const LayerWeights& lw) {
    const bool is_last = (layer == cfg.layers - 1);
    const __nv_bfloat16* rs = lw.x_mod;
    const __nv_bfloat16* rg = rs ? (rs + hidden) : nullptr;
    const __nv_bfloat16* rms = rs ? (rs + 2 * hidden) : nullptr;
    const __nv_bfloat16* rmg = rs ? (rs + 3 * hidden) : nullptr;
    const __nv_bfloat16* cs = lw.c_mod;
    const __nv_bfloat16* cg = cs ? (cs + hidden) : nullptr;
    const __nv_bfloat16* cms = cs ? (cs + 2 * hidden) : nullptr;
    const __nv_bfloat16* cmg = cs ? (cs + 3 * hidden) : nullptr;

    {
      auto lsc = ctx.scope();
      const int total_kv = n_ref + cap_len;
      auto rq = ctx.alloc<__nv_bfloat16>(n_ref, hidden);
      auto cq = ctx.alloc<__nv_bfloat16>(cap_len, hidden);
      auto cat_k = ctx.alloc<__nv_bfloat16>(total_kv, hidden);
      auto cat_v = ctx.alloc<__nv_bfloat16>(total_kv, hidden);
      __nv_bfloat16* rk = cat_k.data;
      __nv_bfloat16* rv = cat_v.data;
      __nv_bfloat16* ck = cat_k.data + static_cast<std::size_t>(n_ref) * static_cast<std::size_t>(hidden);
      __nv_bfloat16* cv = cat_v.data + static_cast<std::size_t>(n_ref) * static_cast<std::size_t>(hidden);

      project_qkv(ctx, lw.x_qkv, ref_h.data, rs, lw.q_norm, lw.k_norm, n_ref, rq.data, rk, rv, stream);
      if (!measuring) {
        apply_video_rope(rq.data, rq.data, ref_cos.data, ref_sin.data, n_ref, cfg.heads, head_dim, cfg.spatial_rotary,
                         stream);
        apply_video_rope(rk, rk, ref_cos.data, ref_sin.data, n_ref, cfg.heads, head_dim, cfg.spatial_rotary, stream);
        apply_temporal_rope(rq.data, rq.data, seg_cos.data, seg_sin.data, n_ref, cfg.heads, head_dim, head_dim, true,
                            kernels::RotaryMode::bf16, stream);
        apply_temporal_rope(rk, rk, seg_cos.data, seg_sin.data, n_ref, cfg.heads, head_dim, head_dim, true,
                            kernels::RotaryMode::bf16, stream);
      }
      project_qkv(ctx, lw.c_qkv, cap_h.data, cs, lw.c_q_norm, lw.c_k_norm, cap_len, cq.data, ck, cv, stream);

      if (!measuring) {
        const KvSlice ref_dst = kv_cache->ref_kv(layer);
        const KvSlice cap_dst = kv_cache->cap_kv(layer);
        const std::size_t ref_bytes =
            static_cast<std::size_t>(n_ref) * static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16);
        const std::size_t cap_bytes =
            static_cast<std::size_t>(cap_len) * static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16);
        gpu::copy_d2d(ref_dst.k, rk, ref_bytes, stream);
        gpu::copy_d2d(ref_dst.v, rv, ref_bytes, stream);
        gpu::copy_d2d(cap_dst.k, ck, cap_bytes, stream);
        gpu::copy_d2d(cap_dst.v, cv, cap_bytes, stream);
      }

      if (!is_last) {
        attend_and_project(ctx, lw.x_proj, rq.data, cat_k.data, cat_v.data, n_ref, total_kv, ref_h.data, rg, stream);
        if (lw.c_proj.present()) {
          attend_and_project(ctx, lw.c_proj, cq.data, ck, cv, cap_len, cap_len, cap_h.data, cg, stream);
        }
      }
    }

    if (!is_last) {
      run_x_mlp_residual(ctx, lw, cfg.is_pro(), ref_h.data, rms, rmg, n_ref, hidden, stream);
      if (lw.c_fc1.present() && lw.c_fc2.present()) {
        run_mlp_residual(ctx, lw.c_fc1, lw.c_fc2, cfg.is_pro(), cap_h.data, cms, cmg, cap_len, hidden, stream);
      }
    }
  });
}

void Dit::prefill_editing(nn::Ctx& ctx, std::span<const RefLatentView> refs, const __nv_bfloat16* caption_hidden_bf16,
                          int caption_valid_len, KvCache& kv_cache, cudaStream_t stream) {
  H3_CHECK(loaded() && !host_.cfg.is_avatar(), "vidu_s3::Dit::prefill_editing: not an Editing model");
  if (ctx.is_measuring()) {
    prefill_editing_body(ctx, refs, caption_hidden_bf16, caption_valid_len, nullptr, nullptr);
    return;
  }

  kernels::GridList ref_grids{};
  int n_ref = 0;
  build_grid_list(refs, ref_grids, n_ref);
  H3_CHECK(caption_hidden_bf16 != nullptr, "vidu_s3::Dit::prefill_editing: null caption");
  for (const RefLatentView& r : refs) H3_CHECK(r.data != nullptr, "vidu_s3::Dit::prefill_editing: null ref");
  H3_CHECK(kv_cache.allocated() && kv_cache.spec().ref_tokens == n_ref &&
                 kv_cache.spec().cap_tokens == caption_valid_len,
             "vidu_s3::Dit::prefill_editing: KvCache not allocated for matching ref/cap tokens");

  const cudaStream_t run_stream = stream ? stream : ctx.stream;
  gpu::DeviceGuard dev_guard(s_.device);
  ensure_device_weights(kv_cache.bytes(), ctx.scratch.limit, ctx.scratch.base != nullptr, run_stream);
  kv_cache.reset();

  perf::Range nvtx_range("vidu_prefill_editing");
  prefill_editing_body(ctx, refs, caption_hidden_bf16, caption_valid_len, &kv_cache, run_stream);
  kv_cache.set_editing_prefilled(true);
}

void Dit::step_editing_body(nn::Ctx& ctx, const EditingStepDims& dims, const __nv_bfloat16* target_noisy_bf16,
                            const __nv_bfloat16* source_clean_bf16, int t_idx, int frame_idx, int h_lat, int w_lat,
                            KvCache* kv_cache, __nv_bfloat16* vel_out_bf16, bool update_cache,
                            cudaStream_t stream) const {
  const BackboneConfig& cfg = host_.cfg;
  const int hidden = cfg.hidden;
  const int head_dim = cfg.head_dim;
  const int half_d = head_dim / 2;
  const int n_tok = h_lat * w_lat;
  const int sink_f = dims.sink_f;
  const int win_f = dims.win_f;
  const int hist_f = sink_f + win_f;
  const int sink_tok = sink_f * n_tok;
  const int win_tok = win_f * n_tok;
  const int ref_tok = dims.ref_tok;
  const int cap_tok = dims.cap_tok;
  const int kv_len = sink_tok + win_tok + ref_tok + cap_tok + 2 * n_tok;
  const bool cache_sink = (frame_idx < s_.sink_frames);
  const bool measuring = ctx.is_measuring();
  const bool has_source = measuring || (source_clean_bf16 != nullptr);

  auto sc = ctx.scope();
  const GlobalWeights gw = bind_or_measure_global(measuring);

  auto video_cos = ctx.alloc<float>(n_tok, half_d);
  auto video_sin = ctx.alloc<float>(n_tok, half_d);
  nn::Tensor<float> seg_cos;
  nn::Tensor<float> seg_sin;
  if (has_source) {
    seg_cos = ctx.alloc<float>(1, half_d);
    seg_sin = ctx.alloc<float>(1, half_d);
  }
  nn::Tensor<float> win_cos;
  nn::Tensor<float> win_sin;
  if (win_tok > 0) {
    win_cos = ctx.alloc<float>(win_tok, half_d);
    win_sin = ctx.alloc<float>(win_tok, half_d);
  }
  auto tgt_h = ctx.alloc<__nv_bfloat16>(n_tok, hidden);
  nn::Tensor<__nv_bfloat16> src_h;
  if (has_source) src_h = ctx.alloc<__nv_bfloat16>(n_tok, hidden);

  if (!measuring) {
    kernels::GridList cur_grid{};
    cur_grid.items[0] = {1, h_lat, w_lat};
    cur_grid.count = 1;
    kernels::build_video_phases(cur_grid, hist_f, head_dim, cfg.rope_mode, false, video_cos.data, video_sin.data,
                                stream);
    if (win_tok > 0) {
      kernels::GridList win_grid{};
      win_grid.items[0] = {win_f, h_lat, w_lat};
      win_grid.count = 1;
      kernels::build_video_phases(win_grid, sink_f, head_dim, cfg.rope_mode, false, win_cos.data, win_sin.data, stream);
    }
    if (has_source) {
      kernels::build_temporal_phases(1, 1, head_dim, cfg.rope_mode, 1.0f, true, seg_cos.data, seg_sin.data, stream);
    }
  }

  run_embed_norm(ctx, gw.patch_linear, gw.patch_norm, target_noisy_bf16, n_tok, hidden, tgt_h.data, stream);
  if (has_source) {
    run_embed_norm(ctx, gw.patch_linear, gw.patch_norm, source_clean_bf16, n_tok, hidden, src_h.data, stream);
  }

  for_each_layer(measuring, stream, [&](int layer, const LayerWeights& lw) {
    const bool is_last = (layer == cfg.layers - 1);
    const std::size_t step_off = static_cast<std::size_t>(t_idx) * 4u * static_cast<std::size_t>(hidden);
    const __nv_bfloat16* xs = lw.x_mod ? (lw.x_mod + step_off) : nullptr;
    const __nv_bfloat16* xg = xs ? (xs + hidden) : nullptr;
    const __nv_bfloat16* xms = xs ? (xs + 2 * hidden) : nullptr;
    const __nv_bfloat16* xmg = xs ? (xs + 3 * hidden) : nullptr;
    const __nv_bfloat16* ns = lw.x_mod;
    const __nv_bfloat16* ng = ns ? (ns + hidden) : nullptr;
    const __nv_bfloat16* nms = ns ? (ns + 2 * hidden) : nullptr;
    const __nv_bfloat16* nmg = ns ? (ns + 3 * hidden) : nullptr;

    {
      auto lsc = ctx.scope();
      auto attn_k = ctx.alloc<__nv_bfloat16>(kv_len, hidden);
      auto attn_v = ctx.alloc<__nv_bfloat16>(kv_len, hidden);
      auto xq = ctx.alloc<__nv_bfloat16>(n_tok, hidden);
      auto xk_raw = ctx.alloc<__nv_bfloat16>(n_tok, hidden);
      auto xk = ctx.alloc<__nv_bfloat16>(n_tok, hidden);
      auto xv = ctx.alloc<__nv_bfloat16>(n_tok, hidden);
      nn::Tensor<__nv_bfloat16> nq;
      nn::Tensor<__nv_bfloat16> nk;
      nn::Tensor<__nv_bfloat16> nv;
      if (has_source) {
        nq = ctx.alloc<__nv_bfloat16>(n_tok, hidden);
        nk = ctx.alloc<__nv_bfloat16>(n_tok, hidden);
        nv = ctx.alloc<__nv_bfloat16>(n_tok, hidden);
      }

      project_qkv(ctx, lw.x_qkv, tgt_h.data, xs, lw.q_norm, lw.k_norm, n_tok, xq.data, xk_raw.data, xv.data, stream);
      if (!measuring) {
        apply_video_rope(xq.data, xq.data, video_cos.data, video_sin.data, n_tok, cfg.heads, head_dim,
                         cfg.spatial_rotary, stream);
        apply_video_rope(xk_raw.data, xk.data, video_cos.data, video_sin.data, n_tok, cfg.heads, head_dim,
                         cfg.spatial_rotary, stream);
      }
      if (has_source) {
        project_qkv(ctx, lw.x_qkv, src_h.data, ns, lw.q_norm, lw.k_norm, n_tok, nq.data, nk.data, nv.data, stream);
        if (!measuring) {
          apply_video_rope(nq.data, nq.data, video_cos.data, video_sin.data, n_tok, cfg.heads, head_dim,
                           cfg.spatial_rotary, stream);
          apply_video_rope(nk.data, nk.data, video_cos.data, video_sin.data, n_tok, cfg.heads, head_dim,
                           cfg.spatial_rotary, stream);
          apply_temporal_rope(nq.data, nq.data, seg_cos.data, seg_sin.data, n_tok, cfg.heads, head_dim, head_dim, true,
                              kernels::RotaryMode::bf16, stream);
          apply_temporal_rope(nk.data, nk.data, seg_cos.data, seg_sin.data, n_tok, cfg.heads, head_dim, head_dim, true,
                              kernels::RotaryMode::bf16, stream);
          if (cfg.source_step0_only && kv_cache != nullptr) {
            const KvSlice src_dst = kv_cache->source_kv(layer);
            const std::size_t src_bytes =
                static_cast<std::size_t>(n_tok) * static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16);
            gpu::copy_d2d(src_dst.k, nk.data, src_bytes, stream);
            gpu::copy_d2d(src_dst.v, nv.data, src_bytes, stream);
          }
        }
      }

      if (!measuring) {
        std::size_t off = 0;
        const __nv_bfloat16* sk_ptr = has_source ? nk.data : kv_cache->source_kv(layer).k;
        const __nv_bfloat16* sv_ptr = has_source ? nv.data : kv_cache->source_kv(layer).v;
        if (sink_tok > 0) {
          const KvSlice sink_kv = kv_cache->video_sink(layer);
          append_kv(sink_kv.k, sink_kv.v, sink_tok, hidden, attn_k.data, attn_v.data, off, stream);
        }
        if (win_tok > 0) {
          const std::size_t win_off = off;
          const KvSlice win_kv = kv_cache->video_window(layer);
          append_kv(win_kv.k, win_kv.v, win_tok, hidden, attn_k.data, attn_v.data, off, stream);
          apply_video_rope(attn_k.data + win_off, attn_k.data + win_off, win_cos.data, win_sin.data, win_tok, cfg.heads,
                           head_dim, cfg.spatial_rotary, stream);
        }
        if (cfg.is_pro()) {
          append_kv(xk.data, xv.data, n_tok, hidden, attn_k.data, attn_v.data, off, stream);
          append_kv(sk_ptr, sv_ptr, n_tok, hidden, attn_k.data, attn_v.data, off, stream);
        }
        if (ref_tok > 0) {
          const KvSlice rkv = kv_cache->ref_kv(layer);
          append_kv(rkv.k, rkv.v, ref_tok, hidden, attn_k.data, attn_v.data, off, stream);
        }
        if (cap_tok > 0) {
          const KvSlice ckv = kv_cache->cap_kv(layer);
          append_kv(ckv.k, ckv.v, cap_tok, hidden, attn_k.data, attn_v.data, off, stream);
        }
        if (!cfg.is_pro()) {
          append_kv(xk.data, xv.data, n_tok, hidden, attn_k.data, attn_v.data, off, stream);
          append_kv(sk_ptr, sv_ptr, n_tok, hidden, attn_k.data, attn_v.data, off, stream);
        }
      }

      attend_and_project(ctx, lw.x_proj, xq.data, attn_k.data, attn_v.data, n_tok, kv_len, tgt_h.data, xg, stream);

      if (!measuring && update_cache) {
        kv_cache->write_video_layer(layer, cache_sink ? xk.data : xk_raw.data, xv.data, 1, attn_k.data, attn_v.data,
                                    stream);
      }

      if (!is_last && has_source) {
        attend_and_project(ctx, lw.x_proj, nq.data, nk.data, nv.data, n_tok, n_tok, src_h.data, ng, stream);
      }
    }

    if (!is_last && has_source) {
      auto msc = ctx.scope();
      auto mlp_in = ctx.alloc<__nv_bfloat16>(2 * n_tok, hidden);
      auto mlp_out = ctx.alloc<__nv_bfloat16>(2 * n_tok, hidden);
      const std::size_t half_elems = static_cast<std::size_t>(n_tok) * static_cast<std::size_t>(hidden);
      if (!measuring) {
        kernels::adaln4_modulate(tgt_h.data, xms, n_tok, hidden, k_rms_eps, mlp_in.data, stream);
        kernels::adaln4_modulate(src_h.data, nms, n_tok, hidden, k_rms_eps, mlp_in.data + half_elems, stream);
      }
      run_x_mlp(ctx, lw, cfg.is_pro(), mlp_in.data, 2 * n_tok, mlp_out.data, stream);
      if (!measuring) {
        kernels::adaln4_residual(tgt_h.data, mlp_out.data, xmg, n_tok, hidden, k_rms_eps, stream);
        kernels::adaln4_residual(src_h.data, mlp_out.data + half_elems, nmg, n_tok, hidden, k_rms_eps, stream);
      }
    } else {
      run_x_mlp_residual(ctx, lw, cfg.is_pro(), tgt_h.data, xms, xmg, n_tok, hidden, stream);
    }
  });

  if (vel_out_bf16 != nullptr) run_final_head(ctx, gw, tgt_h.data, t_idx, n_tok, vel_out_bf16, stream);
}

void Dit::step_editing(nn::Ctx& ctx, const __nv_bfloat16* target_noisy_bf16, const __nv_bfloat16* source_clean_bf16,
                       int t_idx, int frame_idx, int h_lat, int w_lat, KvCache& kv_cache, __nv_bfloat16* vel_out_bf16,
                       bool update_cache, cudaStream_t stream) {
  H3_CHECK(loaded() && !host_.cfg.is_avatar(), "vidu_s3::Dit::step_editing: not an Editing model");
  H3_CHECK(t_idx >= 0 && t_idx < static_cast<int>(host_.schedule.size()),
             "vidu_s3::Dit::step_editing: t_idx out of bounds");
  H3_CHECK(frame_idx >= 0 && h_lat > 0 && w_lat > 0, "vidu_s3::Dit::step_editing: invalid frame or grid");
  if (ctx.is_measuring()) {
    const EditingStepDims dims{
        kv_cache.allocated() ? kv_cache.sink_frames_filled() : s_.sink_frames,
        kv_cache.allocated() ? kv_cache.window_frames_filled() : std::max(0, s_.kv_cache_frames - s_.sink_frames),
        kv_cache.allocated() ? kv_cache.spec().ref_tokens : 0,
        kv_cache.allocated() ? kv_cache.spec().cap_tokens : 0,
    };
    step_editing_body(ctx, dims, target_noisy_bf16, source_clean_bf16, t_idx, frame_idx, h_lat, w_lat, nullptr,
                      vel_out_bf16, update_cache, nullptr);
    return;
  }

  const BackboneConfig& cfg = host_.cfg;
  const bool reuse_source = (source_clean_bf16 == nullptr);
  H3_CHECK(target_noisy_bf16 != nullptr, "vidu_s3::Dit::step_editing: null target");
  H3_CHECK(!reuse_source || (cfg.source_step0_only && kv_cache.has_source_kv_for(frame_idx)),
             "vidu_s3::Dit::step_editing: null source requires cached source_kv from step 0");
  H3_CHECK(kv_cache.allocated() && kv_cache.editing_prefilled(),
             "vidu_s3::Dit::step_editing: KvCache not prefilled");
  H3_CHECK(kv_cache.spec().h_lat == h_lat && kv_cache.spec().w_lat == w_lat,
             "vidu_s3::Dit::step_editing: spatial dims mismatch KvCache");
  H3_CHECK(kv_cache.spec().sink_frames == s_.sink_frames && kv_cache.spec().max_frames == s_.kv_cache_frames,
             "vidu_s3::Dit::step_editing: KvCache sink/max frames mismatch Dit config");
  H3_CHECK(frame_idx == kv_cache.chunk_index(),
             "vidu_s3::Dit::step_editing: frame_idx must match kv_cache.chunk_index()");

  const cudaStream_t run_stream = stream ? stream : ctx.stream;
  gpu::DeviceGuard dev_guard(s_.device);
  ensure_device_weights(kv_cache.bytes(), ctx.scratch.limit, ctx.scratch.base != nullptr, run_stream);

  const bool sq_g64 = host_.layer_layouts[0].x_fc2.kind == WeightKind::w8a8_g64;
  perf::state().swiglu_quant.hit(sq_g64, sq_g64 ? nullptr : (cfg.is_pro() ? "gelu_moe" : "bf16"), false);
  perf::Range nvtx_range("vidu_step_editing");

  const EditingStepDims dims{
      kv_cache.sink_frames_filled(),
      kv_cache.window_frames_filled(),
      kv_cache.spec().ref_tokens,
      kv_cache.spec().cap_tokens,
  };

  const bool steady_kv = kv_cache.is_window_full() && frame_idx >= s_.sink_frames;
  const int n_tok = h_lat * w_lat;
  const int kv_rows =
      kv_cache.video_frames() * n_tok + kv_cache.spec().ref_tokens + kv_cache.spec().cap_tokens + 2 * n_tok;
  const ViduGraphKey key =
      make_graph_key(ctx, kv_cache, 1, h_lat, w_lat, kv_rows, kv_cache.spec().cap_tokens, kv_cache.spec().ref_tokens,
                     reuse_source ? 0 : n_tok, 0, 0, t_idx, update_cache, target_noisy_bf16, vel_out_bf16,
                     source_clean_bf16, run_stream);
  run_graphed_step(steady_kv, key, run_stream, [&] {
    step_editing_body(ctx, dims, target_noisy_bf16, source_clean_bf16, t_idx, frame_idx, h_lat, w_lat, &kv_cache,
                      vel_out_bf16, update_cache, run_stream);
  });

  if (!reuse_source && cfg.source_step0_only) kv_cache.set_source_kv_frame(frame_idx);
  if (update_cache) kv_cache.commit_video(1);
}

void Dit::denoise_editing_chunk(nn::Ctx& ctx, float* target_f32_inout, const __nv_bfloat16* source_clean_bf16,
                                int frame_idx, int h_lat, int w_lat, KvCache& kv_cache, __nv_bfloat16* out_bf16,
                                cudaStream_t stream) {
  H3_CHECK(loaded() && !host_.cfg.is_avatar(), "vidu_s3::Dit::denoise_editing_chunk: not an Editing model");
  H3_CHECK(target_f32_inout != nullptr && source_clean_bf16 != nullptr,
             "vidu_s3::Dit::denoise_editing_chunk: null input");
  gpu::DeviceGuard dev_guard(s_.device);
  const BackboneConfig& cfg = host_.cfg;
  const int n_tok = h_lat * w_lat;
  const std::size_t elems = static_cast<std::size_t>(n_tok) * static_cast<std::size_t>(cfg.video_channels);
  const cudaStream_t run_stream = stream ? stream : ctx.stream;

  auto sc = ctx.scope();
  auto x_bf16 = ctx.alloc<__nv_bfloat16>(n_tok, cfg.video_channels);
  auto vel_bf16 = ctx.alloc<__nv_bfloat16>(n_tok, cfg.video_channels);
  const int num_ts = static_cast<int>(host_.timesteps.size());

  for (int step = num_ts - 1; step >= 1; --step) {
    const float s = host_.timesteps[static_cast<std::size_t>(step - 1)];
    const float t = host_.timesteps[static_cast<std::size_t>(step)];
    norm::f32_to_bf16(target_f32_inout, x_bf16.data, elems, run_stream);
    const bool write = (step == 1);
    const __nv_bfloat16* step_source = (cfg.source_step0_only && step < num_ts - 1) ? nullptr : source_clean_bf16;
    step_editing(ctx, x_bf16.data, step_source, step, frame_idx, h_lat, w_lat, kv_cache, vel_bf16.data, write,
                 run_stream);
    euler_update_f32(ctx, target_f32_inout, vel_bf16.data, n_tok, cfg.video_channels, s - t, run_stream);
  }
  if (out_bf16 != nullptr) {
    norm::f32_to_bf16(target_f32_inout, out_bf16, elems, run_stream);
  }
}

}  // namespace h3::vidu_s3
