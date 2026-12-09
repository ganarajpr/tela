#include "models/vidu_s3/dit.h"

#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/perf.h"
#include "kernels/norm/norm.h"

#include <vector>

namespace h3::vidu_s3 {

std::size_t Dit::prepare_avatar_scratch_bytes(std::span<const kernels::Grid3D> ref_grids, int cap_len, int audio_len,
                                              int max_hist_audio) const {
  H3_CHECK(loaded() && host_.cfg.is_avatar(), "vidu_s3::Dit::prepare_avatar_scratch_bytes: not an Avatar model");
  const int hist_a = max_hist_audio >= 0 ? max_hist_audio : make_kv_cache_spec(1, 1, 0, cap_len).max_audio_tokens();
  std::vector<RefLatentView> views(ref_grids.size());
  for (std::size_t i = 0; i < ref_grids.size(); ++i) {
    views[i] = {nullptr, ref_grids[i].height, ref_grids[i].width};
  }
  nn::Ctx m = nn::Ctx::measure();
  prepare_avatar_conditions_body(m, views, nullptr, cap_len, nullptr, audio_len, hist_a, nullptr, nullptr);
  return m.total_bytes();
}

std::size_t Dit::step_avatar_scratch_bytes(int frames, int h_lat, int w_lat, int ref_tokens, int cap_tokens,
                                           int cur_audio_tokens, int max_hist_frames) const {
  H3_CHECK(loaded() && host_.cfg.is_avatar(), "vidu_s3::Dit::step_avatar_scratch_bytes: not an Avatar model");
  H3_CHECK(frames > 0 && h_lat > 0 && w_lat > 0 && ref_tokens >= 0 && cap_tokens >= 0 && cur_audio_tokens >= 0,
             "vidu_s3::Dit::step_avatar_scratch_bytes: invalid dims");
  const BackboneConfig& cfg = host_.cfg;
  const int hist_f = max_hist_frames >= 0 ? max_hist_frames : s_.kv_cache_frames;
  const int n_tok = frames * h_lat * w_lat;
  const KvCacheSpec spec = make_kv_cache_spec(h_lat, w_lat, ref_tokens, cap_tokens);
  const int hist_a = (cfg.video_attends_hist_audio && max_hist_frames != 0) ? spec.max_audio_tokens() : 0;

  nn::Ctx m = nn::Ctx::measure();
  auto sc = m.scope();
  auto x_bf16 = m.alloc<__nv_bfloat16>(n_tok, cfg.video_channels);
  auto vel_bf16 = m.alloc<__nv_bfloat16>(n_tok, cfg.video_channels);
  static __nv_bfloat16 k_vel_sentinel{};
  const AvatarStepDims dims{hist_f, hist_a, ref_tokens, cur_audio_tokens, cap_tokens};
  step_avatar_body(m, dims, x_bf16.data, 0, frames, h_lat, w_lat, nullptr, &k_vel_sentinel, false, false, nullptr);
  euler_update_f32(m, nullptr, vel_bf16.data, n_tok, cfg.video_channels, 0.0f, nullptr);
  {
    auto asc = m.scope();
    (void)KvCache::alloc_audio_bounce(m, spec, spec.audio_body_tokens);
  }
  return m.total_bytes();
}

void Dit::prepare_avatar_conditions_body(nn::Ctx& ctx, std::span<const RefLatentView> refs,
                                         const __nv_bfloat16* caption_hidden_bf16, int caption_valid_len,
                                         const __nv_bfloat16* audio_cond_bf16, int audio_len, int hist_audio,
                                         KvCache* kv_cache, cudaStream_t stream) const {
  H3_CHECK(refs.size() <= 3, "vidu_s3::Dit::prepare_avatar_conditions: at most 3 reference latents supported");
  H3_CHECK(caption_valid_len > 0 &&
                 (host_.cfg.caption_length == 0 || caption_valid_len <= host_.cfg.caption_length),
             "vidu_s3::Dit::prepare_avatar_conditions: invalid caption_valid_len");
  H3_CHECK(audio_len > 0, "vidu_s3::Dit::prepare_avatar_conditions: non-positive audio_len");

  kernels::GridList ref_grids{};
  int n_ref = 0;
  build_grid_list(refs, ref_grids, n_ref);

  const BackboneConfig& cfg = host_.cfg;
  const int hidden = cfg.hidden;
  const int head_dim = cfg.head_dim;
  const int audio_rot_dim = head_dim / 4;
  const int cap_len = caption_valid_len;
  const bool measuring = ctx.is_measuring();

  auto sc = ctx.scope();
  const GlobalWeights gw = bind_or_measure_global(measuring);

  auto audio_cos = ctx.alloc<float>(audio_len, audio_rot_dim / 2);
  auto audio_sin = ctx.alloc<float>(audio_len, audio_rot_dim / 2);
  nn::Tensor<float> hist_a_cos;
  nn::Tensor<float> hist_a_sin;
  if (hist_audio > 0) {
    hist_a_cos = ctx.alloc<float>(hist_audio, audio_rot_dim / 2);
    hist_a_sin = ctx.alloc<float>(hist_audio, audio_rot_dim / 2);
  }
  nn::Tensor<float> ref_cos;
  nn::Tensor<float> ref_sin;
  if (n_ref > 0) {
    ref_cos = ctx.alloc<float>(n_ref, head_dim / 2);
    ref_sin = ctx.alloc<float>(n_ref, head_dim / 2);
  }

  auto cap_h = ctx.alloc<__nv_bfloat16>(cap_len, hidden);
  auto aud_h = ctx.alloc<__nv_bfloat16>(audio_len, hidden);
  nn::Tensor<__nv_bfloat16> ref_h;
  if (n_ref > 0) ref_h = ctx.alloc<__nv_bfloat16>(n_ref, hidden);

  if (!measuring) {
    kernels::build_temporal_phases(hist_audio, audio_len, audio_rot_dim, cfg.rope_mode, cfg.rope_interpolate_factor,
                                   false, audio_cos.data, audio_sin.data, stream);
    if (hist_audio > 0) {
      kernels::build_temporal_phases(0, hist_audio, audio_rot_dim, cfg.rope_mode, cfg.rope_interpolate_factor, false,
                                     hist_a_cos.data, hist_a_sin.data, stream);
    }
    if (n_ref > 0) {
      kernels::build_video_phases(ref_grids, 0, head_dim, cfg.rope_mode, true, ref_cos.data, ref_sin.data, stream);
    }
  }

  run_linear(ctx, gw.c_proj, caption_hidden_bf16, cap_len, cap_h.data, stream);
  run_embed_norm(ctx, gw.a_linear, gw.a_norm, audio_cond_bf16, audio_len, hidden, aud_h.data, stream);
  if (n_ref > 0) embed_refs(ctx, gw, refs, n_ref, ref_h.data, stream);

  if (!measuring) {
    kv_cache->set_cur_audio_tokens(audio_len);
    kv_cache->set_cur_ref_tokens(n_ref);
    kv_cache->set_cur_cap_tokens(cap_len);
  }

  for_each_layer(measuring, stream, [&](int layer, const LayerWeights& lw) {
    const bool is_last = (layer == cfg.layers - 1);
    const __nv_bfloat16* cs = lw.c_mod;
    const __nv_bfloat16* cg = cs ? (cs + hidden) : nullptr;
    const __nv_bfloat16* cms = cs ? (cs + 2 * hidden) : nullptr;
    const __nv_bfloat16* cmg = cs ? (cs + 3 * hidden) : nullptr;
    const __nv_bfloat16* as = lw.a_mod;
    const __nv_bfloat16* ag = as ? (as + hidden) : nullptr;
    const __nv_bfloat16* ams = as ? (as + 2 * hidden) : nullptr;
    const __nv_bfloat16* amg = as ? (as + 3 * hidden) : nullptr;
    const __nv_bfloat16* rs = lw.x_mod;
    const __nv_bfloat16* rg = rs ? (rs + hidden) : nullptr;
    const __nv_bfloat16* rms = rs ? (rs + 2 * hidden) : nullptr;
    const __nv_bfloat16* rmg = rs ? (rs + 3 * hidden) : nullptr;

    {
      auto lsc = ctx.scope();
      auto cq = ctx.alloc<__nv_bfloat16>(cap_len, hidden);
      auto ck = ctx.alloc<__nv_bfloat16>(cap_len, hidden);
      auto cv = ctx.alloc<__nv_bfloat16>(cap_len, hidden);
      project_qkv(ctx, lw.c_qkv, cap_h.data, cs, lw.c_q_norm, lw.c_k_norm, cap_len, cq.data, ck.data, cv.data, stream);
      const std::size_t cap_bytes =
          static_cast<std::size_t>(cap_len) * static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16);
      if (!measuring) {
        const KvSlice cap_dst = kv_cache->cap_kv(layer);
        gpu::copy_d2d(cap_dst.k, ck.data, cap_bytes, stream);
        gpu::copy_d2d(cap_dst.v, cv.data, cap_bytes, stream);
      }

      if (!is_last && lw.c_proj.present()) {
        attend_and_project(ctx, lw.c_proj, cq.data, ck.data, cv.data, cap_len, cap_len, cap_h.data, cg, stream);
      }

      {
        auto asc = ctx.scope();
        auto aq = ctx.alloc<__nv_bfloat16>(audio_len, hidden);
        auto ak_raw = ctx.alloc<__nv_bfloat16>(audio_len, hidden);
        auto ak = ctx.alloc<__nv_bfloat16>(audio_len, hidden);
        auto av = ctx.alloc<__nv_bfloat16>(audio_len, hidden);
        project_qkv(ctx, lw.a_qkv, aud_h.data, as, lw.a_q_norm, lw.a_k_norm, audio_len, aq.data, ak_raw.data, av.data,
                    stream);
        const std::size_t a_bytes =
            static_cast<std::size_t>(audio_len) * static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16);
        if (!measuring) {
          apply_temporal_rope(aq.data, aq.data, audio_cos.data, audio_sin.data, audio_len, cfg.heads, head_dim,
                              audio_rot_dim, false, kernels::RotaryMode::fp32, stream);
          apply_temporal_rope(ak_raw.data, ak.data, audio_cos.data, audio_sin.data, audio_len, cfg.heads, head_dim,
                              audio_rot_dim, false, kernels::RotaryMode::fp32, stream);

          const KvSlice a_cur_dst = kv_cache->audio_cur(layer);
          gpu::copy_d2d(kv_cache->audio_raw_k(layer), ak_raw.data, a_bytes, stream);
          gpu::copy_d2d(a_cur_dst.k, ak.data, a_bytes, stream);
          gpu::copy_d2d(a_cur_dst.v, av.data, a_bytes, stream);
        }

        if (!is_last) {
          const int akv_len = hist_audio + audio_len + cap_len;
          auto ak_cat = ctx.alloc<__nv_bfloat16>(akv_len, hidden);
          auto av_cat = ctx.alloc<__nv_bfloat16>(akv_len, hidden);
          if (!measuring) {
            std::size_t off = 0;
            if (hist_audio > 0) {
              const KvSlice ah = kv_cache->audio_history(layer);
              append_kv(ah.k, ah.v, hist_audio, hidden, ak_cat.data, av_cat.data, off, stream);
              apply_temporal_rope(ak_cat.data, ak_cat.data, hist_a_cos.data, hist_a_sin.data, hist_audio, cfg.heads,
                                  head_dim, audio_rot_dim, false, kernels::RotaryMode::fp32, stream);
            }
            append_kv(ak.data, av.data, audio_len, hidden, ak_cat.data, av_cat.data, off, stream);
            append_kv(ck.data, cv.data, cap_len, hidden, ak_cat.data, av_cat.data, off, stream);
          }

          attend_and_project(ctx, lw.a_proj, aq.data, ak_cat.data, av_cat.data, audio_len, akv_len, aud_h.data, ag,
                             stream);
        }
      }

      if (n_ref > 0) {
        auto rsc = ctx.scope();
        auto rq = ctx.alloc<__nv_bfloat16>(n_ref, hidden);
        auto rk = ctx.alloc<__nv_bfloat16>(n_ref, hidden);
        auto rv = ctx.alloc<__nv_bfloat16>(n_ref, hidden);
        project_qkv(ctx, lw.x_qkv, ref_h.data, rs, lw.q_norm, lw.k_norm, n_ref, rq.data, rk.data, rv.data, stream);
        if (!measuring) {
          apply_video_rope(rq.data, rq.data, ref_cos.data, ref_sin.data, n_ref, cfg.heads, head_dim, cfg.spatial_rotary,
                           stream);
          apply_video_rope(rk.data, rk.data, ref_cos.data, ref_sin.data, n_ref, cfg.heads, head_dim, cfg.spatial_rotary,
                           stream);
          if (lw.r_embed != nullptr) {
            int tok_off = 0;
            for (int r = 0; r < static_cast<int>(refs.size()); ++r) {
              const int r_tok = refs[static_cast<std::size_t>(r)].height * refs[static_cast<std::size_t>(r)].width;
              const std::size_t elem_off = static_cast<std::size_t>(tok_off) * static_cast<std::size_t>(hidden);
              kernels::add_r_embed(rq.data + elem_off, lw.r_embed, nullptr, r + 1, r_tok, cfg.heads, head_dim, hidden,
                                   head_dim, stream);
              kernels::add_r_embed(rk.data + elem_off, lw.r_embed, nullptr, r + 1, r_tok, cfg.heads, head_dim, hidden,
                                   head_dim, stream);
              tok_off += r_tok;
            }
          }
          const KvSlice ref_dst = kv_cache->ref_kv(layer);
          const std::size_t ref_bytes =
              static_cast<std::size_t>(n_ref) * static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16);
          gpu::copy_d2d(ref_dst.k, rk.data, ref_bytes, stream);
          gpu::copy_d2d(ref_dst.v, rv.data, ref_bytes, stream);
        }

        if (!is_last) {
          if (cfg.is_pro() && refs.size() > 1) {
            auto rout = ctx.alloc<__nv_bfloat16>(n_ref, hidden);
            auto rproj = ctx.alloc<__nv_bfloat16>(n_ref, hidden);
            int tok_off = 0;
            for (const RefLatentView& r : refs) {
              const int r_tok = r.height * r.width;
              const std::size_t off = static_cast<std::size_t>(tok_off) * static_cast<std::size_t>(hidden);
              attend_qkv(ctx, rq.data + off, rk.data, rv.data, r_tok, n_ref, cfg.heads, head_dim, s_.use_sage,
                         gpu::device(s_.gpu_facts), s_.sage_path, rout.data + off, stream);
              tok_off += r_tok;
            }
            run_linear(ctx, lw.x_proj, rout.data, n_ref, rproj.data, stream);
            if (!measuring) kernels::adaln4_residual(ref_h.data, rproj.data, rg, n_ref, hidden, k_rms_eps, stream);
          } else {
            attend_and_project(ctx, lw.x_proj, rq.data, rk.data, rv.data, n_ref, n_ref, ref_h.data, rg, stream);
          }
        }
      }
    }

    if (!is_last) {
      if (lw.c_fc1.present() && lw.c_fc2.present()) {
        run_mlp_residual(ctx, lw.c_fc1, lw.c_fc2, cfg.is_pro(), cap_h.data, cms, cmg, cap_len, hidden, stream);
      }
      run_mlp_residual(ctx, lw.a_fc1, lw.a_fc2, cfg.is_pro(), aud_h.data, ams, amg, audio_len, hidden, stream);
      if (n_ref > 0) run_x_mlp_residual(ctx, lw, cfg.is_pro(), ref_h.data, rms, rmg, n_ref, hidden, stream);
    }
  });
}

void Dit::prepare_avatar_conditions(nn::Ctx& ctx, std::span<const RefLatentView> refs,
                                    const __nv_bfloat16* caption_hidden_bf16, int caption_valid_len,
                                    const __nv_bfloat16* audio_cond_bf16, int audio_len, KvCache& kv_cache,
                                    cudaStream_t stream) {
  H3_CHECK(loaded() && host_.cfg.is_avatar(), "vidu_s3::Dit::prepare_avatar_conditions: not an Avatar model");
  if (ctx.is_measuring()) {
    const int hist_a = kv_cache.allocated() ? kv_cache.audio_tokens()
                                            : make_kv_cache_spec(1, 1, 0, caption_valid_len).max_audio_tokens();
    prepare_avatar_conditions_body(ctx, refs, caption_hidden_bf16, caption_valid_len, audio_cond_bf16, audio_len,
                                   hist_a, nullptr, nullptr);
    return;
  }

  H3_CHECK(caption_hidden_bf16 != nullptr && audio_cond_bf16 != nullptr,
             "vidu_s3::Dit::prepare_avatar_conditions: null caption or audio");
  kernels::GridList ref_grids{};
  int n_ref = 0;
  build_grid_list(refs, ref_grids, n_ref);
  for (const RefLatentView& r : refs) {
    H3_CHECK(r.data != nullptr, "vidu_s3::Dit::prepare_avatar_conditions: null ref");
  }
  H3_CHECK(kv_cache.allocated() && kv_cache.spec().task == Task::avatar && n_ref <= kv_cache.spec().ref_tokens &&
                 caption_valid_len <= kv_cache.spec().cap_tokens,
             "vidu_s3::Dit::prepare_avatar_conditions: KvCache mismatch");

  const cudaStream_t run_stream = stream ? stream : ctx.stream;
  gpu::DeviceGuard dev_guard(s_.device);
  ensure_device_weights(kv_cache.bytes(), ctx.scratch.limit, ctx.scratch.base != nullptr, run_stream);
  perf::Range nvtx_range("vidu_prepare_avatar");

  prepare_avatar_conditions_body(ctx, refs, caption_hidden_bf16, caption_valid_len, audio_cond_bf16, audio_len,
                                 kv_cache.audio_tokens(), &kv_cache, run_stream);
  kv_cache.set_avatar_cond_ready(true);
}

void Dit::step_avatar_body(nn::Ctx& ctx, const AvatarStepDims& dims, const __nv_bfloat16* video_bf16, int t_idx,
                           int frames, int h_lat, int w_lat, KvCache* kv_cache, __nv_bfloat16* vel_out_bf16,
                           bool update_cache, bool write_pending_i0, cudaStream_t stream) const {
  const BackboneConfig& cfg = host_.cfg;
  const int hidden = cfg.hidden;
  const int head_dim = cfg.head_dim;
  const int half_d = head_dim / 2;
  const int audio_rot_dim = head_dim / 4;
  const int ft = h_lat * w_lat;
  const int n_tok = frames * ft;
  const int hist_f = dims.hist_f;
  const int hist_tok = hist_f * ft;
  const int hist_a_tok = dims.hist_a_tok;
  const int ref_tok = dims.ref_tok;
  const int cur_a_tok = dims.cur_a_tok;
  const int cap_tok = dims.cap_tok;
  const int kv_len = ref_tok + hist_tok + hist_a_tok + n_tok + cur_a_tok + cap_tok;
  const bool measuring = ctx.is_measuring();

  auto sc = ctx.scope();
  const GlobalWeights gw = bind_or_measure_global(measuring);

  auto video_cos = ctx.alloc<float>(n_tok, half_d);
  auto video_sin = ctx.alloc<float>(n_tok, half_d);
  nn::Tensor<float> hist_cos;
  nn::Tensor<float> hist_sin;
  if (hist_tok > 0) {
    hist_cos = ctx.alloc<float>(hist_tok, half_d);
    hist_sin = ctx.alloc<float>(hist_tok, half_d);
  }
  nn::Tensor<float> hist_a_cos;
  nn::Tensor<float> hist_a_sin;
  if (hist_a_tok > 0) {
    hist_a_cos = ctx.alloc<float>(hist_a_tok, audio_rot_dim / 2);
    hist_a_sin = ctx.alloc<float>(hist_a_tok, audio_rot_dim / 2);
  }
  auto h = ctx.alloc<__nv_bfloat16>(n_tok, hidden);

  if (!measuring) {
    kernels::GridList cur_grid{};
    cur_grid.items[0] = {frames, h_lat, w_lat};
    cur_grid.count = 1;
    kernels::build_video_phases(cur_grid, hist_f, head_dim, cfg.rope_mode, false, video_cos.data, video_sin.data,
                                stream);
    if (hist_tok > 0) {
      kernels::GridList hist_grid{};
      hist_grid.items[0] = {hist_f, h_lat, w_lat};
      hist_grid.count = 1;
      kernels::build_video_phases(hist_grid, 0, head_dim, cfg.rope_mode, false, hist_cos.data, hist_sin.data, stream);
    }
    if (hist_a_tok > 0) {
      kernels::build_temporal_phases(0, hist_a_tok, audio_rot_dim, cfg.rope_mode, cfg.rope_interpolate_factor, false,
                                     hist_a_cos.data, hist_a_sin.data, stream);
    }
  }
  run_embed_norm(ctx, gw.patch_linear, gw.patch_norm, video_bf16, n_tok, hidden, h.data, stream);

  for_each_layer(measuring, stream, [&](int layer, const LayerWeights& lw) {
    const bool is_last = (layer == cfg.layers - 1);
    const std::size_t step_off = static_cast<std::size_t>(t_idx) * 4u * static_cast<std::size_t>(hidden);
    const __nv_bfloat16* scale = lw.x_mod ? (lw.x_mod + step_off) : nullptr;
    const __nv_bfloat16* gate = scale ? (scale + hidden) : nullptr;
    const __nv_bfloat16* mlp_scale = scale ? (scale + 2 * hidden) : nullptr;
    const __nv_bfloat16* mlp_gate = scale ? (scale + 3 * hidden) : nullptr;

    {
      auto lsc = ctx.scope();
      auto q = ctx.alloc<__nv_bfloat16>(n_tok, hidden);
      auto k_raw = ctx.alloc<__nv_bfloat16>(n_tok, hidden);
      auto k_rot = ctx.alloc<__nv_bfloat16>(n_tok, hidden);
      auto v = ctx.alloc<__nv_bfloat16>(n_tok, hidden);
      project_qkv(ctx, lw.x_qkv, h.data, scale, lw.q_norm, lw.k_norm, n_tok, q.data, k_raw.data, v.data, stream);

      if (!measuring) {
        apply_video_rope(q.data, q.data, video_cos.data, video_sin.data, n_tok, cfg.heads, head_dim, cfg.spatial_rotary,
                         stream);
        apply_video_rope(k_raw.data, k_rot.data, video_cos.data, video_sin.data, n_tok, cfg.heads, head_dim,
                         cfg.spatial_rotary, stream);
        if (lw.r_embed != nullptr) {
          kernels::add_r_embed(q.data, lw.r_embed, nullptr, 0, n_tok, cfg.heads, head_dim, hidden, head_dim, stream);
          kernels::add_r_embed(k_rot.data, lw.r_embed, nullptr, 0, n_tok, cfg.heads, head_dim, hidden, head_dim,
                               stream);
        }
      }

      auto attn_k = ctx.alloc<__nv_bfloat16>(kv_len, hidden);
      auto attn_v = ctx.alloc<__nv_bfloat16>(kv_len, hidden);
      if (!measuring) {
        std::size_t off = 0;
        auto append_hist_video = [&] {
          if (hist_tok <= 0) return;
          const std::size_t h_off = off;
          const KvSlice hkv = kv_cache->video_history(layer);
          append_kv(hkv.k, hkv.v, hist_tok, hidden, attn_k.data, attn_v.data, off, stream);
          apply_video_rope(attn_k.data + h_off, attn_k.data + h_off, hist_cos.data, hist_sin.data, hist_tok, cfg.heads,
                           head_dim, cfg.spatial_rotary, stream);
          if (lw.r_embed != nullptr) {
            kernels::add_r_embed(attn_k.data + h_off, lw.r_embed, nullptr, 0, hist_tok, cfg.heads, head_dim, hidden,
                                 head_dim, stream);
          }
        };
        if (cfg.video_attends_hist_audio) {
          append_hist_video();
          if (hist_a_tok > 0) {
            const std::size_t ha_off = off;
            const KvSlice ah = kv_cache->audio_history(layer);
            append_kv(ah.k, ah.v, hist_a_tok, hidden, attn_k.data, attn_v.data, off, stream);
            apply_temporal_rope(attn_k.data + ha_off, attn_k.data + ha_off, hist_a_cos.data, hist_a_sin.data,
                                hist_a_tok, cfg.heads, head_dim, audio_rot_dim, false, kernels::RotaryMode::fp32,
                                stream);
          }
          if (ref_tok > 0) {
            const KvSlice rkv = kv_cache->ref_kv(layer);
            append_kv(rkv.k, rkv.v, ref_tok, hidden, attn_k.data, attn_v.data, off, stream);
          }
        } else {
          if (ref_tok > 0) {
            const KvSlice rkv = kv_cache->ref_kv(layer);
            append_kv(rkv.k, rkv.v, ref_tok, hidden, attn_k.data, attn_v.data, off, stream);
          }
          append_hist_video();
        }
        append_kv(k_rot.data, v.data, n_tok, hidden, attn_k.data, attn_v.data, off, stream);
        if (cur_a_tok > 0) {
          const KvSlice akv = kv_cache->audio_cur(layer);
          append_kv(akv.k, akv.v, cur_a_tok, hidden, attn_k.data, attn_v.data, off, stream);
        }
        if (cap_tok > 0) {
          const KvSlice ckv = kv_cache->cap_kv(layer);
          append_kv(ckv.k, ckv.v, cap_tok, hidden, attn_k.data, attn_v.data, off, stream);
        }
      }

      if (!is_last || vel_out_bf16 != nullptr) {
        attend_and_project(ctx, lw.x_proj, q.data, attn_k.data, attn_v.data, n_tok, kv_len, h.data, gate, stream);
      }

      if (!measuring) {
        if (write_pending_i0) {
          kv_cache->write_pending_i0_layer(layer, k_raw.data, v.data, stream);
        } else if (update_cache) {
          kv_cache->write_video_layer(layer, k_raw.data, v.data, frames, attn_k.data, attn_v.data, stream);
        }
      }
    }

    if (!is_last || vel_out_bf16 != nullptr) {
      run_x_mlp_residual(ctx, lw, cfg.is_pro(), h.data, mlp_scale, mlp_gate, n_tok, hidden, stream);
    }
  });

  if (vel_out_bf16 != nullptr) run_final_head(ctx, gw, h.data, t_idx, n_tok, vel_out_bf16, stream);
}

void Dit::step_avatar(nn::Ctx& ctx, const __nv_bfloat16* video_bf16, int t_idx, int frames, int h_lat, int w_lat,
                      KvCache& kv_cache, __nv_bfloat16* vel_out_bf16, bool update_cache, bool write_pending_i0,
                      cudaStream_t stream) {
  H3_CHECK(loaded() && host_.cfg.is_avatar(), "vidu_s3::Dit::step_avatar: not an Avatar model");
  H3_CHECK(t_idx >= 0 && t_idx < static_cast<int>(host_.schedule.size()),
             "vidu_s3::Dit::step_avatar: t_idx out of bounds");
  H3_CHECK(frames > 0 && h_lat > 0 && w_lat > 0, "vidu_s3::Dit::step_avatar: invalid video dims");
  if (ctx.is_measuring()) {
    const BackboneConfig& cfg = host_.cfg;
    const AvatarStepDims dims{
        kv_cache.allocated() ? kv_cache.video_frames() : s_.kv_cache_frames,
        cfg.video_attends_hist_audio ? (kv_cache.allocated() ? kv_cache.audio_tokens() : 0) : 0,
        kv_cache.allocated() ? kv_cache.cur_ref_tokens() : 0,
        kv_cache.allocated() ? kv_cache.cur_audio_tokens() : 0,
        kv_cache.allocated() ? kv_cache.cur_cap_tokens() : 0,
    };
    step_avatar_body(ctx, dims, video_bf16, t_idx, frames, h_lat, w_lat, nullptr, vel_out_bf16, update_cache,
                     write_pending_i0, nullptr);
    return;
  }

  H3_CHECK(video_bf16 != nullptr, "vidu_s3::Dit::step_avatar: null video input");
  H3_CHECK(!(update_cache && write_pending_i0),
             "vidu_s3::Dit::step_avatar: cannot set both update_cache and write_pending_i0");
  H3_CHECK(kv_cache.allocated() && kv_cache.avatar_cond_ready(),
             "vidu_s3::Dit::step_avatar: KvCache conditions not prepared");
  H3_CHECK(kv_cache.spec().h_lat == h_lat && kv_cache.spec().w_lat == w_lat,
             "vidu_s3::Dit::step_avatar: spatial dims mismatch KvCache");
  H3_CHECK(kv_cache.spec().sink_frames == s_.sink_frames && kv_cache.spec().max_frames == s_.kv_cache_frames,
             "vidu_s3::Dit::step_avatar: KvCache sink/max frames mismatch Dit config");

  const cudaStream_t run_stream = stream ? stream : ctx.stream;
  gpu::DeviceGuard dev_guard(s_.device);
  ensure_device_weights(kv_cache.bytes(), ctx.scratch.limit, ctx.scratch.base != nullptr, run_stream);

  const BackboneConfig& cfg = host_.cfg;
  const bool sq_g64 = host_.layer_layouts[0].x_fc2.kind == WeightKind::w8a8_g64;
  perf::state().swiglu_quant.hit(sq_g64, sq_g64 ? nullptr : (cfg.is_pro() ? "gelu_moe" : "bf16"), false);
  perf::Range nvtx_range("vidu_step_avatar");

  const int hist_a_tok = cfg.video_attends_hist_audio ? kv_cache.audio_tokens() : 0;
  const AvatarStepDims dims{
      kv_cache.video_frames(),
      hist_a_tok,
      kv_cache.cur_ref_tokens(),
      kv_cache.cur_audio_tokens(),
      kv_cache.cur_cap_tokens(),
  };

  const bool steady_kv = kv_cache.is_window_full() && !write_pending_i0 && frames == cfg.chunk_frames;
  const int n_tok = frames * h_lat * w_lat;
  const int kv_rows = kv_cache.cur_ref_tokens() + kv_cache.video_frames() * h_lat * w_lat + hist_a_tok + n_tok +
                      kv_cache.cur_audio_tokens() + kv_cache.cur_cap_tokens();
  const ViduGraphKey key =
      make_graph_key(ctx, kv_cache, frames, h_lat, w_lat, kv_rows, kv_cache.cur_cap_tokens(), kv_cache.cur_ref_tokens(),
                     0, kv_cache.cur_audio_tokens(), hist_a_tok, t_idx, update_cache, video_bf16, vel_out_bf16, nullptr,
                     run_stream);
  run_graphed_step(steady_kv, key, run_stream, [&] {
    step_avatar_body(ctx, dims, video_bf16, t_idx, frames, h_lat, w_lat, &kv_cache, vel_out_bf16, update_cache,
                     write_pending_i0, run_stream);
  });

  if (write_pending_i0) kv_cache.commit_pending_i0();
  else if (update_cache) kv_cache.commit_video(frames);
}

void Dit::prefill_avatar(nn::Ctx& ctx, const __nv_bfloat16* head_latent_bf16, const __nv_bfloat16* head_renoised_bf16,
                         std::span<const RefLatentView> refs, const __nv_bfloat16* caption_hidden_bf16,
                         int caption_valid_len, const __nv_bfloat16* audio_cond_bf16, int audio_len, int h_lat,
                         int w_lat, KvCache& kv_cache, cudaStream_t stream) {
  H3_CHECK(loaded() && host_.cfg.is_avatar(), "vidu_s3::Dit::prefill_avatar: not an Avatar model");
  gpu::DeviceGuard dev_guard(s_.device);
  const cudaStream_t run_stream = stream ? stream : ctx.stream;
  kv_cache.reset();
  prepare_avatar_conditions(ctx, refs, caption_hidden_bf16, caption_valid_len, audio_cond_bf16, audio_len, kv_cache,
                            run_stream);
  if (s_.i0_renoise_t > 0.0f) {
    H3_CHECK(head_renoised_bf16 != nullptr, "vidu_s3::Dit::prefill_avatar: i0_renoise_t > 0 requires head_renoised");
    const int renoise_idx = static_cast<int>(host_.timesteps.size());
    step_avatar(ctx, head_renoised_bf16, renoise_idx, 1, h_lat, w_lat, kv_cache, nullptr, false, true, run_stream);
  }
  step_avatar(ctx, head_latent_bf16, 0, 1, h_lat, w_lat, kv_cache, nullptr, true, false, run_stream);
  kv_cache.commit_avatar_audio(ctx, run_stream);
}

void Dit::denoise_avatar_chunk(nn::Ctx& ctx, float* video_f32_inout, std::span<const RefLatentView> refs,
                               const __nv_bfloat16* caption_hidden_bf16, int caption_valid_len,
                               const __nv_bfloat16* audio_cond_bf16, int audio_len, int frames, int h_lat, int w_lat,
                               KvCache& kv_cache, __nv_bfloat16* out_bf16, cudaStream_t stream) {
  H3_CHECK(loaded() && host_.cfg.is_avatar(), "vidu_s3::Dit::denoise_avatar_chunk: not an Avatar model");
  H3_CHECK(video_f32_inout != nullptr && frames > 0, "vidu_s3::Dit::denoise_avatar_chunk: invalid input");
  gpu::DeviceGuard dev_guard(s_.device);
  const BackboneConfig& cfg = host_.cfg;
  const int n_tok = frames * h_lat * w_lat;
  const std::size_t elems = static_cast<std::size_t>(n_tok) * static_cast<std::size_t>(cfg.video_channels);
  const cudaStream_t run_stream = stream ? stream : ctx.stream;

  const int chunk = kv_cache.chunk_index();
  if (kv_cache.has_pending_i0_ready() && chunk == kv_cache.spec().total_chunks()) {
    kv_cache.apply_pending_i0(run_stream);
  }

  prepare_avatar_conditions(ctx, refs, caption_hidden_bf16, caption_valid_len, audio_cond_bf16, audio_len, kv_cache,
                            run_stream);

  auto sc = ctx.scope();
  auto x_bf16 = ctx.alloc<__nv_bfloat16>(n_tok, cfg.video_channels);
  auto vel_bf16 = ctx.alloc<__nv_bfloat16>(n_tok, cfg.video_channels);
  if (cfg.bf16_initial_noise) {
    norm::f32_to_bf16(video_f32_inout, x_bf16.data, elems, run_stream);
    norm::bf16_to_f32(x_bf16.data, video_f32_inout, elems, run_stream);
  }
  const bool clean_sink = s_.sink_clean && chunk < kv_cache.spec().sink_chunks();
  const int num_ts = static_cast<int>(host_.timesteps.size());

  for (int step = num_ts - 1; step >= 1; --step) {
    const float s = host_.timesteps[static_cast<std::size_t>(step - 1)];
    const float t = host_.timesteps[static_cast<std::size_t>(step)];
    norm::f32_to_bf16(video_f32_inout, x_bf16.data, elems, run_stream);
    const bool write = !clean_sink && (step == 1);
    step_avatar(ctx, x_bf16.data, step, frames, h_lat, w_lat, kv_cache, vel_bf16.data, write, false, run_stream);
    euler_update_f32(ctx, video_f32_inout, vel_bf16.data, n_tok, cfg.video_channels, s - t, run_stream);
  }
  norm::f32_to_bf16(video_f32_inout, x_bf16.data, elems, run_stream);
  if (clean_sink) {
    step_avatar(ctx, x_bf16.data, 0, frames, h_lat, w_lat, kv_cache, nullptr, true, false, run_stream);
  }
  kv_cache.commit_avatar_audio(ctx, run_stream);
  if (out_bf16 != nullptr) gpu::copy_d2d(out_bf16, x_bf16.data, elems * sizeof(__nv_bfloat16), run_stream);
}

}  // namespace h3::vidu_s3
