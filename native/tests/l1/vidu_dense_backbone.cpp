#include "check.h"
#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/os.h"
#include "core/perf.h"
#include "core/safetensors.h"
#include "l1/vidu_backbone_oracle.h"
#include "models/vidu_s3/dit.h"
#include "models/vidu_s3/kv_cache.h"
#include "nn/ctx.h"
#include "synth_safetensors.h"
#include "test_gpu_utils.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace {

using namespace h3;
namespace v3 = h3::vidu_s3;
namespace fs = std::filesystem;
using check::require;
using vidu_oracle::CpuEditingState;
using vidu_oracle::LinearData;
using vidu_oracle::add_linear;
using vidu_oracle::cpu_prefill_editing;
using vidu_oracle::cpu_step_editing;
using vidu_oracle::gated_mlp_cpu;
using vidu_oracle::make_linear;

struct SynthLayer {
  LinearData x_adamod, c_adamod, a_adamod;
  LinearData x_qkv, x_proj, c_qkv, c_proj, a_qkv, a_proj;
  LinearData x_fc1, x_fc2, c_fc1, c_fc2, a_fc1, a_fc2;
  std::vector<__nv_bfloat16> q_norm, k_norm, c_q_norm, c_k_norm, a_q_norm, a_k_norm, r_embed;
};

struct SynthBackbone {
  static constexpr bool k_is_pro = false;
  v3::Task task = v3::Task::editing;
  bool quantized = false;
  int hidden = 256;
  int heads = 4;
  int head_dim = 64;
  int layers = 2;
  int ffn = 512;
  int video_channels = 48;
  int text_dim = 128;
  int caption_length = 64;
  int dac_channels = 64;
  int speech_channels = 128;
  int ref_embs = 0;
  float rope_interp = 25.0f / 3.0f;

  LinearData patch_0, c_proj, a_0, t_lin1, t_lin2, final_mod, final_lin;
  std::vector<__nv_bfloat16> patch_1, a_1, y_emb;
  std::vector<SynthLayer> blocks;
  fs::path dir;

  void build_and_write(const fs::path& root, std::uint64_t seed) {
    dir = root;
    fs::create_directories(dir);
    test_gpu::Rng rng(seed);
    const bool avatar = (task == v3::Task::avatar);
    const double s_hid = 0.5 / std::sqrt(static_cast<double>(hidden));
    const double s_ffn = 0.5 / std::sqrt(static_cast<double>(ffn));

    patch_0 = make_linear(rng, hidden, video_channels, 0.25, true, false, 0);
    patch_1 = test_gpu::rand_bf16(rng, test_gpu::sz(hidden), 0.15, 1.0);
    y_emb = test_gpu::rand_bf16(rng, test_gpu::sz(caption_length, text_dim), 0.1);
    c_proj = make_linear(rng, hidden, text_dim, 0.2, true, false, 0);
    if (avatar) {
      a_0 = make_linear(rng, hidden, dac_channels + speech_channels, 0.2, true, false, 0);
      a_1 = test_gpu::rand_bf16(rng, test_gpu::sz(hidden), 0.15, 1.0);
    }
    t_lin1 = make_linear(rng, hidden, 256, 0.1, true, false, 0);
    t_lin2 = make_linear(rng, hidden, hidden, s_hid, true, false, 0);
    final_mod = make_linear(rng, hidden, hidden, s_hid * 0.5, true, false, 0);
    final_lin = make_linear(rng, video_channels, hidden, s_hid, true, false, 0);

    blocks.resize(test_gpu::sz(layers));
    for (int i = 0; i < layers; ++i) {
      SynthLayer& b = blocks[test_gpu::sz(i)];
      const bool is_last = (i == layers - 1);
      b.x_adamod = make_linear(rng, 4 * hidden, hidden, s_hid * 0.4, true, false, 0);
      b.c_adamod = make_linear(rng, 4 * hidden, hidden, s_hid * 0.4, true, false, 0);
      b.q_norm = test_gpu::rand_bf16(rng, test_gpu::sz(head_dim), 0.15, 1.0);
      b.k_norm = test_gpu::rand_bf16(rng, test_gpu::sz(head_dim), 0.15, 1.0);
      b.c_q_norm = test_gpu::rand_bf16(rng, test_gpu::sz(head_dim), 0.15, 1.0);
      b.c_k_norm = test_gpu::rand_bf16(rng, test_gpu::sz(head_dim), 0.15, 1.0);
      b.x_qkv = make_linear(rng, 3 * hidden, hidden, s_hid, false, quantized, 64);
      b.x_proj = make_linear(rng, hidden, hidden, s_hid, false, quantized, 64);
      b.c_qkv = make_linear(rng, 3 * hidden, hidden, s_hid, false, false, 0);
      if (!is_last) b.c_proj = make_linear(rng, hidden, hidden, s_hid, false, false, 0);
      b.x_fc1 = make_linear(rng, 2 * ffn, hidden, s_hid, false, quantized, 128);
      b.x_fc2 = make_linear(rng, hidden, ffn, s_ffn, false, quantized, 64);
      if (!is_last) {
        b.c_fc1 = make_linear(rng, 2 * ffn, hidden, s_hid, false, quantized, 128);
        b.c_fc2 = make_linear(rng, hidden, ffn, s_ffn, false, quantized, 64);
      }
      if (avatar) {
        b.a_adamod = make_linear(rng, 4 * hidden, hidden, s_hid * 0.4, true, false, 0);
        b.a_q_norm = test_gpu::rand_bf16(rng, test_gpu::sz(head_dim), 0.15, 1.0);
        b.a_k_norm = test_gpu::rand_bf16(rng, test_gpu::sz(head_dim), 0.15, 1.0);
        b.a_qkv = make_linear(rng, 3 * hidden, hidden, s_hid, false, quantized, 64);
        b.a_proj = make_linear(rng, hidden, hidden, s_hid, false, quantized, 64);
        b.a_fc1 = make_linear(rng, 2 * ffn, hidden, s_hid, false, quantized, 128);
        b.a_fc2 = make_linear(rng, hidden, ffn, s_ffn, false, quantized, 64);
        if (ref_embs > 0) b.r_embed = test_gpu::rand_bf16(rng, test_gpu::sz(ref_embs, head_dim), 0.1);
      }
    }

    test_synth::StBuilder st;
    add_linear(st, "patch_embed.0", patch_0);
    st.add_bf16("patch_embed.1.weight", {hidden}, patch_1);
    st.add_bf16("c_embed.y_embedding", {caption_length, text_dim}, y_emb);
    add_linear(st, "c_embed.y_proj", c_proj);
    if (avatar) {
      add_linear(st, "a_embed.0", a_0);
      st.add_bf16("a_embed.1.weight", {hidden}, a_1);
    }
    add_linear(st, "timestep_embed.linear1", t_lin1);
    add_linear(st, "timestep_embed.linear2", t_lin2);
    add_linear(st, "final_layer.adaln_modulation.1", final_mod);
    add_linear(st, "final_layer.linear", final_lin);

    for (int i = 0; i < layers; ++i) {
      const SynthLayer& b = blocks[test_gpu::sz(i)];
      const bool is_last = (i == layers - 1);
      const std::string p = "vidu_blocks." + std::to_string(i) + ".";
      add_linear(st, p + "x_adamod.modulate_proj", b.x_adamod);
      add_linear(st, p + "c_adamod.modulate_proj", b.c_adamod);
      st.add_bf16(p + "self_attention.q_layernorm.weight", {head_dim}, b.q_norm);
      st.add_bf16(p + "self_attention.k_layernorm.weight", {head_dim}, b.k_norm);
      st.add_bf16(p + "self_attention.c_q_layernorm.weight", {head_dim}, b.c_q_norm);
      st.add_bf16(p + "self_attention.c_k_layernorm.weight", {head_dim}, b.c_k_norm);
      add_linear(st, p + "self_attention.x_qkv", b.x_qkv);
      add_linear(st, p + "self_attention.x_proj", b.x_proj);
      add_linear(st, p + "self_attention.c_qkv", b.c_qkv);
      if (!is_last) add_linear(st, p + "self_attention.c_proj", b.c_proj);
      add_linear(st, p + "x_mlp.linear_fc1", b.x_fc1);
      add_linear(st, p + "x_mlp.linear_fc2", b.x_fc2);
      if (!is_last) {
        add_linear(st, p + "c_mlp.linear_fc1", b.c_fc1);
        add_linear(st, p + "c_mlp.linear_fc2", b.c_fc2);
      }
      if (avatar) {
        add_linear(st, p + "a_adamod.modulate_proj", b.a_adamod);
        st.add_bf16(p + "self_attention.a_q_layernorm.weight", {head_dim}, b.a_q_norm);
        st.add_bf16(p + "self_attention.a_k_layernorm.weight", {head_dim}, b.a_k_norm);
        add_linear(st, p + "self_attention.a_qkv", b.a_qkv);
        add_linear(st, p + "self_attention.a_proj", b.a_proj);
        add_linear(st, p + "a_mlp.linear_fc1", b.a_fc1);
        add_linear(st, p + "a_mlp.linear_fc2", b.a_fc2);
        if (ref_embs > 0) st.add_bf16(p + "self_attention.r_embed.weight", {ref_embs, head_dim}, b.r_embed);
      }
    }

    st.write(dir / "model.safetensors");
    nlohmann::json cfg_json = {
        {"hidden_size", hidden}, {"video_channels", video_channels}, {"num_attention_heads", heads},
        {"num_layers", layers}, {"ffn_hidden_size", ffn}, {"gemm_backend", quantized ? "int8" : "bf16"},
        {"task", avatar ? "avatar" : "editing"}, {"text_dim", text_dim}, {"caption_length", caption_length},
    };
    if (avatar) {
      cfg_json["dac_channels"] = dac_channels;
      cfg_json["speech_channels"] = speech_channels;
      cfg_json["rope_interpolate_factor"] = rope_interp;
      cfg_json["reference_embeddings"] = ref_embs;
    }
    check::write_text(dir / "config.json", cfg_json.dump(2));
  }

  std::vector<double> x_mlp_cpu(const SynthLayer& b, const std::vector<double>& x, int rows) const {
    return gated_mlp_cpu(b.x_fc1, b.x_fc2, x, rows);
  }
  std::vector<double> c_mlp_cpu(const SynthLayer& b, const std::vector<double>& x, int rows) const {
    return gated_mlp_cpu(b.c_fc1, b.c_fc2, x, rows);
  }
  std::vector<double> a_mlp_cpu(const SynthLayer& b, const std::vector<double>& x, int rows) const {
    return gated_mlp_cpu(b.a_fc1, b.a_fc2, x, rows);
  }
};

void test_editing_parity(bool quantized, int sink_frames, int max_frames, int total_chunks, std::uint64_t seed,
                         vidu_oracle::EditingMode mode = vidu_oracle::EditingMode::steps_only) {
  check::ScratchDir tmp(quantized ? "vidu_edit_w8a8" : "vidu_edit_bf16");
  SynthBackbone m;
  m.task = v3::Task::editing;
  m.quantized = quantized;
  m.build_and_write(tmp.dir, seed);

  auto stream = gpu::Stream::create();
  v3::DitLoadOptions opts{};
  opts.sink_frames = sink_frames;
  opts.kv_cache_frames = max_frames;
  opts.attn_backend = v3::AttnBackend::flash;
  opts.cuda_graph = true;

  v3::Dit dit;
  dit.load(tmp.dir, opts, stream);
  require(dit.loaded() && dit.resident_layers() == m.layers && dit.ring_slots() == 0,
          "editing synthetic model should load 100% resident");

  vidu_oracle::run_editing_parity(
      m, dit, stream,
      {.sink_frames = sink_frames, .max_frames = max_frames, .total_chunks = total_chunks,
       .tol = quantized ? 0.035 : 1.2e-2, .seed = seed, .cuda_graph = true, .mode = mode,
       .check_measure = !quantized, .tag = quantized ? "editing W8A8" : "editing BF16"});
  dit.free_vram(stream);
}

void test_avatar_parity(bool quantized, int head_dim, v3::AttnBackend backend, std::uint64_t seed) {
  check::ScratchDir tmp(quantized ? "vidu_avatar_w8a8" : "vidu_avatar_bf16");
  SynthBackbone m;
  m.task = v3::Task::avatar;
  m.quantized = quantized;
  m.head_dim = head_dim;
  m.heads = m.hidden / head_dim;
  m.ref_embs = 8;
  m.build_and_write(tmp.dir, seed);

  auto stream = gpu::Stream::create();
  v3::DitLoadOptions opts{};
  opts.sink_frames = 4;
  opts.kv_cache_frames = 7;
  opts.i0_renoise_t = 0.25f;
  opts.attn_backend = backend;
  opts.cuda_graph = true;

  v3::Dit dit;
  dit.load(tmp.dir, opts, stream);
  require(dit.loaded() && dit.sink_clean() && dit.i0_renoise_t() == 0.25f, "avatar options mismatch");

  const double tol = (backend == v3::AttnBackend::sage) ? 0.05 : (quantized ? 0.035 : 1.2e-2);
  vidu_oracle::run_avatar_parity(
      m, dit, stream,
      {.tol = tol, .seed = seed, .cuda_graph = true, .check_measure = !quantized,
       .tag = quantized ? "avatar W8A8" : "avatar BF16"});
  dit.free_vram(stream);
}

void test_portrait_landscape_graph_non_collision() {
  check::ScratchDir tmp("vidu_edit_orient_graph");
  SynthBackbone m;
  m.task = v3::Task::editing;
  m.quantized = false;
  m.build_and_write(tmp.dir, 606);

  auto stream = gpu::Stream::create();
  v3::DitLoadOptions opts{};
  opts.sink_frames = 1;
  opts.kv_cache_frames = 3;
  opts.attn_backend = v3::AttnBackend::flash;
  opts.cuda_graph = true;

  v3::Dit dit;
  dit.load(tmp.dir, opts, stream);

  test_gpu::Rng rng(666);
  const int n_tok = 24, cap_len = 8;
  const auto ref_h = test_gpu::rand_bf16(rng, test_gpu::sz(n_tok, m.video_channels), 0.35);
  const auto cap_h = test_gpu::rand_bf16(rng, test_gpu::sz(cap_len, m.text_dim), 0.35);
  const auto src_h = test_gpu::rand_bf16(rng, test_gpu::sz(n_tok, m.video_channels), 0.35);
  const auto tgt_h = test_gpu::rand_bf16(rng, test_gpu::sz(n_tok, m.video_channels), 0.35);
  test_gpu::DeviceBuf<__nv_bfloat16> ref_d(ref_h), cap_d(cap_h), src_d(src_h), tgt_d(tgt_h);
  test_gpu::DeviceBuf<__nv_bfloat16> vel_d(test_gpu::sz(n_tok, m.video_channels));

  const v3::kernels::Grid3D p_grids[1] = {{1, 6, 4}}, l_grids[1] = {{1, 4, 6}};
  Arena scratch;
  scratch.resize(std::max({dit.prefill_editing_scratch_bytes(p_grids, cap_len),
                           dit.step_editing_scratch_bytes(6, 4, n_tok, cap_len),
                           dit.prefill_editing_scratch_bytes(l_grids, cap_len),
                           dit.step_editing_scratch_bytes(4, 6, n_tok, cap_len)}));

  v3::KvCache kv;
  auto run_orient = [&](int h, int w) {
    kv.allocate(dit.make_kv_cache_spec(h, w, n_tok, cap_len), dit.device());
    const v3::RefLatentView rview[1] = {{ref_d.ptr, h, w}};
    {
      nn::Ctx ctx = nn::Ctx::over(scratch.at(0), scratch.capacity(), stream);
      dit.prefill_editing(ctx, rview, cap_d.ptr, cap_len, kv, stream);
    }
    CpuEditingState cpu_st = cpu_prefill_editing(m, {ref_h}, {{1, h, w}}, cap_h, cap_len, 1, 3, dit.timesteps());
    std::vector<double> ref_last;
    for (int f = 0; f < 5; ++f) {
      nn::Ctx ctx = nn::Ctx::over(scratch.at(0), scratch.capacity(), stream);
      dit.step_editing(ctx, tgt_d.ptr, src_d.ptr, 1, f, h, w, kv, vel_d.ptr, true, stream);
      ref_last = cpu_step_editing(m, cpu_st, tgt_h, &src_h, 1, f, h, w, true);
    }
    return std::pair{vel_d.download(stream), std::move(ref_last)};
  };

  const auto [got_p, ref_p] = run_orient(6, 4);
  const auto pp = test_gpu::compare_parity(got_p.data(), ref_p.data(), ref_p.size(), true);
  require(pp.rel_l2 < 1.2e-2, "portrait 6x4 graph parity failed: rel_l2=" + std::to_string(pp.rel_l2));

  const auto [got_l, ref_l] = run_orient(4, 6);
  const auto pl = test_gpu::compare_parity(got_l.data(), ref_l.data(), ref_l.size(), true);
  const auto cross = test_gpu::compare_parity(got_l.data(), ref_p.data(), ref_p.size(), true);
  require(pl.rel_l2 < 8e-3, "landscape 4x6 graph parity failed (RoPE graph collision?): rel_l2=" + std::to_string(pl.rel_l2));
  require(cross.rel_l2 > 1.2e-2 && cross.rel_l2 > pl.rel_l2 * 2.0, "portrait and landscape outputs unexpectedly similar");
  dit.free_vram(stream);
  kv.free_vram();
}

void test_real_editing_mini_smoke() {
  const fs::path ckpt = test_synth::find_optional_model("VIDU_EDITING_MINI_DIR", "vidu-s3/editing-mini/backbone/quantized");
  if (ckpt.empty() || !test_synth::all_index_shards_present(ckpt)) return;

  auto stream = gpu::Stream::create();
  v3::Dit dit;
  dit.load(ckpt, v3::DitLoadOptions{}, stream);
  require(dit.loaded() && dit.config().layers == 24 && dit.config().hidden == 4096, "real editing-mini config mismatch");
  std::printf("real editing-mini: resident=%d/%d ring_slots=%d vram_mb=%.1f\n", dit.resident_layers(),
              dit.config().layers, dit.ring_slots(), static_cast<double>(dit.vram_bytes()) / 1048576.0);

  const int h_lat = 4, w_lat = 4, n_tok = 16, cap_len = 8;
  test_gpu::Rng rng(12345);
  const auto ref_h = test_gpu::rand_bf16(rng, test_gpu::sz(n_tok, dit.config().video_channels), 0.25);
  const auto cap_h = test_gpu::rand_bf16(rng, test_gpu::sz(cap_len, dit.config().text_dim), 0.25);
  const auto src_h = test_gpu::rand_bf16(rng, test_gpu::sz(n_tok, dit.config().video_channels), 0.25);
  const auto tgt_h = test_gpu::rand_bf16(rng, test_gpu::sz(n_tok, dit.config().video_channels), 0.25);
  test_gpu::DeviceBuf<__nv_bfloat16> ref_d(ref_h), cap_d(cap_h), src_d(src_h), tgt_d(tgt_h);
  test_gpu::DeviceBuf<__nv_bfloat16> vel_d(test_gpu::sz(n_tok, dit.config().video_channels));

  const v3::RefLatentView rview[1] = {{ref_d.ptr, h_lat, w_lat}};
  const v3::kernels::Grid3D rgrid[1] = {{1, h_lat, w_lat}};
  v3::KvCache kv;
  kv.allocate(dit.make_kv_cache_spec(h_lat, w_lat, n_tok, cap_len), dit.device());
  Arena scratch;
  scratch.resize(std::max(dit.prefill_editing_scratch_bytes(rgrid, cap_len),
                          dit.step_editing_scratch_bytes(h_lat, w_lat, n_tok, cap_len)));
  {
    nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity(), stream);
    dit.prefill_editing(c, rview, cap_d.ptr, cap_len, kv, stream);
  }
  {
    nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity(), stream);
    dit.step_editing(c, tgt_d.ptr, src_d.ptr, 2, 0, h_lat, w_lat, kv, vel_d.ptr, false, stream);
  }
  const auto out = vel_d.download(stream);
  double l2 = 0.0;
  for (const __nv_bfloat16& v : out) {
    const double f = test_gpu::scalar_f64(v);
    require(std::isfinite(f), "real editing-mini produced non-finite velocity");
    l2 += f * f;
  }
  require(l2 > 1e-8, "real editing-mini produced all-zero velocity");
  dit.free_vram(stream);
  kv.free_vram();
}

void test_real_avatar_mini_smoke() {
  const fs::path ckpt = test_synth::find_optional_model("VIDU_AVATAR_MINI_DIR", "vidu-s3/avatar-mini/backbone/quantized");
  if (ckpt.empty() || !test_synth::all_index_shards_present(ckpt)) return;

  auto stream = gpu::Stream::create();
  v3::Dit dit;
  dit.load(ckpt, v3::DitLoadOptions{}, stream);
  const v3::BackboneConfig& cfg = dit.config();
  require(dit.loaded() && cfg.is_avatar() && cfg.layers == 24 && cfg.hidden == 4096 && cfg.head_dim == 128,
          "real avatar-mini config mismatch");
  std::printf("real avatar-mini: resident=%d/%d ring_slots=%d vram_mb=%.1f\n", dit.resident_layers(), cfg.layers,
              dit.ring_slots(), static_cast<double>(dit.vram_bytes()) / 1048576.0);

  const int h_lat = 4, w_lat = 4, ft = h_lat * w_lat, cap_len = 8;
  const int a_dim = cfg.dac_channels + cfg.speech_channels;
  test_gpu::Rng rng(54321);
  const auto ref_h = test_gpu::rand_bf16(rng, test_gpu::sz(ft, cfg.video_channels), 0.25);
  const auto cap_h = test_gpu::rand_bf16(rng, test_gpu::sz(cap_len, cfg.text_dim), 0.25);
  const auto head_h = test_gpu::rand_bf16(rng, test_gpu::sz(ft, cfg.video_channels), 0.25);
  const auto aud0_h = test_gpu::rand_bf16(rng, test_gpu::sz(v3::k_head_audio_tokens, a_dim), 0.25);
  const auto aud1_h = test_gpu::rand_bf16(rng, test_gpu::sz(v3::k_body_audio_tokens, a_dim), 0.25);
  const auto noise_h = test_gpu::rand_f32(rng, test_gpu::sz(3 * ft, cfg.video_channels), 0.25);

  test_gpu::DeviceBuf<__nv_bfloat16> ref_d(ref_h), cap_d(cap_h), head_d(head_h), aud0_d(aud0_h), aud1_d(aud1_h);
  test_gpu::DeviceBuf<float> vid_f32_d(noise_h);
  test_gpu::DeviceBuf<__nv_bfloat16> out_d(test_gpu::sz(3 * ft, cfg.video_channels));

  const v3::RefLatentView rview[1] = {{ref_d.ptr, h_lat, w_lat}};
  const v3::kernels::Grid3D rgrid[1] = {{1, h_lat, w_lat}};
  v3::KvCache kv;
  kv.allocate(dit.make_kv_cache_spec(h_lat, w_lat, ft, cap_len), dit.device());
  Arena scratch;
  scratch.resize(std::max(dit.prepare_avatar_scratch_bytes(rgrid, cap_len, v3::k_body_audio_tokens),
                          dit.step_avatar_scratch_bytes(3, h_lat, w_lat, ft, cap_len, v3::k_body_audio_tokens)));
  {
    nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity(), stream);
    dit.prefill_avatar(c, head_d.ptr, nullptr, rview, cap_d.ptr, cap_len, aud0_d.ptr, v3::k_head_audio_tokens, h_lat,
                       w_lat, kv, stream);
  }
  {
    nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity(), stream);
    dit.denoise_avatar_chunk(c, vid_f32_d.ptr, rview, cap_d.ptr, cap_len, aud1_d.ptr, v3::k_body_audio_tokens, 3, h_lat,
                             w_lat, kv, out_d.ptr, stream);
  }
  const auto out = out_d.download(stream);
  double l2 = 0.0;
  for (const __nv_bfloat16& v : out) {
    const double f = test_gpu::scalar_f64(v);
    require(std::isfinite(f), "real avatar-mini produced non-finite output");
    l2 += f * f;
  }
  require(l2 > 1e-8, "real avatar-mini produced all-zero output");
  dit.free_vram(stream);
  kv.free_vram();
}

}  // namespace

int main() {
  return test_gpu::run("vidu_dense_backbone", [] {
    test_gpu::VramScope vram;
    {
      v3::Dit empty;
      require(!empty.loaded(), "default-constructed Dit must report unloaded and destroy cleanly");
    }
    test_editing_parity(false, 1, 4, 7, 101);
    test_editing_parity(true, 1, 7, 9, 202);
    test_editing_parity(true, 1, 3, 5, 505, vidu_oracle::EditingMode::denoise_only);
    test_avatar_parity(false, 64, v3::AttnBackend::flash, 303);
    test_avatar_parity(true, 128, v3::AttnBackend::sage, 404);
    test_portrait_landscape_graph_non_collision();
    {
      check::ScratchDir tmp("vidu_edit_ring");
      SynthBackbone m;
      m.task = v3::Task::editing;
      m.quantized = true;
      m.build_and_write(tmp.dir, 777);
      vidu_oracle::run_ring_streaming_parity(m, tmp.dir, false);
    }
    test_real_editing_mini_smoke();
    test_real_avatar_mini_smoke();
    vram.check_clean("vidu_dense_backbone");
  });
}
