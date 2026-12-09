#pragma once

#include "check.h"
#include "l1/wan_vae_fixtures.h"
#include "synth_safetensors.h"
#include "test_gpu_utils.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace vidu_synth {

namespace fs = std::filesystem;

using wan_synth::write_wan_decoder;
using wan_synth::write_wan_encoder;

struct SynthDacSpec {
  int latent_dim = 64;
  int d_model = 4;
  int dec_ch = 32;
  std::vector<int> strides = {4, 5, 6, 8};
  std::vector<int> rates = {8, 6, 5, 4};
  bool norm_latents = false;
  float mean_val = 0.0f;
  float var_val = 1.0f;
};

inline void add_wn_conv(test_synth::StBuilder& st, test_gpu::Rng& rng, const std::string& pfx, int d0, int d1, int k,
                        int out_ch, bool parametrized, int norm_dim = 0) {
  auto v = test_gpu::rand_f32(rng, std::size_t(d0) * d1 * k, 0.1);
  const int g_len = norm_dim == 0 ? d0 : (norm_dim == 1 ? d1 : k);
  std::vector<float> g(static_cast<std::size_t>(g_len));
  for (float& x : g) x = float(0.2 + 0.3 * rng.uniform());
  const std::vector<std::int64_t> g_shape =
      norm_dim == 0 ? std::vector<std::int64_t>{d0, 1, 1} : std::vector<std::int64_t>{1, 1, k};
  if (parametrized) {
    st.add_f32(pfx + ".parametrizations.weight.original0", g_shape, g);
    st.add_f32(pfx + ".parametrizations.weight.original1", {d0, d1, k}, v);
  } else {
    st.add_f32(pfx + ".weight_g", g_shape, g);
    st.add_f32(pfx + ".weight_v", {d0, d1, k}, v);
  }
  st.add_f32(pfx + ".bias", {out_ch}, test_gpu::rand_f32(rng, std::size_t(out_ch), 0.02));
}

inline void write_synth_dac(const fs::path& dir, test_gpu::Rng& rng, const SynthDacSpec& spec = {}) {
  fs::create_directories(dir);
  int ratio = 1;
  for (int s : spec.strides) ratio *= s;
  nlohmann::json cfg = {
      {"sample_rate", 48000}, {"io_channels", 2}, {"latent_dim", spec.latent_dim}, {"downsampling_ratio", ratio},
      {"norm_latents", spec.norm_latents},
      {"encoder", {{"in_channels", 2}, {"d_model", spec.d_model}, {"latent_dim", 2 * spec.latent_dim}, {"strides", spec.strides}}},
      {"decoder", {{"out_channels", 2}, {"latent_dim", spec.latent_dim}, {"channels", spec.dec_ch}, {"rates", spec.rates}}},
  };
  if (spec.norm_latents) {
    cfg["latents_mean"] = std::vector<float>(std::size_t(spec.latent_dim), spec.mean_val);
    cfg["latents_var"] = std::vector<float>(std::size_t(spec.latent_dim), spec.var_val);
  }
  check::write_text(dir / "config.json", cfg.dump(2));

  test_synth::StBuilder st;
  auto add_unit = [&](const std::string& pfx, int ch) {
    st.add_f32(pfx + "0.alpha", {1, ch, 1}, std::vector<float>(std::size_t(ch), 1.f));
    add_wn_conv(st, rng, pfx + "1", ch, ch, 7, ch, false);
    st.add_f32(pfx + "2.alpha", {1, ch, 1}, std::vector<float>(std::size_t(ch), 1.f));
    add_wn_conv(st, rng, pfx + "3", ch, ch, 1, ch, false);
  };
  add_wn_conv(st, rng, "encoder.encoder.block.0", spec.d_model, 2, 7, spec.d_model, true);
  int ch = spec.d_model;
  for (std::size_t b = 0; b < spec.strides.size(); ++b) {
    const std::string bp = "encoder.encoder.block." + std::to_string(b + 1) + ".block.";
    for (int u = 0; u < 3; ++u) add_unit(bp + std::to_string(u) + ".block.", ch);
    st.add_f32(bp + "3.alpha", {1, ch, 1}, std::vector<float>(std::size_t(ch), 1.f));
    add_wn_conv(st, rng, bp + "4", 2 * ch, ch, 2 * spec.strides[b], 2 * ch, false);
    ch *= 2;
  }
  const int e_post = static_cast<int>(spec.strides.size()) + 1;
  st.add_f32("encoder.encoder.block." + std::to_string(e_post) + ".alpha", {1, ch, 1},
             std::vector<float>(std::size_t(ch), 1.f));
  add_wn_conv(st, rng, "encoder.encoder.block." + std::to_string(e_post + 1), ch, ch, 3, ch, false);
  st.add_f32("encoder.proj_out.weight", {2 * spec.latent_dim, ch, 1},
             test_gpu::rand_f32(rng, std::size_t(2 * spec.latent_dim) * ch, 0.08));
  st.add_f32("encoder.proj_out.bias", {2 * spec.latent_dim}, test_gpu::rand_f32(rng, std::size_t(2 * spec.latent_dim), 0.02));

  add_wn_conv(st, rng, "decoder.decoder.model.0", spec.dec_ch, spec.latent_dim, 7, spec.dec_ch, false);
  ch = spec.dec_ch;
  for (std::size_t b = 0; b < spec.rates.size(); ++b) {
    const int next_ch = ch / 2;
    const std::string bp = "decoder.decoder.model." + std::to_string(b + 1) + ".block.";
    st.add_f32(bp + "0.alpha", {1, ch, 1}, std::vector<float>(std::size_t(ch), 1.f));
    add_wn_conv(st, rng, bp + "1", ch, next_ch, 2 * spec.rates[b], next_ch, false);
    for (int u = 0; u < 3; ++u) add_unit(bp + std::to_string(u + 2) + ".block.", next_ch);
    ch = next_ch;
  }
  const int d_post = static_cast<int>(spec.rates.size()) + 1;
  st.add_f32("decoder.decoder.model." + std::to_string(d_post) + ".alpha", {1, ch, 1},
             std::vector<float>(std::size_t(ch), 1.f));
  add_wn_conv(st, rng, "decoder.decoder.model." + std::to_string(d_post + 1), 2, ch, 7, 2, false);
  st.write(dir / "model.safetensors");
}

inline void write_synth_wav2vec(const fs::path& dir, int hidden, test_gpu::Rng& rng) {
  fs::create_directories(dir);
  constexpr int inter = 128, c0 = 16, pos_k = 16, pos_g = 4;
  nlohmann::json cfg = {
      {"hidden_size", hidden}, {"num_hidden_layers", 1}, {"num_attention_heads", 1}, {"intermediate_size", inter},
      {"conv_dim", {c0, c0, c0, c0, c0, c0, c0}}, {"conv_kernel", {10, 3, 3, 3, 3, 2, 2}},
      {"conv_stride", {5, 2, 2, 2, 2, 2, 2}}, {"conv_bias", false}, {"feat_extract_norm", "group"},
      {"num_conv_pos_embeddings", pos_k}, {"num_conv_pos_embedding_groups", pos_g},
      {"layer_norm_eps", 1e-5}, {"do_stable_layer_norm", false},
  };
  check::write_text(dir / "config.json", cfg.dump(2));
  check::write_text(dir / "preprocessor_config.json", R"({"do_normalize":true,"sampling_rate":16000})");

  test_synth::StBuilder st;
  const std::array<int, 7> ks = {10, 3, 3, 3, 3, 2, 2};
  for (int i = 0; i < 7; ++i) {
    const int ci = (i == 0) ? 1 : c0;
    st.add_f32("feature_extractor.conv_layers." + std::to_string(i) + ".conv.weight",
               {c0, ci, ks[std::size_t(i)]}, test_gpu::rand_f32(rng, std::size_t(c0) * ci * ks[std::size_t(i)], 0.08));
  }
  auto add_ln = [&](const std::string& p, int dim) {
    st.add_f32(p + ".weight", {dim}, test_gpu::rand_f32(rng, std::size_t(dim), 0.05, 1.0));
    st.add_f32(p + ".bias", {dim}, test_gpu::rand_f32(rng, std::size_t(dim), 0.01));
  };
  add_ln("feature_extractor.conv_layers.0.layer_norm", c0);
  add_ln("feature_projection.layer_norm", c0);
  st.add_f32("feature_projection.projection.weight", {hidden, c0}, test_gpu::rand_f32(rng, std::size_t(hidden) * c0, 0.08));
  st.add_f32("feature_projection.projection.bias", {hidden}, test_gpu::rand_f32(rng, std::size_t(hidden), 0.01));
  add_wn_conv(st, rng, "encoder.pos_conv_embed.conv", hidden, hidden / pos_g, pos_k, hidden, false, 2);
  add_ln("encoder.layer_norm", hidden);

  const std::string lp = "encoder.layers.0.";
  for (const char* name : {"q_proj", "k_proj", "v_proj", "out_proj"}) {
    st.add_f32(lp + "attention." + name + ".weight", {hidden, hidden}, test_gpu::rand_f32(rng, std::size_t(hidden) * hidden, 0.05));
    st.add_f32(lp + "attention." + name + ".bias", {hidden}, test_gpu::rand_f32(rng, std::size_t(hidden), 0.01));
  }
  add_ln(lp + "layer_norm", hidden);
  st.add_f32(lp + "feed_forward.intermediate_dense.weight", {inter, hidden}, test_gpu::rand_f32(rng, std::size_t(inter) * hidden, 0.05));
  st.add_f32(lp + "feed_forward.intermediate_dense.bias", {inter}, test_gpu::rand_f32(rng, std::size_t(inter), 0.01));
  st.add_f32(lp + "feed_forward.output_dense.weight", {hidden, inter}, test_gpu::rand_f32(rng, std::size_t(hidden) * inter, 0.05));
  st.add_f32(lp + "feed_forward.output_dense.bias", {hidden}, test_gpu::rand_f32(rng, std::size_t(hidden), 0.01));
  add_ln(lp + "final_layer_norm", hidden);
  st.write(dir / "model.safetensors");
}

inline void write_synth_t5gemma(const fs::path& dir, int text_dim, int ffn, test_gpu::Rng& rng) {
  fs::create_directories(dir);
  constexpr int vocab = 64, q_heads = 2, kv_heads = 1, hd = 256, qd = q_heads * hd, kvd = kv_heads * hd;
  test_synth::StBuilder st;
  const std::string pre = "model.encoder.";
  st.add_bf16(pre + "embed_tokens.weight", {vocab, text_dim}, test_gpu::rand_bf16(rng, std::size_t(vocab) * text_dim, 0.05));
  st.add_bf16(pre + "norm.weight", {text_dim}, test_gpu::rand_bf16(rng, std::size_t(text_dim), 0.05));
  for (int l = 0; l < 2; ++l) {
    const std::string p = pre + "layers." + std::to_string(l) + ".";
    for (const char* ln : {"pre_self_attn_layernorm", "post_self_attn_layernorm", "pre_feedforward_layernorm",
                           "post_feedforward_layernorm"}) {
      st.add_bf16(p + ln + ".weight", {text_dim}, test_gpu::rand_bf16(rng, std::size_t(text_dim), 0.05));
    }
    st.add_bf16(p + "self_attn.q_proj.weight", {qd, text_dim}, test_gpu::rand_bf16(rng, std::size_t(qd) * text_dim, 0.03));
    st.add_bf16(p + "self_attn.k_proj.weight", {kvd, text_dim}, test_gpu::rand_bf16(rng, std::size_t(kvd) * text_dim, 0.03));
    st.add_bf16(p + "self_attn.v_proj.weight", {kvd, text_dim}, test_gpu::rand_bf16(rng, std::size_t(kvd) * text_dim, 0.03));
    st.add_bf16(p + "self_attn.o_proj.weight", {text_dim, qd}, test_gpu::rand_bf16(rng, std::size_t(text_dim) * qd, 0.03));
    st.add_bf16(p + "mlp.gate_proj.weight", {ffn, text_dim}, test_gpu::rand_bf16(rng, std::size_t(ffn) * text_dim, 0.03));
    st.add_bf16(p + "mlp.up_proj.weight", {ffn, text_dim}, test_gpu::rand_bf16(rng, std::size_t(ffn) * text_dim, 0.03));
    st.add_bf16(p + "mlp.down_proj.weight", {text_dim, ffn}, test_gpu::rand_bf16(rng, std::size_t(text_dim) * ffn, 0.03));
  }
  const std::pair<std::string, std::string> dec_extra[1] = {
      {"model.decoder.layers.0.self_attn.q_proj.weight", "model-00002-of-00002.safetensors"}};
  st.write_sharded(dir, "model-00001-of-00002.safetensors", dec_extra);

  nlohmann::json enc = {
      {"hidden_size", text_dim}, {"intermediate_size", ffn}, {"num_hidden_layers", 2},
      {"num_attention_heads", q_heads}, {"num_key_value_heads", kv_heads}, {"head_dim", hd},
      {"vocab_size", vocab}, {"sliding_window", 4096}, {"rms_norm_eps", 1e-6}, {"rope_theta", 10000.0},
      {"attn_logit_softcapping", 50.0}, {"query_pre_attn_scalar", 256.0},
      {"layer_types", nlohmann::json::array({"sliding_attention", "full_attention"})},
  };
  check::write_text(dir / "config.json", nlohmann::json{{"model_type", "t5gemma"}, {"encoder", enc}}.dump(2));

  const std::pair<std::string, int> v_hi[1] = {{"hi", 40}};
  const std::pair<std::string, int> v_yo[1] = {{"yo", 40}};
  check::write_text(dir / "tokenizer.json", test_synth::make_gemma_tokenizer_json(false, true, v_hi).dump(2));
  check::write_text(dir / "tokenizer_alt.json", test_synth::make_gemma_tokenizer_json(false, true, v_yo).dump(2));
  check::write_text(dir / "tokenizer_config.json", R"({"add_bos_token":true,"bos_token":"<bos>","eos_token":"<eos>"})");
}

struct SynthViduSpec {
  int hidden = 256;
  int heads = 2;
  int head_dim = 128;
  int ffn = 256;
  int layers = 2;
  int vid_ch = 48;
  int dac_ch = 64;
  int speech_ch = 64;
  int text_dim = 256;
};

inline void add_bf16_lin(test_synth::StBuilder& st, test_gpu::Rng& rng, const std::string& pfx, int r, int c,
                         bool bias) {
  st.add_bf16(pfx + ".weight", {r, c}, test_gpu::rand_bf16(rng, std::size_t(r) * c, 0.04));
  if (bias) st.add_bf16(pfx + ".bias", {r}, test_gpu::rand_bf16(rng, std::size_t(r), 0.01));
}

inline void write_synth_vidu_backbone(const fs::path& dir, bool avatar, test_gpu::Rng& rng,
                                      const SynthViduSpec& s = {}) {
  fs::create_directories(dir);
  test_synth::StBuilder st;
  add_bf16_lin(st, rng, "patch_embed.0", s.hidden, s.vid_ch, true);
  st.add_bf16("patch_embed.1.weight", {s.hidden}, test_gpu::rand_bf16(rng, std::size_t(s.hidden), 0.05, 1.0));
  st.add_bf16("c_embed.y_embedding", {64, s.text_dim}, test_gpu::rand_bf16(rng, std::size_t(64) * s.text_dim, 0.05));
  add_bf16_lin(st, rng, "c_embed.y_proj", s.hidden, s.text_dim, true);
  if (avatar) {
    add_bf16_lin(st, rng, "a_embed.0", s.hidden, s.dac_ch + s.speech_ch, true);
    st.add_bf16("a_embed.1.weight", {s.hidden}, test_gpu::rand_bf16(rng, std::size_t(s.hidden), 0.05, 1.0));
  }
  add_bf16_lin(st, rng, "timestep_embed.linear1", s.hidden, 256, true);
  add_bf16_lin(st, rng, "timestep_embed.linear2", s.hidden, s.hidden, true);
  add_bf16_lin(st, rng, "final_layer.adaln_modulation.1", s.hidden, s.hidden, true);
  add_bf16_lin(st, rng, "final_layer.linear", s.vid_ch, s.hidden, true);

  for (int i = 0; i < s.layers; ++i) {
    const std::string bp = "vidu_blocks." + std::to_string(i) + ".";
    const bool is_last = (i == s.layers - 1);
    add_bf16_lin(st, rng, bp + "x_adamod.modulate_proj", 4 * s.hidden, s.hidden, true);
    add_bf16_lin(st, rng, bp + "c_adamod.modulate_proj", 4 * s.hidden, s.hidden, true);
    for (const char* qk : {"q_layernorm", "k_layernorm", "c_q_layernorm", "c_k_layernorm"}) {
      st.add_bf16(bp + "self_attention." + qk + ".weight", {s.head_dim},
                  test_gpu::rand_bf16(rng, std::size_t(s.head_dim), 0.05, 1.0));
    }
    add_bf16_lin(st, rng, bp + "self_attention.x_qkv", 3 * s.hidden, s.hidden, false);
    add_bf16_lin(st, rng, bp + "self_attention.x_proj", s.hidden, s.hidden, false);
    add_bf16_lin(st, rng, bp + "self_attention.c_qkv", 3 * s.hidden, s.hidden, false);
    if (!is_last) add_bf16_lin(st, rng, bp + "self_attention.c_proj", s.hidden, s.hidden, false);
    add_bf16_lin(st, rng, bp + "x_mlp.linear_fc1", 2 * s.ffn, s.hidden, false);
    add_bf16_lin(st, rng, bp + "x_mlp.linear_fc2", s.hidden, s.ffn, false);
    if (!is_last) {
      add_bf16_lin(st, rng, bp + "c_mlp.linear_fc1", 2 * s.ffn, s.hidden, false);
      add_bf16_lin(st, rng, bp + "c_mlp.linear_fc2", s.hidden, s.ffn, false);
    }
    if (avatar) {
      add_bf16_lin(st, rng, bp + "a_adamod.modulate_proj", 4 * s.hidden, s.hidden, true);
      st.add_bf16(bp + "self_attention.a_q_layernorm.weight", {s.head_dim},
                  test_gpu::rand_bf16(rng, std::size_t(s.head_dim), 0.05, 1.0));
      st.add_bf16(bp + "self_attention.a_k_layernorm.weight", {s.head_dim},
                  test_gpu::rand_bf16(rng, std::size_t(s.head_dim), 0.05, 1.0));
      add_bf16_lin(st, rng, bp + "self_attention.a_qkv", 3 * s.hidden, s.hidden, false);
      add_bf16_lin(st, rng, bp + "self_attention.a_proj", s.hidden, s.hidden, false);
      add_bf16_lin(st, rng, bp + "a_mlp.linear_fc1", 2 * s.ffn, s.hidden, false);
      add_bf16_lin(st, rng, bp + "a_mlp.linear_fc2", s.hidden, s.ffn, false);
      st.add_bf16(bp + "self_attention.r_embed.weight", {4, s.head_dim},
                  test_gpu::rand_bf16(rng, std::size_t(4) * s.head_dim, 0.05));
    }
  }
  st.write(dir / "model.safetensors");
  nlohmann::json cfg = {
      {"hidden_size", s.hidden}, {"video_channels", s.vid_ch}, {"num_attention_heads", s.heads},
      {"num_layers", s.layers}, {"ffn_hidden_size", s.ffn}, {"gemm_backend", "bf16"},
      {"task", avatar ? "avatar" : "editing"}, {"text_dim", s.text_dim}, {"caption_length", 64},
  };
  if (avatar) {
    cfg["dac_channels"] = s.dac_ch;
    cfg["speech_channels"] = s.speech_ch;
    cfg["rope_interpolate_factor"] = 25.0 / 3.0;
    cfg["reference_embeddings"] = 4;
  }
  check::write_text(dir / "config.json", cfg.dump(2));
}

inline void write_synth_vidu_refiner(const fs::path& dir, bool avatar, test_gpu::Rng& rng,
                                     const SynthViduSpec& s = {}) {
  fs::create_directories(dir);
  constexpr int c_up = 32;
  test_synth::StBuilder st;
  auto add_c3 = [&](const std::string& p, int co, int ci) {
    st.add_f32(p + ".weight", {co, ci, 3, 3, 3}, test_gpu::rand_f32(rng, std::size_t(co) * ci * 27, 0.04));
    st.add_f32(p + ".bias", {co}, test_gpu::rand_f32(rng, std::size_t(co), 0.01));
  };
  auto add_gn = [&](const std::string& p, int c) {
    st.add_f32(p + ".weight", {c}, test_gpu::rand_f32(rng, std::size_t(c), 0.05, 1.0));
    st.add_f32(p + ".bias", {c}, test_gpu::rand_f32(rng, std::size_t(c), 0.01));
  };
  auto add_up_blk = [&](const std::string& p) {
    add_c3(p + ".conv1", c_up, c_up);
    add_gn(p + ".norm1", c_up);
    add_c3(p + ".conv2", c_up, c_up);
    add_gn(p + ".norm2", c_up);
  };
  add_c3("upscaler.initial_conv", c_up, s.vid_ch);
  add_gn("upscaler.initial_norm", c_up);
  add_up_blk("upscaler.res_blocks.0");
  st.add_f32("upscaler.upsampler.conv.weight", {4 * c_up, c_up, 3, 3},
             test_gpu::rand_f32(rng, std::size_t(4 * c_up) * c_up * 9, 0.04));
  st.add_f32("upscaler.upsampler.conv.bias", {4 * c_up}, test_gpu::rand_f32(rng, 4 * c_up, 0.01));
  add_up_blk("upscaler.post_upsample_res_blocks.0");
  add_c3("upscaler.final_conv", s.vid_ch, c_up);

  add_bf16_lin(st, rng, "patch_embed.0", s.hidden, s.vid_ch, true);
  st.add_bf16("patch_embed.1.weight", {s.hidden}, test_gpu::rand_bf16(rng, std::size_t(s.hidden), 0.05, 1.0));
  if (avatar) {
    add_bf16_lin(st, rng, "a_embed.0", s.hidden, s.dac_ch, true);
    st.add_bf16("a_embed.1.weight", {s.hidden}, test_gpu::rand_bf16(rng, std::size_t(s.hidden), 0.05, 1.0));
  }
  add_bf16_lin(st, rng, "timestep_embed.linear1", s.hidden, 256, true);
  add_bf16_lin(st, rng, "timestep_embed.linear2", s.hidden, s.hidden, true);
  add_bf16_lin(st, rng, "final_layer.adaln_modulation.1", s.hidden, s.hidden, true);
  add_bf16_lin(st, rng, "final_layer.linear", s.vid_ch, s.hidden, true);

  for (int i = 0; i < s.layers; ++i) {
    const std::string bp = "vidu_blocks." + std::to_string(i) + ".";
    add_bf16_lin(st, rng, bp + "x_adamod.modulate_proj", 4 * s.hidden, s.hidden, true);
    st.add_bf16(bp + "self_attention.q_layernorm.weight", {s.head_dim},
                test_gpu::rand_bf16(rng, std::size_t(s.head_dim), 0.05, 1.0));
    st.add_bf16(bp + "self_attention.k_layernorm.weight", {s.head_dim},
                test_gpu::rand_bf16(rng, std::size_t(s.head_dim), 0.05, 1.0));
    add_bf16_lin(st, rng, bp + "self_attention.x_qkv", 3 * s.hidden, s.hidden, false);
    add_bf16_lin(st, rng, bp + "self_attention.x_proj", s.hidden, s.hidden, false);
    add_bf16_lin(st, rng, bp + "x_mlp.linear_fc1", 2 * s.ffn, s.hidden, false);
    add_bf16_lin(st, rng, bp + "x_mlp.linear_fc2", s.hidden, s.ffn, false);
    if (avatar) {
      add_bf16_lin(st, rng, bp + "a_adamod.modulate_proj", 4 * s.hidden, s.hidden, true);
      st.add_bf16(bp + "self_attention.a_q_layernorm.weight", {s.head_dim},
                  test_gpu::rand_bf16(rng, std::size_t(s.head_dim), 0.05, 1.0));
      st.add_bf16(bp + "self_attention.a_k_layernorm.weight", {s.head_dim},
                  test_gpu::rand_bf16(rng, std::size_t(s.head_dim), 0.05, 1.0));
      add_bf16_lin(st, rng, bp + "self_attention.a_qkv", 3 * s.hidden, s.hidden, false);
      add_bf16_lin(st, rng, bp + "self_attention.a_proj", s.hidden, s.hidden, false);
      add_bf16_lin(st, rng, bp + "a_mlp.linear_fc1", 2 * s.ffn, s.hidden, false);
      add_bf16_lin(st, rng, bp + "a_mlp.linear_fc2", s.hidden, s.ffn, false);
    }
  }
  st.write(dir / "model.safetensors");
  nlohmann::json cfg = {
      {"hidden_size", s.hidden}, {"video_channels", s.vid_ch}, {"num_attention_heads", s.heads},
      {"num_layers", s.layers}, {"ffn_hidden_size", s.ffn}, {"gemm_backend", "bf16"},
      {"task", avatar ? "avatar" : "editing"}, {"upscaler_channels", c_up}, {"upscaler_blocks", 1},
  };
  if (avatar) {
    cfg["dac_channels"] = s.dac_ch;
    cfg["rope_interpolate_factor"] = 25.0 / 3.0;
  }
  check::write_text(dir / "config.json", cfg.dump(2));
}

}  // namespace vidu_synth
