#include "check.h"
#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/os.h"
#include "core/ring.h"
#include "core/safetensors.h"
#include "models/common/tokenizer.h"
#include "models/common/vram.h"
#include "models/t5gemma/t5gemma.h"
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
#include <utility>
#include <vector>

namespace {

using namespace h3;
namespace t5 = h3::t5gemma;
namespace fs = std::filesystem;
using check::require;

std::vector<__nv_bfloat16> rand_bf16_vec(test_gpu::Rng& rng, std::size_t n, double scale) {
  return test_gpu::to_bf16(test_gpu::rand_uniform_f32(rng, n, scale));
}

double gelu_tanh_f64(double x) noexcept {
  constexpr double k_sqrt_2_over_pi = 0.7978845608028654;
  return 0.5 * x * (1.0 + std::tanh(k_sqrt_2_over_pi * (x + 0.044715 * x * x * x)));
}

void gemma_rmsnorm_cpu(const double* x, const __nv_bfloat16* w, int rows, int hidden, double eps,
                       std::vector<double>& out) {
  out.resize(std::size_t(rows) * static_cast<std::size_t>(hidden));
  for (int r = 0; r < rows; ++r) {
    double ss = 0.0;
    for (int c = 0; c < hidden; ++c) {
      const double v = x[std::size_t(r) * hidden + c];
      ss += v * v;
    }
    const double inv = 1.0 / std::sqrt(ss / static_cast<double>(hidden) + eps);
    for (int c = 0; c < hidden; ++c) {
      out[std::size_t(r) * hidden + c] = x[std::size_t(r) * hidden + c] * inv * (1.0 + test_gpu::scalar_f64(w[c]));
    }
  }
}

void apply_neox_rope_cpu(double* vec, int pos, int head_dim, double theta) {
  const int half = head_dim / 2;
  for (int pair = 0; pair < half; ++pair) {
    const double inv_freq = std::pow(theta, -2.0 * static_cast<double>(pair) / static_cast<double>(head_dim));
    const double angle = static_cast<double>(pos) * inv_freq;
    const double c = std::cos(angle);
    const double s = std::sin(angle);
    const double x0 = vec[pair];
    const double x1 = vec[pair + half];
    vec[pair] = x0 * c - x1 * s;
    vec[pair + half] = x0 * s + x1 * c;
  }
}

struct SynthLayer {
  std::vector<__nv_bfloat16> pre_attn, post_attn, pre_ffn, post_ffn;
  std::vector<__nv_bfloat16> wq, wk, wv, wo, wg, wu, wd;
};

struct SynthFixture {
  t5::Config cfg{};
  std::vector<__nv_bfloat16> embed;
  std::vector<__nv_bfloat16> final_norm;
  std::vector<SynthLayer> layers;
  fs::path dir;

  void write_to(const fs::path& root, int num_layers, std::uint64_t seed) {
    dir = root;
    cfg = {.hidden = 512,
           .layers = num_layers,
           .q_heads = 4,
           .kv_heads = 2,
           .head_dim = 256,
           .ffn = 1024,
           .vocab = 64,
           .sliding_window = 4,
           .rms_eps = 1e-6f,
           .rope_theta = 10000.0f,
           .attn_softcap = 50.0f,
           .query_pre_attn_scalar = 256.0f,
           .sliding_layer_mask = 0};
    for (int i = 0; i < num_layers; ++i) {
      if ((i & 1) == 0) cfg.sliding_layer_mask |= (1ULL << i);
    }

    test_gpu::Rng rng{seed};
    const int h = cfg.hidden, qd = cfg.q_dim(), kvd = cfg.kv_dim(), ffn = cfg.ffn;
    const double sw = 0.03;
    embed = rand_bf16_vec(rng, std::size_t(cfg.vocab) * h, 0.25);
    final_norm = rand_bf16_vec(rng, std::size_t(h), 0.25);
    layers.resize(static_cast<std::size_t>(num_layers));

    test_synth::StBuilder st;
    const std::string pre(t5::k_encoder_prefix);
    st.add_bf16(pre + "embed_tokens.weight", {cfg.vocab, h}, embed);
    st.add_bf16(pre + "norm.weight", {h}, final_norm);
    for (int l = 0; l < num_layers; ++l) {
      auto& w = layers[static_cast<std::size_t>(l)];
      const std::string p = pre + "layers." + std::to_string(l) + ".";
      w.pre_attn = rand_bf16_vec(rng, std::size_t(h), 0.25);
      w.post_attn = rand_bf16_vec(rng, std::size_t(h), 0.25);
      w.pre_ffn = rand_bf16_vec(rng, std::size_t(h), 0.25);
      w.post_ffn = rand_bf16_vec(rng, std::size_t(h), 0.25);
      w.wq = rand_bf16_vec(rng, std::size_t(qd) * h, sw);
      w.wk = rand_bf16_vec(rng, std::size_t(kvd) * h, sw);
      w.wv = rand_bf16_vec(rng, std::size_t(kvd) * h, sw);
      w.wo = rand_bf16_vec(rng, std::size_t(h) * qd, sw);
      w.wg = rand_bf16_vec(rng, std::size_t(ffn) * h, sw);
      w.wu = rand_bf16_vec(rng, std::size_t(ffn) * h, sw);
      w.wd = rand_bf16_vec(rng, std::size_t(h) * ffn, sw);
      st.add_bf16(p + "pre_self_attn_layernorm.weight", {h}, w.pre_attn);
      st.add_bf16(p + "post_self_attn_layernorm.weight", {h}, w.post_attn);
      st.add_bf16(p + "pre_feedforward_layernorm.weight", {h}, w.pre_ffn);
      st.add_bf16(p + "post_feedforward_layernorm.weight", {h}, w.post_ffn);
      st.add_bf16(p + "self_attn.q_proj.weight", {qd, h}, w.wq);
      st.add_bf16(p + "self_attn.k_proj.weight", {kvd, h}, w.wk);
      st.add_bf16(p + "self_attn.v_proj.weight", {kvd, h}, w.wv);
      st.add_bf16(p + "self_attn.o_proj.weight", {h, qd}, w.wo);
      st.add_bf16(p + "mlp.gate_proj.weight", {ffn, h}, w.wg);
      st.add_bf16(p + "mlp.up_proj.weight", {ffn, h}, w.wu);
      st.add_bf16(p + "mlp.down_proj.weight", {h, ffn}, w.wd);
    }
    const std::pair<std::string, std::string> dec_extra[1] = {
        {"model.decoder.layers.0.self_attn.q_proj.weight", "model-00002-of-00002.safetensors"}};
    st.write_sharded(dir, "model-00001-of-00002.safetensors", dec_extra);

    nlohmann::json layer_types = nlohmann::json::array();
    for (int l = 0; l < num_layers; ++l)
      layer_types.push_back(cfg.is_sliding(l) ? "sliding_attention" : "full_attention");
    nlohmann::json enc_cfg = {
        {"hidden_size", cfg.hidden},
        {"intermediate_size", cfg.ffn},
        {"num_hidden_layers", cfg.layers},
        {"num_attention_heads", cfg.q_heads},
        {"num_key_value_heads", cfg.kv_heads},
        {"head_dim", cfg.head_dim},
        {"vocab_size", cfg.vocab},
        {"sliding_window", cfg.sliding_window},
        {"rms_norm_eps", cfg.rms_eps},
        {"rope_theta", cfg.rope_theta},
        {"attn_logit_softcapping", cfg.attn_softcap},
        {"query_pre_attn_scalar", cfg.query_pre_attn_scalar},
        {"layer_types", layer_types},
    };
    check::write_text(dir / "config.json", nlohmann::json{{"model_type", "t5gemma"}, {"encoder", enc_cfg}}.dump(2));

    const std::vector<std::pair<std::string, int>> extra_vocab = {
        {"he", 40}, {"hel", 41}, {"hell", 42}, {"hello", 43},
        {"\xE2\x96\x81w", 44}, {"\xE2\x96\x81wo", 45}, {"\xE2\x96\x81wor", 46},
        {"\xE2\x96\x81worl", 47}, {"\xE2\x96\x81world", 48},
    };
    const std::vector<std::pair<std::string, std::string>> extra_merges = {
        {"h", "e"}, {"he", "l"}, {"hel", "l"}, {"hell", "o"},
        {"\xE2\x96\x81", "w"}, {"\xE2\x96\x81w", "o"}, {"\xE2\x96\x81wo", "r"},
        {"\xE2\x96\x81wor", "l"}, {"\xE2\x96\x81worl", "d"},
    };
    check::write_text(dir / "tokenizer.json",
                      test_synth::make_gemma_tokenizer_json(true, false, extra_vocab, extra_merges).dump(2));
  }

  std::vector<double> cpu_forward(std::span<const std::int32_t> ids) const {
    const int rows = static_cast<int>(ids.size());
    const int hid = cfg.hidden, qd = cfg.q_dim(), kvd = cfg.kv_dim(), hd = cfg.head_dim;
    const int gqa = cfg.q_heads / cfg.kv_heads;
    const double emb_scale = test_gpu::scalar_f64(cfg.embed_scale_bf16());
    const double attn_scale = 1.0 / std::sqrt(static_cast<double>(cfg.query_pre_attn_scalar));
    const double softcap = static_cast<double>(cfg.attn_softcap);

    std::vector<double> h(std::size_t(rows) * hid);
    for (int r = 0; r < rows; ++r) {
      for (int c = 0; c < hid; ++c) {
        const float scaled = __bfloat162float(embed[std::size_t(ids[r]) * hid + c]) * static_cast<float>(emb_scale);
        h[std::size_t(r) * hid + c] = test_gpu::scalar_f64(__float2bfloat16_rn(scaled));
      }
    }

    std::vector<double> normed, attn, post, act;
    for (int l = 0; l < cfg.layers; ++l) {
      const SynthLayer& w = layers[static_cast<std::size_t>(l)];
      const int win = cfg.window_for(l);

      gemma_rmsnorm_cpu(h.data(), w.pre_attn.data(), rows, hid, cfg.rms_eps, normed);
      std::vector<double> q = test_gpu::gemm_ref_f64(normed.data(), w.wq.data(), rows, qd, hid);
      std::vector<double> k = test_gpu::gemm_ref_f64(normed.data(), w.wk.data(), rows, kvd, hid);
      const std::vector<double> v = test_gpu::gemm_ref_f64(normed.data(), w.wv.data(), rows, kvd, hid);

      for (int r = 0; r < rows; ++r) {
        for (int qh = 0; qh < cfg.q_heads; ++qh)
          apply_neox_rope_cpu(&q[std::size_t(r) * qd + qh * hd], r, hd, cfg.rope_theta);
        for (int kh = 0; kh < cfg.kv_heads; ++kh)
          apply_neox_rope_cpu(&k[std::size_t(r) * kvd + kh * hd], r, hd, cfg.rope_theta);
      }

      attn.assign(std::size_t(rows) * qd, 0.0);
      for (int r = 0; r < rows; ++r) {
        for (int qh = 0; qh < cfg.q_heads; ++qh) {
          const int kh = qh / gqa;
          std::vector<double> logits(static_cast<std::size_t>(rows), -1e30);
          double mx = -1e30;
          for (int kk = 0; kk < rows; ++kk) {
            if (win > 0 && std::abs(kk - r) > win) continue;
            double s = 0.0;
            for (int d = 0; d < hd; ++d)
              s += q[std::size_t(r) * qd + qh * hd + d] * k[std::size_t(kk) * kvd + kh * hd + d];
            s *= attn_scale;
            if (softcap > 0.0) s = softcap * std::tanh(s / softcap);
            logits[static_cast<std::size_t>(kk)] = s;
            mx = std::max(mx, s);
          }
          double denom = 0.0;
          for (int kk = 0; kk < rows; ++kk) {
            if (win > 0 && std::abs(kk - r) > win) {
              logits[static_cast<std::size_t>(kk)] = 0.0;
              continue;
            }
            logits[static_cast<std::size_t>(kk)] = std::exp(logits[static_cast<std::size_t>(kk)] - mx);
            denom += logits[static_cast<std::size_t>(kk)];
          }
          for (int kk = 0; kk < rows; ++kk) {
            const double p = logits[static_cast<std::size_t>(kk)] / denom;
            for (int d = 0; d < hd; ++d)
              attn[std::size_t(r) * qd + qh * hd + d] += p * v[std::size_t(kk) * kvd + kh * hd + d];
          }
        }
      }

      const std::vector<double> attn_proj = test_gpu::gemm_ref_f64(attn.data(), w.wo.data(), rows, hid, qd);
      gemma_rmsnorm_cpu(attn_proj.data(), w.post_attn.data(), rows, hid, cfg.rms_eps, post);
      for (std::size_t i = 0; i < h.size(); ++i) h[i] += post[i];

      gemma_rmsnorm_cpu(h.data(), w.pre_ffn.data(), rows, hid, cfg.rms_eps, normed);
      const std::vector<double> gate = test_gpu::gemm_ref_f64(normed.data(), w.wg.data(), rows, cfg.ffn, hid);
      const std::vector<double> up = test_gpu::gemm_ref_f64(normed.data(), w.wu.data(), rows, cfg.ffn, hid);
      act.resize(gate.size());
      for (std::size_t i = 0; i < gate.size(); ++i) act[i] = gelu_tanh_f64(gate[i]) * up[i];
      const std::vector<double> ffn_proj = test_gpu::gemm_ref_f64(act.data(), w.wd.data(), rows, hid, cfg.ffn);
      gemma_rmsnorm_cpu(ffn_proj.data(), w.post_ffn.data(), rows, hid, cfg.rms_eps, post);
      for (std::size_t i = 0; i < h.size(); ++i) h[i] += post[i];
    }

    std::vector<double> out;
    gemma_rmsnorm_cpu(h.data(), final_norm.data(), rows, hid, cfg.rms_eps, out);
    return out;
  }
};

std::vector<__nv_bfloat16> run_encode_ids(t5::Encoder& enc, std::span<const std::int32_t> ids, cudaStream_t stream) {
  nn::Ctx meas = nn::Ctx::measure();
  enc.encode(meas, ids, nullptr, nullptr);
  const std::size_t work_bytes = meas.total_bytes();
  require(work_bytes == enc.scratch_bytes(static_cast<int>(ids.size())),
          "Ctx::measure() disagrees with scratch_bytes()");

  Arena scratch;
  scratch.resize(work_bytes);
  test_gpu::DeviceBuf<__nv_bfloat16> out_dev(ids.size() * static_cast<std::size_t>(enc.config().hidden));
  nn::Ctx ctx = nn::Ctx::over(scratch.at(0), scratch.capacity(), stream);
  enc.encode(ctx, ids, out_dev.ptr, stream);
  return out_dev.download(stream);
}

void test_synthetic_2layer_parity(cudaStream_t stream) {
  const check::ScratchDir tmp("t5gemma_2l_parity");
  SynthFixture fx;
  fx.write_to(tmp.dir, 2, 0x75AE0002ULL);

  const std::vector<std::int32_t> ids = {2, 43, 48, 10, 11, 12, 13, 14, 15};
  const std::vector<double> ref = fx.cpu_forward(ids);

  test_gpu::VramScope vram_scope;
  std::vector<__nv_bfloat16> bf16_res;
  {
    auto enc = t5::Encoder::open(fx.dir, {.precision = t5::WeightPrecision::bf16, .allow_pin = true});
    const t5::Config& cfg = enc.config();
    require(cfg.layers == 2 && cfg.hidden == 512 && cfg.q_heads == 4 && cfg.kv_heads == 2 &&
                cfg.head_dim == 256 && cfg.ffn == 1024 && cfg.vocab == 64 && cfg.sliding_window == 4 &&
                cfg.is_sliding(0) && !cfg.is_sliding(1),
            "Config::load mismatch on synthetic 2-layer fixture");

    bf16_res = run_encode_ids(enc, ids, stream);
    require(enc.resident_layers() == 2 && enc.ring_slots() == 0, "expected 100% resident BF16");
    const auto m_bf16 = test_gpu::compare_parity(bf16_res.data(), ref.data(), ref.size(), true);
    std::printf("  [PASS] synth_2l_bf16    max_abs=%.5f rel_l2=%.5f cos=%.6f\n",
                m_bf16.max_abs, m_bf16.rel_l2, m_bf16.cosine);
    require(m_bf16.max_abs < 5e-2 && m_bf16.rel_l2 < 1e-2 && m_bf16.cosine > 0.9999, "BF16 parity failed");

    std::vector<std::int32_t> tok_ids;
    const auto text_out = enc.encode_text("hello world", stream, 64, &tok_ids);
    require(tok_ids == std::vector<std::int32_t>({2, 43, 48}), "unexpected synthetic tokenizer ids");
    const auto id_out = run_encode_ids(enc, tok_ids, stream);
    require(test_gpu::count_diff_bytes(text_out.data(), id_out.data(),
                                       text_out.size() * sizeof(__nv_bfloat16)) == 0,
            "encode_text disagrees with encode(ids)");

    enc.free_vram(stream);
    require(enc.vram_bytes() == 0 && enc.resident_layers() == 0 && enc.ring_slots() == 0,
            "free_vram did not release VRAM");
    const auto after_reload = run_encode_ids(enc, ids, stream);
    require(enc.resident_layers() == 2, "reload after free_vram did not restore residency");
    require(test_gpu::count_diff_bytes(after_reload.data(), bf16_res.data(),
                                       bf16_res.size() * sizeof(__nv_bfloat16)) == 0,
            "reload after free_vram not bit-identical");

    enc.set_vram_budget(std::size_t(1) << 20, stream);
    const auto streamed_1slot = run_encode_ids(enc, ids, stream);
    require(enc.resident_layers() == 0 && enc.ring_slots() == 1,
            "tight vram_budget did not engage Ring streaming");
    require(test_gpu::count_diff_bytes(streamed_1slot.data(), bf16_res.data(),
                                       bf16_res.size() * sizeof(__nv_bfloat16)) == 0,
            "1-slot Ring streaming not bit-identical to resident BF16");

    enc.set_vram_budget(0, stream);
    const auto back_res = run_encode_ids(enc, ids, stream);
    require(enc.resident_layers() == 2 && enc.ring_slots() == 0, "set_vram_budget(0) did not restore resident");
    require(test_gpu::count_diff_bytes(back_res.data(), bf16_res.data(),
                                       bf16_res.size() * sizeof(__nv_bfloat16)) == 0,
            "restored resident output not bit-identical");

    const std::vector<std::int32_t> bad_lo = {-1};
    const std::vector<std::int32_t> bad_hi = {cfg.vocab};
    require(!check::error_of([&] { (void)run_encode_ids(enc, bad_lo, stream); }).empty(),
            "negative token id did not throw");
    require(!check::error_of([&] { (void)run_encode_ids(enc, bad_hi, stream); }).empty(),
            "oob token id did not throw");
    Arena dummy_a;
    dummy_a.resize(enc.scratch_bytes(1));
    nn::Ctx bad_ctx = nn::Ctx::over(dummy_a.at(0), dummy_a.capacity(), stream);
    const std::vector<std::int32_t> one_id = {2};
    require(!check::error_of([&] { enc.encode(bad_ctx, one_id, nullptr, stream); }).empty(),
            "null out_dev did not throw");
  }

  {
    auto enc_i8 = t5::Encoder::open(fx.dir, {.precision = t5::WeightPrecision::int8, .allow_pin = true});
    require(t5::layer_slot_bytes(t5::WeightPrecision::int8, fx.cfg) <
                t5::layer_slot_bytes(t5::WeightPrecision::bf16, fx.cfg),
            "INT8 layer slot should be smaller than BF16");
    const auto i8_res = run_encode_ids(enc_i8, ids, stream);
    const auto m_i8 = test_gpu::compare_parity(i8_res.data(), ref.data(), ref.size(), true);
    std::printf("  [PASS] synth_2l_int8    max_abs=%.5f rel_l2=%.5f cos=%.6f\n",
                m_i8.max_abs, m_i8.rel_l2, m_i8.cosine);
    require(m_i8.cosine > 0.999, "INT8 on-the-fly quantization parity below 0.999");
  }

  {
    auto enc_unpin = t5::Encoder::open(
        fx.dir, {.precision = t5::WeightPrecision::bf16, .allow_pin = false, .vram_budget_bytes = std::size_t(1) << 20});
    const auto unpin_out = run_encode_ids(enc_unpin, ids, stream);
    require(enc_unpin.resident_layers() == 0 && enc_unpin.ring_slots() == 1,
            "unpinned tight-budget encoder did not stream");
    require(test_gpu::count_diff_bytes(unpin_out.data(), bf16_res.data(),
                                       bf16_res.size() * sizeof(__nv_bfloat16)) == 0,
            "unpinned Ring streaming not bit-identical to resident BF16");
  }

  vram_scope.check_clean("synth_2l_parity");
}

void test_double_buffered_ring_streaming(cudaStream_t stream) {
  const check::ScratchDir tmp("t5gemma_4l_ring");
  SynthFixture fx;
  fx.write_to(tmp.dir, 4, 0x75AE0004ULL);
  const std::vector<std::int32_t> ids = {2, 10, 11, 12, 13, 14, 15};

  test_gpu::VramScope vram_scope;
  {
    auto enc_res = t5::Encoder::open(fx.dir, {.precision = t5::WeightPrecision::bf16, .allow_pin = true});
    const auto res_out = run_encode_ids(enc_res, ids, stream);
    require(enc_res.resident_layers() == 4 && enc_res.ring_slots() == 0, "4-layer resident failed");

    const std::size_t slot = enc_res.layer_slot_bytes();
    const std::size_t work = enc_res.scratch_bytes(static_cast<int>(ids.size()));
    const std::size_t budget_2slot =
        vram::k_ctx_overhead_bytes + vram::k_min_safety_bytes + 2 * slot + work + (std::size_t(1) << 20);
    enc_res.set_vram_budget(budget_2slot, stream);
    const auto ring2_out = run_encode_ids(enc_res, ids, stream);
    require(enc_res.resident_layers() < 4 && enc_res.ring_slots() == 2,
            "expected 2-slot double-buffered Ring streaming");
    require(test_gpu::count_diff_bytes(ring2_out.data(), res_out.data(),
                                       res_out.size() * sizeof(__nv_bfloat16)) == 0,
            "2-slot Ring streaming not bit-identical to resident BF16");
    std::printf("  [PASS] synth_4l_ring2   resident=%d/4 ring_slots=%d bit-identical\n",
                enc_res.resident_layers(), enc_res.ring_slots());
  }
  vram_scope.check_clean("synth_4l_ring");
}

void test_prequant_int8_validation() {
  const check::ScratchDir tmp("t5gemma_prequant_i8");
  constexpr int h = 256, qd = 256, kvd = 256, ffn = 256, vocab = 16;
  const std::string pre(t5::k_encoder_prefix);
  const std::string p0 = pre + "layers.0.";

  const std::vector<__nv_bfloat16> norm_bf16(std::size_t(h), __float2bfloat16_rn(0.0f));
  const std::vector<__nv_bfloat16> emb_bf16(std::size_t(vocab) * h, __float2bfloat16_rn(0.1f));
  const std::vector<std::int8_t> emb_i8(std::size_t(vocab) * h, std::int8_t{1});
  const std::vector<float> emb_scale(std::size_t(vocab), 0.05f);
  const std::vector<std::int8_t> w_i8(std::size_t(h) * h, std::int8_t{1});
  const std::vector<float> w_scale(std::size_t(h), 0.01f);

  auto write_case = [&](const fs::path& file, const std::string& lin_cq, bool i8_embed,
                        const std::string& emb_cq) {
    test_synth::StBuilder st;
    auto add_i8 = [&](const std::string& base, const std::vector<std::int8_t>& v, const std::vector<float>& sc,
                      std::vector<std::int64_t> sh, const std::string& cq) {
      st.add_i8(base + ".weight", std::move(sh), v);
      st.add_f32(base + ".weight_scale", {static_cast<std::int64_t>(sc.size())}, sc);
      if (!cq.empty()) st.add_u8(base + ".comfy_quant", cq);
    };

    if (i8_embed) add_i8(pre + "embed_tokens", emb_i8, emb_scale, {vocab, h}, emb_cq);
    else st.add_bf16(pre + "embed_tokens.weight", {vocab, h}, emb_bf16);
    st.add_bf16(pre + "norm.weight", {h}, norm_bf16);
    st.add_bf16(p0 + "pre_self_attn_layernorm.weight", {h}, norm_bf16);
    st.add_bf16(p0 + "post_self_attn_layernorm.weight", {h}, norm_bf16);
    st.add_bf16(p0 + "pre_feedforward_layernorm.weight", {h}, norm_bf16);
    st.add_bf16(p0 + "post_feedforward_layernorm.weight", {h}, norm_bf16);
    for (const char* name : {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                             "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"}) {
      add_i8(p0 + name, w_i8, w_scale, {qd, h}, lin_cq);
    }
    st.write(file);
  };

  const std::string valid_cq = R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256})";
  const std::string unrot_cq = R"({"format":"int8_tensorwise","convrot":false,"convrot_groupsize":256})";
  const std::string bad_grp_cq = R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":128})";

  const fs::path missing_cq = tmp.dir / "missing_cq.safetensors";
  write_case(missing_cq, "", false, "");
  require(!check::error_of([&] { (void)t5::load_weights(missing_cq, t5::WeightPrecision::int8, false); }).empty(),
          "unrotated INT8 linear without comfy_quant did not throw");

  const fs::path unrot = tmp.dir / "unrot_lin.safetensors";
  write_case(unrot, unrot_cq, false, "");
  require(!check::error_of([&] { (void)t5::load_weights(unrot, t5::WeightPrecision::int8, false); }).empty(),
          "unrotated INT8 linear (convrot=false) did not throw");

  const fs::path bad_grp = tmp.dir / "bad_grp.safetensors";
  write_case(bad_grp, bad_grp_cq, false, "");
  require(!check::error_of([&] { (void)t5::load_weights(bad_grp, t5::WeightPrecision::int8, false); }).empty(),
          "INT8 linear with wrong convrot_groupsize did not throw");

  const fs::path ok_i8 = tmp.dir / "valid_i8.safetensors";
  write_case(ok_i8, valid_cq, true, unrot_cq);
  const t5::HostWeights loaded = t5::load_weights(ok_i8, t5::WeightPrecision::int8, false);
  require(loaded.cfg.layers == 1 && loaded.embed.dtype == Dtype::i8, "valid pre-quantized INT8 failed to load");

  const fs::path rot_emb = tmp.dir / "convrot_emb.safetensors";
  write_case(rot_emb, valid_cq, true, valid_cq);
  require(!check::error_of([&] { (void)t5::load_weights(rot_emb, t5::WeightPrecision::int8, false); }).empty(),
          "convrot-rotated embed_tokens did not throw");

  const fs::path too_many = tmp.dir / "layers65.safetensors";
  {
    test_synth::StBuilder st;
    st.add_bf16(pre + "embed_tokens.weight", {vocab, h}, emb_bf16);
    st.add_zeros(p0 + "self_attn.q_proj.weight", Dtype::bf16, {qd, h});
    st.add_zeros(p0 + "self_attn.k_proj.weight", Dtype::bf16, {kvd, h});
    st.add_zeros(p0 + "mlp.gate_proj.weight", Dtype::bf16, {ffn, h});
    st.add_bf16(p0 + "pre_feedforward_layernorm.weight", {h}, norm_bf16);
    for (int l = 0; l <= t5::k_max_layers; ++l) {
      st.add_bf16(pre + "layers." + std::to_string(l) + ".pre_self_attn_layernorm.weight", {h}, norm_bf16);
    }
    st.write(too_many);
  }
  require(!check::error_of([&] { (void)t5::Config::load(Safetensors(too_many)); }).empty(),
          "layers > 64 did not throw");
  std::printf("  [PASS] prequant_int8_validation\n");
}

void test_optional_real_checkpoint(cudaStream_t stream) {
  const std::string env_dir = os::env_var("T5GEMMA_DIR");
  if (env_dir.empty()) return;
  const fs::path ckpt_dir(env_dir);
  if (!fs::exists(ckpt_dir)) return;

  test_gpu::VramScope vram_scope;
  const std::string prompt = "A cinematic wide shot of ocean waves crashing against dark basalt cliffs at sunset.";
  std::vector<std::int32_t> tok_ids;
  std::vector<__nv_bfloat16> bf16_out;
  {
    auto enc = t5::Encoder::open(ckpt_dir, {.precision = t5::WeightPrecision::bf16});
    const t5::Config& cfg = enc.config();
    require(cfg.layers == 42 && cfg.hidden == 3584 && cfg.q_heads == 16 && cfg.kv_heads == 8 &&
                cfg.head_dim == 256 && cfg.ffn == 14336 && cfg.vocab == 256000 && cfg.sliding_window == 4096,
            "real T5Gemma-9B Config::load mismatch");
    bf16_out = enc.encode_text(prompt, stream, t5::k_default_max_tokens, &tok_ids);
    require(!bf16_out.empty() && bf16_out.size() == tok_ids.size() * std::size_t(cfg.hidden),
            "real T5Gemma-9B output shape mismatch");
    double sq = 0.0;
    for (const __nv_bfloat16& v : bf16_out) {
      const double f = test_gpu::scalar_f64(v);
      require(std::isfinite(f), "real T5Gemma-9B non-finite output");
      sq += f * f;
    }
    const double rms = std::sqrt(sq / static_cast<double>(bf16_out.size()));
    require(rms > 0.01, "real T5Gemma-9B degenerate zero output");
    std::printf("  [PASS] real_9b_bf16     tokens=%zu resident=%d/%d rms=%.4f\n",
                tok_ids.size(), enc.resident_layers(), cfg.layers, rms);

    const std::string ref_env = os::env_var("T5GEMMA_REF_SAFETENSORS");
    if (!ref_env.empty() && fs::is_regular_file(ref_env)) {
      Safetensors ref_st(ref_env);
      const std::vector<float> ref_f32 = read_as<float>(ref_st, "last_hidden_state");
      const auto m_ref = test_gpu::compare_parity(bf16_out.data(), ref_f32.data(), ref_f32.size(), true);
      std::printf("  [PASS] real_9b_vs_hf    max_abs=%.5f rel_l2=%.5f cos=%.6f\n",
                  m_ref.max_abs, m_ref.rel_l2, m_ref.cosine);
      require(m_ref.cosine >= 0.9995 && m_ref.rel_l2 < 3e-2, "real T5Gemma-9B HF parity failed");
    }
  }

  {
    auto enc_i8 = t5::Encoder::open(ckpt_dir, {.precision = t5::WeightPrecision::int8});
    const auto i8_out = enc_i8.encode_text(prompt, stream);
    const auto m_i8 = test_gpu::compare_parity(i8_out.data(), bf16_out.data(), bf16_out.size(), true);
    std::printf("  [PASS] real_9b_int8     rel_l2=%.5f cos=%.6f\n", m_i8.rel_l2, m_i8.cosine);
    require(m_i8.cosine >= 0.998, "real T5Gemma-9B INT8 vs BF16 cosine below 0.998");
  }
  vram_scope.check_clean("real_9b_checkpoint");
}

}

int main() {
  return test_gpu::run("t5gemma_parity", [] {
    gpu::Stream stream = gpu::Stream::create(true, true);
    test_synthetic_2layer_parity(stream);
    test_double_buffered_ring_streaming(stream);
    test_prequant_int8_validation();
    test_optional_real_checkpoint(stream);
    require(Pinned::total_pinned_bytes() == 0, "final Pinned::total_pinned_bytes() != 0");
  });
}
