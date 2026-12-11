#include "check.h"
#include "core/pinned_uploader.h"
#include "core/safetensors.h"
#include "engine/options.h"
#include "models/magi2/audio_vae.h"
#include "models/magi2/config.h"
#include "models/magi2/kernels/patch.h"
#include "models/magi2/options.h"
#include "models/magi2/preview.h"
#include "models/magi2/prompt_format.h"
#include "models/magi2/schedule.h"
#include "models/magi2/weights.h"
#include "synth_safetensors.h"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

using namespace tela;
using namespace tela::magi2;
namespace fs = std::filesystem;

namespace {

void add_magi2_adapters(test_synth::StBuilder& b, int adapter_dim, int video_ch, int audio_ch, int text_ch,
                        int head_dim) {
  b.add_zeros("pre_adapter.video_embedder.weight", Dtype::f32, {adapter_dim, video_ch});
  b.add_zeros("pre_adapter.video_embedder.bias", Dtype::f32, {adapter_dim});
  b.add_zeros("pre_adapter.audio_embedder.weight", Dtype::f32, {adapter_dim, audio_ch});
  b.add_zeros("pre_adapter.audio_embedder.bias", Dtype::f32, {adapter_dim});
  b.add_zeros("pre_adapter.text_embedder.weight", Dtype::f32, {adapter_dim, text_ch});
  b.add_zeros("pre_adapter.text_embedder.bias", Dtype::f32, {adapter_dim});
  b.add_zeros("pre_adapter.rope.bands", Dtype::f32, {head_dim / 8});
  b.add_zeros("post_adapter.final_norm_video.weight", Dtype::f32, {adapter_dim});
  b.add_zeros("post_adapter.final_linear_video.weight", Dtype::f32, {video_ch, adapter_dim});
  b.add_zeros("post_adapter.final_norm_audio.weight", Dtype::f32, {adapter_dim});
  b.add_zeros("post_adapter.final_linear_audio.weight", Dtype::f32, {audio_ch, adapter_dim});
}

void add_magi2_layer(test_synth::StBuilder& b, int idx, int hidden, int q_heads, int kv_heads, int head_dim,
                     int num_mod, int mhc_streams, bool has_sinks, bool is_moe, int dense_inter, int moe_heads,
                     int moe_experts, int moe_d_head, int moe_d_expert) {
  const std::string p = "block.layers." + std::to_string(idx) + ".";
  const int q_size = q_heads * head_dim;
  const int kv_size = kv_heads * head_dim;
  b.add_zeros(p + "attention.pre_norm.weight", Dtype::f32, {num_mod * hidden});
  b.add_zeros(p + "attention.q_norm.weight", Dtype::f32, {num_mod * head_dim});
  b.add_zeros(p + "attention.k_norm.weight", Dtype::f32, {num_mod * head_dim});
  b.add_zeros(p + "attention.linear_qkv.weight", Dtype::bf16, {num_mod * (q_size + 2 * kv_size), hidden});
  b.add_zeros(p + "attention.linear_g.weight", Dtype::bf16, {num_mod * q_heads, hidden});
  b.add_zeros(p + "attention.linear_proj.weight", Dtype::bf16, {num_mod * hidden, q_size});
  if (has_sinks) b.add_zeros(p + "attention.sinks", Dtype::f32, {1, q_heads});

  if (mhc_streams > 1) {
    b.add_zeros(p + "mhc_norm.weight", Dtype::f32, {num_mod * mhc_streams * hidden});
    b.add_zeros(p + "mhc_bias_pre_attn", Dtype::f32, {mhc_streams});
    b.add_zeros(p + "mhc_bias_post_attn", Dtype::f32, {mhc_streams});
    b.add_zeros(p + "mhc_bias_res_attn", Dtype::f32, {mhc_streams, mhc_streams});
    b.add_zeros(p + "mhc_bias_pre_mlp", Dtype::f32, {mhc_streams});
    b.add_zeros(p + "mhc_bias_post_mlp", Dtype::f32, {mhc_streams});
    b.add_zeros(p + "mhc_bias_res_mlp", Dtype::f32, {mhc_streams, mhc_streams});
    b.add_zeros(p + "mhc_alpha_pre_attn", Dtype::f32, {1});
    b.add_zeros(p + "mhc_alpha_post_attn", Dtype::f32, {1});
    b.add_zeros(p + "mhc_alpha_res_attn", Dtype::f32, {1});
    b.add_zeros(p + "mhc_alpha_pre_mlp", Dtype::f32, {1});
    b.add_zeros(p + "mhc_alpha_post_mlp", Dtype::f32, {1});
    b.add_zeros(p + "mhc_alpha_res_mlp", Dtype::f32, {1});
    b.add_zeros(p + "mhc_phi_fused_attn", Dtype::f32,
                {mhc_streams * hidden, mhc_streams + mhc_streams + mhc_streams * mhc_streams});
    b.add_zeros(p + "mhc_phi_fused_mlp", Dtype::f32,
                {mhc_streams * hidden, mhc_streams + mhc_streams + mhc_streams * mhc_streams});
  }

  if (is_moe) {
    b.add_zeros(p + "mlp.pre_norm.weight", Dtype::f32, {3 * hidden});
    b.add_zeros(p + "mlp.split_linear.weight", Dtype::bf16, {moe_heads * moe_d_head, hidden});
    b.add_zeros(p + "mlp.merge_linear.weight", Dtype::bf16, {hidden, moe_heads * moe_d_head});
    b.add_zeros(p + "mlp.shared_expert_fc1.weight", Dtype::bf16, {2 * moe_d_expert, hidden});
    b.add_zeros(p + "mlp.shared_expert_fc2.weight", Dtype::bf16, {hidden, moe_d_expert});
    b.add_zeros(p + "mlp.modality_specific_shared_expert_fc1.weight", Dtype::bf16, {3 * 2 * moe_d_expert, hidden});
    b.add_zeros(p + "mlp.modality_specific_shared_expert_fc2.weight", Dtype::bf16, {3 * hidden, moe_d_expert});
    b.add_zeros(p + "mlp.moe_mlp.gate", Dtype::f32, {moe_heads * moe_experts, moe_d_head});
    b.add_zeros(p + "mlp.moe_mlp.W_gate", Dtype::bf16, {moe_heads * moe_experts, moe_d_head, moe_d_expert});
    b.add_zeros(p + "mlp.moe_mlp.W_up", Dtype::bf16, {moe_heads * moe_experts, moe_d_head, moe_d_expert});
    b.add_zeros(p + "mlp.moe_mlp.W_down", Dtype::bf16, {moe_heads * moe_experts, moe_d_expert, moe_d_head});
  } else {
    b.add_zeros(p + "mlp.pre_norm.weight", Dtype::f32, {num_mod * hidden});
    b.add_zeros(p + "mlp.up_gate_proj.weight", Dtype::bf16, {num_mod * 2 * dense_inter, hidden});
    b.add_zeros(p + "mlp.down_proj.weight", Dtype::bf16, {num_mod * hidden, dense_inter});
  }
}

void test_config_probing(const fs::path& root) {
  {
    test_synth::StBuilder b;
    constexpr int k_hidden = 64, k_qh = 4, k_kvh = 4, k_hd = 16, k_streams = 4;
    add_magi2_adapters(b, k_hidden * k_streams, 48, 64, 5120, k_hd);
    for (int i = 0; i < 6; ++i) {
      const bool is_mm = (i == 0 || i == 1 || i == 4 || i == 5);
      add_magi2_layer(b, i, k_hidden, k_qh, k_kvh, k_hd, is_mm ? 3 : 1, k_streams, true, !is_mm, 128, 4, 8, 16, 32);
    }
    const fs::path p = root / "preview.safetensors";
    b.write(p);
    const Safetensors st(p);
    check::require(is_preview_checkpoint(st), "expected preview checkpoint");
    check::require(!is_refiner_checkpoint(st), "preview must not match refiner");
    validate_preview_checkpoint(st);
    const BackboneConfig cfg = BackboneConfig::load(st);
    check::require(cfg.layers == 6 && cfg.hidden == k_hidden && cfg.q_heads == k_qh && cfg.kv_heads == k_kvh,
                   "preview backbone dims mismatch");
    check::require(cfg.head_dim == k_hd && cfg.mhc_streams == k_streams && cfg.has_sinks && cfg.has_attn_gate,
                   "preview mHC/sinks mismatch");
    check::require(cfg.moe_heads == 4 && cfg.moe_experts == 8 && cfg.moe_d_head == 16 && cfg.moe_d_expert == 32,
                   "preview MoE dims mismatch");
    check::require(cfg.block_kinds[0] == BlockKind::mm_dense && cfg.block_kinds[2] == BlockKind::mh_moe &&
                       cfg.block_kinds[5] == BlockKind::mm_dense,
                   "preview block_kinds mismatch");
    check::require(cfg.time_channel_dim == 64 && cfg.shift == 7.0f && cfg.fps == 12.5f, "preview defaults mismatch");

    const fs::path sidecar = root / "magi2_preview.json";
    check::write_text(
        sidecar,
        R"({"evaluation_config": {"fps": 12.5, "shift": 7.0, "data_proxy_config": {"time_channel_dim": 64, "video_fps": 25.0}}})");
    const BackboneConfig cfg_sc = BackboneConfig::load(st, sidecar);
    check::require(cfg_sc.fps == 12.5f && cfg_sc.shift == 7.0f, "preview sidecar must keep evaluation_config.fps=12.5");

    const fs::path bad_json = root / "bad_preview.json";
    check::write_text(bad_json, R"({"arch_config": {"num_layers": 99}})");
    const std::string mismatch = check::error_of([&] { (void)BackboneConfig::load(st, bad_json); });
    check::require(!mismatch.empty(), "sidecar JSON mismatch must throw ValidationError");
  }

  {
    test_synth::StBuilder b;
    constexpr int k_hidden = 64, k_qh = 4, k_kvh = 2, k_hd = 16;
    add_magi2_adapters(b, k_hidden, 48, 64, 5120, k_hd);
    for (int i = 0; i < 6; ++i) {
      const bool is_mm = (i == 0 || i == 1 || i == 4 || i == 5);
      add_magi2_layer(b, i, k_hidden, k_qh, k_kvh, k_hd, is_mm ? 3 : 1, 1, false, false, 128, 0, 0, 0, 0);
    }
    const fs::path p = root / "refiner.safetensors";
    b.write(p);
    const Safetensors st(p);
    check::require(is_refiner_checkpoint(st) && !is_preview_checkpoint(st), "refiner classifier mismatch");
    const std::string reject = check::error_of([&] { validate_preview_checkpoint(st); });
    check::require(reject.find("Refiner") != std::string::npos, "refiner passed as preview must throw crisply");
    validate_refiner_checkpoint(st);
    const BackboneConfig cfg = BackboneConfig::load(st);
    check::require(cfg.layers == 6 && cfg.mhc_streams == 1 && !cfg.has_sinks && cfg.q_heads == 4 && cfg.kv_heads == 2,
                   "refiner dims mismatch");
    check::require(cfg.block_kinds[0] == BlockKind::mm_dense && cfg.block_kinds[2] == BlockKind::shared_dense,
                   "refiner block_kinds mismatch");
    check::require(cfg.local_attn_layers.size() == 6 && cfg.local_attn_layers[0] == 1 && cfg.shift == 5.0f &&
                       cfg.fps == 25.0f,
                   "refiner defaults mismatch");
  }

  {
    test_synth::StBuilder b;
    constexpr int k_layers = 80, k_hidden = 16, k_qh = 2, k_kvh = 2, k_hd = 8, k_streams = 8;
    add_magi2_adapters(b, k_hidden * k_streams, 48, 64, 5120, k_hd);
    for (int i = 0; i < k_layers; ++i) {
      const bool is_mm = (i < 2 || i >= k_layers - 2);
      add_magi2_layer(b, i, k_hidden, k_qh, k_kvh, k_hd, is_mm ? 3 : 1, k_streams, true, !is_mm, 32, 2, 4, 8, 16);
    }
    const fs::path p = root / "model_480b_80l.safetensors";
    b.write(p);
    const Safetensors st(p);
    const BackboneConfig cfg = BackboneConfig::load(st);
    check::require(cfg.layers == 80 && cfg.mhc_streams == 8 && cfg.block_kinds.size() == 80,
                   "80L 8-stream 480B probing failed");
  }

  {
    test_synth::StBuilder b;
    const std::string pfx = "pretransform.model.decoder.";
    b.add_zeros(pfx + "layers.0.weight_v", Dtype::f32, {16, 64, 7});
    b.add_zeros(pfx + "layers.1.layers.1.weight_v", Dtype::f32, {16, 8, 16});
    b.add_zeros(pfx + "layers.2.layers.1.weight_v", Dtype::f32, {8, 4, 8});
    b.add_zeros(pfx + "layers.4.weight_v", Dtype::f32, {2, 4, 7});
    const fs::path p = root / "oobleck_synth.safetensors";
    b.write(p);
    const Safetensors st(p, pfx);
    const OobleckConfig ocfg = OobleckConfig::probe(st);
    check::require(ocfg.latent_dim == 64 && ocfg.out_channels == 2 && ocfg.downsampling_ratio == 32 &&
                       ocfg.block_strides.size() == 2 && ocfg.block_strides[0] == 8 && ocfg.block_strides[1] == 4,
                   "OobleckConfig::probe mismatch");
  }
}

class FlowUniPcHostSolver {
 public:
  explicit FlowUniPcHostSolver(FlowUniPcSchedule schedule) : sched_(std::move(schedule)) {}

  void step(std::span<float> sample, std::span<const float> model_output) {
    TELA_CHECK(sample.size() == model_output.size(), "FlowUniPcHostSolver::step: size mismatch");
    TELA_CHECK(step_index_ < sched_.steps(), "FlowUniPcHostSolver::step: step_index out of range");

    const std::size_t n = sample.size();
    const float sigma_cur = sched_.sigmas[static_cast<std::size_t>(step_index_)];
    std::vector<float> x0_pred(n);
    for (std::size_t i = 0; i < n; ++i) x0_pred[i] = sample[i] - sigma_cur * model_output[i];

    if (step_index_ > 0 && !last_sample_.empty()) {
      const FlowUniPcCoeffs cc = sched_.corrector_coeffs(step_index_, this_order_);
      for (std::size_t i = 0; i < n; ++i) {
        float acc = cc.c_x * last_sample_[i] + cc.c_m0 * model_outputs_[1][i] + cc.c_mt * x0_pred[i];
        if (cc.c_m1 != 0.0f) acc += cc.c_m1 * model_outputs_[0][i];
        sample[i] = acc;
      }
    }

    model_outputs_[0] = std::move(model_outputs_[1]);
    model_outputs_[1] = std::move(x0_pred);

    this_order_ = sched_.effective_order(step_index_, lower_order_nums_);
    last_sample_.assign(sample.begin(), sample.end());

    const FlowUniPcCoeffs pc = sched_.predictor_coeffs(step_index_, this_order_);
    for (std::size_t i = 0; i < n; ++i) {
      float acc = pc.c_x * sample[i] + pc.c_m0 * model_outputs_[1][i];
      if (pc.c_m1 != 0.0f) acc += pc.c_m1 * model_outputs_[0][i];
      sample[i] = acc;
    }

    if (lower_order_nums_ < sched_.solver_order) ++lower_order_nums_;
    ++step_index_;
  }

 private:
  FlowUniPcSchedule sched_;
  std::array<std::vector<float>, 2> model_outputs_;
  std::vector<float> last_sample_;
  int step_index_ = 0;
  int this_order_ = 1;
  int lower_order_nums_ = 0;
};

void test_schedules_and_unipc() {
  const std::vector<float> sigmas = zero_snr_ddpm_sigmas(1000, false, true);
  check::require(sigmas.size() == 1000, "ZeroSNRDDPM size != 1000");
  check::require(sigmas.back() == 0.0f, "ZeroSNRDDPM terminal sigma must be exact 0.0");

  std::vector<double> ref(1000);
  const double s0 = std::sqrt(0.00085), s1 = std::sqrt(0.0120);
  double prod = 1.0;
  for (int i = 0; i < 1000; ++i) {
    const double b = std::pow(s0 + (s1 - s0) * double(i) / 999.0, 2.0);
    prod *= (1.0 - b);
    ref[static_cast<std::size_t>(i)] = std::sqrt(prod);
  }
  const double a0 = ref.front(), at = ref.back();
  for (double& v : ref) v = (v - at) * (a0 / (a0 - at));
  check::require(check::rel_l2(sigmas, ref) < 1e-6, "ZeroSNRDDPM rel_l2 vs FP64 exceeded 1e-6");
  check::require(std::fabs(double(sigmas[220]) - 0.838910401) < 1e-6, "ZeroSNRDDPM sigmas[220] mismatch");

  const FlowUniPcSchedule sched = FlowUniPcSchedule::make(5, 5.0f, 2, true);
  check::require(sched.steps() == 5 && sched.sigmas.size() == 6 && sched.sigmas.back() == 0.0f,
                 "FlowUniPcSchedule shape mismatch");
  check::require(std::fabs(double(sched.sigmas[0]) - 0.9998) < 1e-5, "FlowUniPc sigmas[0] mismatch");

  FlowUniPcHostSolver solver(sched);
  const std::vector<float> x0_true = {1.25f, -0.75f, 0.5f, 2.0f};
  const std::vector<float> eps = {-0.5f, 1.5f, -1.0f, 0.25f};
  std::vector<float> x(x0_true.size());
  for (std::size_t i = 0; i < x.size(); ++i) x[i] = (1.0f - sched.sigmas[0]) * x0_true[i] + sched.sigmas[0] * eps[i];
  std::vector<float> vel(x0_true.size());
  for (std::size_t i = 0; i < x.size(); ++i) vel[i] = eps[i] - x0_true[i];
  for (int step = 0; step < sched.steps(); ++step) {
    solver.step(x, vel);
    for (float v : x) check::require(std::isfinite(v), "FlowUniPc produced non-finite value");
  }
  check::require(check::rel_l2(x, x0_true) < 1e-5, "FlowUniPc exact linear flow recovery failed");
}

void test_refiner_csr_and_resample() {
  const magi2::kernels::BlockWindowSpec spec{63, 68, 120, 8, 4, 4, 2, 2, 2, 512, 64};
  const magi2::kernels::BlockWindowCsr csr = magi2::kernels::build_block_window_csr(spec);
  check::require(csr.nt == 8 && csr.nh == 17 && csr.nw == 30 && csr.num_blocks == 4080,
                 "Refiner 63x68x120 block grid mismatch");
  check::require(csr.padded_video_tokens == 522240, "Refiner padded_video_tokens != 522240");
  check::require(csr.tile_offsets.size() == static_cast<std::size_t>(csr.q_tiles + 1), "CSR offsets size mismatch");
  check::require(csr.tile_offsets.front() == 0, "CSR offsets[0] != 0");
  for (std::size_t i = 0; i + 1 < csr.tile_offsets.size(); ++i) {
    check::require(csr.tile_offsets[i] <= csr.tile_offsets[i + 1], "CSR offsets not monotonic");
  }
  for (std::int32_t k : csr.tile_keys) {
    check::require(k >= 0 && k < csr.kv_tiles, "CSR tile_key out of bounds");
  }

  const int last_blk = (7 * csr.nh + 0) * csr.nw + 0;
  check::require(csr.tile_valid_mask[static_cast<std::size_t>(2 * last_blk)] == ~0ull,
                 "t_blk=7 first tile must have all 64 valid bits");
  check::require(csr.tile_valid_mask[static_cast<std::size_t>(2 * last_blk + 1)] == ((1ull << 48) - 1ull),
                 "t_blk=7 second tile must have 48 valid + 16 masked bits");

  const int interior_blk = (3 * csr.nh + 8) * csr.nw + 15;
  const int interior_q_tile = 2 * interior_blk;
  const int interior_deg = csr.tile_offsets[static_cast<std::size_t>(interior_q_tile + 1)] -
                           csr.tile_offsets[static_cast<std::size_t>(interior_q_tile)];
  check::require(interior_deg == 125 * 2 + 8, "interior 5x5x5 block + 512 tail tiles degree mismatch");

  for (int t_tok : {9, 10, 11, 12}) {
    const magi2::kernels::BlockWindowCsr empty_sub =
        magi2::kernels::build_block_window_csr({t_tok, 8, 8, 8, 4, 4, 2, 2, 2, 16, 64});
    const int last_t_blk = (1 * empty_sub.nh + 0) * empty_sub.nw + 0;
    check::require(empty_sub.tile_valid_mask[static_cast<std::size_t>(2 * last_t_blk)] != 0ull,
                   "t%8 in {1..4} first sub-tile must have valid tokens");
    check::require(empty_sub.tile_valid_mask[static_cast<std::size_t>(2 * last_t_blk + 1)] == 0ull,
                   "t%8 in {1..4} second sub-tile must have zero valid mask");
    for (std::int32_t k : empty_sub.tile_keys) {
      check::require(empty_sub.tile_valid_mask[static_cast<std::size_t>(k)] != 0ull,
                     "CSR must skip KV sub-tiles with tile_valid_mask == 0");
    }
  }

  constexpr int k_raw_frames = 512000;
  std::vector<float> pcm(static_cast<std::size_t>(k_raw_frames) * 2u, 0.0f);
  for (int i = 0; i < k_raw_frames; ++i) {
    const float s = std::sin(2.0f * 3.14159265f * 440.0f * float(i) / 51200.0f);
    pcm[static_cast<std::size_t>(i) * 2u + 0u] = s;
    pcm[static_cast<std::size_t>(i) * 2u + 1u] = -s;
  }
  const DecodedAudio audio = resample_and_align(pcm, 250, 25.0f);
  check::require(audio.rate == 44100 && audio.samples == 441000 && audio.interleaved.size() == 882000u,
                 "resample_and_align 51200->44100 exact count/rate mismatch");
}

void test_options_and_prompt_format() {
  const auto defs = option_defs();
  bool saw_refiner = false, saw_audio_cfg = false;
  for (const auto& d : defs) {
    if (d.key == "refiner" || d.key == "video-vae" || d.key == "audio-vae") {
      check::require(d.http == engine::HttpPolicy::deny, "path option must have HttpPolicy::deny");
      if (d.key == "refiner") saw_refiner = true;
    } else {
      check::require(d.http == engine::HttpPolicy::allow, "scalar option must have HttpPolicy::allow");
      if (d.key == "audio-cfg") saw_audio_cfg = true;
    }
  }
  check::require(saw_refiner && saw_audio_cfg, "missing expected MAGI-2 OptionDefs");

  const std::vector<std::string_view> pairs = {
      "refiner=/tmp/refiner", "audio-cfg=6.5", "refiner-steps=5", "shift=7.0", "spark=on", "spark-topk=0.3",
      "quant=refiner=int8",
  };
  const engine::Options base = engine::parse(pairs);
  const magi2::Options opts = magi2::parse(base);
  check::require(opts.refiner == "/tmp/refiner" && opts.refiner_mode == RefinerMode::on && opts.audio_cfg == 6.5f &&
                     opts.refiner_steps == 5 && opts.shift == 7.0f && opts.use_spark && opts.spark_topk == 0.3f &&
                     opts.refiner_quant == "int8",
                 "magi2::parse failed");

  check::require(magi2::parse(engine::parse(std::vector<std::string_view>{})).refiner_mode == RefinerMode::auto_select,
                 "default refiner_mode must be auto_select");
  check::require(magi2::parse(engine::parse(std::vector<std::string_view>{"no-refiner=on"})).refiner_mode ==
                     RefinerMode::off,
                 "--no-refiner must select RefinerMode::off");
  check::require(magi2::parse(engine::parse(std::vector<std::string_view>{"refiner=on"})).refiner_mode ==
                     RefinerMode::on,
                 "--refiner=on must select RefinerMode::on");
  check::require(magi2::parse(engine::parse(std::vector<std::string_view>{"refiner=auto"})).refiner_mode ==
                     RefinerMode::auto_select,
                 "--refiner=auto must select RefinerMode::auto_select");
  check::require(magi2::parse(engine::parse(std::vector<std::string_view>{"refiner=off"})).refiner_mode ==
                     RefinerMode::off,
                 "--refiner=off must select RefinerMode::off");

  {
    const StagePlan p768 = plan_render_stages({.req_w = 768,
                                               .req_h = 1280,
                                               .req_frames = 49,
                                               .refiner_mode = RefinerMode::auto_select,
                                               .has_refiner_asset = true});
    check::require(!p768.use_refiner && p768.auto_disabled_refiner && p768.final_w == 768 && p768.final_h == 1280 &&
                       p768.final_frames == 49 && p768.output_fps == 12.5f && p768.audio_len == 97,
                   "768x1280 auto must disable Refiner and run 12.5fps preview");

    const StagePlan p1080 = plan_render_stages({.req_w = 1088,
                                                .req_h = 1472,
                                                .req_frames = 49,
                                                .refiner_mode = RefinerMode::auto_select,
                                                .has_refiner_asset = true});
    check::require(p1080.use_refiner && !p1080.auto_disabled_refiner && !p1080.forced_sub1080p_refiner &&
                       p1080.prev_lat_w == 34 && p1080.prev_lat_h == 46 && p1080.ref_lat_w == 68 &&
                       p1080.ref_lat_h == 92 && p1080.final_frames == 49 && p1080.output_fps == 25.0f &&
                       p1080.audio_len == 49,
                   "1088x1472 auto must enable Refiner with 544x736 preview and 25fps");

    const StagePlan pforced = plan_render_stages({.req_w = 768,
                                                  .req_h = 1024,
                                                  .req_frames = 49,
                                                  .refiner_mode = RefinerMode::on,
                                                  .has_refiner_asset = true,
                                                  .refiner_steps = 3});
    check::require(pforced.use_refiner && pforced.forced_sub1080p_refiner && pforced.low_refiner_steps &&
                       pforced.prev_lat_w * 16 == 512 && pforced.prev_lat_h * 16 == 672 && pforced.final_w == 768 &&
                       pforced.final_h == 1024,
                   "forced sub-1080p Refiner must keep preview short edge >= 512");

    const RefGridSize rg1mp = plan_ref_image_size(1728, 2368, 48, 80, 16, 1, 1);
    check::require(rg1mp.pixel_w == 928 && rg1mp.pixel_h == 1280 && rg1mp.lat_w == 58 && rg1mp.lat_h == 80,
                   "native-aspect ref size for 768x1280 mismatch");
    const RefGridSize rg1080 = plan_ref_image_size(1728, 2368, 34, 46, 16, 1, 1);
    check::require(rg1080.pixel_w == 528 && rg1080.pixel_h == 736 && rg1080.lat_w == 33 && rg1080.lat_h == 46,
                   "native-aspect ref size for 1088x1472 preview mismatch");

    RefImageLatent r0{};
    r0.h = 80;
    r0.w = 58;
    RefImageLatent r1{};
    r1.h = 40;
    r1.w = 64;
    const std::vector<float> pos = detail::build_preview_positions(7, 80, 48, {r0, r1}, 1, 1, 49, 10);
    const std::size_t expected_toks = std::size_t(7 * 80 * 48) + std::size_t(80 * 58) + std::size_t(40 * 64) + 49 + 10 + 2;
    check::require(pos.size() == expected_toks * 3u, "build_preview_positions multi-aspect ref token count mismatch");
    const std::size_t r0_off = std::size_t(7 * 80 * 48) * 3u;
    check::require(pos[r0_off + 0] == 9.0f && pos[r0_off + 1] == -39.5f && pos[r0_off + 2] == -28.5f,
                   "build_preview_positions ref0 centered grid mismatch");
    const std::size_t r1_off = r0_off + std::size_t(80 * 58) * 3u;
    check::require(pos[r1_off + 0] == 10.0f && pos[r1_off + 1] == -19.5f && pos[r1_off + 2] == -31.5f,
                   "build_preview_positions ref1 centered grid mismatch");
  }

  const std::vector<std::string_view> bad_pairs = {"quant=refiner=bogus"};
  const engine::Options bad_base = engine::parse(bad_pairs);
  check::require(!check::error_of([&] { magi2::validate(bad_base); }).empty(), "invalid refiner quant must throw");

  const std::string md = json_to_compact_markdown(R"({
    "global_layer": {"context": "Rainy Tokyo street", "empty_str": "   ", "empty_arr": [], "keep_zero": 0, "tags": ["neon", "night"]},
    "shots": [{"desc": "Wide shot", "note": null}]
  })");
  check::require(md.find("# global_layer") != std::string::npos && md.find("context:Rainy Tokyo street") != std::string::npos &&
                     md.find("keep_zero:0") != std::string::npos && md.find("tags:neon | night") != std::string::npos &&
                     md.find("empty_str") == std::string::npos && md.find("## shots1") != std::string::npos,
                 "json_to_compact_markdown mismatch:\n" + md);

  const std::string plain = "A cat jumping over a fence";
  check::require(json_to_compact_markdown(plain) == plain, "plain text must pass through unchanged");

  const std::vector<int> fig_ids = {1, 2};
  const std::string ensured = ensure_figure_tokens(R"({"global_layer": {"context": "Hero walks"}})", fig_ids);
  check::require(ensured.find("<Figure 1>") != std::string::npos && ensured.find("<Figure 2>") != std::string::npos,
                 "ensure_figure_tokens missing <Figure 1>/<Figure 2>");
  const std::string formatted = format_prompt(R"({"global_layer": {"context": "Hero walks"}})", fig_ids);
  const auto spans = find_figure_byte_spans(formatted, fig_ids);
  check::require(spans.size() == 2 && formatted.substr(spans[0].begin, spans[0].end - spans[0].begin) == "<Figure 1>" &&
                     formatted.substr(spans[1].begin, spans[1].end - spans[1].begin) == "<Figure 2>",
                 "find_figure_byte_spans mismatch");

  tela_picture sheets[2] = {};
  tela_inputs in{};
  in.sheets = sheets;
  in.sheet_count = 2;
  const std::vector<int> ids = figure_ids_from_inputs(in);
  check::require(ids.size() == 2 && ids[0] == 1 && ids[1] == 2, "figure_ids_from_inputs mismatch");
  check::require(k_default_negative_prompt.find("Bright tones") == 0 &&
                     k_default_negative_prompt.find("autotune artifacts") != std::string_view::npos,
                 "k_default_negative_prompt mismatch");
}

void test_expert_bias_ema_loading(const fs::path& root) {
  constexpr int k_hidden = 64, k_qh = 4, k_kvh = 4, k_hd = 16, k_streams = 4;
  constexpr int k_moe_h = 4, k_moe_e = 8, k_flat = k_moe_h * k_moe_e;
  auto make_ckpt = [&](const fs::path& p, bool with_ema) {
    test_synth::StBuilder b;
    add_magi2_adapters(b, k_hidden * k_streams, 48, 64, 5120, k_hd);
    add_magi2_layer(b, 0, k_hidden, k_qh, k_kvh, k_hd, 1, k_streams, true, true, 128, k_moe_h, k_moe_e, 16, 32);
    std::vector<float> raw_bias(k_flat, 0.25f);
    b.add_f32("block.layers.0.mlp.moe_mlp.router.expert_bias", {k_flat}, raw_bias);
    if (with_ema) {
      std::vector<float> ema_bias(k_flat, -0.75f);
      b.add_f32("block.layers.0.mlp.moe_mlp.router.expert_bias_ema", {k_flat}, ema_bias);
    }
    b.write(p);
  };

  const fs::path p_ema = root / "prev_ema.safetensors";
  const fs::path p_raw = root / "prev_raw.safetensors";
  make_ckpt(p_ema, true);
  make_ckpt(p_raw, false);

  PinnedUploader loader("magi2_test_bias");
  for (const auto& [path, expected] : std::vector<std::pair<fs::path, float>>{{p_ema, -0.75f}, {p_raw, 0.25f}}) {
    const Safetensors st(path);
    const BackboneConfig cfg = BackboneConfig::load(st);
    bool fallback = false, can_direct = true;
    const detail::PreviewLayerLayout lay = detail::build_preview_layer_layout(st, cfg, 0, fallback, can_direct);
    check::require(lay.has_expert_bias, "expected has_expert_bias == true");
    std::vector<std::byte> meta(lay.meta_bytes);
    detail::stage_preview_layer_meta(st, loader, cfg, lay, 0, meta.data());
    const auto* got = reinterpret_cast<const float*>(meta.data() + lay.router_bias);
    for (int i = 0; i < k_flat; ++i) {
      check::require(got[i] == expected, "expert_bias_ema preference / fallback mismatch");
    }
  }
}

}  // namespace

int main() {
  return check::run("magi2_config_and_schedule", [] {
    check::ScratchDir root("magi2_config_and_schedule");
    test_config_probing(root.dir);
    test_schedules_and_unipc();
    test_refiner_csr_and_resample();
    test_options_and_prompt_format();
    test_expert_bias_ema_loading(root.dir);
  });
}
