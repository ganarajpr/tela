#include "check.h"
#include "synth_safetensors.h"

#include "core/bump.h"
#include "core/safetensors.h"
#include "models/h3/fast_video_vae.h"
#include "models/h3/fast_video_vae_internal.h"
#include "models/h3/video_vae.h"
#include "models/h3/window_geometry.h"

#include <cstddef>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace {

using namespace tela::model;

std::filesystem::path temp_file(const char* name) {
  return std::filesystem::temp_directory_path() / "tela_fast_video_vae" / name;
}

struct Spec {
  int layers = 2;
  bool anchor = true;
  bool detail = true;
  std::string q_dil = "1,1,2,4";
  std::string num_layers_meta = "2";
};

// probe_config reads names, dtypes and metadata only, so one-element tensors are enough.
std::filesystem::path write_header(const char* name, const Spec& spec) {
  test_synth::StBuilder st;
  auto add = [&](const std::string& key) { st.add_zeros(key, tela::Dtype::bf16, {1}); };
  for (const char* key : {"post_quant_conv.weight", "x_embedder.weight", "register_tokens", "proj_out.weight"}) add(key);
  for (int i = 0; i < spec.layers; ++i) {
    const std::string p = "blocks." + std::to_string(i) + ".";
    for (const char* key : {"norm1.weight", "attn.to_qkv.weight", "attn.to_out.weight", "ff.w1.weight", "ff.w2.weight"})
      add(p + key);
  }
  if (spec.anchor) add("anchor.query");
  if (spec.detail) {
    add("detail.detail_in.weight");
    for (int i = 0; i < 4; ++i) add("detail.q_blocks." + std::to_string(i) + ".conv.weight");
    add("detail.f_blocks.0.tdw.w");
    st.add_meta("tela.q_dil", spec.q_dil);
    st.add_meta("tela.f_depth", "1");
  }
  st.add_meta("tela.arch", "h3_perceiver_fast_vae");
  st.add_meta("tela.num_layers", spec.num_layers_meta);
  const std::filesystem::path path = temp_file(name);
  st.write(path);
  return path;
}

std::string probe_error(const Spec& spec, const char* name) {
  const tela::Safetensors st(write_header(name, spec));
  return check::error_of([&] { (void)fastvae::probe_config(st); });
}

void check_probe() {
  {
    const tela::Safetensors st(write_header("full.safetensors", {}));
    check::require(fastvae::FastVideoDecoder::is_fast_checkpoint(st), "full checkpoint not detected");
    const fastvae::Config cfg = fastvae::probe_config(st);
    check::require(cfg.layers == 2 && cfg.tap_at == 1, "layers / default tap_at");
    check::require(cfg.use_anchor && cfg.use_detail && cfg.f_depth == 1, "anchor / detail flags");
    check::require(cfg.q_dil == std::vector<int>({1, 1, 2, 4}), "q_dil");
    check::require(!cfg.any_int8(), "bf16 checkpoint reported int8");
  }
  {
    const tela::Safetensors st(write_header("sol.safetensors", {.anchor = false, .detail = false}));
    const fastvae::Config cfg = fastvae::probe_config(st);
    check::require(!cfg.use_anchor && !cfg.use_detail, "plain Sol decoder must load without the extra parts");
  }
  check::require(probe_error({.q_dil = "1,1"}, "dil.safetensors").find("q_dil") != std::string::npos,
                 "q_dil / q_blocks mismatch accepted");
  check::require(probe_error({.num_layers_meta = "12"}, "layers.safetensors").find("num_layers") != std::string::npos,
                 "layer count mismatch accepted");
  {
    test_synth::StBuilder st;
    st.add_zeros("decoder.transformer_blocks.0.attn.to_qkv.weight", tela::Dtype::bf16, {1});
    const std::filesystem::path path = temp_file("original.safetensors");
    st.write(path);
    check::require(!fastvae::FastVideoDecoder::is_fast_checkpoint(tela::Safetensors(path)),
                   "original video VAE detected as fast decoder");
  }
}

void check_frame_counts() {
  for (int t = 1; t <= 120; ++t)
    check::require(fastvae::FastVideoDecoder::output_frames(t) == tela::vae::Decoder::output_frames(t),
                   "frame count differs from vae::Decoder at t=" + std::to_string(t));
}

void check_conv_layout() {
  constexpr int co = 3, ci = 2;
  std::vector<float> src(co * ci * 9), dst(src.size());
  for (std::size_t i = 0; i < src.size(); ++i) src[i] = float(i);
  fastvae::permute_conv3x3(src.data(), co, ci, dst.data());
  for (int o = 0; o < co; ++o)
    for (int i = 0; i < ci; ++i)
      for (int ky = 0; ky < 3; ++ky)
        for (int kx = 0; kx < 3; ++kx)
          check::require(dst[std::size_t(o * 9 * ci + (ky * 3 + kx) * ci + i)] ==
                             src[std::size_t(((o * ci + i) * 3 + ky) * 3 + kx)],
                         "conv weight permutation");
}

// Every token row is a query exactly once per layer parity and every block is finished exactly once.
void check_geometry(int t, int h, int w) {
  const dwd::DwdGeometry geo = dwd::build_geometry(t, h, w);
  check::require(geo.total_rows == t * h * w + geo.nb * dwd::k_global, "total rows");
  for (const auto& sched : geo.shifts) {
    std::size_t queries = 0;
    int done = 0;
    for (const auto& step : sched.steps) {
      for (const auto& d : step.descs) queries += std::size_t(d.q_len);
      done += int(step.blocks_done.size());
    }
    check::require(queries == std::size_t(geo.total_rows), "query coverage");
    check::require(done == geo.nb, "block completion");
  }
}

void check_weight_layout() {
  fastvae::Config cfg;
  cfg.layers = 2;
  cfg.tap_at = 1;
  cfg.use_anchor = cfg.use_detail = true;
  cfg.q_dil = {1, 1, 2, 4};
  cfg.f_depth = 1;
  cfg.int8.resize(2);
  auto bytes = [](const fastvae::Config& c) {
    fastvae::Weights w;
    tela::Bump m = tela::Bump::measure();
    fastvae::place_weights(w, m, c, nullptr);
    return m.bytes();
  };
  const std::size_t bf16 = bytes(cfg);
  cfg.int8.assign(2, {true, true, true, true});
  const std::size_t int8 = bytes(cfg);
  check::require(int8 < bf16, "int8 weights must be smaller than bf16");
  std::printf("fast_video_vae: 2-layer weights bf16=%zu int8=%zu bytes\n", bf16, int8);
}

}

int main() {
  return check::run("fast_video_vae", [] {
    check_probe();
    check_frame_counts();
    check_conv_layout();
    for (int t : {1, 2, 5, 7, 12, 31}) check_geometry(t, 46, 80);
    check_geometry(5, 9, 21);
    check_weight_layout();
  });
}
