#include "check.h"

#include "core/parse.h"
#include "core/safetensors.h"
#include "engine/options.h"
#include "engine/pipeline.h"
#include "models/kandinsky_sr/config.h"
#include "models/kandinsky_sr/flux_vae.h"
#include "models/kandinsky_sr/options.h"
#include "models/kandinsky_sr/pipeline.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
using check::error_of;
using check::require;
using namespace h3;
using namespace h3::models::kandinsky_sr;

struct TempDir {
  fs::path dir;
  explicit TempDir(const char* name) {
    dir = fs::temp_directory_path() /
          (std::string("tela_test_") + name + "_" +
           std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
};

struct TensorBuf {
  std::string name;
  Dtype dtype;
  std::vector<std::int64_t> shape;
  std::vector<std::byte> bytes;
};

void write_pack(const fs::path& path, const std::vector<TensorBuf>& bufs,
                const std::vector<std::pair<std::string, std::string>>& meta = {}) {
  std::vector<std::pair<std::string, TensorView>> views;
  views.reserve(bufs.size());
  for (const TensorBuf& b : bufs) {
    views.emplace_back(b.name, TensorView{b.dtype, b.shape, b.bytes.data(), b.bytes.size()});
  }
  write_safetensors(path, views, meta);
}

TensorBuf zeros_buf(std::string name, Dtype dtype, std::vector<std::int64_t> shape, std::size_t elem_size) {
  std::size_t n = 1;
  for (std::int64_t d : shape) n *= static_cast<std::size_t>(d);
  return {std::move(name), dtype, std::move(shape), std::vector<std::byte>(n * elem_size, std::byte{0})};
}

TensorBuf str_u8_buf(std::string name, std::string_view text) {
  std::vector<std::byte> b(text.size());
  for (std::size_t i = 0; i < text.size(); ++i) b[i] = static_cast<std::byte>(text[i]);
  return {std::move(name), Dtype::u8, {static_cast<std::int64_t>(text.size())}, std::move(b)};
}

std::vector<TensorBuf> make_minimal_2d_tensors(const std::string& pfx, bool baked_mod, bool int8_q) {
  constexpr int k_d = 256;
  constexpr int k_ff = 512;
  constexpr int k_hd = 64;
  constexpr int k_td = 32;
  constexpr int k_steps = 26;
  std::vector<TensorBuf> out;
  out.push_back(zeros_buf(pfx + "time_embed_table", Dtype::f32, {k_steps, k_td}, 4));
  out.push_back(zeros_buf(pfx + "visual_embeddings.in_layer.weight", Dtype::bf16, {k_d, 64}, 2));
  out.push_back(zeros_buf(pfx + "out_layer.out_layer.weight", Dtype::bf16, {64, k_d}, 2));
  out.push_back(zeros_buf(pfx + "out_layer.modulation.out_layer.weight", Dtype::f32, {2 * k_d, k_td}, 4));
  out.push_back(zeros_buf(pfx + "out_layer.modulation.out_layer.bias", Dtype::f32, {2 * k_d}, 4));

  const std::string b0 = pfx + "visual_transformer_blocks.0.";
  out.push_back(zeros_buf(b0 + "xattn_bias_table", Dtype::f32, {k_steps, k_d}, 4));
  if (baked_mod) {
    out.push_back(zeros_buf(b0 + "visual_modulation_table", Dtype::bf16, {k_steps, 6 * k_d}, 2));
  } else {
    out.push_back(zeros_buf(b0 + "visual_modulation.out_layer.weight", Dtype::f32, {9 * k_d, k_td}, 4));
    out.push_back(zeros_buf(b0 + "visual_modulation.out_layer.bias", Dtype::f32, {9 * k_d}, 4));
  }
  out.push_back(zeros_buf(b0 + "self_attention.query_norm.weight", Dtype::bf16, {k_hd}, 2));
  out.push_back(zeros_buf(b0 + "self_attention.key_norm.weight", Dtype::bf16, {k_hd}, 2));

  const std::string cq = R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256})";
  auto add_lin = [&](const std::string& name, int r, int c) {
    if (int8_q) {
      out.push_back(zeros_buf(name + ".weight", Dtype::i8, {r, c}, 1));
      out.push_back(zeros_buf(name + ".weight_scale", Dtype::f32, {r, 1}, 4));
      out.push_back(str_u8_buf(name + ".comfy_quant", cq));
    } else {
      out.push_back(zeros_buf(name + ".weight", Dtype::bf16, {r, c}, 2));
    }
  };
  add_lin(b0 + "self_attention.to_query", k_d, k_d);
  add_lin(b0 + "self_attention.to_key", k_d, k_d);
  add_lin(b0 + "self_attention.to_value", k_d, k_d);
  add_lin(b0 + "self_attention.out_layer", k_d, k_d);
  add_lin(b0 + "feed_forward.in_layer", k_ff, k_d);
  add_lin(b0 + "feed_forward.out_layer", k_d, k_ff);
  return out;
}

void write_minimal_flux_vae(const fs::path& path, bool bad_channels = false) {
  std::vector<TensorBuf> out;
  out.push_back(zeros_buf("encoder.conv_in.weight", Dtype::bf16, {128, 3, 3, 3}, 2));
  out.push_back(zeros_buf("decoder.conv_in.weight", Dtype::bf16, {512, bad_channels ? 24 : 16, 3, 3}, 2));
  out.push_back(zeros_buf("encoder.conv_out.weight", Dtype::bf16, {32, 512, 3, 3}, 2));
  out.push_back(zeros_buf("decoder.conv_out.weight", Dtype::bf16, {3, 128, 3, 3}, 2));
  write_pack(path, out);
}

void test_probes_and_validation() {
  TempDir td("ksr_probe");
  const fs::path vae_ok = td.dir / "ae.safetensors";
  const fs::path vae_bad = td.dir / "bad_vae.safetensors";
  write_minimal_flux_vae(vae_ok, false);
  write_minimal_flux_vae(vae_bad, true);

  {
    const fs::path alien = td.dir / "alien_h3.safetensors";
    write_pack(alien, {zeros_buf("blocks.0.attn.qkv.weight", Dtype::bf16, {16, 16}, 2)});
    const Safetensors st(alien);
    const auto arch = probe_arch(st);
    require(!arch.has_value(), "alien H3 checkpoint must return nullopt, not throw");
    require(!family().probe(st).has_value(), "family().probe must return nullopt on alien checkpoint");
  }

  {
    const fs::path k5_text = td.dir / "k5_t2v.safetensors";
    auto tensors = make_minimal_2d_tensors("", true, false);
    tensors.push_back(zeros_buf("text_transformer_blocks.0.self_attention.to_query.weight", Dtype::bf16, {64, 64}, 2));
    write_pack(k5_text, tensors);
    const Safetensors st(k5_text);
    require(!probe_arch(st).has_value(), "checkpoint with text_transformer_blocks must return nullopt");
  }

  {
    const fs::path ckpt_2d_baked = td.dir / "ksr_2d_baked.safetensors";
    write_pack(ckpt_2d_baked, make_minimal_2d_tensors("", true, true));
    const Safetensors st(ckpt_2d_baked);
    const auto arch = probe_arch(st);
    require(arch.has_value(), "2D baked INT8 checkpoint must probe");
    require(arch->variant == Variant::image_2d, "expected image_2d");
    require(arch->mod == ModSource::baked_table, "expected baked_table");
    require(arch->depth == 1 && arch->hidden == 256 && arch->head_dim == 64 && arch->baked_steps == 26, "2D dims");
    const auto spec = family().probe(st);
    require(spec.has_value() && !spec->requires_prompt && spec->is_upscaler && !spec->supports_video &&
                !spec->supports_audio,
            "2D ModelSpec contract");
  }

  {
    const fs::path ckpt_2d_comfy = td.dir / "ksr_2d_comfy.safetensors";
    write_pack(ckpt_2d_comfy, make_minimal_2d_tensors("model.diffusion_model.", false, false));
    const Safetensors st(ckpt_2d_comfy);
    const auto arch = probe_arch(st);
    require(arch.has_value() && arch->mod == ModSource::table_mlp && arch->key_prefix == "model.diffusion_model.",
            "ComfyUI prefixed table_mlp must probe");
  }

  {
    const fs::path ckpt_3d = td.dir / "ksr_3d.safetensors";
    std::vector<TensorBuf> t3;
    t3.push_back(zeros_buf("time_embeddings.timestep_embedder.linear_1.weight", Dtype::f32, {256, 256}, 4));
    t3.push_back(zeros_buf("pooled_bias", Dtype::f32, {256}, 4));
    t3.push_back(zeros_buf("visual_embeddings.in_layer.weight", Dtype::bf16, {256, 64}, 2));
    t3.push_back(zeros_buf("out_layer.out_layer.weight", Dtype::bf16, {640, 256}, 2));
    t3.push_back(zeros_buf("visual_transformer_blocks.0.self_attention.to_query.weight", Dtype::bf16, {256, 256}, 2));
    t3.push_back(zeros_buf("visual_transformer_blocks.0.self_attention.query_norm.weight", Dtype::bf16, {64}, 2));
    t3.push_back(zeros_buf("visual_transformer_blocks.0.feed_forward.net.0.proj.weight", Dtype::bf16, {512, 256}, 2));
    write_pack(ckpt_3d, t3);
    const Safetensors st(ckpt_3d);
    const auto arch = probe_arch(st);
    require(arch.has_value() && arch->variant == Variant::video_3d && arch->mod == ModSource::live_time_mlp,
            "3D VSR checkpoint must probe");
    const auto spec = family().probe(st);
    require(spec.has_value() && spec->supports_video && !spec->requires_prompt, "3D ModelSpec contract");
  }

  {
    const fs::path corrupt = td.dir / "corrupt_2d.safetensors";
    auto tensors = make_minimal_2d_tensors("", true, false);
    tensors.erase(tensors.begin() + 1);
    write_pack(corrupt, tensors);
    const Safetensors st(corrupt);
    bool threw_val = false;
    try {
      (void)probe_arch(st);
    } catch (const parse::ValidationError&) {
      threw_val = true;
    }
    require(threw_val, "corrupt Kandinsky checkpoint must throw parse::ValidationError");
  }

  {
    const Safetensors ok_st(vae_ok);
    FluxVae::validate_checkpoint(ok_st);
    const Safetensors bad_st(vae_bad);
    require(!error_of([&] { FluxVae::validate_checkpoint(bad_st); }).empty(), "wrong VAE channel count must fail");
  }

  {
    const fs::path ckpt = td.dir / "ksr_val.safetensors";
    write_pack(ckpt, make_minimal_2d_tensors("", true, true));

    auto make_base = [&] {
      engine::Options o;
      o.checkpoint = ckpt;
      o.extra.push_back("sr-vae=" + vae_ok.string());
      o.extra.push_back("sr-scale=2");
      return o;
    };

    validate(make_base());

    {
      auto o = make_base();
      o.loras.push_back({.path = "x.safetensors", .strength = 1.f});
      require(!error_of([&] { validate(o); }).empty(), "--lora must be rejected");
    }
    {
      auto o = make_base();
      o.has_explicit_cfg = true;
      o.cfg_scale = 2.0f;
      require(!error_of([&] { validate(o); }).empty(), "--cfg > 1 must be rejected");
    }
    {
      auto o = make_base();
      o.text_encoder = "qwen.safetensors";
      require(!error_of([&] { validate(o); }).empty(), "--text-encoder must be rejected");
    }
    {
      auto o = make_base();
      o.overrides.weights = linear::Format::int4;
      require(!error_of([&] { validate(o); }).empty(), "--quant dit=int4 must be rejected");
    }
    {
      auto o = make_base();
      o.extra.push_back("sr-tile-size=512");
      require(!error_of([&] { validate(o); }).empty(), "tile_size != 1024 on baked 2D must be rejected");
    }
    {
      auto o = make_base();
      o.extra.push_back("sr-overlap=0.5");
      require(!error_of([&] { validate(o); }).empty(), "overlap >= 0.5 must be rejected");
    }
    {
      auto o = make_base();
      o.extra.push_back("sr-creativity=4");
      o.extra.push_back("sr-timestep=0.15");
      require(!error_of([&] { validate(o); }).empty(), "creativity + timestep must be rejected");
    }
    {
      TempDir td_empty("ksr_no_vae");
      auto o = make_base();
      o.extra.clear();
      o.models = td_empty.dir;
      o.has_explicit_models = true;
      const fs::path isolated_ckpt = td_empty.dir / "ksr_isolated.safetensors";
      write_pack(isolated_ckpt, make_minimal_2d_tensors("", true, true));
      o.checkpoint = isolated_ckpt;
      require(!error_of([&] { validate(o); }).empty(), "missing VAE must be rejected");
    }
  }
}

}

int main() {
  return check::run("kandinsky_sr_probe_and_validation", [] { test_probes_and_validation(); });
}
