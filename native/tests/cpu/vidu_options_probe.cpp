#include "check.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/safetensors.h"
#include "engine/options.h"
#include "engine/pipeline.h"
#include "h3/engine.h"
#include "models/h3/options.h"
#include "models/vidu_s3/config.h"
#include "models/vidu_s3/options.h"
#include "models/vidu_s3/pipeline.h"
#include "models/vidu_s3/timeline.h"
#include "render_spec.h"
#include "synth_safetensors.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace h3;
namespace fs = std::filesystem;
namespace v3 = h3::vidu_s3;
using check::require;

void write_stub_tensors(const fs::path& path, const std::vector<std::pair<std::string, std::vector<std::int64_t>>>& specs,
                        Dtype dtype = Dtype::bf16) {
  test_synth::StBuilder st;
  for (const auto& [name, shape] : specs) st.add_zeros(name, dtype, shape);
  st.write(path);
}

void write_sharded_stub(const fs::path& dir, const std::vector<std::pair<std::string, std::vector<std::int64_t>>>& specs,
                        const std::string& config_json = {}) {
  test_synth::StBuilder st;
  for (const auto& [name, shape] : specs) st.add_zeros(name, Dtype::bf16, shape);
  st.write_sharded(dir);
  if (!config_json.empty()) check::write_text(dir / "config.json", config_json);
}

void test_probe_and_discovery() {
  check::ScratchDir tmp("tela_vidu_probe");
  const fs::path diff_dir = tmp.dir / "diffusion_models";

  const fs::path vidu_edit_dir = diff_dir / "vidu_edit";
  write_sharded_stub(vidu_edit_dir / "backbone",
                     {{"patch_embed.0.weight", {64, 48}},
                      {"vidu_blocks.0.x_adamod.modulate_proj.weight", {256, 64}},
                      {"vidu_blocks.0.self_attention.q_layernorm.weight", {32}},
                      {"vidu_blocks.1.x_adamod.modulate_proj.weight", {256, 64}}},
                     R"({"task":"editing","video_channels":48})");

  const fs::path vidu_avatar_dir = diff_dir / "vidu_avatar";
  write_sharded_stub(vidu_avatar_dir / "backbone",
                     {{"patch_embed.0.weight", {64, 48}},
                      {"a_embed.0.weight", {64, 832}},
                      {"vidu_blocks.0.x_adamod.modulate_proj.weight", {256, 64}},
                      {"vidu_blocks.0.self_attention.q_layernorm.weight", {32}}},
                     R"({"task":"avatar","video_channels":48})");

  const fs::path vidu_refiner_dir = diff_dir / "vidu_refiner";
  write_sharded_stub(vidu_refiner_dir,
                     {{"patch_embed.0.weight", {64, 48}},
                      {"upscaler.initial_conv.weight", {32, 48, 3, 3, 3}},
                      {"vidu_blocks.0.x_adamod.modulate_proj.weight", {256, 64}}});

  const fs::path h3_file = diff_dir / "h3_mini.safetensors";
  write_stub_tensors(h3_file, {{"blocks.0.attn.qkv_proj.weight", {4, 4}}, {"audio_patch_proj.weight", {4, 4}}});

  require(Safetensors::try_resolve_checkpoint_path(vidu_edit_dir).has_value(),
          "try_resolve_checkpoint_path finds <dir>/backbone/model.safetensors.index.json");
  require(cli::is_probeable_model_entry(vidu_edit_dir), "is_probeable_model_entry accepts <dir>/backbone/");

  const auto p_edit = cli::probe_cached(vidu_edit_dir);
  require(p_edit.has_value() && p_edit->family != nullptr && std::string_view(p_edit->family->name) == "vidu_s3" &&
              p_edit->spec.total_blocks == 2 && p_edit->spec.latent_channels == 48 && p_edit->spec.supports_video &&
              !p_edit->spec.supports_audio && std::fabs(p_edit->spec.default_fps - 24.f) < 1e-6f,
          "Editing checkpoint probes as vidu_s3 without audio");

  const auto p_avatar = engine::probe_model(vidu_avatar_dir);
  require(p_avatar.has_value() && std::string_view(p_avatar->family->name) == "vidu_s3" &&
              p_avatar->spec.supports_video && p_avatar->spec.supports_audio,
          "Avatar checkpoint probes as vidu_s3 with audio");

  const auto p_ref = engine::probe_model(vidu_refiner_dir);
  require(!p_ref.has_value(), "probe_model returns nullopt (non-throwing) for standalone Refiner");

  const nlohmann::json catalog = cli::scan_diffusion_models(tmp.dir);
  require(catalog.contains("data") && catalog["data"].size() == 3,
          "scan_diffusion_models skips Refiner cleanly and returns Edit + Avatar + H3");
  require(cli::find_model_entry(catalog, "vidu_edit").has_value(), "catalog contains vidu_edit");
  require(cli::find_model_entry(catalog, "vidu_avatar").has_value(), "catalog contains vidu_avatar");
  require(!cli::find_model_entry(catalog, "vidu_refiner").has_value(), "catalog excludes Refiner");

  const std::string ref_opt = "checkpoint=" + vidu_refiner_dir.string();
  const char* ref_argv[] = {ref_opt.c_str()};
  h3_engine* bad = h3_open(ref_argv, 1);
  require(bad == nullptr, "h3_open rejects standalone Refiner checkpoint");
  const std::string ref_err = h3_error(nullptr);
  require(ref_err.find("refiner") != std::string::npos, "Refiner open error mentions refiner: " + ref_err);

  const fs::path h3_stub_path = tmp.dir / "h3_quant_test.safetensors";
  write_stub_tensors(h3_stub_path, {{"blocks.0.attn.qkv_proj.weight", {4, 4}}});
  const std::string h3_q_ckpt = "checkpoint=" + h3_stub_path.string();
  const char* h3_q_opts[] = {h3_q_ckpt.c_str(), "format=int8"};
  const int q_rc = h3_quantize_checkpoint(h3_q_opts, 2, (tmp.dir / "out.safetensors").string().c_str(), nullptr, nullptr);
  require(q_rc != 0, "H3 quantize --format int8 fails fast");
  const std::string q_err = h3_error(nullptr);
  require(q_err.find("int4") != std::string::npos || q_err.find("nvfp4") != std::string::npos,
          "H3 quantize --format int8 error is actionable: " + q_err);
}

void test_shared_option_consistency_and_cuda_graph() {
  std::map<std::string_view, engine::OptionDef> seen_family_opts;
  for (const engine::Family& f : engine::families()) {
    require(f.options != nullptr, "family has options table");
    for (const engine::OptionDef& def : f.options()) {
      require(!engine::is_engine_option_key(def.key), "no duplicate key between engine and family: " + std::string(def.key));
      auto [it, inserted] = seen_family_opts.emplace(def.key, def);
      if (!inserted) {
        const engine::OptionDef& prev = it->second;
        const bool same_subdir =
            (prev.model_subdir == nullptr && def.model_subdir == nullptr) ||
            (prev.model_subdir != nullptr && def.model_subdir != nullptr &&
             std::string_view(prev.model_subdir) == std::string_view(def.model_subdir));
        require(prev.kind == def.kind && prev.http == def.http && prev.role == def.role &&
                    prev.allow_at_file == def.allow_at_file && same_subdir,
                "shared OptionDef mismatch across families for key: " + std::string(def.key));
      }
    }
  }

  require(engine::is_engine_option_key("cuda-graph"), "cuda-graph is an engine option key");
  for (const engine::OptionDef& def : model::option_defs()) {
    require(def.key != "cuda-graph", "h3::model::option_defs must not duplicate cuda-graph");
  }

  cli::RenderSpec local_spec;
  cli::apply_spec_field(local_spec, "cuda-graph", "on", cli::SpecPolicy::local_fs);
  require(local_spec.options.size() == 1 && local_spec.options[0] == "cuda-graph=on",
          "apply_spec_field accepts cuda-graph=on under local_fs");

  cli::RenderSpec http_spec;
  require(!check::error_of([&] {
             cli::apply_spec_field(http_spec, "cuda-graph", "on", cli::SpecPolicy::http_upload);
           }).empty(),
          "apply_spec_field rejects cuda-graph=on under http_upload");

  cli::ServeOptionPolicy pol;
  const std::vector<std::string> startup = {"checkpoint=/m/a.safetensors", "cuda-graph=on"};
  cli::partition_startup_options(startup, pol);
  require(std::find(pol.global_options.begin(), pol.global_options.end(), "cuda-graph=on") != pol.global_options.end(),
          "partition_startup_options puts cuda-graph=on in global_options");

  const model::Options h3_def = model::parse(engine::parse({}));
  require(!h3_def.cuda_graph.has_value() && h3_def.attention.cuda_graph == plan::CudaGraph::off,
          "H3 defaults cuda_graph to off");
  const model::Options h3_on = model::parse(engine::parse(std::vector<std::string_view>{"cuda-graph=on"}));
  require(h3_on.cuda_graph == plan::CudaGraph::on && h3_on.attention.cuda_graph == plan::CudaGraph::on,
          "H3 mirrors --cuda-graph on into attention.cuda_graph");

  const model::Options h3_lora_clear =
      model::parse(engine::parse(std::vector<std::string_view>{"lora=a.safetensors:1:ref", "lora=none"}));
  require(h3_lora_clear.codec_opsd.lora.empty() && h3_lora_clear.loras.empty(),
          "H3 --lora a:1:ref --lora none clears codec_opsd.lora");
  const model::Options h3_lora_keep = model::parse(
      engine::parse(std::vector<std::string_view>{"lora=a.safetensors:1:ref", "lora=none", "lora=b.safetensors:1:ref"}));
  require(h3_lora_keep.codec_opsd.lora == "b.safetensors", "H3 --lora a:1:ref --lora none --lora b:1:ref keeps b");

  require(cli::checkpoint_format_label("editing_w8a8.safetensors") == "W8A8", "checkpoint_format_label W8A8");
  require(cli::checkpoint_format_label("pro_w4a8.safetensors") == "W4A8", "checkpoint_format_label W4A8");
}

void test_vidu_options_validation_and_http_policy() {
  const auto expect_vidu_err = [](std::initializer_list<std::string_view> pairs, std::string_view needle) {
    const std::string err = check::error_of([&] {
      std::vector<std::string_view> v(pairs);
      (void)v3::parse(v);
    });
    require(!err.empty(), "expected rejection for needle '" + std::string(needle) + "'");
    require(err.find(needle) != std::string::npos,
            "expected '" + std::string(needle) + "' in error: " + err);
  };

  expect_vidu_err({"lora=foo.safetensors"}, "lora");
  expect_vidu_err({"cfg=5.0"}, "cfg");
  expect_vidu_err({"prompt-neg=ugly"}, "prompt-neg");
  expect_vidu_err({"steps=10"}, "steps");
  expect_vidu_err({"sampler=piflow"}, "sampler");
  expect_vidu_err({"resolution=999p"}, "resolution");
  expect_vidu_err({"sink-frames=10", "kv-cache-frames=8"}, "kv-cache-frames");
  expect_vidu_err({"kv-cache-frames=1"}, "kv-cache-frames");
  expect_vidu_err({"i0-renoise-t=1.1"}, "i0-renoise-t");
  expect_vidu_err({"i0-renoise-t=-0.1"}, "i0-renoise-t");
  require(std::fabs(v3::parse(std::vector<std::string_view>{"i0-renoise-t=1.0"}).i0_renoise_t - 1.0f) < 1e-6f,
          "i0-renoise-t=1.0 accepted");
  const std::string pth_err = check::error_of([] {
    (void)v3::parse(std::vector<std::string_view>{"video-vae=/tmp/Wan2.2_VAE.pth"});
  });
  require(pth_err.find("convert_wan22_vae.py") != std::string::npos &&
              pth_err.find("--in") == std::string::npos && pth_err.find("--out") == std::string::npos,
          ".pth error must mention convert_wan22_vae.py without --in/--out: " + pth_err);
  expect_vidu_err({"prompt-timeline="}, "prompt-timeline");
  expect_vidu_err({"ref-timeline=[{\"start\":0,\"images\":[\"a.png\"]}]"}, "0-based");
  expect_vidu_err({"bogus-key=1"}, "bogus-key");

  const v3::Options valid = v3::parse(
      std::vector<std::string_view>{"lora=none", "resolution=720p", "sink-frames=4", "kv-cache-frames=19",
                                    "i0-renoise-t=0.25", "quant=text=bf16", "attn=flash", "no-refiner"});
  require(valid.resolution == "720p" && valid.sink_frames == 4 && valid.kv_cache_frames == 19 &&
              std::fabs(valid.i0_renoise_t - 0.25f) < 1e-6f && valid.text_precision == t5gemma::WeightPrecision::bf16 &&
              valid.attn_backend == v3::AttnBackend::flash && valid.disable_refiner && !valid.cuda_graph.has_value(),
          "valid Vidu-S3 options parse cleanly");

  check::ScratchDir tmp("tela_vidu_atfile");
  const fs::path tl_file = tmp.dir / "tl.json";
  check::write_text(tl_file, R"([{"start":0,"end":3,"prompt":"hello"}])");

  const engine::Family& vfam = models::vidu_s3::family();
  cli::RenderSpec local_tl;
  cli::apply_spec_field(local_tl, "prompt-timeline", "@" + tl_file.string(), cli::SpecPolicy::local_fs, &vfam);
  require(local_tl.options.size() == 1 && local_tl.options[0].find("hello") != std::string::npos,
          "local_fs expands @file for prompt-timeline");
  require(cli::has_prompt_source(local_tl.options, &vfam), "has_prompt_source detects prompt-timeline");

  cli::RenderSpec http_at_rel;
  require(!check::error_of([&] {
             cli::apply_spec_field(http_at_rel, "prompt-timeline", "@relative.json", cli::SpecPolicy::http_upload, &vfam);
           }).empty(),
          "http_upload rejects @relative.json for allow_at_file options");
  require(!check::error_of([&] {
             cli::apply_spec_field(http_at_rel, "prompt-timeline", "  \t@relative.json", cli::SpecPolicy::http_upload,
                                   &vfam);
           }).empty(),
          "http_upload rejects whitespace-prefixed @file for allow_at_file options");
  require(!check::error_of([&] {
             cli::apply_spec_field(http_at_rel, "prompt", "  @/etc/passwd", cli::SpecPolicy::http_upload, &vfam);
           }).empty(),
          "http_upload rejects whitespace-prefixed @/abs path in prompt");

  const std::string huge(v3::k_max_timeline_bytes + 16, 'a');
  cli::RenderSpec local_huge, http_huge;
  require(!check::error_of([&] {
             cli::apply_spec_field(local_huge, "prompt-timeline", huge, cli::SpecPolicy::local_fs, &vfam);
           }).empty(),
          "local_fs rejects >1 MiB inline prompt-timeline");
  require(!check::error_of([&] {
             cli::apply_spec_field(http_huge, "prompt-timeline", huge, cli::SpecPolicy::http_upload, &vfam);
           }).empty(),
          "http_upload rejects >1 MiB inline prompt-timeline");

  cli::RenderSpec json_opts_tl;
  const nlohmann::json j_opts = {{"options", nlohmann::json::array({R"(prompt-timeline=[{"start":0,"end":3,"prompt":"hi"}])"})}};
  cli::parse_spec_json(j_opts, json_opts_tl, cli::SpecPolicy::http_upload, &vfam, nullptr, true);
  require(cli::has_prompt_source(json_opts_tl.options, &vfam), "JSON options:[prompt-timeline=...] satisfies require_prompt");

  cli::RenderSpec json_top_tl;
  const nlohmann::json j_top = {{"prompt_timeline", R"([{"start":0,"end":3,"prompt":"hi"}])"}};
  cli::parse_spec_json(j_top, json_top_tl, cli::SpecPolicy::http_upload, &vfam, nullptr, true);
  require(cli::has_prompt_source(json_top_tl.options, &vfam), "JSON top-level prompt_timeline satisfies require_prompt");
}

void test_timeline_and_sibling_resolution() {
  const auto s1 = v3::parse_prompts(R"([{"time_range":[0.0,3.0],"prompt":"a"},{"time_range":[3.0,6.0],"prompt":"b"}])", 5.0);
  require(s1.size() == 2 && s1[0].prompt == "a" && std::fabs(s1[1].end - 5.0) < 1e-6, "time_range clipping");

  const auto s2 = v3::parse_prompts(R"([{"time_range":[0,2],"Style":"noir","Shot":"wide"}])", 4.0);
  require(s2.size() == 1 && s2[0].prompt.find("noir") != std::string::npos && std::fabs(s2[0].end - 4.0) < 1e-6,
          "legacy structured caption serialized to JSON and extended to duration");

  const auto s3 = v3::parse_prompts(R"([[0, 2, "x"], [2, 4, "y"]])", 4.0);
  require(s3.size() == 2 && s3[1].prompt == "y", "array triplet timeline");

  require(!check::error_of([] { (void)v3::parse_prompts(R"([{"start":0,"end":3,"prompt":"a"},{"start":2,"end":5,"prompt":"b"}])"); }).empty(),
          "overlapping segments rejected");
  require(!check::error_of([] { (void)v3::parse_prompts("{bad json"); }).empty(), "malformed JSON rejected");

  const auto r1 = v3::parse_refs(R"([{"start":0.0,"images":[0]},{"start":2.0,"images":[0,1]}])", 2, 3.0);
  require(r1.size() == 2 && r1[1].sheet_indices == std::vector<int>({0, 1}), "valid ref_timeline parsed");
  require(!check::error_of([] { (void)v3::parse_refs(R"([{"start":0.0,"images":[2]}])", 2); }).empty(),
          "OOB sheet index rejected");
  require(!check::error_of([] { (void)v3::parse_refs(R"([{"start":1.0,"images":[0]},{"start":1.0,"images":[0]}])", 2); }).empty(),
          "non-increasing ref_timeline start rejected");

  constexpr std::string_view k_ten_segment_avatar_json = R"([
    {"time_range":[0.0,3.0],"Shot":"medium close-up","Action":"presenter introduces topic"},
    {"time_range":[3.0,6.0],"Shot":"medium","Action":"gestures to left chart"},
    {"time_range":[6.0,9.0],"Shot":"close-up","Action":"smiles and nods"},
    {"time_range":[9.0,12.0],"Shot":"medium","Action":"points forward calmly"},
    {"time_range":[12.0,15.0],"Shot":"medium wide","Action":"turns slightly right"},
    {"time_range":[15.0,18.0],"Shot":"medium","Action":"explains key detail"},
    {"time_range":[18.0,21.0],"Shot":"close-up","Action":"raises eyebrows briefly"},
    {"time_range":[21.0,24.0],"Shot":"medium","Action":"clasps hands together"},
    {"time_range":[24.0,27.0],"Shot":"medium close-up","Action":"summarizes conclusion"},
    {"time_range":[27.0,30.0],"Shot":"medium","Action":"waves goodbye gently"}
  ])";
  const auto segs = v3::parse_prompts(k_ten_segment_avatar_json, 30.0);
  require(segs.size() == 10 && std::fabs(segs.front().start) < 1e-6 && std::fabs(segs.back().end - 30.0) < 1e-6,
          "representative 10-segment avatar timeline parses all 10 segments");

  check::ScratchDir tmp("tela_vidu_siblings");
  const fs::path root = tmp.dir / "vidu-s3";
  fs::create_directories(root / "editing-mini/backbone/quantized");
  fs::create_directories(root / "avatar-mini/backbone/quantized");
  fs::create_directories(root / "t5gemma-9b-9b-prefixlm-it");
  fs::create_directories(root / "wan22_vae");
  fs::create_directories(root / "lightvae");
  fs::create_directories(root / "refiner/editing/quantized");
  fs::create_directories(root / "refiner/avatar/quantized");
  fs::create_directories(root / "audio_vae");
  fs::create_directories(root / "wav2vec2-base-960h");
  check::write_text(root / "wan22_vae/Wan2.2_VAE.safetensors", "x");
  check::write_text(root / "lightvae/decoder.safetensors", "x");

  v3::Options edit_opts;
  edit_opts.checkpoint = root / "editing-mini/backbone/quantized";
  v3::BackboneConfig edit_cfg{};
  edit_cfg.task = v3::Task::editing;
  v3::resolve_assets(edit_opts, edit_cfg);
  require(edit_opts.text_encoder == root / "t5gemma-9b-9b-prefixlm-it", "sibling text_encoder resolved");
  require(edit_opts.video_vae == root / "wan22_vae/Wan2.2_VAE.safetensors", "sibling video_vae resolved");
  require(edit_opts.lightvae == root / "lightvae/decoder.safetensors", "sibling lightvae resolved");
  require(edit_opts.refiner == root / "refiner/editing/quantized", "sibling editing refiner resolved");

  v3::Options av_opts;
  av_opts.checkpoint = root / "avatar-mini/backbone/quantized";
  v3::BackboneConfig av_cfg{};
  av_cfg.task = v3::Task::avatar;
  v3::resolve_assets(av_opts, av_cfg);
  require(av_opts.refiner == root / "refiner/avatar/quantized", "sibling avatar refiner resolved");
  require(av_opts.audio_vae == root / "audio_vae", "sibling audio_vae resolved");
  require(av_opts.wav2vec == root / "wav2vec2-base-960h", "sibling wav2vec resolved");
}

}  // namespace

int main() {
  return check::run("vidu_options_probe", [] {
    test_probe_and_discovery();
    test_shared_option_consistency_and_cuda_graph();
    test_vidu_options_validation_and_http_policy();
    test_timeline_and_sibling_resolution();
  });
}
