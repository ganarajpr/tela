#include "check.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/safetensors.h"
#include "doctor.h"
#include "h3/engine.h"
#include "models/common/quantize.h"
#include "engine/options.h"
#include "engine/pipeline.h"
#include "models/h3/dit.h"
#include "models/h3/dit_sampler_internal.h"
#include "models/h3/options.h"
#include "models/h3/pipeline/internal.h"
#include "models/h3/video_vae.h"
#include "engine/media.h"
#include "nn/ctx.h"

#include <array>
#include <cmath>
#include <limits>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace engine = h3::engine;
namespace model = h3::model;
namespace cli = h3::cli;
namespace plan = h3::plan;
namespace lora = h3::lora;
namespace linear = h3::linear;
namespace attn = h3::attn;
namespace gpu = h3::gpu;
using check::require;
namespace fs = std::filesystem;

namespace {

model::Options parse(std::vector<std::string_view> pairs, model::Options options = {}) { return model::parse(pairs, options); }

void expect_rejected(const char* pair, const char* key) {
  const std::string message = check::error_of([&] { parse({pair}); });
  require(message.find(key) != std::string::npos, std::string(pair) + " must throw naming " + key + ", got \"" + message + "\"");
}

std::string preset_error(const std::string& text) {
  check::ScratchDir scratch("engine_options_preset");
  const fs::path file = scratch.dir / "engine_options_preset.txt";
  {
    std::ofstream out(file);
    out << text;
  }
  return check::error_of([&] { parse({"preset=" + file.string()}); });
}

struct CliResult {
  int code = -1;
  std::string output;
};

CliResult run_h3(const fs::path& bin, const std::vector<std::string>& args) {
  std::vector<std::string> argv;
  argv.reserve(args.size() + 1);
  argv.push_back(bin.string());
  argv.insert(argv.end(), args.begin(), args.end());
  h3::os::Process proc(argv, false, true, true);
  const std::vector<std::uint8_t> raw = proc.read_all();
  const int code = proc.finish();
  return {code, std::string(raw.begin(), raw.end())};
}

void expect_cli(const fs::path& bin, const std::vector<std::string>& args, const std::vector<std::string>& needles) {
  const CliResult res = run_h3(bin, args);
  require(res.code == 1, "expected exit 1, got " + std::to_string(res.code) + " output: " + res.output);
  for (const std::string& needle : needles)
    require(res.output.find(needle) != std::string::npos, "expected '" + needle + "' in: " + res.output);
}

void write_bmp32(const fs::path& path) {
  std::array<std::uint8_t, 54> hdr = {'B', 'M', 0x36, 0x0C, 0, 0, 0, 0, 0, 0, 54, 0, 0, 0,
                                      40,  0,   0,    0,    32, 0, 0, 0, 32, 0, 0, 0, 1, 0, 24};
  std::vector<std::uint8_t> pixels(32 * 32 * 3, 127);
  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(hdr.data()), hdr.size());
  out.write(reinterpret_cast<const char*>(pixels.data()), pixels.size());
}

void write_h3_stub(const fs::path& path, bool with_audio = true, std::size_t elems = 4) {
  std::vector<std::uint16_t> w(elems, 0x3f80);
  const h3::TensorView tv{h3::Dtype::bf16, {1, static_cast<std::int64_t>(elems)},
                          reinterpret_cast<const std::byte*>(w.data()), w.size() * 2};
  std::vector<std::pair<std::string, h3::TensorView>> tensors = {{"blocks.0.attn.qkv_proj.weight", tv}};
  if (with_audio) tensors.emplace_back("audio_patch_proj.weight", tv);
  h3::write_safetensors(path, tensors);
}

}

namespace sampler_tests {

using namespace h3::model;

std::vector<float> make_shifted_sigmas(int steps, float shift) {
  std::vector<float> out;
  out.reserve(std::size_t(steps) + 1);
  for (int i = 0; i < steps; ++i) {
    const float t = 1.f - float(i) / float(steps);
    out.push_back((shift * t) / (1.f + (shift - 1.f) * t));
  }
  out.push_back(0.f);
  return out;
}

double eff_sigma(const std::vector<float>& sigmas, int idx, float shift) {
  if (idx == 0 && sigmas[0] == 1.f) {
    const double s = shift > 0.f ? double(shift) : 1.0;
    const double t0 = 1.0 - 1e-4;
    double val = (s * t0) / (1.0 + (s - 1.0) * t0);
    if (sigmas.size() >= 2 && sigmas[1] < 1.f && val <= double(sigmas[1])) val = 0.5 * (1.0 + double(sigmas[1]));
    return val;
  }
  return double(sigmas[idx]);
}

bool uses_snr_offset(Sampler s) {
  return s == Sampler::er_sde || s == Sampler::dpmpp_2m_sde || s == Sampler::dpmpp_3m_sde;
}

void check_close(const char* label, float got, float want, float tol) {
  check::require(std::isfinite(got), std::string(label) + " is not finite");
  check::require(std::fabs(got - want) <= tol,
                 std::string(label) + ": got " + std::to_string(got) + ", want " + std::to_string(want));
}

void check_names_and_traits() {
  struct TraitCase {
    const char* name;
    Sampler sampler;
    int hist;
    bool noise;
  };
  const TraitCase cases[] = {
      {"lcm", Sampler::lcm, 0, true},
      {"euler", Sampler::euler, 0, false},
      {"piflow", Sampler::piflow, 0, false},
      {"res_multistep", Sampler::res_multistep, 1, false},
      {"er_sde", Sampler::er_sde, 2, true},
      {"euler_ancestral", Sampler::euler_ancestral, 0, true},
      {"dpmpp_2m", Sampler::dpmpp_2m, 1, false},
      {"dpmpp_2m_sde", Sampler::dpmpp_2m_sde, 1, true},
      {"dpmpp_3m_sde", Sampler::dpmpp_3m_sde, 2, true},
  };
  const std::vector<float> six_zero{1.0f, 0.8f, 0.6f, 0.4f, 0.2f, 0.1f, 0.0f};
  const std::vector<float> one_zero{1.0f, 0.0f};
  const std::vector<float> one_nonzero{1.0f, 0.5f};
  const std::vector<float> two_nonzero{1.0f, 0.6f, 0.3f};
  for (const TraitCase& tc : cases) {
    check::require(h3::parse::named("sampler", tc.name, sampler_names) == tc.sampler,
                   std::string("parse failed for ") + tc.name);
    check::require(h3::parse::name_of(sampler_names, tc.sampler) == tc.name,
                   std::string("name_of failed for ") + tc.name);
    check::require(history_count(tc.sampler) == tc.hist, std::string("history_count mismatch for ") + tc.name);
    check::require(needs_step_noise(tc.sampler) == tc.noise, std::string("needs_step_noise mismatch for ") + tc.name);
    check::require(noise_count(tc.sampler, six_zero) == (tc.noise ? 5 : 0),
                   std::string("noise_count(six_zero) mismatch for ") + tc.name);
    check::require(noise_count(tc.sampler, one_zero) == 0,
                   std::string("noise_count(one_zero) mismatch for ") + tc.name);
    check::require(noise_count(tc.sampler, one_nonzero) == (tc.noise ? 1 : 0),
                   std::string("noise_count(one_nonzero) mismatch for ") + tc.name);
    check::require(noise_count(tc.sampler, two_nonzero) == (tc.noise ? 2 : 0),
                   std::string("noise_count(two_nonzero) mismatch for ") + tc.name);
  }
  const std::string refused = check::error_of([] { h3::parse::named("sampler", "heun", sampler_names); });
  check::require(refused.find("heun") != std::string::npos && refused.find("er_sde") != std::string::npos,
                 "unknown sampler error must list known samplers: " + refused);
  check::require(!check::error_of([] { h3::parse::named("sampler", "", sampler_names); }).empty(), "empty sampler must throw");
  const std::vector<float> too_short{1.0f}, nan_end{1.0f, std::numeric_limits<float>::quiet_NaN()};
  check::require(!check::error_of([&] { (void)noise_count(Sampler::lcm, too_short); }).empty(),
                 "noise_count with < 2 sigmas must throw");
  check::require(!check::error_of([&] { (void)noise_count(Sampler::lcm, nan_end); }).empty(),
                 "noise_count with NaN terminal sigma must throw");
}

void check_comfy_golden() {
  const std::vector<float> sigs = make_shifted_sigmas(5, 3.f);
  struct Golden {
    Sampler sampler;
    int step;
    StepCoeffs want;
  };
  const Golden rows[] = {
      {Sampler::er_sde, 0, {4.529652079e-09f, 7.692301273e-02f, 0.f, 0.f, 9.230769873e-01f}},
      {Sampler::er_sde, 1, {7.200840408e-01f, 1.264481248e-01f, -2.097138323e-05f, 0.f, 4.770793280e-01f}},
      {Sampler::er_sde, 2, {7.387347995e-01f, 2.410316056e-01f, -4.201371485e-02f, 6.524000181e-10f, 2.812857749e-01f}},
      {Sampler::er_sde, 3, {5.986795694e-01f, 5.059764012e-01f, -1.379981224e-01f, 3.890414014e-03f, 1.561311750e-01f}},
      {Sampler::euler_ancestral, 0, {4.430769699e-01f, 7.692301273e-02f, 0.f, 0.f, 8.097863441e-01f}},
      {Sampler::euler_ancestral, 1, {5.198221057e-01f, 1.418319048e-01f, 0.f, 0.f, 6.627058634e-01f}},
      {Sampler::euler_ancestral, 2, {4.844845291e-01f, 2.452452146e-01f, 0.f, 0.f, 5.360171089e-01f}},
      {Sampler::euler_ancestral, 3, {3.259557634e-01f, 4.627766227e-01f, 0.f, 0.f, 3.693948239e-01f}},
      {Sampler::dpmpp_2m, 0, {9.230769873e-01f, 7.692301273e-02f, 0.f, 0.f, 0.f}},
      {Sampler::dpmpp_2m, 1, {8.863635689e-01f, 1.992641853e-01f, -8.562775417e-02f, 0.f, 0.f}},
      {Sampler::dpmpp_2m, 2, {8.148148445e-01f, 3.423827311e-01f, -1.571975756e-01f, 0.f, 0.f}},
      {Sampler::dpmpp_2m, 3, {6.428571748e-01f, 7.424009133e-01f, -3.852580881e-01f, 0.f, 0.f}},
      {Sampler::dpmpp_2m_sde, 0, {3.692803657e-04f, 7.692300042e-02f, 0.f, 0.f, 9.230769134e-01f}},
      {Sampler::dpmpp_2m_sde, 1, {3.323860257e-01f, 1.660440101e-01f, -9.793957362e-03f, 0.f, 7.584749570e-01f}},
      {Sampler::dpmpp_2m_sde, 2, {3.621399765e-01f, 3.780671430e-01f, -1.105774635e-01f, 0.f, 5.972042770e-01f}},
      {Sampler::dpmpp_2m_sde, 3, {2.410714525e-01f, 7.880496187e-01f, -2.969782274e-01f, 0.f, 3.972963759e-01f}},
      {Sampler::dpmpp_3m_sde, 0, {3.692803657e-04f, 7.692300042e-02f, 0.f, 0.f, 9.230769134e-01f}},
      {Sampler::dpmpp_3m_sde, 1, {3.323860257e-01f, 1.690578805e-01f, -1.280782777e-02f, 0.f, 7.584749570e-01f}},
      {Sampler::dpmpp_3m_sde, 2, {3.621399765e-01f, 4.270187758e-01f, -1.620733090e-01f, 2.544212655e-03f, 5.972042770e-01f}},
      {Sampler::dpmpp_3m_sde, 3, {2.410714525e-01f, 1.136003804e+00f, -8.570557747e-01f, 2.121233621e-01f, 3.972963759e-01f}},
  };
  for (const Golden& g : rows) {
    const StepCoeffs got = step_coeffs(g.sampler, sigs, g.step, 3.f);
    check_close("c_x", got.c_x, g.want.c_x, 1e-6f);
    check_close("w0", got.w0, g.want.w0, 1e-6f);
    check_close("w1", got.w1, g.want.w1, 1e-6f);
    check_close("w2", got.w2, g.want.w2, 1e-6f);
    check_close("c_eps", got.c_eps, g.want.c_eps, 1e-6f);
  }
}

void check_schedules_and_invariants() {
  struct Schedule {
    const char* name;
    std::vector<float> sigmas;
    float shift;
  };
  const Schedule schedules[] = {
      {"shift12_25", make_shifted_sigmas(25, 12.f), 12.f},
      {"shift3_25", make_shifted_sigmas(25, 3.f), 3.f},
      {"shift1_25", make_shifted_sigmas(25, 1.f), 1.f},
      {"pdd_6", {1.0f, 0.972973f, 0.923077f, 0.8f, 0.571429f, 0.333333f, 0.0f}, 12.f},
      {"one_step", {1.0f, 0.0f}, 12.f},
      {"tight_custom", {1.0f, 0.999995f, 0.5f, 0.0f}, 1.f},
  };
  for (const Schedule& sc : schedules) {
    const int steps = int(sc.sigmas.size()) - 1;
    for (const auto& [name, smp] : sampler_names) {
      for (int i = 0; i < steps; ++i) {
        const StepCoeffs c = step_coeffs(smp, sc.sigmas, i, sc.shift);
        check::require(std::isfinite(c.c_x) && std::isfinite(c.w0) && std::isfinite(c.w1) &&
                           std::isfinite(c.w2) && std::isfinite(c.c_eps),
                       std::string("non-finite coeffs for ") + std::string(name) + " on " + sc.name);
        if (history_count(smp) < 1 || i < 1) check::require(c.w1 == 0.f, "w1 must be zero when unused");
        if (history_count(smp) < 2 || i < 2) check::require(c.w2 == 0.f, "w2 must be zero when unused");
        if (!needs_step_noise(smp)) check::require(c.c_eps == 0.f, "c_eps must be zero for deterministic sampler");

        const double st = double(sc.sigmas[i + 1]);
        if (st <= 0.0) {
          check::require(c.c_x == 0.f && c.w0 == 1.f && c.w1 == 0.f && c.w2 == 0.f && c.c_eps == 0.f,
                         "terminal step must output pure denoised x0");
        } else if (smp == Sampler::lcm) {
          check_close("lcm w0", c.w0, float(1.0 - st), 1e-6f);
          check_close("lcm c_eps", c.c_eps, float(st), 1e-6f);
          check::require(c.c_x == 0.f, "lcm c_x must be 0");
        } else {
          const double si = uses_snr_offset(smp) ? eff_sigma(sc.sigmas, i, sc.shift) : double(sc.sigmas[i]);
          const double sig_sum = double(c.c_x) * (1.0 - si) + double(c.w0) + double(c.w1) + double(c.w2);
          check::require(std::fabs(sig_sum - (1.0 - st)) < 1e-5,
                         std::string("signal preservation failed for ") + std::string(name) + " on " + sc.name);
          const double noise_std = std::hypot(double(c.c_x) * si, double(c.c_eps));
          check::require(std::fabs(noise_std - st) < 1e-5,
                         std::string("noise std preservation failed for ") + std::string(name) + " on " + sc.name);
        }
      }
      check::require(sc.sigmas.front() == 1.0f, "step_coeffs must not mutate sigmas[0]");
    }
  }
  const std::vector<float> one{1.0f}, pair{1.0f, 0.0f}, over1{1.5f, 0.5f, 0.0f}, inc{0.5f, 0.6f, 0.0f};
  check::require(!check::error_of([&] { (void)step_coeffs(Sampler::er_sde, one, 0, 12.f); }).empty(), "single-element sigmas must throw");
  check::require(!check::error_of([&] { (void)step_coeffs(Sampler::er_sde, pair, 1, 12.f); }).empty(), "out-of-range step must throw");
  check::require(!check::error_of([&] { (void)step_coeffs(Sampler::er_sde, over1, 0, 12.f); }).empty(), "sigma > 1 must throw");
  check::require(!check::error_of([&] { (void)step_coeffs(Sampler::euler_ancestral, inc, 0, 12.f); }).empty(), "increasing euler_ancestral sigmas must throw");

  const float nan_f = std::numeric_limits<float>::quiet_NaN();
  const float inf_f = std::numeric_limits<float>::infinity();
  const std::vector<float> bad_s_nan{nan_f, 0.5f}, bad_t_nan{0.8f, nan_f};
  const std::vector<float> bad_s_inf{inf_f, 0.5f}, bad_t_inf{0.8f, inf_f}, bad_t_ninf{0.8f, -inf_f};
  for (const auto& [name, smp] : sampler_names) {
    check::require(!check::error_of([&] { (void)step_coeffs(smp, bad_s_nan, 0, 3.f); }).empty(),
                   std::string("NaN sigma_s must throw for ") + std::string(name));
    check::require(!check::error_of([&] { (void)step_coeffs(smp, bad_t_nan, 0, 3.f); }).empty(),
                   std::string("NaN sigma_t must throw for ") + std::string(name));
    check::require(!check::error_of([&] { (void)step_coeffs(smp, bad_s_inf, 0, 3.f); }).empty(),
                   std::string("+inf sigma_s must throw for ") + std::string(name));
    check::require(!check::error_of([&] { (void)step_coeffs(smp, bad_t_inf, 0, 3.f); }).empty(),
                   std::string("+inf sigma_t must throw for ") + std::string(name));
    check::require(!check::error_of([&] { (void)step_coeffs(smp, bad_t_ninf, 0, 3.f); }).empty(),
                   std::string("-inf sigma_t must throw for ") + std::string(name));
  }
  const std::vector<float> non_mono_hist{0.9f, 1.0f, 0.7f, 0.5f, 0.25f};
  check::require(!check::error_of([&] { (void)step_coeffs(Sampler::dpmpp_3m_sde, non_mono_hist, 3, 3.f); }).empty(),
                 "dpmpp_3m_sde must reject sigmas[step - 2] == 1.f");
  const std::vector<float> er_hist_over1{1.5f, 0.7f, 0.5f, 0.0f};
  check::require(!check::error_of([&] { (void)step_coeffs(Sampler::er_sde, er_hist_over1, 1, 3.f); }).empty(),
                 "er_sde must reject sigmas[step - 1] > 1.f");
  const std::vector<float> er_hist2_over1{1.5f, 0.8f, 0.6f, 0.4f};
  check::require(!check::error_of([&] { (void)step_coeffs(Sampler::er_sde, er_hist2_over1, 2, 3.f); }).empty(),
                 "er_sde must reject sigmas[step - 2] > 1.f");
}

void check_bf16_zero_scratch_ctx() {
  Model model;
  model.profile.precision.weights = h3::linear::Format::bf16;
  model.profile.precision.linear = h3::linear::Path::base;
  const detail::DitScratchBytes sc = detail::measure_dit_scratch(model, 64, 16, 0, h3::plan::Settings{}, 0);
  check::require(sc.out_scratch == 0, "BF16 DiT without branch LoRA must measure 0 out_scratch bytes");
  alignas(256) std::byte floor_buf[256]{};
  h3::nn::Ctx ok = h3::nn::Ctx::over(floor_buf, sc.out_scratch, nullptr);
  check::require(!ok.is_measuring(), "non-null 256 B floor buffer with 0 limit must not be measuring");
  check::require(!check::error_of([&] { (void)h3::nn::Ctx::over(nullptr, sc.out_scratch, nullptr); }).empty(),
                 "null scratch buffer must still throw in nn::Ctx::over");
}


void run() {
  check_names_and_traits();
  check_comfy_golden();
  check_schedules_and_invariants();
  check_bf16_zero_scratch_ctx();
}

}

namespace capability_tests {

using namespace h3;

struct TempFiles {
  fs::path dir;
  explicit TempFiles(const std::string& tag)
      : dir(fs::temp_directory_path() / (tag + "_" + std::to_string(os::process_id()))) {
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
  }
  ~TempFiles() noexcept {
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
};

engine::Options parse_eng(std::initializer_list<std::string_view> pairs, engine::Options base = {}) {
  std::vector<std::string_view> v(pairs);
  return engine::parse(v, std::move(base));
}

const engine::Family* find_h3_family() {
  for (const engine::Family& f : engine::families()) {
    if (std::string_view(f.name) == "h3") return &f;
  }
  return nullptr;
}


void run() {
  const engine::Family* h3_fam = find_h3_family();
  require(h3_fam != nullptr && h3_fam->validate != nullptr, "h3 family registered with validate");

  const engine::Options univ = parse_eng({
      "checkpoint=model.safetensors",
      "steps=20",
      "cfg=0.5",
      "prompt-neg=blurry",
      "sampler=flowmatch",
      "vram-budget=12gb",
      "quant=dit=nvfp4",
      "quant=text=bf16",
      "lora=a.safetensors:0.8:branch",
  });
  require(univ.checkpoint == "model.safetensors" && univ.steps == 20, "checkpoint and steps");
  require(std::fabs(univ.cfg_scale - 0.5f) < 1e-6f && univ.has_explicit_cfg, "cfg=0.5 is NOT clamped");
  require(std::fabs(parse_eng({"cfg=1.0"}).cfg_scale - 1.0f) < 1e-6f, "cfg=1.0 is NOT clamped");
  require(univ.prompt_neg == "blurry" && univ.sampler_name == "flowmatch" && univ.has_explicit_sampler,
          "engine::parse accepts arbitrary sampler identifiers");
  require(univ.vram_budget_bytes == (std::size_t(12) << 30), "vram-budget=12gb");
  require(univ.overrides.weights == linear::Format::nvfp4, "quant=dit=nvfp4");
  require(univ.text_quant == "bf16" && univ.has_explicit_text_quant, "quant=text=bf16");
  require(univ.loras.size() == 1 && univ.loras[0].path == "a.safetensors" &&
              std::fabs(univ.loras[0].strength - 0.8f) < 1e-6f && univ.loras[0].apply == lora::Apply::branch,
          "branch lora parsed into opts.loras");
  require(univ.extra.empty(), "universal flags do not spill into opts.extra");

  const std::string bad_sampler = check::error_of([&] { h3_fam->validate(parse_eng({"sampler=flowmatch"})); });
  require(bad_sampler.find("sampler") != std::string::npos,
          "H3 validate rejects sampler=flowmatch: " + bad_sampler);

  const engine::Options with_h3 = parse_eng({
      "canvas=a.png",
      "mask=m.png",
      "denoise=0.7",
      "knots=1,0.5,0",
      "spark=on",
      "quant=vae-video-dec=int8",
      "lora=r.safetensors:0.5:ref",
  });
  const std::vector<std::string> expected_extra = {
      "canvas=a.png",
      "mask=m.png",
      "denoise=0.7",
      "knots=1,0.5,0",
      "spark=on",
      "quant=vae-video-dec=int8",
      "lora=r.safetensors:0.5:ref",
  };
  require(with_h3.extra == expected_extra, "H3-only options forwarded verbatim into opts.extra");

  TempFiles tmp("tela_cap_test");
  const fs::path dummy_ckpt = tmp.dir / "dummy_ckpt.safetensors";
  const fs::path dummy_ref_lora = tmp.dir / "r.safetensors";
  const fs::path dummy_canvas = tmp.dir / "a.png";
  const fs::path dummy_mask = tmp.dir / "m.png";
  { std::ofstream(dummy_ckpt) << "x"; }
  { std::ofstream(dummy_ref_lora) << "x"; }
  { std::ofstream(dummy_canvas) << "x"; }
  { std::ofstream(dummy_mask) << "x"; }
  const std::string ckpt_arg = "checkpoint=" + dummy_ckpt.string();
  const std::string models_arg = "models=" + tmp.dir.string();
  const std::string canvas_arg = "canvas=" + dummy_canvas.string();
  const std::string mask_arg = "mask=" + dummy_mask.string();
  const std::string ref_lora_arg = "lora=" + dummy_ref_lora.string() + ":0.5:ref";
  const engine::Options valid_h3 = parse_eng({
      ckpt_arg,
      models_arg,
      canvas_arg,
      mask_arg,
      "denoise=0.7",
      "knots=1,0.5,0",
      "spark=on",
      "quant=vae-video-dec=int8",
      ref_lora_arg,
  });
  const std::string valid_err = check::error_of([&] { h3_fam->validate(valid_h3); });
  require(valid_err.empty(), "H3 validate accepts all H3 flags, got: " + valid_err);

  const engine::Options bogus = parse_eng({"bogus-flag=1"});
  const std::string bogus_err = check::error_of([&] { h3_fam->validate(bogus); });
  require(bogus_err.find("bogus-flag") != std::string::npos,
          "H3 validate rejects unknown key bogus-flag: " + bogus_err);

  const fs::path preset_file =
      fs::temp_directory_path() / ("tela_cap_preset_" + std::to_string(os::process_id()) + ".txt");
  {
    std::ofstream out(preset_file);
    out << "checkpoint=mixed.safetensors\nsteps=8\ncfg=2.5\nspark=on\nknots=1,0.5,0\n";
  }
  const std::string preset_arg = "preset=" + preset_file.string();
  const engine::Options mixed = parse_eng({preset_arg});
  std::error_code ec;
  fs::remove(preset_file, ec);

  require(mixed.checkpoint == "mixed.safetensors" && mixed.steps == 8 &&
              std::fabs(mixed.cfg_scale - 2.5f) < 1e-6f &&
              mixed.extra == std::vector<std::string>({"spark=on", "knots=1,0.5,0"}),
          "preset splits universal and family options cleanly");

  const engine::Options cleared = parse_eng({"reset=on"}, mixed);
  require(cleared.has_reset && cleared.checkpoint.empty() && cleared.steps == 0 &&
              cleared.cfg_scale == 0.f && cleared.extra.empty(),
          "reset=on clears both universal options and opts.extra");
}


}

namespace {

void write_raw_latent(const fs::path& file, h3::Dtype dtype, std::vector<std::int64_t> shape, std::size_t elems) {
  const std::size_t width = dtype == h3::Dtype::f32 ? 4 : 2;
  std::vector<std::byte> bytes(elems * width, std::byte{0});
  if (dtype == h3::Dtype::bf16) {
    for (std::size_t i = 0; i < elems; ++i) bytes[2 * i + 1] = std::byte{0x3f}, bytes[2 * i] = std::byte{0x80};
  }
  const h3::TensorView view{dtype, std::move(shape), bytes.data(), bytes.size()};
  h3::write_safetensors(file, std::vector<std::pair<std::string, h3::TensorView>>{{"video", view}});
}

void test_init_latent_and_skip_decode() {
  namespace h3m = h3::models::h3;
  require(!parse({}).is_skip_decode && parse({}).init_latent.empty(), "init-latent and skip-decode default off");
  require(parse({"skip-decode=on"}).is_skip_decode && parse({"skip-decode=true"}).is_skip_decode, "skip-decode=on|true");
  require(!parse({"skip-decode=off"}, parse({"skip-decode=on"})).is_skip_decode, "skip-decode=off clears");
  expect_rejected("skip-decode=maybe", "skip-decode");
  const model::Options with_latent = parse({"init-latent=pass1.safetensors"});
  require(with_latent.init_latent == "pass1.safetensors", "init-latent parses a path");
  require(parse({"init-latent=none"}, with_latent).init_latent.empty(), "init-latent=none clears");

  check::ScratchDir scratch("engine_options_init_latent");
  const fs::path f32_5d = scratch.dir / "f32_5d.safetensors";
  std::vector<float> latent(std::size_t(24) * 2 * 4 * 6);
  for (std::size_t i = 0; i < latent.size(); ++i) latent[i] = float(i) * 0.25f;
  engine::write_latent(f32_5d, latent, 24, 2, 4, 6);
  const engine::Latent back = engine::read_latent(f32_5d);
  require(back.c == 24 && back.t == 2 && back.h == 4 && back.w == 6 && back.data == latent, "latent f32 [1,C,T,H,W] round trip");
  require(h3::Safetensors(f32_5d).at("video").shape == std::vector<std::int64_t>({1, 24, 2, 4, 6}), "latent is saved as [1, C, T, H, W]");

  const fs::path f32_4d = scratch.dir / "f32_4d.safetensors", bf16_5d = scratch.dir / "bf16_5d.safetensors",
                 f16_4d = scratch.dir / "f16_4d.safetensors";
  write_raw_latent(f32_4d, h3::Dtype::f32, {24, 2, 4, 6}, latent.size());
  write_raw_latent(bf16_5d, h3::Dtype::bf16, {1, 24, 2, 4, 6}, latent.size());
  write_raw_latent(f16_4d, h3::Dtype::f16, {24, 2, 4, 6}, latent.size());
  require(engine::read_latent(f32_4d).data.size() == latent.size(), "latent f32 [C,T,H,W] loads");
  const engine::Latent bf = engine::read_latent(bf16_5d);
  require(bf.data.size() == latent.size() && bf.data.front() == 1.f, "latent bf16 [1,C,T,H,W] converts to float32");
  require(engine::read_latent(f16_4d).data.size() == latent.size(), "latent f16 [C,T,H,W] loads");

  const fs::path batch2 = scratch.dir / "batch2.safetensors", rank3 = scratch.dir / "rank3.safetensors",
                 chan16 = scratch.dir / "chan16.safetensors", odd = scratch.dir / "odd.safetensors";
  write_raw_latent(batch2, h3::Dtype::f32, {2, 24, 1, 2, 2}, std::size_t(2) * 24 * 4);
  write_raw_latent(rank3, h3::Dtype::f32, {24, 4, 6}, std::size_t(24) * 4 * 6);
  write_raw_latent(chan16, h3::Dtype::f32, {16, 2, 4, 6}, std::size_t(16) * 2 * 4 * 6);
  write_raw_latent(odd, h3::Dtype::f32, {24, 2, 3, 6}, std::size_t(24) * 2 * 3 * 6);
  require(!check::error_of([&] { engine::read_latent(batch2); }).empty(), "latent batch > 1 is rejected");
  require(!check::error_of([&] { engine::read_latent(rank3); }).empty(), "latent rank 3 is rejected");
  require(!check::error_of([&] { engine::read_latent(scratch.dir / "missing.safetensors"); }).empty(), "missing latent file is rejected");

  h3_inputs eff{};
  h3m::CanvasState canvas;
  h3m::load_init_latent(f32_5d, eff, canvas);
  require(canvas.active && canvas.encoded.t == 2 && canvas.encoded.h == 4 && canvas.encoded.w == 6 &&
              canvas.encoded.latent == latent && canvas.width == 96 && canvas.height == 64 &&
              canvas.frames == h3::vae::Decoder::output_frames(2) && eff.width == 96 && eff.height == 64 &&
              eff.frames == canvas.frames,
          "init latent fills the canvas and the output size");
  const auto load_error = [&](const fs::path& file, int width = 0, int height = 0, int frames = 0) {
    h3_inputs in{};
    in.width = width, in.height = height, in.frames = frames;
    h3m::CanvasState c;
    return check::error_of([&] { h3m::load_init_latent(file, in, c); });
  };
  require(load_error(f32_5d, 96, 64).empty() && load_error(f32_5d, 0, 0, canvas.frames).empty(), "matching size and frames pass");
  require(load_error(f32_5d, 128, 64).find("init-latent") != std::string::npos, "a mismatched size is rejected");
  require(load_error(f32_5d, 0, 0, 1).find("init-latent") != std::string::npos, "frames=1 against a 5-frame latent is rejected");
  require(load_error(f32_5d, 0, 0, 22).find("init-latent") != std::string::npos, "a multi-frame mismatch (22) is rejected");
  require(load_error(f32_5d, 0, 0, -1).find("init-latent") != std::string::npos, "negative frames are rejected");
  require(load_error(chan16).find("channels") != std::string::npos, "16 channels are rejected");
  require(load_error(odd).find("init-latent") != std::string::npos, "an odd latent height is rejected");

  const std::string latent_arg = "init-latent=" + f32_5d.string();
  require(check::error_of([&] { h3m::check_canvas_options(parse({latent_arg})); }).empty(), "init-latent alone passes");
  require(check::error_of([&] { h3m::check_canvas_options(parse({latent_arg, "denoise=0.8"})); }).empty(),
          "init-latent allows --denoise < 1.0");
  require(check::error_of([&] { h3m::check_canvas_options(parse({latent_arg, "canvas=c.png"})); }).find("canvas") != std::string::npos,
          "init-latent + canvas is rejected");
  require(check::error_of([&] { h3m::check_canvas_options(parse({latent_arg, "mask=m.png"})); }).find("mask") != std::string::npos,
          "init-latent + mask is rejected");
  require(check::error_of([&] { h3m::check_canvas_options(parse({latent_arg, "facefix=on"})); }).find("facefix") != std::string::npos,
          "init-latent + facefix is rejected");
  require(!check::error_of([&] { h3m::check_canvas_options(parse({"init-latent=" + (scratch.dir / "nope.safetensors").string()})); }).empty(),
          "a missing init latent file is rejected");

  model::Options a, b;
  a.checkpoint = b.checkpoint = "base.safetensors";
  b.init_latent = "x.safetensors", b.is_skip_decode = true;
  const gpu::Precision w8a8{.weights = linear::Format::int8, .linear = linear::Path::base};
  const std::vector<lora::File> no_loras;
  require(!model::needs_weight_reload(true, a, b, w8a8, w8a8, no_loras, no_loras),
          "init-latent and skip-decode are per-render and never reload weights");
}

void test_spectral_trace() {
  namespace spec = h3::model::spectral;
  const model::Options defaults = parse({});
  require(defaults.spectral.mode == spec::Mode::off && !defaults.spectral.active(), "spectral defaults off");
  require(defaults.spectral.delta == 0.01f && defaults.spectral.min_scale == 0.f && defaults.spectral.schedule_spec.empty(),
          "spectral delta, min-scale and schedule defaults");
  require(parse({"spectral=off"}).spectral.mode == spec::Mode::off, "spectral=off");
  require(parse({"spectral=on"}).spectral.mode == spec::Mode::online, "spectral=on maps to online");
  require(parse({"spectral=ON"}).spectral.mode == spec::Mode::online, "spectral is case-insensitive");
  require(parse({"spectral=off"}, parse({"spectral=on"})).spectral.mode == spec::Mode::off, "spectral=off clears");
  const model::Options with_delta = parse({"spectral=on:0.05"});
  require(with_delta.spectral.mode == spec::Mode::online && with_delta.spectral.delta == 0.05f && with_delta.spectral.min_scale == 0.f,
          "spectral=on:<delta> parses the delta");
  const model::Options with_scale = parse({"spectral=on:0.02:0.5"});
  require(with_scale.spectral.delta == 0.02f && with_scale.spectral.min_scale == 0.5f, "spectral=on:<delta>:<min_scale> parses both");
  require(parse({"spectral=on:0.01:0"}).spectral.min_scale == 0.f && parse({"spectral=on:0.01:1"}).spectral.min_scale == 1.f,
          "spectral min_scale accepts 0 (auto) and 1");
  const model::Options fixed = parse({"spectral=fixed:30x54@0,38x68@1"});
  require(fixed.spectral.mode == spec::Mode::fixed && fixed.spectral.schedule_spec == "30x54@0,38x68@1",
          "spectral=fixed:<schedule> keeps the schedule verbatim");
  require(parse({"spectral=fixed:0.65@0,1.0@2"}).spectral.schedule_spec == "0.65@0,1.0@2", "fixed accepts scale@step");
  const model::Options serve_base = parse({"spectral=fixed:0.65@0,1.0@2"});
  for (const char* mode : {"spectral=off", "spectral=on"}) {
    const model::Options next = parse({mode}, serve_base);
    require(next.spectral.schedule_spec.empty() && check::error_of([&] { model::check_spectral(next); }).empty(),
            std::string(mode) + " replaces the inherited serve schedule");
  }
  for (const char* bad : {"spectral=maybe", "spectral=", "spectral=on:", "spectral=off:1", "spectral=fixed", "spectral=fixed:",
                          "spectral=on:0", "spectral=on:1", "spectral=on:-0.1", "spectral=on:nan", "spectral=on:abc",
                          "spectral=on:0.01:-0.1", "spectral=on:0.01:1.5", "spectral=on:0.01:nan", "spectral=on:0.01:x",
                          "spectral=on:0.01:0.5:0.5"})
    expect_rejected(bad, "spectral");

  const auto checked = [](std::vector<std::string_view> pairs) {
    return check::error_of([&] { model::check_spectral(parse(std::move(pairs))); });
  };
  require(checked({}).empty() && checked({"spectral=on"}).empty(), "off and on pass the spectral check");
  require(checked({"spectral=fixed:0.65@0,1.0@2"}).empty(), "fixed with a schedule passes");
  for (const std::string sampler : {"lcm", "euler", "piflow", "res_multistep", "dpmpp_2m"}) {
    const std::string pair = "sampler=" + sampler;
    require(checked({"spectral=on", pair}).empty(), "spectral allows sampler " + sampler);
  }
  for (const std::string sampler : {"er_sde", "euler_ancestral", "dpmpp_2m_sde", "dpmpp_3m_sde"}) {
    const std::string pair = "sampler=" + sampler;
    require(checked({"spectral=on", pair}).find("sampler") != std::string::npos, "spectral rejects sampler " + sampler);
  }
  require(checked({"spectral=on", "window-frames=17"}).find("window-frames") != std::string::npos, "spectral + windowed is rejected");
  require(checked({"spectral=on", "remake=on"}).find("remake") != std::string::npos, "spectral + remake is rejected");
  require(checked({"spectral=on", "diff-diffusion=on"}).find("diff-diffusion") != std::string::npos,
          "spectral + diff-diffusion on is rejected");
  require(checked({"spectral=on", "diff-diffusion=auto"}).empty() && checked({"spectral=on", "diff-diffusion=off"}).empty(),
          "spectral allows diff-diffusion auto and off");
  require(checked({"spectral=on", "canvas=c.png"}).find("canvas") != std::string::npos, "spectral + canvas is rejected");
  require(checked({"spectral=on", "mask=m.png"}).find("mask") != std::string::npos, "spectral + mask is rejected");
  require(checked({"spectral=on", "facefix=on"}).find("facefix") != std::string::npos, "spectral + facefix is rejected");
  require(checked({"spectral=on", "init-latent=l.safetensors"}).find("init-latent") != std::string::npos,
          "spectral + init-latent is rejected");
  require(checked({"spectral=on", "keyframe-until=0.5"}).find("keyframe-until") != std::string::npos,
          "spectral + keyframe-until is rejected");
  require(checked({"window-frames=17", "remake=on", "canvas=c.png"}).empty(), "the spectral conflicts apply only when spectral is on");

  model::Options a, b;
  b.spectral.mode = spec::Mode::online, b.spectral.delta = 0.05f;
  const gpu::Precision w8a8{.weights = linear::Format::int8, .linear = linear::Path::base};
  const std::vector<lora::File> no_loras;
  require(!model::needs_weight_reload(true, a, b, w8a8, w8a8, no_loras, no_loras), "spectral options never reload weights");
}

}

int main() {
  return check::run("engine_options", [] {
    sampler_tests::run();
    capability_tests::run();
    test_init_latent_and_skip_decode();
    test_spectral_trace();
    const fs::path preset = fs::path(__FILE__).parent_path() / "../../presets/default.txt";
    const model::Options base{}, loaded = parse({"preset=" + preset.string()});
    require(loaded.checkpoint == "Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors", "preset checkpoint");
    require(loaded.loras.size() == 1 && loaded.loras[0].path == "pika_h3_flex_ref2va_v1_bf16.safetensors" && loaded.loras[0].strength == 1.f,
            "preset loras, in order");
    require((loaded.pack.knots == std::vector<float>{1.0f, 0.972973f, 0.923077f, 0.8f, 0.571429f, 0.333333f, 0.0f}), "preset knots");
    require(loaded.attention.variant == plan::Variant::spark, "preset turns Spark on");
    const plan::Settings plan_defaults;
    require(loaded.models == base.models && loaded.device == 0 && loaded.loras[0].apply == lora::Apply::fold &&
                !loaded.overrides.weights && !loaded.overrides.linear &&
                !loaded.overrides.dense && !loaded.overrides.sparse && !loaded.overrides.residency,
            "preset leaves models, device and the overrides alone");
    require(loaded.pack.sampler == base.pack.sampler && loaded.pack.shift_video == base.pack.shift_video &&
                loaded.pack.shift_audio == base.pack.shift_audio && loaded.pack.megapixels == base.pack.megapixels &&
                loaded.pack.guide_megapixels == base.pack.guide_megapixels && !loaded.pack.sheet_megapixels &&
                loaded.attention.warmup == plan_defaults.warmup && loaded.attention.min_rows == plan_defaults.min_rows &&
                loaded.attention.topk == plan_defaults.topk && loaded.attention.tau == plan_defaults.tau &&
                loaded.attention.reuse_blocks == plan_defaults.reuse_blocks,
            "preset leaves the pack and plan settings at their defaults");
    require(base.attention.variant == plan::Variant::dense, "without the preset attention is dense");
    require(base.pack.guide_megapixels == 0.23 && !base.pack.sheet_megapixels, "default guide and sheet megapixels");
    require(base.text_encoder == "qwen3vl_32b_minimax_h3_int8_convrot.safetensors" &&
                base.video_vae == "minimax_h3_video_vae_fp16.safetensors" &&
                base.video_vae_decode == "minimax_h3_video_vae_int8_convrot.safetensors" &&
                base.audio_vae == "minimax_h3_audio_vae_fp32.safetensors" && base.tokenizer.empty() && base.is_cache,
            "default codec filenames and cache=on");
    const model::Options codecs = parse({"text-encoder=te.safetensors", "video-vae=enc.safetensors",
                                          "video-vae-decode=dec.safetensors", "audio-vae=aud.safetensors",
                                          "tokenizer=/tmp/tok", "encode-cache=off"});
    require(codecs.text_encoder == "te.safetensors" && codecs.video_vae == "enc.safetensors" &&
                codecs.video_vae_decode == "dec.safetensors" && codecs.audio_vae == "aud.safetensors" &&
                codecs.tokenizer == "/tmp/tok" && !codecs.is_cache,
            "codec path overrides and encode-cache=off");
    expect_rejected("text-encoder=", "text-encoder");
    expect_rejected("video-vae=", "video-vae");
    expect_rejected("video-vae-decode=", "video-vae-decode");
    expect_rejected("audio-vae=", "audio-vae");
    expect_rejected("tokenizer=", "tokenizer");
    expect_rejected("cache=off", "cache");
    require(!parse({"encode_cache=off"}).is_cache && !parse({"encode-cache=0"}).is_cache &&
                parse({"encode_cache=off", "encode-cache=on"}).is_cache &&
                parse({"encode_cache=off", "encode_cache=1"}).is_cache &&
                parse({"encode_cache=off", "encode_cache"}).is_cache,
            "encode-cache toggles on and off (accepts underscore key normalization)");
    expect_rejected("encode-cache=maybe", "encode-cache");
    require(base.is_vae_encode_int8 && loaded.is_vae_encode_int8 && engine::CodecPaths{}.is_vae_encode_int8,
            "vae-video-enc defaults to int8");
    require(base.vae_decode_precision == h3::vae::DecodePrecision::int8 &&
                loaded.vae_decode_precision == h3::vae::DecodePrecision::int8 &&
                engine::CodecPaths{}.vae_decode_precision == h3::vae::DecodePrecision::int8,
            "vae-video-dec defaults to seam-free int8");
    expect_rejected("quant=vae-video-dec=int8:tile", "vae-video-dec");
    expect_rejected("quant=vae-video-dec=int4:tile", "vae-video-dec");
    expect_rejected("quant=vae-video-dec=bf16", "vae-video-dec");

    require(!parse({"quant=vae-video-enc=fp16"}).is_vae_encode_int8 &&
                !parse({"quant=VAE-VIDEO-ENC=FP16"}).is_vae_encode_int8 &&
                parse({"quant=vae-video-enc=fp16", "quant=vae-video-enc=int8"}).is_vae_encode_int8,
            "quant=vae-video-enc toggles is_vae_encode_int8");
    const model::Options q = parse({"quant=dit=bf16", "quant=attn-dense=fp8", "quant=attn-sparse=int8",
                                     "quant=vae-video-enc=fp16", "quant=vae-video-dec=int8", "quant=text=int8"});
    require(q.overrides.weights == linear::Format::bf16 && q.overrides.dense == attn::Path::mma_fp8 &&
                q.overrides.sparse == attn::Path::mma_int8 && !q.is_vae_encode_int8 &&
                q.vae_decode_precision == h3::vae::DecodePrecision::int8 &&
                q.video_vae_decode == model::k_vae_int8_file,
            "repeatable quant=<part>=<type> sets all targets");
    const model::Options qa = parse({"quant=attn=fp8"});
    require(qa.overrides.dense == attn::Path::mma_fp8 && qa.overrides.sparse == attn::Path::mma_fp8,
            "quant=attn=fp8 sets both dense and sparse");
    const model::Options qaf4 = parse({"quant=attn=fp4"});
    require(qaf4.overrides.dense == attn::Path::mma_fp4 && qaf4.overrides.sparse == attn::Path::mma_fp4,
            "quant=attn=fp4 sets both dense and sparse");
    require(parse({"quant=attn-dense=fp4"}).overrides.dense == attn::Path::mma_fp4 &&
                parse({"quant=attn-sparse=fp4"}).overrides.sparse == attn::Path::mma_fp4,
            "quant=attn-dense=fp4 and quant=attn-sparse=fp4 parse cleanly");
    const model::Options qai = parse({"quant=attn=int8"});
    require(qai.overrides.dense == attn::Path::mma_int8 && qai.overrides.sparse == attn::Path::mma_int8,
            "quant=attn=int8 sets both dense and sparse");
    require(parse({"quant=attn-sparse=fp8", "quant=vae-video-dec=int4"}).overrides.sparse == attn::Path::mma_fp8 &&
                parse({"quant=vae-video-dec=int4"}).vae_decode_precision == h3::vae::DecodePrecision::int4 &&
                parse({"quant=vae-video-dec=int8:bf16"}).vae_decode_precision == h3::vae::DecodePrecision::int8_bf16 &&
                parse({"quant=VAE-VIDEO-DEC=INT8:BF16"}).vae_decode_precision == h3::vae::DecodePrecision::int8_bf16 &&
                parse({"quant=vae-video-dec=int8"}).vae_decode_precision == h3::vae::DecodePrecision::int8,
            "quant=attn-sparse=fp8 and quant=vae-video-dec=int8|int8:bf16|int4 parse cleanly");
    const model::Options q2 = parse({"quant=DIT=INT8", "quant=ATTN-DENSE=INT8", "quant=VAE-VIDEO-DEC=INT8"}, q);
    require(q2.overrides.weights == linear::Format::int8 && q2.overrides.dense == attn::Path::mma_int8 &&
                q2.video_vae_decode == model::k_vae_int8_file && !q2.is_vae_encode_int8,
            "incremental quant updates (h3_set path) and case-insensitivity");
    require(parse({"quant=attn-dense=f16"}).overrides.dense == attn::Path::mma_int8_f16, "quant=attn-dense=f16");
    require(parse({"quant=dit=w4a4"}).overrides.weights == linear::Format::int4 &&
                parse({"quant=DIT=W4A4"}).overrides.weights == linear::Format::int4 &&
                parse({"quant=dit=w4a8"}).overrides.weights == linear::Format::int4 &&
                parse({"quant=dit=w4a8"}).overrides.linear == linear::Path::w4a8 &&
                parse({"quant=dit=w4a8", "quant=dit=w4a4"}).overrides.linear == linear::Path::base,
            "quant=dit=w4a4 and quant=dit=w4a8 parse cleanly");
    for (const char* bad_quant : {"quant=", "quant=on", "quant=dit=", "quant==int8", "quant=dit=int8=extra",
                                  "quant=foo=int8", "quant=dit=int4", "quant=dit=fp4", "quant=dit=fp4a8", "quant=dit=nvfp4-a8",
                                  "quant=dense=fp8", "quant=sparse=fp8", "quant=vae-enc=fp16", "quant=vae-dec=int8",
                                  "quant=audio=fp32", "quant=attn=f16", "quant=vae-video-enc=fp4", "quant=vae-video-dec=fp4",
                                  "quant=vae-video-dec=fp16", "quant=dit=fp8", "quant=attn-dense=bf16",
                                  "quant=attn-sparse=f16", "quant=text=fp16"}) {
      expect_rejected(bad_quant, "quant");
    }
    require(preset_error("quant=vae-video-enc=fp16\nquant=attn-dense=int8\n").empty(), "quant works in preset files");
    {
      check::ScratchDir scratch("engine_options_quant_preset");
      const fs::path qfile = scratch.dir / "engine_options_quant_preset.txt";
      {
        std::ofstream out(qfile);
        out << "quant=vae-video-enc=fp16\nquant=attn-dense=int8\nquant=vae-video-dec=int8\n";
      }
      const model::Options qp = parse({"preset=" + qfile.string()});
      require(!qp.is_vae_encode_int8 && qp.overrides.dense == attn::Path::mma_int8 &&
                  qp.vae_decode_precision == h3::vae::DecodePrecision::int8 &&
                  qp.video_vae_decode == model::k_vae_int8_file,
              "quant lines in preset file apply cleanly");
    }
    require(parse({"step_cache=off"}).attention.step_cache == plan::StepCache::off &&
                parse({"step_cache=off"}).attention.reuse_blocks == 0,
            "step_cache=off");
    require(parse({"step-cache=reuse"}).attention.step_cache == plan::StepCache::reuse &&
                parse({"step-cache=reuse"}).attention.reuse_blocks == 30,
            "step-cache=reuse defaults reuse_blocks to 30");
    require(parse({"reuse-blocks=20", "step-cache=reuse"}).attention.reuse_blocks == 20,
            "step-cache=reuse keeps explicit reuse_blocks");
    require(parse({"step-cache=reuse", "step-cache=off"}).attention.reuse_blocks == 0,
            "step-cache=off resets reuse_blocks to 0");
    require(base.text_precision == h3::text_encoder::WeightPrecision::int8 &&
                !base.has_explicit_text_precision &&
                parse({"quant=text=int4"}).text_precision == h3::text_encoder::WeightPrecision::int4 &&
                parse({"quant=text=w4a8"}).text_precision == h3::text_encoder::WeightPrecision::w4a8 &&
                parse({"quant=text=w4a8"}).text_encoder == model::k_text_w4a8_file &&
                parse({"quant=text=nvfp4"}).text_precision == h3::text_encoder::WeightPrecision::nvfp4 &&
                parse({"quant=text=nvfp4"}).text_encoder == model::k_text_nvfp4_file &&
                parse({"quant=text=nvfp4a8"}).text_precision == h3::text_encoder::WeightPrecision::nvfp4a8 &&
                parse({"quant=text=nvfp4a8"}).text_encoder == model::k_text_nvfp4_file &&
                parse({"quant=text=bf16"}).text_precision == h3::text_encoder::WeightPrecision::bf16 &&
                parse({"quant=text=bf16"}).text_encoder == model::k_text_bf16_file &&
                !parse({"quant=text=nvfp4", "quant=text=auto"}).has_explicit_text_precision &&
                parse({"text-encoder=custom.safetensors", "quant=text=w4a8"}).text_encoder == "custom.safetensors" &&
                parse({"text-encoder=custom.safetensors", "quant=text=nvfp4"}).text_encoder == "custom.safetensors" &&
                parse({"quant=text=int4", "quant=text=int8"}).text_precision == h3::text_encoder::WeightPrecision::int8,
            "quant=text=auto|int8|int4|w4a8|nvfp4|nvfp4a8 toggles text precision and default checkpoint");
    require(base.codec_opsd.mode == engine::RefTokensMode::full && !base.codec_opsd.is_enabled, "ref-tokens defaults to full");
    {
      const model::Options c1 = parse({"ref-tokens=codec:0.5"});
      require(c1.codec_opsd.mode == engine::RefTokensMode::codec && c1.codec_opsd.is_enabled &&
                  c1.codec_opsd.video_drop == 0.5f && c1.codec_opsd.lora.empty(),
              "ref-tokens=codec:0.5 is training-free by default");
      const model::Options c2 = parse({"ref-tokens=codec:threshold"});
      require(c2.codec_opsd.mode == engine::RefTokensMode::codec && !c2.codec_opsd.video_drop.has_value(),
              "ref-tokens=codec:threshold");
      const model::Options p1 = parse({"ref-tokens=pcrg"});
      require(p1.codec_opsd.mode == engine::RefTokensMode::pcrg && p1.codec_opsd.is_enabled &&
                  p1.codec_opsd.video_drop == 0.70f && p1.codec_opsd.pcrg_sigma == 0.40f && p1.codec_opsd.lora.empty(),
              "ref-tokens=pcrg defaults drop=0.70 sigma=0.40 training-free");
      const model::Options p2 = parse({"lora=pika.safetensors:1.0", "lora=opsd.safetensors:0.5:ref", "ref-tokens=pcrg:0.6:0.35"});
      require(p2.loras.size() == 1 && p2.loras[0].path == "pika.safetensors" &&
                  p2.codec_opsd.mode == engine::RefTokensMode::pcrg && p2.codec_opsd.video_drop == 0.6f &&
                  p2.codec_opsd.pcrg_sigma == 0.35f && p2.codec_opsd.lora == "opsd.safetensors" &&
                  p2.codec_opsd.lora_strength == 0.5f,
              "lora ...:ref composes orthogonally with fold/branch loras and ref-tokens=pcrg");
      require(parse({"ref-mask=mask.png"}).codec_opsd.ref_mask == "mask.png" &&
                  parse({"ref-mask=mask.png", "ref-mask=off"}).codec_opsd.ref_mask.empty(),
              "ref-mask sets and clears path");
      require(!parse({"ref-vlm-drop=off"}).codec_opsd.is_vlm_drop &&
                  parse({"ref-vlm-drop=off", "ref-vlm-drop=on"}).codec_opsd.is_vlm_drop,
              "ref-vlm-drop toggles is_vlm_drop");
      const model::Options pf = parse({"ref-tokens=full"}, p2);
      require(pf.codec_opsd.mode == engine::RefTokensMode::full && !pf.codec_opsd.is_enabled, "ref-tokens=full disables pruning");
    }
    for (const char* bad_rt : {"ref-tokens=", "ref-tokens=bogus", "ref-tokens=full:0.5", "ref-tokens=codec:1.2",
                               "ref-tokens=codec:0", "ref-tokens=pcrg:1.0", "ref-tokens=pcrg:0.7:1.5",
                               "ref-tokens=pcrg:0.7:0.4:extra"}) {
      expect_rejected(bad_rt, "ref-tokens");
    }
    require(parse({"step-cache=tea"}).attention.step_cache == plan::StepCache::tea &&
                parse({"step_cache=taylor"}).attention.step_cache == plan::StepCache::taylor,
            "step-cache=tea and taylor parse cleanly");
    expect_rejected("step-cache=bad", "step-cache");
    require(parse({"qkv-chunk=auto"}).attention.qkv_chunk == -1 &&
                parse({"qkv-chunk=off"}).attention.qkv_chunk == 0 &&
                parse({"qkv-chunk=4096"}).attention.qkv_chunk == 4096,
            "qkv-chunk parses through engine options");
    expect_rejected("qkv-chunk=100", "qkv-chunk");
    expect_rejected("step-cache=on", "step-cache");
    {
      using engine::WindowBlend;
      using engine::WindowBlendMode;
      require(base.window_blend == WindowBlend{WindowBlendMode::auto_, -1, 0} &&
                  parse({"window-blend=pin"}).window_blend == WindowBlend{WindowBlendMode::pin, -1, 0} &&
                  parse({"window-blend=pin:full"}).window_blend == WindowBlend{WindowBlendMode::pin, -1, 0} &&
                  parse({"window-blend=pin:auto"}).window_blend == WindowBlend{WindowBlendMode::pin, -1, 0} &&
                  parse({"window-blend=pin:22"}).window_blend == WindowBlend{WindowBlendMode::pin, -1, 22} &&
                  parse({"window_blend=average"}).window_blend == WindowBlend{WindowBlendMode::average, -1, 0} &&
                  parse({"window-blend=auto"}).window_blend == WindowBlend{WindowBlendMode::auto_, -1, 0} &&
                  parse({"window-blend=warmup"}).window_blend == WindowBlend{WindowBlendMode::warmup, -1, 0} &&
                  parse({"window-blend=warmup:4"}).window_blend == WindowBlend{WindowBlendMode::warmup, 4, 0} &&
                  parse({"window-blend=warmup:4:22"}).window_blend == WindowBlend{WindowBlendMode::warmup, 4, 22} &&
                  parse({"window-blend=warmup:auto:22"}).window_blend == WindowBlend{WindowBlendMode::warmup, -1, 22} &&
                  parse({"window-blend=warmup::22"}).window_blend == WindowBlend{WindowBlendMode::warmup, -1, 22},
              "window-blend parses auto|average|pin[:carry]|warmup[:steps[:carry]]");
      const model::Options p22 = parse({"window-blend=pin:22"});
      require(parse({"window-blend=pin"}, p22).window_blend == WindowBlend{WindowBlendMode::pin, -1, 0},
              "h3_set window-blend=pin resets carry_frames from pin:22");
      const model::Options w4 = parse({"window-blend=warmup:4:22"});
      require(parse({"window-blend=auto"}, w4).window_blend == WindowBlend{WindowBlendMode::auto_, -1, 0} &&
                  parse({"reset=on"}, w4).window_blend == WindowBlend{WindowBlendMode::auto_, -1, 0},
              "h3_set window-blend=auto and reset=on converge cleanly");
      for (const char* bad_wb : {"window-blend=", "window-blend=bogus", "window-blend=average:4",
                                 "window-blend=auto:1", "window-blend=pin:3", "window-blend=pin:22:extra",
                                 "window-blend=warmup:0", "window-blend=warmup:-1", "window-blend=warmup:4:3",
                                 "window-blend=warmup:4:5:extra"}) {
        expect_rejected(bad_wb, "window-blend");
      }
    }

    const model::Options two = parse({"lora=a", "lora=b:0.5:branch"});
    require(two.loras.size() == 2 && two.loras[0].path == "a" && two.loras[0].strength == 1.f && two.loras[0].apply == lora::Apply::fold &&
                two.loras[1].path == "b" && two.loras[1].strength == 0.5f && two.loras[1].apply == lora::Apply::branch,
            "lora=a lora=b:0.5:branch gives two entries in order");
    require(parse({"lora=c:2"}, two).loras.size() == 1, "a second call with one lora line leaves one");
    require(parse({"device=1"}, two).loras.size() == 2, "a call with no lora line keeps the list");
    require(parse({"preset=" + preset.string(), "lora=c"}).loras.size() == 2, "lora lines after a preset add to its list");
    {
      const model::Options win1 = parse({R"(lora=E:\path\file.safetensors)"});
      require(win1.loras.size() == 1 && win1.loras[0].path == R"(E:\path\file.safetensors)" &&
                  win1.loras[0].strength == 1.f && win1.loras[0].apply == lora::Apply::fold,
              "Windows drive-letter lora path without strength");
      const model::Options win2 = parse({R"(lora=E:\path\file.safetensors:0.8)"});
      require(win2.loras.size() == 1 && win2.loras[0].path == R"(E:\path\file.safetensors)" &&
                  win2.loras[0].strength == 0.8f && win2.loras[0].apply == lora::Apply::fold,
              "Windows drive-letter lora path with strength");
      const model::Options win3 = parse({R"(lora=E:\path\file.safetensors:0.8:branch)"});
      require(win3.loras.size() == 1 && win3.loras[0].path == R"(E:\path\file.safetensors)" &&
                  win3.loras[0].strength == 0.8f && win3.loras[0].apply == lora::Apply::branch,
              "Windows drive-letter lora path with strength and branch");
      const model::Options win4 = parse({"lora=E:/path/file.safetensors:0.5:ref"});
      require(win4.loras.empty() && win4.codec_opsd.lora == "E:/path/file.safetensors" &&
                  win4.codec_opsd.lora_strength == 0.5f,
              "Windows drive-letter forward-slash lora path with ref mode");
      const model::Options win5 = parse({R"(lora=E:\path\file.safetensors::branch)"});
      require(win5.loras.size() == 1 && win5.loras[0].path == R"(E:\path\file.safetensors)" &&
                  win5.loras[0].strength == 1.f && win5.loras[0].apply == lora::Apply::branch,
              "Windows drive-letter lora path with empty strength and branch");
      const model::Options win6 = parse({"lora=dir:1/file.safetensors:0.7:branch"});
      require(win6.loras.size() == 1 && win6.loras[0].path == "dir:1/file.safetensors" &&
                  win6.loras[0].strength == 0.7f && win6.loras[0].apply == lora::Apply::branch,
              "directory colon lora path with strength and branch");
      for (const char* bad_lora : {R"(lora=E:\)", R"(lora=E:\path\file.safetensors:bad)",
                                   R"(lora=E:\path\file.safetensors:1.0:fold:extra)"})
        expect_rejected(bad_lora, "lora");

      const model::Options def_vvae = parse({});
      require(!def_vvae.has_explicit_video_vae, "default options leave has_explicit_video_vae false");
      const model::Options exp_vvae = parse({"video-vae=custom_vae.safetensors"});
      require(exp_vvae.has_explicit_video_vae && exp_vvae.video_vae == "custom_vae.safetensors",
              "explicit video-vae sets has_explicit_video_vae");
    }

    const model::Options set = parse({"checkpoint=m.safetensors", "models=/m", "device=1", "quant=dit=bf16",
                                       "quant=attn-dense=fp8", "quant=attn-sparse=int8", "residency=park", "sampler=lcm",
                                       "knots=1,0.5,0", "shift=10/2", "megapixels=0.5", "guide-megapixels=0.4",
                                       "sheet-megapixels=0.75", "spark", "spark-topk=0.1", "spark-tau=2",
                                       "spark-warmup=0.5", "spark-min-rows=100", "reuse-blocks=30"});
    require(set.checkpoint == "m.safetensors" && set.models == "/m" && set.device == 1, "checkpoint, models, device");
    require(set.overrides.weights == linear::Format::bf16 && set.overrides.linear == linear::Path::base &&
                set.overrides.dense == attn::Path::mma_fp8 &&
                set.overrides.sparse == attn::Path::mma_int8 && set.overrides.residency == gpu::Residency::park,
            "quant overrides and residency land in their fields");
    require((set.pack.knots == std::vector<float>{1.f, 0.5f, 0.f}) && set.pack.shift_video == 10.f && set.pack.shift_audio == 2.f &&
                set.pack.megapixels == 0.5 && set.pack.guide_megapixels == 0.4 && set.pack.sheet_megapixels == 0.75,
            "knots, shift, megapixels, guide-megapixels, sheet-megapixels");
    require(set.attention.variant == plan::Variant::spark && set.attention.topk == 0.1f && set.attention.tau == 2.f &&
                set.attention.warmup == 0.5f && set.attention.min_rows == 100 && set.attention.reuse_blocks == 30,
            "reuse-blocks=30 and the spark keys land in plan::Settings");
    const model::Options dashed = parse({"guide-megapixels=0.23", "sheet-megapixels=0.92"});
    require(dashed.pack.guide_megapixels == 0.23 && dashed.pack.sheet_megapixels == 0.92, "dashed ref megapixels keys");

    expect_rejected("foo=1", "foo");
    expect_rejected("topk=0", "topk");
    expect_rejected("spark-topk=0", "spark-topk");
    expect_rejected("lora=x:abc", "lora");
    expect_rejected("knots=1,2", "knots");
    for (const char* pair : {"lora=", "lora=x:1:merge", "lora=x:1:fold:1", "lora=x:inf", "device=-1", "device=x",
                             "weights=bf16", "linear=base", "dense=mma_fp8", "sparse=mma_int8", "vae-encode-int8=off",
                             "w4a4-weights=cal.safetensors", "codec-opsd=on", "codec-opsd-lora=x", "codec-opsd-vlm=off",
                             "codec-opsd-strength=1", "cfg-scale=2.0", "hessians-dir=/tmp", "cache=off", "format=w4a4",
                             "format=fp4", "residency=drop", "sampler=ddim", "shift=12", "shift=12/0", "shift=a/3",
                             "megapixels=0", "megapixels=nan", "guide-megapixels=0", "guide-megapixels=-0.5",
                             "guide-megapixels=nan", "guide-megapixels=inf", "guide-megapixels=abc", "guide-megapixels=",
                             "sheet-megapixels=0", "sheet-megapixels=-1", "sheet-megapixels=nan", "sheet-megapixels=inf",
                             "sheet-megapixels=abc", "sheet-megapixels=", "checkpoint=", "models=", "preset="}) {
      const std::string key(pair, std::string_view(pair).find('='));
      expect_rejected(pair, key.c_str());
    }
    for (const char* knots : {"knots=0.5", "knots=1,1,0", "knots=1.5,0", "knots=1,-0.5", "knots=1,,0"}) expect_rejected(knots, "knots");
    require(check::error_of([&] { parse({"foo=1"}); }).find("unknown") != std::string::npos, "an unknown key says so");

    expect_rejected("preset=/no/such/preset.txt", "preset");
    const std::string bad = preset_error("# a comment\n\nlora=a\nknots=1,2\n");
    require(bad.find("engine_options_preset.txt:4") != std::string::npos && bad.find("knots") != std::string::npos,
            "a bad preset line is reported with its file, line and key, got \"" + bad + "\"");
    require(preset_error("preset=x\n").find("preset") != std::string::npos, "a preset cannot name a preset");
    require(preset_error("# only a comment\nlora=a\n").empty(), "comments and blank lines parse");

#ifdef _WIN32
    const fs::path h3_bin = h3::os::executable_dir() / "tela.exe";
#else
    const fs::path h3_bin = h3::os::executable_dir() / "tela";
#endif
    require(fs::exists(h3_bin), "missing tela binary at " + h3_bin.string());

    const CliResult help = run_h3(h3_bin, {});
    require(help.code == 1 && help.output.find("--ref <path>[:<size>]") != std::string::npos &&
                help.output.find("--prompt <text|@file>") != std::string::npos &&
                help.output.find("--size <0.92mp|WxH>") != std::string::npos &&
                help.output.find("--frames") != std::string::npos && help.output.find("--seed") != std::string::npos &&
                help.output.find("--quant <part>=<type>") != std::string::npos &&
                help.output.find("-o") != std::string::npos,
            "usage shows clean --ref/--prompt/--size syntax: " + help.output);
    require(help.output.find("--sheet") == std::string::npos && help.output.find("--guide") == std::string::npos &&
                help.output.find("--sheet-megapixels") == std::string::npos && help.output.find("--guide-megapixels") == std::string::npos,
            "usage omits legacy and internal flags: " + help.output);

    expect_cli(h3_bin, {"render", "--ref", "notes.txt", "-o", "out.mp4"}, {"unsupported --ref extension", ".png", ".mp4", ".wav"});
    expect_cli(h3_bin, {"render", "--ref", "noext", "-o", "out.mp4"}, {"unsupported --ref extension"});
    expect_cli(h3_bin, {"render", "--ref", "a.png", "--ref", "b.jpg", "--ref", "g.mp4", "--prompt", "hi", "-o", "out.mp4"},
               {"no such guide g.mp4"});
    expect_cli(h3_bin,
               {"render", "--ref", "face.PNG:0.5mp", "--ref", "outfit.WebP:0.25mp", "--ref", "bg.jpg:512x512", "--ref",
                "guide.mp4", "--prompt", "<Picture 1> <Picture 2> <Picture 3>", "-o", "out.mp4"},
               {"no such guide guide.mp4"});
    expect_cli(h3_bin, {"render", "--ref", "a.png", "--ref", "b.png:0x1000", "-o", "out.mp4"}, {"positive"});
    expect_cli(h3_bin, {"render", "--ref", "a.png", "--ref", "b.png:0mp", "-o", "out.mp4"}, {"positive"});
    expect_cli(h3_bin, {"render", "--preview-scale"}, {"missing value for --preview-scale"});
    expect_cli(h3_bin, {"render", "--preview-scale=nan"}, {"--preview-scale must be a finite number"});
    for (const char* scale : {"0.49", "4.01"})
      expect_cli(h3_bin, {"render", "--preview-scale", scale}, {"--preview-scale must be in [0.5, 4]"});
    expect_cli(h3_bin, {"render", "--size", "bad", "-o", "out.mp4"}, {"--size"});
    expect_cli(h3_bin, {"render", "--size", "-100x1000", "-o", "out.mp4"}, {"positive"});
    expect_cli(h3_bin, {"render", "--size", "0mp", "-o", "out.mp4"}, {"positive"});
    expect_cli(h3_bin, {"render", "--size", "-0.5mp", "-o", "out.mp4"}, {"positive"});
    expect_cli(h3_bin, {"render", "--size", "0x512", "-o", "out.mp4"}, {"positive"});
    expect_cli(h3_bin, {"render", "--ref", "a.png:-5x1000", "-o", "out.mp4"}, {"positive"});
    expect_cli(h3_bin, {"render", "--ref", "a.png:0mp", "-o", "out.mp4"}, {"positive"});
    expect_cli(h3_bin, {"render", "--ref", "a.mp4:512x512", "-o", "out.mp4"}, {"<float>mp"});
    expect_cli(h3_bin, {"render", "--ref", "a.wav:0.5mp", "-o", "out.mp4"}, {"audio"});
    expect_cli(h3_bin, {"render", "--prompt", "@/no/such/prompt.txt", "-o", "out.mp4"}, {"cannot read"});

    const fs::path scratch = fs::temp_directory_path() / ("engine_options_cli_" + std::to_string(h3::os::process_id()));
    fs::create_directories(scratch);
    const auto cleanup = [&] { fs::remove_all(scratch); };
    try {
      const fs::path prompt_file = scratch / "prompt.txt";
      std::ofstream(prompt_file) << "Prompt from file\n";
      const fs::path sheet_bmp = scratch / "sheet.bmp";
      write_bmp32(sheet_bmp);
      const fs::path vid_a = scratch / "a.mp4";
      const fs::path vid_b = scratch / "b.webm";
      std::ofstream(vid_a) << "stub";
      std::ofstream(vid_b) << "stub";

      expect_cli(h3_bin,
                 {"render", "--ref", "dir:1/char.JPG:0.92MP", "--ref", "dir:2/dance.MOV", "--prompt",
                  "The woman from <Picture 1> dances like <Video 1>", "--size", "736x1312", "-o", "out.mp4"},
                 {"no such guide dir:2/dance.MOV"});
      expect_cli(h3_bin,
                 {"render", "--ref", "a.png:736x1312", "--ref", "b.mkv:0.23mp", "--ref", "c.m4a", "--prompt",
                  "@" + prompt_file.string(), "--size", "0.5mp", "-o", "out.mp4"},
                 {"no such guide b.mkv"});
      expect_cli(h3_bin, {"render", "--ref", "a.png", "--ref", "b.avi", "--prompt", prompt_file.string(), "-o", "out.mp4"},
                 {"no such guide b.avi"});
      expect_cli(h3_bin,
                 {"render", "--sheet", "a.png", "--guide", "b.mp4", "--audio", "c.wav", "--prompt", "hi",
                  "--width", "736", "--height", "1312", "--megapixels", "0.5", "-o", "out.mp4"},
                 {"no such guide b.mp4"});
      const fs::path sheet2_bmp = scratch / "sheet2.bmp";
      const fs::path sheet3_bmp = scratch / "sheet3.bmp";
      write_bmp32(sheet2_bmp);
      write_bmp32(sheet3_bmp);
      const fs::path batch_list = scratch / "batch.txt";
      std::ofstream(batch_list) << vid_a.string() << "\n" << vid_b.string() << "\n";
      expect_cli(h3_bin,
                 {"render", "--guides", batch_list.string(), "--ref", vid_a.string(), "--prompt", "hi",
                  "-o", (scratch / "out").string()},
                 {"--guides", "cannot be combined"});
      expect_cli(h3_bin,
                 {"render", "--ref", sheet_bmp.string() + ":736x1312", "--ref", sheet2_bmp.string() + ":0.25mp",
                  "--ref", sheet3_bmp.string(), "--ref", vid_a.string() + ":0.23mp", "--ref", vid_b.string() + ":0.5mp",
                  "--prompt", "hi", "--size", "0.5mp", "--encode-cache", "off", "--step-cache", "reuse",
                  "-o", (scratch / "out.mp4").string(), "--unknown-opt", "1"},
                 {"unknown option 'unknown-opt'"});
      expect_cli(h3_bin,
                 {"render", "--ref", sheet_bmp.string(), "--ref", vid_a.string(), "--prompt", "hi",
                  "--step-cache", "bogus", "-o", (scratch / "out.mp4").string()},
                 {"step-cache"});
      expect_cli(h3_bin,
                 {"render", "--ref", sheet_bmp.string(), "--ref", vid_a.string(), "--prompt", "hi",
                  "--encode-cache", "bogus", "-o", (scratch / "out.mp4").string()},
                 {"encode-cache"});
      expect_cli(h3_bin,
                 {"render", "--ref", sheet_bmp.string(), "--ref", vid_a.string(), "--prompt", "hi",
                  "--quant", "vae-video-enc=fp16", "--quant", "attn=fp8", "-o", (scratch / "out.mp4").string(),
                  "--unknown-opt", "1"},
                 {"unknown option 'unknown-opt'"});
      expect_cli(h3_bin,
                 {"render", "--ref", sheet_bmp.string(), "--ref", vid_a.string(), "--prompt", "hi",
                  "--quant", "foo=int8", "-o", (scratch / "out.mp4").string()},
                 {"quant", "unknown part"});
      expect_cli(h3_bin,
                 {"render", "--ref", sheet_bmp.string(), "--ref", vid_a.string(), "--prompt", "hi",
                  "--quant", "vae-video-enc=fp4", "-o", (scratch / "out.mp4").string()},
                 {"quant", "int8 fp16"});

      {
        const model::Options d{};
        require(d.vram_budget_bytes == 0 && d.window_frames == 0 && d.window_overlap == 0 && !d.is_window_rope_global,
                "Round 8 defaults");
        const model::Options o8 = parse({"vram_budget=8gb", "window_frames=73", "window_overlap=39", "window_rope=global"});
        require(o8.vram_budget_bytes == (std::size_t(8) << 30), "vram_budget=8gb");
        require(o8.window_frames == 73 && o8.window_overlap == 39 && o8.is_window_rope_global, "window options");
        const model::Options omb = parse({"vram-budget=7230mb", "window-frames=0", "window-overlap=auto", "window-rope=local"}, o8);
        require(omb.vram_budget_bytes == (std::size_t(7230) << 20), "vram-budget=7230mb");
        require(omb.window_frames == 0 && omb.window_overlap == 0 && !omb.is_window_rope_global, "window reset to auto/local");
        const model::Options oauto = parse({"vram-budget=auto"}, omb);
        require(oauto.vram_budget_bytes == 0, "vram-budget=auto");
        const model::Options ofrac = parse({"vram-budget=7.5GiB"});
        require(ofrac.vram_budget_bytes == (std::size_t(7680) << 20), "vram-budget=7.5GiB");
        expect_rejected("vram-budget=bogus", "vram-budget");
        expect_rejected("vram-budget=-8gb", "vram-budget");
        expect_rejected("vram-budget=0gb", "vram-budget");
        const model::Options ohr = parse({"ram-budget=16gb", "spill-dir=/tmp/tela-spill-test"});
        require(ohr.ram_budget_bytes == (std::size_t(16) << 30), "ram-budget=16gb");
        require(ohr.spill_dir == fs::path("/tmp/tela-spill-test"), "spill-dir parsed");
        require(parse({"ram-budget=auto"}, ohr).ram_budget_bytes == 0, "ram-budget=auto");
        expect_rejected("ram-budget=bogus", "ram-budget");
        expect_rejected("ram-budget=-8gb", "ram-budget");
        expect_rejected("ram-budget=0gb", "ram-budget");
        expect_rejected("spill-dir=", "spill-dir");
        expect_rejected("window-frames=-1", "window-frames");
        expect_rejected("window-frames=abc", "window-frames");
        expect_rejected("window-overlap=-5", "window-overlap");
        expect_rejected("window-rope=middle", "window-rope");
      }
      expect_cli(h3_bin,
                 {"render", "--ref", sheet_bmp.string(), "--ref", vid_a.string(), "--prompt", "hi",
                  "--vram-budget", "8gb", "--window-frames", "73", "--window-overlap", "39", "--window-rope", "global",
                  "-o", (scratch / "out.mp4").string(), "--unknown-opt", "1"},
                 {"unknown option 'unknown-opt'"});
      expect_cli(h3_bin,
                 {"render", "--ref", sheet_bmp.string(), "--ref", vid_a.string(), "--prompt", "hi",
                  "--ram-budget", "16gb", "--spill-dir", "/tmp/tela-spill-cli",
                  "-o", (scratch / "out.mp4").string(), "--unknown-opt", "1"},
                 {"unknown option 'unknown-opt'"});
      expect_cli(h3_bin,
                 {"render", "--ref", sheet_bmp.string(), "--ref", vid_a.string(), "--prompt", "hi",
                  "--vram-budget", "bogus", "-o", (scratch / "out.mp4").string()},
                 {"vram-budget"});
      expect_cli(h3_bin,
                 {"render", "--ref", sheet_bmp.string(), "--ref", vid_a.string(), "--prompt", "hi",
                  "--ram-budget", "-8gb", "-o", (scratch / "out.mp4").string()},
                 {"ram-budget"});
      expect_cli(h3_bin,
                 {"render", "--ref", sheet_bmp.string(), "--ref", vid_a.string(), "--prompt", "hi",
                  "--window-rope", "bogus", "-o", (scratch / "out.mp4").string()},
                 {"window-rope"});
      {
        require(h3_abi_version() == 5u, "h3_abi_version == 5");
        require(h3_inputs_bytes() == sizeof(h3_inputs), "h3_inputs_bytes");
        require(h3_outputs_bytes() == sizeof(h3_outputs), "h3_outputs_bytes");
        require(h3_picture_bytes() == sizeof(h3_picture), "h3_picture_bytes");
        require(h3_video_bytes() == sizeof(h3_video), "h3_video_bytes");
        require(h3_audio_ref_bytes() == sizeof(h3_audio_ref), "h3_audio_ref_bytes");
        require(h3_output_spec_bytes() == sizeof(h3_output_spec), "h3_output_spec_bytes");
        require(h3_progress_event_bytes() == sizeof(h3_progress_event), "h3_progress_event_bytes");
        require(h3_free_vram(nullptr) == 1, "h3_free_vram(NULL) fails cleanly");

        const model::Options r10 = parse({"cfg=3.5", "prompt-neg=blurry, deformed", "sampler=euler", "dwd-adapter=pi_dwd.safetensors"});
        require(r10.cfg_scale == 3.5f && r10.prompt_neg == "blurry, deformed" &&
                    r10.sampler_name == "euler" && r10.dwd_adapter == "pi_dwd.safetensors",
                "Round 10 cfg/prompt-neg/sampler/dwd-adapter parse");
        require(parse({"sampler=piflow"}).sampler_name == "piflow", "sampler=piflow");
        require(parse({"sampler=LCM"}).sampler_name == "lcm", "sampler=LCM");
        for (const char* name : {"er_sde", "euler_ancestral", "dpmpp_2m", "dpmpp_2m_sde", "dpmpp_3m_sde"}) {
          const model::Options parsed = parse({std::string("sampler=") + name});
          require(parsed.sampler_name == name && parsed.has_explicit_sampler, std::string("sampler=") + name);
        }
        require(parse({"cfg=0", "dwd-adapter=none"}, r10).cfg_scale == 0.f &&
                    parse({"dwd-adapter=none"}, r10).dwd_adapter.empty(),
                "cfg=0 and dwd-adapter=none clear cleanly");
        const model::Options f1_default = parse({});
        require(!f1_default.is_pih3_f1_audio && f1_default.pih3_f1_audio_donor.empty(), "pih3-f1-audio defaults to off");
        for (const char* word : {"on", "1", "true", "base", "ON"}) {
          const model::Options f1 = parse({std::string("pih3-f1-audio=") + word});
          require(f1.is_pih3_f1_audio && f1.pih3_f1_audio_donor.empty(),
                  std::string("pih3-f1-audio=") + word + " enables the base-checkpoint donor");
        }
        const char* f1_donor_file = "minimax_h3_ref2va_pruned_int8_convrot.safetensors";
        const model::Options f1_donor = parse({std::string("pih3-f1-audio=") + f1_donor_file});
        require(f1_donor.is_pih3_f1_audio && f1_donor.pih3_f1_audio_donor == f1_donor_file,
                "pih3-f1-audio=<model> enables with that donor");
        for (const char* word : {"off", "0", "false", "none"}) {
          const model::Options f1 = parse({std::string("pih3-f1-audio=") + word}, f1_donor);
          require(!f1.is_pih3_f1_audio && f1.pih3_f1_audio_donor.empty(),
                  std::string("pih3-f1-audio=") + word + " disables and clears the donor");
        }
        require(parse({"pih3-f1-audio=on"}, f1_donor).pih3_f1_audio_donor.empty(), "pih3-f1-audio=on drops a prior donor");
        expect_rejected("pih3-f1-audio=", "pih3-f1-audio");

        require(!f1_default.is_pih3_video_mlp, "pih3-video-mlp defaults to off");
        for (const char* word : {"on", "1", "true", "ON"})
          require(parse({std::string("pih3-video-mlp=") + word}).is_pih3_video_mlp,
                  std::string("pih3-video-mlp=") + word + " enables the video MLP mix");
        for (const char* word : {"off", "0", "false"})
          require(!parse({std::string("pih3-video-mlp=") + word}, parse({"pih3-video-mlp=on"})).is_pih3_video_mlp,
                  std::string("pih3-video-mlp=") + word + " disables the video MLP mix");
        {
          const model::Options both = parse({"pih3-f1-audio=on", "pih3-video-mlp=on"});
          require(both.is_pih3_f1_audio && both.is_pih3_video_mlp, "pih3-f1-audio and pih3-video-mlp combine");
        }
        expect_rejected("pih3-video-mlp=maybe", "pih3-video-mlp");

        require(!f1_default.text_attn_boost.active(), "text-attn-boost defaults to off");
        {
          const model::Options tab = parse({"text-attn-boost=0-20:1.25:1.0:0.85"});
          require(tab.text_attn_boost.active() && tab.text_attn_boost.k_scale == 1.25f &&
                      tab.text_attn_boost.v_scale == 1.0f && tab.text_attn_boost.sigma_min == 0.85,
                  "text-attn-boost parses blocks, k_scale, v_scale and sigma_min");
          int covered = 0;
          for (int b = 0; b < 50; ++b) covered += tab.text_attn_boost.covers(b) ? 1 : 0;
          require(covered == 21 && tab.text_attn_boost.covers(0) && tab.text_attn_boost.covers(20) &&
                      !tab.text_attn_boost.covers(21),
                  "text-attn-boost 0-20 covers exactly blocks 0..20");
          require(tab.text_attn_boost.at_sigma(1.0f) && tab.text_attn_boost.at_sigma(0.85f) &&
                      !tab.text_attn_boost.at_sigma(0.84f),
                  "text-attn-boost applies on steps with sigma >= sigma_min");
          const model::Options defaults = parse({"text-attn-boost=0-20:1.15"});
          require(defaults.text_attn_boost.v_scale == 1.0f && defaults.text_attn_boost.sigma_min == 0.85,
                  "text-attn-boost v_scale and sigma_min default to 1.0 and 0.85");
          const model::Options list = parse({"text-attn-boost=2,5-6,49:1.5"});
          require(list.text_attn_boost.covers(2) && list.text_attn_boost.covers(5) && list.text_attn_boost.covers(6) &&
                      list.text_attn_boost.covers(49) && !list.text_attn_boost.covers(3),
                  "text-attn-boost accepts comma lists and ranges");
          require(!parse({"text-attn-boost=off"}, tab).text_attn_boost.active(), "text-attn-boost=off disables it");
          require(!parse({"text-attn-boost=0-20:1.0:1.0"}).text_attn_boost.active(), "unit scales are inert");
        }
        for (const char* bad : {"text-attn-boost=0-20", "text-attn-boost=0-50:1.2", "text-attn-boost=5-2:1.2",
                                "text-attn-boost=0-20:0.1", "text-attn-boost=0-20:3.5", "text-attn-boost=0-20:1.2:4",
                                "text-attn-boost=0-20:1.2:1.0:1.5", "text-attn-boost=0-20:1.2:1.0:-0.1",
                                "text-attn-boost=:1.2", "text-attn-boost=a:1.2", "text-attn-boost=0-20:x",
                                "text-attn-boost=0-20:1:1:0.8:9"})
          expect_rejected(bad, "text-attn-boost");

        require(!f1_default.is_dwd_rows_video, "dwd-adapter-rows defaults to all");
        require(parse({"dwd-adapter-rows=video"}).is_dwd_rows_video, "dwd-adapter-rows=video selects video rows");
        require(!parse({"dwd-adapter-rows=all"}, parse({"dwd-adapter-rows=video"})).is_dwd_rows_video,
                "dwd-adapter-rows=all restores the default");
        require(parse({"dwd-adapter-rows=VIDEO"}).is_dwd_rows_video, "dwd-adapter-rows is case-insensitive");
        {
          const model::Options r = parse({"dwd-adapter-rows=video:12-24"});
          require(r.is_dwd_rows_video && r.dwd_rows_first == 12 && r.dwd_rows_last == 24, "dwd-adapter-rows=video:12-24 parses the range");
          const model::Options one = parse({"dwd-adapter-rows=video:7"});
          require(one.dwd_rows_first == 7 && one.dwd_rows_last == 7, "dwd-adapter-rows=video:7 is a single block");
          const model::Options v = parse({"dwd-adapter-rows=video"});
          require(v.dwd_rows_first == 0 && v.dwd_rows_last == 49, "dwd-adapter-rows=video is blocks 0-49");
          require(!parse({"dwd-adapter-rows=all"}, r).is_dwd_rows_video && parse({"dwd-adapter-rows=all"}, r).dwd_rows_first == 0,
                  "dwd-adapter-rows=all resets the range");
          for (const char* bad : {"dwd-adapter-rows=video:", "dwd-adapter-rows=video:24-12", "dwd-adapter-rows=video:0-50", "dwd-adapter-rows=video:a-b"})
            expect_rejected(bad, "dwd-adapter-rows");
        }
        for (const char* bad : {"dwd-adapter-rows=audio", "dwd-adapter-rows=on", "dwd-adapter-rows="})
          expect_rejected(bad, "dwd-adapter-rows");

        {
          const model::DwdRowsProbe def = model::parse_dwd_rows_probe(nullptr, nullptr, nullptr);
          require(def.first_block == 0 && def.last_block == 49 && def.text_base && !def.head_f1, "vrows probe defaults");
          const model::DwdRowsProbe p = model::parse_dwd_rows_probe("0-24", "adapter", "f1");
          require(p.covers(24) && !p.covers(25) && !p.text_base && p.head_f1, "vrows probe parses a-b/adapter/f1");
          require(model::parse_dwd_rows_probe("7", "", "").covers(7), "vrows probe single block");
          const auto rejects = [&](const char* b, const char* t, const char* h) {
            try { model::parse_dwd_rows_probe(b, t, h); } catch (const std::runtime_error&) { return true; }
            return false;
          };
          require(rejects("5-2", nullptr, nullptr) && rejects("0-50", nullptr, nullptr) && rejects("a-b", nullptr, nullptr) &&
                      rejects(nullptr, "video", nullptr) && rejects(nullptr, nullptr, "all"),
                  "vrows probe rejects bad values");
        }

        require(f1_default.dwd_rgb_fold.is_identity(), "dwd-rgb-fold defaults to identity");
        {
          const model::Options fold = parse({"dwd-rgb-fold=0.96,0.0,0.96"});
          require(fold.dwd_rgb_fold.contrast == 0.96f && fold.dwd_rgb_fold.lift == 0.0f && fold.dwd_rgb_fold.sat == 0.96f &&
                      !fold.dwd_rgb_fold.is_identity(),
                  "dwd-rgb-fold=0.96,0.0,0.96 parses");
          const model::Options spaced = parse({"dwd-rgb-fold= 1.1 , -0.02 , 0.9 "});
          require(spaced.dwd_rgb_fold.contrast == 1.1f && spaced.dwd_rgb_fold.lift == -0.02f && spaced.dwd_rgb_fold.sat == 0.9f,
                  "dwd-rgb-fold tolerates spaces and a negative lift");
          for (const char* word : {"off", "none", "OFF"})
            require(parse({std::string("dwd-rgb-fold=") + word}, fold).dwd_rgb_fold.is_identity(),
                    std::string("dwd-rgb-fold=") + word + " restores identity");
          require(parse({"dwd-rgb-fold=1,0,1"}, fold).dwd_rgb_fold.is_identity(), "dwd-rgb-fold=1,0,1 is identity");
          const model::Options edge = parse({"dwd-rgb-fold=0.2,-0.5,0"});
          require(edge.dwd_rgb_fold.contrast == 0.2f && edge.dwd_rgb_fold.lift == -0.5f && edge.dwd_rgb_fold.sat == 0.f,
                  "dwd-rgb-fold accepts the range edges");
        }
        for (const char* bad_fold : {"0.96", "0.96,0.0", "1,0,1,1", "0.19,0,1", "2.01,0,1", "1,-0.51,1", "1,0.51,1", "1,0,-0.1",
                                "1,0,2.01", "a,b,c", "nan,0,1", "1,,1"})
          expect_rejected((std::string("dwd-rgb-fold=") + bad_fold).c_str(), "dwd-rgb-fold");

        {
          model::Weights w;
          w.f1_audio.video_mlp_enabled = true;
          require(model::video_mlp_active(w, true, 0.70f) && model::video_mlp_active(w, true, 0.2f) &&
                      !model::video_mlp_active(w, true, 0.71f) && !model::video_mlp_active(w, false, 0.2f),
                  "video_mlp_active gates on request flag and sigma <= 0.70");
          w.f1_audio.video_mlp_enabled = false;
          require(!model::video_mlp_active(w, true, 0.2f), "video_mlp_active needs the loaded weights");
        }

        {
          const auto reference = [](double r, double g, double b, double c, double lift, double sat) {
            const double lw[3] = {0.2126, 0.7152, 0.0722};
            const double in[3] = {r, g, b};
            double out[3];
            for (int i = 0; i < 3; ++i) {
              double m_row_dot_d = 0.0;
              for (int j = 0; j < 3; ++j) m_row_dot_d += (sat * (i == j) + (1.0 - sat) * lw[j]) * (in[j] - 0.5);
              out[i] = c * m_row_dot_d + 0.5 + lift;
            }
            return std::array<double, 3>{out[0], out[1], out[2]};
          };
          const double cases[][6] = {{0.8, 0.3, 0.1, 0.96, 0.0, 0.96}, {0.05, 0.95, 0.5, 1.3, 0.04, 1.4},
                                     {0.2, 0.4, 0.9, 0.5, -0.1, 0.0},  {0.7, 0.2, 0.6, 2.0, 0.5, 2.0}};
          for (const auto& k : cases) {
            float r = float(k[0]), g = float(k[1]), b = float(k[2]);
            model::fold_rgb(r, g, b, float(k[3]), float(k[4]), float(k[5]));
            const auto want = reference(float(k[0]), float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[5]));
            require(std::abs(r - want[0]) < 1e-5 && std::abs(g - want[1]) < 1e-5 && std::abs(b - want[2]) < 1e-5,
                    "fold_rgb matches the pdd_pure_engine affine fold");
          }
          float r = 0.8f, g = 0.3f, b = 0.1f;
          model::fold_rgb(r, g, b, 1.f, 0.f, 1.f);
          require(std::abs(r - 0.8f) < 1e-6f && std::abs(g - 0.3f) < 1e-6f && std::abs(b - 0.1f) < 1e-6f,
                  "fold_rgb with identity parameters is a no-op");
          r = 0.8f, g = 0.3f, b = 0.1f;
          model::fold_rgb(r, g, b, 1.f, 0.f, 0.f);
          require(std::abs(r - g) < 1e-6f && std::abs(g - b) < 1e-6f &&
                      std::abs(r - (0.5f + 0.2126f * 0.3f + 0.7152f * -0.2f + 0.0722f * -0.4f)) < 1e-6f,
                  "sat=0 collapses to Rec.709 luma");
        }
        expect_rejected("cfg=-0.5", "cfg");
        expect_rejected("cfg=nan", "cfg");
        expect_rejected("sampler=bogus", "sampler");

        const fs::path fake_root = scratch / "auto_root";
        fs::create_directories(fake_root / "bin");
        fs::create_directories(fake_root / "presets");
        std::ofstream(fake_root / "presets/default.txt") << "checkpoint=auto.safetensors\n";
        const fs::path found_preset = engine::find_default_preset(fake_root / "bin");
        require(!found_preset.empty() && found_preset.filename() == "default.txt",
                "find_default_preset resolves ../presets/default.txt from exe dir");

        const fs::path fake_models = scratch / "models";
        fs::create_directories(fake_models / "diffusion_models");
        std::ofstream(fake_models / "diffusion_models/unrelated.safetensors") << "x";
        std::ofstream(fake_models / "diffusion_models/minimax-h3-ref2va-bf16.safetensors") << "x";
        require(model::find_default_checkpoint(fake_models, false).filename() == "minimax-h3-ref2va-bf16.safetensors",
                "find_default_checkpoint falls back to other H3 checkpoints");
        std::ofstream(fake_models / "diffusion_models/minimax-h3-ref2va-w4a4.safetensors") << "x";
        require(model::find_default_checkpoint(fake_models, false).filename() == "minimax-h3-ref2va-w4a4.safetensors",
                "find_default_checkpoint prefers int4/w4a4 over other checkpoints");
        std::ofstream(fake_models / "diffusion_models/minimax-h3-ref2va-nvfp4.safetensors") << "x";
        require(model::find_default_checkpoint(fake_models, false).filename() == "minimax-h3-ref2va-w4a4.safetensors",
                "find_default_checkpoint skips NVFP4 outside Blackwell");
        require(model::find_default_checkpoint(fake_models, true).filename() == "minimax-h3-ref2va-nvfp4.safetensors",
                "find_default_checkpoint prefers NVFP4 over int4 on Blackwell");
        std::ofstream(fake_models / "diffusion_models/Minimax-h3_v1.3_int8.safetensors") << "x";
        require(model::find_default_checkpoint(fake_models, false).filename() == "Minimax-h3_v1.3_int8.safetensors",
                "find_default_checkpoint prefers INT8 over w4a4/nvfp4");
        require(model::find_default_checkpoint(fake_models, true).filename() == "Minimax-h3_v1.3_int8.safetensors",
                "find_default_checkpoint prefers INT8 first on Blackwell too");
        const std::string_view os_on[] = {"one-shot=on"};
        const std::string_view os_off[] = {"oneshot=off"};
        require(engine::parse(os_on).is_oneshot, "one-shot=on sets is_oneshot");
        require(!engine::parse(os_off).is_oneshot, "oneshot=off clears is_oneshot");

        cli::DoctorReport dr{};
        dr.cuda_ok = true;
        dr.gpu_name = "RTX 4090";
        dr.cc = 89;
        dr.support_status = "supported";
        dr.cuda_toolkit = "13.4";
        dr.l2_hints = true;
        dr.vram_free_bytes = 22ull << 30;
        dr.vram_total_bytes = 24ull << 30;
        dr.cache_dir = "/cache/w4a4";
        dr.cache_writable = true;
        dr.cache_keys = {{"e38f4820c0320894", "", "W4A4", 10ull << 30}};
        const std::string doc_plain = cli::format_doctor_text(dr, false);
        require(doc_plain.find("sfumato - tela doctor") != std::string::npos && doc_plain.find("1 keys (10.0 GB)") != std::string::npos &&
                    doc_plain.find("CUDA 13.4 | l2_hints=on") != std::string::npos && doc_plain.find('\x1b') == std::string::npos,
                "doctor plain text has no ANSI and reports build info");
        const std::string doc_col = cli::format_doctor_text(dr, true);
        require(doc_col.find("sfumato \xc2\xb7 tela doctor") != std::string::npos && doc_col.find("238;75;43") == std::string::npos,
                "doctor coloured text is monochrome Sfumato with zero cinnabar");
        const auto dj_on = cli::doctor::to_json(dr);
        require(dj_on["build"]["cuda_toolkit"] == "13.4" && dj_on["build"]["l2_hints"] == true &&
                    !dj_on["build"].contains("l2_hints_reason"),
                "doctor json reports l2_hints=true cleanly");

        cli::DoctorReport dr_off = dr;
        dr_off.cuda_toolkit = cli::format_cuda_version(12080);
        dr_off.l2_hints = false;
        dr_off.l2_hints_reason = cli::l2_hints_off_reason(12080, dr_off.cuda_toolkit);
        const std::string doc_off = cli::format_doctor_text(dr_off, false);
        require(doc_off.find("CUDA 12.8 | l2_hints=off (built with CUDA 12.8, needs 13.4+)") != std::string::npos,
                "doctor off text reports exact toolkit reason: " + doc_off);
        const auto dj_off = cli::doctor::to_json(dr_off);
        require(dj_off["build"]["cuda_toolkit"] == "12.8" && dj_off["build"]["l2_hints"] == false &&
                    dj_off["build"]["l2_hints_reason"] == "built with CUDA 12.8, needs 13.4+",
                "doctor json reports l2_hints=false reason");
      }

      {
        const CliResult ver = run_h3(h3_bin, {"--version"});
        require(ver.code == 0 && ver.output.find("sfumato tela " H3_VERSION " (abi v5)") != std::string::npos,
                "--version output: " + ver.output);
        const CliResult hlp = run_h3(h3_bin, {"--help"});
        require(hlp.code == 0 && hlp.output.find("tela doctor") != std::string::npos &&
                    hlp.output.find("tela quantize") != std::string::npos,
                "--help output: " + hlp.output);
        expect_cli(h3_bin, {"quantize", "-o", "out.safetensors"}, {"--in"});
        expect_cli(h3_bin, {"quantize", "--in", "base.safetensors"}, {"-o"});
        expect_cli(h3_bin, {"render", "--prompt", "a sunset", "--cfg", "3.5", "--prompt-neg", "blurry",
                            "--sampler", "euler", "-o", (scratch / "t2i.png").string(), "--unknown-opt", "1"},
                   {"unknown option 'unknown-opt'"});
        expect_cli(h3_bin, {"render", "--prompt", "a sunset", "--cfg", "-1", "-o", "out.png"}, {"--cfg"});
        require(hlp.output.find("dense=bf16") == std::string::npos &&
                    hlp.output.find("vae-video-dec") != std::string::npos &&
                    hlp.output.find("attn-dense") != std::string::npos &&
                    hlp.output.find("--ref-vlm-drop") != std::string::npos &&
                    hlp.output.find("--steps") != std::string::npos && hlp.output.find("--shift") != std::string::npos &&
                    hlp.output.find("--width") != std::string::npos && hlp.output.find("--height") != std::string::npos &&
                    hlp.output.find("--knots") != std::string::npos &&
                    hlp.output.find("--crf") != std::string::npos &&
                    hlp.output.find("--pix-fmt") != std::string::npos &&
                    hlp.output.find("TELA_CRF") != std::string::npos,
                "--help updated flags: " + hlp.output);
        expect_cli(h3_bin, {"render", "--prompt=hi", "--crf=-1", "-o", "out.mp4"}, {"0..51"});
        expect_cli(h3_bin, {"render", "--prompt=hi", "--crf=52", "-o", "out.mp4"}, {"0..51"});
        expect_cli(h3_bin, {"render", "--prompt=hi", "--pix-fmt=rgb24", "-o", "out.mp4"}, {"pix-fmt", "rgb24"});
        expect_cli(h3_bin, {"render", "--prompt=a sunset", "--cfg=3.5", "--steps=4", "--seed=-1", "--size=0.5mp",
                            "--output=" + (scratch / "eq.png").string(), "--unknown-opt=1"},
                   {"unknown option 'unknown-opt'"});
        expect_cli(h3_bin, {"render", "--prompt=hi", "--width=0", "--height=704", "-o", "out.png"}, {"positive"});
        expect_cli(h3_bin, {"render", "--prompt=hi", "--width=512", "-o", "out.png"}, {"--height"});
        expect_cli(h3_bin, {"render", "--prompt=hi", "--frames=-1", "-o", "out.png"}, {"--frames"});
        expect_cli(h3_bin, {"doctor", "--device"}, {"missing value", "--device"});
        expect_cli(h3_bin, {"doctor", "--models"}, {"missing value", "--models"});
        require(cli::checkpoint_format_label("minimax-h3-ref2va-int4.safetensors") == "INT4", "int4 checkpoint tag");
        {
          cli::DoctorReport h{};
          h.cuda_ok = h.ffmpeg_ok = h.ffprobe_ok = true;
          h.models_dir = "/m";
          h.checkpoints = {{"minimax-h3.safetensors", "h3", "INT4", 1, "", {}, true, true}};
          require(h.is_healthy(), "complete doctor report is healthy");
          h.ffprobe_ok = false;
          require(!h.is_healthy(), "missing ffprobe is unhealthy");
          h.ffprobe_ok = true;
          h.checkpoints.clear();
          require(!h.is_healthy(), "empty checkpoints is unhealthy");
        }
        {
          const fs::path probed_dir = scratch / "models_probed";
          fs::create_directories(probed_dir / "diffusion_models");
          write_h3_stub(probed_dir / "diffusion_models" / "minimax-h3-ref2va-int4.safetensors", true);
          cli::DoctorReport rep = cli::collect_doctor_report(0, probed_dir);
          require(rep.checkpoints.size() == 1 && rep.checkpoints[0].family == "h3" &&
                      rep.checkpoints[0].supports_video && rep.checkpoints[0].supports_audio,
                  "doctor probes checkpoint family and capabilities");
          rep.cuda_ok = rep.ffmpeg_ok = rep.ffprobe_ok = true;
          require(rep.is_healthy(), "doctor is healthy with probed checkpoint");
        }
      }

      {
        const fs::path fake_home = scratch / "fake_home";
        fs::create_directories(fake_home);
        check::EnvGuard g_home("HOME", fake_home.string()), g_up("USERPROFILE", fake_home.string()),
                               g_tm("TELA_MODELS"), g_cm("COMFYUI_MODELS"), g_tc("TELA_CACHE"),
                               g_tv("TELA_VRAM_BUDGET"), g_gl("TELA_GPU_LIMIT"), g_tp("TELA_PRELOAD_CODECS");

        require(h3::parse::resolve_models_dir().empty(), "empty models dir when none exist");
        const std::string miss_doc = cli::format_doctor_text(cli::DoctorReport{}, false);
        require(miss_doc.find("~/.tela/models") != std::string::npos, "doctor missing-models hints ~/.tela/models: " + miss_doc);

        const fs::path comfy = fake_home / "ComfyUI" / "models";
        fs::create_directories(comfy);
        require(h3::parse::resolve_models_dir() == comfy, "fallback to ~/ComfyUI/models");

        const fs::path tela = fake_home / ".tela" / "models";
        fs::create_directories(tela);
        require(h3::parse::resolve_models_dir() == tela, "~/.tela/models beats ~/ComfyUI/models");

        const fs::path tela_dir = scratch / "env_tela_models";
        h3::os::set_env("TELA_MODELS", tela_dir.string().c_str());
        require(h3::parse::resolve_models_dir() == tela_dir, "$TELA_MODELS beats ~/.tela/models");

        auto parse_eng = [](std::initializer_list<std::string_view> p, engine::Options b = {}) {
          std::vector<std::string_view> v(p);
          return engine::parse(v, std::move(b));
        };
        const fs::path cli_dir = scratch / "cli_models";
        require(h3::parse::resolve_models_dir(cli_dir) == cli_dir, "--models beats $TELA_MODELS");
        const std::string opt_cli_str = "models=" + cli_dir.string();
        engine::Options opt_cli = parse_eng({opt_cli_str});
        engine::apply_env_defaults(opt_cli);
        require(opt_cli.models == cli_dir, "apply_env_defaults preserves explicit --models");
        engine::Options opt_env = parse_eng({});
        engine::apply_env_defaults(opt_env);
        require(opt_env.models == tela_dir, "apply_env_defaults picks $TELA_MODELS when unset");

        require(h3::parse::default_cache_dir() == fake_home / ".cache" / "h3", "default cache dir is ~/.cache/h3");
        h3::os::set_env("TELA_CACHE", "/tmp/tela_cache_test");
        require(h3::parse::default_cache_dir() == fs::path("/tmp/tela_cache_test"), "$TELA_CACHE overrides default");

        h3::os::set_env("TELA_VRAM_BUDGET", "12gb");
        h3::os::set_env("TELA_RAM_BUDGET", "16gb");
        h3::os::set_env("TELA_SPILL_DIR", "/tmp/tela_spill_env");
        h3::os::set_env("TELA_GPU_LIMIT", "60%");
        h3::os::set_env("TELA_PRELOAD_CODECS", "on");
        engine::Options env_tela = parse_eng({});
        engine::apply_env_defaults(env_tela);
        require(env_tela.vram_budget_bytes == (std::size_t(12) << 30) &&
                    env_tela.ram_budget_bytes == (std::size_t(16) << 30) &&
                    env_tela.spill_dir == fs::path("/tmp/tela_spill_env") && env_tela.gpu_limit == 60 &&
                    env_tela.is_preload_codecs,
                "TELA_* env vars propagate into Options");

        engine::Options cli_override =
            parse_eng({"vram-budget=auto", "ram-budget=auto", "gpu-limit=off", "preload-codecs=off"});
        engine::apply_env_defaults(cli_override);
        require(cli_override.vram_budget_bytes == 0 && cli_override.ram_budget_bytes == 0 &&
                    cli_override.has_explicit_ram_budget && cli_override.gpu_limit == 100 &&
                    !cli_override.is_preload_codecs,
                "explicit auto/off CLI options beat env vars");
        h3::os::unset_env("TELA_RAM_BUDGET");
        h3::os::unset_env("TELA_SPILL_DIR");

        h3::os::set_env("TELA_GPU_LIMIT", "5");
        const std::string bad_env_gl = check::error_of([] { (void)h3::parse::default_gpu_limit(); });
        require(bad_env_gl.find("TELA_GPU_LIMIT") != std::string::npos, "invalid TELA_GPU_LIMIT throws naming env var: " + bad_env_gl);
        h3::os::set_env("TELA_GPU_LIMIT", "off");
        require(h3::parse::default_gpu_limit() == 100, "TELA_GPU_LIMIT=off resolves to 100");
        h3::os::set_env("TELA_GPU_LIMIT", "auto");
        require(h3::parse::default_gpu_limit() == 100, "TELA_GPU_LIMIT=auto resolves to 100");

        require(parse({}).attention.ref_cache == plan::RefCache::off, "ref-cache defaults to off");
        require(parse({"ref-cache=dna"}).attention.ref_cache == plan::RefCache::on &&
                    parse({"ref_cache=on"}).attention.ref_cache == plan::RefCache::on &&
                    parse({"ref-cache=auto"}).attention.ref_cache == plan::RefCache::auto_ &&
                    parse({"ref-cache=off"}).attention.ref_cache == plan::RefCache::off &&
                    parse({"ref-cache=dna:0,3"}).attention.ref_cache == plan::RefCache::steps &&
                    parse({"ref-cache=dna:0,3"}).attention.ref_cache_mask == ((1ULL << 0) | (1ULL << 3)) &&
                    parse({"ref-cache=0,6,12"}).attention.ref_cache == plan::RefCache::steps &&
                    parse({"ref-cache=0,6,12"}).attention.ref_cache_mask == ((1ULL << 0) | (1ULL << 6) | (1ULL << 12)),
                "ref-cache parses off, auto, dna, on, dna:<steps>, and bare <steps>");
        for (const char* bad_rc : {"ref-cache=bogus", "ref-cache=dna:", "ref-cache=dna:0,,3",
                                   "ref-cache=dna:-1", "ref-cache=dna:64", "ref-cache=off:0"})
          expect_rejected(bad_rc, "ref-cache");

        const CliResult hlp_rc = run_h3(h3_bin, {"--help"});
        require(hlp_rc.output.find("--ref-cache off|auto|dna|dna:<steps>") != std::string::npos,
                "--help lists --ref-cache");
        expect_cli(h3_bin,
                   {"render", "--ref", sheet_bmp.string(), "--ref", vid_a.string(), "--prompt", "hi",
                    "--ref-cache", "bogus", "-o", (scratch / "out.mp4").string()},
                   {"ref-cache"});
      }
      {
        const fs::path mr_base = fs::absolute(scratch);
        const fs::path mr_home = mr_base / "mr_home";
        const fs::path mr_tela = mr_home / ".tela" / "models";
        const fs::path mr_comfy = mr_home / "ComfyUI" / "models";
        const fs::path mr_explicit = mr_base / "mr_explicit";
        const fs::path mr_cwd = mr_base / "mr_cwd";
        fs::create_directories(mr_home);
        fs::create_directories(mr_cwd);
        check::EnvGuard g_home("HOME", mr_home.string()), g_up("USERPROFILE", mr_home.string()),
                               g_tm("TELA_MODELS"), g_cm("COMFYUI_MODELS");

        require(h3::parse::is_bare_filename("foo.safetensors") && h3::parse::is_bare_filename("qwen2-tokenizer"),
                "bare filenames detected");
        for (const char* non_bare : {"", "/abs/foo.safetensors", "./foo.safetensors", "../foo.safetensors",
                                     "sub/foo.safetensors", R"(sub\foo.safetensors)", R"(C:\foo.safetensors)",
                                     "C:foo.safetensors", ".", ".."}) {
          require(!h3::parse::is_bare_filename(non_bare),
                  std::string("non-bare path rejected: '") + non_bare + "'");
        }

        require(h3::parse::expand_env_path("  \"~/custom/models\"  ") == mr_home / "custom/models",
                "expand_env_path trims quotes/whitespace and expands ~/");
        require(h3::parse::expand_env_path(R"(  '~\win_models'  )") == mr_home / "win_models",
                "expand_env_path trims single quotes and expands ~\\");

        const fs::path comfy_root = mr_base / "comfy_root";
        fs::create_directories(comfy_root / "models" / "loras");
        require(h3::parse::normalize_comfy_models(comfy_root) == comfy_root / "models",
                "normalize_comfy_models detects ComfyUI/models");
        const fs::path comfy_port = mr_base / "comfy_portable";
        fs::create_directories(comfy_port / "ComfyUI" / "models" / "vae");
        require(h3::parse::normalize_comfy_models(comfy_port) == comfy_port / "ComfyUI" / "models",
                "normalize_comfy_models detects Windows Portable ComfyUI/models");
        require(h3::parse::normalize_comfy_models(comfy_root / "models") == comfy_root / "models",
                "normalize_comfy_models keeps direct models dir");

        fs::create_directories(mr_comfy / "diffusion_models");
        fs::create_directories(mr_comfy / "text_encoders" / "qwen2-tokenizer");
        fs::create_directories(mr_comfy / "vae");
        fs::create_directories(mr_comfy / "loras");
        require(h3::parse::writable_models_dir() == mr_tela,
                "writable_models_dir never targets ComfyUI even when ~/.tela/models does not exist yet");

        fs::create_directories(mr_tela / "diffusion_models");
        fs::create_directories(mr_tela / "loras");
        fs::create_directories(mr_tela / "vae");
        const auto roots = h3::parse::model_search_roots();
        require(roots.size() == 2 && roots[0].dir == mr_tela && std::string_view(roots[0].source) == "tela" &&
                    roots[1].dir == mr_comfy && std::string_view(roots[1].source) == "comfyui",
                "model_search_roots orders [tela, comfyui]");

        h3::os::set_env("COMFYUI_MODELS", "off");
        require(h3::parse::model_search_roots().size() == 1, "COMFYUI_MODELS=off disables ComfyUI fallback");
        h3::os::set_env("COMFYUI_MODELS", " NONE ");
        require(h3::parse::model_search_roots().size() == 1, "COMFYUI_MODELS=none disables ComfyUI fallback");
        h3::os::set_env("COMFYUI_MODELS", ("\"" + comfy_port.string() + "\"").c_str());
        const auto port_roots = h3::parse::model_search_roots();
        require(port_roots.size() == 2 && port_roots[1].dir == comfy_port / "ComfyUI" / "models",
                "COMFYUI_MODELS smart-normalizes quoted portable root");
        h3::os::unset_env("COMFYUI_MODELS");

        {
          const fs::path link_home = fs::absolute(scratch / "link_home");
          fs::create_directories(link_home / ".tela");
          fs::create_directories(link_home / "ComfyUI" / "models");
          std::error_code sym_ec;
          fs::create_directory_symlink(link_home / "ComfyUI" / "models", link_home / ".tela" / "models", sym_ec);
          if (!sym_ec) {
            check::EnvGuard g_lh("HOME", link_home.string()), g_lup("USERPROFILE", link_home.string());
            const auto dedup = h3::parse::model_search_roots();
            require(dedup.size() == 1 && std::string_view(dedup[0].source) == "tela",
                    "symlinked ~/.tela/models -> ~/ComfyUI/models deduplicates to 1 root");
          }
        }

        write_h3_stub(mr_tela / "diffusion_models" / "minimax-h3-ref2va-int4.safetensors", true, 4);
        write_h3_stub(mr_comfy / "diffusion_models" / "minimax-h3-ref2va-int4.safetensors", true, 8);
        write_h3_stub(mr_comfy / "diffusion_models" / "minimax-h3-fl2va-int4.safetensors", true, 4);
        { std::ofstream(mr_comfy / "loras" / "only_comfy.safetensors") << "c"; }
        { std::ofstream(mr_tela / "loras" / "shared.safetensors") << "t"; }
        { std::ofstream(mr_comfy / "loras" / "shared.safetensors") << "c"; }
        { std::ofstream(mr_comfy / "text_encoders" / model::Options{}.text_encoder) << "te"; }
        { std::ofstream(mr_comfy / "text_encoders" / "qwen2-tokenizer" / "vocab.json") << "{}"; }
        { std::ofstream(mr_comfy / "vae" / model::Options{}.video_vae_decode) << "vd"; }
        { std::ofstream(mr_comfy / "vae" / model::k_ostris_image_vae_file) << "iv"; }
        { std::ofstream(mr_comfy / "h3-act-scales.safetensors") << "sc"; }
        { std::ofstream(mr_comfy / "custom-act-scales.safetensors") << "sc2"; }

        {
          const fs::path orig_cwd = fs::current_path();
          struct CwdGuard { fs::path p; ~CwdGuard() { std::error_code ec; fs::current_path(p, ec); } } cg{orig_cwd};
          fs::current_path(mr_cwd);
          { std::ofstream(mr_cwd / "only_comfy.safetensors") << "cwd_hijack"; }
          { std::ofstream(mr_cwd / "cwd_only.safetensors") << "cwd_only"; }

          require(h3::parse::resolve_model("only_comfy.safetensors", "loras", roots, "lora") ==
                      mr_comfy / "loras" / "only_comfy.safetensors",
                  "bare filename resolves from comfyui and is never hijacked by CWD");
          require(h3::parse::resolve_model("shared.safetensors", "loras", roots, "lora") ==
                      mr_tela / "loras" / "shared.safetensors",
                  "tela root wins over comfyui on collision");
          require(h3::parse::resolve_model("qwen2-tokenizer", "text_encoders", roots, "tokenizer") ==
                      mr_comfy / "text_encoders" / "qwen2-tokenizer",
                  "resolve_model finds directory assets via fs::exists");

          const std::string miss_err = check::error_of([&] {
            (void)h3::parse::resolve_model("cwd_only.safetensors", "loras", roots, "lora");
          });
          require(miss_err.find("lora") != std::string::npos &&
                      miss_err.find("cwd_only.safetensors") != std::string::npos &&
                      miss_err.find("[tela]") != std::string::npos &&
                      miss_err.find("[comfyui]") != std::string::npos,
                  "missing bare asset throws listing role, filename, and all searched roots: " + miss_err);

          for (const char* exp_p : {"./only_comfy.safetensors", "../x.safetensors", "/abs/x.safetensors", "C:x.safetensors"}) {
            require(h3::parse::resolve_model(exp_p, "loras", roots, "lora") == fs::path(exp_p),
                    std::string("explicit path bypasses roots with zero fallback: ") + exp_p);
          }
        }

        fs::create_directories(mr_explicit / "loras");
        const auto iso_roots = h3::parse::model_search_roots(mr_explicit);
        require(iso_roots.size() == 1 && iso_roots[0].dir == mr_explicit &&
                    std::string_view(iso_roots[0].source) == "explicit",
                "--models enforces strict single-root isolation");
        const std::string iso_err = check::error_of([&] {
          (void)h3::parse::resolve_model("only_comfy.safetensors", "loras", iso_roots, "lora");
        });
        require(iso_err.find("[explicit]") != std::string::npos && iso_err.find("[comfyui]") == std::string::npos,
                "--models isolation never falls back to ComfyUI: " + iso_err);

        require(model::find_default_checkpoint(roots) == mr_tela / "diffusion_models" / "minimax-h3-ref2va-int4.safetensors",
                "find_default_checkpoint prefers tela root on collision");
        require(model::find_default_image_vae(roots) == mr_comfy / "vae" / model::k_ostris_image_vae_file,
                "find_default_image_vae falls back to comfyui");

        require(h3::quant::resolve_act_scales({}, {}, {.primary_filename = "custom-act-scales.safetensors", .model_label = "H3"},
                                              nullptr, roots) == mr_comfy / "custom-act-scales.safetensors",
                "resolve_act_scales scans multi-root fallback");
        require(!check::error_of([&] {
                  (void)h3::quant::resolve_act_scales({}, {}, {.primary_filename = "custom-act-scales.safetensors", .model_label = "H3"},
                                                      nullptr, iso_roots);
                }).empty(),
                "resolve_act_scales respects --models isolation");

        auto parse_eng2 = [](std::initializer_list<std::string_view> p, engine::Options b = {}) {
          std::vector<std::string_view> v(p);
          return engine::parse(v, std::move(b));
        };
        engine::Options hset_base = parse_eng2({});
        require(!hset_base.has_explicit_models, "default options has_explicit_models=false");
        engine::apply_env_defaults(hset_base);
        require(hset_base.models == mr_tela && !hset_base.has_explicit_models,
                "apply_env_defaults sets models without marking has_explicit_models");
        const engine::Options hset_next = parse_eng2({"lora=only_comfy.safetensors"}, hset_base);
        require(!hset_next.has_explicit_models, "h3_set preserves ComfyUI fallback when --models was not passed");
        const std::string hset_exp_str = "models=" + mr_explicit.string();
        const engine::Options hset_exp = parse_eng2({hset_exp_str}, hset_next);
        require(hset_exp.has_explicit_models && parse_eng2({"lora=a.safetensors"}, hset_exp).has_explicit_models,
                "explicit --models sets and retains has_explicit_models across h3_set");
        require(!parse_eng2({"reset=on"}, hset_exp).has_explicit_models, "reset=on clears has_explicit_models");

        const cli::DoctorReport dr_multi = cli::collect_doctor_report(0);
        require(dr_multi.roots.size() == 2 && dr_multi.write_dir == mr_tela &&
                    dr_multi.checkpoints.size() == 2 && dr_multi.checkpoints[0].family == "h3",
                "doctor aggregates mixed tela+comfyui roots and deduplicates colliding checkpoints");
        const auto dj = cli::doctor::to_json(dr_multi);
        require(dj["models"]["dir"] == mr_tela.string() && dj["models"]["write_dir"] == mr_tela.string() &&
                    dj["models"]["roots"].size() == 2 && dj["models"]["roots"][0]["source"] == "tela" &&
                    dj["models"]["roots"][0]["exists"] == true && dj["models"]["roots"][1]["source"] == "comfyui" &&
                    dj["models"]["checkpoints"][0]["family"] == "h3" &&
                    dj["models"]["checkpoints"][0]["capabilities"]["video"] == true,
                "doctor JSON exposes roots, write_dir, family, capabilities, and backwards-compatible dir");
        const std::string dtxt = cli::format_doctor_text(dr_multi, false);
        require(dtxt.find("[tela]") != std::string::npos && dtxt.find("[comfyui]") != std::string::npos &&
                    dtxt.find("write=" + mr_tela.string()) != std::string::npos &&
                    dtxt.find("shadows ") != std::string::npos,
                "doctor text displays ordered roots, write_dir, and shadow notes: " + dtxt);
        const cli::DoctorReport dr_iso = cli::collect_doctor_report(0, mr_explicit);
        require(dr_iso.roots.size() == 1 && dr_iso.roots[0].source == "explicit" && dr_iso.checkpoints.empty(),
                "doctor --models isolates single root");
      }
      {
        const model::Options kf = parse({"first-frame=start.png", "last-frame=end.png"});
        require(kf.first_frame == "start.png" && kf.last_frame == "end.png", "first-frame and last-frame parse");
        const model::Options kf_u = parse({"first_frame=a.png", "last_frame=b.png"});
        require(kf_u.first_frame == "a.png" && kf_u.last_frame == "b.png", "underscore first_frame and last_frame parse");
        const model::Options kf_clr = parse({"first_frame=off", "last-frame=none"}, kf);
        require(kf_clr.first_frame.empty() && kf_clr.last_frame.empty(), "first_frame=off and last-frame=none clear");
        expect_rejected("first-frame=", "first-frame");
        expect_rejected("last-frame=", "last-frame");
        const CliResult hlp_kf = run_h3(h3_bin, {"--help"});
        require(hlp_kf.output.find("--first-frame <path>") != std::string::npos &&
                    hlp_kf.output.find("--last-frame <path>") != std::string::npos,
                "--help lists --first-frame and --last-frame");
        expect_cli(h3_bin, {"render", "--first-frame", "/no/such/start.png", "--prompt", "hi", "-o", "out.mp4"},
                   {"no such first frame"});
        expect_cli(h3_bin, {"render", "--last-frame", "/no/such/end.png", "--prompt", "hi", "-o", "out.mp4"},
                   {"no such last frame"});
        expect_cli(h3_bin,
                   {"render", "--first-frame", sheet_bmp.string(), "--guides", batch_list.string(), "--prompt", "hi",
                    "-o", (scratch / "out").string()},
                   {"cannot be combined"});

        const model::Options def_opts;
        require(def_opts.pack.keyframe_until == 0.f && !def_opts.pack.is_remake && def_opts.pack.pins.empty(),
                "default keyframe_until is 0.f (FL2VA never drops keyframes)");

        const model::Options preset_only = parse({"preset=viggle-remake"});
        require(preset_only.pack.is_remake && preset_only.pack.sampler == h3::model::Sampler::euler &&
                    preset_only.cfg_scale == 1.0f && preset_only.pack.knots.size() == 7 &&
                    preset_only.pack.audio_mode == engine::AudioMode::forced &&
                    std::abs(preset_only.pack.megapixels - 0.38) < 1e-6 &&
                    preset_only.pack.keyframe_until == 0.9f &&
                    preset_only.attention.variant == h3::plan::Variant::spark &&
                    preset_only.loras.empty() && preset_only.checkpoint.empty(),
                "--preset viggle-remake resolves by name and sets all remake fields");

        const model::Options preset_ckpt = parse({"preset=viggle-remake", "checkpoint=viggle_remake_swap.safetensors"});
        require(preset_ckpt.pack.knots == preset_only.pack.knots &&
                    preset_ckpt.checkpoint == "viggle_remake_swap.safetensors",
                "--preset viggle-remake --checkpoint preserves preset knots");

        const model::Options rm = parse({"remake=on", "pins=0, 45", "keyframe-until=0.85"});
        require(rm.pack.is_remake && (rm.pack.pins == std::vector<int>{0, 45}) && rm.pack.keyframe_until == 0.85f,
                "remake, pins, and keyframe-until parse");
        const model::Options rm_clr = parse({"remake=off", "pins=none", "keyframe_until=0.0"}, rm);
        require(!rm_clr.pack.is_remake && rm_clr.pack.pins.empty() && rm_clr.pack.keyframe_until == 0.f,
                "remake/pins clearing and underscore alias");
        require(parse({"pins="}, rm).pack.pins.empty() &&
                    (parse({"pins=12 184"}).pack.pins == std::vector<int>{12, 184}) &&
                    !parse({"pins=0"}).pack.is_remake,
                "empty/space pins parse and --pins does not silently toggle remake");
        require((parse({"pins=none,0"}).pack.pins == std::vector<int>{-1, 0}) &&
                    (parse({"pins=0,none"}).pack.pins == std::vector<int>{0, -1}) &&
                    (parse({"pins=OFF, 12"}).pack.pins == std::vector<int>{-1, 12}) &&
                    (parse({"pins=-,x,7"}).pack.pins == std::vector<int>{-1, -1, 7}),
                "per-entry none/off/-/x leave that --ref unpinned while a bare none still clears every pin");
        expect_rejected("remake=maybe", "remake");
        expect_rejected("pins=-1", "pins");
        expect_rejected("pins=abc", "pins");
        expect_rejected("pins=none,-2", "pins");
        expect_rejected("keyframe-until=-0.1", "keyframe-until");
        expect_rejected("keyframe-until=1.5", "keyframe-until");
        require(hlp_kf.output.find("--remake") != std::string::npos &&
                    hlp_kf.output.find("--pins") != std::string::npos &&
                    hlp_kf.output.find("--keyframe-until") != std::string::npos &&
                    hlp_kf.output.find("--gpu-limit") != std::string::npos &&
                    hlp_kf.output.find("TELA_GPU_LIMIT") != std::string::npos &&
                    hlp_kf.output.find("--short-edge") == std::string::npos,
                "--help lists remake/pins/keyframe-until/gpu-limit without short-edge");

        require(base.gpu_limit == 100 && !base.has_explicit_gpu_limit, "gpu-limit defaults to 100");
        require(parse({"gpu-limit=50"}).gpu_limit == 50 && parse({"gpu-limit=60%"}).gpu_limit == 60 &&
                    parse({"gpu_limit=10"}).gpu_limit == 10 && parse({"gpu-limit=10%"}).gpu_limit == 10 &&
                    parse({"gpu-limit=100"}).gpu_limit == 100 && parse({"gpu-limit=100%"}).gpu_limit == 100 &&
                    parse({"gpu-limit=off"}).gpu_limit == 100 && parse({"gpu-limit=AUTO"}).gpu_limit == 100 &&
                    parse({"gpu-limit=60"}).has_explicit_gpu_limit,
                "gpu-limit parses 10..100[%], off, and auto");
        const model::Options gl_reset = parse({"reset=on"}, parse({"gpu-limit=50"}));
        require(gl_reset.gpu_limit == 100 && !gl_reset.has_explicit_gpu_limit, "reset=on clears gpu_limit");
        for (const char* bad_gl : {"gpu-limit=", "gpu-limit=9", "gpu-limit=9%", "gpu-limit=0", "gpu-limit=-10",
                                   "gpu-limit=101", "gpu-limit=101%", "gpu-limit=%", "gpu-limit=60%%",
                                   "gpu-limit=off%", "gpu-limit=on", "gpu-limit=bogus"})
          expect_rejected(bad_gl, "gpu-limit");

        {
          const fs::path pika_file = scratch / "pika_h3_flex_ref2va_v1_bf16.safetensors";
          const fs::path pika_link = scratch / "pika_alias.safetensors";
          const fs::path style_file = scratch / "style.safetensors";
          std::ofstream(pika_file) << "stub";
          std::ofstream(style_file) << "stub";
          std::error_code ec;
          fs::create_symlink(fs::absolute(pika_file), pika_link, ec);

          std::vector<lora::File> same_bare = {
              {.path = "pika_h3_flex_ref2va_v1_bf16.safetensors", .strength = 1.f},
              {.path = "pika_h3_flex_ref2va_v1_bf16.safetensors", .strength = 0.5f, .apply = lora::Apply::branch},
          };
          std::size_t n_auto = 1;
          engine::dedupe_auto_preset_loras(same_bare, n_auto);
          require(n_auto == 0 && same_bare.size() == 1 && same_bare[0].strength == 0.5f &&
                      same_bare[0].apply == lora::Apply::branch,
                  "dedupe_auto_preset_loras drops duplicate implicit preset LoRA and keeps user strength/mode");

          std::vector<lora::File> with_style = {
              {.path = pika_file, .strength = 1.f},
              {.path = style_file, .strength = 0.4f},
          };
          n_auto = 1;
          engine::dedupe_auto_preset_loras(with_style, n_auto);
          require(n_auto == 1 && with_style.size() == 2,
                  "dedupe_auto_preset_loras preserves implicit preset LoRA alongside distinct style LoRA");

          if (!ec) {
            std::vector<lora::File> same_link = {
                {.path = pika_file, .strength = 1.f},
                {.path = pika_link, .strength = 1.f},
            };
            n_auto = 1;
            engine::dedupe_auto_preset_loras(same_link, n_auto);
            require(n_auto == 0 && same_link.size() == 1 && same_link[0].path == pika_link,
                    "dedupe_auto_preset_loras deduplicates equivalent paths via fs::equivalent");
          }

          std::vector<lora::File> explicit_dup = {
              {.path = pika_file, .strength = 1.f},
              {.path = pika_file, .strength = 1.f},
          };
          n_auto = 0;
          engine::dedupe_auto_preset_loras(explicit_dup, n_auto);
          require(explicit_dup.size() == 2,
                  "dedupe_auto_preset_loras does not alter explicit user LoRAs when auto_preset_lora_count == 0");
        }

        const fs::path aud_a = scratch / "voice1.wav", aud_b = scratch / "voice2.wav";
        const fs::path shots_file = scratch / "multi_audio_shots.json";
        std::ofstream(aud_a) << "stub";
        std::ofstream(aud_b) << "stub";
        std::ofstream(shots_file) << R"([{"prompt":"<Audio 1> <Audio 2>","ref":[")"
                                  << aud_a.generic_string() << R"(",")" << aud_b.generic_string() << R"("]}])";
        const std::string out_mp4 = (scratch / "out.mp4").string();
        for (const auto& [args, want] : std::vector<std::pair<std::vector<std::string>, std::vector<std::string>>>{
                 {{"render", "--ref", aud_a.string(), "--ref", "/no/such/voice2.wav", "--prompt", "hi", "-o", out_mp4},
                  {"no such audio", "voice2.wav"}},
                 {{"render", "--ref", aud_a.string(), "--ref", aud_b.string(), "--audio", "forced", "--prompt", "hi", "-o", out_mp4},
                  {"forced audio", "2 audio refs", "--audio generate"}},
                 {{"render", "--ref", aud_a.string(), "--ref", aud_b.string(), "--ref", aud_a.string(), "--audio", "forced", "--prompt", "hi", "-o", out_mp4},
                  {"forced audio", "3 audio refs", "--audio generate"}},
                 {{"render", "--shots", "@" + shots_file.string(), "--audio", "forced", "-o", out_mp4},
                  {"forced audio", "2 audio refs", "--audio generate"}},
             })
          expect_cli(h3_bin, args, want);
      }
      cleanup();
    } catch (...) {
      cleanup();
      throw;
    }
  });
}
