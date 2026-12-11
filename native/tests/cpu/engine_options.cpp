#include "check.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/safetensors.h"
#include "doctor.h"
#include "render_spec.h"
#include "tela/engine.h"
#include "models/common/quantize.h"
#include "engine/options.h"
#include "engine/pipeline.h"
#include "models/h3/dit.h"
#include "models/h3/dit_sampler_internal.h"
#include "models/h3/options.h"
#include "nn/ctx.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <string>
#include <vector>

#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

namespace engine = tela::engine;
namespace model = tela::model;
namespace cli = tela::cli;
namespace plan = tela::plan;
namespace lora = tela::lora;
namespace linear = tela::linear;
namespace attn = tela::attn;
namespace gpu = tela::gpu;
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
  tela::os::Process proc(argv, false, true, true);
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
  const tela::TensorView tv{tela::Dtype::bf16, {1, static_cast<std::int64_t>(elems)},
                          reinterpret_cast<const std::byte*>(w.data()), w.size() * 2};
  std::vector<std::pair<std::string, tela::TensorView>> tensors = {{"blocks.0.attn.qkv_proj.weight", tv}};
  if (with_audio) tensors.emplace_back("audio_patch_proj.weight", tv);
  tela::write_safetensors(path, tensors);
}

}

namespace sampler_tests {

using namespace tela::model;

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
      {"res_2s", Sampler::res_2s, 0, false},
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
    check::require(tela::parse::named("sampler", tc.name, sampler_names) == tc.sampler,
                   std::string("parse failed for ") + tc.name);
    check::require(tela::parse::name_of(sampler_names, tc.sampler) == tc.name,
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
  const std::string refused = check::error_of([] { tela::parse::named("sampler", "heun", sampler_names); });
  check::require(refused.find("heun") != std::string::npos && refused.find("er_sde") != std::string::npos,
                 "unknown sampler error must list known samplers: " + refused);
  check::require(!check::error_of([] { tela::parse::named("sampler", "", sampler_names); }).empty(), "empty sampler must throw");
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
        if (stage_count(smp) < 2 && (history_count(smp) < 1 || i < 1))
          check::require(c.w1 == 0.f, "w1 must be zero when unused");
        if (stage_count(smp) >= 2 && !has_substep(smp, sc.sigmas, i))
          check::require(c.w1 == 0.f, "w1 must be zero on terminal multistage step");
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
  model.profile.precision.weights = tela::linear::Format::bf16;
  model.profile.precision.linear = tela::linear::Path::base;
  const detail::DitScratchBytes sc = detail::measure_dit_scratch(model, 64, 16, 0, tela::plan::Settings{}, 0);
  check::require(sc.out_scratch == 0, "BF16 DiT without branch LoRA must measure 0 out_scratch bytes");
  alignas(256) std::byte floor_buf[256]{};
  tela::nn::Ctx ok = tela::nn::Ctx::over(floor_buf, sc.out_scratch, nullptr);
  check::require(!ok.is_measuring(), "non-null 256 B floor buffer with 0 limit must not be measuring");
  check::require(!check::error_of([&] { (void)tela::nn::Ctx::over(nullptr, sc.out_scratch, nullptr); }).empty(),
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

using namespace tela;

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

void test_spectral_trace() {
  namespace spec = tela::spectral;
  const model::Options defaults = parse({});
  require(defaults.spectral.mode == spec::Mode::off && !defaults.spectral.active(), "spectral-trace defaults off");
  require(defaults.spectral.delta == 0.01f && defaults.spectral.min_scale == 0.f, "spectral delta and min-scale defaults");
  require(defaults.spectral.calib_path.empty() && defaults.spectral.schedule_spec.empty(), "spectral calib and schedule default empty");
  require(parse({"spectral-trace=off"}).spectral.mode == spec::Mode::off, "spectral-trace=off");
  require(parse({"spectral-trace=on"}).spectral.mode == spec::Mode::online, "spectral-trace=on maps to online");
  require(parse({"spectral-trace=ON"}).spectral.mode == spec::Mode::online, "spectral-trace is case-insensitive");
  require(parse({"spectral-trace=fixed", "spectral-schedule=30x54@0,38x68@1"}).spectral.mode == spec::Mode::fixed, "spectral-trace=fixed");
  require(parse({"spectral-trace=off"}, parse({"spectral-trace=on"})).spectral.mode == spec::Mode::off, "spectral-trace=off clears");
  require(parse({"spectral-delta=0.05"}).spectral.delta == 0.05f, "spectral-delta parses");
  require(parse({"spectral-min-scale=0"}).spectral.min_scale == 0.f, "spectral-min-scale=0 is auto");
  require(parse({"spectral-min-scale=0.5"}).spectral.min_scale == 0.5f && parse({"spectral-min-scale=1"}).spectral.min_scale == 1.f,
          "spectral-min-scale parses (0, 1]");
  require(parse({"spectral-calib=calib.json"}).spectral.calib_path == "calib.json", "spectral-calib parses a path");
  require(parse({"spectral-calib=none"}, parse({"spectral-calib=calib.json"})).spectral.calib_path.empty(), "spectral-calib=none clears");
  require(parse({"spectral-schedule=0.65@0,1.0@2"}).spectral.schedule_spec == "0.65@0,1.0@2", "spectral-schedule keeps the spec verbatim");
  const model::Options serve_base = parse({"spectral-trace=fixed", "spectral-schedule=0.65@0,1.0@2"});
  for (const char* mode : {"spectral-trace=off", "spectral-trace=on"}) {
    const model::Options next = parse({mode}, serve_base);
    require(next.spectral.schedule_spec.empty() && check::error_of([&] { model::check_spectral(next); }).empty(),
            std::string(mode) + " clears the inherited serve schedule");
  }
  require(parse({"spectral-delta=0.05"}, serve_base).spectral.schedule_spec == "0.65@0,1.0@2", "unrelated override keeps the schedule");
  require(parse({"spectral-trace=fixed"}, serve_base).spectral.schedule_spec == "0.65@0,1.0@2", "fixed re-request keeps the schedule");
  require(check::error_of([&] { model::check_spectral(parse({"spectral-schedule=0.65@0,1.0@2", "spectral-trace=off"}, serve_base)); })
              .find("spectral-schedule") != std::string::npos,
          "same-call schedule + trace=off is still rejected (schedule first)");
  require(check::error_of([&] { model::check_spectral(parse({"spectral-trace=off", "spectral-schedule=0.65@0,1.0@2"}, serve_base)); })
              .find("spectral-schedule") != std::string::npos,
          "same-call schedule + trace=off is still rejected (trace first)");
  expect_rejected("spectral-trace=maybe", "spectral-trace");
  expect_rejected("spectral-trace=", "spectral-trace");
  for (const char* bad : {"spectral-delta=0", "spectral-delta=1", "spectral-delta=-0.1", "spectral-delta=nan", "spectral-delta=abc"})
    expect_rejected(bad, "spectral-delta");
  for (const char* bad : {"spectral-min-scale=-0.1", "spectral-min-scale=1.5", "spectral-min-scale=nan", "spectral-min-scale=x"})
    expect_rejected(bad, "spectral-min-scale");
  expect_rejected("spectral-calib=", "spectral-calib");
  expect_rejected("spectral-schedule=", "spectral-schedule");

  const auto checked = [](std::vector<std::string_view> pairs) {
    return check::error_of([&] { model::check_spectral(parse(std::move(pairs))); });
  };
  require(checked({}).empty() && checked({"spectral-trace=on"}).empty(), "off and on pass the spectral check");
  require(checked({"spectral-trace=fixed", "spectral-schedule=0.65@0,1.0@2"}).empty(), "fixed with a schedule passes");
  require(checked({"spectral-trace=fixed"}).find("spectral-schedule") != std::string::npos, "fixed without a schedule is rejected");
  require(checked({"spectral-trace=on", "spectral-schedule=0.65@0,1.0@2"}).find("spectral-schedule") != std::string::npos,
          "a schedule with on is rejected");
  require(checked({"spectral-schedule=0.65@0,1.0@2"}).find("spectral-schedule") != std::string::npos,
          "a schedule with spectral-trace off is rejected");
  require(checked({"spectral-trace=on", "window-frames=17"}).find("window-frames") != std::string::npos, "spectral + windowed is rejected");
  require(checked({"spectral-trace=on", "remake=on"}).find("remake") != std::string::npos, "spectral + remake is rejected");
  require(checked({"spectral-trace=on", "diff-diffusion=on"}).find("diff-diffusion") != std::string::npos,
          "spectral + diff-diffusion on is rejected");
  require(checked({"spectral-trace=on", "diff-diffusion=auto"}).empty() && checked({"spectral-trace=on", "diff-diffusion=off"}).empty(),
          "spectral allows diff-diffusion auto and off");
  require(checked({"spectral-trace=on", "canvas=c.png"}).find("canvas") != std::string::npos, "spectral + canvas is rejected");
  require(checked({"spectral-trace=on", "mask=m.png"}).find("mask") != std::string::npos, "spectral + mask is rejected");
  require(checked({"spectral-trace=on", "facefix=on"}).find("facefix") != std::string::npos, "spectral + facefix is rejected");
  require(checked({"spectral-trace=on", "resume-step=1"}).find("resume-step") != std::string::npos, "spectral + resume-step is rejected");
  require(checked({"spectral-trace=on", "stop-after-step=2"}).find("stop-after-step") != std::string::npos,
          "spectral + stop-after-step is rejected");
  for (const char* sampler : {"res_2s", "euler_ancestral", "er_sde", "dpmpp_2m_sde", "dpmpp_3m_sde"})
    require(checked({"spectral-trace=on", std::string("sampler=") + sampler}).find("single-stage sampler") != std::string::npos,
            std::string("spectral + ") + sampler + " is rejected upfront");
  require(checked({"spectral-trace=on"}).empty() && checked({"spectral-trace=fixed", "spectral-schedule=0.65@0,1.0@2"}).empty(),
          "an omitted --sampler passes upfront; head defaults and check_request decide later");
  require(checked({"spectral-trace=on", "controlnet=union.safetensors", "control=depth.mp4"}).find("controlnet") != std::string::npos,
          "spectral + controlnet is rejected");
  require(checked({"spectral-trace=on", "latent-upscaler=up.safetensors"}).find("latent-upscaler") != std::string::npos,
          "spectral + latent-upscaler is rejected");
  require(checked({"spectral-trace=on", "keyframe-until=0.5"}).find("keyframe-until") != std::string::npos,
          "spectral + keyframe-until > 0 is rejected");
  require(checked({"spectral-trace=on", "denoise=0.6"}).find("denoise") != std::string::npos,
          "spectral + denoise < 1 is rejected");
  require(checked({"spectral-trace=on", "keyframe-until=0", "denoise=1"}).empty(),
          "spectral allows keyframe-until=0 and denoise=1");
  require(checked({"spectral-trace=on", "sampler=lcm"}).empty() && checked({"spectral-trace=on", "sampler=euler"}).empty() &&
              checked({"spectral-trace=on", "sampler=res_multistep"}).empty(),
          "spectral allows single-stage samplers");
  require(checked({"window-frames=17", "remake=on", "canvas=c.png"}).empty(), "the spectral conflicts apply only when spectral is on");

  model::Options a, b;
  b.spectral.mode = spec::Mode::online, b.spectral.delta = 0.05f;
  const gpu::Precision w8a8{.weights = linear::Format::int8, .linear = linear::Path::base};
  const std::vector<lora::File> no_loras;
  require(!model::needs_weight_reload(true, a, b, w8a8, w8a8, no_loras, no_loras), "spectral options never reload weights");
}

void test_spectral_model_spec() {
  const engine::ModelSpec unsupported{.family = "seedvr2", .supports_spectral_trace = false};
  const engine::ModelSpec video_model{.family = "h3", .supports_video = true, .supports_spectral_trace = true};
  const auto validate = [](std::vector<std::string_view> pairs, const engine::ModelSpec& spec) {
    return check::error_of([&] { engine::validate_spectral_trace(engine::parse(pairs), spec); });
  };
  for (const char* pair : {"spectral-trace=on", "spectral-trace=fixed"}) {
    require(validate({pair}, unsupported).find("does not support") != std::string::npos,
            std::string(pair) + " is rejected on a model without spectral tracing");
    require(validate({pair}, video_model).empty(), std::string(pair) + " is accepted on a model with spectral tracing");
  }
  require(validate({"spectral-trace=on", "spectral-trace=off"}, unsupported).empty(),
          "spectral-trace=on then off leaves no active tracing, so a model without support accepts it");
  require(validate({"spectral-trace=off"}, unsupported).empty() && validate({}, unsupported).empty(),
          "spectral-trace=off and no spectral flag pass on any model");

  for (const char* key : {"spectral-trace", "spectral-delta", "spectral-min-scale", "spectral-schedule", "spectral-calib"}) {
    const engine::OptionDef* def = engine::find_option(key);
    require(def != nullptr, std::string(key) + " is a model-agnostic engine option");
    require(def->http == (std::string_view(key) == "spectral-calib" ? engine::HttpPolicy::deny : engine::HttpPolicy::allow),
            std::string(key) + " has the right HTTP policy");
  }
  const engine::Options parsed = engine::parse(std::vector<std::string_view>{"spectral-trace=fixed", "spectral-schedule=0.65@0,1.0@2",
                                                                        "spectral-delta=0.02", "spectral-min-scale=0.5"});
  require(parsed.spectral.mode == tela::spectral::Mode::fixed && parsed.spectral.schedule_spec == "0.65@0,1.0@2" &&
              parsed.spectral.delta == 0.02f && parsed.spectral.min_scale == 0.5f && parsed.extra.empty(),
          "spectral flags parse into engine::Options without leaking into opts.extra");
}


}

int main() {
  return check::run("engine_options", [] {
    sampler_tests::run();
    capability_tests::run();
    test_spectral_trace();
    test_spectral_model_spec();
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
    require(base.vae_decode_precision == tela::vae::DecodePrecision::int8 &&
                loaded.vae_decode_precision == tela::vae::DecodePrecision::int8 &&
                engine::CodecPaths{}.vae_decode_precision == tela::vae::DecodePrecision::int8,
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
                q.vae_decode_precision == tela::vae::DecodePrecision::int8 &&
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
                parse({"quant=vae-video-dec=int4"}).vae_decode_precision == tela::vae::DecodePrecision::int4 &&
                parse({"quant=vae-video-dec=int8:bf16"}).vae_decode_precision == tela::vae::DecodePrecision::int8_bf16 &&
                parse({"quant=VAE-VIDEO-DEC=INT8:BF16"}).vae_decode_precision == tela::vae::DecodePrecision::int8_bf16 &&
                parse({"quant=vae-video-dec=int8"}).vae_decode_precision == tela::vae::DecodePrecision::int8,
            "quant=attn-sparse=fp8 and quant=vae-video-dec=int8|int8:bf16|int4 parse cleanly");
    const model::Options q2 = parse({"quant=DIT=INT8", "quant=ATTN-DENSE=INT8", "quant=VAE-VIDEO-DEC=INT8"}, q);
    require(q2.overrides.weights == linear::Format::int8 && q2.overrides.dense == attn::Path::mma_int8 &&
                q2.video_vae_decode == model::k_vae_int8_file && !q2.is_vae_encode_int8,
            "incremental quant updates (tela_set path) and case-insensitivity");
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
                  qp.vae_decode_precision == tela::vae::DecodePrecision::int8 &&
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
    require(base.text_precision == tela::text_encoder::WeightPrecision::int8 &&
                !base.has_explicit_text_precision &&
                parse({"quant=text=int4"}).text_precision == tela::text_encoder::WeightPrecision::int4 &&
                parse({"quant=text=w4a8"}).text_precision == tela::text_encoder::WeightPrecision::w4a8 &&
                parse({"quant=text=w4a8"}).text_encoder == model::k_text_w4a8_file &&
                parse({"quant=text=nvfp4"}).text_precision == tela::text_encoder::WeightPrecision::nvfp4 &&
                parse({"quant=text=nvfp4"}).text_encoder == model::k_text_nvfp4_file &&
                parse({"quant=text=nvfp4a8"}).text_precision == tela::text_encoder::WeightPrecision::nvfp4a8 &&
                parse({"quant=text=nvfp4a8"}).text_encoder == model::k_text_nvfp4_file &&
                parse({"quant=text=bf16"}).text_precision == tela::text_encoder::WeightPrecision::bf16 &&
                parse({"quant=text=bf16"}).text_encoder == model::k_text_bf16_file &&
                !parse({"quant=text=nvfp4", "quant=text=auto"}).has_explicit_text_precision &&
                parse({"text-encoder=custom.safetensors", "quant=text=w4a8"}).text_encoder == "custom.safetensors" &&
                parse({"text-encoder=custom.safetensors", "quant=text=nvfp4"}).text_encoder == "custom.safetensors" &&
                parse({"quant=text=int4", "quant=text=int8"}).text_precision == tela::text_encoder::WeightPrecision::int8,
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
      const model::Options pr = parse({"prompt-refs=s2,g0,s0,s2"});
      require(pr.prompt_refs.sheets == std::vector<int>({0, 2}) && pr.prompt_refs.guides == std::vector<int>({0}) &&
                  pr.pack.prompt_refs == pr.prompt_refs && parse({"prompt-refs=none"}, pr).pack.prompt_refs.empty(),
              "prompt-refs parses sorted unique sheet/guide indices and clears on none");
      expect_rejected("prompt-refs=x0", "prompt-refs");
      expect_rejected("prompt-refs=s-1", "prompt-refs");
      expect_rejected("ref-vae=off", "ref-vae");
      {
        const engine::ModelSpec unsup{.family = "seedvr2", .supports_prompt_refs = false};
        const engine::ModelSpec sup{.family = "h3", .supports_prompt_refs = true};
        require(check::error_of([&] { engine::validate_prompt_refs(pr, unsup); }).find("does not support") !=
                        std::string::npos &&
                    check::error_of([&] { engine::validate_prompt_refs(pr, sup); }).empty() &&
                    check::error_of([&] { engine::validate_prompt_refs(engine::Options{}, unsup); }).empty(),
                "validate_prompt_refs rejects unsupported families and accepts supports_prompt_refs=true");
      }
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
    require(base.attention.swiglu_quant && !parse({"swiglu-quant=off"}).attention.swiglu_quant &&
                !parse({"swiglu_quant=off"}).attention.swiglu_quant &&
                parse({"swiglu-quant=off", "swiglu-quant=on"}).attention.swiglu_quant,
            "swiglu-quant parses through engine options and defaults to on");
    expect_rejected("swiglu-quant=auto", "swiglu-quant");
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
              "tela_set window-blend=pin resets carry_frames from pin:22");
      const model::Options w4 = parse({"window-blend=warmup:4:22"});
      require(parse({"window-blend=auto"}, w4).window_blend == WindowBlend{WindowBlendMode::auto_, -1, 0} &&
                  parse({"reset=on"}, w4).window_blend == WindowBlend{WindowBlendMode::auto_, -1, 0},
              "tela_set window-blend=auto and reset=on converge cleanly");
      for (const char* bad_wb : {"window-blend=", "window-blend=bogus", "window-blend=average:4",
                                 "window-blend=auto:1", "window-blend=pin:3", "window-blend=pin:22:extra",
                                 "window-blend=warmup:0", "window-blend=warmup:-1", "window-blend=warmup:4:3",
                                 "window-blend=warmup:4:5:extra"}) {
        expect_rejected(bad_wb, "window-blend");
      }
    }
    {
      using engine::AudioWindow;
      require(!base.pack.has_audio_window() && !base.pack.is_partial_audio_lock(),
              "audio window defaults to off");
      const model::Options aw_s = parse({"audio=forced:0.4s-2.8s"});
      require(aw_s.pack.audio_mode == engine::AudioMode::forced && aw_s.pack.audio_window == AudioWindow{400, 2800} &&
                  aw_s.pack.has_audio_window() && aw_s.pack.is_partial_audio_lock() && aw_s.pack.needs_audio_decode(),
              "audio=forced:0.4s-2.8s parses float seconds");
      const model::Options aw_ms = parse({"audio=forced:400ms-2800ms"});
      require(aw_ms.pack.audio_window == AudioWindow{400, 2800}, "audio=forced:400ms-2800ms parses integer ms");
      const model::Options aw_mix = parse({"audio=FORCED:0s-1500ms"});
      require(aw_mix.pack.audio_window == AudioWindow{0, 1500}, "audio=FORCED:0s-1500ms accepts mixed units and case");
      require(!parse({"audio=forced"}, aw_s).pack.has_audio_window() &&
                  !parse({"audio=generate"}, aw_s).pack.has_audio_window() &&
                  !parse({"audio=none"}, aw_s).pack.has_audio_window() &&
                  !parse({"reset=on"}, aw_s).pack.has_audio_window(),
              "audio=forced/generate/none and reset=on clear previous audio window");
      for (const char* bad_aw : {"audio=generate:0.4s-2.8s", "audio=none:0.4s-2.8s", "audio=forced:",
                                 "audio=forced:300-800", "audio=forced:0.4s", "audio=forced:0.4s-0.4s",
                                 "audio=forced:2.8s-0.4s", "audio=forced:400ms-400ms", "audio=forced:800ms-300ms",
                                 "audio=forced:-0.4s-2.8s", "audio=forced:0.4s--2.8s", "audio=forced:400.5ms-800ms",
                                 "audio=forced:0.4s-", "audio=forced:-2.8s", "audio=forced:0.1s-0.2s-0.3s",
                                 "audio=forced:abc-def", "audio=forced:999999999s-1000000000s",
                                 "audio=forced:999999999999ms-9999999999999ms", "audio-window=300-800"}) {
        expect_rejected(bad_aw, "audio");
      }

      const cli::AudioSpec s1 = cli::parse_audio_spec("voice.wav:0.4s-2.8s");
      require(!s1.is_mode && s1.path == "voice.wav" && s1.option_value == "forced:0.4s-2.8s",
              "parse_audio_spec splits voice.wav:0.4s-2.8s");
      const cli::AudioSpec s2 = cli::parse_audio_spec(R"(D:\audio\voice.wav:400ms-2800ms)");
      require(!s2.is_mode && s2.path == R"(D:\audio\voice.wav)" && s2.option_value == "forced:400ms-2800ms",
              "parse_audio_spec handles Windows drive path with :START-END");
      const cli::AudioSpec s3 = cli::parse_audio_spec(R"(C:\dir\voice.wav)");
      require(!s3.is_mode && s3.path == R"(C:\dir\voice.wav)" && s3.option_value.empty(),
              "parse_audio_spec preserves Windows path without range");
      const cli::AudioSpec s4 = cli::parse_audio_spec("C:voice.wav");
      require(!s4.is_mode && s4.path == "C:voice.wav" && s4.option_value.empty(),
              "parse_audio_spec preserves Windows drive-relative path without range");
      const cli::AudioSpec s5 = cli::parse_audio_spec("C:voice.wav:0.4s-2.8s");
      require(!s5.is_mode && s5.path == "C:voice.wav" && s5.option_value == "forced:0.4s-2.8s",
              "parse_audio_spec splits Windows drive-relative path with range");
      const cli::AudioSpec s6 = cli::parse_audio_spec("clip-1-2.wav");
      require(!s6.is_mode && s6.path == "clip-1-2.wav" && s6.option_value.empty(),
              "parse_audio_spec preserves hyphenated filename without range");
      const cli::AudioSpec s7 = cli::parse_audio_spec("my:clip.wav");
      require(!s7.is_mode && s7.path == "my:clip.wav" && s7.option_value.empty(),
              "parse_audio_spec preserves colon filename when suffix is not a time window");
      const cli::AudioSpec s8 = cli::parse_audio_spec("forced:0.4s-2.8s");
      require(s8.is_mode && s8.path.empty() && s8.option_value == "forced:0.4s-2.8s",
              "parse_audio_spec parses forced:0.4s-2.8s");
      for (const char* bad_spec : {"", "generate:0.4s-2.8s", "none:0.4s-2.8s", "voice.wav:300-800",
                                   "voice.wav:2.8s-0.4s", "voice.wav:0.4s-0.4s", ":0.4s-2.8s",
                                   R"(C:\dir\voice.wav:300-800)"}) {
        bool threw = false;
        try {
          (void)cli::parse_audio_spec(bad_spec);
        } catch (const std::exception&) {
          threw = true;
        }
        require(threw, std::string("parse_audio_spec rejects ") + bad_spec);
      }

      cli::RenderSpec spec;
      cli::apply_spec_field(spec, "audio", R"(D:\audio\voice.wav:0.4s-2.8s)", cli::SpecPolicy::local_fs);
      require(spec.refs.size() == 1 && spec.refs[0] == R"(D:\audio\voice.wav)" &&
                  spec.options.size() == 1 && spec.options[0] == "audio=forced:0.4s-2.8s",
              "apply_spec_field splits local audio path and forced window");
    }

    {
      const cli::ParsedRef match_ref = cli::parse_ref_spec("face.png:match");
      require(match_ref.kind == cli::RefKind::image && match_ref.mp == 0.0 && match_ref.short_edge == 0,
              "parse_ref_spec maps face.png:match to the default generation area");
      const cli::ParsedRef max_ref = cli::parse_ref_spec("face.png:max");
      require(max_ref.kind == cli::RefKind::image && max_ref.mp == 0.0 && max_ref.short_edge == cli::k_ref_max_short_edge,
              "parse_ref_spec maps face.png:max to the 2048 short-edge cap");
      const cli::ParsedRef max_win = cli::parse_ref_spec("face.png:max:w1-2");
      require(max_win.short_edge == cli::k_ref_max_short_edge && max_win.window_mask != 0,
              "parse_ref_spec combines :max with a window scope");
      const cli::ParsedRef win_max = cli::parse_ref_spec("face.png:w1-2:max");
      const cli::ParsedRef win_match = cli::parse_ref_spec("face.png:w0,2:match");
      require(win_max.path == max_win.path && win_max.short_edge == max_win.short_edge &&
                  win_max.window_mask == max_win.window_mask && win_match.short_edge == 0 && win_match.window_mask == 5ull,
              "parse_ref_spec reads the size suffix on either side of :w");
      const cli::ParsedRef area_ref = cli::parse_ref_spec("face.png:0.92mp");
      require(area_ref.mp == 0.92 && area_ref.short_edge == 0, "parse_ref_spec leaves an explicit area suffix alone");
      const cli::ParsedRef drive_ref = cli::parse_ref_spec(R"(C:\refs\face.png:max)");
      require(drive_ref.short_edge == cli::k_ref_max_short_edge && drive_ref.path == R"(C:\refs\face.png)",
              "parse_ref_spec reads :max after a Windows drive path");
      const cli::RefBundle bundle = cli::parse_refs({"face.png:w0:max", "tail.mp4:0.23mp:w0"});
      require(bundle.sheets.size() == 1 && bundle.sheets[0].short_edge == cli::k_ref_max_short_edge &&
                  bundle.sheets[0].window_mask == 1ull && bundle.guides.size() == 1,
              "parse_refs keeps :max on the image sheet only");

      const cli::ParsedRef prompt_ref = cli::parse_ref_spec("mood.png:1mp:prompt");
      const cli::ParsedRef prompt_first = cli::parse_ref_spec("mood.png:prompt:1mp");
      const cli::ParsedRef prompt_max = cli::parse_ref_spec("mood.png:prompt:max");
      require(prompt_ref.prompt_only && prompt_ref.mp == 1.0 && prompt_first.prompt_only && prompt_first.mp == 1.0 &&
                  prompt_max.prompt_only && prompt_max.short_edge == cli::k_ref_max_short_edge &&
                  prompt_ref.path == "mood.png",
              ":prompt parses in any suffix order alongside :size or :max");
      const cli::ParsedRef prompt_clip = cli::parse_ref_spec("clip.mp4:0.23mp:prompt:w1");
      require(prompt_clip.prompt_only && prompt_clip.window_mask == 2ull && prompt_clip.mp == 0.23,
              ":prompt composes with a video size and window scope");
      const cli::RefBundle prompt_bundle = cli::parse_refs({"a.png", "b.png:prompt", "c.mp4:prompt"});
      require(prompt_bundle.sheets.size() == 2 && !prompt_bundle.sheets[0].prompt_only &&
                  prompt_bundle.sheets[1].prompt_only && prompt_bundle.guides.size() == 1 &&
                  prompt_bundle.guides[0].prompt_only && prompt_bundle.has_prompt_refs() &&
                  cli::prompt_refs_value(prompt_bundle) == "s1,g0" &&
                  cli::prompt_refs_value(bundle) == "none",
              "parse_refs preserves per-ref prompt_only state and formats prompt-refs indices");
      engine::Picture pic;
      pic.width = 4096, pic.height = 2304;
      const std::vector<tela_picture> views = cli::make_sheet_views({pic}, bundle.sheets);
      require(views.size() == 1 &&
                  std::abs(views[0].megapixels - 4096.0 * 2048.0 / 2304.0 * 2048.0 / (1024.0 * 1024.0)) < 1e-9,
              "make_sheet_views folds a :max short edge into the picture megapixels");
      const std::vector<tela_picture> matched = cli::make_sheet_views({pic}, {cli::SheetRef{}});
      require(matched.size() == 1 && matched[0].megapixels == 0.0,
              "make_sheet_views leaves a plain image ref at the generation area");
      const cli::ParsedRef colon_name = cli::parse_ref_spec("2026-01-01_12:30.png:prompt");
      require(colon_name.prompt_only && colon_name.path == "2026-01-01_12:30.png",
              "parse_ref_spec keeps colons before the extension while peeling :prompt");
      for (const char* bad_ref : {"face.png:max:max", "face.png:match:match", "face.png:max:match",
                                  "face.png:match:0.92mp", "clip.mp4:max", "clip.mp4:match", "voice.wav:max",
                                  "voice.wav:match", "voice.wav:prompt", "face.png:prompt:prompt",
                                  "face.png:text-only", "face.png:vlm", R"(C:\refs\face.png:text-only)"}) {
        bool threw = false;
        try {
          (void)cli::parse_ref_spec(bad_ref);
        } catch (const std::exception&) {
          threw = true;
        }
        require(threw, std::string("parse_ref_spec rejects ") + bad_ref);
      }

      {
        const std::vector<std::uint8_t> rgb(std::size_t(22) * 64 * 64 * 3, 21);
        const std::vector<float> clip_pcm(48000 * 2, 0.1f);
        const std::vector<float> voice_pcm(48000 * 2, 0.3f);
        const std::vector<tela_video> guides = {
            {rgb.data(), 22, 64, 64, 24.f, 0.0, clip_pcm.data(), 48000, 48000, 2, 0}};
        const std::vector<tela_audio_ref> voices = {{voice_pcm.data(), 48000, 48000, 2}};
        engine::inpaint::CanvasMedia no_canvas;
        std::vector<float> no_buf;

        tela_inputs alias_in = cli::build_inputs(guides, {}, {}, "p", 128, 128, 22, 1);
        require(alias_in.audio == clip_pcm.data() && engine::input_audios(alias_in).empty(),
                "input_audios ignores single-guide scalar audio alias from cli::build_inputs");
        engine::PackSettings p_auto;
        p_auto.knots = {1.f, 0.8f, 0.f};
        p_auto.prompt_refs.guides = {0};
        engine::resolve_render_audio(alias_in, p_auto, false, no_buf, no_canvas, 0);
        require(p_auto.audio_mode == engine::AudioMode::generate,
                "cli::build_inputs single :prompt guide with audio auto-switches default forced to generate");
        tela_inputs alias_explicit = cli::build_inputs(guides, {}, {}, "p", 128, 128, 22, 1);
        engine::PackSettings p_exp;
        p_exp.knots = {1.f, 0.8f, 0.f};
        p_exp.prompt_refs.guides = {0};
        require(check::error_of([&] { engine::resolve_render_audio(alias_explicit, p_exp, true, no_buf, no_canvas, 0); })
                        .find(":prompt") != std::string::npos,
                "cli::build_inputs single :prompt guide with explicit --audio forced fails fast");

        tela_inputs forced_voice = cli::build_inputs(guides, {}, voices, "p", 128, 128, 22, 1);
        engine::PackSettings p_voice_forced;
        p_voice_forced.knots = {1.f, 0.8f, 0.f};
        p_voice_forced.prompt_refs.guides = {0};
        engine::resolve_render_audio(forced_voice, p_voice_forced, false, no_buf, no_canvas, 0);
        const engine::Geometry g_vf = engine::geometry(forced_voice, p_voice_forced);
        require(p_voice_forced.audio_mode == engine::AudioMode::forced && g_vf.standalone_audios.size() == 1 &&
                    g_vf.forced_audio().reference_t > 0 &&
                    engine::forced_audio_source(forced_voice, g_vf.audio_mode, g_vf.is_guide0_prompt_only()).pcm ==
                        voice_pcm.data(),
                "cli::build_inputs :prompt guide + standalone voice keeps forced standalone audio");

        tela_inputs gen_voice = cli::build_inputs(guides, {}, voices, "p", 128, 128, 22, 1);
        engine::PackSettings p_voice_gen;
        p_voice_gen.knots = {1.f, 0.8f, 0.f};
        p_voice_gen.audio_mode = engine::AudioMode::generate;
        p_voice_gen.prompt_refs.guides = {0};
        engine::resolve_render_audio(gen_voice, p_voice_gen, true, no_buf, no_canvas, 0);
        const engine::Geometry g_vg = engine::geometry(gen_voice, p_voice_gen);
        require(g_vg.standalone_audios.size() == 1 && g_vg.has_any_vae_audio() &&
                    engine::standalone_audios(gen_voice, g_vg.audio_mode, g_vg.is_guide0_prompt_only())[0].pcm ==
                        voice_pcm.data(),
                "cli::build_inputs :prompt guide + --ref voice.wav preserves standalone voice under generate");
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
    const fs::path h3_bin = tela::os::executable_dir() / "tela.exe";
#else
    const fs::path h3_bin = tela::os::executable_dir() / "tela";
#endif
    require(fs::exists(h3_bin), "missing tela binary at " + h3_bin.string());

    const CliResult help = run_h3(h3_bin, {});
    require(help.code == 1 && help.output.find("--ref <path>[:<size>|:match|:max]") != std::string::npos &&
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

    const fs::path scratch = fs::temp_directory_path() / ("engine_options_cli_" + std::to_string(tela::os::process_id()));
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
        require(tela_abi_version() == 5u, "tela_abi_version == 5");
        require(tela_inputs_bytes() == sizeof(tela_inputs), "tela_inputs_bytes");
        require(tela_outputs_bytes() == sizeof(tela_outputs), "tela_outputs_bytes");
        require(tela_picture_bytes() == sizeof(tela_picture), "tela_picture_bytes");
        require(tela_video_bytes() == sizeof(tela_video), "tela_video_bytes");
        require(tela_audio_ref_bytes() == sizeof(tela_audio_ref), "tela_audio_ref_bytes");
        require(tela_output_spec_bytes() == sizeof(tela_output_spec), "tela_output_spec_bytes");
        require(tela_progress_event_bytes() == sizeof(tela_progress_event), "tela_progress_event_bytes");
        require(tela_free_vram(nullptr) == 1, "tela_free_vram(NULL) fails cleanly");

        const model::Options r10 = parse({"cfg=3.5", "prompt-neg=blurry, deformed", "sampler=euler", "dwd-adapter=pi_dwd.safetensors"});
        require(r10.cfg_scale == 3.5f && r10.prompt_neg == "blurry, deformed" &&
                    r10.sampler_name == "euler" && r10.dwd_adapter == "pi_dwd.safetensors",
                "Round 10 cfg/prompt-neg/sampler/dwd-adapter parse");
        require(parse({"sampler=piflow"}).sampler_name == "piflow", "sampler=piflow");
        require(parse({"sampler=LCM"}).sampler_name == "lcm", "sampler=LCM");
        for (const char* name : {"res_2s", "er_sde", "euler_ancestral", "dpmpp_2m", "dpmpp_2m_sde", "dpmpp_3m_sde"}) {
          const model::Options parsed = parse({std::string("sampler=") + name});
          require(parsed.sampler_name == name && parsed.has_explicit_sampler, std::string("sampler=") + name);
        }
        require(parse({"cfg=0", "dwd-adapter=none"}, r10).cfg_scale == 0.f &&
                    parse({"dwd-adapter=none"}, r10).dwd_adapter.empty(),
                "cfg=0 and dwd-adapter=none clear cleanly");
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
        require(ver.code == 0 && ver.output.find("sfumato tela " TELA_VERSION " (abi v5)") != std::string::npos,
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

        require(tela::parse::resolve_models_dir().empty(), "empty models dir when none exist");
        const std::string miss_doc = cli::format_doctor_text(cli::DoctorReport{}, false);
        require(miss_doc.find("~/.tela/models") != std::string::npos, "doctor missing-models hints ~/.tela/models: " + miss_doc);

        const fs::path comfy = fake_home / "ComfyUI" / "models";
        fs::create_directories(comfy);
        require(tela::parse::resolve_models_dir() == comfy, "fallback to ~/ComfyUI/models");

        const fs::path tela_home_dir = fake_home / ".tela" / "models";
        fs::create_directories(tela_home_dir);
        require(tela::parse::resolve_models_dir() == tela_home_dir, "~/.tela/models beats ~/ComfyUI/models");

        const fs::path tela_dir = scratch / "env_tela_models";
        tela::os::set_env("TELA_MODELS", tela_dir.string().c_str());
        require(tela::parse::resolve_models_dir() == tela_dir, "$TELA_MODELS beats ~/.tela/models");

        auto parse_eng = [](std::initializer_list<std::string_view> p, engine::Options b = {}) {
          std::vector<std::string_view> v(p);
          return engine::parse(v, std::move(b));
        };
        const fs::path cli_dir = scratch / "cli_models";
        require(tela::parse::resolve_models_dir(cli_dir) == cli_dir, "--models beats $TELA_MODELS");
        const std::string opt_cli_str = "models=" + cli_dir.string();
        engine::Options opt_cli = parse_eng({opt_cli_str});
        engine::apply_env_defaults(opt_cli);
        require(opt_cli.models == cli_dir, "apply_env_defaults preserves explicit --models");
        engine::Options opt_env = parse_eng({});
        engine::apply_env_defaults(opt_env);
        require(opt_env.models == tela_dir, "apply_env_defaults picks $TELA_MODELS when unset");

        require(tela::parse::default_cache_dir() == fake_home / ".cache" / "tela", "default cache dir is ~/.cache/tela");
        tela::os::set_env("TELA_CACHE", "/tmp/tela_cache_test");
        require(tela::parse::default_cache_dir() == fs::path("/tmp/tela_cache_test"), "$TELA_CACHE overrides default");

        tela::os::set_env("TELA_VRAM_BUDGET", "12gb");
        tela::os::set_env("TELA_RAM_BUDGET", "16gb");
        tela::os::set_env("TELA_SPILL_DIR", "/tmp/tela_spill_env");
        tela::os::set_env("TELA_GPU_LIMIT", "60%");
        tela::os::set_env("TELA_PRELOAD_CODECS", "on");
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
        tela::os::unset_env("TELA_RAM_BUDGET");
        tela::os::unset_env("TELA_SPILL_DIR");

        tela::os::set_env("TELA_GPU_LIMIT", "5");
        const std::string bad_env_gl = check::error_of([] { (void)tela::parse::default_gpu_limit(); });
        require(bad_env_gl.find("TELA_GPU_LIMIT") != std::string::npos, "invalid TELA_GPU_LIMIT throws naming env var: " + bad_env_gl);
        tela::os::set_env("TELA_GPU_LIMIT", "off");
        require(tela::parse::default_gpu_limit() == 100, "TELA_GPU_LIMIT=off resolves to 100");
        tela::os::set_env("TELA_GPU_LIMIT", "auto");
        require(tela::parse::default_gpu_limit() == 100, "TELA_GPU_LIMIT=auto resolves to 100");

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

        require(tela::parse::is_bare_filename("foo.safetensors") && tela::parse::is_bare_filename("qwen2-tokenizer"),
                "bare filenames detected");
        for (const char* non_bare : {"", "/abs/foo.safetensors", "./foo.safetensors", "../foo.safetensors",
                                     "sub/foo.safetensors", R"(sub\foo.safetensors)", R"(C:\foo.safetensors)",
                                     "C:foo.safetensors", ".", ".."}) {
          require(!tela::parse::is_bare_filename(non_bare),
                  std::string("non-bare path rejected: '") + non_bare + "'");
        }

        require(tela::parse::expand_env_path("  \"~/custom/models\"  ") == mr_home / "custom/models",
                "expand_env_path trims quotes/whitespace and expands ~/");
        require(tela::parse::expand_env_path(R"(  '~\win_models'  )") == mr_home / "win_models",
                "expand_env_path trims single quotes and expands ~\\");

        const fs::path comfy_root = mr_base / "comfy_root";
        fs::create_directories(comfy_root / "models" / "loras");
        require(tela::parse::normalize_comfy_models(comfy_root) == comfy_root / "models",
                "normalize_comfy_models detects ComfyUI/models");
        const fs::path comfy_port = mr_base / "comfy_portable";
        fs::create_directories(comfy_port / "ComfyUI" / "models" / "vae");
        require(tela::parse::normalize_comfy_models(comfy_port) == comfy_port / "ComfyUI" / "models",
                "normalize_comfy_models detects Windows Portable ComfyUI/models");
        require(tela::parse::normalize_comfy_models(comfy_root / "models") == comfy_root / "models",
                "normalize_comfy_models keeps direct models dir");

        fs::create_directories(mr_comfy / "diffusion_models");
        fs::create_directories(mr_comfy / "text_encoders" / "qwen2-tokenizer");
        fs::create_directories(mr_comfy / "vae");
        fs::create_directories(mr_comfy / "loras");
        require(tela::parse::writable_models_dir() == mr_tela,
                "writable_models_dir never targets ComfyUI even when ~/.tela/models does not exist yet");

        fs::create_directories(mr_tela / "diffusion_models");
        fs::create_directories(mr_tela / "loras");
        fs::create_directories(mr_tela / "vae");
        const auto roots = tela::parse::model_search_roots();
        require(roots.size() == 2 && roots[0].dir == mr_tela && std::string_view(roots[0].source) == "tela" &&
                    roots[1].dir == mr_comfy && std::string_view(roots[1].source) == "comfyui",
                "model_search_roots orders [tela, comfyui]");

        tela::os::set_env("COMFYUI_MODELS", "off");
        require(tela::parse::model_search_roots().size() == 1, "COMFYUI_MODELS=off disables ComfyUI fallback");
        tela::os::set_env("COMFYUI_MODELS", " NONE ");
        require(tela::parse::model_search_roots().size() == 1, "COMFYUI_MODELS=none disables ComfyUI fallback");
        tela::os::set_env("COMFYUI_MODELS", ("\"" + comfy_port.string() + "\"").c_str());
        const auto port_roots = tela::parse::model_search_roots();
        require(port_roots.size() == 2 && port_roots[1].dir == comfy_port / "ComfyUI" / "models",
                "COMFYUI_MODELS smart-normalizes quoted portable root");
        tela::os::unset_env("COMFYUI_MODELS");

        {
          const fs::path link_home = fs::absolute(scratch / "link_home");
          fs::create_directories(link_home / ".tela");
          fs::create_directories(link_home / "ComfyUI" / "models");
          std::error_code sym_ec;
          fs::create_directory_symlink(link_home / "ComfyUI" / "models", link_home / ".tela" / "models", sym_ec);
          if (!sym_ec) {
            check::EnvGuard g_lh("HOME", link_home.string()), g_lup("USERPROFILE", link_home.string());
            const auto dedup = tela::parse::model_search_roots();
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

          require(tela::parse::resolve_model("only_comfy.safetensors", "loras", roots, "lora") ==
                      mr_comfy / "loras" / "only_comfy.safetensors",
                  "bare filename resolves from comfyui and is never hijacked by CWD");
          require(tela::parse::resolve_model("shared.safetensors", "loras", roots, "lora") ==
                      mr_tela / "loras" / "shared.safetensors",
                  "tela root wins over comfyui on collision");
          require(tela::parse::resolve_model("qwen2-tokenizer", "text_encoders", roots, "tokenizer") ==
                      mr_comfy / "text_encoders" / "qwen2-tokenizer",
                  "resolve_model finds directory assets via fs::exists");

          const std::string miss_err = check::error_of([&] {
            (void)tela::parse::resolve_model("cwd_only.safetensors", "loras", roots, "lora");
          });
          require(miss_err.find("lora") != std::string::npos &&
                      miss_err.find("cwd_only.safetensors") != std::string::npos &&
                      miss_err.find("[tela]") != std::string::npos &&
                      miss_err.find("[comfyui]") != std::string::npos,
                  "missing bare asset throws listing role, filename, and all searched roots: " + miss_err);

          for (const char* exp_p : {"./only_comfy.safetensors", "../x.safetensors", "/abs/x.safetensors", "C:x.safetensors"}) {
            require(tela::parse::resolve_model(exp_p, "loras", roots, "lora") == fs::path(exp_p),
                    std::string("explicit path bypasses roots with zero fallback: ") + exp_p);
          }
        }

        fs::create_directories(mr_explicit / "loras");
        const auto iso_roots = tela::parse::model_search_roots(mr_explicit);
        require(iso_roots.size() == 1 && iso_roots[0].dir == mr_explicit &&
                    std::string_view(iso_roots[0].source) == "explicit",
                "--models enforces strict single-root isolation");
        const std::string iso_err = check::error_of([&] {
          (void)tela::parse::resolve_model("only_comfy.safetensors", "loras", iso_roots, "lora");
        });
        require(iso_err.find("[explicit]") != std::string::npos && iso_err.find("[comfyui]") == std::string::npos,
                "--models isolation never falls back to ComfyUI: " + iso_err);

        require(model::find_default_checkpoint(roots) == mr_tela / "diffusion_models" / "minimax-h3-ref2va-int4.safetensors",
                "find_default_checkpoint prefers tela root on collision");
        require(model::find_default_image_vae(roots) == mr_comfy / "vae" / model::k_ostris_image_vae_file,
                "find_default_image_vae falls back to comfyui");

        require(tela::quant::resolve_act_scales({}, {}, {.primary_filename = "custom-act-scales.safetensors", .model_label = "H3"},
                                              nullptr, roots) == mr_comfy / "custom-act-scales.safetensors",
                "resolve_act_scales scans multi-root fallback");
        require(!check::error_of([&] {
                  (void)tela::quant::resolve_act_scales({}, {}, {.primary_filename = "custom-act-scales.safetensors", .model_label = "H3"},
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
        require(!hset_next.has_explicit_models, "tela_set preserves ComfyUI fallback when --models was not passed");
        const std::string hset_exp_str = "models=" + mr_explicit.string();
        const engine::Options hset_exp = parse_eng2({hset_exp_str}, hset_next);
        require(hset_exp.has_explicit_models && parse_eng2({"lora=a.safetensors"}, hset_exp).has_explicit_models,
                "explicit --models sets and retains has_explicit_models across tela_set");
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
        require(preset_only.pack.is_remake && preset_only.pack.sampler == tela::model::Sampler::euler &&
                    preset_only.cfg_scale == 1.0f && preset_only.pack.knots.size() == 7 &&
                    preset_only.pack.audio_mode == engine::AudioMode::forced &&
                    std::abs(preset_only.pack.megapixels - 0.38) < 1e-6 &&
                    preset_only.pack.keyframe_until == 0.9f &&
                    preset_only.attention.variant == tela::plan::Variant::spark &&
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
          auto capture_stderr = [&](const std::function<void()>& fn) {
            const fs::path log_file = scratch / "stderr_capture.log";
#ifdef _WIN32
            auto fd_dup = _dup;
            auto fd_dup2 = _dup2;
            auto fd_close = _close;
            auto fd_fileno = _fileno;
#else
            auto fd_dup = ::dup;
            auto fd_dup2 = ::dup2;
            auto fd_close = ::close;
            auto fd_fileno = ::fileno;
#endif
            std::fflush(stderr);
            const int saved = fd_dup(2);
            std::FILE* out = std::fopen(log_file.string().c_str(), "w");
            require(out != nullptr && saved >= 0, "stderr capture open");
            fd_dup2(fd_fileno(out), 2);
            try {
              fn();
            } catch (...) {
              std::fflush(stderr);
              fd_dup2(saved, 2), fd_close(saved), std::fclose(out);
              throw;
            }
            std::fflush(stderr);
            fd_dup2(saved, 2), fd_close(saved), std::fclose(out);
            std::string text;
            {
              std::ifstream in(log_file);
              text.assign((std::istreambuf_iterator<char>(in)), {});
            }
            fs::remove(log_file);
            return text;
          };

          auto count_substr = [](std::string_view hay, std::string_view needle) {
            std::size_t n = 0;
            for (std::size_t pos = 0; (pos = hay.find(needle, pos)) != std::string_view::npos; pos += needle.size()) ++n;
            return n;
          };

          const fs::path fake_models = scratch / "lora_dedupe_models";
          const fs::path loras_dir = fake_models / "loras";
          fs::create_directories(loras_dir);
          const fs::path pika_file = loras_dir / "pika_h3_flex_ref2va_v1_bf16.safetensors";
          const fs::path pika_link = loras_dir / "pika_alias.safetensors";
          const fs::path style_file = loras_dir / "style.safetensors";
          const fs::path def_preset = scratch / "default.txt";
          const fs::path custom_preset = scratch / "custom_preset.txt";
          std::ofstream(pika_file) << "stub";
          std::ofstream(style_file) << "stub";
          std::ofstream(def_preset)
              << "checkpoint=Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors\n"
              << "lora=pika_h3_flex_ref2va_v1_bf16.safetensors:1\n"
              << "knots=1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0\n"
              << "spark=on\n";
          std::ofstream(custom_preset)
              << "checkpoint=base.safetensors\n"
              << "lora=pika_h3_flex_ref2va_v1_bf16.safetensors:1\n"
              << "knots=1.0,0.5,0.0\n";
          std::error_code sym_ec;
          fs::create_symlink(fs::absolute(pika_file), pika_link, sym_ec);

          const tela::parse::ModelRoot root{fake_models, "test"};
          const std::span<const tela::parse::ModelRoot> roots(&root, 1);

          {
            const std::vector<std::string_view> args = {"lora=pika_h3_flex_ref2va_v1_bf16.safetensors:1.0"};
            const engine::Options eng = engine::parse_with_auto_preset(args, {}, true, def_preset);
            require(eng.loras.size() == 1 && eng.auto_preset_lora_count == 0 && eng.is_auto_preset &&
                        engine::preset_label(eng) == "default.txt (auto)",
                    "engine::parse_with_auto_preset records default.txt (auto) and deduplicates Pika to 1 LoRA");

            const model::Options m_direct = model::parse(eng);
            require(m_direct.loras.size() == 1 && m_direct.auto_preset_lora_count == 0 &&
                        m_direct.loras[0].strength == 1.0f && m_direct.is_auto_preset &&
                        engine::preset_label(m_direct) == "default.txt (auto)" && !m_direct.has_explicit_knots,
                    "tela::model::parse replay must keep exactly 1 Pika LoRA (not 2) and preserve preset metadata");

            model::Options m_resolved = model::parse(eng, false);
            const std::string err = capture_stderr([&] { engine::resolve_loras(m_resolved, roots, true); });
            require(m_resolved.loras.size() == 1 && m_resolved.auto_preset_lora_count == 0 &&
                        err.find("warning: duplicate LoRA") == std::string::npos,
                    "resolved auto-preset override leaves 1 LoRA with zero duplicate warning");
          }

          {
            const std::string abs_arg = "lora=" + pika_file.string() + ":0.5:branch";
            const std::vector<std::string_view> args = {abs_arg};
            const engine::Options eng = engine::parse_with_auto_preset(args, {}, true, def_preset);
            model::Options m = model::parse(eng, false);
            const std::string err = capture_stderr([&] { engine::resolve_loras(m, roots, true); });
            require(m.loras.size() == 1 && m.auto_preset_lora_count == 0 && m.loras[0].strength == 0.5f &&
                        m.loras[0].apply == lora::Apply::branch &&
                        err.find("warning: duplicate LoRA") == std::string::npos,
                    "auto-preset bare Pika overridden by explicit full path keeps user strength/mode silently");
          }
          if (!sym_ec) {
            const std::string sym_arg = "lora=" + pika_link.string() + ":0.75";
            const std::vector<std::string_view> args = {sym_arg};
            const engine::Options eng = engine::parse_with_auto_preset(args, {}, true, def_preset);
            model::Options m = model::parse(eng, false);
            const std::string err = capture_stderr([&] { engine::resolve_loras(m, roots, true); });
            require(m.loras.size() == 1 && m.auto_preset_lora_count == 0 && m.loras[0].strength == 0.75f &&
                        err.find("warning: duplicate LoRA") == std::string::npos,
                    "auto-preset bare Pika overridden by symlink deduplicates via fs::equivalent silently");
          }

          {
            const std::string preset_arg = "preset=" + custom_preset.string();
            const std::vector<std::string_view> p_args = {preset_arg};
            const engine::Options eng_p = engine::parse_with_auto_preset(p_args, {}, true, def_preset);
            const model::Options m_p = model::parse(eng_p);
            require(!eng_p.preset.empty() && !eng_p.is_auto_preset && engine::preset_label(eng_p) == "custom_preset.txt" &&
                        !m_p.is_auto_preset && engine::preset_label(m_p) == "custom_preset.txt" && m_p.has_explicit_knots,
                    "explicit --preset records filename without (auto) suffix");

            const std::vector<std::string_view> c_args = {"checkpoint=base.safetensors"};
            const engine::Options eng_c = engine::parse_with_auto_preset(c_args, {}, true, def_preset);
            const model::Options m_c = model::parse(eng_c);
            require(eng_c.preset.empty() && !eng_c.is_auto_preset && engine::preset_label(eng_c).empty() &&
                        m_c.preset.empty() && !m_c.is_auto_preset,
                    "explicit --checkpoint skips auto-preset and leaves preset empty");
          }

          {
            const std::string abs_arg = "lora=" + pika_file.string() + ":1.5:branch";
            const std::vector<std::string_view> args = {
                "checkpoint=base.safetensors",
                "lora=pika_h3_flex_ref2va_v1_bf16.safetensors:0.5",
                abs_arg,
            };
            const engine::Options eng = engine::parse_with_auto_preset(args, {}, true, def_preset);
            model::Options m = model::parse(eng, false);
            const std::string err = capture_stderr([&] { engine::resolve_loras(m, roots, true); });
            const std::string want_warn =
                "warning: duplicate LoRA 'pika_h3_flex_ref2va_v1_bf16.safetensors' skipped (already loaded); "
                "to increase strength use --lora pika_h3_flex_ref2va_v1_bf16.safetensors:<strength>, e.g. :2.0";
            require(m.loras.size() == 1 && m.loras[0].strength == 1.5f && m.loras[0].apply == lora::Apply::branch &&
                        count_substr(err, want_warn) == 1,
                    "duplicate explicit LoRA keeps last entry and emits exact warning once, got:\n" + err);
          }

          if (!sym_ec) {
            const std::string abs_arg = "lora=" + pika_file.string() + ":0.8";
            const std::string sym_arg = "lora=" + pika_link.string() + ":2.0";
            const std::vector<std::string_view> args = {
                "checkpoint=base.safetensors",
                "lora=pika_h3_flex_ref2va_v1_bf16.safetensors:0.4",
                abs_arg,
                sym_arg,
            };
            const engine::Options eng = engine::parse_with_auto_preset(args, {}, true, def_preset);
            model::Options m = model::parse(eng, false);
            const std::string err = capture_stderr([&] { engine::resolve_loras(m, roots, true); });
            require(m.loras.size() == 1 && m.loras[0].strength == 2.0f &&
                        count_substr(err, "warning: duplicate LoRA") == 1,
                    "3x duplicate LoRA (bare + abs + symlink) keeps last and emits warning once");
          }

          {
            const std::vector<std::string_view> args = {
                "lora=pika_h3_flex_ref2va_v1_bf16.safetensors:0.6",
                "lora=pika_h3_flex_ref2va_v1_bf16.safetensors:1.4",
            };
            const engine::Options eng = engine::parse_with_auto_preset(args, {}, true, def_preset);
            model::Options m = model::parse(eng, false);
            const std::string err = capture_stderr([&] { engine::resolve_loras(m, roots, true); });
            require(m.loras.size() == 1 && m.loras[0].strength == 1.4f && m.auto_preset_lora_count == 0 &&
                        count_substr(err, "warning: duplicate LoRA") == 1,
                    "auto-preset + 2 explicit Pika keeps last explicit and warns once");
          }

          {
            const std::vector<std::string_view> auto_style = {"lora=style.safetensors:0.4"};
            const engine::Options eng1 = engine::parse_with_auto_preset(auto_style, {}, true, def_preset);
            model::Options m1 = model::parse(eng1, false);
            const std::string err1 = capture_stderr([&] { engine::resolve_loras(m1, roots, true); });
            require(m1.loras.size() == 2 && m1.auto_preset_lora_count == 1 &&
                        err1.find("warning: duplicate LoRA") == std::string::npos,
                    "auto-preset + distinct style LoRA preserves both with zero warning");

            const std::vector<std::string_view> two_explicit = {
                "checkpoint=base.safetensors",
                "lora=pika_h3_flex_ref2va_v1_bf16.safetensors:1.0",
                "lora=style.safetensors:0.4",
            };
            const engine::Options eng2 = engine::parse_with_auto_preset(two_explicit, {}, true, def_preset);
            model::Options m2 = model::parse(eng2, false);
            const std::string err2 = capture_stderr([&] { engine::resolve_loras(m2, roots, true); });
            require(m2.loras.size() == 2 && m2.auto_preset_lora_count == 0 && m2.loras[0].strength == 1.0f &&
                        m2.loras[1].strength == 0.4f && err2.find("warning: duplicate LoRA") == std::string::npos,
                    "two distinct explicit LoRAs preserved untouched with zero warning");
          }

          {
            const fs::path log_models = scratch / "silent_probe_models";
            fs::create_directories(log_models / "diffusion_models");
            fs::create_directories(log_models / "vae");
            fs::create_directories(log_models / "loras");
            fs::create_directories(log_models / "refmods");
            fs::create_directories(log_models / "text_encoders");
            const fs::path ckpt_f = log_models / "diffusion_models" / "minimax-h3-test.safetensors";
            const fs::path vae_f = log_models / "vae" / model::k_vae_fp16_file;
            const fs::path vae_d = log_models / "vae" / model::k_vae_int8_file;
            const fs::path aud_f = log_models / "vae" / "minimax_h3_audio_vae_fp32.safetensors";
            const fs::path lora_f = log_models / "loras" / "test_lora.safetensors";
            const fs::path ref_f = log_models / "refmods" / "test_rm.safetensors";
            const fs::path up_f = log_models / "diffusion_models" / "seedvr2_test.safetensors";
            write_h3_stub(ckpt_f, true);
            {
              const std::uint16_t z = 0x3f80;
              const tela::TensorView tv{tela::Dtype::bf16, {1, 1}, reinterpret_cast<const std::byte*>(&z), sizeof(z)};
              const std::vector<std::pair<std::string, tela::TensorView>> lt = {
                  {"blocks.0.attn.qkv_proj.lora_down.weight", tv}};
              tela::write_safetensors(lora_f, lt);
            }
            std::ofstream(vae_f) << "v";
            std::ofstream(vae_d) << "vd";
            std::ofstream(aud_f) << "a";
            std::ofstream(ref_f) << "r";
            std::ofstream(up_f) << "u";
            const tela::parse::ModelRoot lroot{log_models, "test"};
            const std::span<const tela::parse::ModelRoot> lroots(&lroot, 1);

            const std::string silent_rm = capture_stderr([&] {
              require(tela::parse::resolve_model("minimax-h3-test.safetensors", "diffusion_models", lroots, "checkpoint",
                                               true, false) == ckpt_f,
                      "silent resolve_model resolves bare filename");
              require(engine::resolve_upscaler_path("seedvr2_test.safetensors", lroots, false) == up_f,
                      "silent resolve_upscaler_path resolves bare filename");
              require(tela::refmod::resolve_path("test_rm", lroots, false) == ref_f,
                      "silent refmod::resolve_path resolves bare name");
              model::Options mo{};
              model::resolve_vae_paths(mo, lroots, true, false);
              engine::Options eo{};
              eo.loras.push_back({.path = "test_lora.safetensors", .strength = 1.f});
              engine::resolve_loras(eo, lroots, true, false);
            });
            require(silent_rm.empty(), "emit_log=false must suppress all model resolution logs, got: " + silent_rm);

            const std::string loud_rm = capture_stderr([&] {
              (void)tela::parse::resolve_model("minimax-h3-test.safetensors", "diffusion_models", lroots, "checkpoint",
                                             true, true);
            });
            require(count_substr(loud_rm, "model checkpoint=") == 1,
                    "emit_log=true must emit checkpoint log exactly once, got: " + loud_rm);

            const engine::Family* h3_fam = nullptr;
            for (const engine::Family& f : engine::families()) {
              if (std::string_view(f.name) == "h3") h3_fam = &f;
            }
            require(h3_fam != nullptr && h3_fam->validate != nullptr, "h3 family available");
            const std::string val_ckpt = "checkpoint=" + ckpt_f.string();
            const std::string val_models = "models=" + log_models.string();
            const std::vector<std::string_view> val_pairs = {
                val_ckpt, val_models, "lora=test_lora.safetensors:1.0", "refmod=test_rm"};
            const engine::Options val_opts = engine::parse(val_pairs);
            const std::string val_stderr = capture_stderr([&] { h3_fam->validate(val_opts); });
            require(val_stderr.find("model ") == std::string::npos && val_stderr.find("anyflow2") == std::string::npos,
                    "h3 validate_options must emit zero model/anyflow2 logs, got: " + val_stderr);

            const CliResult dry_auto = run_h3(
                h3_bin, {"render", "--prompt", "hi", "--models", log_models.string(), "--dry-run"});
            require(dry_auto.code == 0, "--dry-run auto preset succeeded: " + dry_auto.output);
            require(dry_auto.output.find("model ") == std::string::npos,
                    "--dry-run must not leak model logs to stderr/stdout: " + dry_auto.output);
            const auto dry_auto_j = nlohmann::json::parse(dry_auto.output);
            require(dry_auto_j.contains("preset") && dry_auto_j.contains("preset_auto") &&
                        dry_auto_j["preset"].is_string() && dry_auto_j["preset_auto"].is_boolean(),
                    "--dry-run JSON exposes preset and preset_auto");
            if (!engine::find_default_preset(h3_bin.parent_path()).empty()) {
              require(!dry_auto_j["preset"].get<std::string>().empty() && dry_auto_j["preset_auto"].get<bool>(),
                      "--dry-run auto-loads default.txt when installed");
            }

            const CliResult dry_explicit = run_h3(
                h3_bin,
                {"render", "--prompt", "hi", "--preset", custom_preset.string(), "--models", log_models.string(),
                 "--dry-run"});
            require(dry_explicit.code == 0, "--dry-run explicit preset succeeded: " + dry_explicit.output);
            const auto dry_exp_j = nlohmann::json::parse(dry_explicit.output);
            require(dry_exp_j["preset"].get<std::string>().find("custom_preset.txt") != std::string::npos &&
                        !dry_exp_j["preset_auto"].get<bool>(),
                    "--dry-run explicit --preset reports path with preset_auto=false");

            const CliResult dry_ckpt = run_h3(
                h3_bin,
                {"render", "--prompt", "hi", "--checkpoint", ckpt_f.string(), "--models", log_models.string(),
                 "--dry-run"});
            require(dry_ckpt.code == 0, "--dry-run explicit checkpoint succeeded: " + dry_ckpt.output);
            const auto dry_ckpt_j = nlohmann::json::parse(dry_ckpt.output);
            require(dry_ckpt_j["preset"].get<std::string>().empty() && !dry_ckpt_j["preset_auto"].get<bool>(),
                    "--dry-run explicit --checkpoint clears preset and preset_auto");
          }

          {
            const fs::path doc_cache = scratch / "doc_cache";
            const fs::path doc_spill = scratch / "doc_spill";
            fs::create_directories(doc_cache / "w4a4");
            fs::create_directories(doc_cache / "nvfp4");
            fs::create_directories(doc_cache / "text-w4a16");
            fs::create_directories(doc_cache / "prompts");
            fs::create_directories(doc_spill);
            std::ofstream(doc_cache / "nvfp4" / "k1.safetensors") << std::string(1024, 'a');
            std::ofstream(doc_cache / "text-w4a16" / "t1.bin") << std::string(2048, 'b');
            std::ofstream(doc_cache / "prompts" / "p1.bin") << std::string(512, 'c');

            check::EnvGuard g_tc("TELA_CACHE", doc_cache.string()),
                            g_sd("TELA_SPILL_DIR", doc_spill.string()),
                            g_rb("TELA_RAM_BUDGET", "12gb"),
                            g_vb("TELA_VRAM_BUDGET", "16gb"),
                            g_pc("TELA_PRELOAD_CODECS", "on");

            const cli::DoctorReport drep = cli::collect_doctor_report(0, scratch / "no_models_here");
            require(drep.os_name == (tela::os::k_is_windows ? "windows" : "linux"), "doctor reports OS");
            require(drep.spill_dir == doc_spill && drep.spill_writable && drep.spill_free_bytes > 0,
                    "doctor probes spill_dir writable and free bytes");
            require(drep.ram_budget_bytes == (std::size_t(12) << 30), "doctor reports TELA_RAM_BUDGET");
            require(drep.env_overrides.count("TELA_RAM_BUDGET") == 1 &&
                        drep.env_overrides.count("TELA_VRAM_BUDGET") == 1 &&
                        drep.env_overrides.count("TELA_SPILL_DIR") == 1 &&
                        drep.env_overrides.count("TELA_PRELOAD_CODECS") == 1,
                    "doctor captures all active env overrides");
            require(drep.cache_subdirs.size() >= 3, "doctor scans additional cache subdirs");
            const auto djson = cli::doctor::to_json(drep);
            require(djson["host"]["os"] == drep.os_name &&
                        djson["host"].contains("effective_available_bytes") &&
                        djson["host"].contains("pin_free_bytes") &&
                        djson["host"].contains("allow_pin") &&
                        djson["host"]["ram_budget_bytes"] == (std::size_t(12) << 30) &&
                        djson["host"].contains("unified") &&
                        djson["host"]["env"]["TELA_RAM_BUDGET"] == "12gb" &&
                        djson["spill"]["dir"] == doc_spill.string() &&
                        djson["spill"]["writable"] == true &&
                        djson["assets"].contains("presets") &&
                        djson["cache"].contains("subdirs") &&
                        djson["gpu"].contains("unified"),
                    "doctor JSON includes all upgraded diagnostics");

            cli::DoctorReport rich = drep;
            rich.cuda_ok = true;
            rich.gpu_name = "RTX 4090";
            rich.cc = 89;
            rich.driver_version = 12080;
            rich.runtime_version = 12080;
            rich.support_status = "supported";
            rich.vram_free_bytes = 20ull << 30;
            rich.vram_total_bytes = 24ull << 30;
            rich.models_dir = scratch;
            rich.models_free_bytes = 50ull << 30;
            rich.roots = {{scratch, "explicit", true}};
            rich.missing_components = {"text_encoders", "vae"};
            rich.presets = {"default.txt", "viggle-remake.txt"};
            rich.codec_gazer = true;
            const std::string rich_txt = cli::format_doctor_text(rich, false);
            require(rich_txt.find("driver=12.8/rt=12.8") != std::string::npos &&
                        rich_txt.find("te=0 vae=0 lora=0") != std::string::npos &&
                        rich_txt.find("missing=text_encoders,vae") != std::string::npos &&
                        rich_txt.find("free=50.0 GB") != std::string::npos &&
                        rich_txt.find("codec_gazer=on") != std::string::npos &&
                        rich_txt.find("os=" + rich.os_name) != std::string::npos &&
                        rich_txt.find("TELA_RAM_BUDGET=12.0 GB") != std::string::npos &&
                        rich_txt.find("spill") != std::string::npos &&
                        rich_txt.find("presets=[default.txt, viggle-remake.txt]") != std::string::npos &&
                        rich_txt.find("nvfp4=1") != std::string::npos,
                    "doctor text renders all upgraded diagnostics cleanly:\n" + rich_txt);

            const CliResult hlp_env = run_h3(h3_bin, {"--help"});
            require(hlp_env.code == 0 && hlp_env.output.find("TELA_RAM_BUDGET") != std::string::npos &&
                        hlp_env.output.find("TELA_SPILL_DIR") != std::string::npos,
                    "--help env lists TELA_RAM_BUDGET and TELA_SPILL_DIR");
          }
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
