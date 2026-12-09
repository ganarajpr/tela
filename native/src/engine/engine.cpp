#include "engine/engine_internal.h"

#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/duty.h"
#include "core/log.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/perf.h"
#include "engine/media.h"
#include "gpu/profile.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <format>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace h3::engine {
namespace {

namespace fs = std::filesystem;

Options parse_with_auto_preset(const char* const* pairs, int count, const Options& base, bool allow_auto_preset) {
  if (count < 0 || (count > 0 && !pairs))
    throw std::runtime_error("options: a negative count or a missing list");
  int scan_from = 0;
  bool has_reset = false;
  for (int i = 0; i < count; ++i) {
    if (!pairs[i]) throw std::runtime_error("options: null entry at " + std::to_string(i));
    const std::string_view p(pairs[i]);
    if (p.substr(0, p.find('=')) == "reset") {
      has_reset = true;
      scan_from = i + 1;
    }
  }
  bool has_preset_or_ckpt = (!has_reset && !base.checkpoint.empty());
  for (int i = scan_from; !has_preset_or_ckpt && i < count; ++i) {
    const std::string_view p(pairs[i]), k = p.substr(0, p.find('='));
    if (k == "preset" || k == "checkpoint") has_preset_or_ckpt = true;
  }
  std::string auto_preset;
  if (allow_auto_preset && !has_preset_or_ckpt) {
    if (const fs::path p = find_default_preset(os::executable_dir()); !p.empty())
      auto_preset = "preset=" + p.string();
  }
  std::vector<std::string_view> head;
  head.reserve(std::size_t(scan_from));
  for (int i = 0; i < scan_from; ++i) head.emplace_back(pairs[i]);
  std::vector<std::string_view> tail;
  tail.reserve(std::size_t(count - scan_from));
  for (int i = scan_from; i < count; ++i) tail.emplace_back(pairs[i]);

  Options parsed = base;
  if ((count > 0 || !auto_preset.empty()) && !parsed.history.empty())
    parsed.history.push_back({OptionEvent::Kind::call_break, {}});
  bool has_loras = false;
  apply_pairs(parsed, head, has_loras);
  if (!auto_preset.empty()) {
    const std::string_view preset_sv(auto_preset);
    apply_pairs(parsed, std::span(&preset_sv, 1), has_loras);
    parsed.auto_preset_lora_count = parsed.loras.size();
    parsed.auto_preset_extra_count = parsed.extra.size();
  }
  apply_pairs(parsed, tail, has_loras);
  dedupe_auto_preset_loras(parsed.loras, parsed.auto_preset_lora_count);
  apply_env_defaults(parsed);
  return parsed;
}

fs::path resolve_checkpoint(const Options& opts, const Family* prefer_family) {
  const auto roots = parse::model_search_roots(opts.has_explicit_models ? opts.models : fs::path{});
  if (!opts.checkpoint.empty()) {
    return parse::resolve_model(opts.checkpoint, "diffusion_models", roots, "checkpoint");
  }
  const bool fp4 = gpu::has_fp4_device(opts.device);
  if (prefer_family && prefer_family->find_default_ckpt) {
    if (const fs::path p = prefer_family->find_default_ckpt(roots, fp4); !p.empty()) return p;
  }
  for (const Family& f : families()) {
    if (&f == prefer_family || !f.find_default_ckpt) continue;
    if (const fs::path p = f.find_default_ckpt(roots, fp4); !p.empty()) return p;
  }
  throw std::runtime_error("the checkpoint is not set (--checkpoint, or a preset that names it)");
}

void sync_resolved_checkpoint(Options& opts, const fs::path& raw_ckpt) {
  if (opts.checkpoint.empty() || opts.checkpoint == raw_ckpt) return;
  const std::string resolved = "checkpoint=" + opts.checkpoint.string();
  if (raw_ckpt.empty()) { opts.history.push_back({OptionEvent::Kind::pair, resolved}); return; }
  const std::string raw = "checkpoint=" + raw_ckpt.string();
  for (std::size_t i = opts.history.size(); i-- > 0 && opts.history[i].kind != OptionEvent::Kind::call_break;)
    if (opts.history[i].kind == OptionEvent::Kind::pair && opts.history[i].text == raw) opts.history[i].text = resolved;
}

void select_device(int device) {
  verify_device_select(cudaSetDevice(device), device, "cudaSetDevice", __FILE__, __LINE__);
}

struct RamBudgetGuard {
  bool active = false;
  bool had_explicit = false;
  std::size_t prev_bytes = 0;

  explicit RamBudgetGuard(const Options& opts, const Options* before = nullptr, bool is_fresh = false) noexcept {
    if (!opts.has_explicit_ram_budget && !opts.has_reset && !is_fresh) return;
    active = true;
    had_explicit = before && before->has_explicit_ram_budget;
    prev_bytes = before ? before->ram_budget_bytes : 0;
    if (opts.has_explicit_ram_budget) os::set_host_ram_budget_bytes(opts.ram_budget_bytes);
    else os::clear_host_ram_budget_bytes();
  }
  void commit() noexcept { active = false; }
  ~RamBudgetGuard() noexcept {
    if (!active) return;
    if (had_explicit) os::set_host_ram_budget_bytes(prev_bytes);
    else os::clear_host_ram_budget_bytes();
  }
  RamBudgetGuard(const RamBudgetGuard&) = delete;
  RamBudgetGuard& operator=(const RamBudgetGuard&) = delete;
};

void recreate_stream_on_device(h3_engine& e, int to_device) {
  if (e.stream) {
    (void)cudaSetDevice(e.options.device);
    (void)cudaStreamDestroy(e.stream);
    e.stream = nullptr;
  }
  select_device(to_device);
  e.gpu_name = gpu::device_name(to_device);
  CUDA_CHECK(cudaStreamCreate(&e.stream));
}

void teardown_pipeline(Pipeline* pipe, cudaStream_t stream) noexcept {
  if (!pipe || !stream) return;
  pipe->release_vram(stream);
  gpu::drain_teardown(stream);
}

void commit_engine_state(h3_engine& e, const Family* fam, std::unique_ptr<Pipeline> pipe, Options next,
                         const gpu::Profile& profile, const Family* up_fam, ModelSpec up_spec, Options up_opts) {
  if (pipe) e.pipeline = std::move(pipe);
  e.family = fam;
  e.options = std::move(next);
  e.profile = profile;
  e.upscaler_family = up_fam;
  e.upscaler_spec = up_spec;
  e.upscaler_options = std::move(up_opts);
  e.last_meta = e.pipeline->meta();
  const ModelSpec ms = e.pipeline->spec();
  e.last_spec = {ms.default_fps, ms.latent_channels, 0, 0, 0, ms.family ? ms.family : ""};
  e.is_ready = true;
  e.needs_reconfigure = false;
}

fs::path resolve_upscaler_checkpoint(const UpscalerSpec& spec, const Options& base) {
  const auto roots = parse::model_search_roots(base.has_explicit_models ? base.models : fs::path{});
  try {
    return parse::resolve_model(spec.checkpoint, "diffusion_models", roots, "upscaler");
  } catch (...) {
    return parse::resolve_model(spec.checkpoint, "upscale_models", roots, "upscaler");
  }
}

struct ResolvedUpscaler {
  const Family* family = nullptr;
  ModelSpec spec{};
  Options options;
  std::uint64_t total_bytes = 0;
};

ResolvedUpscaler resolve_and_validate_upscaler(const Options& base, const ModelSpec& primary_spec) {
  ResolvedUpscaler out;
  if (!base.upscaler) return out;
  if (primary_spec.is_upscaler)
    throw parse::ValidationError("upscaler: cannot combine --upscaler with a primary upscaler checkpoint");

  const fs::path ckpt = resolve_upscaler_checkpoint(*base.upscaler, base);
  check_file(ckpt, "upscaler");
  const auto probed = probe_model(ckpt);
  if (!probed || !probed->family)
    throw parse::ValidationError(ckpt.string() + ": unrecognized --upscaler checkpoint");
  if (!probed->spec.is_upscaler)
    throw parse::ValidationError(ckpt.string() + ": checkpoint is not an upscaler model");

  Options up_opts;
  up_opts.checkpoint = ckpt;
  up_opts.models = base.models;
  up_opts.has_explicit_models = base.has_explicit_models;
  up_opts.device = base.device;
  up_opts.vram_budget_bytes = base.vram_budget_bytes;
  up_opts.has_explicit_vram_budget = base.has_explicit_vram_budget;
  up_opts.ram_budget_bytes = base.ram_budget_bytes;
  up_opts.has_explicit_ram_budget = base.has_explicit_ram_budget;
  up_opts.spill_dir = base.spill_dir;
  up_opts.has_explicit_spill_dir = base.has_explicit_spill_dir;
  up_opts.gpu_limit = base.gpu_limit;
  up_opts.has_explicit_gpu_limit = base.has_explicit_gpu_limit;
  up_opts.is_oneshot = true;
  up_opts.cuda_graph = base.cuda_graph;
  up_opts.upscaler = *base.upscaler;

  if (probed->family->validate) probed->family->validate(up_opts);
  out.family = probed->family;
  out.spec = probed->spec;
  out.options = std::move(up_opts);
  out.total_bytes = probed->total_bytes;
  return out;
}

struct StageTransfer {
  std::vector<std::uint8_t> frames;
  int frame_count = 0;
  int width = 0;
  int height = 0;
  float fps = 0.f;
  std::vector<float> audio;
  int audio_rate = 0;
  double encode_ms = 0.0;
  double pack_ms = 0.0;
  double sample_ms = 0.0;
  double decode_ms = 0.0;
  double restore_ms = 0.0;
  std::vector<double> step_ms;
  std::size_t peak_bytes = 0;
};

void validate_upscaler_dimensionality(int frames, const ModelSpec& up_spec) {
  if (frames == 1 && up_spec.supports_video)
    throw parse::ValidationError("upscaler: 3D video upscaler requires multi-frame video output (frames > 1)");
  if (frames > 1 && !up_spec.supports_video)
    throw parse::ValidationError("upscaler: 2D image upscaler requires single-frame image output (frames == 1)");
}

void rethrow_if_extra_invalid(const Options& next) {
  if (next.extra.empty() || families().empty()) return;
  std::exception_ptr first_err;
  for (const Family& f : families()) {
    if (!f.validate) continue;
    try {
      f.validate(next);
      return;
    } catch (...) {
      if (!first_err) first_err = std::current_exception();
    }
  }
  if (first_err) std::rethrow_exception(first_err);
}

void populate_outputs(const RenderResult& r, h3_outputs& out) noexcept {
  out = {};
  out.frames = r.frames.empty() ? nullptr : r.frames.data();
  out.frame_count = r.frame_count;
  out.width = r.width;
  out.height = r.height;
  out.audio = r.audio.empty() ? nullptr : r.audio.data();
  out.audio_samples = int(r.audio.size() / 2);
  out.audio_rate = r.audio_rate;
  out.latent = r.latent.empty() ? nullptr : r.latent.data();
  out.latent_floats = r.latent.size();
  out.is_cache_hit = r.is_cache_hit;
  out.encode_ms = r.encode_ms;
  out.pack_ms = r.pack_ms;
  out.sample_ms = r.sample_ms;
  out.decode_ms = r.decode_ms;
  out.restore_ms = r.restore_ms;
  out.step_ms = r.step_ms.empty() ? nullptr : r.step_ms.data();
  out.steps = int(r.step_ms.size());
  out.peak_bytes = r.peak_bytes;
}

std::optional<ProbedModel> probe_all_families(const Safetensors& st, std::exception_ptr* captured_err) noexcept {
  for (const Family& f : families()) {
    if (!f.probe) continue;
    try {
      if (std::optional<ModelSpec> spec = f.probe(st)) {
        if (!spec->family || !*spec->family) spec->family = f.name;
        return ProbedModel{&f, *spec, static_cast<std::uint64_t>(st.total_bytes())};
      }
    } catch (const parse::ValidationError&) {
      if (captured_err && !*captured_err) *captured_err = std::current_exception();
    } catch (...) {}
  }
  return std::nullopt;
}

const Family* probe_family_or_throw(const fs::path& path) {
  if (path.empty()) return nullptr;
  std::optional<Safetensors> st;
  try {
    st.emplace(path);
  } catch (...) {
    return nullptr;
  }
  std::exception_ptr err;
  if (const auto probed = probe_all_families(*st, &err)) return probed->family;
  if (err) std::rethrow_exception(err);
  return nullptr;
}

fs::path resolve_quantize_input(const Options& opts) {
  const auto roots = parse::model_search_roots(opts.has_explicit_models ? opts.models : fs::path{});
  if (opts.checkpoint.empty()) return resolve_checkpoint(opts, nullptr);
  if (!parse::is_bare_filename(opts.checkpoint)) return opts.checkpoint;
  try {
    return parse::resolve_model(opts.checkpoint, "diffusion_models", roots, "checkpoint");
  } catch (...) {
    return parse::resolve_model(opts.checkpoint, "text_encoders", roots, "checkpoint");
  }
}

}

std::span<const Family> families() { return detail::builtin_families(); }

const Family* probe_family(const Safetensors& ckpt) {
  const auto probed = probe_all_families(ckpt, nullptr);
  return probed ? probed->family : nullptr;
}

std::optional<ProbedModel> probe_model(const fs::path& path) {
  if (path.empty()) return std::nullopt;
  try {
    const Safetensors st(path);
    return probe_all_families(st, nullptr);
  } catch (...) {
    return std::nullopt;
  }
}

const Family* probe_family_path(const fs::path& path) {
  const auto probed = probe_model(path);
  return probed ? probed->family : nullptr;
}

RenderMeta render_meta(const h3_engine* e) {
  if (!e) return {};
  return e->last_meta;
}

fs::path resolved_checkpoint(const h3_engine* e) {
  return e ? e->options.checkpoint : fs::path{};
}

namespace detail {

h3_engine* open(const char* const* options, int count, h3_progress_fn fn, void* ctx) {
  auto e = std::make_unique<h3_engine>();
  e->progress_fn = fn;
  e->progress_ctx = ctx;
  set(*e, options, count);
  return e.release();
}

void set(h3_engine& e, const char* const* options, int count) {
  Options next = parse_with_auto_preset(options, count, e.options, true);
  RamBudgetGuard ram_guard(next, &e.options, !e.is_ready);
  try {
    const fs::path raw_ckpt = next.checkpoint;
    next.checkpoint = resolve_checkpoint(next, e.family);
    sync_resolved_checkpoint(next, raw_ckpt);
    check_file(next.checkpoint, "checkpoint");
  } catch (...) {
    if (!e.family) rethrow_if_extra_invalid(next);
    throw;
  }

  const auto primary_probed = probe_model(next.checkpoint);
  const Family* target = primary_probed ? primary_probed->family : probe_family_or_throw(next.checkpoint);
  if (!target)
    throw std::runtime_error(next.checkpoint.string() + ": unrecognized model checkpoint (no registered family matched)");
  if (target->validate) target->validate(next);
  const ModelSpec primary_spec = primary_probed ? primary_probed->spec : ModelSpec{};
  ResolvedUpscaler resolved_up = resolve_and_validate_upscaler(next, primary_spec);

  const bool device_changed = !e.stream || (next.device != e.options.device);
  const std::uint64_t min_free_mib =
      next.vram_budget_bytes > 0 ? std::clamp<std::uint64_t>(next.vram_budget_bytes >> 20, 1024, 4096) : 4096;
  if (device_changed) require_free_vram(next.device, min_free_mib);
  select_device(next.device);
  const gpu::Profile profile = pick_profile(gpu::read(next.device), next);

  const bool same_family =
      e.family != nullptr && (target == e.family || std::string_view(target->name) == std::string_view(e.family->name));
  if (same_family && e.pipeline) {
    if (device_changed) {
      select_device(e.options.device);
      teardown_pipeline(e.pipeline.get(), e.stream);
      recreate_stream_on_device(e, next.device);
      e.options.device = next.device;
    }
    try {
      e.pipeline->configure(next, profile, e.stream, e.progress_fn, e.progress_ctx);
    } catch (...) {
      if (device_changed) e.is_ready = false;
      throw;
    }
    commit_engine_state(e, target, nullptr, std::move(next), profile, resolved_up.family, resolved_up.spec,
                        std::move(resolved_up.options));
    ram_guard.commit();
    return;
  }

  if (e.pipeline) {
    select_device(e.options.device);
    teardown_pipeline(e.pipeline.get(), e.stream);
    e.pipeline.reset();
    e.family = nullptr;
    e.upscaler_family = nullptr;
    e.upscaler_spec = {};
    e.upscaler_options = {};
    e.last_result = {};
    e.last_meta = {};
    e.last_spec = {};
    e.is_ready = false;
    e.needs_reconfigure = false;
  }

  if (device_changed) {
    recreate_stream_on_device(e, next.device);
    e.options.device = next.device;
  } else {
    select_device(next.device);
  }

  auto next_pipe = target->create();
  try {
    next_pipe->configure(next, profile, e.stream, e.progress_fn, e.progress_ctx);
  } catch (...) {
    teardown_pipeline(next_pipe.get(), e.stream);
    e.pipeline.reset();
    e.family = nullptr;
    e.is_ready = false;
    throw;
  }
  commit_engine_state(e, target, std::move(next_pipe), std::move(next), profile, resolved_up.family, resolved_up.spec,
                      std::move(resolved_up.options));
  ram_guard.commit();
}

void render(h3_engine& e, const h3_inputs& in, h3_outputs& out) {
  if (!e.is_ready || !e.pipeline)
    throw std::runtime_error("the engine has no weights loaded: the last h3_set failed, set valid options again");
  CUDA_CHECK(cudaSetDevice(e.options.device));
  out = {};
  if (e.upscaler_family && in.frames > 0) {
    validate_upscaler_dimensionality(in.frames, e.upscaler_spec);
  }
  if (e.needs_reconfigure) {
    e.pipeline->configure(e.options, e.profile, e.stream, e.progress_fn, e.progress_ctx);
    e.needs_reconfigure = false;
  }
  perf::state().reset();
  perf::state().gpu_limit = e.options.gpu_limit;
  gpu::DutyScope duty_scope(e.options.gpu_limit);

  e.cancelled.store(false, std::memory_order_release);
  e.pipeline->set_cancel_flag(&e.cancelled);
  struct CancelReset {
    h3_engine& eng;
    ~CancelReset() noexcept {
      if (eng.pipeline) eng.pipeline->set_cancel_flag(nullptr);
      eng.cancelled.store(false, std::memory_order_release);
    }
  } cancel_reset{e};

  RenderResult base = e.pipeline->render(in, e.stream, e.progress_fn, e.progress_ctx);
  const RenderMeta base_meta = e.pipeline->meta();
  const ModelSpec ms = e.pipeline->spec();
  if (e.upscaler_family) {
    validate_upscaler_dimensionality(base.frame_count, e.upscaler_spec);

    StageTransfer xfer;
    xfer.frames = std::move(base.frames);
    xfer.frame_count = base.frame_count;
    xfer.width = base.width;
    xfer.height = base.height;
    xfer.fps = base.fps;
    xfer.audio = std::move(base.audio);
    xfer.audio_rate = base.audio_rate;
    xfer.encode_ms = base.encode_ms;
    xfer.pack_ms = base.pack_ms;
    xfer.sample_ms = base.sample_ms;
    xfer.decode_ms = base.decode_ms;
    xfer.restore_ms = base.restore_ms;
    xfer.step_ms = std::move(base.step_ms);
    xfer.peak_bytes = base.peak_bytes;
    base = {};

    std::size_t free_before = 0, total_vram = 0;
    const bool has_before = (cudaMemGetInfo(&free_before, &total_vram) == cudaSuccess);

    constexpr std::size_t k_min_warm_host_ram_bytes = std::size_t(8) << 30;
    const std::size_t avail_host = os::host_mem_info().effective_available_bytes();
    const bool hard_deload =
        e.options.is_oneshot || e.options.vram_budget_bytes > 0 || avail_host < k_min_warm_host_ram_bytes;
    if (hard_deload) {
      e.pipeline->release_vram(e.stream);
      e.needs_reconfigure = true;
    } else {
      e.pipeline->free_vram(e.stream);
    }
    gpu::sync_setup(e.stream);

    std::size_t free_after = 0;
    if (has_before && cudaMemGetInfo(&free_after, &total_vram) == cudaSuccess) {
      const std::size_t freed_mib = (free_after > free_before) ? ((free_after - free_before) >> 20) : 0;
      log("upscaler",
          std::format("deloaded base generator ({}): upscaler_deload_base_mib={} free_vram_mib={}",
                      hard_deload ? "release_vram" : "free_vram", freed_mib, free_after >> 20));
    }

    if (e.cancelled.load(std::memory_order_acquire)) throw std::runtime_error("cancelled");

    auto up = e.upscaler_family->create();
    up->set_cancel_flag(&e.cancelled);
    ScopeGuard up_guard([&] {
      up->set_cancel_flag(nullptr);
      up->release_vram(e.stream);
      gpu::drain_teardown(e.stream);
    });
    up->configure(e.upscaler_options, e.profile, e.stream, e.progress_fn, e.progress_ctx);

    h3_inputs up_in{};
    up_in.width = 0;
    up_in.height = 0;
    if (!e.upscaler_spec.supports_video) {
      up_in.sheet = xfer.frames.data();
      up_in.sheet_width = xfer.width;
      up_in.sheet_height = xfer.height;
    } else {
      up_in.guide = xfer.frames.data();
      up_in.guide_frames = xfer.frame_count;
      up_in.guide_width = xfer.width;
      up_in.guide_height = xfer.height;
      up_in.guide_fps = xfer.fps;
    }

    RenderResult hr = up->render(up_in, e.stream, e.progress_fn, e.progress_ctx);
    hr.audio = std::move(xfer.audio);
    hr.audio_rate = xfer.audio_rate;
    if (hr.fps <= 0.f) hr.fps = xfer.fps;
    hr.latent.clear();
    hr.latent_c = 0;
    hr.latent_t = 0;
    hr.latent_h = 0;
    hr.latent_w = 0;
    hr.encode_ms += xfer.encode_ms;
    hr.pack_ms += xfer.pack_ms;
    hr.sample_ms += xfer.sample_ms;
    hr.decode_ms += xfer.decode_ms;
    hr.restore_ms += xfer.restore_ms;
    hr.peak_bytes = std::max(xfer.peak_bytes, hr.peak_bytes);
    if (!xfer.step_ms.empty()) {
      xfer.step_ms.insert(xfer.step_ms.end(), hr.step_ms.begin(), hr.step_ms.end());
      hr.step_ms = std::move(xfer.step_ms);
    }
    e.last_result = std::move(hr);
  } else {
    e.last_result = std::move(base);
  }

  e.last_meta = base_meta;
  e.last_spec = {
      e.last_result.fps > 0.f ? e.last_result.fps : ms.default_fps,
      e.last_result.latent_c > 0 ? e.last_result.latent_c : ms.latent_channels,
      e.last_result.latent_t,
      e.last_result.latent_h,
      e.last_result.latent_w,
      ms.family ? ms.family : "",
  };
  populate_outputs(e.last_result, out);
}

void free_vram(h3_engine& e) {
  CUDA_CHECK(cudaSetDevice(e.options.device));
  if (e.stream) gpu::sync_setup(e.stream);
  if (e.pipeline) e.pipeline->free_vram(e.stream);
  e.last_result = {};
  if (e.stream) gpu::sync_setup(e.stream);
}

void quantize_checkpoint(const char* const* options, int count, const char* out_path, h3_progress_fn fn, void* ctx) {
  if (!out_path || !*out_path)
    throw std::runtime_error("h3_quantize_checkpoint: out_path must not be empty");
  Options opts = parse_with_auto_preset(options, count, {}, false);
  RamBudgetGuard ram_guard(opts, nullptr, true);
  opts.checkpoint = resolve_quantize_input(opts);
  check_file(opts.checkpoint, "checkpoint");

  require_free_vram(opts.device);
  select_device(opts.device);
  gpu::Stream stream = gpu::Stream::create(false);

  if (try_quantize_encoder(opts, fs::path(out_path), stream, fn, ctx)) {
    gpu::sync_download(stream);
    return;
  }

  const Family* target = probe_family_path(opts.checkpoint);
  if (!target || !target->quantize)
    throw std::runtime_error(opts.checkpoint.string() + ": checkpoint family does not support quantize");
  target->quantize(opts, fs::path(out_path), stream, fn, ctx);
  gpu::sync_download(stream);
}

}
}
