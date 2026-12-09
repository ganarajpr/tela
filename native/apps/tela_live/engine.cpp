#include "engine.h"

#include "core/arena.h"
#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/math.h"
#include "core/parse.h"
#include "core/perf.h"
#include "engine/media.h"
#include "jpeg_codec.h"
#include "models/common/fit.h"
#include "models/t5gemma/t5gemma.h"
#include "models/vidu_s3/config.h"
#include "models/vidu_s3/dit.h"
#include "models/vidu_s3/kv_cache.h"
#include "models/vidu_s3/refiner.h"
#include "models/wan_vae/wan_vae.h"
#include "nn/ctx.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <iostream>
#include <mutex>
#include <numbers>
#include <random>
#include <unordered_map>

namespace h3::live {
namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

constexpr std::size_t k_align_bytes = 256;
constexpr std::size_t k_t5_vram_budget_bytes = std::size_t(2) << 30;
constexpr std::size_t k_dit_headroom_bytes = std::size_t(3) << 30;
constexpr std::size_t k_refiner_headroom_bytes = std::size_t(5) << 29;
constexpr std::size_t k_refiner_tight_free_bytes = std::size_t(7) << 30;
constexpr std::size_t k_refiner_tight_cap_bytes = std::size_t(2) << 30;
constexpr std::size_t k_min_vram_budget_bytes = std::size_t(1) << 30;
constexpr std::size_t k_max_prompt_cache = 16;
constexpr std::size_t k_max_log_entries = 200;
constexpr int k_max_lr_dim = 1024;
constexpr int k_max_ref_dim = 1024;
constexpr int k_live_kv_frames = 5;

struct ModelPaths { fs::path backbone, text_encoder, video_vae, lightvae, refiner; };
struct CachedRef { std::vector<__nv_bfloat16> thwc; int h_lat = 0, w_lat = 0; };
struct EncodedPrompt { std::string text; int tokens = 0; std::vector<__nv_bfloat16> hidden; };

struct SessionLayout {
  int lr_w = 0, lr_h = 0, h_lat = 0, w_lat = 0, out_w = 0, out_h = 0;
  bool hd_refiner = false;
  std::uint64_t seed = 42;
  std::size_t dit_scratch_bytes = 0, enc_scratch_bytes = 0, refiner_scratch_bytes = 0, dec_scratch_bytes = 0, io_bytes = 0;
  std::size_t off_ref = 0, off_cap = 0, off_in_rgb = 0, off_src_lat = 0, off_target = 0, off_source = 0;
  std::size_t off_lr_win = 0, off_hr_out = 0, off_fb = 0, off_out_rgb = 0;
};

struct GaussianStream {
  std::mt19937_64 gen;
  explicit GaussianStream(std::uint64_t seed = 42) : gen(seed) {}
  void reseed(std::uint64_t seed) { gen.seed(seed); }

  void sample(float* dst, std::size_t elems) {
    for (std::size_t i = 0; i < elems;) {
      const double u1 = std::max(static_cast<double>(gen() >> 11) * 0x1p-53, 1e-30);
      const double u2 = static_cast<double>(gen() >> 11) * 0x1p-53;
      const double mag = std::sqrt(-2.0 * std::log(u1)), ang = 2.0 * std::numbers::pi * u2;
      dst[i++] = static_cast<float>(mag * std::cos(ang));
      if (i < elems) dst[i++] = static_cast<float>(mag * std::sin(ang));
    }
  }
};

double elapsed_ms(Clock::time_point t0) noexcept { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }
double wall_epoch_sec() noexcept { return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(); }

bool is_fatal_cuda_error(cudaError_t err) noexcept {
  switch (err) {
    case cudaErrorIllegalAddress: case cudaErrorIllegalInstruction: case cudaErrorMisalignedAddress:
    case cudaErrorInvalidAddressSpace: case cudaErrorInvalidPc: case cudaErrorLaunchFailure:
    case cudaErrorHardwareStackError: case cudaErrorAssert: case cudaErrorECCUncorrectable:
    case cudaErrorSystemNotReady: case cudaErrorDeviceUninitialized:
      return true;
    default: return false;
  }
}

bool looks_like_oom(const std::string& msg) noexcept {
  return msg.find("out of memory") != std::string::npos || msg.find("Out of memory") != std::string::npos ||
         msg.find("cudaErrorMemoryAllocation") != std::string::npos || msg.find("VRAM") != std::string::npos;
}

void query_vram_mb(int device, double& free_mb, double& total_mb) noexcept {
  free_mb = 0.0;
  total_mb = 0.0;
  gpu::NothrowDeviceGuard dg(device);
  std::size_t f = 0, t = 0;
  if (cudaMemGetInfo(&f, &t) == cudaSuccess) {
    free_mb = static_cast<double>(f) / 1048576.0;
    total_mb = static_cast<double>(t) / 1048576.0;
  } else {
    (void)cudaGetLastError();
  }
}

void pack_rgb_to_chw(const std::uint8_t* rgb, int h, int w, float* dst_chw) {
  const std::size_t hw = std::size_t(h) * std::size_t(w);
  float *r = dst_chw, *g = dst_chw + hw, *b = dst_chw + 2u * hw;
  constexpr float k_inv = 1.0f / 127.5f;
  for (std::size_t i = 0; i < hw; ++i) {
    const std::uint8_t* px = rgb + i * 3u;
    r[i] = static_cast<float>(px[0]) * k_inv - 1.0f;
    g[i] = static_cast<float>(px[1]) * k_inv - 1.0f;
    b[i] = static_cast<float>(px[2]) * k_inv - 1.0f;
  }
}

void unpack_tchw_to_rgb(const float* src_tchw, int frames, int h, int w, std::uint8_t* dst_rgb) {
  const std::size_t hw = std::size_t(h) * std::size_t(w);
  auto to_u8 = [](float v) -> std::uint8_t {
    const float cl = std::clamp(v, -1.0f, 1.0f);
    return static_cast<std::uint8_t>(std::clamp(static_cast<int>(std::lround((cl + 1.0f) * 127.5f)), 0, 255));
  };
  for (int f = 0; f < frames; ++f) {
    const float* r = src_tchw + std::size_t(f) * 3u * hw;
    const float* g = r + hw;
    const float* b = g + hw;
    std::uint8_t* out = dst_rgb + std::size_t(f) * 3u * hw;
    for (std::size_t i = 0; i < hw; ++i) {
      out[i * 3u + 0] = to_u8(r[i]);
      out[i * 3u + 1] = to_u8(g[i]);
      out[i * 3u + 2] = to_u8(b[i]);
    }
  }
}

void lat_cthw_to_thwc_bf16(const float* cthw, int channels, int hw, __nv_bfloat16* thwc) {
  for (int ch = 0; ch < channels; ++ch) {
    const float* plane = cthw + std::size_t(ch) * std::size_t(hw);
    for (int p = 0; p < hw; ++p) thwc[std::size_t(p) * std::size_t(channels) + std::size_t(ch)] = __float2bfloat16_rn(plane[p]);
  }
}

void lat_thwc_to_cthw_f32(const float* thwc, int channels, int hw, float* cthw) {
  for (int p = 0; p < hw; ++p) {
    const float* row = thwc + std::size_t(p) * std::size_t(channels);
    for (int ch = 0; ch < channels; ++ch) cthw[std::size_t(ch) * std::size_t(hw) + std::size_t(p)] = row[ch];
  }
}

RefImage fit_ref_rgb(const std::uint8_t* rgb, int sw, int sh, int target_w, int target_h, bool preserve_aspect) {
  int rw = target_w, rh = target_h;
  if (preserve_aspect) {
    const double area = static_cast<double>(target_w) * static_cast<double>(target_h);
    const double sc = std::sqrt(area / std::max(1.0, static_cast<double>(sw) * static_cast<double>(sh)));
    rw = align16(static_cast<int>(std::lround(sw * sc)), 128, 768);
    rh = align16(static_cast<int>(std::lround(sh * sc)), 128, 768);
    return {rw, rh, vae::fit_sheet(rgb, sw, sh, rw, rh)};
  }
  return {rw, rh, vae::fit_cover(rgb, sw, sh, rw, rh)};
}

fs::path first_existing(const fs::path& root, std::initializer_list<const char*> rels, bool require_file) {
  std::error_code ec;
  for (const char* rel : rels) {
    const fs::path cand = root / rel;
    if ((require_file ? fs::is_regular_file(cand, ec) : fs::exists(cand, ec)) && !ec) return cand;
  }
  return {};
}

ModelPaths resolve_model_paths(const fs::path& models_dir) {
  ModelPaths p{
      .backbone = first_existing(models_dir, {"editing-mini/backbone/quantized", "editing-mini/backbone"}, false),
      .text_encoder = first_existing(models_dir, {"t5gemma-9b-9b-prefixlm-it", "local/text_encoder"}, false),
      .video_vae = first_existing(models_dir, {"wan22_vae/Wan2.2_VAE.safetensors"}, true),
      .lightvae = first_existing(models_dir, {"lightvae/decoder.safetensors"}, true),
      .refiner = first_existing(models_dir, {"refiner/editing/quantized", "refiner/editing"}, false),
  };
  H3_CHECK(!p.backbone.empty(), "missing Editing Mini backbone under " + models_dir.string());
  H3_CHECK(!p.text_encoder.empty(), "missing T5Gemma text encoder under " + models_dir.string());
  H3_CHECK(!p.video_vae.empty(), "missing Wan2.2_VAE.safetensors under " + models_dir.string());
  H3_CHECK(!p.lightvae.empty(), "missing lightvae/decoder.safetensors under " + models_dir.string());
  return p;
}

std::size_t query_free_vram_bytes(bool& ok) noexcept {
  std::size_t free_b = 0, total_b = 0;
  ok = (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess);
  if (!ok) (void)cudaGetLastError();
  return free_b;
}

std::size_t compute_dit_budget_bytes() noexcept {
  bool ok = false;
  const std::size_t free_b = query_free_vram_bytes(ok);
  std::size_t budget = ok ? (free_b > k_dit_headroom_bytes ? free_b - k_dit_headroom_bytes : k_min_vram_budget_bytes) : 0u;
  if (const std::size_t env_cap = parse::default_vram_budget_bytes(); env_cap > 0u) {
    const std::size_t env_dit = env_cap > k_dit_headroom_bytes ? env_cap - k_dit_headroom_bytes : env_cap;
    budget = budget > 0u ? std::min(budget, env_dit) : env_dit;
  }
  return budget;
}

std::size_t compute_refiner_budget_bytes(std::size_t dit_vram_bytes) noexcept {
  bool ok = false;
  const std::size_t free_b = query_free_vram_bytes(ok);
  std::size_t usable = k_refiner_tight_cap_bytes;
  if (ok) {
    usable = free_b > k_refiner_headroom_bytes ? free_b - k_refiner_headroom_bytes : k_min_vram_budget_bytes;
    if (free_b < k_refiner_tight_free_bytes) usable = std::min(usable, k_refiner_tight_cap_bytes);
  }
  if (const std::size_t env_cap = parse::default_vram_budget_bytes(); env_cap > 0u) {
    const std::size_t reserved = dit_vram_bytes + k_refiner_headroom_bytes;
    usable = std::min(usable, env_cap > reserved ? env_cap - reserved : k_min_vram_budget_bytes);
  }
  return std::max(usable, k_min_vram_budget_bytes);
}

void validate_dims16(int w, int h, int max_dim, const char* code, const char* label) {
  if (w <= 0 || h <= 0 || w > max_dim || h > max_dim || (w % 16) != 0 || (h % 16) != 0) {
    throw LiveError(ErrorKind::invalid_input, code,
                    std::string(label) + " width/height must be multiples of 16 in (0, 1024]", false);
  }
}

}  // namespace

int align16(int value, int lo, int hi) noexcept {
  const int clamped = std::clamp(value, lo, hi);
  return std::clamp(((clamped + 8) / 16) * 16, lo, hi);
}

RefImage load_and_fit_ref(const fs::path& path, int target_w, int target_h, bool preserve_aspect) {
  const engine::Picture pic = engine::read_picture(path);
  H3_CHECK(pic.width > 0 && pic.height > 0 && pic.rgb.size() == std::size_t(pic.width) * std::size_t(pic.height) * 3u,
             "invalid image decoded from " + path.string());
  return fit_ref_rgb(pic.rgb.data(), pic.width, pic.height, target_w, target_h, preserve_aspect);
}

struct LiveEngine::Impl {
  explicit Impl(const LiveConfig& cfg) : cfg_(cfg), paths_(resolve_model_paths(cfg.models_dir)) {
    gpu::DeviceGuard dg(cfg_.device);
    stream_ = gpu::Stream::create(true, true);
    ev_start_ = gpu::Event::create(cudaEventDefault);
    ev_mid_ = gpu::Event::create(cudaEventDefault);
    ev_end_ = gpu::Event::create(cudaEventDefault);
    jpeg_.init(stream_);

    record_log("info", "loading Wan2.2 Encoder + LightVAE Decoder...");
    wan_enc_ = wan_vae::Encoder::load(paths_.video_vae, stream_);
    light_dec_ = wan_vae::Decoder::load(paths_.lightvae, stream_);

    record_log("info", "loading Editing Mini DiT (CUDA Graphs ON)...");
    vidu_s3::DitLoadOptions dopt{};
    dopt.device = cfg_.device;
    dopt.vram_budget_bytes = compute_dit_budget_bytes();
    dopt.allow_pin = true;
    dopt.cuda_graph = true;
    dopt.attn_backend = vidu_s3::AttnBackend::flash;
    dopt.kv_cache_frames = k_live_kv_frames;
    dit_.load(paths_.backbone, dopt, stream_);
    gpu::sync_setup(stream_);

    ready_.store(true, std::memory_order_release);
    record_log("info", "ready: resident=" + std::to_string(dit_.resident_layers()) + "/" +
                           std::to_string(dit_.config().layers) + " dit_vram_gb=" +
                           std::to_string(static_cast<double>(dit_.vram_bytes()) / 1073741824.0));
  }

  void release_session_vram() noexcept {
    gpu::drain_teardown(stream_);
    dit_.clear_graphs();
    jpeg_.release_buf();
    enc_state_.release(stream_);
    dec_state_.release(stream_);
    kv_.free_vram();
    scratch_.release();
    io_.release();
  }

  ~Impl() noexcept {
    try {
      gpu::NothrowDeviceGuard dg(cfg_.device);
      release_session_vram();
      jpeg_.release();
      if (t5_) t5_->free_vram(stream_);
      if (refiner_.loaded()) refiner_.free_vram(stream_);
      if (dit_.loaded()) dit_.free_vram(stream_);
      if (light_dec_) light_dec_->free_vram(stream_);
      if (wan_enc_) wan_enc_->free_vram(stream_);
    } catch (...) {}
  }

  void record_log(std::string level, std::string msg) {
    std::cerr << "[tela_live] [" << level << "] " << msg << "\n";
    std::lock_guard lk(logs_mu_);
    logs_.push_back({wall_epoch_sec(), std::move(level), std::move(msg)});
    while (logs_.size() > k_max_log_entries) logs_.pop_front();
  }

  std::vector<LogEntry> logs() const {
    std::lock_guard lk(logs_mu_);
    return {logs_.begin(), logs_.end()};
  }

  HealthSnapshot health() const noexcept {
    const bool healthy = cuda_healthy_.load(std::memory_order_acquire);
    HealthSnapshot h{ready_.load(std::memory_order_acquire) && healthy, healthy,
                     session_active_.load(std::memory_order_acquire), dit_.loaded() ? dit_.resident_layers() : 0,
                     dit_.loaded() ? dit_.config().layers : 0, 0.0, 0.0};
    query_vram_mb(cfg_.device, h.vram_free_mb, h.vram_total_mb);
    return h;
  }

  [[noreturn]] void handle_gpu_exception(const std::exception& e, const char* op) {
    const cudaError_t last = cudaGetLastError();
    const std::string msg = e.what();
    if (is_fatal_cuda_error(last)) {
      cuda_healthy_.store(false, std::memory_order_release);
      session_active_.store(false, std::memory_order_release);
      record_log("error", std::string(op) + " fatal CUDA fault (" + cudaGetErrorName(last) + "): " + msg);
      throw LiveError(ErrorKind::cuda_fatal, "cuda_fatal",
                      "Unrecoverable GPU fault during " + std::string(op) + ": " + msg, false);
    }
    if (last == cudaErrorMemoryAllocation || looks_like_oom(msg)) {
      recover_from_oom(op, msg);
      throw LiveError(ErrorKind::oom, "cuda_oom",
                      "GPU out of memory during " + std::string(op) +
                          " (transient buffers released; try a smaller resolution or Stage-1 mode): " + msg,
                      true);
    }
    record_log("error", std::string(op) + " failed: " + msg);
    throw LiveError(ErrorKind::internal, "internal_error", msg, true);
  }

  void recover_from_oom(const char* op, const std::string& msg) noexcept {
    record_log("warn", std::string(op) + " OOM — releasing transient session buffers: " + msg);
    session_active_.store(false, std::memory_order_release);
    try {
      gpu::NothrowDeviceGuard dg(cfg_.device);
      (void)cudaGetLastError();
      release_session_vram();
      if (t5_) t5_->free_vram(stream_);
      t5_.reset();
      if (refiner_.loaded()) refiner_.free_vram(stream_);
      (void)cudaGetLastError();
    } catch (...) {}
  }

  template <class Fn>
  decltype(auto) run_gpu_op(const char* op, Fn&& fn) {
    try {
      return fn();
    } catch (const LiveError& e) {
      if (e.kind == ErrorKind::oom) recover_from_oom(op, e.what());
      throw;
    } catch (const std::exception& e) {
      handle_gpu_exception(e, op);
    }
  }

  void ensure_cuda_healthy() const {
    if (!cuda_healthy_.load(std::memory_order_acquire)) {
      throw LiveError(ErrorKind::cuda_fatal, "cuda_fatal",
                      "GPU context is unhealthy after a fatal CUDA error; restart server", false);
    }
  }

  void load_refiner_deferred() {
    const std::size_t budget = compute_refiner_budget_bytes(dit_.loaded() ? dit_.vram_bytes() : 0u);
    if (refiner_.loaded()) {
      refiner_.set_vram_budget(budget, stream_);
      return;
    }
    record_log("info", "loading Editing Refiner (deferred GPU upload, budget_gb=" +
                           std::to_string(static_cast<double>(budget) / 1073741824.0) + ")...");
    vidu_s3::RefinerLoadOptions ropt{.device = cfg_.device, .allow_pin = true, .defer_upload = true};
    refiner_ = vidu_s3::Refiner::load(paths_.refiner, budget, stream_, ropt);
  }

  EncodedPrompt encode_prompt_cached(const std::string& prompt) {
    if (prompt == cached_prompt_ && !cached_cap_hidden_.empty()) {
      return {cached_prompt_, cached_cap_tokens_, cached_cap_hidden_};
    }
    if (const auto it = prompt_cache_.find(prompt); it != prompt_cache_.end()) {
      return {prompt, it->second.first, it->second.second};
    }
    if (refiner_.loaded()) refiner_.free_vram(stream_);

    auto release_t5 = h3::ScopeGuard([&] { if (t5_) { t5_->free_vram(stream_); t5_.reset(); } });
    if (!t5_) {
      record_log("info", "opening T5Gemma text encoder (bounded 2 GiB Ring budget)...");
      const std::size_t env_cap = parse::default_vram_budget_bytes();
      t5gemma::OpenOptions topt{cfg_.text_bf16 ? t5gemma::WeightPrecision::bf16 : t5gemma::WeightPrecision::int8, false,
                                cfg_.device, env_cap > 0u ? std::min(k_t5_vram_budget_bytes, env_cap) : k_t5_vram_budget_bytes};
      t5_ = std::make_unique<t5gemma::Encoder>(t5gemma::Encoder::open(paths_.text_encoder, topt));
    }

    const int cap_limit =
        dit_.config().caption_length > 0 ? dit_.config().caption_length : t5gemma::k_default_max_tokens;
    std::vector<std::int32_t> ids;
    std::vector<__nv_bfloat16> hidden = t5_->encode_text(prompt, stream_, static_cast<std::size_t>(cap_limit), &ids);
    H3_CHECK(!ids.empty(), "T5Gemma produced zero tokens for prompt");

    if (prompt_cache_.size() >= k_max_prompt_cache) prompt_cache_.clear();
    prompt_cache_[prompt] = {static_cast<int>(ids.size()), hidden};
    return {prompt, static_cast<int>(ids.size()), std::move(hidden)};
  }

  void h2d(void* dst, const void* src, std::size_t bytes) const {
    CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream_));
  }

  void d2h(void* dst, const void* src, std::size_t bytes) const {
    CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, stream_));
    gpu::sync_download(stream_);
  }

  std::vector<CachedRef> encode_refs(const std::vector<RefImage>& refs) {
    const int c_vid = dit_.config().video_channels;
    std::vector<CachedRef> out;
    out.reserve(refs.size());
    Arena ref_io;
    auto drain_ref = h3::ScopeGuard([&] { gpu::drain_teardown(stream_); });
    for (const RefImage& r : refs) {
      validate_dims16(r.width, r.height, k_max_ref_dim, "invalid_ref_dims", "ref");
      const std::size_t rgb_elems = std::size_t(3) * std::size_t(r.height) * std::size_t(r.width);
      if (r.rgb.size() != rgb_elems) {
        throw LiveError(ErrorKind::invalid_input, "invalid_ref_bytes", "ref RGB byte length mismatch", false);
      }
      const int rh_lat = r.height / 16, rw_lat = r.width / 16;
      const std::size_t lat_elems = std::size_t(c_vid) * std::size_t(rh_lat) * std::size_t(rw_lat);

      std::vector<float> host_rgb(rgb_elems);
      pack_rgb_to_chw(r.rgb.data(), r.height, r.width, host_rgb.data());

      const std::size_t rgb_bytes = round_up(rgb_elems * sizeof(float), k_align_bytes);
      const std::size_t lat_bytes = round_up(lat_elems * sizeof(float), k_align_bytes);
      if (ref_io.capacity() < rgb_bytes + lat_bytes) ref_io.resize(rgb_bytes + lat_bytes);
      const std::size_t sc_need = wan_enc_->frame_scratch_bytes(r.height, r.width);
      if (scratch_.capacity() < sc_need) {
        scratch_.resize(sc_need);
        dit_.clear_graphs();
      }

      auto* rgb_dev = reinterpret_cast<float*>(ref_io.at(0));
      auto* lat_dev = reinterpret_cast<float*>(ref_io.at(rgb_bytes));
      h2d(rgb_dev, host_rgb.data(), rgb_elems * sizeof(float));
      nn::Ctx c = nn::Ctx::over(scratch_.at(0), scratch_.capacity(), stream_);
      wan_enc_->encode_frame(c, rgb_dev, r.height, r.width, lat_dev, stream_);

      std::vector<float> host_lat(lat_elems);
      d2h(host_lat.data(), lat_dev, lat_elems * sizeof(float));

      CachedRef cr{.thwc = std::vector<__nv_bfloat16>(lat_elems), .h_lat = rh_lat, .w_lat = rw_lat};
      lat_cthw_to_thwc_bf16(host_lat.data(), c_vid, rh_lat * rw_lat, cr.thwc.data());
      out.push_back(std::move(cr));
    }
    drain_ref.dismiss();
    return out;
  }

  struct SessionPlan {
    int lr_w = 0, lr_h = 0;
    bool hd_refiner = false;
    std::uint64_t seed = 42;
    EncodedPrompt prompt;
    std::vector<CachedRef> refs;
  };

  SessionLayout plan_layout(const SessionPlan& plan, const std::vector<vidu_s3::kernels::Grid3D>& ref_grids,
                            int total_ref_tok) const {
    const int c_vid = dit_.config().video_channels;
    const int h_lat = plan.lr_h / 16, w_lat = plan.lr_w / 16, hw_lr = h_lat * w_lat;
    const int h_hr = h_lat * 2, w_hr = w_lat * 2, hw_hr = h_hr * w_hr;

    SessionLayout lay{plan.lr_w, plan.lr_h, h_lat, w_lat, plan.hd_refiner ? plan.lr_w * 2 : plan.lr_w,
                      plan.hd_refiner ? plan.lr_h * 2 : plan.lr_h, plan.hd_refiner, plan.seed};

    lay.dit_scratch_bytes =
        std::max(dit_.prefill_editing_scratch_bytes(ref_grids, plan.prompt.tokens),
                 dit_.step_editing_scratch_bytes(h_lat, w_lat, total_ref_tok, plan.prompt.tokens));
    lay.enc_scratch_bytes = std::max(wan_enc_->scratch_bytes(1, plan.lr_h, plan.lr_w, true),
                                     wan_enc_->scratch_bytes(4, plan.lr_h, plan.lr_w, true));
    if (plan.hd_refiner) {
      lay.refiner_scratch_bytes =
          std::max(refiner_.scratch_bytes({1, h_lat, w_lat, 0, 0, vidu_s3::AttnBackend::auto_default}),
                   refiner_.scratch_bytes({2, h_lat, w_lat, 1, 0, vidu_s3::AttnBackend::auto_default}));
      lay.dec_scratch_bytes = light_dec_->scratch_bytes(1, h_hr, w_hr, true);
      lay.enc_scratch_bytes = std::max(lay.enc_scratch_bytes, wan_enc_->frame_scratch_bytes(lay.out_h, lay.out_w));
    } else {
      lay.dec_scratch_bytes = light_dec_->scratch_bytes(1, h_lat, w_lat, true);
    }

    Bump bump = Bump::measure();
    auto place = [&](std::size_t bytes) -> std::size_t {
      if (bytes == 0u) return bump.offset;
      const std::size_t at = round_up(bump.offset, k_align_bytes);
      (void)bump.alloc<std::byte>(bytes, k_align_bytes);
      return at;
    };
    const std::size_t lat_f32 = std::size_t(c_vid) * std::size_t(hw_lr) * sizeof(float);
    const std::size_t hr_f32 = plan.hd_refiner ? (std::size_t(c_vid) * std::size_t(hw_hr) * sizeof(float)) : 0u;
    lay.off_ref = place(std::size_t(total_ref_tok) * std::size_t(c_vid) * sizeof(__nv_bfloat16));
    lay.off_cap = place(plan.prompt.hidden.size() * sizeof(__nv_bfloat16));
    lay.off_in_rgb = place(4u * 3u * std::size_t(lay.lr_h) * std::size_t(lay.lr_w) * sizeof(float));
    lay.off_src_lat = place(lat_f32);
    lay.off_target = place(lat_f32);
    lay.off_source = place(std::size_t(hw_lr) * std::size_t(c_vid) * sizeof(__nv_bfloat16));
    lay.off_lr_win = place(2u * lat_f32);
    lay.off_hr_out = plan.hd_refiner ? place(hr_f32) : 0u;
    lay.off_fb = plan.hd_refiner ? place(hr_f32) : 0u;
    lay.off_out_rgb = place(4u * 3u * std::size_t(lay.out_h) * std::size_t(lay.out_w) * sizeof(float));
    lay.io_bytes = bump.bytes(k_align_bytes);
    return lay;
  }

  void prepare_and_prefill(SessionPlan plan) {
    session_active_.store(false, std::memory_order_release);
    const int c_vid = dit_.config().video_channels;
    std::vector<vidu_s3::kernels::Grid3D> ref_grids;
    int total_ref_tok = 0;
    for (const CachedRef& r : plan.refs) {
      ref_grids.push_back({1, r.h_lat, r.w_lat});
      total_ref_tok += r.h_lat * r.w_lat;
    }

    const SessionLayout lay = plan_layout(plan, ref_grids, total_ref_tok);
    const int hw_lr = lay.h_lat * lay.w_lat;
    const vidu_s3::KvCacheSpec want_kv = dit_.make_kv_cache_spec(lay.h_lat, lay.w_lat, total_ref_tok, plan.prompt.tokens);
    bool buffers_changed = false;
    if (!kv_.allocated() || !(kv_.spec() == want_kv)) {
      kv_.allocate(want_kv, cfg_.device);
      buffers_changed = true;
    }

    const std::size_t sc_need =
        std::max({lay.dit_scratch_bytes, lay.enc_scratch_bytes, lay.refiner_scratch_bytes, lay.dec_scratch_bytes});
    if (scratch_.capacity() < sc_need || scratch_.capacity() > sc_need * 2u) {
      scratch_.resize(sc_need);
      buffers_changed = true;
    }
    if (io_.capacity() < lay.io_bytes || io_.capacity() > lay.io_bytes * 2u) {
      io_.resize(lay.io_bytes);
      buffers_changed = true;
    }
    if (buffers_changed) dit_.clear_graphs();

    auto* ref_dev = reinterpret_cast<__nv_bfloat16*>(io_.at(lay.off_ref));
    auto* cap_dev = reinterpret_cast<__nv_bfloat16*>(io_.at(lay.off_cap));
    std::vector<vidu_s3::RefLatentView> views;
    views.reserve(plan.refs.size());
    std::size_t off = 0;
    for (const CachedRef& r : plan.refs) {
      h2d(ref_dev + off, r.thwc.data(), r.thwc.size() * sizeof(__nv_bfloat16));
      views.push_back({ref_dev + off, r.h_lat, r.w_lat});
      off += r.thwc.size();
    }
    h2d(cap_dev, plan.prompt.hidden.data(), plan.prompt.hidden.size() * sizeof(__nv_bfloat16));

    enc_state_.reset(stream_);
    dec_state_.reset(stream_);
    nn::Ctx ctx = nn::Ctx::over(scratch_.at(0), lay.dit_scratch_bytes, stream_);
    dit_.prefill_editing(ctx, views, cap_dev, plan.prompt.tokens, kv_, stream_);
    gpu::sync_setup(stream_);

    const std::size_t lat_elems = std::size_t(c_vid) * std::size_t(hw_lr);
    host_in_rgb_.resize(4u * 3u * std::size_t(lay.lr_h) * std::size_t(lay.lr_w));
    host_src_lat_.resize(lat_elems);
    host_source_bf16_.resize(lat_elems);
    host_target_.resize(lat_elems);
    cur_lr_cthw_.resize(lat_elems);
    prev_lr_cthw_.resize(lat_elems);
    host_lr_win_.resize(2u * lat_elems);
    host_out_rgb_.resize(4u * 3u * std::size_t(lay.out_h) * std::size_t(lay.out_w));
    dec_rgb_.reserve(3u * std::size_t(lay.lr_h) * std::size_t(lay.lr_w));
    out_rgb_.resize(4u * 3u * std::size_t(lay.out_h) * std::size_t(lay.out_w));

    layout_ = lay;
    cached_prompt_ = std::move(plan.prompt.text);
    cached_cap_tokens_ = plan.prompt.tokens;
    cached_cap_hidden_ = std::move(plan.prompt.hidden);
    refs_ = std::move(plan.refs);
    rng_.reseed(layout_.seed);
    frame_idx_ = 0;
    has_prev_lr_ = false;
    session_active_.store(true, std::memory_order_release);
  }

  double encode_chunk(int t_in, const std::vector<std::pair<const std::uint8_t*, std::size_t>>& jpegs) {
    const auto t0 = Clock::now();
    const int c_vid = dit_.config().video_channels;
    const int hw_lr = layout_.h_lat * layout_.w_lat;
    const std::size_t frame_elems = 3u * std::size_t(layout_.lr_h) * std::size_t(layout_.lr_w);
    for (int f = 0; f < t_in; ++f) {
      int dw = 0, dh = 0;
      jpeg_.decode_rgb(jpegs[std::size_t(f)].first, jpegs[std::size_t(f)].second, dec_rgb_, dw, dh, stream_);
      const std::uint8_t* src_rgb = dec_rgb_.data();
      std::vector<std::uint8_t> resized;
      if (dw != layout_.lr_w || dh != layout_.lr_h) {
        resized = vae::fit_cover(dec_rgb_.data(), dw, dh, layout_.lr_w, layout_.lr_h);
        src_rgb = resized.data();
      }
      pack_rgb_to_chw(src_rgb, layout_.lr_h, layout_.lr_w, host_in_rgb_.data() + std::size_t(f) * frame_elems);
    }
    auto* in_rgb_dev = reinterpret_cast<float*>(io_.at(layout_.off_in_rgb));
    auto* src_lat_dev = reinterpret_cast<float*>(io_.at(layout_.off_src_lat));
    h2d(in_rgb_dev, host_in_rgb_.data(), std::size_t(t_in) * frame_elems * sizeof(float));
    nn::Ctx c = nn::Ctx::over(scratch_.at(0), layout_.enc_scratch_bytes, stream_);
    wan_enc_->encode(c, in_rgb_dev, t_in, layout_.lr_h, layout_.lr_w, src_lat_dev, &enc_state_, stream_);
    d2h(host_src_lat_.data(), src_lat_dev, host_src_lat_.size() * sizeof(float));
    lat_cthw_to_thwc_bf16(host_src_lat_.data(), c_vid, hw_lr, host_source_bf16_.data());
    return elapsed_ms(t0);
  }

  double denoise_chunk(bool& used_graph) {
    const auto t0 = Clock::now();
    const int c_vid = dit_.config().video_channels;
    const int hw_lr = layout_.h_lat * layout_.w_lat;
    rng_.sample(host_target_.data(), host_target_.size());
    auto* target_dev = reinterpret_cast<float*>(io_.at(layout_.off_target));
    auto* source_dev = reinterpret_cast<__nv_bfloat16*>(io_.at(layout_.off_source));
    h2d(target_dev, host_target_.data(), host_target_.size() * sizeof(float));
    h2d(source_dev, host_source_bf16_.data(), host_source_bf16_.size() * sizeof(__nv_bfloat16));
    const int before = perf::state().cuda_graph.captures.load(std::memory_order_relaxed) +
                       perf::state().cuda_graph.replays.load(std::memory_order_relaxed);
    nn::Ctx c = nn::Ctx::over(scratch_.at(0), layout_.dit_scratch_bytes, stream_);
    dit_.denoise_editing_chunk(c, target_dev, source_dev, frame_idx_, layout_.h_lat, layout_.w_lat, kv_, nullptr,
                               stream_);
    const int after = perf::state().cuda_graph.captures.load(std::memory_order_relaxed) +
                      perf::state().cuda_graph.replays.load(std::memory_order_relaxed);
    used_graph = (after > before);
    d2h(host_target_.data(), target_dev, host_target_.size() * sizeof(float));
    lat_thwc_to_cthw_f32(host_target_.data(), c_vid, hw_lr, cur_lr_cthw_.data());
    return elapsed_ms(t0);
  }

  int decode_chunk(double& refiner_ms, double& dec_ms, std::vector<std::vector<std::uint8_t>>& out_jpegs) {
    const int c_vid = dit_.config().video_channels;
    const int hw_lr = layout_.h_lat * layout_.w_lat;
    auto* lr_win_dev = reinterpret_cast<float*>(io_.at(layout_.off_lr_win));
    auto* out_rgb_dev = reinterpret_cast<float*>(io_.at(layout_.off_out_rgb));
    const int px_frames = wan_vae::Decoder::output_frames(1, &dec_state_);
    H3_CHECK(px_frames >= 1 && px_frames <= 4, "unexpected LightVAE decoded frame count");
    const std::size_t out_frame_elems = 3u * std::size_t(layout_.out_h) * std::size_t(layout_.out_w);
    const std::size_t out_rgb_bytes = std::size_t(px_frames) * out_frame_elems * sizeof(float);

    if (!layout_.hd_refiner) {
      const auto t0 = Clock::now();
      h2d(lr_win_dev, cur_lr_cthw_.data(), cur_lr_cthw_.size() * sizeof(float));
      nn::Ctx c = nn::Ctx::over(scratch_.at(0), layout_.dec_scratch_bytes, stream_);
      light_dec_->decode(c, lr_win_dev, 1, layout_.h_lat, layout_.w_lat, out_rgb_dev, &dec_state_, stream_);
      d2h(host_out_rgb_.data(), out_rgb_dev, out_rgb_bytes);
      dec_ms = elapsed_ms(t0);
    } else {
      auto* hr_out_dev = reinterpret_cast<float*>(io_.at(layout_.off_hr_out));
      auto* fb_dev = reinterpret_cast<float*>(io_.at(layout_.off_fb));
      vidu_s3::WindowInput wi{lr_win_dev, has_prev_lr_ ? fb_dev : nullptr, nullptr, nullptr, has_prev_lr_ ? 2 : 1,
                              layout_.h_lat, layout_.w_lat, has_prev_lr_ ? 1 : 0, 0, layout_.seed, frame_idx_, !has_prev_lr_};
      if (!has_prev_lr_) {
        h2d(lr_win_dev, cur_lr_cthw_.data(), cur_lr_cthw_.size() * sizeof(float));
      } else {
        for (int ch = 0; ch < c_vid; ++ch) {
          float* dst = host_lr_win_.data() + std::size_t(ch) * 2u * std::size_t(hw_lr);
          std::memcpy(dst, prev_lr_cthw_.data() + std::size_t(ch) * std::size_t(hw_lr), std::size_t(hw_lr) * sizeof(float));
          std::memcpy(dst + hw_lr, cur_lr_cthw_.data() + std::size_t(ch) * std::size_t(hw_lr), std::size_t(hw_lr) * sizeof(float));
        }
        h2d(lr_win_dev, host_lr_win_.data(), host_lr_win_.size() * sizeof(float));
      }
      ev_start_.record(stream_);
      nn::Ctx c = nn::Ctx::over(scratch_.at(0), layout_.refiner_scratch_bytes, stream_);
      refiner_.refine_window(c, wi, hr_out_dev, stream_);
      ev_mid_.record(stream_);
      c = nn::Ctx::over(scratch_.at(0), layout_.dec_scratch_bytes, stream_);
      light_dec_->decode(c, hr_out_dev, 1, layout_.h_lat * 2, layout_.w_lat * 2, out_rgb_dev, &dec_state_, stream_);
      const float* last_rgb = out_rgb_dev + std::size_t(px_frames - 1) * out_frame_elems;
      c = nn::Ctx::over(scratch_.at(0), layout_.enc_scratch_bytes, stream_);
      wan_enc_->encode_frame(c, last_rgb, layout_.out_h, layout_.out_w, fb_dev, stream_);
      ev_end_.record(stream_);
      d2h(host_out_rgb_.data(), out_rgb_dev, out_rgb_bytes);
      float r_ms = 0.0f, d_ms = 0.0f;
      if (cudaEventElapsedTime(&r_ms, ev_start_, ev_mid_) != cudaSuccess) (void)cudaGetLastError();
      if (cudaEventElapsedTime(&d_ms, ev_mid_, ev_end_) != cudaSuccess) (void)cudaGetLastError();
      refiner_ms = static_cast<double>(r_ms);
      dec_ms = static_cast<double>(d_ms);
    }

    prev_lr_cthw_.swap(cur_lr_cthw_);
    has_prev_lr_ = true;
    out_rgb_.resize(std::size_t(px_frames) * out_frame_elems);
    unpack_tchw_to_rgb(host_out_rgb_.data(), px_frames, layout_.out_h, layout_.out_w, out_rgb_.data());
    out_jpegs.reserve(static_cast<std::size_t>(px_frames));
    for (int f = 0; f < px_frames; ++f) {
      out_jpegs.push_back(
          jpeg_.encode_rgb(out_rgb_.data() + std::size_t(f) * out_frame_elems, layout_.out_w, layout_.out_h, stream_));
    }
    return px_frames;
  }

  InitReply init_session(const InitSpec& spec) {
    ensure_cuda_healthy();
    validate_dims16(spec.width, spec.height, k_max_lr_dim, "invalid_resolution", "session");
    if (spec.prompt.empty()) throw LiveError(ErrorKind::invalid_input, "empty_prompt", "prompt must not be empty", false);
    if (spec.refs.empty() || spec.refs.size() > 2) {
      throw LiveError(ErrorKind::invalid_input, "invalid_refs", "refs must contain 1 or 2 images", false);
    }
    if (spec.hd_refiner && paths_.refiner.empty()) {
      throw LiveError(ErrorKind::invalid_input, "missing_refiner", "hd_refiner requested but refiner checkpoint not found",
                      false);
    }

    std::lock_guard lk(gpu_mu_);
    gpu::DeviceGuard dg(cfg_.device);
    const auto t0 = Clock::now();
    run_gpu_op("init_session", [&] {
      EncodedPrompt prompt = encode_prompt_cached(spec.prompt);
      if (!spec.hd_refiner && refiner_.loaded()) {
        gpu::drain_teardown(stream_);
        refiner_ = {};
      }
      if (spec.hd_refiner) load_refiner_deferred();
      SessionPlan plan{spec.width, spec.height, spec.hd_refiner, spec.seed, std::move(prompt), encode_refs(spec.refs)};
      prepare_and_prefill(std::move(plan));
    });

    InitReply r{layout_.out_w, layout_.out_h, layout_.lr_w, layout_.lr_h, dit_.resident_layers(),
                dit_.config().layers, static_cast<int>(refs_.size()), elapsed_ms(t0), layout_.hd_refiner, 0.0, 0.0};
    query_vram_mb(cfg_.device, r.vram_free_mb, r.vram_total_mb);
    return r;
  }

  double update_prompt(const std::string& prompt) {
    ensure_cuda_healthy();
    if (prompt.empty()) {
      throw LiveError(ErrorKind::invalid_input, "empty_prompt", "prompt must not be empty", false);
    }
    std::lock_guard lk(gpu_mu_);
    gpu::DeviceGuard dg(cfg_.device);
    const auto t0 = Clock::now();
    if (prompt == cached_prompt_ && session_active_.load(std::memory_order_acquire)) return 0.0;
    run_gpu_op("update_prompt", [&] {
      EncodedPrompt enc = encode_prompt_cached(prompt);
      if (session_active_.load(std::memory_order_acquire)) {
        SessionPlan plan{layout_.lr_w, layout_.lr_h, layout_.hd_refiner, layout_.seed, std::move(enc), refs_};
        prepare_and_prefill(std::move(plan));
      } else {
        cached_prompt_ = std::move(enc.text);
        cached_cap_tokens_ = enc.tokens;
        cached_cap_hidden_ = std::move(enc.hidden);
      }
    });
    return elapsed_ms(t0);
  }

  void stop_session() {
    std::lock_guard lk(gpu_mu_);
    session_active_.store(false, std::memory_order_release);
    frame_idx_ = 0;
    has_prev_lr_ = false;
    if (cuda_healthy_.load(std::memory_order_acquire)) {
      gpu::DeviceGuard dg(cfg_.device);
      release_session_vram();
    }
    t5_.reset();
    refiner_ = {};
  }

  RefImage decode_jpeg_ref(const std::uint8_t* data, std::size_t bytes, int target_w, int target_h,
                           bool preserve_aspect) {
    ensure_cuda_healthy();
    std::lock_guard lk(gpu_mu_);
    gpu::DeviceGuard dg(cfg_.device);
    int sw = 0, sh = 0;
    const std::vector<std::uint8_t> raw =
        run_gpu_op("decode_jpeg_ref", [&] { return jpeg_.decode_rgb(data, bytes, sw, sh, stream_); });
    return fit_ref_rgb(raw.data(), sw, sh, target_w, target_h, preserve_aspect);
  }

  ChunkReply step_chunk_jpegs(int width, int height,
                              const std::vector<std::pair<const std::uint8_t*, std::size_t>>& jpegs) {
    ensure_cuda_healthy();
    std::lock_guard lk(gpu_mu_);
    const int n_frames = static_cast<int>(jpegs.size());
    if (!session_active_.load(std::memory_order_acquire)) {
      throw LiveError(ErrorKind::conflict, "session_inactive", "session not initialized; send start first", false);
    }
    if (width != layout_.lr_w || height != layout_.lr_h) {
      throw LiveError(ErrorKind::invalid_input, "chunk_dim_mismatch", "chunk dims do not match initialized resolution",
                      false);
    }
    if (!((frame_idx_ == 0) ? (n_frames >= 1 && n_frames <= 4) : (n_frames == 4))) {
      throw LiveError(ErrorKind::invalid_input, "invalid_frame_count",
                      "chunk 0 requires 1..4 frames; subsequent chunks require 4 frames", false);
    }

    gpu::DeviceGuard dg(cfg_.device);
    const auto total_t0 = Clock::now();
    const int t_in = (frame_idx_ == 0) ? 1 : 4;
    double enc_ms = 0.0, dit_ms = 0.0, refiner_ms = 0.0, dec_ms = 0.0;
    bool used_graph = false;
    int px_frames = 0;
    std::vector<std::vector<std::uint8_t>> out_jpegs;

    run_gpu_op("step_chunk", [&] {
      enc_ms = encode_chunk(t_in, jpegs);
      dit_ms = denoise_chunk(used_graph);
      px_frames = decode_chunk(refiner_ms, dec_ms, out_jpegs);
    });

    const double total_ms = elapsed_ms(total_t0);
    const double fps = total_ms > 0.0 ? (1000.0 * static_cast<double>(px_frames) / total_ms) : 0.0;
    ChunkReply rep{frame_idx_++, px_frames, layout_.out_w, layout_.out_h, enc_ms, dit_ms, refiner_ms, dec_ms, total_ms,
                   fps, used_graph, dit_.resident_layers(), dit_.config().layers, 0.0, 0.0, std::move(out_jpegs)};
    query_vram_mb(cfg_.device, rep.vram_free_mb, rep.vram_total_mb);
    return rep;
  }

  LiveConfig cfg_;
  ModelPaths paths_;
  gpu::Stream stream_;
  gpu::Event ev_start_, ev_mid_, ev_end_;
  NvJpegCodec jpeg_;

  std::mutex gpu_mu_;
  mutable std::mutex logs_mu_;
  std::deque<LogEntry> logs_;
  std::atomic<bool> ready_{false}, cuda_healthy_{true}, session_active_{false};

  std::unique_ptr<t5gemma::Encoder> t5_;
  std::unique_ptr<wan_vae::Encoder> wan_enc_;
  std::unique_ptr<wan_vae::Decoder> light_dec_;
  vidu_s3::Dit dit_;
  vidu_s3::Refiner refiner_;
  vidu_s3::KvCache kv_;
  wan_vae::StreamState enc_state_, dec_state_;
  Arena scratch_, io_;

  std::string cached_prompt_;
  std::vector<__nv_bfloat16> cached_cap_hidden_;
  int cached_cap_tokens_ = 0;
  std::unordered_map<std::string, std::pair<int, std::vector<__nv_bfloat16>>> prompt_cache_;
  std::vector<CachedRef> refs_;

  SessionLayout layout_{};
  bool has_prev_lr_ = false;
  int frame_idx_ = 0;
  GaussianStream rng_{42};

  std::vector<float> host_in_rgb_, host_src_lat_, host_target_, cur_lr_cthw_, prev_lr_cthw_, host_lr_win_, host_out_rgb_;
  std::vector<__nv_bfloat16> host_source_bf16_;
  std::vector<std::uint8_t> dec_rgb_, out_rgb_;
};

LiveEngine::LiveEngine(const LiveConfig& cfg) : impl_(std::make_unique<Impl>(cfg)) {}
LiveEngine::~LiveEngine() noexcept = default;
InitReply LiveEngine::init_session(const InitSpec& spec) { return impl_->init_session(spec); }
double LiveEngine::update_prompt(const std::string& prompt) { return impl_->update_prompt(prompt); }
void LiveEngine::stop_session() { impl_->stop_session(); }
RefImage LiveEngine::decode_jpeg_ref(const std::uint8_t* data, std::size_t bytes, int target_w, int target_h,
                                     bool preserve_aspect) {
  return impl_->decode_jpeg_ref(data, bytes, target_w, target_h, preserve_aspect);
}
ChunkReply LiveEngine::step_chunk_jpegs(int width, int height,
                                        const std::vector<std::pair<const std::uint8_t*, std::size_t>>& jpegs) {
  return impl_->step_chunk_jpegs(width, height, jpegs);
}
HealthSnapshot LiveEngine::health() const noexcept { return impl_->health(); }
void LiveEngine::record_log(std::string level, std::string msg) { impl_->record_log(std::move(level), std::move(msg)); }
std::vector<LogEntry> LiveEngine::logs() const { return impl_->logs(); }

}  // namespace h3::live
