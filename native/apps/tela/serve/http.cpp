#include "serve/internal.h"

#include "engine/options.h"
#include "engine/pipeline.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <filesystem>
#include <locale>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace h3::cli {

bool has_header_crlf(std::string_view value) noexcept {
  return value.find('\r') != std::string_view::npos || value.find('\n') != std::string_view::npos;
}

std::pair<std::string, int> parse_listen_addr(std::string_view addr) {
  if (addr.empty()) usage("--listen requires <host:port>");
  std::string host;
  std::string_view port_sv;
  if (addr.front() == '[') {
    const std::size_t close = addr.find(']');
    if (close == std::string_view::npos || close + 2 > addr.size() || addr[close + 1] != ':')
      usage("--listen IPv6 address must be [host]:port");
    host = std::string(addr.substr(1, close - 1)), port_sv = addr.substr(close + 2);
  } else {
    const std::size_t colon = addr.rfind(':');
    if (colon == std::string_view::npos) usage("--listen requires <host:port>");
    host = std::string(addr.substr(0, colon)), port_sv = addr.substr(colon + 1);
  }
  if (host.empty()) host = "0.0.0.0";
  int port = 0;
  if (!read_integer(port_sv, port) || port < 0 || port > 65535) usage("--listen port must be in 0..65535");
  return {std::move(host), port};
}

namespace {

namespace fs = std::filesystem;
using serve_detail::Clock;
using serve_detail::since_ms;

std::atomic<bool> g_stop{false};
static_assert(std::atomic<bool>::is_always_lock_free);

void handle_signal(int) { g_stop.store(true, std::memory_order_release); }

std::pair<std::uint64_t, std::uint64_t> query_vram_mb(int device) {
  std::size_t free_b = 0, total_b = 0;
  if (cudaSetDevice(device) != cudaSuccess || cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
    (void)cudaGetLastError();
    return {0, 0};
  }
  return {free_b >> 20, total_b >> 20};
}

class LiveStatus {
 public:
  RenderStatus get() const {
    std::lock_guard<std::mutex> lk(mu_);
    return value_;
  }
  void set(RenderStatus next) {
    std::lock_guard<std::mutex> lk(mu_);
    value_ = std::move(next);
  }

 private:
  mutable std::mutex mu_;
  RenderStatus value_;
};

struct BusyGuard {
  LiveStatus& live;
  explicit BusyGuard(LiveStatus& l) : live(l) { live.set({.busy = true, .stage = "prepare"}); }
  ~BusyGuard() noexcept { live.set({}); }
  BusyGuard(const BusyGuard&) = delete;
  BusyGuard& operator=(const BusyGuard&) = delete;
};

struct ServerState {
  h3_engine* engine = nullptr;
  LiveStatus live;
  std::atomic<h3_engine*> cancel_engine{nullptr};
  int device = 0;
  engine::VideoEncodeOptions video_encode{};
  ServeOptionPolicy policy;
  std::vector<parse::ModelRoot> model_roots;
  std::vector<std::string> last_options;
  std::mutex render_mu;
};

struct RelayCtx {
  const ProgressFn* on_progress = nullptr;
  LiveStatus* live = nullptr;
  int last_pct = 0;
};

const char* stage_name(h3_stage stage) noexcept {
  switch (stage) {
    case H3_STAGE_ENCODE_START: case H3_STAGE_ENCODE_DONE: return "encode";
    case H3_STAGE_SAMPLE_START: case H3_STAGE_BLOCK: case H3_STAGE_STEP_X0: return "sample";
    case H3_STAGE_DECODE_START: case H3_STAGE_DECODE_DONE: return "decode";
    case H3_STAGE_DONE: return "done";
    case H3_STAGE_CALIBRATE: return "calibrate";
  }
  return "render";
}

void write_pcm_atomic(const fs::path& path, const float* pcm, int samples) {
  const fs::path tmp = fs::path(path).concat(".tmp");
  const std::size_t bytes = std::size_t(samples) * 2 * sizeof(float);
  std::FILE* fp = os::open_file_write(tmp);
  bool ok = fp != nullptr && std::fwrite(pcm, 1, bytes, fp) == bytes;
  try {
    if (ok) os::sync_file(fp, tmp);
  } catch (...) {
    ok = false;
  }
  const bool closed = fp == nullptr || std::fclose(fp) == 0;
  if (!ok || !closed) {
    std::error_code ec;
    fs::remove(tmp, ec);
    throw std::runtime_error("cannot write " + path.string());
  }
  os::atomic_replace(tmp, path);
}

void relay_progress(void* raw, const h3_progress_event* ev) {
  auto* ctx = static_cast<RelayCtx*>(raw);
  if (!ctx || !ev) return;
  int pct = ctx->last_pct;
  switch (ev->stage) {
    case H3_STAGE_ENCODE_START: pct = 5; break;
    case H3_STAGE_ENCODE_DONE: pct = 15; break;
    case H3_STAGE_SAMPLE_START: pct = 18; break;
    case H3_STAGE_BLOCK:
      if (ev->steps > 0 && ev->blocks > 0)
        pct = 18 + int(std::clamp((double(ev->step) + double(ev->block) / ev->blocks) / ev->steps, 0.0, 1.0) * 67.0);
      break;
    case H3_STAGE_STEP_X0:
      if (ev->steps > 0) pct = 18 + int(std::clamp(double(ev->step + 1) / ev->steps, 0.0, 1.0) * 67.0);
      break;
    case H3_STAGE_DECODE_START: pct = 86; break;
    case H3_STAGE_DECODE_DONE: pct = 95; break;
    case H3_STAGE_DONE: pct = 99; break;
    default: break;
  }
  if (pct > ctx->last_pct) {
    ctx->last_pct = pct;
    if (ctx->on_progress && *ctx->on_progress) (*ctx->on_progress)(pct);
  }
  if (ctx->live)
    ctx->live->set({.busy = true, .stage = stage_name(ev->stage), .step = ev->step, .steps = ev->steps,
                    .block = ev->block, .blocks = ev->blocks, .pct = ctx->last_pct});
}

RenderResult execute_render(ServerState& st, const RenderSpec& job, const ProgressFn& on_progress) {
  const auto t0 = Clock::now();
  const RefBundle refs = parse_refs(job.refs);
  check_audio_ref_mode(refs.audios.size(), job.options);
  const LoadedRefs media = load_render_refs(refs, job.frames);

  const std::string req_model = !job.model.empty() ? job.model : find_option_value(job.options, "checkpoint");
  std::string resolved_ckpt = st.policy.startup_checkpoint, target_family = st.policy.startup_family;
  if (!req_model.empty() && ascii_lower(req_model) != "default" && ascii_lower(req_model) != "tela") {
    const fs::path ckpt_path = parse::resolve_model(req_model, "diffusion_models", st.model_roots, "checkpoint");
    resolved_ckpt = ckpt_path.string();
    if (auto p = probe_cached(ckpt_path); p && p->family)
      target_family = p->spec.family ? std::string(p->spec.family) : std::string(p->family->name);
  }
  const std::vector<std::string> eff = build_effective_options(st.policy, resolved_ckpt, target_family, job.options);
  engine::VideoEncodeOptions encode = st.video_encode;
  if (job.has_crf) encode.crf = job.video_encode.crf;
  if (!job.video_encode.pix_fmt.empty()) encode.pix_fmt = job.video_encode.pix_fmt;
  engine::validate_video_encode(encode);

  std::lock_guard<std::mutex> lk(st.render_mu);
  if (!st.engine) throw std::runtime_error("engine is not loaded");
  const BusyGuard busy(st.live);
  if (eff != st.last_options) {
    std::vector<std::string> reset_opts{"reset=on"};
    reset_opts.insert(reset_opts.end(), eff.begin(), eff.end());
    std::vector<const char*> ptrs;
    for (const std::string& o : reset_opts) ptrs.push_back(o.c_str());
    if (h3_set(st.engine, ptrs.data(), int(ptrs.size()))) { st.last_options.clear(); throw std::runtime_error(h3_error(st.engine)); }
    st.last_options = eff;
  }

  const h3_inputs inputs = build_inputs(media.guide_views, media.sheet_views, media.audio_views, job.prompt,
                                        job.width, job.height, job.frames, job.seed ? job.seed : random_seed(),
                                        job.prompt_neg, job.cfg);
  RelayCtx rctx{on_progress ? &on_progress : nullptr, &st.live, 0};
  h3_set_progress(st.engine, &relay_progress, &rctx);
  struct Detach { h3_engine* eng; ~Detach() { h3_set_progress(eng, nullptr, nullptr); } } detach{st.engine};

  h3_outputs out{};
  if (h3_render(st.engine, &inputs, &out)) throw std::runtime_error(h3_error(st.engine));
  if (!job.last_frame_out.empty() && out.frames && out.frame_count >= 1)
    engine::write_png_fast(out.frames + std::size_t(out.frame_count - 1) * out.width * out.height * 3, out.width,
                           out.height, job.last_frame_out);
  if (!job.audio_pcm_out.empty() && out.audio && out.audio_samples > 0)
    write_pcm_atomic(job.audio_pcm_out, out.audio, out.audio_samples);
  h3_output_spec ospec{};
  h3_get_output_spec(st.engine, &ospec);
  const auto io0 = Clock::now();
  write_output_media(out, job.out, encode, ospec.fps > 0.f ? double(ospec.fps) : double(k_default_video_fps));
  double dit_ms = 0.0;
  for (int i = 0; i < out.steps; ++i) dit_ms += out.step_ms[i];
  return RenderResult{job.out, since_ms(t0), dit_ms, out.encode_ms, out.pack_ms, out.restore_ms, out.sample_ms,
                      out.decode_ms, since_ms(io0), out.is_cache_hit != 0, out.frame_count, out.width, out.height,
                      out.audio_samples, out.audio_rate};
}

}

serve_detail::ServerCore::ServerCore(RenderBackend b, std::string h, int p, int workers)
    : backend(std::move(b)), bind_host(std::move(h)), max_workers(std::max(2, workers)),
      default_model(backend.default_model) {
  if (has_header_crlf(backend.cors_origin))
    throw BadRequest("cors_origin must not contain CR or LF characters", "cors_origin");
  ready.store(backend.initially_ready, std::memory_order_release);
  if (backend.work_dir.empty()) {
    work_dir = fs::temp_directory_path() / ("tela_serve_" + std::to_string(os::process_id()) + "_" + std::to_string(random_seed()));
    owns_work_dir = true;
  } else work_dir = backend.work_dir;
  fs::create_directories(work_dir);

  // Pre-warm libstdc++ classic locale ctype cache on main thread to avoid TSan race in httplib workers.
  (void)std::use_facet<std::ctype<char>>(std::locale::classic()).narrow('A', 0);

  http.new_task_queue = [w = max_workers] { return new httplib::ThreadPool(static_cast<std::size_t>(w)); };
  http.set_payload_max_length(std::max<std::size_t>(1, backend.max_body_mb) << 20);
  http.set_read_timeout(30, 0);
  http.set_write_timeout(300, 0);
  http.set_keep_alive_timeout(15);
  http.set_keep_alive_max_count(100);
  register_routes();

  if (p == 0) {
    bound_port = http.bind_to_any_port(bind_host);
    if (bound_port <= 0) throw std::runtime_error("serve: failed to bind " + bind_host + ":0");
  } else {
    if (!http.bind_to_port(bind_host, p)) throw std::runtime_error("serve: failed to bind " + bind_host + ":" + std::to_string(p));
    bound_port = p;
  }
  worker = std::thread([this] { run_video_worker(); });
}

serve_detail::ServerCore::~ServerCore() noexcept { stop(); }

void serve_detail::ServerCore::start_bg() {
  std::lock_guard<std::mutex> lk(stop_mu);
  if (stopped || listen_thread.joinable()) return;
  listen_thread = std::thread([this] { http.listen_after_bind(); });
  http.wait_until_ready();
}

void serve_detail::ServerCore::stop() noexcept {
  std::unique_lock<std::mutex> lk(stop_mu);
  if (stopped) return;
  stopped = true;
  stop_cv.notify_all();
  draining.store(true, std::memory_order_release);
  if (backend.cancel) { try { backend.cancel(); } catch (...) {} }
  http.stop();
  if (listen_thread.joinable() && listen_thread.get_id() != std::this_thread::get_id()) listen_thread.join();
  stop_worker();
  if (owns_work_dir) { std::error_code ec; fs::remove_all(work_dir, ec); }
}

HttpServer::HttpServer(RenderBackend backend, std::string host, int port, int max_workers)
    : impl_(std::make_unique<Impl>(std::move(backend), std::move(host), port, max_workers)) {}
HttpServer::~HttpServer() noexcept = default;
int HttpServer::port() const noexcept { return impl_->bound_port; }
const std::string& HttpServer::host() const noexcept { return impl_->bind_host; }
void HttpServer::start() { impl_->start_bg(); }
void HttpServer::stop() noexcept { impl_->stop(); }
void HttpServer::set_ready(bool r) noexcept { impl_->ready.store(r, std::memory_order_release); }
void HttpServer::set_default_model(std::string model) { impl_->set_default_model(std::move(model)); }
void HttpServer::set_draining(bool d) noexcept { impl_->draining.store(d, std::memory_order_release); }
bool HttpServer::is_ready() const noexcept {
  return impl_->ready.load(std::memory_order_acquire) && !impl_->draining.load(std::memory_order_acquire);
}
std::uint64_t HttpServer::renders() const noexcept { return impl_->renders.load(std::memory_order_relaxed); }

void HttpServer::run(const std::atomic<bool>* external_stop) {
  start();
  if (!external_stop) {
    std::unique_lock<std::mutex> lk(impl_->stop_mu);
    impl_->stop_cv.wait(lk, [&] { return impl_->stopped; });
    return;
  }
  while (!external_stop->load(std::memory_order_acquire)) {
    std::unique_lock<std::mutex> lk(impl_->stop_mu);
    if (impl_->stop_cv.wait_for(lk, std::chrono::milliseconds(25), [&] { return impl_->stopped; })) return;
    if (!impl_->http.is_running()) break;
  }
  stop();
}

int serve(const ServeConfig& cfg) {
  g_stop.store(false, std::memory_order_release);
  std::signal(SIGINT, handle_signal);
  std::signal(SIGTERM, handle_signal);
  const auto start_tp = Clock::now();

  ServerState st;
  st.device = cfg.device, st.video_encode = cfg.video_encode;
  partition_startup_options(cfg.engine_options, st.policy);
  const std::string explicit_models = find_option_value(st.policy.global_options, "models");
  st.model_roots = parse::model_search_roots(explicit_models);

  cudaDeviceProp props{};
  const std::string gpu_name =
      (cudaGetDeviceProperties(&props, cfg.device) == cudaSuccess) ? parse::clean_gpu_name(props.name) : "CUDA GPU";
  std::mutex meta_mu;
  std::string active_model = "tela";
  engine::ModelSpec startup_spec{};
  std::exception_ptr load_error;

  RenderBackend backend;
  backend.gpu_name = gpu_name, backend.default_model = active_model;
  backend.models_dir = parse::resolve_models_dir(explicit_models), backend.model_roots = st.model_roots;
  backend.work_dir = cfg.work_dir, backend.api_key = cfg.api_key, backend.cors_origin = cfg.cors_origin;
  backend.log_format = cfg.log_format, backend.job_ttl_s = cfg.job_ttl_s, backend.max_work_mb = cfg.max_work_mb;
  backend.max_body_mb = cfg.max_body_mb, backend.max_video_jobs = cfg.max_video_jobs;
  backend.max_image_artifacts = cfg.max_image_artifacts, backend.allow_local_paths = cfg.allow_local_paths;
  backend.allow_legacy_render = cfg.allow_legacy_render, backend.initially_ready = false;
  backend.preload_codecs = serves_preloaded_codecs(st.policy.global_options);
  backend.resolve_spec = [&](std::string_view model) -> std::optional<engine::ModelSpec> {
    std::string def_m; engine::ModelSpec def_s{};
    { std::lock_guard<std::mutex> lk(meta_mu); def_m = active_model; def_s = startup_spec; }
    const std::string low = ascii_lower(model);
    return (model.empty() || low == "default" || low == "tela" || model == def_m) ? std::optional<engine::ModelSpec>(def_s)
                                                                                  : probe_model_in_roots(model, st.model_roots);
  };
  backend.vram_mb = [&] { return query_vram_mb(st.device); };
  backend.free_vram = [&] {
    std::lock_guard<std::mutex> lock(st.render_mu);
    if (!st.engine) throw std::runtime_error("engine is not loaded");
    if (h3_free_vram(st.engine)) throw std::runtime_error(h3_error(st.engine));
    return query_vram_mb(st.device);
  };
  backend.cancel = [&] { if (h3_engine* eng = st.cancel_engine.load(std::memory_order_acquire)) h3_cancel(eng); };
  backend.status = [&] { return st.live.get(); };
  backend.render = [&](const RenderSpec& job, const ProgressFn& on_progress) { return execute_render(st, job, on_progress); };

  HttpServer server(std::move(backend), cfg.host, cfg.port);
  server.start();
  std::fprintf(stderr, "tela serve: listening on %s:%d gpu=%s (loading weights...)\n", server.host().c_str(), server.port(), gpu_name.c_str());
  std::fflush(stderr);

  std::thread loader([&] {
    try {
      std::vector<std::string> open_options{"preload-codecs=on"};
      open_options.insert(open_options.end(), cfg.engine_options.begin(), cfg.engine_options.end());
      std::vector<const char*> ptrs;
      for (const std::string& o : open_options) ptrs.push_back(o.c_str());
      h3_engine* eng = h3_open(ptrs.data(), int(ptrs.size()));
      if (!eng) throw std::runtime_error(h3_error(nullptr));
      h3_output_spec init_spec{};
      h3_get_output_spec(eng, &init_spec);
      {
        std::lock_guard<std::mutex> rlk(st.render_mu);
        st.engine = eng;
        st.cancel_engine.store(eng, std::memory_order_release);
        st.policy.startup_family = init_spec.family ? init_spec.family : "";
        st.policy.startup_checkpoint = engine::resolved_checkpoint(st.engine).string();
        st.last_options = build_effective_options(st.policy, st.policy.startup_checkpoint, st.policy.startup_family, {});
      }
      const std::string loaded_name = !st.policy.startup_checkpoint.empty() ? fs::path(st.policy.startup_checkpoint).filename().string()
                                                                           : engine::render_meta(eng).model;
      engine::ModelSpec sp{};
      if (!st.policy.startup_checkpoint.empty()) { if (auto p = probe_cached(st.policy.startup_checkpoint)) sp = p->spec; }
      else sp = {init_spec.family ? init_spec.family : "", 0, 16, init_spec.latent_c, init_spec.fps, init_spec.fps > 0.f, false};
      { std::lock_guard<std::mutex> lk(meta_mu); active_model = loaded_name; startup_spec = sp; }
      if (!loaded_name.empty()) server.set_default_model(loaded_name);
      server.set_ready(true);
      std::fprintf(stderr, "tela serve: ready model=%s ready_s=%.2f\n", loaded_name.c_str(), since_ms(start_tp) / 1000.0);
      std::fflush(stderr);
    } catch (...) {
      load_error = std::current_exception();
      g_stop.store(true, std::memory_order_release);
    }
  });

  server.run(&g_stop);
  if (loader.joinable()) loader.join();
  { std::lock_guard<std::mutex> rlk(st.render_mu); st.cancel_engine.store(nullptr, std::memory_order_release); if (st.engine) { h3_close(st.engine); st.engine = nullptr; } }
  if (load_error) std::rethrow_exception(load_error);
  std::fprintf(stderr, "tela serve: shutdown complete (renders=%llu)\n", static_cast<unsigned long long>(server.renders()));
  std::fflush(stderr);
  return 0;
}

namespace http {

int run(const std::vector<std::string>& args) {
  ServeConfig cfg;
  cfg.api_key = os::env_var("TELA_API_KEY");
  cfg.cors_origin = os::env_var("TELA_CORS_ORIGIN");
  if (const std::string wd = os::env_var("TELA_WORK_DIR"); !wd.empty()) cfg.work_dir = wd;
  if (const std::string ls = os::env_var("TELA_LISTEN"); !ls.empty()) std::tie(cfg.host, cfg.port) = parse_listen_addr(ls);

  bool has_crf = false;
  for (FlagCursor cur{args, 0, false}; !cur.done();) {
    auto [key, eq] = cur.next();
    if (key == "port") {
      cfg.port = parse_flag_int<int>(key, cur.need(key, eq));
      if (cfg.port <= 0 || cfg.port > 65535) usage("--port must be in 1..65535");
    } else if (key == "listen") std::tie(cfg.host, cfg.port) = parse_listen_addr(cur.need(key, eq));
    else if (key == "device") { const std::string v = cur.need(key, eq); cfg.device = parse_flag_int<int>(key, v); cfg.engine_options.push_back("device=" + v); }
    else if (key == "api-key") cfg.api_key = cur.need(key, eq);
    else if (key == "cors-origin") { cfg.cors_origin = cur.need(key, eq); if (has_header_crlf(cfg.cors_origin)) usage("--cors-origin must not contain CR or LF"); }
    else if (key == "work-dir") cfg.work_dir = cur.need(key, eq);
    else if (key == "job-ttl-s") { cfg.job_ttl_s = parse_flag_int<int>(key, cur.need(key, eq)); if (cfg.job_ttl_s < 0) usage("--job-ttl-s must be 0 or more"); }
    else if (key == "max-work-mb") cfg.max_work_mb = parse_flag_int<std::size_t>(key, cur.need(key, eq));
    else if (key == "max-body-mb") { cfg.max_body_mb = parse_flag_int<std::size_t>(key, cur.need(key, eq)); if (cfg.max_body_mb == 0) usage("--max-body-mb must be positive"); }
    else if (key == "max-queue") { cfg.max_video_jobs = parse_flag_int<std::size_t>(key, cur.need(key, eq)); if (cfg.max_video_jobs == 0) usage("--max-queue must be positive"); }
    else if (key == "log-format") { cfg.log_format = ascii_lower(cur.need(key, eq)); if (cfg.log_format != "text" && cfg.log_format != "json") usage("--log-format must be text or json"); }
    else if (key == "allow-local-paths") cfg.allow_local_paths = eq ? parse::toggle(key, *eq) : true;
    else if (key == "allow-legacy-render") cfg.allow_legacy_render = eq ? parse::toggle(key, *eq) : true;
    else if (!parse_video_encode_flag(key, eq, cur, cfg.video_encode, has_crf)) push_engine_opt(cfg.engine_options, key, cur.opt(eq));
  }
  resolve_video_encode(cfg.video_encode, has_crf);
  return serve(cfg);
}

}

}
