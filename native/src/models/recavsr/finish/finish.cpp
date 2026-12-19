#include "models/recavsr/finish/finish.h"

#include "models/recavsr/finish/compat.h"
#include "core/cuda_raii.h"
#include "models/recavsr/finish/nvenc.h"
#include "models/recavsr/finish/vfx.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <exception>
#include <fstream>
#include <iterator>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace recavsr::finish {

namespace prof {
using clk = std::chrono::steady_clock;
const bool on = !os::env_var("TELA_RTX_PROFILE").empty();
std::atomic<long long> ingest_ns{0}, fg_ns{0}, hdr_ns{0}, p010_ns{0}, acquire_ns{0}, nvenc_ns{0}, flush_ns{0};
inline long long now() { return std::chrono::duration_cast<std::chrono::nanoseconds>(clk::now().time_since_epoch()).count(); }
struct Stage {
  std::atomic<long long>& sink;
  long long t0;
  explicit Stage(std::atomic<long long>& s) : sink(s), t0(on ? now() : 0) {}
  ~Stage() { if (on) sink += now() - t0; }
};
inline void settle() { if (on) cudaDeviceSynchronize(); }  // perf-lint-ok: profiling mode only
}  // namespace prof


namespace {

namespace fs = std::filesystem;

constexpr int k_slot_margin = 4;
constexpr int k_staged_frames = 6;
constexpr int k_frame_multiplier = 2;
constexpr unsigned k_fg_mode_medium = 1;

class DeviceMem {
 public:
  explicit DeviceMem(std::size_t bytes) { CUDA_CHECK(cudaMalloc(&ptr_, bytes)); }  // perf-lint-ok: allocated once at open
  ~DeviceMem() noexcept { cudaFree(ptr_); }  // perf-lint-ok: freed once at close
  DeviceMem(DeviceMem&& o) noexcept : ptr_(std::exchange(o.ptr_, nullptr)) {}
  DeviceMem(const DeviceMem&) = delete;
  DeviceMem& operator=(const DeviceMem&) = delete;
  DeviceMem& operator=(DeviceMem&&) = delete;
  void* get() const noexcept { return ptr_; }

 private:
  void* ptr_ = nullptr;
};

struct Slot {
  DeviceMem mem;
  gpu::Event ready;
};

struct Job {
  int slot = -1;
  int segment = 0;
  bool end = false;
};

std::size_t default_pitch(PixelLayout layout, int width) {
  switch (layout) {
    case PixelLayout::rgb_u8_packed: return std::size_t(width) * 3;
    case PixelLayout::rgb_f32_planar: return std::size_t(width) * 4;
    case PixelLayout::rgb_bf16_planar: return std::size_t(width) * 2;
    case PixelLayout::rgb_bf16_nhwc_signed: return std::size_t(width) * 6;
  }
  return 0;
}

gpu::Stream make_stream(int device) {
  CUDA_CHECK(cudaSetDevice(device));
  CUDA_CHECK(cudaFree(nullptr));  // perf-lint-ok: forces context creation once at open
  return gpu::Stream(true);
}

std::string segment_name(int index) {
  char name[32];
  std::snprintf(name, sizeof name, "seg_%05d.hevc", index);
  return name;
}

}  // namespace

struct Finish::State {
  struct Lane {
    std::vector<Slot> slots;
    std::vector<int> free_slots;
    std::deque<Job> jobs;
    std::mutex mutex;
    std::condition_variable cv;
    bool stopping = false;
    std::thread thread;
  };

  FinishConfig cfg;
  std::size_t rgba_pitch;
  std::size_t frame_pitch;
  gpu::Stream stream;
  gpu::Stream fin_stream;
  gpu::Event ingest_done;
  DeviceMem rgba_a, rgba_b, mid, hdr_in, hdr_out;
  vfx::Image img_a, img_b, img_mid, img_hdr_in, img_hdr_out;
  std::optional<vfx::Effect> framegen, truehdr;
  std::vector<std::unique_ptr<Lane>> lanes;
  struct Staged {
    DeviceMem mem;
    gpu::Event ready, done;
  };
  std::vector<Staged> staged;
  std::vector<int> free_staged;
  std::deque<int> staged_queue;
  std::mutex staged_mutex;
  std::condition_variable staged_cv;
  std::thread fin_thread;
  std::mutex error_mutex;
  std::exception_ptr error;
  std::atomic<bool> failed{false};
  int frames_in = 0;
  int frames_out = 0;
  bool have_prev = false;
  bool closed = false;

  explicit State(const FinishConfig& c);
  ~State();

  void fail(std::exception_ptr e);
  void run_lane(Lane& lane);
  int acquire(Lane& lane);
  void release(Lane& lane, const std::vector<std::uint64_t>& tags);
  void emit(const void* rgba_ptr);
  void run_finisher();
  void finish_one(const void* rgba_ptr);
  void dispatch(const void* rgba_ptr);
  void stop_finisher();
  void generate_between(vfx::Image& prev, vfx::Image& cur);
  void push_job(Lane& lane, Job job);
  void join_lanes();
  void mux(const fs::path& mp4, const fs::path& audio_from);
};

Finish::State::State(const FinishConfig& c)
    : cfg(c),
      rgba_pitch(std::size_t(c.out_width) * 4),
      frame_pitch(std::size_t(c.out_width) * (c.hdr ? 2 : 1)),
      stream(make_stream(c.device)),
      fin_stream(make_stream(c.device)),
      ingest_done(cudaEventDisableTiming),
      rgba_a(rgba_pitch * c.out_height),
      rgba_b(rgba_pitch * c.out_height),
      mid(rgba_pitch * c.out_height),
      hdr_in(rgba_pitch * c.out_height),
      hdr_out(rgba_pitch * c.out_height),
      img_a(vfx::runtime(c.vfx_dir), rgba_a.get(), c.out_width, c.out_height, rgba_pitch, vfx::Encoding::rgba_u8),
      img_b(vfx::runtime(c.vfx_dir), rgba_b.get(), c.out_width, c.out_height, rgba_pitch, vfx::Encoding::rgba_u8),
      img_mid(vfx::runtime(c.vfx_dir), mid.get(), c.out_width, c.out_height, rgba_pitch, vfx::Encoding::rgba_u8),
      img_hdr_in(vfx::runtime(c.vfx_dir), hdr_in.get(), c.out_width, c.out_height, rgba_pitch, vfx::Encoding::rgba_u8),
      img_hdr_out(vfx::runtime(c.vfx_dir), hdr_out.get(), c.out_width, c.out_height, rgba_pitch, vfx::Encoding::rgb10a2) {
  TELA_CHECK(c.fps_multiplier == 1 || c.fps_multiplier == 2, "rtx finish: fps_multiplier must be 1 or 2");
  TELA_CHECK(c.fps_multiplier == 2 || c.hdr, "rtx finish: nothing to do with fps_multiplier 1 and hdr off");
  TELA_CHECK(c.out_width % 2 == 0 && c.out_height % 2 == 0, "rtx finish: output size must be even");
  TELA_CHECK(c.encode_lanes >= 1 && c.segment_frames >= 1, "rtx finish: encode_lanes and segment_frames must be positive");
  TELA_CHECK(!c.workdir.empty(), "rtx finish: workdir is required");
  fs::create_directories(c.workdir);

  if (c.fps_multiplier == 2) {
    framegen.emplace(vfx::runtime(c.vfx_dir), "VideoFrameGeneration");
    framegen->set_stream(stream);
    framegen->set_u32("InputWidth", unsigned(c.out_width));
    framegen->set_u32("InputHeight", unsigned(c.out_height));
    framegen->set_u32("Mode", k_fg_mode_medium);
    framegen->set_u32("AutomaticShotChangeDetectionEnabled", 1);
    framegen->bind("SrcImage0", img_a);
    framegen->bind("SrcImage1", img_b);
    framegen->load();
    framegen->bind("DstImage0", img_mid);
    framegen->set_u32("FrameMultiplier", k_frame_multiplier);
    framegen->set_u32("FrameIndex", 1);
  }
  if (c.hdr) {
    truehdr.emplace(vfx::runtime(c.vfx_dir), "TrueHDR");
    truehdr->set_stream(fin_stream);
    truehdr->set_u32("Contrast", 100);
    truehdr->set_u32("Saturation", 100);
    truehdr->set_u32("MiddleGray", 50);
    truehdr->set_u32("Luminance", unsigned(c.nits));
    truehdr->set_u32("DebandingOff", 0);
    truehdr->bind("SrcImage0", img_hdr_in);
    truehdr->bind("DstImage0", img_hdr_out);
    truehdr->load();
  }

  const nvenc::Params probe{.lookahead = c.lookahead_frames};
  const int slots = nvenc::in_flight_frames(probe) + k_slot_margin + c.segment_frames;
  const std::size_t slot_bytes = frame_pitch * std::size_t(c.out_height) * 3 / 2;
  for (int i = 0; i < c.encode_lanes; ++i) {
    auto lane = std::make_unique<Lane>();
    for (int s = 0; s < slots; ++s) {
      lane->slots.push_back(Slot{DeviceMem(slot_bytes), gpu::Event(cudaEventDisableTiming)});
      lane->free_slots.push_back(s);
    }
    lanes.push_back(std::move(lane));
  }
  for (int i = 0; i < k_staged_frames; ++i) {
    staged.push_back(Staged{DeviceMem(rgba_pitch * c.out_height), gpu::Event(cudaEventDisableTiming), gpu::Event(cudaEventDisableTiming)});
    free_staged.push_back(i);
  }
  for (auto& lane : lanes) lane->thread = std::thread([this, l = lane.get()] { run_lane(*l); });
  fin_thread = std::thread([this] { run_finisher(); });
}

Finish::State::~State() {
  failed = true;
  stop_finisher();
  for (auto& lane : lanes) {
    std::lock_guard lock(lane->mutex);
    lane->stopping = true;
    lane->cv.notify_all();
  }
  failed = true;
  for (auto& lane : lanes)
    if (lane->thread.joinable()) lane->thread.join();
  cudaStreamSynchronize(stream);  // perf-lint-ok: teardown drain
}

void Finish::State::fail(std::exception_ptr e) {
  {
    std::lock_guard lock(error_mutex);
    if (!error) error = e;
  }
  failed = true;
  for (auto& lane : lanes) {
    std::lock_guard lock(lane->mutex);
    lane->cv.notify_all();
  }
  std::lock_guard lock(staged_mutex);
  staged_cv.notify_all();
}

int Finish::State::acquire(Lane& lane) {
  std::unique_lock lock(lane.mutex);
  lane.cv.wait(lock, [&] { return !lane.free_slots.empty() || failed.load(); });
  if (failed) {
    std::lock_guard guard(error_mutex);
    std::rethrow_exception(error ? error : std::make_exception_ptr(std::runtime_error("rtx finish: aborted")));
  }
  const int slot = lane.free_slots.back();
  lane.free_slots.pop_back();
  return slot;
}

void Finish::State::release(Lane& lane, const std::vector<std::uint64_t>& tags) {
  if (tags.empty()) return;
  std::lock_guard lock(lane.mutex);
  for (std::uint64_t t : tags) lane.free_slots.push_back(int(t));
  lane.cv.notify_all();
}

void Finish::State::push_job(Lane& lane, Job job) {
  std::lock_guard lock(lane.mutex);
  lane.jobs.push_back(job);
  lane.cv.notify_all();
}

void Finish::State::run_lane(Lane& lane) {
  std::FILE* file = nullptr;
  std::unique_ptr<nvenc::Encoder> encoder;
  try {
    CUDA_CHECK(cudaSetDevice(cfg.device));
    CUDA_CHECK(cudaFree(nullptr));  // perf-lint-ok: forces context creation once per lane thread
    const nvenc::Params params{.width = cfg.out_width,
                               .height = cfg.out_height,
                               .fps = cfg.source_fps * cfg.fps_multiplier,
                               .bitrate_bps = cfg.bitrate_bps,
                               .max_bitrate_bps = cfg.max_bitrate_bps,
                               .gop = cfg.gop_frames,
                               .lookahead = cfg.lookahead_frames,
                               .hdr10 = cfg.hdr};
    int current = -1;
    const auto close_segment = [&] {
      if (!encoder) return;
      prof::Stage st(prof::flush_ns);
      encoder->flush();
      release(lane, encoder->take_released());
      encoder.reset();
      std::fclose(file);
      file = nullptr;
    };
    for (;;) {
      Job job;
      {
        std::unique_lock lock(lane.mutex);
        lane.cv.wait(lock, [&] { return !lane.jobs.empty() || lane.stopping || failed.load(); });
        if (failed || lane.jobs.empty()) break;
        job = lane.jobs.front();
        lane.jobs.pop_front();
      }
      if (job.end) {
        close_segment();
        continue;
      }
      if (job.segment != current) {
        close_segment();
        const fs::path path = cfg.workdir / segment_name(job.segment);
        file = os::open_file_write(path);
        TELA_CHECK(file, "rtx finish: cannot create " + utf8_from_path(path));
        encoder = std::make_unique<nvenc::Encoder>(params, file);
        current = job.segment;
      }
      Slot& slot = lane.slots[std::size_t(job.slot)];
      slot.ready.sync();  // perf-lint-ok: encode thread waits for its own frame, not the producer
      {
        prof::Stage st(prof::nvenc_ns);
        encoder->submit(slot.mem.get(), frame_pitch, std::uint64_t(job.slot));
        release(lane, encoder->take_released());
      }
    }
    close_segment();
  } catch (...) {
    if (file) std::fclose(file);
    fail(std::current_exception());
  }
}

void Finish::State::emit(const void* rgba_ptr) {
  int b;
  {
    std::unique_lock lock(staged_mutex);
    staged_cv.wait(lock, [&] { return !free_staged.empty() || failed.load(); });
    if (failed) {
      std::lock_guard guard(error_mutex);
      std::rethrow_exception(error ? error : std::make_exception_ptr(std::runtime_error("rtx finish: aborted")));
    }
    b = free_staged.back();
    free_staged.pop_back();
  }
  Staged& st = staged[std::size_t(b)];
  st.done.wait_on(stream);
  CUDA_CHECK(cudaMemcpyAsync(st.mem.get(), rgba_ptr, rgba_pitch * std::size_t(cfg.out_height), cudaMemcpyDeviceToDevice, stream));
  st.ready.record(stream);
  std::lock_guard lock(staged_mutex);
  staged_queue.push_back(b);
  staged_cv.notify_all();
}

void Finish::State::stop_finisher() {
  {
    std::lock_guard lock(staged_mutex);
    staged_queue.push_back(-1);
    staged_cv.notify_all();
  }
  if (fin_thread.joinable()) fin_thread.join();
}

void Finish::State::run_finisher() {
  try {
    CUDA_CHECK(cudaSetDevice(cfg.device));
    CUDA_CHECK(cudaFree(nullptr));  // perf-lint-ok: forces context creation once on the finisher thread
    bool primed = false;
    for (;;) {
      int b;
      {
        std::unique_lock lock(staged_mutex);
        staged_cv.wait(lock, [&] { return !staged_queue.empty() || failed.load(); });
        if (failed) return;
        b = staged_queue.front();
        staged_queue.pop_front();
      }
      if (b < 0) {
        if (truehdr && cfg.hdr_single_run && primed) {
          truehdr->run();
          dispatch(nullptr);
        }
        return;
      }
      Staged& st = staged[std::size_t(b)];
      st.ready.wait_on(fin_stream);
      if (truehdr) {
        CUDA_CHECK(cudaMemcpyAsync(hdr_in.get(), st.mem.get(), rgba_pitch * std::size_t(cfg.out_height), cudaMemcpyDeviceToDevice, fin_stream));
        truehdr->sync_stream();
        {
          prof::Stage st_h(prof::hdr_ns);
          truehdr->run();
          if (!cfg.hdr_single_run) truehdr->run();
        }
        if (!cfg.hdr_single_run || primed) dispatch(nullptr);
        primed = true;
      } else {
        dispatch(st.mem.get());
      }
      st.done.record(fin_stream);
      std::lock_guard lock(staged_mutex);
      free_staged.push_back(b);
      staged_cv.notify_all();
    }
  } catch (...) {
    fail(std::current_exception());
  }
}

void Finish::State::dispatch(const void* rgba_ptr) {
  const int segment = frames_out / cfg.segment_frames;
  Lane& lane = *lanes[std::size_t(segment) % lanes.size()];
  int slot;
  {
    prof::Stage st(prof::acquire_ns);
    slot = acquire(lane);
  }
  prof::Stage st_p010(prof::p010_ns);
  void* frame = lane.slots[std::size_t(slot)].mem.get();
  if (truehdr) {
    launch_pq_to_p010(static_cast<const std::uint32_t*>(hdr_out.get()), rgba_pitch, static_cast<std::uint16_t*>(frame), frame_pitch, cfg.out_width,
                      cfg.out_height, fin_stream);
  } else {
    launch_rgba8_to_nv12(static_cast<const std::uint8_t*>(rgba_ptr), rgba_pitch, static_cast<std::uint8_t*>(frame), frame_pitch, cfg.out_width,
                         cfg.out_height, fin_stream);
  }
  lane.slots[std::size_t(slot)].ready.record(fin_stream);
  prof::settle();
  push_job(lane, Job{.slot = slot, .segment = segment});
  ++frames_out;
  if (frames_out % cfg.segment_frames == 0) push_job(lane, Job{.segment = segment, .end = true});
}

void Finish::State::generate_between(vfx::Image& prev, vfx::Image& cur) {
  framegen->bind("SrcImage0", prev);
  framegen->bind("SrcImage1", cur);
  framegen->set_u32("ShotChange", 0);
  {
    prof::Stage st(prof::fg_ns);
    framegen->run();
    prof::settle();
  }
  emit(mid.get());
}

Finish::Finish(const FinishConfig& config) : state_(std::make_unique<State>(config)) {}

Finish::~Finish() = default;

void Finish::push(const FrameView& f) {
  State& s = *state_;
  TELA_CHECK(!s.closed, "rtx finish: push after close");
  TELA_CHECK(f.device && f.width >= s.cfg.out_width && f.height >= s.cfg.out_height, "rtx finish: frame smaller than the output size");
  if (s.failed) std::rethrow_exception(s.error);
  if (f.stream) {
    gpu::Event after_caller(cudaEventDisableTiming);
    after_caller.record(f.stream);
    after_caller.wait_on(s.stream);
  }
  const long long t_ing = prof::on ? prof::now() : 0;
  const bool into_a = s.frames_in % 2 == 0;
  const bool centred = s.cfg.crop_align == CropAlign::center;
  const CropOrigin crop{centred ? (f.width - s.cfg.out_width) / 2 : 0, centred ? (f.height - s.cfg.out_height) / 2 : 0};
  const std::size_t pitch = f.pitch_bytes ? f.pitch_bytes : default_pitch(f.layout, f.width);
  launch_to_rgba8(f.device, f.layout, f.height, pitch, crop, static_cast<std::uint8_t*>((into_a ? s.rgba_a : s.rgba_b).get()), s.cfg.out_width,
                  s.cfg.out_height, s.rgba_pitch, s.stream);
  s.ingest_done.record(s.stream);
  s.ingest_done.sync();  // perf-lint-ok: caller may reuse its buffer once push returns
  if (prof::on) prof::ingest_ns += prof::now() - t_ing;

  vfx::Image& cur = into_a ? s.img_a : s.img_b;
  vfx::Image& prev = into_a ? s.img_b : s.img_a;
  if (s.have_prev && s.framegen) s.generate_between(prev, cur);
  s.emit(into_a ? s.rgba_a.get() : s.rgba_b.get());
  s.have_prev = true;
  ++s.frames_in;
}

void Finish::State::join_lanes() {
  if (frames_out % cfg.segment_frames != 0) {
    const int segment = frames_out / cfg.segment_frames;
    push_job(*lanes[std::size_t(segment) % lanes.size()], Job{.segment = segment, .end = true});
  }
  for (auto& lane : lanes) {
    std::lock_guard lock(lane->mutex);
    lane->stopping = true;
    lane->cv.notify_all();
  }
  for (auto& lane : lanes) lane->thread.join();
  if (failed) {
    std::lock_guard guard(error_mutex);
    std::rethrow_exception(error);
  }
}

void Finish::State::mux(const fs::path& mp4, const fs::path& audio_from) {
  const int segments = (frames_out + cfg.segment_frames - 1) / cfg.segment_frames;
  const fs::path stream_path = cfg.workdir / "video.hevc";
  {
    std::ofstream out(stream_path, std::ios::binary);
    TELA_CHECK(bool(out), "rtx finish: cannot create " + utf8_from_path(stream_path));
    for (int i = 0; i < segments; ++i) {
      std::ifstream in(cfg.workdir / segment_name(i), std::ios::binary);
      const std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
      const std::vector<std::uint8_t> tagged = cfg.hdr ? with_hdr10_sei(bytes, cfg.light) : bytes;
      out.write(reinterpret_cast<const char*>(tagged.data()), std::streamsize(tagged.size()));
    }
  }
  const std::string ffmpeg = !cfg.ffmpeg.empty() ? utf8_from_path(cfg.ffmpeg) : (os::env_var("TELA_FFMPEG").empty() ? "ffmpeg" : os::env_var("TELA_FFMPEG"));
  std::vector<std::string> args = {ffmpeg, "-nostdin", "-y", "-v", "error", "-framerate", std::to_string(cfg.source_fps * cfg.fps_multiplier), "-f", "hevc", "-i",
                                   utf8_from_path(stream_path)};
  if (!audio_from.empty()) {
    args.insert(args.end(), {"-t", std::to_string(double(frames_in) / cfg.source_fps), "-i", utf8_from_path(audio_from)});
  }
  args.insert(args.end(), {"-map", "0:v"});
  if (!audio_from.empty()) args.insert(args.end(), {"-map", "1:a?"});
  const char* bsf = cfg.hdr ? "hevc_metadata=colour_primaries=9:transfer_characteristics=16:matrix_coefficients=9:video_full_range_flag=0"
                            : "hevc_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1:video_full_range_flag=0";
  const std::vector<std::string> tags = cfg.hdr ? std::vector<std::string>{"bt2020", "smpte2084", "bt2020nc"} : std::vector<std::string>{"bt709", "bt709", "bt709"};
  args.insert(args.end(), {"-c", "copy", "-bsf:v", bsf, "-tag:v", "hvc1", "-color_primaries", tags[0], "-color_trc", tags[1], "-colorspace", tags[2], "-color_range", "tv",
                           "-movflags", "+faststart", utf8_from_path(mp4)});
  const int rc = os::run_subprocess_stdin(args, nullptr, 0);
  TELA_CHECK(rc == 0, "rtx finish: ffmpeg mux failed with status " + std::to_string(rc));
}

FinishStats Finish::close(const fs::path& mp4, const fs::path& audio_from) {
  State& s = *state_;
  TELA_CHECK(!s.closed, "rtx finish: closed twice");
  TELA_CHECK(s.frames_in > 0, "rtx finish: no frames were pushed");
  if (s.cfg.hold_last_frame && s.framegen) s.emit(s.frames_in % 2 == 1 ? s.rgba_a.get() : s.rgba_b.get());
  s.closed = true;
  s.stop_finisher();
  if (s.failed) std::rethrow_exception(s.error);
  s.join_lanes();
  CUDA_CHECK(cudaStreamSynchronize(s.stream));  // perf-lint-ok: end of stream
  const auto t_mux = prof::now();
  s.mux(mp4, audio_from);
  if (prof::on)
    std::fprintf(stderr, "PROFILE ingest %.2f fg %.2f truehdr %.2f p010 %.2f acquire_wait %.2f nvenc_submit %.2f nvenc_flush %.2f mux %.2f (s, summed over %d in / %d out)\n",
                 prof::ingest_ns / 1e9, prof::fg_ns / 1e9, prof::hdr_ns / 1e9, prof::p010_ns / 1e9, prof::acquire_ns / 1e9, prof::nvenc_ns / 1e9, prof::flush_ns / 1e9,
                 (prof::now() - t_mux) / 1e9, s.frames_in, s.frames_out);
  return FinishStats{.frames_in = s.frames_in, .frames_out = s.frames_out};
}

}  // namespace recavsr::finish
