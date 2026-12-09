#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace h3::live {

enum class ErrorKind { invalid_input, oom, cuda_fatal, conflict, internal };

struct LiveError : std::runtime_error {
  ErrorKind kind = ErrorKind::internal;
  std::string code;
  bool retryable = false;

  LiveError(ErrorKind k, std::string c, const std::string& msg, bool retry)
      : std::runtime_error(msg), kind(k), code(std::move(c)), retryable(retry) {}
};

struct LiveConfig {
  std::filesystem::path models_dir;
  int device = 0;
  bool text_bf16 = false;
};

struct RefImage {
  int width = 0;
  int height = 0;
  std::vector<std::uint8_t> rgb;
};

struct InitSpec {
  int width = 512;
  int height = 384;
  bool hd_refiner = false;
  std::uint64_t seed = 42;
  std::string prompt;
  std::vector<RefImage> refs;
};

struct InitReply {
  int out_w = 0;
  int out_h = 0;
  int lr_w = 0;
  int lr_h = 0;
  int resident = 0;
  int layers = 0;
  int refs_count = 0;
  double prefill_ms = 0.0;
  bool hd_refiner = false;
  double vram_free_mb = 0.0;
  double vram_total_mb = 0.0;
};

struct ChunkReply {
  int seq = 0;
  int n_frames = 0;
  int out_w = 0;
  int out_h = 0;
  double enc_ms = 0.0;
  double dit_ms = 0.0;
  double refiner_ms = 0.0;
  double dec_ms = 0.0;
  double total_ms = 0.0;
  double fps = 0.0;
  bool cuda_graph = false;
  int resident = 0;
  int layers = 0;
  double vram_free_mb = 0.0;
  double vram_total_mb = 0.0;
  std::vector<std::vector<std::uint8_t>> jpegs;
};

struct HealthSnapshot {
  bool ready = false;
  bool cuda_healthy = true;
  bool session_active = false;
  int resident = 0;
  int layers = 0;
  double vram_free_mb = 0.0;
  double vram_total_mb = 0.0;
};

struct LogEntry {
  double ts = 0.0;
  std::string level;
  std::string msg;
};

int align16(int value, int lo = 128, int hi = 1024) noexcept;

RefImage load_and_fit_ref(const std::filesystem::path& path, int target_w, int target_h, bool preserve_aspect);

class LiveEngine {
 public:
  explicit LiveEngine(const LiveConfig& cfg);
  ~LiveEngine() noexcept;

  LiveEngine(const LiveEngine&) = delete;
  LiveEngine& operator=(const LiveEngine&) = delete;

  InitReply init_session(const InitSpec& spec);
  double update_prompt(const std::string& prompt);
  void stop_session();
  RefImage decode_jpeg_ref(const std::uint8_t* data, std::size_t bytes, int target_w, int target_h,
                           bool preserve_aspect);
  ChunkReply step_chunk_jpegs(int width, int height, const std::vector<std::pair<const std::uint8_t*, std::size_t>>& jpegs);

  HealthSnapshot health() const noexcept;
  void record_log(std::string level, std::string msg);
  std::vector<LogEntry> logs() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace h3::live
