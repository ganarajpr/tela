#define CPPHTTPLIB_WEBSOCKET_MAX_PAYLOAD_LENGTH (32 * 1024 * 1024)

#include "engine.h"

#include "core/base64.h"
#include "core/check.h"
#include "core/os.h"
#include "core/parse.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <locale>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace h3::live {
namespace {

namespace fs = std::filesystem;
using json = nlohmann::json;

constexpr std::size_t k_max_ws_text_bytes = std::size_t(16) << 20;
constexpr std::size_t k_max_ws_bin_bytes = std::size_t(24) << 20;
constexpr std::size_t k_chunk_hdr_bytes = 12;

struct ServerArgs {
  std::string host = "127.0.0.1";
  int port = 8765;
  fs::path models_dir;
  fs::path samples_dir;
  fs::path web_dir;
  int device = 0;
  bool text_bf16 = false;
};

struct SamplePaths {
  fs::path subject;
  fs::path bg;
  fs::path source;
};

struct ParsedChunk {
  int width = 0;
  int height = 0;
  std::vector<std::pair<const std::uint8_t*, std::size_t>> jpegs;
};

std::atomic<bool> g_stop{false};
static_assert(std::atomic<bool>::is_always_lock_free);

void on_signal(int) { g_stop.store(true, std::memory_order_release); }

double round1(double v) noexcept { return std::round(v * 10.0) / 10.0; }

std::string mime_for_ext(const fs::path& p) {
  const std::string ext = parse::ascii_lower(p.extension().string());
  if (ext == ".html") return "text/html; charset=utf-8";
  if (ext == ".png") return "image/png";
  if (ext == ".jpg" || ext == ".jpeg") return "image/jpeg";
  if (ext == ".webp") return "image/webp";
  if (ext == ".mp4") return "video/mp4";
  return "application/octet-stream";
}

const char* error_type_name(ErrorKind k) noexcept {
  switch (k) {
    case ErrorKind::invalid_input: return "invalid_request_error";
    case ErrorKind::oom: return "oom_error";
    case ErrorKind::cuda_fatal: return "cuda_fault";
    case ErrorKind::conflict: return "conflict_error";
    case ErrorKind::internal: return "server_error";
  }
  return "server_error";
}

json make_error_envelope(ErrorKind kind, std::string_view code, std::string_view msg, bool retryable) {
  return {
      {"type", "error"},
      {"error",
       {
           {"message", std::string(msg)},
           {"type", error_type_name(kind)},
           {"code", std::string(code)},
           {"retryable", retryable},
       }},
  };
}

int json_int(const json& obj, const char* key, int fallback) {
  if (!obj.contains(key)) return fallback;
  const json& v = obj[key];
  if (!v.is_number_integer()) {
    throw LiveError(ErrorKind::invalid_input, "invalid_param", std::string("field '") + key + "' must be an integer",
                    false);
  }
  const std::int64_t val = v.get<std::int64_t>();
  if (val < std::numeric_limits<int>::min() || val > std::numeric_limits<int>::max()) {
    throw LiveError(ErrorKind::invalid_input, "invalid_param", std::string("field '") + key + "' out of int range",
                    false);
  }
  return static_cast<int>(val);
}

bool json_bool(const json& obj, const char* key, bool fallback) {
  if (!obj.contains(key)) return fallback;
  if (!obj[key].is_boolean()) {
    throw LiveError(ErrorKind::invalid_input, "invalid_param", std::string("field '") + key + "' must be a boolean",
                    false);
  }
  return obj[key].get<bool>();
}

std::uint64_t json_u64(const json& obj, const char* key, std::uint64_t fallback) {
  if (!obj.contains(key)) return fallback;
  const json& v = obj[key];
  if (v.is_number_unsigned()) return v.get<std::uint64_t>();
  if (v.is_number_integer()) {
    const std::int64_t s = v.get<std::int64_t>();
    if (s >= 0) return static_cast<std::uint64_t>(s);
  }
  throw LiveError(ErrorKind::invalid_input, "invalid_param",
                  std::string("field '") + key + "' must be a non-negative integer", false);
}

std::string json_string(const json& obj, const char* key, std::string_view fallback) {
  if (!obj.contains(key)) return std::string(fallback);
  if (!obj[key].is_string()) {
    throw LiveError(ErrorKind::invalid_input, "invalid_param", std::string("field '") + key + "' must be a string",
                    false);
  }
  return obj[key].get<std::string>();
}

void send_json(httplib::Response& res, int status, const json& body) {
  res.status = status;
  res.set_header("Cache-Control", "no-store, max-age=0");
  res.set_header("X-Content-Type-Options", "nosniff");
  res.set_content(body.dump(), "application/json; charset=utf-8");
}

bool serve_file_static(httplib::Response& res, const fs::path& path) {
  std::error_code ec;
  if (path.empty() || !fs::is_regular_file(path, ec) || ec) return false;
  std::ifstream in(path, std::ios::binary);
  if (!in) return false;
  std::string data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  res.status = 200;
  res.set_header("Cache-Control", "no-store, max-age=0");
  res.set_header("X-Content-Type-Options", "nosniff");
  res.set_content(std::move(data), mime_for_ext(path));
  return true;
}

fs::path pick_first_file(std::initializer_list<fs::path> cands) {
  std::error_code ec;
  for (const fs::path& p : cands) {
    if (!p.empty() && fs::is_regular_file(p, ec) && !ec) return p;
  }
  return {};
}

SamplePaths resolve_samples(const fs::path& samples_dir) {
  SamplePaths sp{};
  if (samples_dir.empty()) return sp;
  sp.subject = pick_first_file({samples_dir / "cara-dressed-sheet.png", samples_dir / "editing_example_subject.webp"});
  sp.bg = pick_first_file({samples_dir / "room-1.jpg", samples_dir / "editing_example_background.png"});
  sp.source = pick_first_file({samples_dir / "editing_example_source.mp4"});
  return sp;
}

std::string format_prompt_template(std::string_view extra, bool with_bg, bool is_cara) {
  static constexpr std::string_view k_cara_desc =
      "A character reference sheet for <Subject1> (Cara), the young woman from <Image1>, keeping her exact "
      "face, hazel-brown eyes, natural brows, tiny mole on her left cheek, full natural lips, small gold "
      "hoop earrings, natural unretouched skin texture, long wavy dark brown hair, white ribbed lace-trim "
      "short-sleeve top, and light pink plaid mini skirt.";
  static constexpr std::string_view k_generic_desc =
      "The target person (<Subject1>) shown in <Image1>, faithfully preserving their exact face, identity, "
      "eyes, hair, natural unretouched skin texture, and clothing.";
  const std::string subj_desc(is_cara ? k_cara_desc : k_generic_desc);
  const std::string style_block =
      "# Visual Style\n"
      "Live-action, casual unedited front-facing webcam video lit by flat overcast daylight from a window off "
      "to the side. Deep front-camera focus keeping both the subject and room clearly visible, with matte, "
      "low-contrast phone/webcam exposure and natural skin texture. No golden-hour glow, no studio beauty "
      "lighting, no shallow bokeh, no airbrushed skin, and no fake freckles.\n\n";

  if (with_bg) {
    return "# Multimodal Input Description\n"
           "<Video1>: The reference source webcam video.\n"
           "<Image1>: " + subj_desc + "\n"
           "<Image2>: The target background environment (<Scene1>) shown in <Image2>.\n\n" +
           style_block +
           "# Retention Analysis\n"
           "<Image1>: attribute_transfer for <Subject1> face, identity, natural skin, and hair only; not static pose.\n"
           "<Image2>: attribute_transfer for the background environment only.\n"
           "<Subject1>: fully_preserved; completely replace the main person in <Video1> with <Subject1> while "
           "preserving exact head pose, body movement, facial expression, and timing.\n"
           "<Scene1>: fully_preserved; replace the original background in <Video1> with <Scene1> in deep focus.\n"
           "<Video1>: fully_preserved for motion, pose, camera framing, and timing only.\n\n"
           "# Shot Overview\n"
           "Casual unedited webcam video completely replacing the person in <Video1> with <Subject1> from <Image1> "
           "inside <Scene1> from <Image2>, flat overcast daylight, matte exposure, matching every movement." +
           std::string(extra);
  }
  return "# Multimodal Input Description\n"
         "<Video1>: The reference source webcam video.\n"
         "<Image1>: " + subj_desc + "\n\n" +
         style_block +
         "# Retention Analysis\n"
         "<Image1>: attribute_transfer for <Subject1> face, identity, natural skin, and hair only; not static pose.\n"
         "<Subject1>: fully_preserved; completely replace the main person in <Video1> with <Subject1> while "
         "preserving exact head pose, body movement, facial expression, and timing.\n"
         "<Video1>: fully_preserved for motion, pose, room background, camera framing, natural lighting, and timing; "
         "only the person's identity is replaced.\n\n"
         "# Shot Overview\n"
         "Casual unedited webcam video completely replacing the person in <Video1> with <Subject1> from <Image1>, "
         "preserving the original room in deep front-camera focus, flat overcast daylight, and every movement." +
         std::string(extra);
}

std::string build_prompt(std::string_view user_note, bool with_bg, bool custom_subject, const SamplePaths& samples) {
  static constexpr std::string_view k_cara_desc =
      "A character reference sheet for <Subject1> (Cara), the young woman from <Image1>, keeping her exact "
      "face, hazel-brown eyes, natural brows, tiny mole on her left cheek, full natural lips, small gold "
      "hoop earrings, natural unretouched skin texture, long wavy dark brown hair, white ribbed lace-trim "
      "short-sleeve top, and light pink plaid mini skirt.";
  static constexpr std::string_view k_generic_desc =
      "The target person (<Subject1>) shown in <Image1>, faithfully preserving their exact face, identity, "
      "eyes, hair, natural unretouched skin texture, and clothing.";

  const bool has_cara_sample = !samples.subject.empty() &&
                               parse::ascii_lower(samples.subject.filename().string()).find("cara") != std::string::npos;
  const bool is_cara = !custom_subject && has_cara_sample;
  std::string trimmed(parse::trim(user_note));
  if (trimmed.rfind("# Multimodal", 0) == 0) {
    if (with_bg && trimmed == format_prompt_template("", false, has_cara_sample)) {
      return format_prompt_template("", true, is_cara);
    }
    if (custom_subject) {
      const std::size_t pos = trimmed.find(k_cara_desc);
      if (pos != std::string::npos) trimmed.replace(pos, k_cara_desc.size(), k_generic_desc);
    }
    return trimmed;
  }
  const std::string extra = trimmed.empty() ? "" : (" " + trimmed);
  return format_prompt_template(extra, with_bg, is_cara);
}

ParsedChunk parse_chunk_packet(std::string_view bytes) {
  if (bytes.size() < k_chunk_hdr_bytes) {
    throw LiveError(ErrorKind::invalid_input, "truncated_chunk", "binary chunk header truncated", false);
  }
  std::uint32_t hdr[3]{};
  std::memcpy(hdr, bytes.data(), k_chunk_hdr_bytes);
  const int n_frames = static_cast<int>(hdr[0]);
  if (n_frames < 1 || n_frames > 4) {
    throw LiveError(ErrorKind::invalid_input, "invalid_frame_count", "expected 1..4 JPEG frames", false);
  }
  const std::size_t lens_off = k_chunk_hdr_bytes;
  std::size_t off = lens_off + std::size_t(n_frames) * sizeof(std::uint32_t);
  if (bytes.size() < off) {
    throw LiveError(ErrorKind::invalid_input, "truncated_chunk", "JPEG length table truncated", false);
  }
  ParsedChunk parsed{};
  parsed.width = static_cast<int>(hdr[1]);
  parsed.height = static_cast<int>(hdr[2]);
  parsed.jpegs.reserve(static_cast<std::size_t>(n_frames));
  for (int i = 0; i < n_frames; ++i) {
    std::uint32_t jlen = 0;
    std::memcpy(&jlen, bytes.data() + lens_off + std::size_t(i) * sizeof(std::uint32_t), sizeof(jlen));
    if (jlen == 0u || std::size_t(jlen) > bytes.size() - off) {
      throw LiveError(ErrorKind::invalid_input, "invalid_chunk_len", "JPEG slice out of bounds", false);
    }
    parsed.jpegs.emplace_back(reinterpret_cast<const std::uint8_t*>(bytes.data() + off), std::size_t(jlen));
    off += std::size_t(jlen);
  }
  if (off != bytes.size()) {
    throw LiveError(ErrorKind::invalid_input, "chunk_bytes_mismatch", "trailing bytes in chunk packet", false);
  }
  return parsed;
}

std::string encode_chunk_packet(const ChunkReply& rep) {
  std::size_t wire_len = k_chunk_hdr_bytes + rep.jpegs.size() * sizeof(std::uint32_t);
  for (const auto& j : rep.jpegs) wire_len += j.size();
  std::string wire(wire_len, '\0');
  const std::uint32_t out_hdr[3] = {static_cast<std::uint32_t>(rep.jpegs.size()),
                                    static_cast<std::uint32_t>(rep.out_w),
                                    static_cast<std::uint32_t>(rep.out_h)};
  std::memcpy(wire.data(), out_hdr, k_chunk_hdr_bytes);
  std::size_t w_off = k_chunk_hdr_bytes + rep.jpegs.size() * sizeof(std::uint32_t);
  for (std::size_t i = 0; i < rep.jpegs.size(); ++i) {
    const std::uint32_t jlen = static_cast<std::uint32_t>(rep.jpegs[i].size());
    std::memcpy(wire.data() + k_chunk_hdr_bytes + i * sizeof(std::uint32_t), &jlen, sizeof(jlen));
    if (jlen > 0u) std::memcpy(wire.data() + w_off, rep.jpegs[i].data(), jlen);
    w_off += jlen;
  }
  return wire;
}

fs::path default_web_dir() {
  std::error_code ec;
  const fs::path exe_dir = os::executable_dir();
  if (!exe_dir.empty()) {
    for (fs::path cur = exe_dir; !cur.empty() && cur != cur.parent_path(); cur = cur.parent_path()) {
      const fs::path cand = cur / "tools" / "vidu_live";
      if (fs::is_regular_file(cand / "index.html", ec) && !ec) return cand;
    }
  }
  const fs::path cwd_cand = fs::current_path(ec) / "tools" / "vidu_live";
  if (fs::is_regular_file(cwd_cand / "index.html", ec) && !ec) return cwd_cand;
  return {};
}

ServerArgs parse_args(int argc, char** argv) {
  ServerArgs a{};
  if (std::string env = os::env_var("TELA_VIDU_S3_MODELS"); !env.empty()) a.models_dir = std::move(env);
  if (std::string env = os::env_var("TELA_LIVE_SAMPLES_DIR"); !env.empty()) a.samples_dir = std::move(env);
  if (std::string env = os::env_var("TELA_LIVE_WEB_DIR"); !env.empty()) a.web_dir = std::move(env);
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg = argv[i];
    auto need_val = [&]() -> const char* {
      H3_CHECK(i + 1 < argc, std::string(arg) + " requires a value");
      return argv[++i];
    };
    if (arg == "--host") {
      a.host = need_val();
    } else if (arg == "--port") {
      const std::string_view v = need_val();
      a.port = parse::number<int>("--port", v, v);
      H3_CHECK(a.port > 0 && a.port <= 65535, "--port must be in 1..65535");
    } else if (arg == "--models") {
      a.models_dir = need_val();
    } else if (arg == "--samples-dir") {
      a.samples_dir = need_val();
    } else if (arg == "--web-dir") {
      a.web_dir = need_val();
    } else if (arg == "--device") {
      const std::string_view v = need_val();
      a.device = parse::number<int>("--device", v, v);
      H3_CHECK(a.device >= 0, "--device must be >= 0");
    } else if (arg == "--text-quant") {
      const std::string_view q = need_val();
      if (q == "bf16") a.text_bf16 = true;
      else if (q == "int8") a.text_bf16 = false;
      else throw std::runtime_error("unsupported --text-quant value (use int8 or bf16)");
    } else {
      throw std::runtime_error("unknown argument: " + std::string(arg));
    }
  }
  H3_CHECK(!a.models_dir.empty(), "missing --models <dir> (or TELA_VIDU_S3_MODELS)");
  if (a.web_dir.empty()) a.web_dir = default_web_dir();
  return a;
}

class LiveHttpApp {
 public:
  LiveHttpApp(LiveEngine& engine, SamplePaths samples, fs::path web_dir)
      : engine_(engine), samples_(std::move(samples)), web_dir_(std::move(web_dir)) {}

  void mount(httplib::Server& svr) {
    svr.set_tcp_nodelay(true);
    svr.set_read_timeout(30, 0);
    svr.set_write_timeout(30, 0);
    svr.set_payload_max_length(k_max_ws_bin_bytes);

    svr.Get("/healthz", [this](const httplib::Request&, httplib::Response& res) {
      const HealthSnapshot h = engine_.health();
      send_json(res, h.cuda_healthy ? 200 : 503,
                {
                    {"status", h.cuda_healthy ? "ok" : "unhealthy"},
                    {"ready", h.ready},
                    {"cuda_healthy", h.cuda_healthy},
                    {"session_active", h.session_active},
                    {"resident", h.resident},
                    {"layers", h.layers},
                    {"vram_free_mb", round1(h.vram_free_mb)},
                    {"vram_total_mb", round1(h.vram_total_mb)},
                });
    });

    svr.Get("/readyz", [this](const httplib::Request&, httplib::Response& res) {
      const HealthSnapshot h = engine_.health();
      send_json(res, h.ready ? 200 : 503, {{"ready", h.ready}, {"cuda_healthy", h.cuda_healthy}});
    });

    svr.Get("/", [this](const httplib::Request&, httplib::Response& res) {
      if (!serve_file_static(res, web_dir_ / "index.html")) {
        send_json(res, 404, make_error_envelope(ErrorKind::invalid_input, "not_found", "index.html not found", false));
      }
    });

    svr.Get("/api/defaults", [this](const httplib::Request&, httplib::Response& res) {
      const HealthSnapshot h = engine_.health();
      std::error_code ec;
      const bool has_subj = !samples_.subject.empty() && fs::is_regular_file(samples_.subject, ec);
      const bool has_bg = !samples_.bg.empty() && fs::is_regular_file(samples_.bg, ec);
      const bool has_src = !samples_.source.empty() && fs::is_regular_file(samples_.source, ec);
      send_json(res, 200,
                {
                    {"prompt", build_prompt("", false, false, samples_)},
                    {"subject_url", "/api/sample/subject"},
                    {"bg_url", "/api/sample/bg"},
                    {"source_url", "/api/sample/source"},
                    {"subject_name", has_subj ? samples_.subject.filename().string() : ""},
                    {"bg_name", has_bg ? samples_.bg.filename().string() : ""},
                    {"has_subject", has_subj},
                    {"has_bg", has_bg},
                    {"has_source", has_src},
                    {"worker_running", h.ready},
                    {"resident", h.resident},
                    {"layers", h.layers},
                    {"vram_free_mb", round1(h.vram_free_mb)},
                    {"vram_total_mb", round1(h.vram_total_mb)},
                });
    });

    svr.Get(R"(/api/sample/(subject|bg|source))", [this](const httplib::Request& req, httplib::Response& res) {
      const std::string kind = req.matches[1];
      const fs::path p = (kind == "subject") ? samples_.subject : (kind == "bg" ? samples_.bg : samples_.source);
      std::error_code ec;
      if (p.empty() || !fs::is_regular_file(p, ec) || ec) {
        send_json(res, 404,
                  make_error_envelope(ErrorKind::invalid_input, "sample_not_found", "sample '" + kind + "' unavailable",
                                      false));
        return;
      }
      if (!serve_file_static(res, p)) {
        send_json(res, 500, make_error_envelope(ErrorKind::internal, "read_failed", "failed reading sample", true));
      }
    });

    svr.Get("/api/logs", [this](const httplib::Request&, httplib::Response& res) {
      const HealthSnapshot h = engine_.health();
      json arr = json::array();
      for (const LogEntry& e : engine_.logs()) {
        arr.push_back({{"ts", e.ts}, {"level", e.level}, {"msg", e.msg}});
      }
      send_json(res, 200,
                {
                    {"worker_running", h.ready},
                    {"cuda_healthy", h.cuda_healthy},
                    {"logs", std::move(arr)},
                });
    });

    svr.WebSocket("/ws", [this](const httplib::Request& req, httplib::ws::WebSocket& ws) { handle_ws(req, ws); });

    svr.set_error_handler([](const httplib::Request&, httplib::Response& res) {
      if (res.body.empty()) {
        send_json(res, res.status,
                  make_error_envelope(ErrorKind::invalid_input, "http_error",
                                      "HTTP " + std::to_string(res.status), false));
      }
    });
  }

 private:
  RefImage parse_ref_spec(const json& obj, int target_w, int target_h, bool preserve_aspect, const fs::path& sample) {
    const std::string mode = json_string(obj, "mode", "sample");
    if (mode == "sample") {
      if (sample.empty()) {
        throw LiveError(ErrorKind::invalid_input, "sample_missing", "default sample image not available on server",
                        false);
      }
      return load_and_fit_ref(sample, target_w, target_h, preserve_aspect);
    }
    if (mode == "jpeg") {
      std::string b64 = json_string(obj, "jpeg_b64", "");
      if (b64.empty()) {
        throw LiveError(ErrorKind::invalid_input, "missing_jpeg", "missing 'jpeg_b64' payload", false);
      }
      if (b64.rfind("data:", 0) == 0) {
        const std::size_t comma = b64.find(',');
        if (comma != std::string::npos) b64.erase(0, comma + 1u);
      }
      if (b64.size() > (std::size_t(8) << 20)) {
        throw LiveError(ErrorKind::invalid_input, "payload_too_large", "JPEG ref exceeds 8 MiB limit", false);
      }
      std::vector<std::uint8_t> raw;
      try {
        raw = base64::decode(b64);
      } catch (const std::runtime_error& e) {
        throw LiveError(ErrorKind::invalid_input, "invalid_base64", e.what(), false);
      }
      return engine_.decode_jpeg_ref(raw.data(), raw.size(), target_w, target_h, preserve_aspect);
    }
    throw LiveError(ErrorKind::invalid_input, "invalid_ref_mode", "unsupported ref mode: " + mode, false);
  }

  void handle_ws(const httplib::Request& req, httplib::ws::WebSocket& ws) {
    const std::uint64_t owner_id = next_owner_.fetch_add(1, std::memory_order_relaxed) + 1u;
    engine_.record_log("info", "ws client #" + std::to_string(owner_id) + " connected from " + req.remote_addr);

    struct Pending {
      std::uint64_t gen = 0;
      std::string bytes;
    };

    std::mutex ws_send_mu;
    std::mutex q_mu;
    std::condition_variable q_cv;
    bool closed = false;
    bool session_active = false;
    bool with_bg = false;
    bool custom_subj = false;
    std::uint64_t generation = 0;
    std::uint64_t dropped = 0;
    bool has_pending = false;
    Pending pending{};

    auto is_live = [&](std::uint64_t gen) -> bool {
      return !closed && session_active && gen == generation &&
             active_owner_.load(std::memory_order_acquire) == owner_id;
    };

    auto send_ws_json = [&](const json& j) {
      std::lock_guard lk(ws_send_mu);
      if (ws.is_open()) ws.send(j.dump());
    };

    std::thread consumer([&] {
      for (;;) {
        Pending job{};
        {
          std::unique_lock lk(q_mu);
          q_cv.wait(lk, [&] { return closed || has_pending; });
          if (closed) break;
          job = std::move(pending);
          has_pending = false;
          if (!is_live(job.gen)) continue;
        }

        try {
          const ParsedChunk parsed = parse_chunk_packet(job.bytes);
          ChunkReply rep = engine_.step_chunk_jpegs(parsed.width, parsed.height, parsed.jpegs);
          const std::string wire = encode_chunk_packet(rep);

          std::lock_guard send_lk(ws_send_mu);
          std::uint64_t cur_dropped = 0;
          {
            std::lock_guard q_lk(q_mu);
            if (!is_live(job.gen)) continue;
            cur_dropped = dropped;
          }
          if (!ws.is_open() || !ws.send(wire.data(), wire.size())) break;
          const json stats = {
              {"type", "stats"},
              {"seq", rep.seq},
              {"n_frames", rep.n_frames},
              {"out_w", rep.out_w},
              {"out_h", rep.out_h},
              {"enc_ms", rep.enc_ms},
              {"dit_ms", rep.dit_ms},
              {"refiner_ms", rep.refiner_ms},
              {"dec_ms", rep.dec_ms},
              {"total_ms", rep.total_ms},
              {"fps", rep.fps},
              {"cuda_graph", rep.cuda_graph},
              {"resident", rep.resident},
              {"layers", rep.layers},
              {"dropped", cur_dropped},
              {"vram_free_mb", round1(rep.vram_free_mb)},
              {"vram_total_mb", round1(rep.vram_total_mb)},
          };
          ws.send(stats.dump());
        } catch (const LiveError& e) {
          std::lock_guard send_lk(ws_send_mu);
          bool send_err = false;
          {
            std::lock_guard q_lk(q_mu);
            if (is_live(job.gen)) {
              if (e.kind == ErrorKind::oom || e.kind == ErrorKind::cuda_fatal) session_active = false;
              send_err = true;
            }
          }
          if (send_err && ws.is_open()) {
            ws.send(make_error_envelope(e.kind, e.code, e.what(), e.retryable).dump());
          }
        } catch (const std::exception& e) {
          std::lock_guard send_lk(ws_send_mu);
          bool send_err = false;
          {
            std::lock_guard q_lk(q_mu);
            send_err = is_live(job.gen);
          }
          if (send_err && ws.is_open()) {
            ws.send(make_error_envelope(ErrorKind::internal, "internal_error", e.what(), true).dump());
          }
        }
      }
    });

    auto consumer_guard = h3::ScopeGuard([&] {
      {
        std::lock_guard lk(q_mu);
        closed = true;
        session_active = false;
        has_pending = false;
      }
      q_cv.notify_all();
      if (consumer.joinable()) consumer.join();
      {
        std::lock_guard slk(session_mu_);
        std::uint64_t expected = owner_id;
        if (active_owner_.compare_exchange_strong(expected, 0u, std::memory_order_acq_rel)) {
          engine_.stop_session();
        }
      }
      engine_.record_log("info", "ws client #" + std::to_string(owner_id) + " disconnected");
    });

    std::string msg;
    while (ws.is_open()) {
      const httplib::ws::ReadResult rr = ws.read(msg);
      if (rr == httplib::ws::ReadResult::Fail) break;

      if (rr == httplib::ws::ReadResult::Binary) {
        if (msg.size() > k_max_ws_bin_bytes) {
          send_ws_json(make_error_envelope(ErrorKind::invalid_input, "frame_too_large", "binary chunk too large", false));
          continue;
        }
        std::lock_guard lk(q_mu);
        if (!session_active || active_owner_.load(std::memory_order_acquire) != owner_id) continue;
        if (has_pending) ++dropped;
        pending = {generation, std::move(msg)};
        has_pending = true;
        q_cv.notify_one();
        continue;
      }

      if (msg.size() > k_max_ws_text_bytes) {
        send_ws_json(make_error_envelope(ErrorKind::invalid_input, "message_too_large", "JSON message too large", false));
        continue;
      }

      try {
        const json data = json::parse(msg);
        if (!data.is_object()) {
          throw LiveError(ErrorKind::invalid_input, "invalid_json", "expected JSON object", false);
        }
        if (!data.contains("type") || !data["type"].is_string()) {
          throw LiveError(ErrorKind::invalid_input, "invalid_message_type", "field 'type' must be a string", false);
        }
        const std::string mtype = data["type"].get<std::string>();

        if (mtype == "ping") {
          double ts = 0.0;
          if (data.contains("ts")) {
            if (!data["ts"].is_number()) {
              throw LiveError(ErrorKind::invalid_input, "invalid_ping_ts", "field 'ts' must be a number", false);
            }
            ts = data["ts"].get<double>();
          }
          send_ws_json({{"type", "pong"}, {"ts", ts}});
        } else if (mtype == "start") {
          const int lw = align16(json_int(data, "width", 512), 128, 1024);
          const int lh = align16(json_int(data, "height", 384), 128, 1024);
          const bool hd_refiner = json_bool(data, "hd_refiner", false);
          const std::uint64_t seed = json_u64(data, "seed", 42u);
          if (data.contains("subject") && !data["subject"].is_object()) {
            throw LiveError(ErrorKind::invalid_input, "invalid_param", "field 'subject' must be an object", false);
          }
          if (data.contains("bg") && !data["bg"].is_object()) {
            throw LiveError(ErrorKind::invalid_input, "invalid_param", "field 'bg' must be an object", false);
          }
          const json subj_obj = data.contains("subject") ? data["subject"] : json{{"mode", "sample"}};
          const json bg_obj = data.contains("bg") ? data["bg"] : json{{"mode", "none"}};
          const bool use_bg = json_string(bg_obj, "mode", "none") != "none";
          const bool is_custom_subj = json_string(subj_obj, "mode", "sample") != "sample";

          InitSpec spec{};
          spec.width = lw;
          spec.height = lh;
          spec.hd_refiner = hd_refiner;
          spec.seed = seed;
          spec.prompt = build_prompt(json_string(data, "prompt", ""), use_bg, is_custom_subj, samples_);
          spec.refs.push_back(parse_ref_spec(subj_obj, std::max(lw, 512), std::max(lh, 384), true, samples_.subject));
          if (use_bg) spec.refs.push_back(parse_ref_spec(bg_obj, lw, lh, false, samples_.bg));

          std::uint64_t gen = 0;
          {
            std::lock_guard lk(q_mu);
            session_active = false;
            gen = ++generation;
            has_pending = false;
            dropped = 0;
          }

          InitReply rep{};
          bool committed = false;
          {
            std::lock_guard slk(session_mu_);
            try {
              rep = engine_.init_session(spec);
            } catch (const LiveError& e) {
              if (e.kind == ErrorKind::oom || e.kind == ErrorKind::cuda_fatal) {
                active_owner_.store(0u, std::memory_order_release);
              }
              throw;
            }
            active_owner_.store(owner_id, std::memory_order_release);
            std::lock_guard lk(q_mu);
            if (!closed && gen == generation) {
              with_bg = use_bg;
              custom_subj = is_custom_subj;
              session_active = true;
              committed = true;
            }
          }
          if (committed) {
            send_ws_json({
                {"type", "ready"},
                {"out_w", rep.out_w},
                {"out_h", rep.out_h},
                {"lr_w", rep.lr_w},
                {"lr_h", rep.lr_h},
                {"resident", rep.resident},
                {"layers", rep.layers},
                {"refs_count", rep.refs_count},
                {"prefill_ms", rep.prefill_ms},
                {"hd_refiner", rep.hd_refiner},
                {"vram_free_mb", round1(rep.vram_free_mb)},
                {"vram_total_mb", round1(rep.vram_total_mb)},
            });
          }
        } else if (mtype == "update_prompt") {
          const std::string raw_prompt = json_string(data, "prompt", "");
          double ms = 0.0;
          {
            std::lock_guard slk(session_mu_);
            if (active_owner_.load(std::memory_order_acquire) != owner_id) {
              throw LiveError(ErrorKind::conflict, "not_owner", "another session currently owns the GPU", false);
            }
            bool cur_bg = false;
            bool cur_custom = false;
            {
              std::lock_guard lk(q_mu);
              cur_bg = with_bg;
              cur_custom = custom_subj;
            }
            const std::string prompt = build_prompt(raw_prompt, cur_bg, cur_custom, samples_);
            try {
              ms = engine_.update_prompt(prompt);
            } catch (const LiveError& e) {
              if (e.kind == ErrorKind::oom || e.kind == ErrorKind::cuda_fatal) {
                std::lock_guard lk(q_mu);
                session_active = false;
                has_pending = false;
                std::uint64_t expected = owner_id;
                active_owner_.compare_exchange_strong(expected, 0u, std::memory_order_acq_rel);
              }
              throw;
            }
          }
          send_ws_json({{"type", "prompt_updated"}, {"prompt_ms", ms}});
        } else if (mtype == "stop") {
          {
            std::lock_guard lk(q_mu);
            session_active = false;
            ++generation;
            has_pending = false;
          }
          {
            std::lock_guard slk(session_mu_);
            std::uint64_t expected = owner_id;
            if (active_owner_.compare_exchange_strong(expected, 0u, std::memory_order_acq_rel)) {
              engine_.stop_session();
            }
          }
          send_ws_json({{"type", "stopped"}});
        } else {
          throw LiveError(ErrorKind::invalid_input, "unknown_message", "unknown message type: " + mtype, false);
        }
      } catch (const LiveError& e) {
        send_ws_json(make_error_envelope(e.kind, e.code, e.what(), e.retryable));
      } catch (const json::exception& e) {
        send_ws_json(make_error_envelope(ErrorKind::invalid_input, "invalid_json", e.what(), false));
      } catch (const std::exception& e) {
        send_ws_json(make_error_envelope(ErrorKind::internal, "internal_error", e.what(), true));
      }
    }
  }

  LiveEngine& engine_;
  SamplePaths samples_;
  fs::path web_dir_;
  std::mutex session_mu_;
  std::atomic<std::uint64_t> next_owner_{0};
  std::atomic<std::uint64_t> active_owner_{0};
};

int run_server(int argc, char** argv) {
  (void)std::use_facet<std::ctype<char>>(std::locale::classic());
  const ServerArgs args = parse_args(argc, argv);

  LiveEngine engine({args.models_dir, args.device, args.text_bf16});
  LiveHttpApp app(engine, resolve_samples(args.samples_dir), args.web_dir);

  httplib::Server svr;
  svr.new_task_queue = [] { return new httplib::ThreadPool(8); };
  app.mount(svr);

  g_stop.store(false, std::memory_order_release);
  std::signal(SIGINT, on_signal);
  std::signal(SIGTERM, on_signal);

  std::atomic<bool> server_done{false};
  std::thread watchdog([&] {
    while (!server_done.load(std::memory_order_acquire)) {
      if (g_stop.load(std::memory_order_acquire)) {
        svr.stop();
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
  });
  auto join_watchdog = h3::ScopeGuard([&] {
    server_done.store(true, std::memory_order_release);
    if (watchdog.joinable()) watchdog.join();
  });

  engine.record_log("info", "listening on http://" + args.host + ":" + std::to_string(args.port) +
                                " (web=" + args.web_dir.string() + ")");
  const bool ok = svr.listen(args.host, args.port);
  return ok ? 0 : 1;
}

}  // namespace
}  // namespace h3::live

int main(int argc, char** argv) {
  try {
    return h3::live::run_server(argc, argv);
  } catch (const std::exception& e) {
    std::cerr << "[tela_live] fatal: " << e.what() << "\n";
    return 1;
  }
}
