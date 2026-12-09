#include "models/vidu_s3/dac_vae.h"

#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/math.h"
#include "core/os.h"
#include "core/safetensors.h"
#include "kernels/conv/conv1d.h"
#include "models/common/resample.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace h3::vidu_s3 {

namespace {

constexpr std::size_t k_workspace_bytes = std::size_t(32) << 20;
constexpr std::size_t k_align_elems = 64;
constexpr int k_halo = 32;
constexpr int k_dilations[3] = {1, 3, 9};

float* alloc_f32(nn::Ctx& c, std::size_t count) {
  return static_cast<float*>(c.alloc_ws(count * sizeof(float)).data);
}

std::pair<std::filesystem::path, std::filesystem::path> resolve_dac_assets(const std::filesystem::path& dir_or_file) {
  std::error_code ec;
  if (std::filesystem::is_regular_file(dir_or_file, ec)) {
    return {dir_or_file.parent_path() / "config.json", dir_or_file};
  }
  if (std::filesystem::is_directory(dir_or_file, ec)) {
    const auto weights = dir_or_file / "model.safetensors";
    H3_CHECK(std::filesystem::is_regular_file(weights, ec),
               "DacVae::load: model.safetensors not found in " + dir_or_file.string());
    return {dir_or_file / "config.json", weights};
  }
  throw std::runtime_error("DacVae::load: path does not exist: " + dir_or_file.string());
}

DacConfig parse_dac_config(const std::filesystem::path& config_path) {
  std::ifstream in(config_path, std::ios::binary);
  H3_CHECK(bool(in), "DacVae::load: missing config.json at " + config_path.string());
  const nlohmann::json j = nlohmann::json::parse(in);
  H3_CHECK(j.is_object(), "DacVae::load: config.json root must be an object");

  DacConfig cfg{};
  cfg.sample_rate = j.value("sample_rate", 48000);
  cfg.io_channels = j.value("io_channels", 2);
  cfg.latent_dim = j.value("latent_dim", 64);
  cfg.downsampling_ratio = j.value("downsampling_ratio", 960);
  cfg.norm_latents = j.value("norm_latents", false);

  H3_CHECK(cfg.sample_rate > 0 && cfg.io_channels >= 1 && cfg.io_channels <= 2,
             "DacVae::load: invalid sample_rate or io_channels");
  H3_CHECK(cfg.latent_dim > 0 && cfg.downsampling_ratio > 0,
             "DacVae::load: invalid latent_dim or downsampling_ratio");

  H3_CHECK(j.contains("encoder") && j["encoder"].is_object(), "DacVae::load: missing encoder object");
  const auto& enc = j["encoder"];
  cfg.enc_in_channels = enc.value("in_channels", cfg.io_channels);
  cfg.enc_latent_dim = enc.value("latent_dim", 2 * cfg.latent_dim);
  cfg.enc_d_model = enc.value("d_model", 128);
  H3_CHECK(enc.contains("strides") && enc["strides"].is_array() && !enc["strides"].empty(),
             "DacVae::load: encoder.strides must be a non-empty array");
  std::int64_t stride_prod = 1;
  for (const auto& s : enc["strides"]) {
    H3_CHECK(s.is_number_integer(), "DacVae::load: encoder.strides must be integers");
    const int sv = s.get<int>();
    H3_CHECK(sv > 0, "DacVae::load: encoder stride must be positive");
    H3_CHECK(stride_prod <= (std::numeric_limits<int>::max)() / sv,
               "DacVae::load: encoder.strides product overflow");
    stride_prod *= sv;
    cfg.enc_strides.push_back(sv);
  }
  H3_CHECK(stride_prod == std::int64_t(cfg.downsampling_ratio),
             "DacVae::load: downsampling_ratio must equal product of encoder.strides");
  H3_CHECK(cfg.enc_in_channels == cfg.io_channels && cfg.enc_d_model > 0 && cfg.enc_latent_dim == 2 * cfg.latent_dim,
             "DacVae::load: encoder dimensions mismatch");

  H3_CHECK(j.contains("decoder") && j["decoder"].is_object(), "DacVae::load: missing decoder object");
  const auto& dec = j["decoder"];
  cfg.dec_out_channels = dec.value("out_channels", cfg.io_channels);
  cfg.dec_latent_dim = dec.value("latent_dim", cfg.latent_dim);
  cfg.dec_channels = dec.value("channels", 1536);
  H3_CHECK(dec.contains("rates") && dec["rates"].is_array() && !dec["rates"].empty() && dec["rates"].size() <= 16,
             "DacVae::load: decoder.rates must be a non-empty array of at most 16 entries");
  for (const auto& r : dec["rates"]) {
    H3_CHECK(r.is_number_integer(), "DacVae::load: decoder.rates must be integers");
    const int rv = r.get<int>();
    H3_CHECK(rv > 0, "DacVae::load: decoder rate must be positive");
    cfg.dec_rates.push_back(rv);
  }
  const int dec_div = 1 << int(cfg.dec_rates.size());
  H3_CHECK(cfg.dec_out_channels == cfg.io_channels && cfg.dec_latent_dim == cfg.latent_dim &&
                 cfg.dec_channels > 0 && (cfg.dec_channels % dec_div) == 0,
             "DacVae::load: decoder dimensions mismatch");

  if (cfg.norm_latents) {
    H3_CHECK(j.contains("latents_mean") && j["latents_mean"].is_array() && j.contains("latents_var") &&
                   j["latents_var"].is_array(),
               "DacVae::load: norm_latents requires latents_mean and latents_var arrays");
    const auto& jm = j["latents_mean"];
    const auto& jv = j["latents_var"];
    H3_CHECK(int(jm.size()) == cfg.latent_dim && int(jv.size()) == cfg.latent_dim,
               "DacVae::load: latents_mean/latents_var length must equal latent_dim");
    cfg.latents_mean.resize(std::size_t(cfg.latent_dim));
    cfg.latents_std.resize(std::size_t(cfg.latent_dim));
    for (int i = 0; i < cfg.latent_dim; ++i) {
      H3_CHECK(jm[i].is_number() && jv[i].is_number(), "DacVae::load: non-numeric latent stats");
      const float m = jm[i].get<float>();
      const float v = jv[i].get<float>();
      H3_CHECK(std::isfinite(m) && std::isfinite(v) && v > 0.f,
                 "DacVae::load: latents_mean must be finite and latents_var must be finite and > 0");
      cfg.latents_mean[std::size_t(i)] = m;
      cfg.latents_std[std::size_t(i)] = std::sqrt(v);
    }
  }
  return cfg;
}

class DacWeightPacker {
 public:
  explicit DacWeightPacker(const Safetensors& st) : st_(st) {}

  std::size_t reserve(std::size_t count) {
    const std::size_t off = host_.size();
    host_.resize(off + round_up(count, k_align_elems), 0.f);
    return off;
  }

  std::size_t read_alpha(const std::string& name, int ch) {
    expect_float(st_, name, {1, ch, 1});
    const std::size_t off = reserve(std::size_t(ch));
    read_into(st_, name, host_.data() + off, std::size_t(ch));
    return off;
  }

  void load_conv_into(const std::string& prefix, int out_ch, int in_ch, int taps, bool transposed,
                      std::size_t& weight_off, std::size_t& bias_off, int keep_out = 0) {
    const int d0 = transposed ? in_ch : out_ch;
    const int d1 = transposed ? out_ch : in_ch;
    const std::size_t full_elems = std::size_t(d0) * std::size_t(d1) * std::size_t(taps);
    std::vector<float> raw(full_elems);

    const std::string orig0 = prefix + ".parametrizations.weight.original0";
    const std::string orig1 = prefix + ".parametrizations.weight.original1";
    const std::string wg = prefix + ".weight_g";
    const std::string wv = prefix + ".weight_v";
    const bool has_orig = st_.has(orig0) && st_.has(orig1);
    if (has_orig || (st_.has(wg) && st_.has(wv))) {
      const std::string& g_key = has_orig ? orig0 : wg;
      const std::string& v_key = has_orig ? orig1 : wv;
      expect_float(st_, g_key, {d0, 1, 1});
      expect_float(st_, v_key, {d0, d1, taps});
      std::vector<float> g(static_cast<std::size_t>(d0));
      std::vector<float> v(full_elems);
      read_into(st_, g_key, g.data(), g.size());
      read_into(st_, v_key, v.data(), v.size());
      kernels::weight_norm_fold(g.data(), v.data(), d0, d1, taps, 0, raw.data());
    } else {
      const std::string plain = prefix + ".weight";
      expect_float(st_, plain, {d0, d1, taps});
      read_into(st_, plain, raw.data(), full_elems);
    }

    const int emit_out = keep_out > 0 ? keep_out : out_ch;
    weight_off = reserve(std::size_t(emit_out) * std::size_t(in_ch) * std::size_t(taps));
    if (!transposed && taps == 1) {
      std::memcpy(host_.data() + weight_off, raw.data(), std::size_t(emit_out) * std::size_t(in_ch) * sizeof(float));
    } else {
      H3_CHECK(emit_out == out_ch, "DacVae::load: partial out_ch only supported for 1x1 conv");
      kernels::pack_conv1d_weight(raw.data(), host_.data() + weight_off, out_ch, in_ch, taps, transposed);
    }

    const std::string bias_key = prefix + ".bias";
    expect_float(st_, bias_key, {out_ch});
    std::vector<float> b_raw(static_cast<std::size_t>(out_ch));
    read_into(st_, bias_key, b_raw.data(), b_raw.size());
    bias_off = reserve(std::size_t(emit_out));
    std::memcpy(host_.data() + bias_off, b_raw.data(), std::size_t(emit_out) * sizeof(float));
  }

  std::vector<float> take() { return std::move(host_); }

 private:
  const Safetensors& st_;
  std::vector<float> host_;
};

std::vector<float> prepare_stereo_48k(const float* pcm, int samples, int rate, int channels, int target_channels,
                                      int target_rate, int& out_samples) {
  H3_CHECK(pcm != nullptr && samples > 0, "DacVae::encode: pcm must be non-null and samples > 0");
  H3_CHECK(rate > 0 && (channels == 1 || channels == 2), "DacVae::encode: invalid rate or channels");
  if (rate == target_rate && channels == target_channels) {
    out_samples = samples;
    return {};
  }
  const media::ResampledAudio r =
      media::resample_polyphase(pcm, samples, channels, rate, target_channels, target_rate);
  out_samples = r.count;
  std::vector<float> interleaved(std::size_t(r.count) * std::size_t(target_channels));
  for (int t = 0; t < r.count; ++t) {
    for (int ch = 0; ch < target_channels; ++ch) {
      interleaved[std::size_t(t) * std::size_t(target_channels) + std::size_t(ch)] =
          r.samples[std::size_t(ch) * std::size_t(r.count) + std::size_t(t)];
    }
  }
  return interleaved;
}

}

void DacVae::release_arena_nothrow() noexcept {
  if (device_ >= 0 && weights_arena_.capacity() > 0) {
    gpu::NothrowDeviceGuard dev_guard(device_);
    weights_arena_.release();
  }
}

DacVae::~DacVae() noexcept { release_arena_nothrow(); }

DacVae::DacVae(DacVae&& other) noexcept
    : device_(std::exchange(other.device_, -1)),
      cfg_(std::move(other.cfg_)),
      layout_(std::move(other.layout_)),
      weights_arena_(std::move(other.weights_arena_)) {}

DacVae& DacVae::operator=(DacVae&& other) noexcept {
  if (this != &other) {
    release_arena_nothrow();
    device_ = std::exchange(other.device_, -1);
    cfg_ = std::move(other.cfg_);
    layout_ = std::move(other.layout_);
    weights_arena_ = std::move(other.weights_arena_);
  }
  return *this;
}

void DacVae::run_res_units(const ResUnit (&units)[3], const float* wbase, const kernels::Seq1d& x,
                           const kernels::Seq1d& h, const kernels::Seq1d& g, const nn::Workspace& ws,
                           cudaStream_t stream) const {
  const int ch = x.cols;
  for (const ResUnit& u : units) {
    kernels::snake1d(x, wbase + u.alpha_a, h, stream);
    kernels::conv1d(h, wbase + u.wide.weight, wbase + u.wide.bias,
                    {ch, ch, 7, 1, u.dilation, 3 * u.dilation, 1, false, false}, g, ws.data, ws.bytes, stream);
    kernels::snake1d(g, wbase + u.alpha_b, h, stream);
    kernels::conv1d(h, wbase + u.narrow.weight, wbase + u.narrow.bias, {ch, ch, 1, 1, 1, 0, 1, true, false}, x,
                    ws.data, ws.bytes, stream);
  }
}

void DacVae::validate_config(const std::filesystem::path& dir_or_file) {
  const auto [config_path, weights_path] = resolve_dac_assets(dir_or_file);
  (void)weights_path;
  (void)parse_dac_config(config_path);
}

std::unique_ptr<DacVae> DacVae::load(const std::filesystem::path& dir_or_file, cudaStream_t stream) {
  const auto [config_path, weights_path] = resolve_dac_assets(dir_or_file);
  DacConfig cfg = parse_dac_config(config_path);
  const Safetensors st(weights_path);

  DacWeightPacker pack(st);
  Layout layout{};
  auto read_conv = [&](const std::string& pfx, int out_ch, int in_ch, int taps, bool transposed = false,
                       int keep_out = 0) -> ConvLayer {
    ConvLayer layer{};
    layer.out_ch = keep_out > 0 ? keep_out : out_ch;
    layer.in_ch = in_ch;
    layer.taps = taps;
    pack.load_conv_into(pfx, out_ch, in_ch, taps, transposed, layer.weight, layer.bias, keep_out);
    return layer;
  };
  auto read_unit = [&](const std::string& pfx, int ch, int dilation) -> ResUnit {
    ResUnit u{};
    u.dilation = dilation;
    u.alpha_a = pack.read_alpha(pfx + "0.alpha", ch);
    u.wide = read_conv(pfx + "1", ch, ch, 7);
    u.alpha_b = pack.read_alpha(pfx + "2.alpha", ch);
    u.narrow = read_conv(pfx + "3", ch, ch, 1);
    return u;
  };

  layout.enc_stem = read_conv("encoder.encoder.block.0", cfg.enc_d_model, cfg.enc_in_channels, 7);
  int ch = cfg.enc_d_model;
  layout.enc_blocks.resize(cfg.enc_strides.size());
  for (std::size_t b = 0; b < cfg.enc_strides.size(); ++b) {
    const int s = cfg.enc_strides[b];
    const std::string bp = "encoder.encoder.block." + std::to_string(b + 1) + ".block.";
    EncBlock& blk = layout.enc_blocks[b];
    blk.stride = s;
    for (int u = 0; u < 3; ++u) blk.units[u] = read_unit(bp + std::to_string(u) + ".block.", ch, k_dilations[u]);
    blk.alpha = pack.read_alpha(bp + "3.alpha", ch);
    blk.down = read_conv(bp + "4", 2 * ch, ch, 2 * s);
    ch *= 2;
  }
  layout.enc_alpha =
      pack.read_alpha("encoder.encoder.block." + std::to_string(cfg.enc_strides.size() + 1) + ".alpha", ch);
  layout.enc_last = read_conv("encoder.encoder.block." + std::to_string(cfg.enc_strides.size() + 2), ch, ch, 3);
  layout.enc_proj = read_conv("encoder.proj_out", cfg.enc_latent_dim, ch, 1, false, cfg.latent_dim);

  layout.dec_stem = read_conv("decoder.decoder.model.0", cfg.dec_channels, cfg.dec_latent_dim, 7);
  ch = cfg.dec_channels;
  layout.dec_blocks.resize(cfg.dec_rates.size());
  for (std::size_t b = 0; b < cfg.dec_rates.size(); ++b) {
    const int r = cfg.dec_rates[b];
    const int next_ch = ch / 2;
    const std::string bp = "decoder.decoder.model." + std::to_string(b + 1) + ".block.";
    DecBlock& blk = layout.dec_blocks[b];
    blk.stride = r;
    blk.alpha = pack.read_alpha(bp + "0.alpha", ch);
    blk.up = read_conv(bp + "1", next_ch, ch, 2 * r, true);
    for (int u = 0; u < 3; ++u)
      blk.units[u] = read_unit(bp + std::to_string(u + 2) + ".block.", next_ch, k_dilations[u]);
    ch = next_ch;
  }
  layout.dec_alpha =
      pack.read_alpha("decoder.decoder.model." + std::to_string(cfg.dec_rates.size() + 1) + ".alpha", ch);
  layout.dec_last =
      read_conv("decoder.decoder.model." + std::to_string(cfg.dec_rates.size() + 2), cfg.dec_out_channels, ch, 7);

  const std::vector<float> host = pack.take();
  layout.weight_bytes = host.size() * sizeof(float);
  st.advise_dontneed();
  os::trim_working_set();

  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  gpu::DeviceGuard dev_guard(dev);
  Arena arena;
  arena.resize(layout.weight_bytes);
  CUDA_CHECK(cudaMemcpyAsync(arena.at(0), host.data(), layout.weight_bytes, cudaMemcpyHostToDevice, stream));
  gpu::sync_setup(stream);

  auto model = std::make_unique<DacVae>();
  model->device_ = dev;
  model->cfg_ = std::move(cfg);
  model->layout_ = std::move(layout);
  model->weights_arena_ = std::move(arena);
  return model;
}

int DacVae::encoder_out_rows(int in_samples) const noexcept {
  int len = in_samples;
  for (int s : cfg_.enc_strides) {
    const kernels::Conv1dParams p{1, 1, 2 * s, s, 1, (s + 1) / 2, 1, false, false};
    len = p.out_rows(len);
  }
  return len;
}

int DacVae::decoder_out_rows(int tokens) const noexcept {
  int len = tokens;
  for (int r : cfg_.dec_rates) {
    const kernels::Conv1dParams p{1, 1, 2 * r, r, 1, (r + 1) / 2, 1, false, false};
    len = p.transpose_out_rows(len);
  }
  return len;
}

std::size_t DacVae::encode_scratch_bytes(int max_samples) const {
  H3_CHECK(loaded(), "DacVae::encode_scratch_bytes: model weights not loaded");
  H3_CHECK(max_samples > 0, "DacVae::encode_scratch_bytes: max_samples must be positive");
  nn::Ctx m = nn::Ctx::measure();
  run_encode_segment(m, nullptr, max_samples, nullptr, nullptr);
  return m.total_bytes();
}

std::size_t DacVae::decode_scratch_bytes(int max_tokens) const {
  H3_CHECK(loaded(), "DacVae::decode_scratch_bytes: model weights not loaded");
  H3_CHECK(max_tokens > 0, "DacVae::decode_scratch_bytes: max_tokens must be positive");
  nn::Ctx m = nn::Ctx::measure();
  std::vector<float> dummy;
  decode(m, nullptr, max_tokens, dummy, nullptr);
  return m.total_bytes();
}

void DacVae::run_encode_segment(nn::Ctx& c, const float* pcm_interleaved, int samples, float* latents_out,
                                cudaStream_t stream) const {
  const int out_tokens = encoder_out_rows(samples);
  H3_CHECK(out_tokens > 0, "DacVae::encode: input audio too short for encoder strides");
  const cudaStream_t s = stream ? stream : c.stream;

  std::size_t max_floats = kernels::Seq1d{nullptr, samples, cfg_.enc_d_model, k_halo, 1}.floats();
  int cur_r = samples;
  int cur_c = cfg_.enc_d_model;
  for (int st : cfg_.enc_strides) {
    const kernels::Conv1dParams dp{cur_c, 2 * cur_c, 2 * st, st, 1, (st + 1) / 2, 1, false, false};
    cur_r = dp.out_rows(cur_r);
    cur_c *= 2;
    max_floats = std::max(max_floats, kernels::Seq1d{nullptr, cur_r, cur_c, k_halo, 1}.floats());
  }

  auto scope = c.scope();
  const nn::Workspace ws = c.alloc_ws(k_workspace_bytes);
  float* dev_in = alloc_f32(c, std::size_t(samples) * std::size_t(cfg_.io_channels));
  float* buf_a = alloc_f32(c, max_floats);
  float* buf_b = alloc_f32(c, max_floats);
  float* buf_c = alloc_f32(c, max_floats);
  float* dev_out = alloc_f32(c, std::size_t(out_tokens) * std::size_t(cfg_.latent_dim));
  if (c.is_measuring()) return;

  H3_CHECK(loaded(), "DacVae::encode: model weights not loaded");
  H3_CHECK(pcm_interleaved != nullptr && latents_out != nullptr, "DacVae::encode: null buffer");
  gpu::DeviceGuard dev_guard(device_);
  const auto* wbase = reinterpret_cast<const float*>(weights_arena_.at(0));

  CUDA_CHECK(cudaMemcpyAsync(dev_in, pcm_interleaved,
                             std::size_t(samples) * std::size_t(cfg_.io_channels) * sizeof(float),
                             cudaMemcpyHostToDevice, s));

  float* p_x = buf_a;
  float* p_h = buf_b;
  float* p_g = buf_c;
  const kernels::Seq1d in_seq{dev_in, samples, cfg_.io_channels, 0, 1};
  kernels::Seq1d x{p_x, samples, cfg_.enc_d_model, 0, 1};
  kernels::conv1d(in_seq, wbase + layout_.enc_stem.weight, wbase + layout_.enc_stem.bias,
                  {cfg_.io_channels, cfg_.enc_d_model, 7, 1, 1, 3, 1, false, false}, x, ws.data, ws.bytes, s);

  int rows = samples;
  int ch = cfg_.enc_d_model;
  for (const EncBlock& blk : layout_.enc_blocks) {
    const kernels::Seq1d h{p_h, rows, ch, k_halo, 1};
    const kernels::Seq1d g{p_g, rows, ch, 0, 1};
    kernels::zero_seq1d_halos(h, s);
    run_res_units(blk.units, wbase, x, h, g, ws, s);
    kernels::snake1d(x, wbase + blk.alpha, h, s);
    const kernels::Conv1dParams dp{ch, 2 * ch, 2 * blk.stride, blk.stride, 1, (blk.stride + 1) / 2, 1, false, false};
    const int next_rows = dp.out_rows(rows);
    const kernels::Seq1d x_next{p_g, next_rows, 2 * ch, 0, 1};
    kernels::conv1d(h, wbase + blk.down.weight, wbase + blk.down.bias, dp, x_next, ws.data, ws.bytes, s);
    std::swap(p_x, p_g);
    x = x_next;
    rows = next_rows;
    ch *= 2;
  }

  const kernels::Seq1d h_end{p_h, rows, ch, k_halo, 1};
  const kernels::Seq1d x_end{p_g, rows, ch, 0, 1};
  kernels::zero_seq1d_halos(h_end, s);
  kernels::snake1d(x, wbase + layout_.enc_alpha, h_end, s);
  kernels::conv1d(h_end, wbase + layout_.enc_last.weight, wbase + layout_.enc_last.bias,
                  {ch, ch, 3, 1, 1, 1, 1, false, false}, x_end, ws.data, ws.bytes, s);

  const kernels::Seq1d out_seq{dev_out, rows, cfg_.latent_dim, 0, 1};
  kernels::conv1d(x_end, wbase + layout_.enc_proj.weight, wbase + layout_.enc_proj.bias,
                  {ch, cfg_.latent_dim, 1, 1, 1, 0, 1, false, false}, out_seq, ws.data, ws.bytes, s);

  const std::size_t out_elems = std::size_t(rows) * std::size_t(cfg_.latent_dim);
  CUDA_CHECK(cudaMemcpyAsync(latents_out, dev_out, out_elems * sizeof(float), cudaMemcpyDeviceToHost, s));
  gpu::sync_download(s);

  if (cfg_.norm_latents) {
    for (int t = 0; t < rows; ++t) {
      float* row_ptr = latents_out + std::size_t(t) * std::size_t(cfg_.latent_dim);
      for (int c_idx = 0; c_idx < cfg_.latent_dim; ++c_idx) {
        row_ptr[c_idx] = (row_ptr[c_idx] - cfg_.latents_mean[std::size_t(c_idx)]) /
                         cfg_.latents_std[std::size_t(c_idx)];
      }
    }
  }
}

int DacVae::encode(nn::Ctx& c, const float* pcm, int samples, int rate, int channels, float* latents_out,
                   cudaStream_t stream, int chunk_tokens, int overlap_tokens) const {
  H3_CHECK(loaded(), "DacVae::encode: model weights not loaded");
  H3_CHECK(samples > 0 && rate > 0 && (channels == 1 || channels == 2),
             "DacVae::encode: invalid samples, rate, or channels");
  H3_CHECK(chunk_tokens >= 0 && overlap_tokens >= 0, "DacVae::encode: negative chunk or overlap tokens");
  if (c.is_measuring()) {
    const int est_samples = (rate == cfg_.sample_rate)
                                ? samples
                                : int(div_up(std::int64_t(samples) * cfg_.sample_rate, rate));
    const int total_tokens = encoder_out_rows(est_samples);
    H3_CHECK(total_tokens > 0, "DacVae::encode: input audio too short for encoder strides");
    const std::int64_t win_samples =
        (std::int64_t(chunk_tokens) + 2 * std::int64_t(overlap_tokens)) * std::int64_t(cfg_.downsampling_ratio);
    const int max_seg = (chunk_tokens > 0) ? int(std::min<std::int64_t>(est_samples, win_samples)) : est_samples;
    run_encode_segment(c, nullptr, max_seg, nullptr, stream);
    return total_tokens;
  }

  H3_CHECK(pcm != nullptr && latents_out != nullptr, "DacVae::encode: null pcm or latents_out");
  int resampled_count = 0;
  const std::vector<float> converted =
      prepare_stereo_48k(pcm, samples, rate, channels, cfg_.io_channels, cfg_.sample_rate, resampled_count);
  const float* src = converted.empty() ? pcm : converted.data();

  const int total_tokens = encoder_out_rows(resampled_count);
  H3_CHECK(total_tokens > 0, "DacVae::encode: input audio too short for encoder strides");
  if (chunk_tokens <= 0) {
    run_encode_segment(c, src, resampled_count, latents_out, stream);
    return total_tokens;
  }

  const int stride = cfg_.downsampling_ratio;
  std::vector<float> seg_lat;

  for (int start = 0; start < total_tokens; start += chunk_tokens) {
    const int stop = std::min(start + chunk_tokens, total_tokens);
    const int left = std::max(0, (start - overlap_tokens) * stride);
    const int right = std::min(resampled_count, (stop + overlap_tokens) * stride);
    const int seg_samples = right - left;
    const int seg_tokens = encoder_out_rows(seg_samples);
    seg_lat.resize(std::size_t(seg_tokens) * std::size_t(cfg_.latent_dim));
    run_encode_segment(c, src + std::size_t(left) * std::size_t(cfg_.io_channels), seg_samples, seg_lat.data(), stream);
    const int drop = start - left / stride;
    const int keep = stop - start;
    H3_CHECK(drop >= 0 && drop + keep <= seg_tokens, "DacVae::encode: chunk crop out of bounds");
    std::memcpy(latents_out + std::size_t(start) * std::size_t(cfg_.latent_dim),
                seg_lat.data() + std::size_t(drop) * std::size_t(cfg_.latent_dim),
                std::size_t(keep) * std::size_t(cfg_.latent_dim) * sizeof(float));
  }
  return total_tokens;
}

std::vector<float> DacVae::encode_avatar(nn::Ctx& c, const float* pcm, int samples, int rate, int channels,
                                         int body_chunks, cudaStream_t stream, int* out_tokens) const {
  H3_CHECK(loaded(), "DacVae::encode_avatar: model weights not loaded");
  H3_CHECK(body_chunks > 0, "DacVae::encode_avatar: body_chunks must be positive");
  const int chunk_samples = k_avatar_chunk_tokens * cfg_.downsampling_ratio;
  const int body_samples = body_chunks * chunk_samples;
  const int head_tokens = encoder_out_rows(k_avatar_head_samples);
  const int body_tokens = body_chunks * k_avatar_chunk_tokens;
  const int total_tokens = head_tokens + body_tokens;
  if (out_tokens) *out_tokens = total_tokens;

  if (c.is_measuring()) {
    const int max_seg = std::max(k_avatar_head_samples,
                                 std::min(body_samples, (k_avatar_chunk_tokens + 2 * k_avatar_overlap_tokens) *
                                                            cfg_.downsampling_ratio));
    run_encode_segment(c, nullptr, max_seg, nullptr, stream);
    return {};
  }

  int resampled_count = 0;
  const std::vector<float> converted =
      prepare_stereo_48k(pcm, samples, rate, channels, cfg_.io_channels, cfg_.sample_rate, resampled_count);
  const float* src = converted.empty() ? pcm : converted.data();

  std::vector<float> body(std::size_t(body_samples) * std::size_t(cfg_.io_channels), 0.f);
  const std::size_t copy_elems =
      std::size_t(std::min(resampled_count, body_samples)) * std::size_t(cfg_.io_channels);
  for (std::size_t i = 0; i < copy_elems; ++i) body[i] = std::clamp(src[i], -1.f, 1.f);

  std::vector<float> head(std::size_t(k_avatar_head_samples) * std::size_t(cfg_.io_channels), 0.f);
  std::vector<float> out(std::size_t(total_tokens) * std::size_t(cfg_.latent_dim));
  run_encode_segment(c, head.data(), k_avatar_head_samples, out.data(), stream);
  const int got_body = encode(c, body.data(), body_samples, cfg_.sample_rate, cfg_.io_channels,
                              out.data() + std::size_t(head_tokens) * std::size_t(cfg_.latent_dim), stream,
                              k_avatar_chunk_tokens, k_avatar_overlap_tokens);
  H3_CHECK(got_body == body_tokens, "DacVae::encode_avatar: unexpected body token count");
  return out;
}

void DacVae::decode(nn::Ctx& c, const float* latents, int tokens, std::vector<float>& pcm_out,
                    cudaStream_t stream) const {
  H3_CHECK(loaded(), "DacVae::decode: model weights not loaded");
  H3_CHECK(tokens > 0, "DacVae::decode: tokens must be positive");
  const cudaStream_t s = stream ? stream : c.stream;
  const int out_samples = decoder_out_rows(tokens);
  H3_CHECK(out_samples > 0, "DacVae::decode: invalid decoder output length");

  std::size_t max_floats = kernels::Seq1d{nullptr, tokens, cfg_.dec_channels, k_halo, 1}.floats();
  int cur_r = tokens;
  int cur_c = cfg_.dec_channels;
  for (int rate : cfg_.dec_rates) {
    const kernels::Conv1dParams up_p{cur_c, cur_c / 2, 2 * rate, rate, 1, (rate + 1) / 2, 1, false, false};
    cur_r = up_p.transpose_out_rows(cur_r);
    cur_c /= 2;
    max_floats = std::max(max_floats, kernels::Seq1d{nullptr, cur_r, cur_c, k_halo, 1}.floats());
  }

  auto scope = c.scope();
  const nn::Workspace ws = c.alloc_ws(k_workspace_bytes);
  const kernels::Seq1d in_shape{nullptr, tokens, cfg_.dec_latent_dim, k_halo, 1};
  float* dev_in = alloc_f32(c, in_shape.floats());
  float* buf_a = alloc_f32(c, max_floats);
  float* buf_b = alloc_f32(c, max_floats);
  float* buf_c = alloc_f32(c, max_floats);
  float* dev_pcm = alloc_f32(c, std::size_t(out_samples) * std::size_t(cfg_.dec_out_channels));
  if (c.is_measuring()) return;

  H3_CHECK(latents != nullptr, "DacVae::decode: null latents pointer");
  gpu::DeviceGuard dev_guard(device_);
  const auto* wbase = reinterpret_cast<const float*>(weights_arena_.at(0));

  const std::size_t in_elems = std::size_t(tokens) * std::size_t(cfg_.dec_latent_dim);
  std::vector<float> host_in;
  const float* upload_src = latents;
  if (cfg_.norm_latents) {
    host_in.resize(in_elems);
    for (int t = 0; t < tokens; ++t) {
      const float* src_row = latents + std::size_t(t) * std::size_t(cfg_.dec_latent_dim);
      float* dst_row = host_in.data() + std::size_t(t) * std::size_t(cfg_.dec_latent_dim);
      for (int c_idx = 0; c_idx < cfg_.dec_latent_dim; ++c_idx) {
        dst_row[c_idx] = src_row[c_idx] * cfg_.latents_std[std::size_t(c_idx)] + cfg_.latents_mean[std::size_t(c_idx)];
      }
    }
    upload_src = host_in.data();
  }

  const kernels::Seq1d in_seq{dev_in, tokens, cfg_.dec_latent_dim, k_halo, 1};
  kernels::zero_seq1d_halos(in_seq, s);
  CUDA_CHECK(cudaMemcpyAsync(in_seq.at(0), upload_src, in_elems * sizeof(float), cudaMemcpyHostToDevice, s));

  float* p_x = buf_a;
  float* p_h = buf_b;
  float* p_g = buf_c;
  kernels::Seq1d x{p_x, tokens, cfg_.dec_channels, 0, 1};
  kernels::conv1d(in_seq, wbase + layout_.dec_stem.weight, wbase + layout_.dec_stem.bias,
                  {cfg_.dec_latent_dim, cfg_.dec_channels, 7, 1, 1, 3, 1, false, false}, x, ws.data, ws.bytes, s);

  int rows = tokens;
  int ch = cfg_.dec_channels;
  for (const DecBlock& blk : layout_.dec_blocks) {
    const kernels::Seq1d h{p_h, rows, ch, k_halo, 1};
    kernels::zero_seq1d_halos(h, s);
    kernels::snake1d(x, wbase + blk.alpha, h, s);

    const int next_ch = ch / 2;
    const kernels::Conv1dParams up_p{ch, next_ch, 2 * blk.stride, blk.stride, 1, (blk.stride + 1) / 2, 1, false, false};
    const int next_rows = up_p.transpose_out_rows(rows);
    const kernels::Seq1d x_up{p_g, next_rows, next_ch, 0, 1};
    kernels::conv_transpose1d(h, wbase + blk.up.weight, wbase + blk.up.bias, up_p, x_up, ws.data, ws.bytes, s);

    std::swap(p_x, p_g);
    x = x_up;
    rows = next_rows;
    ch = next_ch;

    const kernels::Seq1d h_res{p_h, rows, ch, k_halo, 1};
    const kernels::Seq1d g_res{p_g, rows, ch, 0, 1};
    kernels::zero_seq1d_halos(h_res, s);
    run_res_units(blk.units, wbase, x, h_res, g_res, ws, s);
  }

  const kernels::Seq1d h_end{p_h, rows, ch, k_halo, 1};
  kernels::zero_seq1d_halos(h_end, s);
  kernels::snake1d(x, wbase + layout_.dec_alpha, h_end, s);
  const kernels::Seq1d pcm_seq{dev_pcm, rows, cfg_.dec_out_channels, 0, 1};
  kernels::conv1d(h_end, wbase + layout_.dec_last.weight, wbase + layout_.dec_last.bias,
                  {ch, cfg_.dec_out_channels, 7, 1, 1, 3, 1, false, false}, pcm_seq, ws.data, ws.bytes, s);

  const std::size_t pcm_elems = std::size_t(rows) * std::size_t(cfg_.dec_out_channels);
  kernels::tanh_f32(dev_pcm, dev_pcm, pcm_elems, s);

  pcm_out.resize(pcm_elems);
  CUDA_CHECK(cudaMemcpyAsync(pcm_out.data(), dev_pcm, pcm_elems * sizeof(float), cudaMemcpyDeviceToHost, s));
  gpu::sync_download(s);
}

void DacVae::free_vram(cudaStream_t stream) {
  if (device_ < 0 || weights_arena_.capacity() == 0) return;
  gpu::DeviceGuard dev_guard(device_);
  gpu::drain_teardown(stream);
  weights_arena_.release();
}

std::vector<float> DacVae::prepend_mux_lead(const std::vector<float>& pcm_interleaved, int channels, int lead_samples,
                                            int target_samples) {
  H3_CHECK(channels >= 1 && lead_samples >= 0 && target_samples >= 0,
             "DacVae::prepend_mux_lead: invalid parameters");
  H3_CHECK(pcm_interleaved.size() % std::size_t(channels) == 0u,
             "DacVae::prepend_mux_lead: pcm size not divisible by channels");
  const std::size_t in_samples = pcm_interleaved.size() / std::size_t(channels);
  const std::size_t total_samples =
      target_samples > 0 ? std::size_t(target_samples) : (std::size_t(lead_samples) + in_samples);
  std::vector<float> out(total_samples * std::size_t(channels), 0.f);
  if (total_samples > std::size_t(lead_samples)) {
    const std::size_t copy_samples = std::min(in_samples, total_samples - std::size_t(lead_samples));
    std::memcpy(out.data() + std::size_t(lead_samples) * std::size_t(channels), pcm_interleaved.data(),
                copy_samples * std::size_t(channels) * sizeof(float));
  }
  return out;
}

}
