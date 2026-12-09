#include "models/vidu_s3/wav2vec.h"

#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/math.h"
#include "core/os.h"
#include "core/safetensors.h"
#include "kernels/conv/conv1d.h"
#include "kernels/flash/flash.h"
#include "kernels/linear/blas.h"
#include "kernels/norm/norm.h"
#include "models/common/resample.h"
#include "nn/flash.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace h3::vidu_s3 {

namespace {

constexpr std::size_t k_workspace_bytes = std::size_t(32) << 20;
constexpr std::size_t k_align_bytes = 256;
constexpr std::uint32_t k_gemm_align_bytes = 16;
constexpr float k_group_norm_eps = 1e-5f;
constexpr double k_feat_norm_eps = 1e-7;

std::pair<std::filesystem::path, std::filesystem::path> resolve_w2v_assets(const std::filesystem::path& dir_or_file) {
  std::error_code ec;
  if (std::filesystem::is_regular_file(dir_or_file, ec)) {
    return {dir_or_file.parent_path(), dir_or_file};
  }
  if (std::filesystem::is_directory(dir_or_file, ec)) {
    const auto weights = dir_or_file / "model.safetensors";
    H3_CHECK(std::filesystem::is_regular_file(weights, ec),
               "Wav2Vec2::load: model.safetensors not found in " + dir_or_file.string());
    return {dir_or_file, weights};
  }
  throw std::runtime_error("Wav2Vec2::load: path does not exist: " + dir_or_file.string());
}

void read_int_array(const nlohmann::json& j, const char* key, std::vector<int>& out, std::vector<int> fallback) {
  if (!j.contains(key)) {
    out = std::move(fallback);
    return;
  }
  H3_CHECK(j[key].is_array() && !j[key].empty(), std::string("Wav2Vec2::load: invalid ") + key);
  out.clear();
  for (const auto& v : j[key]) {
    H3_CHECK(v.is_number_integer(), std::string("Wav2Vec2::load: non-integer in ") + key);
    const int iv = v.get<int>();
    H3_CHECK(iv > 0, std::string("Wav2Vec2::load: non-positive value in ") + key);
    out.push_back(iv);
  }
}

Wav2VecConfig parse_w2v_config(const std::filesystem::path& dir) {
  Wav2VecConfig cfg{};
  const auto cfg_path = dir / "config.json";
  std::ifstream in(cfg_path, std::ios::binary);
  H3_CHECK(bool(in), "Wav2Vec2::load: missing config.json at " + cfg_path.string());
  const nlohmann::json j = nlohmann::json::parse(in);
  H3_CHECK(j.is_object(), "Wav2Vec2::load: config.json root must be an object");

  cfg.hidden_size = j.value("hidden_size", 768);
  cfg.num_hidden_layers = j.value("num_hidden_layers", 12);
  cfg.num_attention_heads = j.value("num_attention_heads", 12);
  cfg.intermediate_size = j.value("intermediate_size", 3072);
  cfg.conv_bias = j.value("conv_bias", false);
  const std::string fe_norm = j.value("feat_extract_norm", std::string("group"));
  H3_CHECK(fe_norm == "group" || fe_norm == "layer", "Wav2Vec2::load: unsupported feat_extract_norm: " + fe_norm);
  cfg.feat_extract_norm_is_layer = (fe_norm == "layer");
  cfg.num_conv_pos_embeddings = j.value("num_conv_pos_embeddings", 128);
  cfg.num_conv_pos_embedding_groups = j.value("num_conv_pos_embedding_groups", 16);
  cfg.layer_norm_eps = j.value("layer_norm_eps", 1e-5f);
  cfg.do_stable_layer_norm = j.value("do_stable_layer_norm", false);

  read_int_array(j, "conv_dim", cfg.conv_dim, {512, 512, 512, 512, 512, 512, 512});
  read_int_array(j, "conv_kernel", cfg.conv_kernel, {10, 3, 3, 3, 3, 2, 2});
  read_int_array(j, "conv_stride", cfg.conv_stride, {5, 2, 2, 2, 2, 2, 2});

  const auto pre_path = dir / "preprocessor_config.json";
  std::ifstream pre_in(pre_path, std::ios::binary);
  if (pre_in) {
    const nlohmann::json pj = nlohmann::json::parse(pre_in);
    if (pj.is_object()) cfg.do_normalize = pj.value("do_normalize", true);
  }

  H3_CHECK(cfg.hidden_size > 0 && cfg.num_hidden_layers > 0 && cfg.num_attention_heads > 0 &&
                 cfg.intermediate_size > 0,
             "Wav2Vec2::load: invalid transformer dimensions");
  H3_CHECK((cfg.hidden_size % cfg.num_attention_heads) == 0,
             "Wav2Vec2::load: hidden_size not divisible by num_attention_heads");
  const int head_dim = cfg.hidden_size / cfg.num_attention_heads;
  H3_CHECK(head_dim == 64 || head_dim == 72 || head_dim == 128,
             "Wav2Vec2::load: unsupported head_dim " + std::to_string(head_dim));
  H3_CHECK(cfg.conv_dim.size() == cfg.conv_kernel.size() && cfg.conv_dim.size() == cfg.conv_stride.size(),
             "Wav2Vec2::load: conv_dim/conv_kernel/conv_stride size mismatch");
  H3_CHECK(cfg.num_conv_pos_embeddings > 0 && cfg.num_conv_pos_embedding_groups > 0 &&
                 (cfg.hidden_size % cfg.num_conv_pos_embedding_groups) == 0,
             "Wav2Vec2::load: invalid pos_conv_embed config");
  H3_CHECK(std::isfinite(cfg.layer_norm_eps) && cfg.layer_norm_eps > 0.f, "Wav2Vec2::load: invalid layer_norm_eps");
  return cfg;
}

class W2vPacker {
 public:
  explicit W2vPacker(const Safetensors& st) : st_(st) {}

  std::size_t reserve_bytes(std::size_t bytes) {
    const std::size_t off = buf_.size();
    buf_.resize(off + round_up(bytes, k_align_bytes), std::byte{0});
    return off;
  }

  std::size_t read_f32(const std::string& name, std::initializer_list<std::int64_t> shape) {
    expect_float(st_, name, shape);
    std::size_t elems = 1;
    for (std::int64_t d : shape) elems *= std::size_t(d);
    const std::size_t off = reserve_bytes(elems * sizeof(float));
    read_into(st_, name, reinterpret_cast<float*>(buf_.data() + off), elems);
    return off;
  }

  std::size_t read_bf16(const std::string& name, std::initializer_list<std::int64_t> shape) {
    expect_float(st_, name, shape);
    std::size_t elems = 1;
    for (std::int64_t d : shape) elems *= std::size_t(d);
    const std::size_t off = reserve_bytes(elems * sizeof(__nv_bfloat16));
    read_into(st_, name, reinterpret_cast<__nv_bfloat16*>(buf_.data() + off), elems);
    return off;
  }

  std::size_t read_conv_f32(const std::string& name, int out_ch, int in_g, int kernel) {
    expect_float(st_, name, {out_ch, in_g, kernel});
    const std::size_t elems = std::size_t(out_ch) * std::size_t(in_g) * std::size_t(kernel);
    std::vector<float> raw(elems);
    read_into(st_, name, raw.data(), elems);
    const std::size_t off = reserve_bytes(elems * sizeof(float));
    kernels::pack_conv1d_weight(raw.data(), reinterpret_cast<float*>(buf_.data() + off), out_ch, in_g, kernel, false);
    return off;
  }

  std::size_t read_pos_conv_f32(const std::string& prefix, int hidden, int groups, int kernel) {
    const int in_g = hidden / groups;
    const std::size_t elems = std::size_t(hidden) * std::size_t(in_g) * std::size_t(kernel);
    std::vector<float> raw(elems);

    const std::string orig0 = prefix + ".parametrizations.weight.original0";
    const std::string orig1 = prefix + ".parametrizations.weight.original1";
    const std::string wg = prefix + ".weight_g";
    const std::string wv = prefix + ".weight_v";
    const bool has_orig = st_.has(orig0) && st_.has(orig1);
    if (has_orig || (st_.has(wg) && st_.has(wv))) {
      const std::string& g_key = has_orig ? orig0 : wg;
      const std::string& v_key = has_orig ? orig1 : wv;
      expect_float(st_, g_key, {1, 1, kernel});
      expect_float(st_, v_key, {hidden, in_g, kernel});
      std::vector<float> g(static_cast<std::size_t>(kernel)), v(elems);
      read_into(st_, g_key, g.data(), g.size());
      read_into(st_, v_key, v.data(), v.size());
      kernels::weight_norm_fold(g.data(), v.data(), hidden, in_g, kernel, 2, raw.data());
    } else {
      const std::string plain = prefix + ".weight";
      expect_float(st_, plain, {hidden, in_g, kernel});
      read_into(st_, plain, raw.data(), elems);
    }

    const std::size_t off = reserve_bytes(elems * sizeof(float));
    kernels::pack_conv1d_weight(raw.data(), reinterpret_cast<float*>(buf_.data() + off), hidden, in_g, kernel, false);
    return off;
  }

  std::size_t read_qkv_bf16(const std::string& pfx, int hidden, bool is_bias) {
    const std::size_t part = is_bias ? std::size_t(hidden) : (std::size_t(hidden) * std::size_t(hidden));
    const std::size_t off = reserve_bytes(3u * part * sizeof(__nv_bfloat16));
    auto* dst = reinterpret_cast<__nv_bfloat16*>(buf_.data() + off);
    const char* names[3] = {"q_proj", "k_proj", "v_proj"};
    for (int i = 0; i < 3; ++i) {
      const std::string key = pfx + names[i] + (is_bias ? ".bias" : ".weight");
      if (is_bias) expect_float(st_, key, {hidden});
      else expect_float(st_, key, {hidden, hidden});
      read_into(st_, key, dst + std::size_t(i) * part, part);
    }
    return off;
  }

  std::vector<std::byte> take() { return std::move(buf_); }

 private:
  const Safetensors& st_;
  std::vector<std::byte> buf_;
};

std::vector<float> preprocess_audio(const float* pcm, int samples, int rate, int channels, int target_len,
                                    const Wav2VecConfig& cfg) {
  std::vector<float> mono_buf;
  const float* mono_ptr = pcm;
  if (channels == 2) {
    mono_buf.resize(std::size_t(samples));
    for (int i = 0; i < samples; ++i) {
      mono_buf[std::size_t(i)] = 0.5f * (pcm[std::size_t(i) * 2u] + pcm[std::size_t(i) * 2u + 1u]);
    }
    mono_ptr = mono_buf.data();
  }

  std::vector<float> audio;
  if (rate != Wav2Vec2::k_sample_rate) {
    media::ResampledAudio r =
        media::resample_polyphase(mono_ptr, samples, 1, rate, 1, Wav2Vec2::k_sample_rate);
    audio = std::move(r.samples);
  } else {
    audio.assign(mono_ptr, mono_ptr + samples);
  }

  const int padded = Wav2Vec2::padded_audio_len(int(audio.size()), target_len, cfg.conv_kernel, cfg.conv_stride);
  if (padded > int(audio.size())) audio.resize(std::size_t(padded), 0.f);
  H3_CHECK(!audio.empty(), "Wav2Vec2::encode: empty preprocessed audio");

  if (cfg.do_normalize) {
    double sum = 0.0;
    for (float v : audio) sum += double(v);
    const double mean = sum / double(audio.size());
    double var_sum = 0.0;
    for (float v : audio) {
      const double d = double(v) - mean;
      var_sum += d * d;
    }
    const double inv_std = 1.0 / std::sqrt(var_sum / double(audio.size()) + k_feat_norm_eps);
    for (float& v : audio) v = float((double(v) - mean) * inv_std);
  }
  return audio;
}

void gemm_bf16(const __nv_bfloat16* w, const __nv_bfloat16* x, __nv_bfloat16* y, const __nv_bfloat16* bias, int m,
               int n, int k, const nn::Workspace& ws, cudaStream_t stream) {
  linear::DenseGemm g{};
  g.w = w;
  g.x = x;
  g.y = y;
  g.bias = bias;
  g.m = m;
  g.n = n;
  g.k = k;
  g.ab_type = CUDA_R_16BF;
  g.cd_type = CUDA_R_16BF;
  g.compute = CUBLAS_COMPUTE_32F;
  g.min_align = k_gemm_align_bytes;
  g.workspace = ws.data;
  g.workspace_bytes = ws.bytes;
  linear::dense_gemm(g, stream);
}

}

void Wav2Vec2::release_arena_nothrow() noexcept {
  if (device_ >= 0 && weights_arena_.capacity() > 0) {
    gpu::NothrowDeviceGuard dev_guard(device_);
    weights_arena_.release();
  }
}

Wav2Vec2::~Wav2Vec2() noexcept { release_arena_nothrow(); }

Wav2Vec2::Wav2Vec2(Wav2Vec2&& other) noexcept
    : device_(std::exchange(other.device_, -1)),
      cfg_(std::move(other.cfg_)),
      layout_(std::move(other.layout_)),
      weights_arena_(std::move(other.weights_arena_)) {}

Wav2Vec2& Wav2Vec2::operator=(Wav2Vec2&& other) noexcept {
  if (this != &other) {
    release_arena_nothrow();
    device_ = std::exchange(other.device_, -1);
    cfg_ = std::move(other.cfg_);
    layout_ = std::move(other.layout_);
    weights_arena_ = std::move(other.weights_arena_);
  }
  return *this;
}

std::unique_ptr<Wav2Vec2> Wav2Vec2::load(const std::filesystem::path& dir_or_file, cudaStream_t stream) {
  const auto [dir, weights_path] = resolve_w2v_assets(dir_or_file);
  Wav2VecConfig cfg = parse_w2v_config(dir);
  const Safetensors st(weights_path);

  const std::string pfx = st.has("wav2vec2.feature_extractor.conv_layers.0.conv.weight") ? "wav2vec2." : "";
  W2vPacker pack(st);
  Layout layout{};

  const std::size_t n_conv = cfg.conv_dim.size();
  layout.conv_layers.resize(n_conv);
  for (std::size_t i = 0; i < n_conv; ++i) {
    const int in_ch = (i == 0) ? 1 : cfg.conv_dim[i - 1];
    const int out_ch = cfg.conv_dim[i];
    const int k = cfg.conv_kernel[i];
    const int s = cfg.conv_stride[i];
    const std::string lp = pfx + "feature_extractor.conv_layers." + std::to_string(i) + ".";
    ConvLayer& cl = layout.conv_layers[i];
    cl.in_ch = in_ch;
    cl.out_ch = out_ch;
    cl.kernel = k;
    cl.stride = s;
    cl.weight = pack.read_conv_f32(lp + "conv.weight", out_ch, in_ch, k);
    if (cfg.conv_bias || st.has(lp + "conv.bias")) cl.bias = pack.read_f32(lp + "conv.bias", {out_ch});
    if (cfg.feat_extract_norm_is_layer || i == 0) {
      cl.norm_w = pack.read_f32(lp + "layer_norm.weight", {out_ch});
      cl.norm_b = pack.read_f32(lp + "layer_norm.bias", {out_ch});
    }
  }

  const int feat_dim = cfg.conv_dim.back();
  const int hidden = cfg.hidden_size;
  const int inter = cfg.intermediate_size;
  layout.fp_ln_w = pack.read_f32(pfx + "feature_projection.layer_norm.weight", {feat_dim});
  layout.fp_ln_b = pack.read_f32(pfx + "feature_projection.layer_norm.bias", {feat_dim});
  layout.fp_proj_w = pack.read_f32(pfx + "feature_projection.projection.weight", {hidden, feat_dim});
  layout.fp_proj_b = pack.read_f32(pfx + "feature_projection.projection.bias", {hidden});

  layout.pos_conv_w = pack.read_pos_conv_f32(pfx + "encoder.pos_conv_embed.conv", hidden,
                                             cfg.num_conv_pos_embedding_groups, cfg.num_conv_pos_embeddings);
  layout.pos_conv_b = pack.read_f32(pfx + "encoder.pos_conv_embed.conv.bias", {hidden});
  layout.enc_ln_w = pack.read_f32(pfx + "encoder.layer_norm.weight", {hidden});
  layout.enc_ln_b = pack.read_f32(pfx + "encoder.layer_norm.bias", {hidden});

  layout.layers.resize(std::size_t(cfg.num_hidden_layers));
  for (int l = 0; l < cfg.num_hidden_layers; ++l) {
    const std::string lp = pfx + "encoder.layers." + std::to_string(l) + ".";
    EncoderLayer& el = layout.layers[std::size_t(l)];
    el.qkv_w = pack.read_qkv_bf16(lp + "attention.", hidden, false);
    el.qkv_b = pack.read_qkv_bf16(lp + "attention.", hidden, true);
    el.out_proj_w = pack.read_bf16(lp + "attention.out_proj.weight", {hidden, hidden});
    el.out_proj_b = pack.read_bf16(lp + "attention.out_proj.bias", {hidden});
    el.ln_w = pack.read_f32(lp + "layer_norm.weight", {hidden});
    el.ln_b = pack.read_f32(lp + "layer_norm.bias", {hidden});
    el.fc1_w = pack.read_bf16(lp + "feed_forward.intermediate_dense.weight", {inter, hidden});
    el.fc1_b = pack.read_bf16(lp + "feed_forward.intermediate_dense.bias", {inter});
    el.fc2_w = pack.read_bf16(lp + "feed_forward.output_dense.weight", {hidden, inter});
    el.fc2_b = pack.read_bf16(lp + "feed_forward.output_dense.bias", {hidden});
    el.final_ln_w = pack.read_f32(lp + "final_layer_norm.weight", {hidden});
    el.final_ln_b = pack.read_f32(lp + "final_layer_norm.bias", {hidden});
  }

  const std::vector<std::byte> host = pack.take();
  layout.weight_bytes = host.size();

  st.advise_dontneed();
  os::trim_working_set();

  auto model = std::make_unique<Wav2Vec2>();
  CUDA_CHECK(cudaGetDevice(&model->device_));
  gpu::DeviceGuard dev_guard(model->device_);
  model->cfg_ = std::move(cfg);
  model->layout_ = std::move(layout);
  model->weights_arena_.resize(model->layout_.weight_bytes);
  CUDA_CHECK(cudaMemcpyAsync(model->weights_arena_.at(0), host.data(), model->layout_.weight_bytes,
                             cudaMemcpyHostToDevice, stream));
  gpu::sync_setup(stream);
  return model;
}

int Wav2Vec2::target_tokens(int samples, int rate) noexcept {
  if (samples <= 0 || rate <= 0) return 0;
  return std::max(1, int(std::llround(std::nearbyint(double(samples) / double(rate) * double(k_token_rate)))));
}

int Wav2Vec2::feature_output_len(int num_samples, std::span<const int> kernels,
                                 std::span<const int> strides) noexcept {
  if (num_samples <= 0 || kernels.empty() || kernels.size() != strides.size()) return 0;
  int len = num_samples;
  for (std::size_t i = 0; i < kernels.size(); ++i) {
    if (kernels[i] <= 0 || strides[i] <= 0 || len < kernels[i]) return 0;
    len = (len - kernels[i]) / strides[i] + 1;
  }
  return std::max(len, 0);
}

int Wav2Vec2::padded_audio_len(int num_samples, int target_len, std::span<const int> kernels,
                               std::span<const int> strides) {
  H3_CHECK(num_samples >= 0 && target_len >= 0, "Wav2Vec2::padded_audio_len: negative length");
  H3_CHECK(!kernels.empty() && kernels.size() == strides.size(),
             "Wav2Vec2::padded_audio_len: kernels and strides must be non-empty and same size");
  constexpr std::int64_t k_max_int = (std::numeric_limits<int>::max)();
  std::int64_t stride_prod = 1;
  for (std::size_t i = 0; i < kernels.size(); ++i) {
    H3_CHECK(kernels[i] > 0 && strides[i] > 0, "Wav2Vec2::padded_audio_len: kernel and stride must be positive");
    H3_CHECK(stride_prod <= k_max_int / strides[i], "Wav2Vec2::padded_audio_len: stride product overflow");
    stride_prod *= strides[i];
  }
  if (target_len == 0) return num_samples;
  const int cur = feature_output_len(num_samples, kernels, strides);
  if (cur >= target_len) return num_samples;

  std::int64_t lo = num_samples;
  const std::int64_t delta = std::int64_t(target_len - cur);
  std::int64_t step = (delta > k_max_int / stride_prod) ? (k_max_int - lo) : (delta * stride_prod);
  std::int64_t hi = std::min(k_max_int, lo + step);
  while (feature_output_len(int(hi), kernels, strides) < target_len) {
    H3_CHECK(hi < k_max_int, "Wav2Vec2::padded_audio_len: target_len exceeds int range");
    lo = hi;
    const std::int64_t rem = k_max_int - hi;
    step = (step <= rem / 2) ? (step * 2) : rem;
    hi += step;
  }
  while (lo + 1 < hi) {
    const std::int64_t mid = lo + (hi - lo) / 2;
    if (feature_output_len(int(mid), kernels, strides) >= target_len) hi = mid;
    else lo = mid;
  }
  return int(hi);
}

std::size_t Wav2Vec2::scratch_bytes(int samples, int rate) const {
  H3_CHECK(loaded(), "Wav2Vec2::scratch_bytes: model weights not loaded");
  H3_CHECK(samples > 0 && rate > 0, "Wav2Vec2::scratch_bytes: samples and rate must be positive");
  nn::Ctx m = nn::Ctx::measure();
  encode(m, nullptr, samples, rate, 1, nullptr, nullptr, nullptr);
  return m.total_bytes();
}

void Wav2Vec2::encode(nn::Ctx& c, const float* pcm, int samples, int rate, int channels, __nv_bfloat16* out_dev,
                      int* out_tokens, cudaStream_t stream) const {
  H3_CHECK(loaded(), "Wav2Vec2::encode: model weights not loaded");
  H3_CHECK(samples > 0 && rate > 0 && (channels == 1 || channels == 2),
             "Wav2Vec2::encode: invalid samples, rate, or channels");
  const int target_len = target_tokens(samples, rate);
  if (out_tokens) *out_tokens = target_len;
  const cudaStream_t s = stream ? stream : c.stream;

  const int resampled_len = (rate == k_sample_rate)
                                ? samples
                                : int(div_up(std::int64_t(samples) * k_sample_rate, rate));
  const int padded_len = padded_audio_len(resampled_len, target_len, cfg_.conv_kernel, cfg_.conv_stride);
  const int seq_len = feature_output_len(padded_len, cfg_.conv_kernel, cfg_.conv_stride);
  H3_CHECK(seq_len >= target_len, "Wav2Vec2::encode: feature length shorter than target_len");

  const int hidden = cfg_.hidden_size;
  const int inter = cfg_.intermediate_size;
  const int heads = cfg_.num_attention_heads;
  const int head_dim = hidden / heads;

  std::size_t max_cnn_floats = std::size_t(padded_len);
  int cur_r = padded_len;
  for (std::size_t i = 0; i < cfg_.conv_dim.size(); ++i) {
    cur_r = (cur_r - cfg_.conv_kernel[i]) / cfg_.conv_stride[i] + 1;
    max_cnn_floats = std::max(max_cnn_floats, std::size_t(cur_r) * std::size_t(cfg_.conv_dim[i]));
  }
  max_cnn_floats = std::max(max_cnn_floats, std::size_t(seq_len) * std::size_t(hidden));

  auto outer = c.scope();
  const nn::Workspace ws = c.alloc_ws(k_workspace_bytes);
  auto h_cur = c.alloc<__nv_bfloat16>(seq_len, hidden);

  auto f32_at = [&](std::size_t off) -> const float* {
    return off == k_no_offset ? nullptr : reinterpret_cast<const float*>(weights_arena_.at(off));
  };
  auto bf16_at = [&](std::size_t off) -> const __nv_bfloat16* {
    return off == k_no_offset ? nullptr : reinterpret_cast<const __nv_bfloat16*>(weights_arena_.at(off));
  };

  {
    auto cnn_scope = c.scope();
    auto* buf_a = static_cast<float*>(c.alloc_ws(max_cnn_floats * sizeof(float)).data);
    auto* buf_b = static_cast<float*>(c.alloc_ws(max_cnn_floats * sizeof(float)).data);
    auto* h_f32 = static_cast<float*>(c.alloc_ws(std::size_t(seq_len) * std::size_t(hidden) * sizeof(float)).data);
    auto* pos_out = static_cast<float*>(c.alloc_ws(std::size_t(seq_len) * std::size_t(hidden) * sizeof(float)).data);

    if (!c.is_measuring()) {
      H3_CHECK(pcm != nullptr && out_dev != nullptr, "Wav2Vec2::encode: null pcm or out_dev");
      gpu::DeviceGuard dev_guard(device_);

      const std::vector<float> audio = preprocess_audio(pcm, samples, rate, channels, target_len, cfg_);
      H3_CHECK(int(audio.size()) == padded_len, "Wav2Vec2::encode: preprocessed audio length mismatch");
      CUDA_CHECK(cudaMemcpyAsync(buf_a, audio.data(), audio.size() * sizeof(float), cudaMemcpyHostToDevice, s));
      gpu::sync_setup(s);

      float* cur = buf_a;
      float* nxt = buf_b;
      int rows = padded_len;
      for (std::size_t i = 0; i < layout_.conv_layers.size(); ++i) {
        const ConvLayer& cl = layout_.conv_layers[i];
        const int next_rows = (rows - cl.kernel) / cl.stride + 1;
        const kernels::Conv1dParams cp{cl.in_ch, cl.out_ch, cl.kernel, cl.stride, 1, 0, 1, false, false};
        kernels::conv1d({cur, rows, cl.in_ch, 0, 1}, f32_at(cl.weight), f32_at(cl.bias), cp,
                        {nxt, next_rows, cl.out_ch, 0, 1}, ws.data, ws.bytes, s);
        if (cfg_.feat_extract_norm_is_layer) {
          norm::layer_norm(nxt, f32_at(cl.norm_w), f32_at(cl.norm_b), next_rows, cl.out_ch, k_group_norm_eps, nxt, s);
        } else if (i == 0) {
          kernels::group_norm_1d_f32(nxt, f32_at(cl.norm_w), f32_at(cl.norm_b), next_rows, cl.out_ch, cl.out_ch,
                                     k_group_norm_eps, nxt, s);
        }
        norm::gelu_exact(nxt, std::size_t(next_rows) * std::size_t(cl.out_ch), s);
        std::swap(cur, nxt);
        rows = next_rows;
      }

      const int feat_dim = cfg_.conv_dim.back();
      norm::layer_norm(cur, f32_at(layout_.fp_ln_w), f32_at(layout_.fp_ln_b), seq_len, feat_dim, cfg_.layer_norm_eps,
                       nxt, s);
      linear::DenseGemm fp_g{};
      fp_g.w = f32_at(layout_.fp_proj_w);
      fp_g.x = nxt;
      fp_g.y = h_f32;
      fp_g.bias = f32_at(layout_.fp_proj_b);
      fp_g.m = seq_len;
      fp_g.n = hidden;
      fp_g.k = feat_dim;
      fp_g.min_align = k_gemm_align_bytes;
      fp_g.workspace = ws.data;
      fp_g.workspace_bytes = ws.bytes;
      linear::dense_gemm(fp_g, s);

      const kernels::Conv1dParams pos_p{hidden, hidden, cfg_.num_conv_pos_embeddings, 1, 1,
                                        cfg_.num_conv_pos_embeddings / 2, cfg_.num_conv_pos_embedding_groups, false,
                                        false};
      kernels::conv1d({h_f32, seq_len, hidden, 0, 1}, f32_at(layout_.pos_conv_w), f32_at(layout_.pos_conv_b), pos_p,
                      {pos_out, seq_len, hidden, 0, 1}, ws.data, ws.bytes, s);
      norm::gelu_exact(pos_out, std::size_t(seq_len) * std::size_t(hidden), s);
      norm::f32_to_bf16(h_f32, h_cur.data, std::size_t(seq_len) * std::size_t(hidden), s);
      norm::add_f32_to_bf16(h_cur.data, pos_out, std::size_t(seq_len) * std::size_t(hidden), s);
    }
  }

  auto xfm_scope = c.scope();
  auto h_alt = c.alloc<__nv_bfloat16>(seq_len, hidden);
  auto qkv = c.alloc<__nv_bfloat16>(seq_len, 3 * hidden);
  auto attn_out = c.alloc<__nv_bfloat16>(seq_len, hidden);
  auto ff = c.alloc<__nv_bfloat16>(seq_len, inter);
  if (c.is_measuring()) return;

  gpu::DeviceGuard dev_guard(device_);
  if (!cfg_.do_stable_layer_norm) {
    norm::layer_norm(h_cur.data, f32_at(layout_.enc_ln_w), f32_at(layout_.enc_ln_b), seq_len, hidden,
                     cfg_.layer_norm_eps, h_alt.data, s);
    std::swap(h_cur, h_alt);
  }

  for (const EncoderLayer& el : layout_.layers) {
    const auto* attn_in = h_cur.data;
    if (cfg_.do_stable_layer_norm) {
      norm::layer_norm(h_cur.data, f32_at(el.ln_w), f32_at(el.ln_b), seq_len, hidden, cfg_.layer_norm_eps,
                       h_alt.data, s);
      attn_in = h_alt.data;
    }
    gemm_bf16(bf16_at(el.qkv_w), attn_in, qkv.data, bf16_at(el.qkv_b), seq_len, 3 * hidden, hidden, ws, s);
    flash::attend(nn::packed_qkv(qkv, attn_out, heads, heads, head_dim), s);
    gemm_bf16(bf16_at(el.out_proj_w), attn_out.data, h_alt.data, bf16_at(el.out_proj_b), seq_len, hidden, hidden, ws,
              s);
    norm::add_inplace(h_cur.data, h_alt.data, std::size_t(seq_len) * std::size_t(hidden), s);

    const auto* ff_in = h_cur.data;
    if (!cfg_.do_stable_layer_norm) {
      norm::layer_norm(h_cur.data, f32_at(el.ln_w), f32_at(el.ln_b), seq_len, hidden, cfg_.layer_norm_eps,
                       h_alt.data, s);
      std::swap(h_cur, h_alt);
      ff_in = h_cur.data;
    } else {
      norm::layer_norm(h_cur.data, f32_at(el.final_ln_w), f32_at(el.final_ln_b), seq_len, hidden,
                       cfg_.layer_norm_eps, h_alt.data, s);
      ff_in = h_alt.data;
    }
    gemm_bf16(bf16_at(el.fc1_w), ff_in, ff.data, bf16_at(el.fc1_b), seq_len, inter, hidden, ws, s);
    norm::gelu_exact(ff.data, std::size_t(seq_len) * std::size_t(inter), s);
    gemm_bf16(bf16_at(el.fc2_w), ff.data, h_alt.data, bf16_at(el.fc2_b), seq_len, hidden, inter, ws, s);
    norm::add_inplace(h_cur.data, h_alt.data, std::size_t(seq_len) * std::size_t(hidden), s);
    if (!cfg_.do_stable_layer_norm) {
      norm::layer_norm(h_cur.data, f32_at(el.final_ln_w), f32_at(el.final_ln_b), seq_len, hidden,
                       cfg_.layer_norm_eps, h_alt.data, s);
      std::swap(h_cur, h_alt);
    }
  }

  if (cfg_.do_stable_layer_norm) {
    norm::layer_norm(h_cur.data, f32_at(layout_.enc_ln_w), f32_at(layout_.enc_ln_b), seq_len, hidden,
                     cfg_.layer_norm_eps, h_alt.data, s);
    std::swap(h_cur, h_alt);
  }

  CUDA_CHECK(cudaMemcpyAsync(out_dev, h_cur.data,
                             std::size_t(target_len) * std::size_t(hidden) * sizeof(__nv_bfloat16),
                             cudaMemcpyDeviceToDevice, s));
}

void Wav2Vec2::free_vram(cudaStream_t stream) {
  if (device_ < 0 || weights_arena_.capacity() == 0) return;
  gpu::DeviceGuard dev_guard(device_);
  gpu::drain_teardown(stream);
  weights_arena_.release();
}

}
