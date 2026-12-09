#include "models/t5gemma/t5gemma.h"

#include "core/cast.cuh"
#include "core/check.h"
#include "core/log.h"
#include "core/math.h"
#include "core/os.h"

#include <cuda_fp16.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace h3::t5gemma {
namespace {

namespace fs = std::filesystem;

constexpr std::size_t k_align_bytes = LayerTable::k_align_bytes;
constexpr int k_convrot_group = 256;
constexpr int k_quant_threads = 12;

template <class T>
void read_json_value(const nlohmann::json& obj, const char* key, T& dst) {
  if (!obj.contains(key)) return;
  const auto& val = obj[key];
  if constexpr (std::is_integral_v<T>) {
    if (val.is_number_integer()) dst = val.get<T>();
  } else {
    if (val.is_number()) dst = val.get<T>();
  }
}

void parse_layer_types(const nlohmann::json& enc, const fs::path& json_path, Config& cfg) {
  if (!enc.contains("layer_types") || !enc["layer_types"].is_array()) return;
  const auto& types = enc["layer_types"];
  H3_CHECK(static_cast<int>(types.size()) == cfg.layers,
             json_path.string() + ": encoder.layer_types length mismatch");
  std::uint64_t mask = 0;
  for (int i = 0; i < cfg.layers; ++i) {
    H3_CHECK(types[static_cast<std::size_t>(i)].is_string(),
               json_path.string() + ": encoder.layer_types entry must be string");
    const std::string kind = types[static_cast<std::size_t>(i)].get<std::string>();
    const bool is_swa = (kind == "sliding_attention");
    H3_CHECK(is_swa || kind == "full_attention",
               json_path.string() + ": unsupported encoder layer_type '" + kind + "'");
    if (i < k_max_layers && is_swa) mask |= (1ULL << i);
  }
  cfg.sliding_layer_mask = mask;
}

void apply_encoder_json(const fs::path& json_path, Config& cfg, int q_rows, int kv_rows) {
  std::error_code ec;
  if (json_path.empty() || !fs::is_regular_file(json_path, ec)) return;
  std::ifstream in(json_path, std::ios::binary);
  if (!in) return;
  const nlohmann::json root = nlohmann::json::parse(in);
  if (!root.is_object()) return;

  const nlohmann::json& enc =
      (root.contains("encoder") && root["encoder"].is_object()) ? root["encoder"] : root;
  read_json_value(enc, "head_dim", cfg.head_dim);
  read_json_value(enc, "rms_norm_eps", cfg.rms_eps);
  read_json_value(enc, "rope_theta", cfg.rope_theta);
  if (enc.contains("rope_parameters") && enc["rope_parameters"].is_object())
    read_json_value(enc["rope_parameters"], "rope_theta", cfg.rope_theta);
  if (enc.contains("sliding_window") && enc["sliding_window"].is_null()) cfg.sliding_window = 0;
  else read_json_value(enc, "sliding_window", cfg.sliding_window);
  if (enc.contains("attn_logit_softcapping") && enc["attn_logit_softcapping"].is_null()) cfg.attn_softcap = 0.0f;
  else read_json_value(enc, "attn_logit_softcapping", cfg.attn_softcap);
  read_json_value(enc, "query_pre_attn_scalar", cfg.query_pre_attn_scalar);
  parse_layer_types(enc, json_path, cfg);

  int j_hidden = cfg.hidden, j_ffn = cfg.ffn, j_layers = cfg.layers, j_vocab = cfg.vocab;
  read_json_value(enc, "hidden_size", j_hidden);
  read_json_value(enc, "intermediate_size", j_ffn);
  read_json_value(enc, "num_hidden_layers", j_layers);
  read_json_value(enc, "vocab_size", j_vocab);
  H3_CHECK(j_hidden == cfg.hidden && j_ffn == cfg.ffn && j_layers == cfg.layers && j_vocab == cfg.vocab,
             json_path.string() + ": encoder config dimensions mismatch safetensors weights");

  if (enc.contains("num_attention_heads") && enc["num_attention_heads"].is_number_integer()) {
    const int j_qh = enc["num_attention_heads"].get<int>();
    H3_CHECK(j_qh > 0 && j_qh * cfg.head_dim == q_rows,
               json_path.string() + ": num_attention_heads mismatch safetensors q_proj");
  }
  if (enc.contains("num_key_value_heads") && enc["num_key_value_heads"].is_number_integer()) {
    const int j_kvh = enc["num_key_value_heads"].get<int>();
    H3_CHECK(j_kvh > 0 && j_kvh * cfg.head_dim == kv_rows,
               json_path.string() + ": num_key_value_heads mismatch safetensors k_proj");
  }
}

void validate_config(const Config& cfg, int q_rows, int kv_rows) {
  H3_CHECK(cfg.layers > 0 && cfg.layers <= k_max_layers,
             "t5gemma: encoder layer count must be in [1, " + std::to_string(k_max_layers) + "]");
  H3_CHECK(cfg.vocab > 0 && cfg.hidden > 0 && (cfg.hidden % 16) == 0,
             "t5gemma: hidden must be a positive multiple of 16");
  H3_CHECK(cfg.head_dim == k_head_dim,
             "t5gemma: unsupported head_dim " + std::to_string(cfg.head_dim) + " (expected 256)");
  H3_CHECK(cfg.q_heads > 0 && cfg.kv_heads > 0 && (cfg.q_heads % cfg.kv_heads) == 0 &&
                 q_rows == cfg.q_dim() && kv_rows == cfg.kv_dim(),
             "t5gemma: invalid GQA head configuration");
  H3_CHECK(cfg.ffn > 0 && (cfg.ffn % 8) == 0, "t5gemma: ffn must be a positive multiple of 8");
  H3_CHECK(cfg.sliding_window >= 0, "t5gemma: negative sliding_window");
  H3_CHECK(std::isfinite(cfg.rms_eps) && cfg.rms_eps > 0.0f, "t5gemma: invalid rms_eps");
  H3_CHECK(std::isfinite(cfg.rope_theta) && cfg.rope_theta > 1.0f, "t5gemma: invalid rope_theta");
  H3_CHECK(std::isfinite(cfg.attn_softcap) && cfg.attn_softcap >= 0.0f, "t5gemma: invalid attn_softcap");
  H3_CHECK(std::isfinite(cfg.query_pre_attn_scalar) && cfg.query_pre_attn_scalar > 0.0f,
             "t5gemma: invalid query_pre_attn_scalar");
}

LayerWeights walk_layer_layout(std::byte* base, WeightPrecision precision, const Config& cfg,
                               std::size_t& out_bytes) {
  std::size_t cursor = 0;
  auto place = [&](std::size_t bytes) -> std::byte* {
    cursor = round_up(cursor, k_align_bytes);
    std::byte* ptr = base ? (base + cursor) : nullptr;
    cursor += bytes;
    return ptr;
  };
  auto place_linear = [&](int rows, int cols) -> linear::Weight {
    linear::Weight w{};
    w.rows = rows;
    w.cols = cols;
    const std::size_t elem_bytes = (precision == WeightPrecision::bf16) ? sizeof(__nv_bfloat16) : sizeof(std::int8_t);
    w.codes = place(std::size_t(rows) * std::size_t(cols) * elem_bytes);
    if (precision == WeightPrecision::int8) {
      w.scale = reinterpret_cast<float*>(place(std::size_t(rows) * sizeof(float)));
    }
    return w;
  };
  auto place_norm = [&]() -> float* {
    return reinterpret_cast<float*>(place(std::size_t(cfg.hidden) * sizeof(float)));
  };

  LayerWeights l{};
  l.q = place_linear(cfg.q_dim(), cfg.hidden);
  l.k = place_linear(cfg.kv_dim(), cfg.hidden);
  l.v = place_linear(cfg.kv_dim(), cfg.hidden);
  l.o = place_linear(cfg.hidden, cfg.q_dim());
  l.gate = place_linear(cfg.ffn, cfg.hidden);
  l.up = place_linear(cfg.ffn, cfg.hidden);
  l.down = place_linear(cfg.hidden, cfg.ffn);
  l.pre_attn_norm = place_norm();
  l.post_attn_norm = place_norm();
  l.pre_ffn_norm = place_norm();
  l.post_ffn_norm = place_norm();
  out_bytes = round_up(cursor, k_align_bytes);
  return l;
}

void convrot_256(float (&v)[k_convrot_group]) noexcept {
  constexpr int k_strides[4] = {64, 16, 4, 1};
  for (int stride : k_strides) {
    const int step = stride * 4;
    for (int base = 0; base < k_convrot_group; base += step) {
      for (int k = 0; k < stride; ++k) {
        const int i0 = base + k;
        const float a0 = v[i0];
        const float a1 = v[i0 + stride];
        const float a2 = v[i0 + 2 * stride];
        const float a3 = v[i0 + 3 * stride];
        const float s = (a0 + a1) + (a2 + a3);
        v[i0] = s - 2.0f * a3;
        v[i0 + stride] = s - 2.0f * a2;
        v[i0 + 2 * stride] = s - 2.0f * a1;
        v[i0 + 3 * stride] = s - 2.0f * a0;
      }
    }
  }
  for (float& x : v) x *= 0.0625f;
}

void load_f32_block(Dtype dtype, const std::byte* row_ptr, int col0, float (&dst)[k_convrot_group]) noexcept {
  if (dtype == Dtype::bf16) {
    const auto* src = reinterpret_cast<const __nv_bfloat16*>(row_ptr) + col0;
    for (int i = 0; i < k_convrot_group; ++i) dst[i] = to_f32(src[i]);
  } else if (dtype == Dtype::f16) {
    const auto* src = reinterpret_cast<const __half*>(row_ptr) + col0;
    for (int i = 0; i < k_convrot_group; ++i) dst[i] = to_f32(src[i]);
  } else {
    const auto* src = reinterpret_cast<const float*>(row_ptr) + col0;
    std::memcpy(dst, src, k_convrot_group * sizeof(float));
  }
}

void quantize_rows_convrot(Dtype dtype, const std::byte* src_data, std::int8_t* dst_codes, float* dst_scale,
                           int row_begin, int row_end, int cols, std::vector<float>& rot_buf) {
  const std::size_t elem_bytes = (dtype == Dtype::f32) ? sizeof(float) : sizeof(__nv_bfloat16);
  const int groups = cols / k_convrot_group;
  rot_buf.resize(static_cast<std::size_t>(cols));
  for (int r = row_begin; r < row_end; ++r) {
    const std::byte* row_ptr = src_data + std::size_t(r) * std::size_t(cols) * elem_bytes;
    float peak = 0.0f;
    for (int g = 0; g < groups; ++g) {
      float blk[k_convrot_group];
      load_f32_block(dtype, row_ptr, g * k_convrot_group, blk);
      convrot_256(blk);
      float* dst_g = rot_buf.data() + std::size_t(g) * k_convrot_group;
      for (int i = 0; i < k_convrot_group; ++i) {
        dst_g[i] = blk[i];
        peak = std::max(peak, std::fabs(blk[i]));
      }
    }
    const float top = std::max(peak, 1e-30f);
    dst_scale[r] = top / 127.0f;
    const float inv = 127.0f / top;
    std::int8_t* out_row = dst_codes + std::size_t(r) * std::size_t(cols);
    for (int c = 0; c < cols; ++c) {
      const long q = std::clamp(std::lrintf(rot_buf[static_cast<std::size_t>(c)] * inv), -127L, 127L);
      out_row[c] = static_cast<std::int8_t>(q);
    }
  }
}

struct QuantJob {
  Dtype dtype = Dtype::bf16;
  const std::byte* src = nullptr;
  std::int8_t* codes = nullptr;
  float* scale = nullptr;
  int rows = 0;
  int cols = 0;
};

void run_quant_jobs(const std::vector<QuantJob>& jobs) {
  struct Slice {
    const QuantJob* job = nullptr;
    int begin = 0;
    int end = 0;
  };
  std::vector<Slice> slices;
  for (const QuantJob& j : jobs) {
    for (int r = 0; r < j.rows; r += 256) slices.push_back({&j, r, std::min(j.rows, r + 256)});
  }
  if (slices.empty()) return;
  const int hw = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
  const int workers = std::min<int>({k_quant_threads, hw, static_cast<int>(slices.size())});
  std::atomic<std::size_t> cursor{0};
  std::vector<std::jthread> pool;
  pool.reserve(static_cast<std::size_t>(workers));
  for (int t = 0; t < workers; ++t) {
    pool.emplace_back([&] {
      std::vector<float> rot_buf;
      for (std::size_t idx; (idx = cursor.fetch_add(1, std::memory_order_relaxed)) < slices.size();) {
        const Slice& sl = slices[idx];
        quantize_rows_convrot(sl.job->dtype, sl.job->src, sl.job->codes, sl.job->scale, sl.begin, sl.end,
                              sl.job->cols, rot_buf);
      }
    });
  }
}

void load_folded_norm(const Safetensors& st, std::string_view name, float* dst, int hidden) {
  expect_float(st, name, {hidden});
  read_into(st, name, dst, static_cast<std::size_t>(hidden));
  for (int c = 0; c < hidden; ++c) dst[c] += 1.0f;
}

nlohmann::json parse_comfy_quant(const Safetensors& st, const std::string& base) {
  const std::string cq_key = base + ".comfy_quant";
  if (!st.has(cq_key)) return {};
  const TensorView& cq = st.at(cq_key);
  const auto* p = reinterpret_cast<const char*>(cq.data);
  return nlohmann::json::parse(p, p + cq.bytes, nullptr, false);
}

void queue_linear(const Safetensors& st, const std::string& base, const linear::Weight& dst,
                  WeightPrecision precision, std::vector<HostCopy>& copies, std::vector<QuantJob>& qjobs) {
  const std::string wname = base + ".weight";
  const TensorView& wv = st.at(wname);
  if (precision == WeightPrecision::bf16) {
    queue_or_convert<__nv_bfloat16>(st, wname, {dst.rows, dst.cols}, static_cast<__nv_bfloat16*>(dst.codes), copies);
    return;
  }
  if (wv.dtype == Dtype::i8) {
    const nlohmann::json cq = parse_comfy_quant(st, base);
    const bool ok_convrot = cq.is_object() && cq.contains("convrot") && cq["convrot"].is_boolean() &&
                            cq["convrot"].get<bool>() && cq.contains("convrot_groupsize") &&
                            cq["convrot_groupsize"].is_number_integer() &&
                            cq["convrot_groupsize"].get<int>() == k_convrot_group;
    H3_CHECK(ok_convrot, st.path().string() + ": " + base +
                               ".comfy_quant must specify convrot=true and convrot_groupsize=256 for INT8 weights");
    expect_tensor(st, wname, Dtype::i8, {dst.rows, dst.cols});
    copies.push_back({dst.codes, st.slice(wv)});
    const std::string sname = base + ".weight_scale";
    const TensorView& sv = st.at(sname);
    const bool valid_scale = sv.dtype == Dtype::f32 &&
                             ((sv.shape.size() == 1 && sv.shape[0] == dst.rows) ||
                              (sv.shape.size() == 2 && sv.shape[0] == dst.rows && sv.shape[1] == 1));
    H3_CHECK(valid_scale, st.path().string() + ": " + sname + " must be F32 [rows] or [rows, 1]");
    copies.push_back({dst.scale, st.slice(sv)});
    return;
  }
  expect_float(st, wname, {dst.rows, dst.cols});
  qjobs.push_back({wv.dtype, wv.data, static_cast<std::int8_t*>(dst.codes), dst.scale, dst.rows, dst.cols});
}

EmbedTable read_embed_table(const Safetensors& st, const Config& cfg) {
  const std::string base = std::string(k_encoder_prefix) + "embed_tokens";
  const TensorView& tv = st.at(base + ".weight");
  const bool ok_dtype = is_float_dtype(tv.dtype) || tv.dtype == Dtype::i8;
  H3_CHECK(ok_dtype && tv.shape.size() == 2 && tv.shape[0] == cfg.vocab && tv.shape[1] == cfg.hidden,
             st.path().string() + ": invalid embed_tokens.weight dtype or shape");
  const ByteSource sl = st.slice(tv);
  H3_CHECK(sl.file != nullptr, st.path().string() + ": embed_tokens.weight not backed by file");
  EmbedTable out;
  out.dtype = tv.dtype;
  out.shard_path = sl.file->path();
  out.offset_bytes = sl.offset_bytes;
  out.vocab_rows = static_cast<std::size_t>(tv.shape[0]);
  out.hidden = cfg.hidden;
  if (tv.dtype == Dtype::i8) {
    const nlohmann::json cq = parse_comfy_quant(st, base);
    const bool is_convrot = cq.is_object() && cq.contains("convrot") && cq["convrot"].is_boolean() &&
                            cq["convrot"].get<bool>();
    H3_CHECK(!is_convrot, st.path().string() + ": convrot-rotated embed_tokens is unsupported");
    const TensorView& sv = st.at(base + ".weight_scale");
    const bool is_scalar = sv.dtype == Dtype::f32 && sv.bytes == sizeof(float) &&
                           (sv.shape.empty() || (sv.shape.size() == 1 && sv.shape[0] == 1) ||
                            (sv.shape.size() == 2 && sv.shape[0] == 1 && sv.shape[1] == 1));
    const bool is_per_row = sv.dtype == Dtype::f32 &&
                            ((sv.shape.size() == 1 && static_cast<std::size_t>(sv.shape[0]) == out.vocab_rows) ||
                             (sv.shape.size() == 2 && static_cast<std::size_t>(sv.shape[0]) == out.vocab_rows &&
                              sv.shape[1] == 1));
    H3_CHECK(is_scalar || is_per_row, st.path().string() + ": invalid embed_tokens.weight_scale");
    if (is_scalar) {
      float s = 0.0f;
      std::memcpy(&s, sv.data, sizeof(s));
      out.scales.assign(out.vocab_rows, s);
    } else {
      out.scales.resize(out.vocab_rows);
      std::memcpy(out.scales.data(), sv.data, out.vocab_rows * sizeof(float));
    }
  }
  return out;
}

void validate_precision_dims(WeightPrecision precision, const Config& cfg) {
  if (precision != WeightPrecision::int8) return;
  H3_CHECK((cfg.hidden % k_convrot_group) == 0 && (cfg.q_dim() % k_convrot_group) == 0 &&
                 (cfg.ffn % k_convrot_group) == 0 && (cfg.kv_dim() % 8) == 0,
             "t5gemma: INT8 precision requires hidden, q_dim, and ffn to be multiples of 256");
}

}

bool is_checkpoint(const Safetensors& st) noexcept {
  const std::string pre(k_encoder_prefix);
  return st.has(pre + "embed_tokens.weight") &&
         st.has(pre + "layers.0.pre_self_attn_layernorm.weight") &&
         st.has(pre + "layers.0.pre_feedforward_layernorm.weight");
}

Config Config::load(const Safetensors& st, const std::filesystem::path& config_json) {
  H3_CHECK(is_checkpoint(st),
             st.path().string() + ": not a T5Gemma encoder checkpoint (missing model.encoder.* tensors)");
  const std::string pre(k_encoder_prefix);
  const std::string p0 = pre + "layers.0.";

  Config cfg{};
  while (st.has(pre + "layers." + std::to_string(cfg.layers) + ".pre_self_attn_layernorm.weight")) ++cfg.layers;

  const TensorView& emb = st.at(pre + "embed_tokens.weight");
  H3_CHECK(emb.shape.size() == 2, st.path().string() + ": embed_tokens.weight must be rank 2");
  cfg.vocab = static_cast<int>(emb.shape[0]);
  cfg.hidden = static_cast<int>(emb.shape[1]);

  const TensorView& qv = st.at(p0 + "self_attn.q_proj.weight");
  const TensorView& kv = st.at(p0 + "self_attn.k_proj.weight");
  const TensorView& gv = st.at(p0 + "mlp.gate_proj.weight");
  H3_CHECK(qv.shape.size() == 2 && kv.shape.size() == 2 && gv.shape.size() == 2,
             st.path().string() + ": layer 0 linear weights must be rank 2");
  H3_CHECK(qv.shape[1] == cfg.hidden && kv.shape[1] == cfg.hidden && gv.shape[1] == cfg.hidden,
             st.path().string() + ": layer 0 projection cols mismatch hidden_size");
  const int q_rows = static_cast<int>(qv.shape[0]);
  const int kv_rows = static_cast<int>(kv.shape[0]);
  cfg.ffn = static_cast<int>(gv.shape[0]);

  const fs::path json_path = config_json.empty() ? (st.config_dir() / "config.json") : config_json;
  apply_encoder_json(json_path, cfg, q_rows, kv_rows);

  if (cfg.head_dim > 0) {
    cfg.q_heads = q_rows / cfg.head_dim;
    cfg.kv_heads = kv_rows / cfg.head_dim;
  }
  validate_config(cfg, q_rows, kv_rows);
  return cfg;
}

Config Config::load(const Safetensors& st) { return Config::load(st, {}); }

std::size_t layer_slot_bytes(WeightPrecision precision, const Config& cfg) {
  std::size_t bytes = 0;
  (void)walk_layer_layout(nullptr, precision, cfg, bytes);
  return bytes;
}

LayerWeights layer_at(std::byte* slot, WeightPrecision precision, const Config& cfg) {
  std::size_t bytes = 0;
  return walk_layer_layout(slot, precision, cfg, bytes);
}

HostWeights load_weights(const std::filesystem::path& checkpoint, WeightPrecision precision, bool allow_pin,
                         const std::filesystem::path& spill_dir) {
  const auto t0 = std::chrono::steady_clock::now();
  Safetensors st(checkpoint, k_encoder_prefix);
  const Config cfg = Config::load(st);
  validate_precision_dims(precision, cfg);

  HostWeights host;
  host.cfg = cfg;
  host.precision = precision;
  host.embed = read_embed_table(st, cfg);
  host.final_norm.resize(static_cast<std::size_t>(cfg.hidden));
  load_folded_norm(st, std::string(k_encoder_prefix) + "norm.weight", host.final_norm.data(), cfg.hidden);

  const std::size_t slot_bytes = layer_slot_bytes(precision, cfg);
  host.store = LayerTable::open(slot_bytes, cfg.layers, spill_dir);

  PinnedUploader loader("t5gemma_load");
  std::vector<HostCopy> copies;
  std::vector<QuantJob> qjobs;
  for (int layer = 0; layer < cfg.layers; ++layer) {
    std::byte* dst_slot = host.store.stage(layer);
    const LayerWeights lw = layer_at(dst_slot, precision, cfg);
    const std::string p = std::string(k_encoder_prefix) + "layers." + std::to_string(layer) + ".";
    copies.clear();
    qjobs.clear();
    queue_linear(st, p + "self_attn.q_proj", lw.q, precision, copies, qjobs);
    queue_linear(st, p + "self_attn.k_proj", lw.k, precision, copies, qjobs);
    queue_linear(st, p + "self_attn.v_proj", lw.v, precision, copies, qjobs);
    queue_linear(st, p + "self_attn.o_proj", lw.o, precision, copies, qjobs);
    queue_linear(st, p + "mlp.gate_proj", lw.gate, precision, copies, qjobs);
    queue_linear(st, p + "mlp.up_proj", lw.up, precision, copies, qjobs);
    queue_linear(st, p + "mlp.down_proj", lw.down, precision, copies, qjobs);
    if (!copies.empty()) loader.read_host_batch(copies);
    if (!qjobs.empty()) run_quant_jobs(qjobs);
    load_folded_norm(st, p + "pre_self_attn_layernorm.weight", lw.pre_attn_norm, cfg.hidden);
    load_folded_norm(st, p + "post_self_attn_layernorm.weight", lw.post_attn_norm, cfg.hidden);
    load_folded_norm(st, p + "pre_feedforward_layernorm.weight", lw.pre_ffn_norm, cfg.hidden);
    load_folded_norm(st, p + "post_feedforward_layernorm.weight", lw.post_ffn_norm, cfg.hidden);
    host.store.commit(layer);
    if ((host.store.spilled() || !qjobs.empty()) && ((layer + 1) % 4 == 0)) st.drop_pages();
  }
  st.drop_pages();
  if (allow_pin && !host.store.spilled() && !host.store.pin(0, "t5gemma_weights_unpinned")) {
    log("[tela:perf]", "event=t5gemma_pin_fallback reason=host_pin_unavailable impact=pageable_stream");
  }
  host.pieces = host.store.pieces();

  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const char* host_kind = host.store.spilled() ? "spill" : (host.is_pinned() ? "pinned" : "pageable");
  log("t5gemma",
      std::format("precision={} layers={} hidden={} host={} gb={:.2f} slot_mb={:.1f} load_s={:.2f}",
                  precision == WeightPrecision::int8 ? "int8" : "bf16", cfg.layers, cfg.hidden, host_kind,
                  static_cast<double>(host.store.total_bytes()) / 1e9,
                  static_cast<double>(slot_bytes) / 1048576.0, sec));
  return host;
}

}
