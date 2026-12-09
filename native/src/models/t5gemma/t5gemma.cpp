#include "models/t5gemma/t5gemma.h"

#include "core/cast.cuh"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/duty.h"
#include "core/log.h"
#include "core/math.h"
#include "core/parse.h"
#include "core/perf.h"
#include "kernels/attn/gqa_prefill.h"
#include "kernels/norm/norm.h"
#include "kernels/rope/rope.h"
#include "models/common/tokenizer.h"
#include "models/common/vram.h"
#include "nn/ctx.h"
#include "nn/linear.h"
#include "nn/norm.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <format>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace h3::t5gemma {
namespace {

namespace fs = std::filesystem;

constexpr std::size_t k_align_bytes = LayerTable::k_align_bytes;
constexpr int k_mlp_chunk_rows = 1024;

linear::Format linear_format_of(WeightPrecision precision) noexcept {
  return precision == WeightPrecision::int8 ? linear::Format::int8 : linear::Format::bf16;
}

LayerWeights dummy_layer_weights(const Config& cfg) noexcept {
  LayerWeights w{};
  w.q = {.rows = cfg.q_dim(), .cols = cfg.hidden};
  w.k = {.rows = cfg.kv_dim(), .cols = cfg.hidden};
  w.v = {.rows = cfg.kv_dim(), .cols = cfg.hidden};
  w.o = {.rows = cfg.hidden, .cols = cfg.q_dim()};
  w.gate = {.rows = cfg.ffn, .cols = cfg.hidden};
  w.up = {.rows = cfg.ffn, .cols = cfg.hidden};
  w.down = {.rows = cfg.hidden, .cols = cfg.ffn};
  return w;
}

void forward_layer(nn::Ctx& c, const Config& cfg, int layer_idx, linear::Format fmt, const LayerWeights& w,
                   nn::Tensor<__nv_bfloat16> h) {
  const int tokens = h.rows;
  {
    auto attn_sc = c.scope();
    auto attn_out = c.alloc<__nv_bfloat16>(tokens, cfg.q_dim());
    {
      auto qkv_sc = c.scope();
      auto q = c.alloc<__nv_bfloat16>(tokens, cfg.q_dim());
      auto k = c.alloc<__nv_bfloat16>(tokens, cfg.kv_dim());
      auto v = c.alloc<__nv_bfloat16>(tokens, cfg.kv_dim());
      {
        auto proj_sc = c.scope();
        auto normed = nn::RmsNorm<__nv_bfloat16, float>{w.pre_attn_norm, cfg.rms_eps}(c, h);
        const nn::Linear q_lin{.w = w.q, .format = fmt, .chunk_rows = 0};
        const nn::Linear k_lin{.w = w.k, .format = fmt, .chunk_rows = 0};
        const nn::Linear v_lin{.w = w.v, .format = fmt, .chunk_rows = 0};
        const nn::CodedTensor xq = q_lin.quantize(c, normed);
        q_lin.forward_coded(c, xq, q);
        k_lin.forward_coded(c, xq, k);
        v_lin.forward_coded(c, xq, v);
      }
      if (!c.is_measuring()) {
        kernels::rope::apply_neox(
            {.q = q.data,
             .k = k.data,
             .tokens = tokens,
             .q_heads = cfg.q_heads,
             .kv_heads = cfg.kv_heads,
             .q_row_stride = cfg.q_dim(),
             .k_row_stride = cfg.kv_dim(),
             .pos_offset = 0,
             .positions = nullptr,
             .pos_stride = 1,
             .params = {.theta = cfg.rope_theta, .head_dim = cfg.head_dim, .rotary_dim = cfg.head_dim}},
            c.stream);
        const int sw = cfg.window_for(layer_idx);
        kernels::gqa_prefill(
            {.q = q.data,
             .k = k.data,
             .v = v.data,
             .out = attn_out.data,
             .tokens = tokens,
             .kv_len = tokens,
             .pos0 = 0,
             .q_heads = cfg.q_heads,
             .kv_heads = cfg.kv_heads,
             .head_dim = cfg.head_dim,
             .attn_scale = cfg.attn_scale(),
             .causal = false,
             .window_size = sw > 0 ? (sw + 1) : 0,
             .softcap = cfg.attn_softcap},
            c.stream);
      }
    }
    auto o_out = nn::Linear{.w = w.o, .format = fmt, .chunk_rows = k_mlp_chunk_rows}(c, attn_out);
    auto post_attn = nn::RmsNorm<__nv_bfloat16, float>{w.post_attn_norm, cfg.rms_eps}(c, o_out);
    nn::add_inplace(c, h, post_attn);
  }

  const int step = std::min(tokens, k_mlp_chunk_rows);
  for (int begin = 0; begin < tokens; begin += step) {
    auto mlp_sc = c.scope();
    const int n = std::min(step, tokens - begin);
    auto h_slice = h.slice(begin, n);
    auto gate = c.alloc<__nv_bfloat16>(n, cfg.ffn);
    {
      auto up_sc = c.scope();
      auto up = c.alloc<__nv_bfloat16>(n, cfg.ffn);
      {
        auto in_sc = c.scope();
        auto normed = nn::RmsNorm<__nv_bfloat16, float>{w.pre_ffn_norm, cfg.rms_eps}(c, h_slice);
        const nn::Linear gate_lin{.w = w.gate, .format = fmt, .chunk_rows = 0};
        const nn::Linear up_lin{.w = w.up, .format = fmt, .chunk_rows = 0};
        const nn::CodedTensor xq = gate_lin.quantize(c, normed);
        gate_lin.forward_coded(c, xq, gate);
        up_lin.forward_coded(c, xq, up);
      }
      if (!c.is_measuring()) norm::geglu_tanh(gate.data, up.data, gate.data, gate.numel(), c.stream);
    }
    auto down_out = nn::Linear{.w = w.down, .format = fmt, .chunk_rows = 0}(c, gate);
    auto post_ffn = nn::RmsNorm<__nv_bfloat16, float>{w.post_ffn_norm, cfg.rms_eps}(c, down_out);
    nn::add_inplace(c, h_slice, post_ffn);
  }
}

void measure_encode(nn::Ctx& ctx, const Config& cfg, WeightPrecision precision, int tokens) {
  auto sc = ctx.scope();
  auto h = ctx.alloc<__nv_bfloat16>(tokens, cfg.hidden);
  forward_layer(ctx, cfg, 0, linear_format_of(precision), dummy_layer_weights(cfg), h);
  nn::RmsNorm<__nv_bfloat16, float>{nullptr, cfg.rms_eps}.forward(ctx, h, {nullptr, tokens, cfg.hidden});
}

std::unique_ptr<text_encoder::Tokenizer> try_open_tokenizer(const fs::path& checkpoint, const fs::path& explicit_path) {
  if (!explicit_path.empty()) return std::make_unique<text_encoder::Tokenizer>(explicit_path);
  std::error_code ec;
  const fs::path dir = fs::is_directory(checkpoint, ec) ? checkpoint : checkpoint.parent_path();
  if (fs::is_regular_file(dir / "tokenizer.json", ec) || fs::is_regular_file(dir / "vocab.json", ec))
    return std::make_unique<text_encoder::Tokenizer>(dir);
  return nullptr;
}

}

Encoder::~Encoder() noexcept { free_vram(nullptr); }

Encoder::Encoder(Encoder&& other) noexcept
    : host_(std::move(other.host_)),
      tokenizer_(std::move(other.tokenizer_)),
      device_(other.device_),
      vram_budget_bytes_(other.vram_budget_bytes_),
      resident_layers_(std::exchange(other.resident_layers_, 0)),
      ring_slots_(std::exchange(other.ring_slots_, 0)),
      has_gpu_weights_(std::exchange(other.has_gpu_weights_, false)),
      weights_arena_(std::move(other.weights_arena_)),
      scratch_arena_(std::move(other.scratch_arena_)),
      uploader_(std::move(other.uploader_)) {}

Encoder& Encoder::operator=(Encoder&& other) noexcept {
  if (this != &other) {
    free_vram(nullptr);
    host_ = std::move(other.host_);
    tokenizer_ = std::move(other.tokenizer_);
    device_ = other.device_;
    vram_budget_bytes_ = other.vram_budget_bytes_;
    resident_layers_ = std::exchange(other.resident_layers_, 0);
    ring_slots_ = std::exchange(other.ring_slots_, 0);
    has_gpu_weights_ = std::exchange(other.has_gpu_weights_, false);
    weights_arena_ = std::move(other.weights_arena_);
    scratch_arena_ = std::move(other.scratch_arena_);
    uploader_ = std::move(other.uploader_);
  }
  return *this;
}

Encoder Encoder::open(const std::filesystem::path& checkpoint, const OpenOptions& opts) {
  Encoder enc;
  enc.device_ = opts.device;
  if (enc.device_ < 0) CUDA_CHECK(cudaGetDevice(&enc.device_));
  enc.vram_budget_bytes_ = opts.vram_budget_bytes;
  enc.host_ = load_weights(checkpoint, opts.precision, opts.allow_pin, opts.spill_dir);
  enc.tokenizer_ = try_open_tokenizer(checkpoint, opts.tokenizer_path);
  return enc;
}

std::size_t Encoder::scratch_bytes(int tokens) const {
  H3_CHECK(host_.cfg.layers > 0, "t5gemma::scratch_bytes: encoder not opened");
  if (tokens <= 0) return 0;
  nn::Ctx m = nn::Ctx::measure();
  measure_encode(m, host_.cfg, host_.precision, tokens);
  return m.total_bytes();
}

void Encoder::set_vram_budget(std::size_t bytes, cudaStream_t stream) {
  if (bytes == vram_budget_bytes_) return;
  vram_budget_bytes_ = bytes;
  if (!has_gpu_weights_ && weights_arena_.capacity() == 0) return;
  gpu::DeviceGuard dev_guard(device_);
  if (has_gpu_weights_) gpu::sync_setup(stream);
  if (uploader_) uploader_->drain();
  weights_arena_.release();
  resident_layers_ = 0;
  ring_slots_ = 0;
  has_gpu_weights_ = false;
}

void Encoder::free_vram(cudaStream_t stream) noexcept {
  gpu::NothrowDeviceGuard dev_guard(device_);
  if (stream) gpu::drain_teardown(stream);
  if (uploader_) {
    uploader_->drain();
    uploader_->release_gpu();
  }
  scratch_arena_.release();
  weights_arena_.release();
  resident_layers_ = 0;
  ring_slots_ = 0;
  has_gpu_weights_ = false;
}

void Encoder::ensure_device_weights(std::size_t scratch_need_bytes, cudaStream_t stream) {
  const Config& cfg = host_.cfg;
  const std::size_t slot_bytes = host_.slot_bytes();
  const std::size_t final_norm_bytes = round_up(std::size_t(cfg.hidden) * sizeof(float), k_align_bytes);
  const std::size_t cap_bytes = vram_budget_bytes_ > 0 ? vram_budget_bytes_ : parse::default_vram_budget_bytes();
  const std::size_t owned_bytes = weights_arena_.capacity() + scratch_arena_.capacity();
  const std::size_t fixed_bytes = vram::sat_add(final_norm_bytes, scratch_need_bytes);
  const std::size_t avail = vram::usable_bytes_or_fallback(device_, owned_bytes, cap_bytes, fixed_bytes);
  std::array<std::size_t, k_max_layers> block_bytes{};
  const int n = std::clamp(cfg.layers, 0, k_max_layers);
  std::fill_n(block_bytes.begin(), n, slot_bytes);
  const vram::RingPlan plan = vram::pick_ring_plan(
      avail, std::span<const std::size_t>(block_bytes.data(), static_cast<std::size_t>(n)), slot_bytes, 22.0, 1.0);

  if (has_gpu_weights_ && plan.resident_layers == resident_layers_ && plan.ring_slots == ring_slots_) return;

  if (has_gpu_weights_) gpu::sync_setup(stream);
  has_gpu_weights_ = false;
  resident_layers_ = 0;
  ring_slots_ = 0;
  if (!uploader_) uploader_ = std::make_unique<PinnedUploader>("t5gemma_upload");

  const std::size_t need_bytes =
      final_norm_bytes + std::size_t(plan.resident_layers + plan.ring_slots) * slot_bytes;
  if (weights_arena_.capacity() != need_bytes) weights_arena_.resize(need_bytes);

  uploader_->upload(weights_arena_.at(0), host_.final_norm.data(),
                    host_.final_norm.size() * sizeof(float), stream);

  std::byte* const resident_base = weights_arena_.at(final_norm_bytes);
  for (int layer = 0; layer < plan.resident_layers; ++layer) {
    std::byte* const dst = resident_base + std::size_t(layer) * slot_bytes;
    const ByteSource src = host_.store.source(layer);
    if (host_.is_pinned() && !src.file) {
      CUDA_CHECK(cudaMemcpyAsync(dst, src.ptr(), src.bytes, cudaMemcpyHostToDevice, stream));
    } else {
      uploader_->upload(dst, src, stream);
    }
  }

  resident_layers_ = plan.resident_layers;
  ring_slots_ = plan.ring_slots;
  has_gpu_weights_ = true;

  if (resident_layers_ < cfg.layers) {
    perf::state().note("t5gemma_ring_stream", "vram_budget_streamed");
    log("[tela:perf]",
        std::format("event=t5gemma_residency resident={}/{} ring_slots={} slot_mb={:.1f}", resident_layers_,
                    cfg.layers, ring_slots_, static_cast<double>(slot_bytes) / 1048576.0));
  }
}

void Encoder::gather_embeds(std::span<const std::int32_t> token_ids, std::vector<__nv_bfloat16>& dst) const {
  const EmbedTable& emb = host_.embed;
  const int hidden = emb.hidden;
  const float scale = __bfloat162float(host_.cfg.embed_scale_bf16());
  dst.resize(token_ids.size() * static_cast<std::size_t>(hidden));

  std::ifstream in(emb.shard_path, std::ios::binary);
  H3_CHECK(static_cast<bool>(in), "t5gemma: cannot open " + emb.shard_path.string());

  const std::size_t elem_bytes = (emb.dtype == Dtype::f32)  ? sizeof(float)
                                 : (emb.dtype == Dtype::i8) ? sizeof(std::int8_t)
                                                            : sizeof(__nv_bfloat16);
  const std::size_t row_bytes = static_cast<std::size_t>(hidden) * elem_bytes;
  std::vector<std::byte> raw(row_bytes);

  for (std::size_t t = 0; t < token_ids.size(); ++t) {
    const std::int32_t id = token_ids[t];
    H3_CHECK(id >= 0 && static_cast<std::size_t>(id) < emb.vocab_rows,
               "t5gemma: token id " + std::to_string(id) + " out of vocab range");
    const std::uint64_t pos =
        static_cast<std::uint64_t>(emb.offset_bytes) + static_cast<std::uint64_t>(id) * row_bytes;
    in.seekg(static_cast<std::streamoff>(pos));
    in.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(row_bytes));
    H3_CHECK(static_cast<bool>(in), "t5gemma: failed reading embed_tokens row");

    __nv_bfloat16* out_row = dst.data() + t * static_cast<std::size_t>(hidden);
    auto scale_copy = [&](const auto* src, float s) {
      for (int c = 0; c < hidden; ++c) out_row[c] = from_f32<__nv_bfloat16>(to_f32(src[c]) * s);
    };
    if (emb.dtype == Dtype::bf16) {
      scale_copy(reinterpret_cast<const __nv_bfloat16*>(raw.data()), scale);
    } else if (emb.dtype == Dtype::f16) {
      scale_copy(reinterpret_cast<const __half*>(raw.data()), scale);
    } else if (emb.dtype == Dtype::f32) {
      scale_copy(reinterpret_cast<const float*>(raw.data()), scale);
    } else {
      const auto* src = reinterpret_cast<const std::int8_t*>(raw.data());
      const float row_scale = emb.scales[static_cast<std::size_t>(id)] * scale;
      for (int c = 0; c < hidden; ++c) out_row[c] = from_f32<__nv_bfloat16>(static_cast<float>(src[c]) * row_scale);
    }
  }
}

void Encoder::encode_ready(nn::Ctx& ctx, std::span<const std::int32_t> token_ids, __nv_bfloat16* out_dev,
                           cudaStream_t stream) {
  const Config& cfg = host_.cfg;
  const int tokens = static_cast<int>(token_ids.size());
  const linear::Format fmt = linear_format_of(host_.precision);

  std::vector<__nv_bfloat16> host_embeds;
  gather_embeds(token_ids, host_embeds);

  auto sc = ctx.scope();
  auto h = ctx.alloc<__nv_bfloat16>(tokens, cfg.hidden);
  uploader_->upload(h.data, host_embeds.data(), h.bytes(), stream);

  const std::size_t slot_bytes = host_.slot_bytes();
  const std::size_t final_norm_bytes = round_up(std::size_t(cfg.hidden) * sizeof(float), k_align_bytes);
  const auto* final_norm_dev = reinterpret_cast<const float*>(weights_arena_.at(0));
  std::byte* const resident_base = weights_arena_.at(final_norm_bytes);

  gpu::PaceWindow pace_window;
  if (resident_layers_ < cfg.layers) {
    std::byte* const ring_base = weights_arena_.at(final_norm_bytes + std::size_t(resident_layers_) * slot_bytes);
    Pieces tail_pieces;
    tail_pieces.slot_bytes = slot_bytes;
    tail_pieces.copies.assign(host_.pieces.copies.begin() + resident_layers_, host_.pieces.copies.end());
    PinnedUploader* ring_uploader = host_.is_pinned() ? nullptr : uploader_.get();
    Ring ring(tail_pieces, ring_slots_, ring_base, stream, ring_uploader);
    ring.prefetch();
    for (int layer = 0; layer < resident_layers_; ++layer) {
      std::byte* slot = resident_base + std::size_t(layer) * slot_bytes;
      forward_layer(ctx, cfg, layer, fmt, layer_at(slot, host_.precision, cfg), h);
      gpu::pace(stream);
    }
    for (int layer = resident_layers_; layer < cfg.layers; ++layer) {
      auto guard = ring.lease(layer - resident_layers_);
      std::byte* slot = ring_base + (guard.ptr - ring_base);
      forward_layer(ctx, cfg, layer, fmt, layer_at(slot, host_.precision, cfg), h);
      guard.release();
      gpu::pace(stream);
    }
  } else {
    for (int layer = 0; layer < cfg.layers; ++layer) {
      std::byte* slot = resident_base + std::size_t(layer) * slot_bytes;
      forward_layer(ctx, cfg, layer, fmt, layer_at(slot, host_.precision, cfg), h);
      gpu::pace(stream);
    }
  }

  nn::RmsNorm<__nv_bfloat16, float>{final_norm_dev, cfg.rms_eps}.forward(ctx, h, {out_dev, tokens, cfg.hidden});
}

void Encoder::encode(nn::Ctx& ctx, std::span<const std::int32_t> token_ids, __nv_bfloat16* out_dev,
                     cudaStream_t stream) {
  const Config& cfg = host_.cfg;
  H3_CHECK(cfg.layers > 0, "t5gemma::encode: encoder not opened");
  if (token_ids.empty()) return;
  const int tokens = static_cast<int>(token_ids.size());

  if (ctx.is_measuring()) {
    measure_encode(ctx, cfg, host_.precision, tokens);
    return;
  }

  H3_CHECK(out_dev != nullptr, "t5gemma::encode: null out_dev");
  const cudaStream_t run_stream = stream ? stream : ctx.stream;
  H3_CHECK(ctx.stream == nullptr || stream == nullptr || ctx.stream == stream,
             "t5gemma::encode: ctx.stream disagrees with stream");

  gpu::DeviceGuard dev_guard(device_);
  perf::Range nvtx_range("t5gemma_encode");
  const cudaStream_t prev_stream = ctx.stream;
  ScopeGuard restore_stream{[&] { ctx.stream = prev_stream; }};
  ctx.stream = run_stream;

  ensure_device_weights(scratch_arena_.capacity(), run_stream);
  encode_ready(ctx, token_ids, out_dev, run_stream);
}

std::vector<__nv_bfloat16> Encoder::encode_text(std::string_view text, cudaStream_t stream, std::size_t max_tokens,
                                                std::vector<std::int32_t>* out_token_ids) {
  H3_CHECK(tokenizer_ != nullptr, "t5gemma::encode_text: tokenizer not loaded");
  const std::vector<std::int32_t> ids = tokenizer_->encode(text, max_tokens);
  if (out_token_ids) *out_token_ids = ids;
  if (ids.empty()) return {};

  gpu::DeviceGuard dev_guard(device_);
  perf::Range nvtx_range("t5gemma_encode");
  const int tokens = static_cast<int>(ids.size());
  const std::size_t out_elems = static_cast<std::size_t>(tokens) * static_cast<std::size_t>(host_.cfg.hidden);
  const std::size_t out_bytes = round_up(out_elems * sizeof(__nv_bfloat16), k_align_bytes);
  const std::size_t work_bytes = scratch_bytes(tokens);
  const std::size_t total_bytes = out_bytes + work_bytes;
  if (vram_budget_bytes_ > 0 && scratch_arena_.capacity() > total_bytes) {
    gpu::sync_setup(stream);
    scratch_arena_.resize(total_bytes);
  }
  ensure_device_weights(std::max(total_bytes, scratch_arena_.capacity()), stream);
  if (scratch_arena_.capacity() < total_bytes) scratch_arena_.resize(total_bytes);

  auto* out_dev = reinterpret_cast<__nv_bfloat16*>(scratch_arena_.at(0));
  nn::Ctx ctx = nn::Ctx::over(scratch_arena_.at(out_bytes), work_bytes, stream);
  encode_ready(ctx, ids, out_dev, stream);

  std::vector<__nv_bfloat16> out(out_elems);
  uploader_->download(out.data(), out_dev, out_elems * sizeof(__nv_bfloat16), stream);
  return out;
}

}
