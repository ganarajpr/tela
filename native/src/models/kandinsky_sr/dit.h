#pragma once

#include "core/arena.h"
#include "core/heap.h"
#include "core/safetensors.h"
#include "gpu/profile.h"
#include "models/common/graph.h"
#include "models/kandinsky_sr/config.h"
#include "nn/ctx.h"
#include "nn/linear.h"
#include "nn/tensor.h"
#include "plan/plan.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

namespace h3::models::kandinsky_sr {

struct StepModView {
  const float* shift1 = nullptr;
  const float* scale1 = nullptr;
  const float* gate1 = nullptr;
  const float* shift2 = nullptr;
  const float* scale2 = nullptr;
  const float* gate2 = nullptr;
  const float* xattn_bias = nullptr;
};

struct BlockWeights {
  nn::Linear qkv{};
  nn::Linear q{};
  nn::Linear k{};
  nn::Linear v{};
  nn::Linear out{};
  nn::Linear fc1{};
  nn::Linear fc2{};
  const __nv_bfloat16* q_norm = nullptr;
  const __nv_bfloat16* k_norm = nullptr;
  bool is_split_qkv = false;
};

struct BlockLayout {
  std::size_t qkv_codes = 0, qkv_scale = 0, qkv_bias = 0;
  std::size_t q_codes = 0, q_scale = 0, q_bias = 0;
  std::size_t k_codes = 0, k_scale = 0, k_bias = 0;
  std::size_t v_codes = 0, v_scale = 0, v_bias = 0;
  std::size_t out_codes = 0, out_scale = 0, out_bias = 0;
  std::size_t fc1_codes = 0, fc1_scale = 0, fc1_bias = 0;
  std::size_t fc2_codes = 0, fc2_scale = 0, fc2_bias = 0;
  std::size_t q_norm = 0;
  std::size_t k_norm = 0;
  linear::Format qkv_fmt = linear::Format::bf16;
  linear::Format q_fmt = linear::Format::bf16;
  linear::Format k_fmt = linear::Format::bf16;
  linear::Format v_fmt = linear::Format::bf16;
  linear::Format out_fmt = linear::Format::bf16;
  linear::Format fc1_fmt = linear::Format::bf16;
  linear::Format fc2_fmt = linear::Format::bf16;
  bool is_split_qkv = false;
  bool has_qkv_bias = false;
  bool has_out_bias = false;
  bool has_fc1_bias = false;
  bool has_fc2_bias = false;
  std::size_t total_bytes = 0;
};

void run_block(nn::Ctx& ctx, const BlockWeights& w, const StepModView& mod, const float2* rope, const ArchConfig& arch,
               const ExecConfig& exec, nn::Tensor<__nv_bfloat16> x);

struct WarmShapeKey {
  int device = -1;
  int rows = 0;
  Variant variant = Variant::image_2d;
  linear::Format format = linear::Format::bf16;
  linear::Path path = linear::Path::base;
  AttnKind attn = AttnKind::dense;
  bool operator==(const WarmShapeKey&) const = default;
};

struct GraphKey {
  WarmShapeKey shape{};
  std::uint64_t weights_hash = 0;
  std::uintptr_t x_ptr = 0;
  std::uintptr_t out_ptr = 0;
  std::uintptr_t mod_staging_ptr = 0;
  std::uintptr_t xattn_staging_ptr = 0;
  std::uintptr_t rope_ptr = 0;
  std::uintptr_t scratch_ptr = 0;
  std::size_t scratch_bytes = 0;
  std::uintptr_t stream = 0;
  bool operator==(const GraphKey&) const = default;
};

class KandinskyDit {
 public:
  KandinskyDit() = default;
  ~KandinskyDit() noexcept;
  KandinskyDit(const KandinskyDit&) = delete;
  KandinskyDit& operator=(const KandinskyDit&) = delete;

  static std::unique_ptr<KandinskyDit> load(const std::filesystem::path& path, const ArchConfig& arch,
                                            const ExecConfig& exec, int device, std::size_t vram_budget_bytes,
                                            const std::filesystem::path& spill_dir, cudaStream_t stream);

  std::size_t measure_forward(int lat_h, int lat_w) const;
  std::size_t fixed_bytes() const noexcept { return fixed_arena_.capacity() + rope_arena_.capacity(); }
  std::size_t max_block_bytes() const noexcept { return max_block_bytes_; }
  const std::vector<std::size_t>& block_sizes() const noexcept { return block_bytes_; }
  int resident_blocks() const noexcept { return resident_blocks_; }
  int streamed_blocks() const noexcept { return arch_.depth - resident_blocks_; }
  const ArchConfig& arch() const noexcept { return arch_; }
  const ExecConfig& exec() const noexcept { return exec_; }
  std::size_t graph_entries() const noexcept { return graph_cache_.entries.size(); }

  void set_resident_blocks(int resident_blocks, cudaStream_t stream);
  void ensure_rope(int t_dim, int h_dim, int w_dim, cudaStream_t stream);
  void stage_timestep(int t_index, cudaStream_t stream);

  void forward_2d(const __nv_bfloat16* lat_hwc, __nv_bfloat16* pred_tokens_out, int lat_h, int lat_w, int t_index,
                  plan::CudaGraph graph_mode, const std::atomic<bool>* cancel_flag, cudaStream_t stream);

  void park(cudaStream_t stream, HostPin pin = HostPin::unpinned);
  void restore(cudaStream_t stream);
  void release_vram(cudaStream_t stream) noexcept;

 private:
  struct HostModData {
    std::vector<float> time_embed;
    std::vector<float> out_mod_w;
    std::vector<float> out_mod_b;
    std::vector<std::vector<__nv_bfloat16>> baked_block_mod;
    std::vector<std::vector<float>> xattn_bias;
  };

  void load_weights(const Safetensors& ckpt, std::size_t vram_budget_bytes, const std::filesystem::path& spill_dir,
                    cudaStream_t stream);
  BlockWeights bind_block(const std::byte* block_base, const BlockLayout& lay) const noexcept;
  void run_transformer_body(nn::Ctx& ctx, const __nv_bfloat16* lat_hwc, __nv_bfloat16* pred_tokens_out, int lat_h,
                            int lat_w, const std::atomic<bool>* cancel_flag);
  void ensure_scratch(int lat_h, int lat_w, cudaStream_t stream);

  std::filesystem::path ckpt_path_;
  ArchConfig arch_{};
  ExecConfig exec_{};
  int device_ = -1;
  std::uint64_t weights_hash_ = 0;

  Arena fixed_arena_;
  Arena rope_arena_;
  Arena scratch_arena_;
  Arena ring_arena_;
  Heap blocks_heap_;

  nn::Linear emb_in_{};
  nn::Linear out_proj_{};
  float* step_mod_staging_ = nullptr;
  float* step_xattn_staging_ = nullptr;
  float* out_mod_staging_ = nullptr;

  float2* rope_dev_ = nullptr;
  int rope_t_ = 0;
  int rope_h_ = 0;
  int rope_w_ = 0;
  int staged_t_index_ = -1;

  std::vector<BlockLayout> layouts_;
  std::vector<std::size_t> block_offsets_;
  std::vector<std::size_t> block_bytes_;
  std::size_t max_block_bytes_ = 0;
  int resident_blocks_ = 0;

  HostModData host_mod_;
  model::GraphCache<GraphKey, std::monostate, model::k_max_graph_entries, WarmShapeKey> graph_cache_;
};

}
