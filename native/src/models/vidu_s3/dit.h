#pragma once

#include "core/arena.h"
#include "core/pinned_uploader.h"
#include "core/ring.h"
#include "core/spill_file.h"
#include "gpu/profile.h"
#include "kernels/moe/moe.h"
#include "models/common/graph.h"
#include "models/vidu_s3/config.h"
#include "models/vidu_s3/kv_cache.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace h3::vidu_s3 {

inline constexpr int k_head_audio_tokens = 8;
inline constexpr int k_body_audio_tokens = 25;
inline constexpr float k_rms_eps = 1e-6f;

struct DitLoadOptions {
  int device = -1;
  std::size_t vram_budget_bytes = 0;
  bool allow_pin = true;
  std::filesystem::path spill_dir{};
  AttnBackend attn_backend = AttnBackend::auto_default;
  float i0_renoise_t = 0.0f;
  std::vector<float> timesteps{};
  int sink_frames = 0;
  int kv_cache_frames = 0;
  std::optional<bool> sink_clean{};
  bool cuda_graph = true;
  bool defer_upload = false;
};

struct RefLatentView {
  const __nv_bfloat16* data = nullptr;
  int height = 0;
  int width = 0;
};

struct GlobalLayout {
  LinearLayout patch_linear{};
  std::size_t patch_norm_off = 0;
  LinearLayout c_proj{};
  LinearLayout a_linear{};
  std::size_t a_norm_off = 0;
  LinearLayout final_linear{};
  std::size_t final_scale_off = 0;
  std::size_t total_bytes = 0;
  bool has_audio = false;
};

struct GlobalWeights {
  LinearSlot patch_linear{};
  const __nv_bfloat16* patch_norm = nullptr;
  LinearSlot c_proj{};
  LinearSlot a_linear{};
  const __nv_bfloat16* a_norm = nullptr;
  LinearSlot final_linear{};
  const __nv_bfloat16* final_scale = nullptr;
};

struct ExpertLayout {
  h3::kernels::moe::Format fmt = h3::kernels::moe::Format::w4a8_signmag;
  int experts = 0;
  int rows = 0;
  int cols = 0;
  int padded_cols = 0;
  int num_ranks = 1;
  int src_ranks = 1;
  bool row_sharded = false;
  bool present = false;

  std::size_t weights_off = 0;
  std::size_t gs_off = 0;
  std::size_t cs_off = 0;
  std::size_t smooth_off = 0;

  h3::kernels::moe::ExpertWeight bind(const std::byte* base) const noexcept;
};
static_assert(std::is_trivially_copyable_v<ExpertLayout>);

struct MoeLayout {
  h3::kernels::moe::Shape shape{};
  LinearLayout router_proj{};
  int gate_src_ranks = 1;
  std::size_t router_gate_off = 0;
  std::size_t expert_bias_off = 0;
  ExpertLayout fc1{};
  ExpertLayout fc2{};
  bool present = false;
};
static_assert(std::is_trivially_copyable_v<MoeLayout>);

struct MoeWeights {
  h3::kernels::moe::Shape shape{};
  LinearSlot router_proj{};
  const float* router_gate_f32 = nullptr;
  const float* expert_bias_f32 = nullptr;
  h3::kernels::moe::ExpertWeight fc1{};
  h3::kernels::moe::ExpertWeight fc2{};

  constexpr bool present() const noexcept {
    return shape.experts > 0 && shape.top_k > 0 && router_proj.present() && router_gate_f32 != nullptr &&
           fc1.weights != nullptr && fc2.weights != nullptr;
  }
};
static_assert(std::is_trivially_copyable_v<MoeWeights>);

struct LayerLayout {
  std::size_t x_mod_off = 0;
  std::size_t c_mod_off = 0;
  std::size_t a_mod_off = 0;
  std::size_t q_norm_off = 0;
  std::size_t k_norm_off = 0;
  std::size_t c_q_norm_off = 0;
  std::size_t c_k_norm_off = 0;
  std::size_t a_q_norm_off = 0;
  std::size_t a_k_norm_off = 0;
  std::size_t r_embed_off = 0;
  bool has_audio = false;
  bool has_r_embed = false;

  LinearLayout x_qkv{};
  LinearLayout x_proj{};
  LinearLayout c_qkv{};
  LinearLayout c_proj{};
  LinearLayout a_qkv{};
  LinearLayout a_proj{};
  LinearLayout x_fc1{};
  LinearLayout x_fc2{};
  LinearLayout c_fc1{};
  LinearLayout c_fc2{};
  LinearLayout a_fc1{};
  LinearLayout a_fc2{};
  MoeLayout x_moe{};
  std::size_t total_bytes = 0;
};

struct LayerWeights {
  const __nv_bfloat16* x_mod = nullptr;
  const __nv_bfloat16* c_mod = nullptr;
  const __nv_bfloat16* a_mod = nullptr;
  const __nv_bfloat16* q_norm = nullptr;
  const __nv_bfloat16* k_norm = nullptr;
  const __nv_bfloat16* c_q_norm = nullptr;
  const __nv_bfloat16* c_k_norm = nullptr;
  const __nv_bfloat16* a_q_norm = nullptr;
  const __nv_bfloat16* a_k_norm = nullptr;
  const __nv_bfloat16* r_embed = nullptr;

  LinearSlot x_qkv{};
  LinearSlot x_proj{};
  LinearSlot c_qkv{};
  LinearSlot c_proj{};
  LinearSlot a_qkv{};
  LinearSlot a_proj{};
  LinearSlot x_fc1{};
  LinearSlot x_fc2{};
  LinearSlot c_fc1{};
  LinearSlot c_fc2{};
  LinearSlot a_fc1{};
  LinearSlot a_fc2{};
  MoeWeights x_moe{};
};

struct HostWeights {
  BackboneConfig cfg{};
  std::vector<float> timesteps;
  std::vector<float> schedule;
  GlobalLayout global_layout{};
  std::vector<std::byte> global_bytes;
  std::vector<LayerLayout> layer_layouts;
  LayerTable store;
  Pieces pieces;
  std::uint64_t weights_hash = 0;

  bool loaded() const noexcept { return cfg.layers > 0 && static_cast<int>(layer_layouts.size()) == cfg.layers; }
  bool is_pinned() const noexcept { return store.is_pinned(); }
  std::size_t slot_bytes() const noexcept { return store.slot_bytes(); }
};

GlobalWeights bind_global_weights(const GlobalLayout& layout, const std::byte* base, bool measuring = false) noexcept;
LayerWeights bind_layer_weights(const LayerLayout& layout, const std::byte* slot, bool measuring = false) noexcept;
HostWeights load_host_weights(const std::filesystem::path& path, const DitLoadOptions& opts);

MoeLayout inspect_moe(const Safetensors& st, std::string_view prefix, const BackboneConfig& cfg);
void place_moe(MoeLayout& layout, std::size_t& cursor, std::size_t align_bytes = 256) noexcept;
void queue_moe(const Safetensors& st, std::string_view prefix, const MoeLayout& layout, std::byte* dst_base,
               std::vector<HostCopy>& copies);
MoeWeights bind_moe(const MoeLayout& layout, const std::byte* base) noexcept;
MoeWeights dummy_moe(const MoeLayout& layout) noexcept;
void run_moe_ffn(nn::Ctx& c, const MoeWeights& moe, const __nv_bfloat16* x, int rows, __nv_bfloat16* y,
                 cudaStream_t stream);

struct ViduWarmShapeKey {
  int device = 0;
  int task = 0;
  int variant = 0;
  int weight_kind = 0;
  int attn_path = 0;
  int h_lat = 0;
  int w_lat = 0;
  int frames = 0;
  int sink_frames = 0;
  int max_frames = 0;
  int q_rows = 0;
  int kv_rows = 0;
  int text_rows = 0;
  int ref_rows = 0;
  int source_rows = 0;
  int audio_rows = 0;
  int hidden = 0;
  int num_layers = 0;

  bool operator==(const ViduWarmShapeKey&) const = default;
};

struct ViduGraphKey {
  ViduWarmShapeKey shape{};
  std::uintptr_t stream = 0;
  std::uintptr_t arena_ptr = 0;
  std::uintptr_t weights_ptr = 0;
  std::uintptr_t kv_cache_ptr = 0;
  std::uintptr_t x_in_ptr = 0;
  std::uintptr_t x_out_ptr = 0;
  std::uintptr_t source_ptr = 0;
  std::size_t arena_bytes = 0;
  std::uint64_t weights_hash = 0;
  int spec_ref_tokens = 0;
  int spec_cap_tokens = 0;
  int spec_flags = 0;
  int hist_audio_tokens = 0;
  int step_idx = 0;
  int kv_write_slot = 0;
  bool kv_commit = false;

  bool operator==(const ViduGraphKey&) const = default;
};

class Dit {
 public:
  Dit() = default;
  ~Dit() noexcept;
  Dit(const Dit&) = delete;
  Dit& operator=(const Dit&) = delete;
  Dit(Dit&& other) noexcept;
  Dit& operator=(Dit&& other) noexcept;

  void load(const std::filesystem::path& path, const DitLoadOptions& opts = {}, cudaStream_t stream = nullptr);
  void load(const std::filesystem::path& path, std::size_t vram_budget_bytes, cudaStream_t stream = nullptr);

  const BackboneConfig& config() const noexcept { return host_.cfg; }
  bool loaded() const noexcept { return host_.loaded(); }
  int device() const noexcept { return s_.device; }
  int resident_layers() const noexcept { return s_.resident_layers; }
  int ring_slots() const noexcept { return s_.ring_slots; }
  std::size_t vram_bytes() const noexcept { return weights_arena_.capacity(); }
  std::span<const float> timesteps() const noexcept { return host_.timesteps; }
  int sink_frames() const noexcept { return s_.sink_frames; }
  int kv_cache_frames() const noexcept { return s_.kv_cache_frames; }
  float i0_renoise_t() const noexcept { return s_.i0_renoise_t; }
  bool sink_clean() const noexcept { return s_.sink_clean; }
  AttnBackend attn_backend() const noexcept { return s_.attn_backend; }

  void set_vram_budget(std::size_t bytes, cudaStream_t stream = nullptr);
  void set_attn_backend(AttnBackend backend);
  void set_cuda_graph(bool enabled) noexcept;
  void free_vram(cudaStream_t stream = nullptr) noexcept;
  void clear_graphs() noexcept;

  KvCacheSpec make_kv_cache_spec(int h_lat, int w_lat, int ref_tokens, int cap_tokens) const;

  std::size_t prefill_editing_scratch_bytes(std::span<const kernels::Grid3D> ref_grids, int cap_len) const;
  std::size_t step_editing_scratch_bytes(int h_lat, int w_lat, int ref_tokens, int cap_tokens,
                                         int max_kv_frames = 0) const;
  std::size_t prepare_avatar_scratch_bytes(std::span<const kernels::Grid3D> ref_grids, int cap_len, int audio_len,
                                           int max_hist_audio = -1) const;
  std::size_t step_avatar_scratch_bytes(int frames, int h_lat, int w_lat, int ref_tokens, int cap_tokens,
                                        int cur_audio_tokens, int max_hist_frames = -1) const;

  void prefill_editing(nn::Ctx& ctx, std::span<const RefLatentView> refs, const __nv_bfloat16* caption_hidden_bf16,
                       int caption_valid_len, KvCache& kv_cache, cudaStream_t stream);

  void step_editing(nn::Ctx& ctx, const __nv_bfloat16* target_noisy_bf16, const __nv_bfloat16* source_clean_bf16,
                    int t_idx, int frame_idx, int h_lat, int w_lat, KvCache& kv_cache, __nv_bfloat16* vel_out_bf16,
                    bool update_cache, cudaStream_t stream);

  void denoise_editing_chunk(nn::Ctx& ctx, float* target_f32_inout, const __nv_bfloat16* source_clean_bf16,
                             int frame_idx, int h_lat, int w_lat, KvCache& kv_cache, __nv_bfloat16* out_bf16,
                             cudaStream_t stream);

  void prepare_avatar_conditions(nn::Ctx& ctx, std::span<const RefLatentView> refs,
                                 const __nv_bfloat16* caption_hidden_bf16, int caption_valid_len,
                                 const __nv_bfloat16* audio_cond_bf16, int audio_len, KvCache& kv_cache,
                                 cudaStream_t stream);

  void step_avatar(nn::Ctx& ctx, const __nv_bfloat16* video_bf16, int t_idx, int frames, int h_lat, int w_lat,
                   KvCache& kv_cache, __nv_bfloat16* vel_out_bf16, bool update_cache, bool write_pending_i0,
                   cudaStream_t stream);

  void prefill_avatar(nn::Ctx& ctx, const __nv_bfloat16* head_latent_bf16, const __nv_bfloat16* head_renoised_bf16,
                      std::span<const RefLatentView> refs, const __nv_bfloat16* caption_hidden_bf16,
                      int caption_valid_len, const __nv_bfloat16* audio_cond_bf16, int audio_len, int h_lat, int w_lat,
                      KvCache& kv_cache, cudaStream_t stream);

  void denoise_avatar_chunk(nn::Ctx& ctx, float* video_f32_inout, std::span<const RefLatentView> refs,
                            const __nv_bfloat16* caption_hidden_bf16, int caption_valid_len,
                            const __nv_bfloat16* audio_cond_bf16, int audio_len, int frames, int h_lat, int w_lat,
                            KvCache& kv_cache, __nv_bfloat16* out_bf16, cudaStream_t stream);

 private:
  struct EditingStepDims {
    int sink_f = 0;
    int win_f = 0;
    int ref_tok = 0;
    int cap_tok = 0;
  };

  struct AvatarStepDims {
    int hist_f = 0;
    int hist_a_tok = 0;
    int ref_tok = 0;
    int cur_a_tok = 0;
    int cap_tok = 0;
  };

  struct LayerCallback {
    void* env = nullptr;
    void (*call)(void*, int, const LayerWeights&) = nullptr;
  };

  struct StepCallback {
    void* env = nullptr;
    void (*call)(void*) = nullptr;
  };

  struct State {
    int device = -1;
    gpu::Facts gpu_facts{};
    attn::Path sage_path = attn::Path::mma_int8;
    AttnBackend attn_backend = AttnBackend::auto_default;
    bool use_sage = false;
    bool cuda_graph_enabled = true;
    std::size_t vram_budget_bytes = 0;
    int sink_frames = 1;
    int kv_cache_frames = 7;
    float i0_renoise_t = 0.0f;
    bool sink_clean = false;
    int resident_layers = 0;
    int ring_slots = 0;
    bool has_gpu_weights = false;
  };

  void ensure_device_weights(std::size_t fixed_extra_bytes, std::size_t scratch_need_bytes, bool scratch_preallocated,
                             cudaStream_t stream);
  bool use_sage_attention() const noexcept { return s_.use_sage; }
  GlobalWeights bind_or_measure_global(bool measuring) const noexcept;
  void visit_layers(bool measuring, cudaStream_t stream, LayerCallback cb) const;

  template <class LayerFn>
  void for_each_layer(bool measuring, cudaStream_t stream, LayerFn&& fn) const {
    auto thunk = [](void* env, int layer, const LayerWeights& lw) { (*static_cast<LayerFn*>(env))(layer, lw); };
    visit_layers(measuring, stream, {&fn, thunk});
  }

  void run_graphed_step_impl(bool steady_kv, const ViduGraphKey& key, cudaStream_t stream, StepCallback body);

  template <class BodyFn>
  void run_graphed_step(bool steady_kv, const ViduGraphKey& key, cudaStream_t stream, BodyFn&& fn) {
    auto thunk = [](void* env) { (*static_cast<BodyFn*>(env))(); };
    run_graphed_step_impl(steady_kv, key, stream, {&fn, thunk});
  }

  void embed_refs(nn::Ctx& ctx, const GlobalWeights& gw, std::span<const RefLatentView> refs, int n_ref,
                  __nv_bfloat16* out, cudaStream_t stream) const;
  void project_qkv(nn::Ctx& ctx, const LinearSlot& qkv_slot, const __nv_bfloat16* x, const __nv_bfloat16* scale,
                   const __nv_bfloat16* q_norm, const __nv_bfloat16* k_norm, int tokens, __nv_bfloat16* q_out,
                   __nv_bfloat16* k_out, __nv_bfloat16* v_out, cudaStream_t stream) const;
  void attend_and_project(nn::Ctx& ctx, const LinearSlot& proj, __nv_bfloat16* q, __nv_bfloat16* k,
                          const __nv_bfloat16* v, int q_rows, int kv_rows, __nv_bfloat16* h, const __nv_bfloat16* gate,
                          cudaStream_t stream) const;
  void run_final_head(nn::Ctx& ctx, const GlobalWeights& gw, const __nv_bfloat16* h, int t_idx, int tokens,
                      __nv_bfloat16* vel_out, cudaStream_t stream) const;
  ViduGraphKey make_graph_key(const nn::Ctx& ctx, const KvCache& kv_cache, int frames, int h_lat, int w_lat,
                              int kv_rows, int text_rows, int ref_rows, int source_rows, int audio_rows,
                              int hist_audio_tokens, int t_idx, bool update_cache, const void* x_in, const void* x_out,
                              const void* source, cudaStream_t run_stream) const noexcept;

  static void append_kv(const __nv_bfloat16* k_src, const __nv_bfloat16* v_src, int rows, int hidden,
                        __nv_bfloat16* dst_k, __nv_bfloat16* dst_v, std::size_t& off, cudaStream_t stream);
  static void split_qkv_norm(const __nv_bfloat16* qkv, const __nv_bfloat16* q_w, const __nv_bfloat16* k_w, int tokens,
                             int heads, int head_dim, bool weight_in_bf16, __nv_bfloat16* q_out, __nv_bfloat16* k_out,
                             __nv_bfloat16* v_out, cudaStream_t stream);
  static void apply_video_rope(const __nv_bfloat16* in, __nv_bfloat16* out, const float* cos_tab, const float* sin_tab,
                               int tokens, int heads, int head_dim, kernels::RotaryMode mode, cudaStream_t stream);
  static void apply_temporal_rope(const __nv_bfloat16* in, __nv_bfloat16* out, const float* cos_tab,
                                  const float* sin_tab, int tokens, int heads, int head_dim, int rotary_dim,
                                  bool broadcast, kernels::RotaryMode mode, cudaStream_t stream);
  static void run_embed_norm(nn::Ctx& c, const LinearSlot& lin, const __nv_bfloat16* norm_w, const __nv_bfloat16* x,
                             int rows, int hidden, __nv_bfloat16* out, cudaStream_t stream);
  static void run_mlp_residual(nn::Ctx& c, const LinearSlot& fc1, const LinearSlot& fc2, bool gelu, __nv_bfloat16* h,
                               const __nv_bfloat16* scale, const __nv_bfloat16* gate, int rows, int hidden,
                               cudaStream_t stream);
  static void run_x_mlp(nn::Ctx& c, const LayerWeights& lw, bool is_pro, const __nv_bfloat16* x, int rows,
                        __nv_bfloat16* y, cudaStream_t stream);
  static void run_x_mlp_residual(nn::Ctx& c, const LayerWeights& lw, bool is_pro, __nv_bfloat16* h,
                                 const __nv_bfloat16* scale, const __nv_bfloat16* gate, int rows, int hidden,
                                 cudaStream_t stream);
  static void build_grid_list(std::span<const RefLatentView> refs, kernels::GridList& out, int& total_tokens);
  static void euler_update_f32(nn::Ctx& c, float* x_f32, const __nv_bfloat16* vel_bf16, int rows, int cols, float dt,
                               cudaStream_t stream);

  void prefill_editing_body(nn::Ctx& ctx, std::span<const RefLatentView> refs, const __nv_bfloat16* caption_hidden_bf16,
                            int caption_valid_len, KvCache* kv_cache, cudaStream_t stream) const;
  void step_editing_body(nn::Ctx& ctx, const EditingStepDims& dims, const __nv_bfloat16* target_noisy_bf16,
                         const __nv_bfloat16* source_clean_bf16, int t_idx, int frame_idx, int h_lat, int w_lat,
                         KvCache* kv_cache, __nv_bfloat16* vel_out_bf16, bool update_cache, cudaStream_t stream) const;
  void prepare_avatar_conditions_body(nn::Ctx& ctx, std::span<const RefLatentView> refs,
                                      const __nv_bfloat16* caption_hidden_bf16, int caption_valid_len,
                                      const __nv_bfloat16* audio_cond_bf16, int audio_len, int hist_audio,
                                      KvCache* kv_cache, cudaStream_t stream) const;
  void step_avatar_body(nn::Ctx& ctx, const AvatarStepDims& dims, const __nv_bfloat16* video_bf16, int t_idx,
                        int frames, int h_lat, int w_lat, KvCache* kv_cache, __nv_bfloat16* vel_out_bf16,
                        bool update_cache, bool write_pending_i0, cudaStream_t stream) const;

  HostWeights host_;
  State s_{};
  Arena weights_arena_;
  std::unique_ptr<PinnedUploader> uploader_;
  model::GraphCache<ViduGraphKey, std::monostate, model::k_max_graph_entries, ViduWarmShapeKey> graph_cache_;
};

}  // namespace h3::vidu_s3
