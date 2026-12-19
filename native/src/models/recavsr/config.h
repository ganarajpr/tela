#pragma once

namespace tela::recavsr {

inline constexpr int block_count = 30;
inline constexpr int hidden = 3072;
inline constexpr int heads = 24;
inline constexpr int head_dim = 128;
inline constexpr int ffn = 14336;
inline constexpr int text_dim = 4096;
inline constexpr int freq_dim = 256;
inline constexpr int modulations = 6;
inline constexpr float eps = 1e-6f;
inline constexpr float rope_theta = 10000.f;
inline constexpr float inference_timestep = 1000.f;

inline constexpr int spatial_rope_dim = 2 * (head_dim / 6);
inline constexpr int temporal_rope_dim = head_dim - 2 * spatial_rope_dim;
inline constexpr int rope_window_latents = 22;
inline constexpr int window_rows = 22;
inline constexpr int window_cols = 40;
inline constexpr int token_stride = 32;
inline constexpr int latent_channels = 48;
inline constexpr int vae_stride = 16;
inline constexpr int lq_unshuffled = 3 * 16 * 16;
inline constexpr int lq_hidden1 = 2048;
inline constexpr int lq_hidden2 = 3072;
inline constexpr int lq_taps_t = 4;
inline constexpr int lq_taps = lq_taps_t * 3 * 3;
inline constexpr int prefix_rgb = 21;
inline constexpr int body_rgb = 8;
inline constexpr int prefix_latents = 6;
inline constexpr int body_latents = 2;

// The released checkpoint's static KV router (model_config.json "static_kv_router"): which past latent frames
// each layer keeps. "recent_n" keeps the last n frames; "anchor" keeps the last 2 of frames 5, 11, 17, ...
enum class Retain : unsigned char { none, recent_1, recent_2, recent_4, anchor, recent_2_anchor, recent_4_anchor };
inline constexpr Retain router[block_count] = {
    Retain::none,      Retain::none,           Retain::recent_1,        Retain::none,
    Retain::recent_2,  Retain::none,           Retain::recent_2,        Retain::recent_4,
    Retain::none,      Retain::recent_2_anchor, Retain::recent_4,       Retain::recent_4_anchor,
    Retain::recent_2,  Retain::recent_4_anchor, Retain::anchor,         Retain::recent_4_anchor,
    Retain::recent_2,  Retain::recent_4_anchor, Retain::recent_2_anchor, Retain::recent_4,
    Retain::recent_2,  Retain::none,           Retain::recent_2_anchor, Retain::recent_2,
    Retain::none,      Retain::recent_2,       Retain::none,            Retain::recent_1,
    Retain::none,      Retain::none};
inline constexpr int anchor_initial = 5;
inline constexpr int anchor_stride = 6;
inline constexpr int anchor_capacity = 2;

namespace flash {

inline constexpr int latent_channels = 48;
inline constexpr int dim = 512;
inline constexpr int heads = 8;
inline constexpr int kv_heads = 2;
inline constexpr int head_dim = 64;
inline constexpr int backbone_depth = 12;
inline constexpr int refinement_depth = 2;
inline constexpr int ffn = 2048;
inline constexpr int temporal_factor = 4;
inline constexpr int spatial_factor = 16;
inline constexpr int pixel_channels = 3;
inline constexpr int spatial_out = pixel_channels * spatial_factor * spatial_factor;
inline constexpr int stem_in = spatial_out;
inline constexpr int stem_out = 48;
inline constexpr int window_rows = 24;
inline constexpr int window_cols = 24;
inline constexpr float eps = 1e-5f;
inline constexpr float rope_theta = 10000.f;
inline constexpr int rope_temporal_pairs = 8;
inline constexpr int rope_height_pairs = 12;
inline constexpr int rope_width_pairs = 12;

static_assert(heads * head_dim == dim);
static_assert(heads % kv_heads == 0);
static_assert(2 * (rope_temporal_pairs + rope_height_pairs + rope_width_pairs) == head_dim);

}

static_assert(heads * head_dim == hidden);
static_assert(temporal_rope_dim == 44 && spatial_rope_dim == 42);

}
