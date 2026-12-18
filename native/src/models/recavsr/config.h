#pragma once

namespace h3::recavsr {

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
inline constexpr int prefix_latents = 6;
inline constexpr int body_latents = 2;

static_assert(heads * head_dim == hidden);
static_assert(temporal_rope_dim == 44 && spatial_rope_dim == 42);

}
