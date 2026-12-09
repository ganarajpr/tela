#include "models/vidu_s3/kernels/rope_adaln.h"

#include "core/cast.cuh"
#include "core/check.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/launch.cuh"
#include "kernels/common/reduce.cuh"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace h3::vidu_s3::kernels {
namespace {

constexpr int k_block_threads = 256;
constexpr int k_warp_size = 32;

using h3::kernels::is_aligned16;

template <class ModT>
__device__ __forceinline__ void load_mod8(const ModT* base, int vec_idx, float (&out)[8]) {
  if constexpr (std::is_same_v<ModT, float>) {
    const float4* p = reinterpret_cast<const float4*>(base + vec_idx * 8);
    const float4 a = __ldg(p);
    const float4 b = __ldg(p + 1);
    out[0] = a.x;
    out[1] = a.y;
    out[2] = a.z;
    out[3] = a.w;
    out[4] = b.x;
    out[5] = b.y;
    out[6] = b.z;
    out[7] = b.w;
  } else {
    h3::kernels::unpack_bf16x8(__ldg(reinterpret_cast<const uint4*>(base) + vec_idx), out);
  }
}

template <class ModT, bool RoundNormBf16, bool HasResidual, bool HasSelector, int VecsPerThread>
__global__ void __launch_bounds__(k_block_threads)
post_norm_mod_vec8_kernel(const uint4* x, const ModT* __restrict__ mod, const uint4* residual,
                          const std::int32_t* __restrict__ selector, int rows, int hidden, float eps, uint4* out) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= rows) return;
  const int vecs = hidden >> 3;
  const int tid = static_cast<int>(threadIdx.x);
  __shared__ float sm[k_block_threads / k_warp_size];

  const uint4* xr = x + static_cast<std::size_t>(row) * static_cast<std::size_t>(vecs);
  uint4 held[VecsPerThread];
  float ss = 0.0f;
#pragma unroll
  for (int i = 0; i < VecsPerThread; ++i) {
    const int v = tid + i * k_block_threads;
    if (v < vecs) {
      held[i] = xr[v];
      float a[8];
      h3::kernels::unpack_bf16x8(held[i], a);
#pragma unroll
      for (int k = 0; k < 8; ++k) ss = fmaf(a[k], a[k], ss);
    }
  }

  const float inv =
      rsqrtf(__fdiv_rn(h3::kernels::block_reduce_sum<k_block_threads>(ss, sm), static_cast<float>(hidden)) + eps);
  const ModT* row_mod = mod;
  if constexpr (HasSelector) {
    row_mod = mod + static_cast<std::size_t>(__ldg(selector + row)) * static_cast<std::size_t>(hidden);
  }
  const uint4* rr = HasResidual ? (residual + static_cast<std::size_t>(row) * static_cast<std::size_t>(vecs)) : nullptr;
  uint4* yr = out + static_cast<std::size_t>(row) * static_cast<std::size_t>(vecs);

#pragma unroll
  for (int i = 0; i < VecsPerThread; ++i) {
    const int v = tid + i * k_block_threads;
    if (v < vecs) {
      float a[8];
      float m[8];
      h3::kernels::unpack_bf16x8(held[i], a);
      load_mod8(row_mod, v, m);
      float res[8];
      if constexpr (HasResidual) h3::kernels::unpack_bf16x8(rr[v], res);
      float y[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        float n = __fmul_rn(a[k], inv);
        if constexpr (RoundNormBf16) n = h3::kernels::round_bf16(n);
        const float delta = h3::kernels::round_bf16(__fmul_rn(n, m[k]));
        y[k] = HasResidual ? __fadd_rn(res[k], delta) : delta;
      }
      yr[v] = make_uint4(h3::kernels::pack_bf16x2(y[0], y[1]), h3::kernels::pack_bf16x2(y[2], y[3]),
                         h3::kernels::pack_bf16x2(y[4], y[5]), h3::kernels::pack_bf16x2(y[6], y[7]));
    }
  }
}

template <class ModT, bool RoundNormBf16, bool HasResidual, bool HasSelector>
__global__ void __launch_bounds__(k_block_threads)
post_norm_mod_scalar_kernel(const __nv_bfloat16* x, const ModT* __restrict__ mod, const __nv_bfloat16* residual,
                            const std::int32_t* __restrict__ selector, int rows, int hidden, float eps,
                            __nv_bfloat16* out) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= rows) return;
  __shared__ float sm[k_block_threads / k_warp_size];

  const __nv_bfloat16* xr = x + static_cast<std::size_t>(row) * static_cast<std::size_t>(hidden);
  float ss = 0.0f;
  for (int c = static_cast<int>(threadIdx.x); c < hidden; c += k_block_threads) {
    const float v = __bfloat162float(xr[c]);
    ss = fmaf(v, v, ss);
  }
  const float inv =
      rsqrtf(__fdiv_rn(h3::kernels::block_reduce_sum<k_block_threads>(ss, sm), static_cast<float>(hidden)) + eps);
  const ModT* row_mod = mod;
  if constexpr (HasSelector) row_mod = mod + static_cast<std::size_t>(selector[row]) * static_cast<std::size_t>(hidden);
  const __nv_bfloat16* rr =
      HasResidual ? (residual + static_cast<std::size_t>(row) * static_cast<std::size_t>(hidden)) : nullptr;
  __nv_bfloat16* yr = out + static_cast<std::size_t>(row) * static_cast<std::size_t>(hidden);

  for (int c = static_cast<int>(threadIdx.x); c < hidden; c += k_block_threads) {
    float n = __fmul_rn(__bfloat162float(xr[c]), inv);
    if constexpr (RoundNormBf16) n = h3::kernels::round_bf16(n);
    const float delta = h3::kernels::round_bf16(__fmul_rn(n, h3::to_f32(row_mod[c])));
    yr[c] = __float2bfloat16_rn(HasResidual ? __fadd_rn(__bfloat162float(rr[c]), delta) : delta);
  }
}

template <class ModT, bool RoundNormBf16, bool HasResidual, bool HasSelector>
void launch_post_norm_mod(const __nv_bfloat16* x, const ModT* mod, const __nv_bfloat16* residual,
                          const std::int32_t* selector, int rows, int hidden, float eps, __nv_bfloat16* out,
                          cudaStream_t stream) {
  H3_CHECK(rows >= 0 && hidden >= 0, "post_norm_mod: negative rows or hidden");
  if (rows == 0 || hidden == 0) return;
  H3_CHECK(x != nullptr && mod != nullptr && out != nullptr, "post_norm_mod: null pointer");
  if constexpr (HasResidual) H3_CHECK(residual != nullptr, "post_norm_mod: null residual");
  if constexpr (HasSelector) H3_CHECK(selector != nullptr, "post_norm_mod: null selector");

  const bool aligned16 = (hidden % 8 == 0) && (hidden <= 8192) && is_aligned16(x) && is_aligned16(mod) &&
                         is_aligned16(out) && (!HasResidual || is_aligned16(residual));
  if (aligned16) {
    const int vecs = hidden >> 3;
    const auto* xv = reinterpret_cast<const uint4*>(x);
    const auto* rv = reinterpret_cast<const uint4*>(residual);
    auto* ov = reinterpret_cast<uint4*>(out);
    if (vecs <= 256) {
      post_norm_mod_vec8_kernel<ModT, RoundNormBf16, HasResidual, HasSelector, 1>
          <<<static_cast<unsigned>(rows), k_block_threads, 0, stream>>>(xv, mod, rv, selector, rows, hidden, eps, ov);
    } else if (vecs <= 512) {
      post_norm_mod_vec8_kernel<ModT, RoundNormBf16, HasResidual, HasSelector, 2>
          <<<static_cast<unsigned>(rows), k_block_threads, 0, stream>>>(xv, mod, rv, selector, rows, hidden, eps, ov);
    } else {
      post_norm_mod_vec8_kernel<ModT, RoundNormBf16, HasResidual, HasSelector, 4>
          <<<static_cast<unsigned>(rows), k_block_threads, 0, stream>>>(xv, mod, rv, selector, rows, hidden, eps, ov);
    }
  } else {
    post_norm_mod_scalar_kernel<ModT, RoundNormBf16, HasResidual, HasSelector>
        <<<static_cast<unsigned>(rows), k_block_threads, 0, stream>>>(x, mod, residual, selector, rows, hidden, eps, out);
  }
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void adaln4_modulate(const __nv_bfloat16* x, const __nv_bfloat16* scale, int rows, int hidden, float eps,
                     __nv_bfloat16* out, cudaStream_t stream) {
  launch_post_norm_mod<__nv_bfloat16, true, false, false>(x, scale, nullptr, nullptr, rows, hidden, eps, out, stream);
}

void adaln4_residual(__nv_bfloat16* residual, const __nv_bfloat16* x, const __nv_bfloat16* gate, int rows,
                     int hidden, float eps, cudaStream_t stream, __nv_bfloat16* out) {
  launch_post_norm_mod<__nv_bfloat16, true, true, false>(
      x, gate, residual, nullptr, rows, hidden, eps, out ? out : residual, stream);
}

void refiner_affine(const __nv_bfloat16* x, const float* modulation, const __nv_bfloat16* residual,
                    const std::int32_t* selector, int rows, int hidden, float eps, __nv_bfloat16* out,
                    cudaStream_t stream) {
  h3::kernels::dispatch_bool(residual != nullptr, [&](auto res_tag) {
    h3::kernels::dispatch_bool(selector != nullptr, [&](auto sel_tag) {
      launch_post_norm_mod<float, false, decltype(res_tag)::value, decltype(sel_tag)::value>(
          x, modulation, residual, selector, rows, hidden, eps, out, stream);
    });
  });
}

}  // namespace h3::vidu_s3::kernels
