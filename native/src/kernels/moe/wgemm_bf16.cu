#include "kernels/moe/wgemm_common.cuh"

namespace tela::kernels::moe::detail {
namespace {

struct Bf16Args {
  const __nv_bfloat16* w;
  const __nv_bfloat16* w_up;
  const __nv_bfloat16* a;
  __nv_bfloat16* out;
  RouteWork work;
  int ne;
  int k_cols;
  int in_row_stride;
  int r_count;
};

template <GemmDir k_dir, int k_tm>
__global__ void __launch_bounds__(k_nt, 2) bf16_grouped_kernel(const Bf16Args g) {
  constexpr int k_mt = k_tm / 16;
  constexpr std::size_t k_a_stage_bytes = static_cast<std::size_t>(k_tm) * k_bf16_bk * sizeof(__nv_bfloat16);
  constexpr std::size_t k_b_stage_bytes = static_cast<std::size_t>(k_tn) * k_bf16_bk * sizeof(__nv_bfloat16);

  extern __shared__ __align__(128) std::uint8_t smem[];
  const std::uint32_t smem_base = smem_addr(smem);
  constexpr std::uint32_t k_a_stage_u32 = static_cast<std::uint32_t>(k_a_stage_bytes);
  constexpr std::uint32_t k_b_off_u32 = static_cast<std::uint32_t>(2 * k_a_stage_bytes);
  constexpr std::uint32_t k_b_stage_u32 = static_cast<std::uint32_t>(k_b_stage_bytes);

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int grp = lane >> 2;
  const int c = lane & 3;

  const int ntiles_n = (g.ne + k_tn - 1) / k_tn;
  const int blk = static_cast<int>(blockIdx.x);
  const int tile_idx = blk / ntiles_n;
  if (tile_idx >= *g.work.tiles_n) return;

  const TileDesc tile = g.work.tiles[tile_idx];
  const int r_idx = static_cast<int>(blockIdx.y);
  const int n0 = (blk % ntiles_n) * k_tn;
  const int n_ks = (g.k_cols + k_bf16_bk - 1) / k_bf16_bk;
  const std::size_t exp_elems = static_cast<std::size_t>(g.ne) * g.k_cols;
  const __nv_bfloat16* w_exp =
      g.w + (static_cast<std::size_t>(r_idx) * g.work.shape.experts + tile.expert) * exp_elems;

  const std::uint32_t a_off0 = static_cast<std::uint32_t>(2 * swizzle_chunk<8>(lane & 15, lane >> 4));
  const int b_row = warp * 16 + ((lane >> 4) * 8) + (lane & 7);
  const std::uint32_t b_off0 = static_cast<std::uint32_t>(2 * swizzle_chunk<8>(b_row, (lane >> 3) & 1));
  const int ch = tid & 7;
  const int r0 = tid >> 3;
  const bool u32_ok = ((g.ne & 1) == 0) && ((reinterpret_cast<std::uintptr_t>(g.out) & 3u) == 0u);

#pragma unroll 1
  for (int sub = 0; sub < tile.pairs; sub += k_tm) {
    if (sub > 0) __syncthreads();
    const int pb = tile.pair_begin + sub;
    const int n = min(k_tm, tile.pairs - sub);

    auto load_stage = [&](int stage, int ks) {
      const std::uint32_t a_base = smem_base + static_cast<std::uint32_t>(stage) * k_a_stage_u32;
      const std::uint32_t b_base = smem_base + k_b_off_u32 + static_cast<std::uint32_t>(stage) * k_b_stage_u32;
      const int k_col = ks * k_bf16_bk + ch * 8;
      const int safe_k = k_col < g.k_cols ? k_col : 0;
#pragma unroll
      for (int i = 0; i < k_tm / 32; ++i) {
        const int r = r0 + 32 * i;
        const int safe_r = r < n ? r : 0;
        const int src_row = (k_dir == GemmDir::up) ? g.work.pair_token[pb + safe_r] : (pb + safe_r);
        const std::uint32_t dst = a_base + static_cast<std::uint32_t>(2 * swizzle_chunk<8>(r, ch));
        cp_async16(dst, g.a + static_cast<std::size_t>(src_row) * g.in_row_stride + safe_k,
                   (r < n && k_col < g.k_cols) ? 16 : 0);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int r = r0 + 32 * i;
        const int gn = n0 + r;
        const int safe_n = gn < g.ne ? gn : (g.ne - 1);
        const std::uint32_t dst = b_base + static_cast<std::uint32_t>(2 * swizzle_chunk<8>(r, ch));
        cp_async16(dst, w_exp + static_cast<std::size_t>(safe_n) * g.k_cols + safe_k,
                   (gn < g.ne && k_col < g.k_cols) ? 16 : 0);
      }
    };

    float acc[k_mt][2][4];
#pragma unroll
    for (int mt = 0; mt < k_mt; ++mt) {
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;
    }

    load_stage(0, 0);
    cp_async_commit();

#pragma unroll 1
    for (int ks = 0; ks < n_ks; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < n_ks) {
        load_stage(cur ^ 1, ks + 1);
        cp_async_commit();
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();

      const std::uint32_t a_stage = smem_base + static_cast<std::uint32_t>(cur) * k_a_stage_u32;
      const std::uint32_t b_stage = smem_base + k_b_off_u32 + static_cast<std::uint32_t>(cur) * k_b_stage_u32;
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        std::uint32_t b_frag[4];
        ldmatrix_x4(b_frag, b_stage + (b_off0 ^ static_cast<std::uint32_t>(kk << 5)));
        const std::uint32_t a_kk = a_stage + (a_off0 ^ static_cast<std::uint32_t>(kk << 5));
#pragma unroll
        for (int mt = 0; mt < k_mt; ++mt) {
          std::uint32_t a_frag[4];
          ldmatrix_x4(a_frag, a_kk + static_cast<std::uint32_t>(mt * 16 * k_bf16_bk * 2));
          mma_m16n8k16_bf16(acc[mt][0], a_frag, b_frag[0], b_frag[1]);
          mma_m16n8k16_bf16(acc[mt][1], a_frag, b_frag[2], b_frag[3]);
        }
      }
      if (ks + 1 < n_ks) __syncthreads();
    }

#pragma unroll
    for (int mt = 0; mt < k_mt; ++mt) {
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int row = mt * 16 + grp + half * 8;
        if (row >= n) continue;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          const int col0 = n0 + warp * 16 + nt * 8 + c * 2;
          if (col0 >= g.ne) continue;
          store_pair_out<k_dir>(g.out, pb, row, r_idx, g.r_count, g.ne, col0, acc[mt][nt][2 * half],
                                acc[mt][nt][2 * half + 1], g.work, u32_ok);
        }
      }
    }
  }
}

__global__ void __launch_bounds__(k_nt, 1) bf16_gate_up_kernel(const Bf16Args g) {
  constexpr int k_tm = 32;
  constexpr int k_mt = k_tm / 16;
  constexpr std::size_t k_a_stage_bytes = static_cast<std::size_t>(k_tm) * k_bf16_bk * sizeof(__nv_bfloat16);
  constexpr std::size_t k_b_stage_bytes = static_cast<std::size_t>(k_tn) * k_bf16_bk * sizeof(__nv_bfloat16);

  extern __shared__ __align__(128) std::uint8_t smem[];
  const std::uint32_t smem_base = smem_addr(smem);
  constexpr std::uint32_t k_a_stage_u32 = static_cast<std::uint32_t>(k_a_stage_bytes);
  constexpr std::uint32_t k_bg_off_u32 = static_cast<std::uint32_t>(2 * k_a_stage_bytes);
  constexpr std::uint32_t k_bu_off_u32 = static_cast<std::uint32_t>(2 * k_a_stage_bytes + 2 * k_b_stage_bytes);
  constexpr std::uint32_t k_b_stage_u32 = static_cast<std::uint32_t>(k_b_stage_bytes);

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int grp = lane >> 2;
  const int c = lane & 3;

  const int ntiles_n = (g.ne + k_tn - 1) / k_tn;
  const int blk = static_cast<int>(blockIdx.x);
  const int tile_idx = blk / ntiles_n;
  if (tile_idx >= *g.work.tiles_n) return;

  const TileDesc tile = g.work.tiles[tile_idx];
  const int r_idx = static_cast<int>(blockIdx.y);
  const int n0 = (blk % ntiles_n) * k_tn;
  const int n_ks = (g.k_cols + k_bf16_bk - 1) / k_bf16_bk;
  const std::size_t exp_off = (static_cast<std::size_t>(r_idx) * g.work.shape.experts + tile.expert) *
                              static_cast<std::size_t>(g.ne) * g.k_cols;
  const __nv_bfloat16* wg_exp = g.w + exp_off;
  const __nv_bfloat16* wu_exp = g.w_up + exp_off;

  const std::uint32_t a_off0 = static_cast<std::uint32_t>(2 * swizzle_chunk<8>(lane & 15, lane >> 4));
  const int b_row = warp * 16 + ((lane >> 4) * 8) + (lane & 7);
  const std::uint32_t b_off0 = static_cast<std::uint32_t>(2 * swizzle_chunk<8>(b_row, (lane >> 3) & 1));
  const int ch = tid & 7;
  const int r0 = tid >> 3;
  const bool u32_ok = ((g.ne & 1) == 0) && ((reinterpret_cast<std::uintptr_t>(g.out) & 3u) == 0u);

#pragma unroll 1
  for (int sub = 0; sub < tile.pairs; sub += k_tm) {
    if (sub > 0) __syncthreads();
    const int pb = tile.pair_begin + sub;
    const int n = min(k_tm, tile.pairs - sub);

    auto load_stage = [&](int stage, int ks) {
      const std::uint32_t a_base = smem_base + static_cast<std::uint32_t>(stage) * k_a_stage_u32;
      const std::uint32_t bg_base = smem_base + k_bg_off_u32 + static_cast<std::uint32_t>(stage) * k_b_stage_u32;
      const std::uint32_t bu_base = smem_base + k_bu_off_u32 + static_cast<std::uint32_t>(stage) * k_b_stage_u32;
      const int k_col = ks * k_bf16_bk + ch * 8;
      const int safe_k = k_col < g.k_cols ? k_col : 0;
      const int safe_r = r0 < n ? r0 : 0;
      const int src_row = g.work.pair_token[pb + safe_r];
      cp_async16(a_base + static_cast<std::uint32_t>(2 * swizzle_chunk<8>(r0, ch)),
                 g.a + static_cast<std::size_t>(src_row) * g.in_row_stride + safe_k,
                 (r0 < n && k_col < g.k_cols) ? 16 : 0);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int r = r0 + 32 * i;
        const int gn = n0 + r;
        const int safe_n = gn < g.ne ? gn : (g.ne - 1);
        const std::uint32_t sw = static_cast<std::uint32_t>(2 * swizzle_chunk<8>(r, ch));
        const int bytes = (gn < g.ne && k_col < g.k_cols) ? 16 : 0;
        cp_async16(bg_base + sw, wg_exp + static_cast<std::size_t>(safe_n) * g.k_cols + safe_k, bytes);
        cp_async16(bu_base + sw, wu_exp + static_cast<std::size_t>(safe_n) * g.k_cols + safe_k, bytes);
      }
    };

    float acc_g[k_mt][2][4];
    float acc_u[k_mt][2][4];
#pragma unroll
    for (int mt = 0; mt < k_mt; ++mt) {
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        acc_g[mt][nt][0] = acc_g[mt][nt][1] = acc_g[mt][nt][2] = acc_g[mt][nt][3] = 0.0f;
        acc_u[mt][nt][0] = acc_u[mt][nt][1] = acc_u[mt][nt][2] = acc_u[mt][nt][3] = 0.0f;
      }
    }

    load_stage(0, 0);
    cp_async_commit();

#pragma unroll 1
    for (int ks = 0; ks < n_ks; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < n_ks) {
        load_stage(cur ^ 1, ks + 1);
        cp_async_commit();
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();

      const std::uint32_t a_stage = smem_base + static_cast<std::uint32_t>(cur) * k_a_stage_u32;
      const std::uint32_t bg_stage = smem_base + k_bg_off_u32 + static_cast<std::uint32_t>(cur) * k_b_stage_u32;
      const std::uint32_t bu_stage = smem_base + k_bu_off_u32 + static_cast<std::uint32_t>(cur) * k_b_stage_u32;
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        std::uint32_t bg_frag[4];
        std::uint32_t bu_frag[4];
        ldmatrix_x4(bg_frag, bg_stage + (b_off0 ^ static_cast<std::uint32_t>(kk << 5)));
        ldmatrix_x4(bu_frag, bu_stage + (b_off0 ^ static_cast<std::uint32_t>(kk << 5)));
        const std::uint32_t a_kk = a_stage + (a_off0 ^ static_cast<std::uint32_t>(kk << 5));
#pragma unroll
        for (int mt = 0; mt < k_mt; ++mt) {
          std::uint32_t a_frag[4];
          ldmatrix_x4(a_frag, a_kk + static_cast<std::uint32_t>(mt * 16 * k_bf16_bk * 2));
          mma_m16n8k16_bf16(acc_g[mt][0], a_frag, bg_frag[0], bg_frag[1]);
          mma_m16n8k16_bf16(acc_g[mt][1], a_frag, bg_frag[2], bg_frag[3]);
          mma_m16n8k16_bf16(acc_u[mt][0], a_frag, bu_frag[0], bu_frag[1]);
          mma_m16n8k16_bf16(acc_u[mt][1], a_frag, bu_frag[2], bu_frag[3]);
        }
      }
      if (ks + 1 < n_ks) __syncthreads();
    }

#pragma unroll
    for (int mt = 0; mt < k_mt; ++mt) {
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int row = mt * 16 + grp + half * 8;
        if (row >= n) continue;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          const int col0 = n0 + warp * 16 + nt * 8 + c * 2;
          if (col0 >= g.ne) continue;
          store_swiglu7_pair(g.out, pb, row, r_idx, g.r_count, g.ne, col0, acc_g[mt][nt][2 * half],
                             acc_u[mt][nt][2 * half], acc_g[mt][nt][2 * half + 1], acc_u[mt][nt][2 * half + 1],
                             u32_ok);
        }
      }
    }
  }
}

template <GemmDir k_dir>
void run_bf16_grouped(const GroupedLaunch& a) {
  const ExpertWeight& weight = *a.weight;
  TELA_CHECK(!weight.row_sharded || a.r_count == 1, std::string(a.tag) + ": bf16 weight cannot be multi-rank row_sharded");
  TELA_CHECK((weight.cols & 7) == 0 && (a.in_row_stride & 7) == 0,
             std::string(a.tag) + ": bf16 weight cols and in_row_stride must be multiples of 8");
  TELA_CHECK((reinterpret_cast<std::uintptr_t>(weight.weights) & 15u) == 0u &&
                 (reinterpret_cast<std::uintptr_t>(a.x) & 15u) == 0u,
             std::string(a.tag) + ": bf16 weights and input must be 16-byte aligned");
  const unsigned grid_y = static_cast<unsigned>(k_dir == GemmDir::up ? a.r_count : 1);
  TELA_CHECK(grid_y <= 65535u, std::string(a.tag) + ": bf16 grid.y exceeds 65535");
  const Bf16Args g{static_cast<const __nv_bfloat16*>(weight.weights), nullptr, a.x, a.out, *a.work, weight.rows,
                   weight.cols, a.in_row_stride, a.r_count};
  const dim3 grid(static_cast<unsigned>(a.grid_x), grid_y);
  dispatch_bool(a.tr == 32, [&](auto tr32_c) {
    constexpr int k_tm = std::decay_t<decltype(tr32_c)>::value ? 32 : 64;
    constexpr int k_smem = 2 * (k_tm * k_bf16_bk * 2 + k_tn * k_bf16_bk * 2);
    configure_smem<bf16_grouped_kernel<k_dir, k_tm>>(k_smem);
    bf16_grouped_kernel<k_dir, k_tm><<<grid, k_nt, k_smem, a.stream>>>(g);
    CUDA_CHECK(cudaGetLastError());
  });
}

}  // namespace

void launch_bf16_grouped(GemmDir dir, const GroupedLaunch& a) {
  if (dir == GemmDir::up) run_bf16_grouped<GemmDir::up>(a);
  else run_bf16_grouped<GemmDir::down>(a);
}

void launch_bf16_gate_up(const GateUpLaunch& a) {
  const ExpertWeight& gate = *a.gate;
  const ExpertWeight& up = *a.up;
  TELA_CHECK((gate.cols & 7) == 0 && (a.in_row_stride & 7) == 0,
             "moe::wgemm_gate_up: bf16 cols and in_row_stride must be multiples of 8");
  TELA_CHECK((reinterpret_cast<std::uintptr_t>(gate.weights) & 15u) == 0u &&
                 (reinterpret_cast<std::uintptr_t>(up.weights) & 15u) == 0u &&
                 (reinterpret_cast<std::uintptr_t>(a.x) & 15u) == 0u,
             "moe::wgemm_gate_up: bf16 weights and input must be 16-byte aligned");
  const Bf16Args g{static_cast<const __nv_bfloat16*>(gate.weights), static_cast<const __nv_bfloat16*>(up.weights), a.x,
                   a.act, *a.work, gate.rows, gate.cols, a.in_row_stride, a.r_count};
  constexpr int k_smem = 2 * (32 * k_bf16_bk * 2 + 2 * k_tn * k_bf16_bk * 2);
  configure_smem<bf16_gate_up_kernel>(k_smem);
  bf16_gate_up_kernel<<<dim3(a.grid_x, a.grid_y), k_nt, k_smem, a.stream>>>(g);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace tela::kernels::moe::detail
