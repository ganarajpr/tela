#include "kernels/moe/wgemm_common.cuh"

namespace tela::kernels::moe::detail {
namespace {

struct Int8Args {
  const std::int8_t* w;
  const float* w_scale;
  const std::int8_t* w_up;
  const float* w_up_scale;
  const std::int8_t* q_a;
  const float* s_a;
  const std::int8_t* q_a_up;
  const float* s_a_up;
  __nv_bfloat16* out;
  RouteWork work;
  int total_pairs;
  int ne;
  int padded_k;
  int r_count;
};

template <GemmDir k_dir, int k_tm, bool k_row_sharded, int k_group_size>
__global__ void __launch_bounds__(k_nt, (k_row_sharded && k_tm == 64) || k_group_size > 0 ? 1 : 2)
int8_grouped_kernel(const Int8Args g) {
  constexpr int k_mt = k_tm / 16;
  constexpr std::size_t k_a_stage_bytes = static_cast<std::size_t>(k_tm) * k_i8_bk;
  constexpr std::size_t k_b_stage_bytes = static_cast<std::size_t>(k_tn) * k_i8_bk;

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
  const int n0 = (blk % ntiles_n) * k_tn;
  const int n_ks = g.padded_k / k_i8_bk;
  const int experts = g.work.shape.experts;
  const int groups = k_group_size > 0 ? (g.padded_k / k_group_size) : 1;
  const std::uint32_t a_off0 = swizzle64_i8(lane & 15, lane >> 4);
  const int b_row = warp * 16 + ((lane >> 4) * 8) + (lane & 7);
  const std::uint32_t b_off0 = swizzle64_i8(b_row, (lane >> 3) & 1);
  const int ch = tid & 3;
  const int r0 = tid >> 2;
  const bool u32_ok = ((g.ne & 1) == 0) && ((reinterpret_cast<std::uintptr_t>(g.out) & 3u) == 0u);

#pragma unroll 1
  for (int sub = 0; sub < tile.pairs; sub += k_tm) {
    if (sub > 0) __syncthreads();
    const int pb = tile.pair_begin + sub;
    const int n = min(k_tm, tile.pairs - sub);

    constexpr bool k_need_facc = k_row_sharded || (k_group_size > 0);
    float out_acc[k_need_facc ? k_mt : 1][2][4];
    if constexpr (k_need_facc) {
#pragma unroll
      for (int mt = 0; mt < k_mt; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          out_acc[mt][nt][0] = out_acc[mt][nt][1] = out_acc[mt][nt][2] = out_acc[mt][nt][3] = 0.0f;
        }
      }
    }

    const int ranks_n = k_row_sharded ? g.r_count : 1;
    const int block_r_idx = k_row_sharded ? 0 : static_cast<int>(blockIdx.y);

    for (int ri = 0; ri < ranks_n; ++ri) {
      if constexpr (k_row_sharded) {
        if (ri > 0) __syncthreads();
      }
      const int r_idx = k_row_sharded ? ri : block_r_idx;
      const int q_rank_idx = k_row_sharded ? ri : 0;
      const std::int8_t* q_rank = g.q_a + static_cast<std::size_t>(q_rank_idx) * g.total_pairs * g.padded_k;
      const float* rs_rank = g.s_a + static_cast<std::size_t>(q_rank_idx) * g.total_pairs * groups;
      const std::size_t rank_exp = static_cast<std::size_t>(r_idx) * experts + tile.expert;
      const std::int8_t* w_exp = g.w + rank_exp * static_cast<std::size_t>(g.ne) * g.padded_k;
      const float* cs_exp = g.w_scale + rank_exp * static_cast<std::size_t>(g.ne) * groups;

      auto load_stage = [&](int stage, int ks) {
        const std::uint32_t a_base = smem_base + static_cast<std::uint32_t>(stage) * k_a_stage_u32;
        const std::uint32_t b_base = smem_base + k_b_off_u32 + static_cast<std::uint32_t>(stage) * k_b_stage_u32;
        if (r0 < k_tm) {
          const int safe_r = r0 < n ? r0 : 0;
          cp_async16(a_base + swizzle64_i8(r0, ch),
                     q_rank + static_cast<std::size_t>(pb + safe_r) * g.padded_k + ks * k_i8_bk + ch * 16,
                     r0 < n ? 16 : 0);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int r = r0 + 64 * i;
          const int gn = n0 + r;
          const int safe_n = gn < g.ne ? gn : (g.ne - 1);
          cp_async16(b_base + swizzle64_i8(r, ch),
                     w_exp + static_cast<std::size_t>(safe_n) * g.padded_k + ks * k_i8_bk + ch * 16,
                     gn < g.ne ? 16 : 0);
        }
      };

      std::int32_t iacc[k_mt][2][4];
#pragma unroll
      for (int mt = 0; mt < k_mt; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) iacc[mt][nt][0] = iacc[mt][nt][1] = iacc[mt][nt][2] = iacc[mt][nt][3] = 0;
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
        for (int kk = 0; kk < 2; ++kk) {
          std::uint32_t b_frag[4];
          ldmatrix_x4(b_frag, b_stage + (b_off0 ^ static_cast<std::uint32_t>(kk << 5)));
          const std::uint32_t a_kk = a_stage + (a_off0 ^ static_cast<std::uint32_t>(kk << 5));
#pragma unroll
          for (int mt = 0; mt < k_mt; ++mt) {
            std::uint32_t a_frag[4];
            ldmatrix_x4(a_frag, a_kk + static_cast<std::uint32_t>(mt * 16 * k_i8_bk));
            mma_m16n8k32_s8(iacc[mt][0], a_frag, b_frag[0], b_frag[1]);
            mma_m16n8k32_s8(iacc[mt][1], a_frag, b_frag[2], b_frag[3]);
          }
        }
        if constexpr (k_group_size > 0) {
          constexpr int k_stages_per_group = k_group_size / k_i8_bk;
          if (((ks + 1) % k_stages_per_group) == 0) {
            const int gr = ks / k_stages_per_group;
            float cs[2][2];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
              const int col0 = n0 + warp * 16 + nt * 8 + c * 2;
              cs[nt][0] = col0 < g.ne ? __ldg(cs_exp + static_cast<std::size_t>(col0) * groups + gr) : 0.0f;
              cs[nt][1] = col0 + 1 < g.ne ? __ldg(cs_exp + static_cast<std::size_t>(col0 + 1) * groups + gr) : 0.0f;
            }
#pragma unroll
            for (int mt = 0; mt < k_mt; ++mt) {
#pragma unroll
              for (int half = 0; half < 2; ++half) {
                const int row = mt * 16 + grp + half * 8;
                const float rs = row < n ? __ldg(rs_rank + static_cast<std::size_t>(pb + row) * groups + gr) : 0.0f;
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                  out_acc[mt][nt][2 * half] =
                      fmaf(static_cast<float>(iacc[mt][nt][2 * half]) * rs, cs[nt][0], out_acc[mt][nt][2 * half]);
                  out_acc[mt][nt][2 * half + 1] =
                      fmaf(static_cast<float>(iacc[mt][nt][2 * half + 1]) * rs, cs[nt][1], out_acc[mt][nt][2 * half + 1]);
                  iacc[mt][nt][2 * half] = 0;
                  iacc[mt][nt][2 * half + 1] = 0;
                }
              }
            }
          }
        }
        if (ks + 1 < n_ks) __syncthreads();
      }

      if constexpr (k_group_size == 0) {
        float cs[2][2];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          const int col0 = n0 + warp * 16 + nt * 8 + c * 2;
          cs[nt][0] = col0 < g.ne ? __ldg(cs_exp + col0) : 0.0f;
          cs[nt][1] = col0 + 1 < g.ne ? __ldg(cs_exp + col0 + 1) : 0.0f;
        }
#pragma unroll
        for (int mt = 0; mt < k_mt; ++mt) {
#pragma unroll
          for (int half = 0; half < 2; ++half) {
            const int row = mt * 16 + grp + half * 8;
            if (row >= n) continue;
            const float rs = __ldg(rs_rank + pb + row);
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
              const int col0 = n0 + warp * 16 + nt * 8 + c * 2;
              if (col0 >= g.ne) continue;
              const int acc_mt = k_row_sharded ? mt : 0;
              const float2 v = linear::w4a8_signmag::dequant_pair<k_row_sharded>(
                  iacc[mt][nt][2 * half], iacc[mt][nt][2 * half + 1], rs, cs[nt][0], cs[nt][1],
                  out_acc[acc_mt][nt][2 * half], out_acc[acc_mt][nt][2 * half + 1]);
              if (!k_row_sharded || ri + 1 == ranks_n) {
                store_pair_out<k_dir>(g.out, pb, row, k_row_sharded ? 0 : r_idx, k_row_sharded ? 1 : g.r_count, g.ne,
                                      col0, v.x, v.y, g.work, u32_ok);
              }
            }
          }
        }
      } else if (!k_row_sharded || ri + 1 == ranks_n) {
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
              store_pair_out<k_dir>(g.out, pb, row, k_row_sharded ? 0 : r_idx, k_row_sharded ? 1 : g.r_count, g.ne,
                                    col0, out_acc[mt][nt][2 * half], out_acc[mt][nt][2 * half + 1], g.work, u32_ok);
            }
          }
        }
      }
    }
  }
}

template <int k_group_size, bool k_shared_a>
__global__ void __launch_bounds__(k_nt, k_group_size > 0 ? 1 : 2) int8_gate_up_kernel(const Int8Args g) {
  constexpr int k_tm = 32;
  constexpr int k_mt = k_tm / 16;
  constexpr std::size_t k_a_stage_bytes = static_cast<std::size_t>(k_tm) * k_i8_bk;
  constexpr std::size_t k_b_stage_bytes = static_cast<std::size_t>(k_tn) * k_i8_bk;
  constexpr std::size_t k_a_total = (k_shared_a ? 2u : 4u) * k_a_stage_bytes;

  extern __shared__ __align__(128) std::uint8_t smem[];
  const std::uint32_t smem_base = smem_addr(smem);
  constexpr std::uint32_t k_a_stage_u32 = static_cast<std::uint32_t>(k_a_stage_bytes);
  constexpr std::uint32_t k_au_off_u32 = static_cast<std::uint32_t>(2 * k_a_stage_bytes);
  constexpr std::uint32_t k_bg_off_u32 = static_cast<std::uint32_t>(k_a_total);
  constexpr std::uint32_t k_bu_off_u32 = static_cast<std::uint32_t>(k_a_total + 2 * k_b_stage_bytes);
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
  const int n_ks = g.padded_k / k_i8_bk;
  const int groups = k_group_size > 0 ? (g.padded_k / k_group_size) : 1;
  const std::size_t rank_exp = static_cast<std::size_t>(r_idx) * g.work.shape.experts + tile.expert;
  const std::int8_t* wg_exp = g.w + rank_exp * static_cast<std::size_t>(g.ne) * g.padded_k;
  const std::int8_t* wu_exp = g.w_up + rank_exp * static_cast<std::size_t>(g.ne) * g.padded_k;
  const float* csg_exp = g.w_scale + rank_exp * static_cast<std::size_t>(g.ne) * groups;
  const float* csu_exp = g.w_up_scale + rank_exp * static_cast<std::size_t>(g.ne) * groups;

  const std::uint32_t a_off0 = swizzle64_i8(lane & 15, lane >> 4);
  const int b_row = warp * 16 + ((lane >> 4) * 8) + (lane & 7);
  const std::uint32_t b_off0 = swizzle64_i8(b_row, (lane >> 3) & 1);
  const int ch = tid & 3;
  const int r0 = tid >> 2;
  const bool u32_ok = ((g.ne & 1) == 0) && ((reinterpret_cast<std::uintptr_t>(g.out) & 3u) == 0u);

#pragma unroll 1
  for (int sub = 0; sub < tile.pairs; sub += k_tm) {
    if (sub > 0) __syncthreads();
    const int pb = tile.pair_begin + sub;
    const int n = min(k_tm, tile.pairs - sub);

    auto load_stage = [&](int stage, int ks) {
      const std::uint32_t ag_base = smem_base + static_cast<std::uint32_t>(stage) * k_a_stage_u32;
      const std::uint32_t bg_base = smem_base + k_bg_off_u32 + static_cast<std::uint32_t>(stage) * k_b_stage_u32;
      const std::uint32_t bu_base = smem_base + k_bu_off_u32 + static_cast<std::uint32_t>(stage) * k_b_stage_u32;
      if (r0 < k_tm) {
        const int safe_r = r0 < n ? r0 : 0;
        const std::uint32_t sw = swizzle64_i8(r0, ch);
        const std::size_t a_off = static_cast<std::size_t>(pb + safe_r) * g.padded_k + ks * k_i8_bk + ch * 16;
        cp_async16(ag_base + sw, g.q_a + a_off, r0 < n ? 16 : 0);
        if constexpr (!k_shared_a) {
          const std::uint32_t au_base = smem_base + k_au_off_u32 + static_cast<std::uint32_t>(stage) * k_a_stage_u32;
          cp_async16(au_base + sw, g.q_a_up + a_off, r0 < n ? 16 : 0);
        }
      }
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int r = r0 + 64 * i;
        const int gn = n0 + r;
        const int safe_n = gn < g.ne ? gn : (g.ne - 1);
        const std::uint32_t sw = swizzle64_i8(r, ch);
        const std::size_t w_off = static_cast<std::size_t>(safe_n) * g.padded_k + ks * k_i8_bk + ch * 16;
        const int bytes = gn < g.ne ? 16 : 0;
        cp_async16(bg_base + sw, wg_exp + w_off, bytes);
        cp_async16(bu_base + sw, wu_exp + w_off, bytes);
      }
    };

    float fg[k_group_size > 0 ? k_mt : 1][2][4];
    float fu[k_group_size > 0 ? k_mt : 1][2][4];
    std::int32_t ig[k_mt][2][4];
    std::int32_t iu[k_mt][2][4];
#pragma unroll
    for (int mt = 0; mt < k_mt; ++mt) {
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        ig[mt][nt][0] = ig[mt][nt][1] = ig[mt][nt][2] = ig[mt][nt][3] = 0;
        iu[mt][nt][0] = iu[mt][nt][1] = iu[mt][nt][2] = iu[mt][nt][3] = 0;
        if constexpr (k_group_size > 0) {
          fg[mt][nt][0] = fg[mt][nt][1] = fg[mt][nt][2] = fg[mt][nt][3] = 0.0f;
          fu[mt][nt][0] = fu[mt][nt][1] = fu[mt][nt][2] = fu[mt][nt][3] = 0.0f;
        }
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

      const std::uint32_t ag_stage = smem_base + static_cast<std::uint32_t>(cur) * k_a_stage_u32;
      const std::uint32_t au_stage =
          k_shared_a ? ag_stage : (smem_base + k_au_off_u32 + static_cast<std::uint32_t>(cur) * k_a_stage_u32);
      const std::uint32_t bg_stage = smem_base + k_bg_off_u32 + static_cast<std::uint32_t>(cur) * k_b_stage_u32;
      const std::uint32_t bu_stage = smem_base + k_bu_off_u32 + static_cast<std::uint32_t>(cur) * k_b_stage_u32;
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        std::uint32_t bg_frag[4];
        std::uint32_t bu_frag[4];
        ldmatrix_x4(bg_frag, bg_stage + (b_off0 ^ static_cast<std::uint32_t>(kk << 5)));
        ldmatrix_x4(bu_frag, bu_stage + (b_off0 ^ static_cast<std::uint32_t>(kk << 5)));
        const std::uint32_t ag_kk = ag_stage + (a_off0 ^ static_cast<std::uint32_t>(kk << 5));
        const std::uint32_t au_kk = au_stage + (a_off0 ^ static_cast<std::uint32_t>(kk << 5));
#pragma unroll
        for (int mt = 0; mt < k_mt; ++mt) {
          std::uint32_t a_frag[4];
          ldmatrix_x4(a_frag, ag_kk + static_cast<std::uint32_t>(mt * 16 * k_i8_bk));
          mma_m16n8k32_s8(ig[mt][0], a_frag, bg_frag[0], bg_frag[1]);
          mma_m16n8k32_s8(ig[mt][1], a_frag, bg_frag[2], bg_frag[3]);
          if constexpr (!k_shared_a) {
            ldmatrix_x4(a_frag, au_kk + static_cast<std::uint32_t>(mt * 16 * k_i8_bk));
          }
          mma_m16n8k32_s8(iu[mt][0], a_frag, bu_frag[0], bu_frag[1]);
          mma_m16n8k32_s8(iu[mt][1], a_frag, bu_frag[2], bu_frag[3]);
        }
      }

      if constexpr (k_group_size > 0) {
        constexpr int k_stages_per_group = k_group_size / k_i8_bk;
        if (((ks + 1) % k_stages_per_group) == 0) {
          const int gr = ks / k_stages_per_group;
          float csg[2][2], csu[2][2];
#pragma unroll
          for (int nt = 0; nt < 2; ++nt) {
            const int col0 = n0 + warp * 16 + nt * 8 + c * 2;
            csg[nt][0] = col0 < g.ne ? __ldg(csg_exp + static_cast<std::size_t>(col0) * groups + gr) : 0.0f;
            csg[nt][1] = col0 + 1 < g.ne ? __ldg(csg_exp + static_cast<std::size_t>(col0 + 1) * groups + gr) : 0.0f;
            csu[nt][0] = col0 < g.ne ? __ldg(csu_exp + static_cast<std::size_t>(col0) * groups + gr) : 0.0f;
            csu[nt][1] = col0 + 1 < g.ne ? __ldg(csu_exp + static_cast<std::size_t>(col0 + 1) * groups + gr) : 0.0f;
          }
#pragma unroll
          for (int mt = 0; mt < k_mt; ++mt) {
#pragma unroll
            for (int half = 0; half < 2; ++half) {
              const int row = mt * 16 + grp + half * 8;
              const std::size_t s_idx = static_cast<std::size_t>(pb + row) * groups + gr;
              const float rsg = row < n ? __ldg(g.s_a + s_idx) : 0.0f;
              const float rsu = k_shared_a ? rsg : (row < n ? __ldg(g.s_a_up + s_idx) : 0.0f);
#pragma unroll
              for (int nt = 0; nt < 2; ++nt) {
                fg[mt][nt][2 * half] =
                    fmaf(static_cast<float>(ig[mt][nt][2 * half]) * rsg, csg[nt][0], fg[mt][nt][2 * half]);
                fg[mt][nt][2 * half + 1] =
                    fmaf(static_cast<float>(ig[mt][nt][2 * half + 1]) * rsg, csg[nt][1], fg[mt][nt][2 * half + 1]);
                fu[mt][nt][2 * half] =
                    fmaf(static_cast<float>(iu[mt][nt][2 * half]) * rsu, csu[nt][0], fu[mt][nt][2 * half]);
                fu[mt][nt][2 * half + 1] =
                    fmaf(static_cast<float>(iu[mt][nt][2 * half + 1]) * rsu, csu[nt][1], fu[mt][nt][2 * half + 1]);
                ig[mt][nt][2 * half] = ig[mt][nt][2 * half + 1] = 0;
                iu[mt][nt][2 * half] = iu[mt][nt][2 * half + 1] = 0;
              }
            }
          }
        }
      }
      if (ks + 1 < n_ks) __syncthreads();
    }

    if constexpr (k_group_size == 0) {
      float csg[2][2], csu[2][2];
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int col0 = n0 + warp * 16 + nt * 8 + c * 2;
        csg[nt][0] = col0 < g.ne ? __ldg(csg_exp + col0) : 0.0f;
        csg[nt][1] = col0 + 1 < g.ne ? __ldg(csg_exp + col0 + 1) : 0.0f;
        csu[nt][0] = col0 < g.ne ? __ldg(csu_exp + col0) : 0.0f;
        csu[nt][1] = col0 + 1 < g.ne ? __ldg(csu_exp + col0 + 1) : 0.0f;
      }
#pragma unroll
      for (int mt = 0; mt < k_mt; ++mt) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const int row = mt * 16 + grp + half * 8;
          if (row >= n) continue;
          const float rsg = __ldg(g.s_a + pb + row);
          const float rsu = k_shared_a ? rsg : __ldg(g.s_a_up + pb + row);
#pragma unroll
          for (int nt = 0; nt < 2; ++nt) {
            const int col0 = n0 + warp * 16 + nt * 8 + c * 2;
            if (col0 >= g.ne) continue;
            const float g0 = __fmul_rn(__fmul_rn(static_cast<float>(ig[mt][nt][2 * half]), rsg), csg[nt][0]);
            const float g1 = __fmul_rn(__fmul_rn(static_cast<float>(ig[mt][nt][2 * half + 1]), rsg), csg[nt][1]);
            const float u0 = __fmul_rn(__fmul_rn(static_cast<float>(iu[mt][nt][2 * half]), rsu), csu[nt][0]);
            const float u1 = __fmul_rn(__fmul_rn(static_cast<float>(iu[mt][nt][2 * half + 1]), rsu), csu[nt][1]);
            store_swiglu7_pair(g.out, pb, row, r_idx, g.r_count, g.ne, col0, g0, u0, g1, u1, u32_ok);
          }
        }
      }
    } else {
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
            store_swiglu7_pair(g.out, pb, row, r_idx, g.r_count, g.ne, col0, fg[mt][nt][2 * half],
                               fu[mt][nt][2 * half], fg[mt][nt][2 * half + 1], fu[mt][nt][2 * half + 1], u32_ok);
          }
        }
      }
    }
  }
}


void validate_int8_weight(const ExpertWeight& w, const char* tag, int& padded_cols, int& gs) {
  gs = w.group_size;
  TELA_CHECK(gs == 0 || gs == 64 || gs == 128, std::string(tag) + ": int8 group_size must be 0, 64, or 128");
  const int align_k = gs > 0 ? gs : 64;
  padded_cols = w.padded_cols > 0 ? w.padded_cols : tela::round_up(w.cols, align_k);
  TELA_CHECK(padded_cols >= w.cols && (padded_cols % align_k) == 0,
             std::string(tag) + ": int8 padded_cols must be >= cols and aligned to group/64");
  TELA_CHECK(w.weights != nullptr && w.channel_scale != nullptr,
             std::string(tag) + ": int8 null weights or channel_scale");
  TELA_CHECK((reinterpret_cast<std::uintptr_t>(w.weights) & 15u) == 0u,
             std::string(tag) + ": int8 weights must be 16-byte aligned");
}

template <bool k_gather>
void launch_int8_quantize(const __nv_bfloat16* x, const float* inv_smooth, const RouteWork& work, std::int8_t* q_a,
                          float* s_a, int total_pairs, int cols, int padded_cols, int in_row_stride, int row_tiles,
                          int q_ranks, int r_count, bool row_sharded, int gs, cudaStream_t stream) {
  const dim3 q_grid(static_cast<unsigned>(row_tiles), static_cast<unsigned>(q_ranks));
  if (gs == 0) {
    quantize_grouped_tile_kernel<k_gather, 0><<<q_grid, 256, 0, stream>>>(
        x, inv_smooth, work, q_a, s_a, total_pairs, cols, padded_cols, in_row_stride, r_count, row_sharded);
  } else if (gs == 64) {
    quantize_grouped_tile_kernel<k_gather, 64><<<q_grid, 256, 0, stream>>>(
        x, inv_smooth, work, q_a, s_a, total_pairs, cols, padded_cols, in_row_stride, r_count, row_sharded);
  } else {
    quantize_grouped_tile_kernel<k_gather, 128><<<q_grid, 256, 0, stream>>>(
        x, inv_smooth, work, q_a, s_a, total_pairs, cols, padded_cols, in_row_stride, r_count, row_sharded);
  }
  CUDA_CHECK(cudaGetLastError());
}

template <GemmDir k_dir>
void run_int8_grouped(const GroupedLaunch& a) {
  constexpr bool k_is_up = (k_dir == GemmDir::up);
  const ExpertWeight& weight = *a.weight;
  int padded_cols = 0, gs = 0;
  validate_int8_weight(weight, a.tag, padded_cols, gs);
  TELA_CHECK(a.workspace != nullptr && (reinterpret_cast<std::uintptr_t>(a.workspace) & 15u) == 0u,
             std::string(a.tag) + ": int8 workspace must be non-null and 16-byte aligned");
  TELA_CHECK(a.pairs <= std::numeric_limits<int>::max(), std::string(a.tag) + ": tokens * top_k exceeds INT_MAX");

  const int total_pairs = static_cast<int>(a.pairs);
  const int q_ranks = weight.row_sharded ? a.r_count : 1;
  TELA_CHECK(static_cast<unsigned>(q_ranks) <= 65535u, std::string(a.tag) + ": int8 quantize grid.y exceeds 65535");
  const int groups = gs > 0 ? (padded_cols / gs) : 1;
  const std::size_t q_bytes =
      tela::round_up(static_cast<std::size_t>(q_ranks) * a.pairs * static_cast<std::size_t>(padded_cols),
                     k_workspace_align_bytes);
  const std::size_t s_bytes =
      tela::round_up(static_cast<std::size_t>(q_ranks) * a.pairs * static_cast<std::size_t>(groups) * sizeof(float),
                     k_workspace_align_bytes);
  const std::size_t ws_bytes = q_bytes + s_bytes;
  TELA_CHECK(!tela::overlaps(a.workspace, ws_bytes, a.x, a.x_bytes) &&
                 !tela::overlaps(a.workspace, ws_bytes, a.out, a.out_bytes),
             std::string(a.tag) + ": int8 workspace overlaps x or out");

  auto* q_a = static_cast<std::int8_t*>(a.workspace);
  auto* s_a = reinterpret_cast<float*>(static_cast<std::uint8_t*>(a.workspace) + q_bytes);
  launch_int8_quantize<k_is_up>(a.x, weight.inv_smooth, *a.work, q_a, s_a, total_pairs, weight.cols, padded_cols,
                                a.in_row_stride, a.row_tiles, q_ranks, a.r_count, weight.row_sharded, gs, a.stream);

  const Int8Args g{static_cast<const std::int8_t*>(weight.weights), weight.channel_scale, nullptr, nullptr, q_a, s_a,
                   nullptr, nullptr, a.out, *a.work, total_pairs, weight.rows, padded_cols, a.r_count};
  const unsigned grid_y = static_cast<unsigned>(weight.row_sharded ? 1 : a.r_count);
  TELA_CHECK(grid_y <= 65535u, std::string(a.tag) + ": int8 GEMM grid.y exceeds 65535");
  const dim3 grid(static_cast<unsigned>(a.grid_x), grid_y);
  auto run_gs = [&](auto rsh_c, auto gs_c) {
    constexpr bool k_rsh = std::decay_t<decltype(rsh_c)>::value;
    constexpr int k_gs = std::decay_t<decltype(gs_c)>::value;
    const bool use_tm32 = (a.tr == 32) || (k_gs > 0);
    dispatch_bool(use_tm32, [&](auto tm32_c) {
      constexpr int k_tm = std::decay_t<decltype(tm32_c)>::value ? 32 : 64;
      constexpr int k_smem = 2 * (k_tm * k_i8_bk + k_tn * k_i8_bk);
      configure_smem<int8_grouped_kernel<k_dir, k_tm, k_rsh, k_gs>>(k_smem);
      int8_grouped_kernel<k_dir, k_tm, k_rsh, k_gs><<<grid, k_nt, k_smem, a.stream>>>(g);
      CUDA_CHECK(cudaGetLastError());
    });
  };
  auto run_rsh = [&](auto rsh_c) {
    if (gs == 0) run_gs(rsh_c, std::integral_constant<int, 0>{});
    else if (gs == 64) run_gs(rsh_c, std::integral_constant<int, 64>{});
    else run_gs(rsh_c, std::integral_constant<int, 128>{});
  };
  if constexpr (k_is_up) {
    run_rsh(std::false_type{});
  } else {
    dispatch_bool(weight.row_sharded && a.r_count > 1, run_rsh);
  }
}

}  // namespace

void launch_int8_grouped(GemmDir dir, const GroupedLaunch& a) {
  if (dir == GemmDir::up) run_int8_grouped<GemmDir::up>(a);
  else run_int8_grouped<GemmDir::down>(a);
}

void launch_int8_gate_up(const GateUpLaunch& a) {
  const ExpertWeight& gate = *a.gate;
  const ExpertWeight& up = *a.up;
  int pcols_g = 0, gs_g = 0, pcols_u = 0, gs_u = 0;
  validate_int8_weight(gate, a.tag, pcols_g, gs_g);
  validate_int8_weight(up, a.tag, pcols_u, gs_u);
  TELA_CHECK(pcols_g == pcols_u && gs_g == gs_u, "moe::wgemm_gate_up: int8 gate/up padded_cols or group_size mismatch");
  TELA_CHECK(a.workspace != nullptr && (reinterpret_cast<std::uintptr_t>(a.workspace) & 15u) == 0u,
             "moe::wgemm_gate_up: int8 workspace must be non-null and 16-byte aligned");
  const bool shared_a = (gate.inv_smooth == up.inv_smooth);
  const int total_pairs = static_cast<int>(a.pairs);
  const int groups = gs_g > 0 ? (pcols_g / gs_g) : 1;
  const std::size_t q_bytes =
      tela::round_up(static_cast<std::size_t>(a.pairs) * static_cast<std::size_t>(pcols_g), k_workspace_align_bytes);
  const std::size_t s_bytes =
      tela::round_up(static_cast<std::size_t>(a.pairs) * static_cast<std::size_t>(groups) * sizeof(float),
                     k_workspace_align_bytes);
  const std::size_t single_ws = q_bytes + s_bytes;
  const std::size_t ws_bytes = shared_a ? single_ws : (2u * single_ws);
  TELA_CHECK(!tela::overlaps(a.workspace, ws_bytes, a.x, a.x_bytes) &&
                 !tela::overlaps(a.workspace, ws_bytes, a.act, a.out_bytes),
             "moe::wgemm_gate_up: int8 workspace overlaps x or act");

  auto* q_ag = static_cast<std::int8_t*>(a.workspace);
  auto* s_ag = reinterpret_cast<float*>(static_cast<std::uint8_t*>(a.workspace) + q_bytes);
  launch_int8_quantize<true>(a.x, gate.inv_smooth, *a.work, q_ag, s_ag, total_pairs, gate.cols, pcols_g, a.in_row_stride,
                             a.row_tiles, 1, a.r_count, false, gs_g, a.stream);
  std::int8_t* q_au = q_ag;
  float* s_au = s_ag;
  if (!shared_a) {
    auto* ws2 = static_cast<std::uint8_t*>(a.workspace) + single_ws;
    q_au = reinterpret_cast<std::int8_t*>(ws2);
    s_au = reinterpret_cast<float*>(ws2 + q_bytes);
    launch_int8_quantize<true>(a.x, up.inv_smooth, *a.work, q_au, s_au, total_pairs, up.cols, pcols_g, a.in_row_stride,
                               a.row_tiles, 1, a.r_count, false, gs_g, a.stream);
  }

  const Int8Args g{static_cast<const std::int8_t*>(gate.weights), gate.channel_scale,
                   static_cast<const std::int8_t*>(up.weights), up.channel_scale, q_ag, s_ag, q_au, s_au, a.act,
                   *a.work, total_pairs, gate.rows, pcols_g, a.r_count};
  auto run_k = [&](auto gs_c) {
    constexpr int k_gs = std::decay_t<decltype(gs_c)>::value;
    dispatch_bool(shared_a, [&](auto sh_c) {
      constexpr bool k_sh = std::decay_t<decltype(sh_c)>::value;
      constexpr int k_smem = 2 * ((k_sh ? 1 : 2) * 32 * k_i8_bk + 2 * k_tn * k_i8_bk);
      configure_smem<int8_gate_up_kernel<k_gs, k_sh>>(k_smem);
      int8_gate_up_kernel<k_gs, k_sh><<<dim3(a.grid_x, a.grid_y), k_nt, k_smem, a.stream>>>(g);
      CUDA_CHECK(cudaGetLastError());
    });
  };
  if (gs_g == 0) run_k(std::integral_constant<int, 0>{});
  else if (gs_g == 64) run_k(std::integral_constant<int, 64>{});
  else run_k(std::integral_constant<int, 128>{});
}

}  // namespace tela::kernels::moe::detail
