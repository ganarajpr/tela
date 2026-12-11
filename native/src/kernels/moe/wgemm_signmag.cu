#include "kernels/moe/wgemm_common.cuh"

namespace tela::kernels::moe::detail {
namespace {

struct SignMagArgs {
  const std::uint8_t* packed;
  const std::uint8_t* group_scale;
  const float* channel_scale;
  const std::uint8_t* packed_up;
  const std::uint8_t* group_scale_up;
  const float* channel_scale_up;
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

template <GemmDir k_dir, int k_tm, bool k_row_sharded>
__global__ void __launch_bounds__(k_nt, (k_row_sharded && k_tm == 64) ? 1 : 2)
signmag_grouped_kernel(const SignMagArgs g) {
  constexpr int k_mt = k_tm / 16;
  constexpr std::size_t k_a_stage_bytes = static_cast<std::size_t>(k_tm) * k_sm_bk;
  constexpr std::size_t k_w_stage_bytes = static_cast<std::size_t>(k_tn) * k_sm_wstride;

  extern __shared__ __align__(128) std::uint8_t smem[];
  const std::uint32_t smem_base = smem_addr(smem);
  constexpr std::uint32_t k_a_stage_u32 = static_cast<std::uint32_t>(k_a_stage_bytes);
  std::uint8_t* const w_smem_base = smem + 2 * k_a_stage_bytes;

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
  const int n_ks = g.padded_k / k_sm_bk;
  const int code_row_bytes = g.padded_k >> 1;
  const int gs_row_bytes = g.padded_k >> 4;
  const int experts = g.work.shape.experts;
  const std::uint32_t a_off0 = static_cast<std::uint32_t>(2 * swizzle_chunk<8>(lane & 15, lane >> 4));
  const int a_ch = tid & 7;
  const int a_r0 = tid >> 3;
  const int w_r0 = tid >> 2;
  const int w_ch = tid & 3;

#pragma unroll 1
  for (int sub = 0; sub < tile.pairs; sub += k_tm) {
    if (sub > 0) __syncthreads();
    const int pb = tile.pair_begin + sub;
    const int n = min(k_tm, tile.pairs - sub);

    float out_acc[k_row_sharded ? k_mt : 1][2][4];
    if constexpr (k_row_sharded) {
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
      const std::size_t rank_exp_ld = static_cast<std::size_t>(r_idx) * experts + tile.expert;
      const std::uint8_t* w_exp = g.packed + rank_exp_ld * static_cast<std::size_t>(g.ne) * code_row_bytes;
      const std::uint8_t* gs_exp = g.group_scale + rank_exp_ld * static_cast<std::size_t>(g.ne) * gs_row_bytes;

      auto load_stage = [&](int stage, int ks) {
        const std::uint32_t a_base = smem_base + static_cast<std::uint32_t>(stage) * k_a_stage_u32;
        std::uint8_t* w_slot = w_smem_base + static_cast<std::size_t>(stage) * k_w_stage_bytes;
#pragma unroll
        for (int i = 0; i < k_tm / 32; ++i) {
          const int r = a_r0 + 32 * i;
          const int safe_r = r < n ? r : 0;
          const std::uint32_t dst = a_base + static_cast<std::uint32_t>(2 * swizzle_chunk<8>(r, a_ch));
          cp_async16(dst, q_rank + static_cast<std::size_t>(pb + safe_r) * g.padded_k + ks * k_sm_bk + a_ch * 16,
                     r < n ? 16 : 0);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int r = w_r0 + 64 * i;
          const int gn = n0 + r;
          const int safe_n = gn < g.ne ? gn : (g.ne - 1);
          cp_async16(w_slot + r * k_sm_wstride + w_ch * 16,
                     w_exp + static_cast<std::size_t>(safe_n) * code_row_bytes + ks * 64 + w_ch * 16,
                     gn < g.ne ? 16 : 0);
        }
        if (tid < k_tn) {
          std::uint8_t* gs_dst = w_slot + tid * k_sm_wstride + 64;
          if (n0 + tid < g.ne) {
            cp_async8(gs_dst, gs_exp + static_cast<std::size_t>(n0 + tid) * gs_row_bytes + ks * 8);
          } else {
            *reinterpret_cast<uint2*>(gs_dst) = make_uint2(0u, 0u);
          }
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
        const std::uint8_t* w_stage = w_smem_base + static_cast<std::size_t>(cur) * k_w_stage_bytes;
        const std::uint8_t* wr0 = w_stage + (warp * 16 + grp) * k_sm_wstride;
        const std::uint8_t* wr1 = w_stage + (warp * 16 + 8 + grp) * k_sm_wstride;
        const uint2 gs0 = *reinterpret_cast<const uint2*>(wr0 + 64);
        const uint2 gs1 = *reinterpret_cast<const uint2*>(wr1 + 64);
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          const int p_off = (kk & 1) * 32 + c * 4;
          const bool upper = kk >= 2;
          const std::uint32_t gw0 = upper ? gs0.y : gs0.x;
          const std::uint32_t gw1 = upper ? gs1.y : gs1.x;
          const int gsh = (kk & 1) * 16;
          const std::uint32_t b00 = linear::w4a8_signmag::unpack_signmag_4(
              *reinterpret_cast<const std::uint32_t*>(wr0 + p_off), (gw0 >> gsh) & 0xFFu, upper);
          const std::uint32_t b01 = linear::w4a8_signmag::unpack_signmag_4(
              *reinterpret_cast<const std::uint32_t*>(wr0 + p_off + 16), (gw0 >> (gsh + 8)) & 0xFFu, upper);
          const std::uint32_t b10 = linear::w4a8_signmag::unpack_signmag_4(
              *reinterpret_cast<const std::uint32_t*>(wr1 + p_off), (gw1 >> gsh) & 0xFFu, upper);
          const std::uint32_t b11 = linear::w4a8_signmag::unpack_signmag_4(
              *reinterpret_cast<const std::uint32_t*>(wr1 + p_off + 16), (gw1 >> (gsh + 8)) & 0xFFu, upper);
          const std::uint32_t a_kk = a_stage + (a_off0 ^ static_cast<std::uint32_t>(kk << 5));
#pragma unroll
          for (int mt = 0; mt < k_mt; ++mt) {
            std::uint32_t a_frag[4];
            ldmatrix_x4(a_frag, a_kk + static_cast<std::uint32_t>(mt * 16 * k_sm_bk));
            mma_m16n8k32_s8(iacc[mt][0], a_frag, b00, b01);
            mma_m16n8k32_s8(iacc[mt][1], a_frag, b10, b11);
          }
        }
        if (ks + 1 < n_ks) __syncthreads();
      }

      const std::size_t rank_exp_ep = static_cast<std::size_t>(r_idx) * experts + tile.expert;
      const float* cs_exp = g.channel_scale + rank_exp_ep * g.ne;
      const float* rs_rank = g.s_a + static_cast<std::size_t>(q_rank_idx) * g.total_pairs;
      const bool u32_ok = ((g.ne & 1) == 0) && ((reinterpret_cast<std::uintptr_t>(g.out) & 3u) == 0u);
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
    }
  }
}

template <bool k_shared_a>
__global__ void __launch_bounds__(k_nt, 1) signmag_gate_up_kernel(const SignMagArgs g) {
  constexpr int k_tm = 32;
  constexpr int k_mt = k_tm / 16;
  constexpr std::size_t k_a_stage_bytes = static_cast<std::size_t>(k_tm) * k_sm_bk;
  constexpr std::size_t k_w_stage_bytes = static_cast<std::size_t>(k_tn) * k_sm_wstride;
  constexpr std::size_t k_a_total = (k_shared_a ? 2u : 4u) * k_a_stage_bytes;

  extern __shared__ __align__(128) std::uint8_t smem[];
  const std::uint32_t smem_base = smem_addr(smem);
  constexpr std::uint32_t k_a_stage_u32 = static_cast<std::uint32_t>(k_a_stage_bytes);
  constexpr std::uint32_t k_au_off_u32 = static_cast<std::uint32_t>(2 * k_a_stage_bytes);
  std::uint8_t* const wg_smem_base = smem + k_a_total;
  std::uint8_t* const wu_smem_base = wg_smem_base + 2 * k_w_stage_bytes;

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
  const int n_ks = g.padded_k / k_sm_bk;
  const int code_row_bytes = g.padded_k >> 1;
  const int gs_row_bytes = g.padded_k >> 4;
  const std::size_t rank_exp = static_cast<std::size_t>(r_idx) * g.work.shape.experts + tile.expert;
  const std::uint8_t* wg_exp = g.packed + rank_exp * static_cast<std::size_t>(g.ne) * code_row_bytes;
  const std::uint8_t* gsg_exp = g.group_scale + rank_exp * static_cast<std::size_t>(g.ne) * gs_row_bytes;
  const std::uint8_t* wu_exp = g.packed_up + rank_exp * static_cast<std::size_t>(g.ne) * code_row_bytes;
  const std::uint8_t* gsu_exp = g.group_scale_up + rank_exp * static_cast<std::size_t>(g.ne) * gs_row_bytes;

  const std::uint32_t a_off0 = static_cast<std::uint32_t>(2 * swizzle_chunk<8>(lane & 15, lane >> 4));
  const int a_ch = tid & 7;
  const int a_r0 = tid >> 3;
  const int w_r0 = tid >> 2;
  const int w_ch = tid & 3;
  const bool u32_ok = ((g.ne & 1) == 0) && ((reinterpret_cast<std::uintptr_t>(g.out) & 3u) == 0u);

#pragma unroll 1
  for (int sub = 0; sub < tile.pairs; sub += k_tm) {
    if (sub > 0) __syncthreads();
    const int pb = tile.pair_begin + sub;
    const int n = min(k_tm, tile.pairs - sub);

    auto load_stage = [&](int stage, int ks) {
      const std::uint32_t ag_base = smem_base + static_cast<std::uint32_t>(stage) * k_a_stage_u32;
      std::uint8_t* wg_slot = wg_smem_base + static_cast<std::size_t>(stage) * k_w_stage_bytes;
      std::uint8_t* wu_slot = wu_smem_base + static_cast<std::size_t>(stage) * k_w_stage_bytes;
      const int safe_r = a_r0 < n ? a_r0 : 0;
      const std::uint32_t a_sw = static_cast<std::uint32_t>(2 * swizzle_chunk<8>(a_r0, a_ch));
      const std::size_t a_off = static_cast<std::size_t>(pb + safe_r) * g.padded_k + ks * k_sm_bk + a_ch * 16;
      cp_async16(ag_base + a_sw, g.q_a + a_off, a_r0 < n ? 16 : 0);
      if constexpr (!k_shared_a) {
        const std::uint32_t au_base = smem_base + k_au_off_u32 + static_cast<std::uint32_t>(stage) * k_a_stage_u32;
        cp_async16(au_base + a_sw, g.q_a_up + a_off, a_r0 < n ? 16 : 0);
      }
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int r = w_r0 + 64 * i;
        const int gn = n0 + r;
        const int safe_n = gn < g.ne ? gn : (g.ne - 1);
        const std::size_t w_off = static_cast<std::size_t>(safe_n) * code_row_bytes + ks * 64 + w_ch * 16;
        const int bytes = gn < g.ne ? 16 : 0;
        cp_async16(wg_slot + r * k_sm_wstride + w_ch * 16, wg_exp + w_off, bytes);
        cp_async16(wu_slot + r * k_sm_wstride + w_ch * 16, wu_exp + w_off, bytes);
      }
      if (tid < k_tn) {
        std::uint8_t* gsg_dst = wg_slot + tid * k_sm_wstride + 64;
        std::uint8_t* gsu_dst = wu_slot + tid * k_sm_wstride + 64;
        if (n0 + tid < g.ne) {
          const std::size_t g_off = static_cast<std::size_t>(n0 + tid) * gs_row_bytes + ks * 8;
          cp_async8(gsg_dst, gsg_exp + g_off);
          cp_async8(gsu_dst, gsu_exp + g_off);
        } else {
          *reinterpret_cast<uint2*>(gsg_dst) = make_uint2(0u, 0u);
          *reinterpret_cast<uint2*>(gsu_dst) = make_uint2(0u, 0u);
        }
      }
    };

    std::int32_t ig[k_mt][2][4];
    std::int32_t iu[k_mt][2][4];
#pragma unroll
    for (int mt = 0; mt < k_mt; ++mt) {
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        ig[mt][nt][0] = ig[mt][nt][1] = ig[mt][nt][2] = ig[mt][nt][3] = 0;
        iu[mt][nt][0] = iu[mt][nt][1] = iu[mt][nt][2] = iu[mt][nt][3] = 0;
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
      const std::uint8_t* wg_stage = wg_smem_base + static_cast<std::size_t>(cur) * k_w_stage_bytes;
      const std::uint8_t* wu_stage = wu_smem_base + static_cast<std::size_t>(cur) * k_w_stage_bytes;
      const std::uint8_t* wgr0 = wg_stage + (warp * 16 + grp) * k_sm_wstride;
      const std::uint8_t* wgr1 = wg_stage + (warp * 16 + 8 + grp) * k_sm_wstride;
      const std::uint8_t* wur0 = wu_stage + (warp * 16 + grp) * k_sm_wstride;
      const std::uint8_t* wur1 = wu_stage + (warp * 16 + 8 + grp) * k_sm_wstride;
      const uint2 gsg0 = *reinterpret_cast<const uint2*>(wgr0 + 64);
      const uint2 gsg1 = *reinterpret_cast<const uint2*>(wgr1 + 64);
      const uint2 gsu0 = *reinterpret_cast<const uint2*>(wur0 + 64);
      const uint2 gsu1 = *reinterpret_cast<const uint2*>(wur1 + 64);
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const int p_off = (kk & 1) * 32 + c * 4;
        const bool upper = kk >= 2;
        const int gsh = (kk & 1) * 16;
        const std::uint32_t gwg0 = upper ? gsg0.y : gsg0.x;
        const std::uint32_t gwg1 = upper ? gsg1.y : gsg1.x;
        const std::uint32_t gwu0 = upper ? gsu0.y : gsu0.x;
        const std::uint32_t gwu1 = upper ? gsu1.y : gsu1.x;
        const std::uint32_t bg00 = linear::w4a8_signmag::unpack_signmag_4(
            *reinterpret_cast<const std::uint32_t*>(wgr0 + p_off), (gwg0 >> gsh) & 0xFFu, upper);
        const std::uint32_t bg01 = linear::w4a8_signmag::unpack_signmag_4(
            *reinterpret_cast<const std::uint32_t*>(wgr0 + p_off + 16), (gwg0 >> (gsh + 8)) & 0xFFu, upper);
        const std::uint32_t bg10 = linear::w4a8_signmag::unpack_signmag_4(
            *reinterpret_cast<const std::uint32_t*>(wgr1 + p_off), (gwg1 >> gsh) & 0xFFu, upper);
        const std::uint32_t bg11 = linear::w4a8_signmag::unpack_signmag_4(
            *reinterpret_cast<const std::uint32_t*>(wgr1 + p_off + 16), (gwg1 >> (gsh + 8)) & 0xFFu, upper);
        const std::uint32_t bu00 = linear::w4a8_signmag::unpack_signmag_4(
            *reinterpret_cast<const std::uint32_t*>(wur0 + p_off), (gwu0 >> gsh) & 0xFFu, upper);
        const std::uint32_t bu01 = linear::w4a8_signmag::unpack_signmag_4(
            *reinterpret_cast<const std::uint32_t*>(wur0 + p_off + 16), (gwu0 >> (gsh + 8)) & 0xFFu, upper);
        const std::uint32_t bu10 = linear::w4a8_signmag::unpack_signmag_4(
            *reinterpret_cast<const std::uint32_t*>(wur1 + p_off), (gwu1 >> gsh) & 0xFFu, upper);
        const std::uint32_t bu11 = linear::w4a8_signmag::unpack_signmag_4(
            *reinterpret_cast<const std::uint32_t*>(wur1 + p_off + 16), (gwu1 >> (gsh + 8)) & 0xFFu, upper);
        const std::uint32_t ag_kk = ag_stage + (a_off0 ^ static_cast<std::uint32_t>(kk << 5));
        const std::uint32_t au_kk = au_stage + (a_off0 ^ static_cast<std::uint32_t>(kk << 5));
#pragma unroll
        for (int mt = 0; mt < k_mt; ++mt) {
          std::uint32_t a_frag[4];
          ldmatrix_x4(a_frag, ag_kk + static_cast<std::uint32_t>(mt * 16 * k_sm_bk));
          mma_m16n8k32_s8(ig[mt][0], a_frag, bg00, bg01);
          mma_m16n8k32_s8(ig[mt][1], a_frag, bg10, bg11);
          if constexpr (!k_shared_a) {
            ldmatrix_x4(a_frag, au_kk + static_cast<std::uint32_t>(mt * 16 * k_sm_bk));
          }
          mma_m16n8k32_s8(iu[mt][0], a_frag, bu00, bu01);
          mma_m16n8k32_s8(iu[mt][1], a_frag, bu10, bu11);
        }
      }
      if (ks + 1 < n_ks) __syncthreads();
    }

    const float* csg_exp = g.channel_scale + rank_exp * g.ne;
    const float* csu_exp = g.channel_scale_up + rank_exp * g.ne;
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
  }
}


template <GemmDir k_dir>
void run_signmag_grouped(const GroupedLaunch& a) {
  constexpr bool k_is_up = (k_dir == GemmDir::up);
  const ExpertWeight& weight = *a.weight;
  const int padded_cols = weight.padded_cols > 0 ? weight.padded_cols : tela::round_up(weight.cols, 128);
  TELA_CHECK(padded_cols >= weight.cols && (padded_cols % 128) == 0,
             std::string(a.tag) + ": signmag padded_cols must be >= cols and multiple of 128");
  TELA_CHECK(a.workspace != nullptr && weight.group_scale != nullptr && weight.channel_scale != nullptr &&
                 weight.inv_smooth != nullptr,
             std::string(a.tag) + ": signmag null workspace or scale pointer");
  TELA_CHECK((reinterpret_cast<std::uintptr_t>(weight.weights) & 15u) == 0u &&
                 (reinterpret_cast<std::uintptr_t>(weight.group_scale) & 7u) == 0u &&
                 (reinterpret_cast<std::uintptr_t>(a.workspace) & 15u) == 0u,
             std::string(a.tag) + ": signmag weights/workspace must be 16-byte aligned and group_scale 8-byte aligned");

  TELA_CHECK(a.pairs <= std::numeric_limits<int>::max(), std::string(a.tag) + ": tokens * top_k exceeds INT_MAX");
  const int total_pairs = static_cast<int>(a.pairs);
  const int q_ranks = weight.row_sharded ? a.r_count : 1;
  TELA_CHECK(static_cast<unsigned>(q_ranks) <= 65535u, std::string(a.tag) + ": signmag quantize grid.y exceeds 65535");
  const std::size_t ws_bytes = linear::w4a8_signmag::workspace_bytes(
      static_cast<std::size_t>(a.pairs), weight.cols, padded_cols, a.r_count, weight.row_sharded);
  const std::size_t inv_bytes = static_cast<std::size_t>(q_ranks) * static_cast<std::size_t>(a.work->shape.experts) *
                                static_cast<std::size_t>(padded_cols) * sizeof(float);
  TELA_CHECK(!tela::overlaps(a.workspace, ws_bytes, a.x, a.x_bytes) &&
                 !tela::overlaps(a.workspace, ws_bytes, a.out, a.out_bytes) &&
                 !tela::overlaps(a.workspace, ws_bytes, weight.inv_smooth, inv_bytes),
             std::string(a.tag) + ": signmag workspace overlaps x, out, or inv_smooth");

  const std::size_t q_bytes =
      linear::w4a8_signmag::signmag_q_bytes(static_cast<std::size_t>(a.pairs), padded_cols, q_ranks);
  auto* q_a = static_cast<std::int8_t*>(a.workspace);
  auto* s_a = reinterpret_cast<float*>(static_cast<std::uint8_t*>(a.workspace) + q_bytes);

  const dim3 q_grid(static_cast<unsigned>(a.row_tiles), static_cast<unsigned>(q_ranks));
  quantize_grouped_tile_kernel<k_is_up, 0><<<q_grid, 256, 0, a.stream>>>(
      a.x, weight.inv_smooth, *a.work, q_a, s_a, total_pairs, weight.cols, padded_cols, a.in_row_stride, a.r_count,
      weight.row_sharded);
  CUDA_CHECK(cudaGetLastError());

  const SignMagArgs g{static_cast<const std::uint8_t*>(weight.weights), weight.group_scale, weight.channel_scale,
                      nullptr, nullptr, nullptr, q_a, s_a, nullptr, nullptr, a.out, *a.work, total_pairs, weight.rows,
                      padded_cols, a.r_count};
  const unsigned grid_y = static_cast<unsigned>(weight.row_sharded ? 1 : a.r_count);
  TELA_CHECK(grid_y <= 65535u, std::string(a.tag) + ": signmag GEMM grid.y exceeds 65535");
  const dim3 grid(static_cast<unsigned>(a.grid_x), grid_y);
  auto run_cfg = [&](auto rsh_c) {
    constexpr bool k_rsh = std::decay_t<decltype(rsh_c)>::value;
    dispatch_bool(a.tr == 32, [&](auto tr32_c) {
      constexpr int k_tm = std::decay_t<decltype(tr32_c)>::value ? 32 : 64;
      constexpr int k_smem = 2 * (k_tm * k_sm_bk + k_tn * k_sm_wstride);
      configure_smem<signmag_grouped_kernel<k_dir, k_tm, k_rsh>>(k_smem);
      signmag_grouped_kernel<k_dir, k_tm, k_rsh><<<grid, k_nt, k_smem, a.stream>>>(g);
      CUDA_CHECK(cudaGetLastError());
    });
  };
  if constexpr (k_is_up) {
    run_cfg(std::false_type{});
  } else {
    dispatch_bool(weight.row_sharded && a.r_count > 1, [&](auto rsh_c) { run_cfg(rsh_c); });
  }
}

}  // namespace

void launch_signmag_grouped(GemmDir dir, const GroupedLaunch& a) {
  if (dir == GemmDir::up) run_signmag_grouped<GemmDir::up>(a);
  else run_signmag_grouped<GemmDir::down>(a);
}

void launch_signmag_gate_up(const GateUpLaunch& a) {
  const ExpertWeight& gate = *a.gate;
  const ExpertWeight& up = *a.up;
  const int total_pairs = static_cast<int>(a.pairs);
  const int padded_cols = gate.padded_cols > 0 ? gate.padded_cols : tela::round_up(gate.cols, 128);
  const int up_padded = up.padded_cols > 0 ? up.padded_cols : tela::round_up(up.cols, 128);
  TELA_CHECK(padded_cols == up_padded && padded_cols >= gate.cols && (padded_cols % 128) == 0,
             "moe::wgemm_gate_up: signmag padded_cols mismatch or invalid");
  TELA_CHECK(a.workspace != nullptr && gate.group_scale != nullptr && gate.channel_scale != nullptr &&
                 gate.inv_smooth != nullptr && up.group_scale != nullptr && up.channel_scale != nullptr,
             "moe::wgemm_gate_up: signmag null workspace or scale pointer");
  TELA_CHECK((reinterpret_cast<std::uintptr_t>(gate.weights) & 15u) == 0u &&
                 (reinterpret_cast<std::uintptr_t>(up.weights) & 15u) == 0u &&
                 (reinterpret_cast<std::uintptr_t>(gate.group_scale) & 7u) == 0u &&
                 (reinterpret_cast<std::uintptr_t>(up.group_scale) & 7u) == 0u &&
                 (reinterpret_cast<std::uintptr_t>(a.workspace) & 15u) == 0u,
             "moe::wgemm_gate_up: signmag unaligned pointer");

  const bool shared_a = (up.inv_smooth == nullptr) || (up.inv_smooth == gate.inv_smooth);
  const std::size_t single_ws =
      linear::w4a8_signmag::workspace_bytes(static_cast<std::size_t>(a.pairs), gate.cols, padded_cols, a.r_count, false);
  const std::size_t ws_bytes = shared_a ? single_ws : (2u * single_ws);
  TELA_CHECK(!tela::overlaps(a.workspace, ws_bytes, a.x, a.x_bytes) &&
                 !tela::overlaps(a.workspace, ws_bytes, a.act, a.out_bytes),
             "moe::wgemm_gate_up: signmag workspace overlaps x or act");

  const std::size_t q_bytes = linear::w4a8_signmag::signmag_q_bytes(static_cast<std::size_t>(a.pairs), padded_cols, 1);
  auto* q_ag = static_cast<std::int8_t*>(a.workspace);
  auto* s_ag = reinterpret_cast<float*>(static_cast<std::uint8_t*>(a.workspace) + q_bytes);
  const dim3 q_grid(static_cast<unsigned>(a.row_tiles), 1u);
  quantize_grouped_tile_kernel<true, 0><<<q_grid, 256, 0, a.stream>>>(
      a.x, gate.inv_smooth, *a.work, q_ag, s_ag, total_pairs, gate.cols, padded_cols, a.in_row_stride, a.r_count, false);
  CUDA_CHECK(cudaGetLastError());

  std::int8_t* q_au = q_ag;
  float* s_au = s_ag;
  if (!shared_a) {
    auto* ws2 = static_cast<std::uint8_t*>(a.workspace) + single_ws;
    q_au = reinterpret_cast<std::int8_t*>(ws2);
    s_au = reinterpret_cast<float*>(ws2 + q_bytes);
    quantize_grouped_tile_kernel<true, 0><<<q_grid, 256, 0, a.stream>>>(
        a.x, up.inv_smooth, *a.work, q_au, s_au, total_pairs, up.cols, padded_cols, a.in_row_stride, a.r_count, false);
    CUDA_CHECK(cudaGetLastError());
  }

  const SignMagArgs g{static_cast<const std::uint8_t*>(gate.weights), gate.group_scale, gate.channel_scale,
                      static_cast<const std::uint8_t*>(up.weights), up.group_scale, up.channel_scale, q_ag, s_ag, q_au,
                      s_au, a.act, *a.work, total_pairs, gate.rows, padded_cols, a.r_count};
  dispatch_bool(shared_a, [&](auto sh_c) {
    constexpr bool k_sh = std::decay_t<decltype(sh_c)>::value;
    constexpr int k_smem = 2 * ((k_sh ? 1 : 2) * 32 * k_sm_bk + 2 * k_tn * k_sm_wstride);
    configure_smem<signmag_gate_up_kernel<k_sh>>(k_smem);
    signmag_gate_up_kernel<k_sh><<<dim3(a.grid_x, a.grid_y), k_nt, k_smem, a.stream>>>(g);
    CUDA_CHECK(cudaGetLastError());
  });
}

}  // namespace tela::kernels::moe::detail
