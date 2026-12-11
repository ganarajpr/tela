#include "check.h"
#include "core/check.h"
#include "core/math.h"
#include "gpu/profile.h"
#include "kernels/attn/attn.h"
#include "kernels/attn/phases.h"
#include "models/magi2/kernels/patch.h"
#include "test_gpu_utils.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

using namespace tela;
using check::error_of;
using check::require;
using test_gpu::DeviceBuf;
using test_gpu::Rng;

float rand_range(Rng& rng, float lo, float hi) { return lo + (hi - lo) * static_cast<float>(rng.uniform()); }

void fp64_listed_gqa_masked(const std::vector<__nv_bfloat16>& q, const std::vector<__nv_bfloat16>& k,
                            const std::vector<__nv_bfloat16>& v, int q_rows, int kv_rows, int heads, int kv_heads,
                            int q_tile_rows, const std::vector<std::int32_t>& offsets,
                            const std::vector<std::int32_t>& keys, bool per_head,
                            const std::vector<std::uint64_t>& tile_valid_mask, std::vector<double>& out) {
  constexpr int d = attn::head_dim;
  const int group = heads / kv_heads;
  const int q_tiles = div_up(q_rows, q_tile_rows);
  const double scale = 1.0 / std::sqrt(double(d));
  out.assign(std::size_t(q_rows) * heads * d, 0.0);

  for (int h = 0; h < heads; ++h) {
    const int kv_h = h / group;
    const std::int32_t* h_offs = per_head ? (offsets.data() + std::size_t(h) * (q_tiles + 1)) : offsets.data();
    for (int qi = 0; qi < q_rows; ++qi) {
      const int qt = qi / q_tile_rows;
      const int beg = h_offs[qt], end = h_offs[qt + 1];
      const __nv_bfloat16* qp = q.data() + (std::size_t(qi) * heads + h) * d;
      double m = -1.0e300;
      bool any = false;
      std::vector<std::pair<int, double>> active;
      for (int j = beg; j < end; ++j) {
        const int kt = keys[static_cast<std::size_t>(j)];
        const std::uint64_t mask = tile_valid_mask[static_cast<std::size_t>(kt)];
        for (int loc = 0; loc < attn::tile; ++loc) {
          const int ki = kt * attn::tile + loc;
          if (ki >= kv_rows || (((mask >> loc) & 1ULL) == 0ULL)) continue;
          const __nv_bfloat16* kp = k.data() + (std::size_t(ki) * kv_heads + kv_h) * d;
          double dot = 0.0;
          for (int c = 0; c < d; ++c) dot += double(__bfloat162float(qp[c])) * double(__bfloat162float(kp[c]));
          const double s = dot * scale;
          active.emplace_back(ki, s);
          if (!any || s > m) m = s;
          any = true;
        }
      }
      if (!any) continue;
      double denom = 0.0;
      double acc[d] = {};
      for (const auto& [ki, s] : active) {
        const double w = std::exp(s - m);
        denom += w;
        const __nv_bfloat16* vp = v.data() + (std::size_t(ki) * kv_heads + kv_h) * d;
        for (int c = 0; c < d; ++c) acc[c] += w * double(__bfloat162float(vp[c]));
      }
      double* op = out.data() + (std::size_t(qi) * heads + h) * d;
      for (int c = 0; c < d; ++c) op[c] = acc[c] / denom;
    }
  }
}

void test_validate_listed_guards() {
  const std::vector<std::int32_t> good_offs = {3, 5, 7};
  const std::vector<std::int32_t> good_keys = {99, 99, 99, 0, 2, 1, 3};
  attn::validate_listed_tiles(good_offs, good_keys, 2, 4);

  const std::vector<std::int32_t> neg_offs = {-1, 1};
  require(!error_of([&] { attn::validate_listed_tiles(neg_offs, good_keys, 1, 4); }).empty(),
          "validate_listed_tiles must reject negative offsets[0]");

  const std::vector<std::int32_t> non_mono = {2, 1, 3};
  require(!error_of([&] { attn::validate_listed_tiles(non_mono, good_keys, 2, 4); }).empty(),
          "validate_listed_tiles must reject non-monotonic offsets");

  const std::vector<std::int32_t> oob_offs = {0, 2};
  const std::vector<std::int32_t> oob_keys = {0, 4};
  require(!error_of([&] { attn::validate_listed_tiles(oob_offs, oob_keys, 1, 4); }).empty(),
          "validate_listed_tiles must reject key >= kv_tiles");

  const std::vector<std::int32_t> neg_keys = {0, -1};
  require(!error_of([&] { attn::validate_listed_tiles(oob_offs, neg_keys, 1, 4); }).empty(),
          "validate_listed_tiles must reject key < 0");
}

void test_listed_gqa_path(const gpu::Facts& facts, attn::Path path, const char* name, int q_tile_rows, bool per_head,
                          float tol) {
  constexpr int k_heads = 32, k_kv_heads = 8, k_d = attn::head_dim;
  const int q_rows = q_tile_rows * 2 + 17;
  const int kv_tiles = 6;
  const int kv_rows = kv_tiles * attn::tile - 11;
  const int q_tiles = div_up(q_rows, q_tile_rows);

  std::vector<std::uint64_t> hmask(static_cast<std::size_t>(kv_tiles), ~0ULL);
  hmask[1] = (1ULL << 48) - 1ULL;
  hmask[3] = 0x00FF00FFFF00FFFFULL;
  const int tail_rem = kv_rows - (kv_tiles - 1) * attn::tile;
  hmask[kv_tiles - 1] = (1ULL << tail_rem) - 1ULL;

  Rng rng(0xBADC0FFEULL + static_cast<std::uint64_t>(path) * 17 + static_cast<std::uint64_t>(q_tile_rows) +
          (per_head ? 100 : 0));
  std::vector<__nv_bfloat16> hq(std::size_t(q_rows) * k_heads * k_d);
  std::vector<__nv_bfloat16> hk(std::size_t(kv_rows) * k_kv_heads * k_d);
  std::vector<__nv_bfloat16> hv(std::size_t(kv_rows) * k_kv_heads * k_d);
  for (__nv_bfloat16& x : hq) x = __float2bfloat16(rand_range(rng, -0.8f, 0.8f));
  for (int ki = 0; ki < kv_rows; ++ki) {
    const int kt = ki / attn::tile;
    const int loc = ki % attn::tile;
    const bool valid = ((hmask[static_cast<std::size_t>(kt)] >> loc) & 1ULL) != 0ULL;
    for (int kh = 0; kh < k_kv_heads; ++kh) {
      for (int c = 0; c < k_d; ++c) {
        const std::size_t idx = (std::size_t(ki) * k_kv_heads + kh) * k_d + c;
        if (valid) {
          hk[idx] = __float2bfloat16(rand_range(rng, -0.8f, 0.8f));
          hv[idx] = __float2bfloat16(rand_range(rng, -0.8f, 0.8f) + ((kh & 1) ? 0.5f : -0.5f));
        } else {
          hk[idx] = __float2bfloat16(50.0f);
          hv[idx] = __float2bfloat16(100.0f);
        }
      }
    }
  }

  const int head_tables = per_head ? k_heads : 1;
  constexpr int k_shift = 5;
  std::vector<std::int32_t> hkeys(k_shift, 999);
  std::vector<std::int32_t> hoffs(std::size_t(head_tables) * (q_tiles + 1), 0);
  for (int ht = 0; ht < head_tables; ++ht) {
    hoffs[std::size_t(ht) * (q_tiles + 1)] = static_cast<std::int32_t>(hkeys.size());
    for (int qt = 0; qt < q_tiles; ++qt) {
      if (qt == 1 && !per_head) {
        hkeys.push_back(1);
        hkeys.push_back(3);
        hkeys.push_back(kv_tiles - 1);
      } else if (qt == 2 && ht == 0 && !per_head) {
      } else {
        for (int kt = 0; kt < kv_tiles; ++kt) {
          if (((qt + kt + ht) & 1) == 0 || kt == 1 || kt == kv_tiles - 1) hkeys.push_back(kt);
        }
      }
      hoffs[std::size_t(ht) * (q_tiles + 1) + qt + 1] = static_cast<std::int32_t>(hkeys.size());
    }
    attn::validate_listed_tiles(
        std::span<const std::int32_t>(hoffs).subspan(std::size_t(ht) * (q_tiles + 1), static_cast<std::size_t>(q_tiles + 1)),
        hkeys, q_tiles, kv_tiles);
  }

  DeviceBuf<__nv_bfloat16> dq(hq), dk(hk), dv(hv), dout(std::size_t(q_rows) * k_heads * k_d);
  DeviceBuf<std::int32_t> doffs(hoffs), dkeys(hkeys);
  DeviceBuf<std::uint64_t> dmask(hmask);
  const std::size_t ws_bytes = attn::workspace_bytes(path, q_rows, k_heads, kv_rows, k_kv_heads, attn::Keys::listed);
  DeviceBuf<std::byte> dws(ws_bytes);

  attn::Args a{};
  a.q = dq.ptr;
  a.k = dk.ptr;
  a.v = dv.ptr;
  a.rows = q_rows;
  a.kv_rows = kv_rows;
  a.heads = k_heads;
  a.kv_heads = k_kv_heads;
  a.device = gpu::device(facts);
  a.path = path;
  a.workspace = dws.ptr;
  a.workspace_bytes = ws_bytes;
  a.out = dout.ptr;
  a.tile_valid_mask = dmask.ptr;

  attn::Plan p{};
  p.keys = attn::Keys::listed;
  p.tile_offsets = doffs.ptr;
  p.tile_keys = dkeys.ptr;
  p.listed_per_head = per_head;
  p.listed_q_tile_rows = q_tile_rows;
  p.rows = {.active_rows = q_rows, .reuse = attn::Reuse::none};

  attn::attend(a, p, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());

  const std::vector<__nv_bfloat16> got = dout.download();
  std::vector<double> ref;
  fp64_listed_gqa_masked(hq, hk, hv, q_rows, kv_rows, k_heads, k_kv_heads, q_tile_rows, hoffs, hkeys, per_head, hmask,
                         ref);

  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const float g = __bfloat162float(got[i]);
    require(std::isfinite(g), "non-finite output in listed GQA oracle");
    const double diff = double(g) - ref[i];
    num += diff * diff;
    den += ref[i] * ref[i];
  }
  const double err = den > 1e-12 ? std::sqrt(num / den) : std::sqrt(num);
  std::printf("[listed-gqa] %-13s qtile=%-3d per_head=%d rel_l2=%.5f\n", name, q_tile_rows, int(per_head), err);
  require(err < tol, "listed GQA masked oracle exceeded tolerance");
}

void test_empty_tile_mask_and_t_mod_8(const gpu::Facts& facts, attn::Path path, const char* name, float tol) {
  constexpr int k_heads = 16, k_kv_heads = 4, k_d = attn::head_dim;
  constexpr int k_q_tile_rows = attn::tile;
  const int q_rows = 128;
  const int kv_tiles = 4;
  const int kv_rows = kv_tiles * attn::tile;

  std::vector<std::uint64_t> hmask = {0ULL, 0x0000FFFF0000FFFFULL, 0ULL, ~0ULL};
  Rng rng(0xE071711EULL + static_cast<std::uint64_t>(path) * 31);
  std::vector<__nv_bfloat16> hq(std::size_t(q_rows) * k_heads * k_d);
  std::vector<__nv_bfloat16> hk(std::size_t(kv_rows) * k_kv_heads * k_d);
  std::vector<__nv_bfloat16> hv(std::size_t(kv_rows) * k_kv_heads * k_d);
  for (int qi = 0; qi < q_rows; ++qi) {
    const bool zero_q = (qi == 0 || qi == 7 || qi == 64);
    for (int h = 0; h < k_heads; ++h) {
      for (int c = 0; c < k_d; ++c) {
        hq[(std::size_t(qi) * k_heads + h) * k_d + c] =
            __float2bfloat16(zero_q ? 0.0f : rand_range(rng, -0.8f, 0.8f));
      }
    }
  }
  for (int ki = 0; ki < kv_rows; ++ki) {
    const bool valid = ((hmask[static_cast<std::size_t>(ki / attn::tile)] >> (ki % attn::tile)) & 1ULL) != 0ULL;
    for (int kh = 0; kh < k_kv_heads; ++kh) {
      for (int c = 0; c < k_d; ++c) {
        const std::size_t idx = (std::size_t(ki) * k_kv_heads + kh) * k_d + c;
        hk[idx] = __float2bfloat16(valid ? rand_range(rng, -0.8f, 0.8f) : 50.0f);
        hv[idx] = __float2bfloat16(valid ? (rand_range(rng, -0.8f, 0.8f) + ((kh & 1) ? 0.4f : -0.4f)) : 100.0f);
      }
    }
  }

  const std::vector<std::int32_t> hoffs = {0, 4, 6};
  const std::vector<std::int32_t> hkeys = {0, 1, 2, 3, 0, 2};
  DeviceBuf<__nv_bfloat16> dq(hq), dk(hk), dv(hv), dout(std::size_t(q_rows) * k_heads * k_d);
  DeviceBuf<std::int32_t> doffs(hoffs), dkeys(hkeys);
  DeviceBuf<std::uint64_t> dmask(hmask);
  const std::size_t ws_bytes = attn::workspace_bytes(path, q_rows, k_heads, kv_rows, k_kv_heads, attn::Keys::listed);
  DeviceBuf<std::byte> dws(ws_bytes);

  attn::Args a{};
  a.q = dq.ptr;
  a.k = dk.ptr;
  a.v = dv.ptr;
  a.rows = q_rows;
  a.kv_rows = kv_rows;
  a.heads = k_heads;
  a.kv_heads = k_kv_heads;
  a.device = gpu::device(facts);
  a.path = path;
  a.workspace = dws.ptr;
  a.workspace_bytes = ws_bytes;
  a.out = dout.ptr;
  a.tile_valid_mask = dmask.ptr;

  attn::Plan p{};
  p.keys = attn::Keys::listed;
  p.tile_offsets = doffs.ptr;
  p.tile_keys = dkeys.ptr;
  p.listed_q_tile_rows = k_q_tile_rows;
  p.rows = {.active_rows = q_rows, .reuse = attn::Reuse::none};

  attn::attend(a, p, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());

  const std::vector<__nv_bfloat16> got = dout.download();
  std::vector<double> ref;
  fp64_listed_gqa_masked(hq, hk, hv, q_rows, kv_rows, k_heads, k_kv_heads, k_q_tile_rows, hoffs, hkeys, false, hmask,
                         ref);
  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const float g = __bfloat162float(got[i]);
    require(std::isfinite(g), "non-finite output on all-zero tile_valid_mask regression");
    const double diff = double(g) - ref[i];
    num += diff * diff;
    den += ref[i] * ref[i];
  }
  const double err = den > 1e-12 ? std::sqrt(num / den) : std::sqrt(num);
  std::printf("[empty-tile] %-13s rel_l2=%.5f\n", name, err);
  require(err < tol, "all-zero tile_valid_mask regression exceeded tolerance");

  for (int t_tok : {9, 10, 11, 12}) {
    const auto csr = magi2::kernels::build_block_window_csr({t_tok, 4, 4, 8, 4, 4, 2, 2, 2, 16, k_q_tile_rows});
    const int n_pad = csr.total_padded_tokens;
    std::vector<__nv_bfloat16> tq(std::size_t(n_pad) * k_heads * k_d);
    std::vector<__nv_bfloat16> tk(std::size_t(n_pad) * k_kv_heads * k_d);
    std::vector<__nv_bfloat16> tv(std::size_t(n_pad) * k_kv_heads * k_d);
    for (__nv_bfloat16& x : tq) x = __float2bfloat16(rand_range(rng, -0.7f, 0.7f));
    for (int ki = 0; ki < n_pad; ++ki) {
      const bool valid = ((csr.tile_valid_mask[static_cast<std::size_t>(ki / attn::tile)] >> (ki % attn::tile)) & 1ULL) != 0ULL;
      for (int kh = 0; kh < k_kv_heads; ++kh) {
        for (int c = 0; c < k_d; ++c) {
          const std::size_t idx = (std::size_t(ki) * k_kv_heads + kh) * k_d + c;
          tk[idx] = __float2bfloat16(valid ? rand_range(rng, -0.7f, 0.7f) : 50.0f);
          tv[idx] = __float2bfloat16(valid ? (rand_range(rng, -0.7f, 0.7f) + ((kh & 1) ? 0.4f : -0.4f)) : 100.0f);
        }
      }
    }

    DeviceBuf<__nv_bfloat16> dtq(tq), dtk(tk), dtv(tv), dtout(std::size_t(n_pad) * k_heads * k_d);
    DeviceBuf<std::int32_t> dtoffs(csr.tile_offsets), dtkeys(csr.tile_keys);
    DeviceBuf<std::uint64_t> dtmask(csr.tile_valid_mask);
    const std::size_t tws = attn::workspace_bytes(path, n_pad, k_heads, n_pad, k_kv_heads, attn::Keys::listed);
    DeviceBuf<std::byte> dtws(tws);

    attn::Args ta{};
    ta.q = dtq.ptr;
    ta.k = dtk.ptr;
    ta.v = dtv.ptr;
    ta.rows = n_pad;
    ta.kv_rows = n_pad;
    ta.heads = k_heads;
    ta.kv_heads = k_kv_heads;
    ta.device = gpu::device(facts);
    ta.path = path;
    ta.workspace = dtws.ptr;
    ta.workspace_bytes = tws;
    ta.out = dtout.ptr;
    ta.tile_valid_mask = dtmask.ptr;

    attn::Plan tp{};
    tp.keys = attn::Keys::listed;
    tp.tile_offsets = dtoffs.ptr;
    tp.tile_keys = dtkeys.ptr;
    tp.listed_q_tile_rows = k_q_tile_rows;
    tp.rows = {.active_rows = n_pad, .reuse = attn::Reuse::none};

    attn::attend(ta, tp, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    const std::vector<__nv_bfloat16> tgot = dtout.download();
    std::vector<double> tref;
    fp64_listed_gqa_masked(tq, tk, tv, n_pad, n_pad, k_heads, k_kv_heads, k_q_tile_rows, csr.tile_offsets,
                           csr.tile_keys, false, csr.tile_valid_mask, tref);
    double tnum = 0.0, tden = 0.0;
    for (int qi = 0; qi < n_pad; ++qi) {
      const bool q_valid = ((csr.tile_valid_mask[static_cast<std::size_t>(qi / attn::tile)] >> (qi % attn::tile)) & 1ULL) != 0ULL;
      if (!q_valid) continue;
      for (int h = 0; h < k_heads; ++h) {
        for (int c = 0; c < k_d; ++c) {
          const std::size_t idx = (std::size_t(qi) * k_heads + h) * k_d + c;
          const float g = __bfloat162float(tgot[idx]);
          require(std::isfinite(g), "non-finite output on t_tok%8 in {1..4} CSR oracle");
          const double diff = double(g) - tref[idx];
          tnum += diff * diff;
          tden += tref[idx] * tref[idx];
        }
      }
    }
    const double terr = tden > 1e-12 ? std::sqrt(tnum / tden) : std::sqrt(tnum);
    std::printf("[t-mod-8] %-13s t=%d rel_l2=%.5f (num=%.5f den=%.5f)\n", name, t_tok, terr, std::sqrt(tnum), std::sqrt(tden));
    require(terr < tol, "t_tok%8 in {1..4} CSR oracle exceeded tolerance");
  }
}

}  // namespace

int main() {
  return test_gpu::run("magi2_attn_listed_gqa_oracle", [] {
    const test_gpu::VramScope vram;
    test_validate_listed_guards();
    const gpu::Facts facts = gpu::read(0);
    for (int qtile : {64, 128}) {
      for (bool per_head : {false, true}) {
        test_listed_gqa_path(facts, attn::Path::mma_int8_f16, "mma_int8_f16", qtile, per_head, 1.0e-2f);
        test_listed_gqa_path(facts, attn::Path::mma_int8, "mma_int8", qtile, per_head, 1.5e-2f);
        if (facts.has_fp8) test_listed_gqa_path(facts, attn::Path::mma_fp8, "mma_fp8", qtile, per_head, 1.0e-2f);
        if (facts.has_fp4) test_listed_gqa_path(facts, attn::Path::mma_fp4, "mma_fp4", qtile, per_head, 2.5e-2f);
      }
    }
    test_empty_tile_mask_and_t_mod_8(facts, attn::Path::mma_int8_f16, "mma_int8_f16", 1.0e-2f);
    test_empty_tile_mask_and_t_mod_8(facts, attn::Path::mma_int8, "mma_int8", 1.5e-2f);
    if (facts.has_fp8) test_empty_tile_mask_and_t_mod_8(facts, attn::Path::mma_fp8, "mma_fp8", 1.0e-2f);
    if (facts.has_fp4) test_empty_tile_mask_and_t_mod_8(facts, attn::Path::mma_fp4, "mma_fp4", 2.5e-2f);
    vram.check_clean("magi2_attn_listed_gqa_oracle");
  });
}
