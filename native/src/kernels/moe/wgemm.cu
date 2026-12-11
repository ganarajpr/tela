#include "kernels/moe/wgemm_common.cuh"

namespace tela::kernels::moe {
namespace {

using detail::GateUpLaunch;
using detail::GemmDir;
using detail::GroupedLaunch;
using detail::k_tn;

template <GemmDir k_dir>
void run_grouped(const ExpertWeight& weight, const __nv_bfloat16* x, int tokens, const RouteWork& work,
                 __nv_bfloat16* out, void* workspace, cudaStream_t stream, int in_row_stride, const char* tag) {
  constexpr bool k_is_up = (k_dir == GemmDir::up);
  TELA_CHECK(tokens >= 0, std::string(tag) + ": negative tokens");
  if (tokens == 0) return;

  const Shape& s = work.shape;
  TELA_CHECK(s.hidden > 0 && s.inter > 0 && s.experts > 0 && s.top_k > 0, std::string(tag) + ": invalid shape");
  if constexpr (k_is_up) {
    TELA_CHECK(s.act == ActKind::gelu_exact, std::string(tag) + ": use wgemm_gate_up for swiglu7");
  }
  TELA_CHECK(weight.weights != nullptr && x != nullptr && out != nullptr && work.tiles_n != nullptr &&
                 work.tiles != nullptr && (k_is_up ? work.pair_token != nullptr : work.pair_dst != nullptr),
             std::string(tag) + ": null pointer");
  TELA_CHECK(weight.rows > 0 && weight.cols > 0 && weight.num_ranks > 0, std::string(tag) + ": invalid weight dims");

  const int r_count = weight.num_ranks;
  const int eff_in_stride = k_is_up ? (in_row_stride > 0 ? in_row_stride : s.hidden) : s.inter;
  if constexpr (k_is_up) {
    TELA_CHECK(in_row_stride == 0 || in_row_stride >= s.hidden, std::string(tag) + ": in_row_stride < hidden");
    TELA_CHECK(!weight.row_sharded && weight.cols == s.hidden,
               std::string(tag) + ": up weight must be col-sharded with cols == hidden");
    TELA_CHECK(weight.num_ranks * weight.rows == s.inter,
               std::string(tag) + ": up weight rows mismatch activation dim");
  } else {
    TELA_CHECK(weight.rows == s.hidden, std::string(tag) + ": down weight rows must equal hidden");
    if (weight.row_sharded) {
      TELA_CHECK(weight.num_ranks * weight.cols == s.inter,
                 std::string(tag) + ": row-sharded down weight cols must sum to inter");
    } else {
      TELA_CHECK(weight.cols == s.inter && r_count == 1,
                 std::string(tag) + ": unsharded down weight must have cols == inter and r_count == 1");
    }
  }

  const int tr = work.tile_rows > 0 ? work.tile_rows : tile_rows(tokens);
  TELA_CHECK(tr == 32 || tr == 128, std::string(tag) + ": tile_rows must be 32 or 128");
  const std::int64_t pairs = static_cast<std::int64_t>(tokens) * static_cast<std::int64_t>(s.top_k);
  const std::int64_t row_tiles_64 = (pairs + tr - 1) / tr + s.experts;
  TELA_CHECK(row_tiles_64 <= std::numeric_limits<int>::max() &&
                 (work.max_tiles == 0 || row_tiles_64 <= work.max_tiles),
             std::string(tag) + ": row_tiles exceeds capacity");
  const int row_tiles = static_cast<int>(row_tiles_64);
  const std::int64_t grid_x_64 = static_cast<std::int64_t>(tela::div_up(weight.rows, k_tn)) * row_tiles_64;
  TELA_CHECK(grid_x_64 <= std::numeric_limits<int>::max(), std::string(tag) + ": grid_x exceeds INT_MAX");
  const int grid_x = static_cast<int>(grid_x_64);
  const std::size_t x_bytes =
      k_is_up ? ((static_cast<std::size_t>(tokens - 1) * static_cast<std::size_t>(eff_in_stride) +
                  static_cast<std::size_t>(s.hidden)) *
                 sizeof(__nv_bfloat16))
              : (static_cast<std::size_t>(pairs) * static_cast<std::size_t>(s.inter) * sizeof(__nv_bfloat16));
  const std::size_t out_bytes =
      static_cast<std::size_t>(pairs) * static_cast<std::size_t>(k_is_up ? s.inter : s.hidden) * sizeof(__nv_bfloat16);
  TELA_CHECK(!tela::overlaps(out, out_bytes, x, x_bytes), std::string(tag) + ": out overlaps x");

  const GroupedLaunch a{&weight, x,         pairs,  x_bytes, out_bytes, &work,  out,
                        workspace, tr,      row_tiles, grid_x, r_count,  eff_in_stride, stream, tag};
  if (s.fmt == Format::bf16) detail::launch_bf16_grouped(k_dir, a);
  else if (s.fmt == Format::int8) detail::launch_int8_grouped(k_dir, a);
  else detail::launch_signmag_grouped(k_dir, a);
}

}  // namespace

void wgemm_up(const ExpertWeight& weight, const __nv_bfloat16* x, int tokens, const RouteWork& work,
              __nv_bfloat16* act, void* workspace, cudaStream_t stream, int in_row_stride) {
  run_grouped<GemmDir::up>(weight, x, tokens, work, act, workspace, stream, in_row_stride, "moe::wgemm_up");
}

void wgemm_gate_up(const ExpertWeight& gate, const ExpertWeight& up, const __nv_bfloat16* x, int tokens,
                   const RouteWork& work, __nv_bfloat16* act, void* workspace, cudaStream_t stream,
                   int in_row_stride) {
  constexpr const char* tag = "moe::wgemm_gate_up";
  TELA_CHECK(tokens >= 0, "moe::wgemm_gate_up: negative tokens");
  if (tokens == 0) return;

  const Shape& s = work.shape;
  TELA_CHECK(s.hidden > 0 && s.inter > 0 && s.experts > 0 && s.top_k > 0, "moe::wgemm_gate_up: invalid shape");
  TELA_CHECK(s.act == ActKind::swiglu7, "moe::wgemm_gate_up: requires ActKind::swiglu7");
  TELA_CHECK(in_row_stride == 0 || in_row_stride >= s.hidden, "moe::wgemm_gate_up: in_row_stride < hidden");
  TELA_CHECK(gate.weights != nullptr && up.weights != nullptr && x != nullptr && act != nullptr &&
                 work.tiles_n != nullptr && work.tiles != nullptr && work.pair_token != nullptr,
             "moe::wgemm_gate_up: null pointer");
  TELA_CHECK(!gate.row_sharded && !up.row_sharded && gate.cols == s.hidden && up.cols == s.hidden,
             "moe::wgemm_gate_up: gate/up must be col-sharded with cols == hidden");
  TELA_CHECK(gate.rows > 0 && gate.rows == up.rows && gate.num_ranks > 0 && gate.num_ranks == up.num_ranks &&
                 gate.num_ranks * gate.rows == s.inter,
             "moe::wgemm_gate_up: gate/up dim mismatch");

  const int r_count = gate.num_ranks;
  const int eff_in_stride = in_row_stride > 0 ? in_row_stride : s.hidden;
  const int tr = work.tile_rows > 0 ? work.tile_rows : tile_rows(tokens);
  TELA_CHECK(tr == 32 || tr == 128, "moe::wgemm_gate_up: tile_rows must be 32 or 128");
  const std::int64_t pairs = static_cast<std::int64_t>(tokens) * static_cast<std::int64_t>(s.top_k);
  TELA_CHECK(pairs <= std::numeric_limits<int>::max(), "moe::wgemm_gate_up: tokens * top_k exceeds INT_MAX");
  const std::int64_t row_tiles_64 = (pairs + tr - 1) / tr + s.experts;
  TELA_CHECK(row_tiles_64 <= std::numeric_limits<int>::max() &&
                 (work.max_tiles == 0 || row_tiles_64 <= work.max_tiles),
             "moe::wgemm_gate_up: row_tiles exceeds capacity");
  const int row_tiles = static_cast<int>(row_tiles_64);
  const std::int64_t grid_x_64 = static_cast<std::int64_t>(tela::div_up(gate.rows, k_tn)) * row_tiles_64;
  TELA_CHECK(grid_x_64 <= std::numeric_limits<int>::max(), "moe::wgemm_gate_up: grid_x exceeds INT_MAX");
  const unsigned grid_x = static_cast<unsigned>(grid_x_64);
  const unsigned grid_y = static_cast<unsigned>(r_count);
  TELA_CHECK(grid_y <= 65535u, "moe::wgemm_gate_up: grid.y exceeds 65535");
  const std::size_t x_bytes =
      (static_cast<std::size_t>(tokens - 1) * static_cast<std::size_t>(eff_in_stride) +
       static_cast<std::size_t>(s.hidden)) *
      sizeof(__nv_bfloat16);
  const std::size_t out_bytes =
      static_cast<std::size_t>(pairs) * static_cast<std::size_t>(s.inter) * sizeof(__nv_bfloat16);
  TELA_CHECK(!tela::overlaps(act, out_bytes, x, x_bytes), "moe::wgemm_gate_up: act overlaps x");

  const GateUpLaunch a{&gate,  &up,       x,      pairs,   x_bytes,      out_bytes, &work, act,
                       workspace, row_tiles, grid_x, grid_y,  r_count,      eff_in_stride, stream, tag};
  if (s.fmt == Format::bf16) detail::launch_bf16_gate_up(a);
  else if (s.fmt == Format::int8) detail::launch_int8_gate_up(a);
  else detail::launch_signmag_gate_up(a);
}

void wgemm_down(const ExpertWeight& weight, const __nv_bfloat16* act, int tokens, const RouteWork& work,
                __nv_bfloat16* down, void* workspace, cudaStream_t stream) {
  run_grouped<GemmDir::down>(weight, act, tokens, work, down, workspace, stream, 0, "moe::wgemm_down");
}

}  // namespace tela::kernels::moe
