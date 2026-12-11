#include "check.h"
#include "core/arena.h"
#include "models/h3/dit_sampler_internal.h"

#include <vector>

using namespace h3;

namespace {

constexpr int k_setup = 0, k_attend = 4, k_head = 7;  // mirrors the Phase enum in dit_sampler.cpp

bool overlaps(const Placement& p, const std::vector<Slot>& slots, std::size_t a, std::size_t b) {
  return p.offsets[a] < p.offsets[b] + slots[b].bytes && p.offsets[b] < p.offsets[a] + slots[a].bytes;
}

// Spectral Tracing rewrites positions/curve_t between steps; a slot that ends at setup shares bytes with attention
// scratch, so those rewrites land on live attention memory (the chunked Spark + Spectral audio garble).
void test_setup_only_slot_aliases_attention_scratch() {
  std::vector<Slot> slots{{4096, k_setup, k_setup}, {4096, k_attend, k_attend}};
  check::require(overlaps(arena::pack_slots(slots), slots, 0, 1), "a setup-only slot is reused by attend-phase scratch");
  slots[0].last = k_head;
  check::require(!overlaps(arena::pack_slots(slots), slots, 0, 1), "a slot live through head never shares attend scratch");
}

void test_spectral_slots_outlive_setup() {
  using model::detail::slot_outlives_setup;
  check::require(!slot_outlives_setup(false, false), "static layout, no spectral: positions end at setup");
  check::require(slot_outlives_setup(true, false), "dynamic no-kf layout: positions outlive setup");
  check::require(slot_outlives_setup(false, true), "spectral tracing: positions and curve_t outlive setup");
  check::require(slot_outlives_setup(true, true), "both: outlive setup");
}

}

int main() {
  return check::run("spectral_arena_lifetime", [] {
    test_setup_only_slot_aliases_attention_scratch();
    test_spectral_slots_outlive_setup();
  });
}
