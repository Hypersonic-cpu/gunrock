#pragma once

#include <gunrock/framework/operators/advance/swpf/types.hxx>

namespace gunrock::operators::advance::swpf {

// One divergent stage, admission from the merge cursor. Once packed, every
// record follows the same CSR resolution and application stages.
template <>
struct swpf_policy<swpf_algorithm_t::imv> {
  template <typename record_t, typename slots_t, typename next_t,
            typename discover_t, typename load_t, typename consume_t>
  __device__ __forceinline__ static void run(
      int width, int vectors, slots_t& slots, next_t next, discover_t discover,
      load_t load, consume_t consume) {
    const int lane = threadIdx.x % width;
    const int base = threadIdx.x - lane;
    const int warp_base = base % 32;
    const auto mask = (0xffffffffu >> (32 - width)) << warp_base;
    const auto preceding = mask & ((1u << (threadIdx.x % 32)) - 1);
    const int residual = vectors;
    int buffered = 0;
    bool exhausted = false;
    int counts[swpf_v2_max_slots]{};
    bool resolved[swpf_v2_max_slots]{};
    int live = 0;

    auto admit = [&](int slot) {
      while (!exhausted && buffered < width) {
        record_t record{};
        const bool valid = next(record);
        const auto active = __ballot_sync(mask, valid);
        const int added = __popc(active);
        const int rank = buffered + __popc(active & preceding);
        // Read the old residual before replacing it with the overflow.
        if (lane < buffered)
          slots.write(slot, slots.read(residual));
        __syncwarp(mask);
        if (valid) {
          if (rank < width)
            slots.write_at(slot, base + rank, record);
          else
            slots.write_at(residual, base + rank - width, record);
        }
        __syncwarp(mask);
        const int total = buffered + added;
        if (total >= width) {
          buffered = total - width;
          return width;
        }
        if (added == 0) {
          exhausted = true;
          buffered = 0;
          return total;
        }
        // Preserve this partial vector for its next admission wave.
        if (lane < total)
          slots.write(residual, slots.read(slot));
        __syncwarp(mask);
        buffered = total;
      }
      return 0;
    };

    auto refill = [&](int slot) {
      counts[slot] = admit(slot);
      resolved[slot] = false;
      if (counts[slot]) {
        if (lane < counts[slot])
          discover(slot, slots.read(slot));
        ++live;
      }
    };

    for (int slot = 0; slot < vectors; ++slot)
      refill(slot);
    for (int slot = 0; live; slot = (slot + 1) % vectors) {
      if (counts[slot] == 0)
        continue;
      if (!resolved[slot]) {
        if (lane < counts[slot])
          load(slot);
        resolved[slot] = true;
      } else {
        if (lane < counts[slot])
          consume(slot);
        __syncwarp(mask);
        --live;
        refill(slot);
      }
    }
  }
};

}  // namespace gunrock::operators::advance::swpf
