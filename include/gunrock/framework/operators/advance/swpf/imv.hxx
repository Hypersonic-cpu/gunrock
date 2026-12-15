#pragma once

#include <gunrock/framework/operators/advance/swpf/types.hxx>

namespace gunrock::operators::advance::swpf {

// Admission is the divergent stage. Refill vectors by compacting the lanes
// which found an edge, while retaining the overflow for the next live vector.
template <>
struct swpf_policy<swpf_algorithm_t::imv> {
  template <int width, int vectors, typename record_t, typename slots_t,
            typename next_t, typename discover_t, typename load_t,
            typename consume_t>
  __device__ __forceinline__ static void run(
      slots_t& slots, next_t next, discover_t discover, load_t load,
      consume_t consume) {
    const int lane = threadIdx.x % width;
    const int base = threadIdx.x - lane;
    const auto mask = (0xffffffffu >> (32 - width)) << (base % 32);
    const auto preceding = mask & ((1u << (threadIdx.x % 32)) - 1);
    constexpr int residual = vectors;
    int buffered = 0;
    bool exhausted = false;

    auto admit = [&](int slot) {
      if (exhausted)
        return 0;

      int count = buffered;
      if (count) {
        if (lane < count)
          slots.write_address(slot, slots.read_address(residual));
        // Overflow writes can overwrite the residual from the last vector.
        __syncwarp(mask);
      }
      while (true) {
        record_t record{};
        const bool valid = next(record);
        const auto active = __ballot_sync(mask, valid);
        const int added = __popc(active);
        const int rank = count + __popc(active & preceding);

        if (valid) {
          if (rank < width)
            slots.write_address_at(slot, base + rank, record);
          else
            slots.write_address_at(residual, base + rank - width, record);
        }
        count += added;
        if (count >= width || added == 0) {
          __syncwarp(mask);
          exhausted = added == 0;
          buffered = exhausted ? 0 : count - width;
          return exhausted ? count : width;
        }
        // Each wave writes disjoint entries. The next ballot rendezvous
        // comes before any lane can read the completed vector.
      }
    };

    auto refill = [&](int slot) {
      const int count = admit(slot);
      if (lane < count)
        discover(slot, slots.read_address(slot));
      return count;
    };

    int counts[vectors];
    int live = 0;
#pragma unroll
    for (int slot = 0; slot < vectors; ++slot) {
      counts[slot] = refill(slot);
      live += counts[slot];
    }

    while (live) {
#pragma unroll
      for (int slot = 0; slot < vectors; ++slot)
        if (lane < counts[slot])
          load(slot);

      live = 0;
#pragma unroll
      for (int slot = 0; slot < vectors; ++slot) {
        if (lane < counts[slot])
          consume(slot);
        // Other lanes may reuse a consumed slot during refill.
        __syncwarp(mask);
        counts[slot] = refill(slot);
        live += counts[slot];
      }
    }
  }
};

}  // namespace gunrock::operators::advance::swpf
