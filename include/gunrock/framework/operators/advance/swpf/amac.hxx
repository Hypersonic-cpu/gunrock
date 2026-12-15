#pragma once

#include <gunrock/framework/operators/advance/swpf/types.hxx>

namespace gunrock::operators::advance::swpf {

template <>
struct swpf_policy<swpf_algorithm_t::amac> {
  // Advance each live chain one dependency at a time. CSR has a fixed
  // successor for each stage, so all occupied slots reach the same stage
  // after a full round. Admission stops at the first empty slot.
  template <int capacity, typename record_t, typename next_t,
            typename discover_t, typename load_t, typename consume_t>
  __device__ __forceinline__ static void run(
      next_t next, discover_t discover, load_t load, consume_t consume) {
    auto admit = [&](int slot) {
      record_t record{};
      if (!next(record))
        return false;
      discover(slot, record);
      return true;
    };

    int live = 0;
#pragma unroll
    for (int slot = 0; slot < capacity; ++slot) {
      if (!admit(slot))
        break;
      ++live;
    }

    while (live) {
#pragma unroll
      for (int slot = 0; slot < capacity; ++slot)
        if (slot < live)
          load(slot);

      int refilled = 0;
#pragma unroll
      for (int slot = 0; slot < capacity; ++slot) {
        if (slot < live) {
          consume(slot);
          if (live == capacity && slot == refilled && admit(slot))
            ++refilled;
        }
      }
      live = refilled;
    }
  }
};

}  // namespace gunrock::operators::advance::swpf
