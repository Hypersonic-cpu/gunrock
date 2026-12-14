#pragma once

#include <gunrock/framework/operators/advance/swpf/types.hxx>

namespace gunrock::operators::advance::swpf {

template <>
struct swpf_policy<swpf_algorithm_t::amac> {
  // Fixed-length chaining visits and retires slots in admission order.
  // A completed slot is immediately refilled while other records stay live.
  template <typename record_t, typename next_t, typename discover_t,
            typename load_t, typename consume_t>
  __device__ __forceinline__ static void run(
      int capacity, next_t next, discover_t discover, load_t load,
      consume_t consume) {
    enum class stage : unsigned char { empty, address, loaded };
    stage states[swpf_v2_max_slots]{};
    int live = 0;
    bool exhausted = false;
    auto admit = [&](int slot) {
      record_t record{};
      if (!exhausted && next(record)) {
        discover(slot, record);
        states[slot] = stage::address;
        ++live;
      } else {
        exhausted = true;
      }
    };

    for (int slot = 0; slot < capacity; ++slot)
      admit(slot);
    for (int slot = 0; live > 0; slot = (slot + 1) % capacity) {
      switch (states[slot]) {
        case stage::address:
          load(slot);
          states[slot] = stage::loaded;
          break;
        case stage::loaded:
          consume(slot);
          states[slot] = stage::empty;
          --live;
          admit(slot);
          break;
        case stage::empty:
          break;
      }
    }
  }
};

}  // namespace gunrock::operators::advance::swpf
