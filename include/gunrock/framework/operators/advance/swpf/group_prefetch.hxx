#pragma once

#include <gunrock/framework/operators/advance/swpf/types.hxx>

namespace gunrock::operators::advance::swpf {

template <>
struct swpf_policy<swpf_algorithm_t::gp> {
  template <typename record_t, int max_slots, typename next_t,
            typename discover_t, typename load_t, typename loaded_t,
            typename consume_t, typename finish_t>
  __device__ __forceinline__ static void run_grouped(
      int group, const int& remaining, next_t next, discover_t discover,
      load_t load, loaded_t loaded, consume_t consume, finish_t finish) {
    // remaining counts merge items, which bounds the number of actual edges.
    while (remaining > 0) {
      int count = 0;
#pragma unroll
      for (int slot = 0; slot < max_slots; ++slot) {
        record_t record{};
        if (slot >= group || remaining == 0 || !next(record))
          break;
        discover(slot, record);
        ++count;
      }
      if (count == 0)
        break;
#pragma unroll
      for (int slot = 0; slot < max_slots; ++slot)
        if (slot < count)
          load(slot);
      finish();
#pragma unroll
      for (int slot = 0; slot < max_slots; ++slot)
        if (slot < count)
          loaded(slot);
#pragma unroll
      for (int slot = 0; slot < max_slots; ++slot)
        if (slot < count)
          consume(slot);
      // A partial batch exhausted the cursor, including any row ends.
      if (count < group)
        break;
    }
  }

  template <int distance,
            int max_edges,
            swpf_target_t target,
            typename graph_t,
            typename next_t,
            typename consume_t,
            typename state_prefetch_t>
  __device__ __forceinline__ static void run(const graph_t& graph,
                                             next_t next,
                                             consume_t consume,
                                             state_prefetch_t state_prefetch) {
    edge_record_t<graph_t> records[distance];
    while (true) {
      int count = 0;
      // next() skips row boundaries: every occupied slot is an actual edge.
#pragma unroll
      for (int i = 0; i < distance; ++i) {
        if (!next(records[i]))
          break;
        prepare<target, state_prefetch_t>(graph, records[i]);
        ++count;
      }
      if (count == 0)
        break;
#pragma unroll
      for (int i = 0; i < distance; ++i)
        if (i < count)
          prefetch<target>(graph, records[i], state_prefetch);
#pragma unroll
      for (int i = 0; i < distance; ++i)
        if (i < count)
          consume(records[i]);
    }
  }
};

}  // namespace gunrock::operators::advance::swpf
