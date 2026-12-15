#pragma once

#include <gunrock/framework/operators/advance/swpf/types.hxx>

namespace gunrock::operators::advance::swpf {

template <>
struct swpf_policy<swpf_algorithm_t::gp> {
  template <int group, bool full, typename load_t, typename loaded_t,
            typename consume_t, typename finish_t>
  __device__ __forceinline__ static void retire_group(
      int count, load_t load, loaded_t loaded, consume_t consume,
      finish_t finish) {
#pragma unroll
    for (int slot = 0; slot < group; ++slot)
      if (full || slot < count)
        load(slot);
    finish();
#pragma unroll
    for (int slot = 0; slot < group; ++slot)
      if (full || slot < count)
        loaded(slot);
#pragma unroll
    for (int slot = 0; slot < group; ++slot)
      if (full || slot < count)
        consume(slot);
  }

  template <typename record_t, int group, typename next_t,
            typename discover_t, typename load_t, typename loaded_t,
            typename consume_t, typename finish_t>
  __device__ __forceinline__ static bool run_group(
      next_t next, discover_t discover, load_t load, loaded_t loaded,
      consume_t consume, finish_t finish) {
    int count = 0;
#pragma unroll
    for (int slot = 0; slot < group; ++slot) {
      record_t record{};
      if (!next(record))
        break;
      discover(slot, record);
      ++count;
    }
    if (count == group) {
      retire_group<group, true>(count, load, loaded, consume, finish);
      return true;
    }
    if (count)
      retire_group<group, false>(count, load, loaded, consume, finish);
    // A partial batch exhausted the cursor, including any row ends.
    return false;
  }

  template <typename record_t, int group, int items, typename next_t,
            typename discover_t, typename load_t, typename loaded_t,
            typename consume_t, typename finish_t>
  __device__ __forceinline__ static void run_grouped(
      next_t next, discover_t discover, load_t load, loaded_t loaded,
      consume_t consume, finish_t finish) {
    // At most items edges can be produced. Compile the final smaller batch
    // directly when the number of merge items is not divisible by group.
#pragma unroll 1
    for (int batch = 0; batch < items / group; ++batch) {
      if (!run_group<record_t, group>(next, discover, load, loaded, consume,
                                     finish))
        return;
    }
    if constexpr (items % group != 0)
      run_group<record_t, items % group>(next, discover, load, loaded, consume,
                                         finish);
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
