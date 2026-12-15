#pragma once

#include <gunrock/framework/operators/advance/swpf/v2_storage.hxx>
#include <gunrock/framework/operators/advance/swpf/amac.hxx>
#include <gunrock/framework/operators/advance/swpf/imv.hxx>
#include <gunrock/framework/operators/advance/swpf/group_prefetch.hxx>
#include <gunrock/framework/operators/advance/swpf/software_pipeline.hxx>

namespace gunrock::operators::advance::swpf {

template <swpf_algorithm_t policy, swpf_mechanism_t mechanism,
          swpf_target_t target, swpf_scope_t scope, int variant,
          typename graph_t, typename hook_t, typename slots_t, typename next_t,
          typename consume_t>
__device__ __forceinline__ void run_buffered(const graph_t& graph,
                                             hook_t hook,
                                             slots_t& slots,
                                             int distance,
                                             int capacity,
                                             const int& remaining,
                                             next_t next,
                                             consume_t consume) {
  using record_t = edge_record_t<graph_t>;
  using stages = stages_t<mechanism, target, scope>;

  auto discover = [&](int slot, const record_t& record) {
    stages::template discover<hook_t>(graph, record);
    slots.write_address(slot, record);
  };
  auto hint_state = [&](int slot) {
    if constexpr (mechanism == swpf_mechanism_t::hint && scope != swpf_scope_t::csr)
      stages::state(slots.read(slot), hook);
  };
  auto load = [&](int slot) {
    const auto edge = slots.read_edge(slot);
    if constexpr (mechanism == swpf_mechanism_t::async_copy) {
      slots.copy_csr(slot, graph, edge);
    } else {
      record_t record{};
      record.edge = edge;
      stages::template load<hook_t>(graph, record);
      slots.write_values(slot, record);
      if constexpr (policy != swpf_algorithm_t::gp || variant == 1)
        hint_state(slot);
    }
  };
  auto retire = [&](int slot) { consume(slots.read(slot)); };

  if constexpr (policy == swpf_algorithm_t::gp) {
    auto loaded = [&](int slot) {
      if constexpr (variant == 0)
        hint_state(slot);
    };
    auto finish = [] {
      if constexpr (mechanism == swpf_mechanism_t::async_copy) {
        // One batch per lane. Each lane waits for its own transfers and only
        // reads its own shared slots, including the incomplete final group.
        __pipeline_commit();
        __pipeline_wait_prior(0);
      }
    };
    swpf_policy<policy>::template run_grouped<record_t, swpf_v2_max_slots>(
        capacity, remaining, next, discover, load, loaded, retire, finish);
  } else if constexpr (policy == swpf_algorithm_t::spp) {
    swpf_policy<policy>::template run_pipeline<variant, record_t>(
        distance, capacity, next, discover, load, retire);
  } else if constexpr (policy == swpf_algorithm_t::amac) {
    swpf_policy<policy>::template run<record_t>(
        capacity, next, discover, load, retire);
  } else if constexpr (policy == swpf_algorithm_t::imv) {
    swpf_policy<policy>::template run<record_t>(
        distance, capacity - 1, slots, next, discover, load, retire);
  } else {
    // Serial CSR lookahead. Demand loads remain at consumption time.
    auto demand_then_consume = [&](int slot) {
      auto record = slots.read(slot);
      stages::template load<hook_t>(graph, record);
      consume(record);
    };
    swpf_policy<swpf_algorithm_t::spp>::template run_pipeline<2, record_t>(
        distance, capacity, next, discover, [](int) {}, demand_then_consume);
  }
}

}  // namespace gunrock::operators::advance::swpf
