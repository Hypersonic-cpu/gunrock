#pragma once

#include <cuda_pipeline.h>
#include <gunrock/framework/operators/advance/swpf/types.hxx>

namespace gunrock::operators::advance::swpf {

template <typename graph_t, int capacity>
struct register_slots_t {
  using record_t = edge_record_t<graph_t>;
  record_t records[capacity];

  __device__ __forceinline__ record_t read(int slot) const {
    record_t record{};
#pragma unroll
    for (int i = 0; i < capacity; ++i)
      if (i == slot)
        record = records[i];
    return record;
  }

  __device__ __forceinline__ void write(int slot, const record_t& record) {
#pragma unroll
    for (int i = 0; i < capacity; ++i)
      if (i == slot)
        records[i] = record;
  }

  __device__ __forceinline__ void write_address(int slot, const record_t& record) {
    write(slot, record);
  }

  __device__ __forceinline__ typename graph_t::edge_type read_edge(int slot) const {
    return read(slot).edge;
  }

  __device__ __forceinline__ void write_values(int slot, const record_t& record) {
#pragma unroll
    for (int i = 0; i < capacity; ++i) {
      if (i == slot) {
        records[i].destination = record.destination;
        records[i].weight = record.weight;
      }
    }
  }
};

template <typename graph_t, bool weighted>
struct shared_slots_t {
  using record_t = edge_record_t<graph_t>;
  using vertex_t = typename graph_t::vertex_type;
  using edge_t = typename graph_t::edge_type;
  using weight_t = typename graph_t::weight_type;

  // The block size is a multiple of a warp, so the start of each field
  // is aligned for its type, even when consecutive fields differ in size.
  static constexpr int bytes_per_record =
      2 * sizeof(vertex_t) + 2 * sizeof(edge_t) + (weighted ? sizeof(weight_t) : 0);

  vertex_t* source;
  edge_t* edge;
  edge_t* output_index;
  vertex_t* destination;
  weight_t* weight;

  __device__ __forceinline__ shared_slots_t(unsigned char* buffer, int entries) {
    source = reinterpret_cast<vertex_t*>(buffer);
    edge = reinterpret_cast<edge_t*>(source + entries);
    output_index = edge + entries;
    destination = reinterpret_cast<vertex_t*>(output_index + entries);
    weight = reinterpret_cast<weight_t*>(destination + entries);
  }

  __device__ __forceinline__ static int index(int slot) {
    return slot * blockDim.x + threadIdx.x;
  }

  __device__ __forceinline__ record_t read(int slot) const {
    const int i = index(slot);
    record_t record{source[i], edge[i], output_index[i], destination[i], {}};
    if constexpr (weighted)
      record.weight = weight[i];
    return record;
  }

  __device__ __forceinline__ void write(int slot, const record_t& record) {
    write_at(slot, threadIdx.x, record);
  }

  __device__ __forceinline__ void write_address(int slot, const record_t& record) {
    const int i = index(slot);
    source[i] = record.source;
    edge[i] = record.edge;
    output_index[i] = record.output_index;
  }

  __device__ __forceinline__ edge_t read_edge(int slot) const {
    return edge[index(slot)];
  }

  __device__ __forceinline__ void write_values(int slot, const record_t& record) {
    const int i = index(slot);
    destination[i] = record.destination;
    if constexpr (weighted)
      weight[i] = record.weight;
  }

  __device__ __forceinline__ void write_at(int slot, int thread,
                                            const record_t& record) {
    const int i = slot * blockDim.x + thread;
    source[i] = record.source;
    edge[i] = record.edge;
    output_index[i] = record.output_index;
    destination[i] = record.destination;
    if constexpr (weighted)
      weight[i] = record.weight;
  }

  __device__ __forceinline__ void copy_csr(int slot,
                                          const graph_t& graph,
                                          edge_t e) const {
    static_assert(sizeof(vertex_t) == 4 && (!weighted || sizeof(weight_t) == 4),
                  "async CSR staging requires 4-byte fields");
    const int i = index(slot);
    __pipeline_memcpy_async(destination + i, graph.get_column_indices() + e, 4);
    if constexpr (weighted)
      __pipeline_memcpy_async(weight + i, graph.get_nonzero_values() + e, 4);
  }
};

template <swpf_mechanism_t mechanism, swpf_target_t target, swpf_scope_t scope>
struct stages_t {
  template <typename hook_t, typename graph_t>
  __device__ __forceinline__ static void discover(
      const graph_t& graph, const edge_record_t<graph_t>& record) {
    if constexpr (mechanism == swpf_mechanism_t::hint && scope != swpf_scope_t::state)
      prepare<target, hook_t>(graph, record);
  }

  template <typename hook_t, typename graph_t>
  __device__ __forceinline__ static void state(const edge_record_t<graph_t>& record,
                                               hook_t hook) {
    if constexpr (mechanism == swpf_mechanism_t::hint && scope != swpf_scope_t::csr)
      hook.template operator()<target>(record.source, record.destination);
  }

  template <typename hook_t, typename graph_t>
  __device__ __forceinline__ static void load(const graph_t& graph,
                                              edge_record_t<graph_t>& record) {
    load_csr<hook_t>(graph, record);
  }
};

}  // namespace gunrock::operators::advance::swpf
