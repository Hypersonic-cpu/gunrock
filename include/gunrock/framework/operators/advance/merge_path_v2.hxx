
/**
 * @file merge_path_v2.hxx
 * @author Muhammad Osama (mosama@ucdavis.edu)
 * @brief
 * @date 2022-01-22
 *
 * @copyright Copyright (c) 2022
 *
 */

#pragma once

#include <iostream>

#include <gunrock/util/math.hxx>
#include <gunrock/cuda/context.hxx>

#include <gunrock/framework/operators/advance/swpf/v2_schedule.hxx>

#include <thrust/binary_search.h>
#include <thrust/iterator/counting_iterator.h>

namespace gunrock {
namespace operators {
namespace advance {
namespace merge_path_v2 {

template <typename index_t>
struct coordinate_t {
  index_t x, y;
};

namespace search {
/**
 * Computes the begin offsets into A and B for the specific diagonal
 */
template <typename AIteratorT,
          typename BIteratorT,
          typename OffsetT,
          typename CoordinateT>
__host__ __device__ __forceinline__ void merge_path(
    OffsetT diagonal,
    AIteratorT a,
    BIteratorT b,
    OffsetT a_len,
    OffsetT b_len,
    CoordinateT& path_coordinate) {
  OffsetT split_min = std::max(diagonal - b_len, OffsetT(0));
  OffsetT split_max = std::min(diagonal, a_len);

  while (split_min < split_max) {
    OffsetT split_pivot = (split_min + split_max) >> 1;
    if (a[split_pivot] <= b[diagonal - split_pivot - 1]) {
      // Move candidate split range up A, down B
      split_min = split_pivot + 1;
    } else {
      // Move candidate split range up B, down A
      split_max = split_pivot;
    }
  }

  path_coordinate.x = std::min(split_min, a_len);
  path_coordinate.y = diagonal - split_min;
}
}  // namespace search

// The sum of row boundaries and edges can exceed either graph index type.
using diagonal_t = long long;

__host__ __device__ constexpr std::size_t tile_index(std::size_t x,
                                 std::size_t y,
                                 std::size_t grid_y) {
  return x * grid_y + y;
}

template <swpf_algorithm_t policy,
          swpf_mechanism_t mechanism,
          swpf_target_t target,
          swpf_scope_t scope,
          swpf_storage_t storage,
          int variant,
          advance_io_type_t input_type,
          advance_io_type_t output_type,
          typename graph_t,
          typename operator_t,
          typename frontier_value_t,
          typename offset_t,
          typename state_prefetch_t>
__global__ void merge_path_v2_kernel(graph_t G,
                                     operator_t op,
                                     const frontier_value_t* input,
                                     frontier_value_t* output,
                                     const offset_t* row_end_offsets,
                                     diagonal_t elements,
                                     diagonal_t atoms,
                                     std::size_t num_merge_tiles,
                                     int items_per_thread,
                                     int distance,
                                     int capacity,
                                     state_prefetch_t state_prefetch) {
  const int tile_size = items_per_thread * blockDim.x;
  using vertex_t = typename graph_t::vertex_type;
  using edge_t = typename graph_t::edge_type;

  __shared__ coordinate_t<diagonal_t> tile_coords[2];
  extern __shared__ __align__(16) unsigned char buffer[];
  auto* tile_row_ends = reinterpret_cast<offset_t*>(buffer);

  const auto tile = tile_index(blockIdx.x, blockIdx.y, gridDim.y);
  if (tile >= num_merge_tiles)
    return;

  const diagonal_t begin = static_cast<diagonal_t>(tile) * tile_size;
  const diagonal_t end = std::min(begin + tile_size, elements + atoms);
  if (threadIdx.x < 2) {
    search::merge_path(threadIdx.x == 0 ? begin : end, row_end_offsets,
                       thrust::counting_iterator<diagonal_t>(0), elements,
                       atoms, tile_coords[threadIdx.x]);
  }
  __syncthreads();

  const auto first = tile_coords[0];
  const auto last = tile_coords[1];
  const int rows = last.x - first.x;
  const int edges = last.y - first.y;
  // The lookahead belongs to the last row when this tile ends inside it.
  const int row_ends = rows + (last.x < elements);
  for (int base = 0; base < row_ends; base += blockDim.x) {
    const int i = base + threadIdx.x;
    if (i < row_ends)
      tile_row_ends[i] = row_end_offsets[first.x + i];
  }
  // The last iteration can have only part of a warp writing row ends.
  // Reconverge every warp before publishing the tile to the block.
  __syncwarp();
  __syncthreads();

  const int local_begin = threadIdx.x * items_per_thread;
  coordinate_t<int> cursor{};
  int remaining = std::min(items_per_thread, rows + edges - local_begin);
  if (remaining > 0) {
    // Use global edge numbers for comparisons against the shared row ends.
    search::merge_path(local_begin, tile_row_ends,
                       thrust::counting_iterator<diagonal_t>(first.y), rows,
                       edges, cursor);
  }

  auto next = [&](swpf::edge_record_t<graph_t>& record) {
    while (remaining > 0) {
      --remaining;
      const auto atom = first.y + cursor.y;
      const auto row = first.x + cursor.x;
      if (row >= elements || cursor.x >= row_ends)
        return false;
      if (atom >= tile_row_ends[cursor.x]) {
        ++cursor.x;
        continue;
      }
      if (cursor.y >= edges || atom >= atoms)
        return false;
      ++cursor.y;
      if constexpr (input_type == advance_io_type_t::graph) {
        record.source = static_cast<vertex_t>(row);
        record.edge = static_cast<edge_t>(atom);
      } else {
        record.source = input[row];
        // The prefix scan assigns invalid entries zero edges.
        if (!gunrock::util::limits::is_valid(record.source)) {
          asm volatile("trap;");
          return false;
        }
        const auto row_begin = cursor.x > 0 ? tile_row_ends[cursor.x - 1]
                             : row > 0     ? row_end_offsets[row - 1]
                                           : 0;
        record.edge = G.get_starting_edge(record.source) + (atom - row_begin);
      }
      record.output_index = atom;
      return true;
    }
    return false;
  };

  auto consume = [&](const swpf::edge_record_t<graph_t>& record) {
    const bool keep =
        op(record.source, record.destination, record.edge, record.weight);
    if constexpr (output_type != advance_io_type_t::none)
      output[record.output_index] =
          keep ? record.destination
               : gunrock::numeric_limits<frontier_value_t>::invalid();
  };

  if constexpr (policy == swpf_algorithm_t::none &&
                mechanism == swpf_mechanism_t::off) {
    swpf::edge_record_t<graph_t> record;
    while (next(record)) {
      swpf::load_csr<state_prefetch_t>(G, record);
      consume(record);
    }
  } else if constexpr (storage == swpf_storage_t::shared) {
    const auto row_bytes = (tile_size + 1) * sizeof(offset_t);
    auto* state = buffer + ((row_bytes + 15) & ~std::size_t(15));
    swpf::shared_slots_t<graph_t, state_prefetch_t::uses_edge_weights> slots(
        state, capacity * blockDim.x);
    swpf::run_buffered<policy, mechanism, target, scope, variant>(
        G, state_prefetch, slots, distance, capacity, remaining, next, consume);
  } else {
    swpf::register_slots_t<graph_t, swpf_v2_max_slots> slots;
    swpf::run_buffered<policy, mechanism, target, scope, variant>(
        G, state_prefetch, slots, distance, capacity, remaining, next, consume);
  }
}

template <swpf_algorithm_t policy, swpf_storage_t storage, int variant,
          typename launch_t>
void dispatch_mechanism(const swpf_options_t& options, launch_t launch) {
  using mechanism = swpf_mechanism_t;
  using target = swpf_target_t;
  using scope = swpf_scope_t;
  if (options.mechanism == mechanism::off) {
    launch.template run<policy, mechanism::off, target::l2, scope::csr, storage,
                        variant>();
  } else if (options.mechanism == mechanism::async_copy) {
    if constexpr (policy == swpf_algorithm_t::gp && storage == swpf_storage_t::shared &&
                  variant == 0)
      launch.async_copy();
  } else if constexpr (policy == swpf_algorithm_t::none) {
    if (options.target == target::l1)
      launch.template run<policy, mechanism::hint, target::l1, scope::csr,
                          storage, variant>();
    else
      launch.template run<policy, mechanism::hint, target::l2, scope::csr,
                          storage, variant>();
  } else {
    if (options.target == target::l1) {
      if (options.scope == scope::csr)
        launch.template run<policy, mechanism::hint, target::l1, scope::csr, storage, variant>();
      else if (options.scope == scope::state)
        launch.template run<policy, mechanism::hint, target::l1, scope::state, storage, variant>();
      else
        launch.template run<policy, mechanism::hint, target::l1, scope::both, storage, variant>();
    } else {
      if (options.scope == scope::csr)
        launch.template run<policy, mechanism::hint, target::l2, scope::csr, storage, variant>();
      else if (options.scope == scope::state)
        launch.template run<policy, mechanism::hint, target::l2, scope::state, storage, variant>();
      else
        launch.template run<policy, mechanism::hint, target::l2, scope::both, storage, variant>();
    }
  }
}

template <swpf_algorithm_t policy, int variant, typename launch_t>
void dispatch_storage(const swpf_options_t& options, launch_t launch) {
  if (options.storage == swpf_storage_t::shared)
    dispatch_mechanism<policy, swpf_storage_t::shared, variant>(options, launch);
  else
    dispatch_mechanism<policy, swpf_storage_t::reg, variant>(options, launch);
}

template <advance_io_type_t input_type, advance_io_type_t output_type,
          typename graph_t, typename operator_t, typename value_t,
          typename state_prefetch_t>
struct launcher_t {
  using offset_t = typename graph_t::edge_type;
  using weight_t = typename graph_t::weight_type;
  graph_t graph;
  operator_t op;
  const value_t* input;
  value_t* output;
  const offset_t* row_ends;
  std::size_t elements, atoms, tiles;
  const swpf_options_t& options;
  const dim3 grid;
  gcuda::standard_context_t& context;
  state_prefetch_t hook;

  template <swpf_algorithm_t policy, swpf_mechanism_t mechanism,
            swpf_target_t target, swpf_scope_t scope, swpf_storage_t storage,
            int variant>
  void run() const {
    const int slots = v2_slots(options);
    const std::size_t row_bytes =
        (options.threads * options.items + 1) * sizeof(offset_t);
    std::size_t shared_bytes = row_bytes;
    if constexpr (storage == swpf_storage_t::shared) {
      constexpr auto stride = swpf::shared_slots_t<
          graph_t, state_prefetch_t::uses_edge_weights>::bytes_per_record;
      shared_bytes = ((row_bytes + 15) & ~std::size_t(15)) +
                     stride * slots * options.threads;
    }
    // All supported GPUs offer at least 48 KiB per block without opting in.
    if (shared_bytes + 2 * sizeof(coordinate_t<diagonal_t>) > 48 * 1024)
      error::throw_if_exception(hipErrorInvalidValue,
                               "V2 exceeds 48 KiB of shared memory per block");

    merge_path_v2_kernel<policy, mechanism, target, scope, storage, variant,
                         input_type, output_type>
        <<<grid, options.threads, shared_bytes, context.stream()>>>(
            graph, op, input, output, row_ends, elements, atoms, tiles,
            options.items,
            policy == swpf_algorithm_t::imv ? options.vector_width
                                            : options.distance,
            slots, hook);
  }

  void async_copy() const {
#if defined(SM_TARGET) && SM_TARGET < 80
    error::throw_if_exception(hipErrorInvalidValue,
                             "async CSR staging requires SM80 or newer");
#else
    if constexpr (sizeof(typename graph_t::vertex_type) == 4 &&
                  (!state_prefetch_t::uses_edge_weights || sizeof(weight_t) == 4)) {
      run<swpf_algorithm_t::gp, swpf_mechanism_t::async_copy, swpf_target_t::l2,
          swpf_scope_t::csr, swpf_storage_t::shared, 0>();
    } else {
      error::throw_if_exception(hipErrorInvalidValue,
                               "async CSR staging requires 4-byte fields");
    }
#endif
  }
};

template <advance_direction_t direction,
          advance_io_type_t input_type,
          advance_io_type_t output_type,
          typename graph_t,
          typename operator_t,
          typename frontier_t,
          typename work_tiles_t,
          typename state_prefetch_t = swpf::no_state_prefetch_t>
void execute(graph_t& G,
             operator_t op,
             frontier_t* input,
             frontier_t* output,
             work_tiles_t& segments,
             gcuda::standard_context_t& context,
             swpf_options_t requested = {},
             state_prefetch_t state_prefetch = {}) {
  const auto options = resolve_v2(requested);
  if (const auto* reason = v2_configuration_error(options))
    error::throw_if_exception(hipErrorInvalidValue, reason);
  using value_t = typename frontier_t::type_t;
  using offset_t = typename graph_t::edge_type;
  const value_t* input_data = nullptr;
  const offset_t* row_ends;
  std::size_t elements, atoms;
  if constexpr (input_type == advance_io_type_t::graph) {
    elements = G.get_number_of_vertices();
    atoms = G.get_number_of_edges();
    row_ends = atoms ? G.get_row_offsets() + 1 : nullptr;
  } else {
    elements = input->get_number_of_elements();
    atoms = elements ? compute_output_offsets<graph_t, frontier_t, work_tiles_t, true>(
                           G, input, segments, context)
                     : 0;
    input_data = input->data();
    row_ends = atoms ? segments.data().get() + 1 : nullptr;
  }

  value_t* output_data = nullptr;
  if constexpr (output_type != advance_io_type_t::none) {
    if (output->get_capacity() < atoms)
      output->reserve(atoms);
    output->set_number_of_elements(atoms);
    output_data = output->data();
  }
  if (options.report_work)
    std::cout << "V2 work rows=" << elements << " edges=" << atoms << '\n';
  if (atoms == 0)
    return;

  const auto tiles = math::divide_round_up(
      elements + atoms, std::size_t(options.threads * options.items));
  const auto max_x =
      std::size_t(gcuda::properties::get_max_grid_dimension_x(context.ordinal()));
  const dim3 grid(std::min(tiles, max_x), math::divide_round_up(tiles, max_x));
  const launcher_t<input_type, output_type, graph_t, operator_t, value_t,
                   state_prefetch_t>
      launch{G, op, input_data, output_data, row_ends, elements, atoms, tiles,
             options, grid, context, state_prefetch};

  switch (options.algorithm) {
    case swpf_algorithm_t::none:
      dispatch_mechanism<swpf_algorithm_t::none, swpf_storage_t::reg, 0>(
          options, launch);
      break;
    case swpf_algorithm_t::gp:
      if (options.gp_interleaved)
        dispatch_storage<swpf_algorithm_t::gp, 1>(options, launch);
      else
        dispatch_storage<swpf_algorithm_t::gp, 0>(options, launch);
      break;
    case swpf_algorithm_t::spp:
      if (options.spp_stages == 2)
        dispatch_storage<swpf_algorithm_t::spp, 2>(options, launch);
      else
        dispatch_storage<swpf_algorithm_t::spp, 3>(options, launch);
      break;
    case swpf_algorithm_t::amac:
      dispatch_storage<swpf_algorithm_t::amac, 0>(options, launch);
      break;
    case swpf_algorithm_t::imv:
      if constexpr (swpf::permits_edge_reordering<state_prefetch_t>::value)
        dispatch_mechanism<swpf_algorithm_t::imv, swpf_storage_t::shared, 0>(
            options, launch);
      else
        error::throw_if_exception(hipErrorInvalidValue,
                                 "IMV requires an operator that permits reordering");
      break;
  }

  error::throw_if_exception(hipGetLastError(), "merge_path_v2 launch");
  context.synchronize();
}
}  // namespace merge_path_v2
}  // namespace advance
}  // namespace operators
}  // namespace gunrock
