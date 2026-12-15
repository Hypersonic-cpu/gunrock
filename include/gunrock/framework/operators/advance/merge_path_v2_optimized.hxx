#pragma once

#include <iostream>

#include <gunrock/framework/operators/advance/merge_path_v2.hxx>
#include <gunrock/framework/operators/advance/swpf/v2_configurations.hxx>

#include <gunrock/framework/operators/advance/swpf/v2_schedule.hxx>

namespace gunrock::operators::advance::merge_path_v2_optimized {

using merge_path_v2::coordinate_t;
using merge_path_v2::search::merge_path;

// The sum of row boundaries and edges can exceed either graph index type.
using diagonal_t = long long;

__host__ __device__ constexpr std::size_t tile_index(std::size_t x,
                                                     std::size_t y,
                                                     std::size_t grid_y) {
  return x * grid_y + y;
}

template <typename configuration_t, advance_io_type_t input_type,
          advance_io_type_t output_type, typename graph_t, typename operator_t,
          typename frontier_value_t, typename offset_t, typename state_prefetch_t>
__global__ __launch_bounds__(configuration_t::threads) void kernel(
    graph_t G, operator_t op, const frontier_value_t* input,
    frontier_value_t* output, const offset_t* row_end_offsets,
    diagonal_t elements, diagonal_t atoms, std::size_t num_merge_tiles,
    state_prefetch_t state_prefetch) {
  constexpr int threads = configuration_t::threads;
  constexpr int items = configuration_t::items;
  constexpr int tile_size = threads * items;
  constexpr auto policy = configuration_t::policy;
  constexpr auto mechanism = configuration_t::mechanism;
  constexpr int slots_count = configuration_t::slots;
  constexpr bool graph_input = input_type == advance_io_type_t::graph;
  constexpr bool has_output = output_type != advance_io_type_t::none;
  constexpr int prefix = graph_input ? 0 : 1;
  using vertex_t = typename graph_t::vertex_type;
  using edge_t = typename graph_t::edge_type;

  __shared__ coordinate_t<diagonal_t> tile_coords[2];
  __shared__ offset_t row_storage[tile_size + 1 + prefix];
  static_assert(sizeof(tile_coords) + sizeof(row_storage) <= 48 * 1024,
                "V2 exceeds 48 KiB of static shared memory per block");
  const auto tile_row_ends = row_storage + prefix;

  const auto tile = tile_index(blockIdx.x, blockIdx.y, gridDim.y);
  if (tile >= num_merge_tiles)
    return;

  const diagonal_t begin = static_cast<diagonal_t>(tile) * tile_size;
  const diagonal_t end = std::min(begin + tile_size, elements + atoms);
  if (threadIdx.x < 2) {
    merge_path(threadIdx.x == 0 ? begin : end, row_end_offsets,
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
  for (int base = 0; base < row_ends + prefix; base += threads) {
    const int i = base + threadIdx.x;
    if (i < row_ends + prefix) {
      const auto row = first.x + i - prefix;
      if constexpr (graph_input)
        row_storage[i] = row_end_offsets[row];
      else
        row_storage[i] = row < 0 ? 0 : row_end_offsets[row];
    }
  }
  // The last iteration can have only part of a warp writing row ends.
  // Reconverge every warp before publishing the tile to the block.
  __syncwarp();
  __syncthreads();

  const int local_begin = threadIdx.x * items;
  coordinate_t<int> cursor{};
  int remaining = std::min(items, rows + edges - local_begin);
  if (remaining > 0) {
    // Use global edge numbers for comparisons against the shared row ends.
    merge_path(local_begin, tile_row_ends,
               thrust::counting_iterator<diagonal_t>(first.y), rows,
               edges, cursor);
  }

  // A lane may call this once for each assigned merge item. A row end sorts
  // before its first excluded edge (including ties), so all edges are visited
  // by the final row end and the cursor always has a staged row to inspect.
  auto advance_one = [&](swpf::edge_record_t<graph_t>& record) {
    const auto atom = first.y + cursor.y;
    if (atom >= tile_row_ends[cursor.x]) {
      ++cursor.x;
      return false;
    }
    const auto row = first.x + cursor.x;
    ++cursor.y;
    if constexpr (graph_input) {
      record.source = static_cast<vertex_t>(row);
      record.edge = static_cast<edge_t>(atom);
    } else {
      record.source = input[row];
      // Invalid frontier entries have zero degree in the prefix scan and
      // are therefore visited only as row ends.
      const auto row_begin = tile_row_ends[cursor.x - 1];
      record.edge = G.get_starting_edge(record.source) + (atom - row_begin);
    }
    if constexpr (has_output)
      record.output_index = atom;
    return true;
  };

  auto next = [&](swpf::edge_record_t<graph_t>& record) {
    while (remaining > 0) {
      --remaining;
      if (advance_one(record))
        return true;
    }
    return false;
  };

  auto consume = [&](const swpf::edge_record_t<graph_t>& record) {
    const bool keep =
        op(record.source, record.destination, record.edge, record.weight);
    if constexpr (has_output)
      output[record.output_index] =
          keep ? record.destination
               : gunrock::numeric_limits<frontier_value_t>::invalid();
  };

  if constexpr (policy == swpf_algorithm_t::none &&
                mechanism == swpf_mechanism_t::off) {
    auto consume_one = [&] {
      swpf::edge_record_t<graph_t> record;
      if (advance_one(record)) {
        swpf::load_csr<state_prefetch_t>(G, record);
        consume(record);
      }
    };
    if (remaining == items) {
#pragma unroll
      for (int i = 0; i < items; ++i)
        consume_one();
    } else {
#pragma unroll 1
      for (int i = 0; i < remaining; ++i)
        consume_one();
    }
  } else if constexpr (configuration_t::storage == swpf_storage_t::shared) {
    using storage_t =
        swpf::shared_slots_t<graph_t, state_prefetch_t::uses_edge_weights,
                             has_output, threads, slots_count>;
    static_assert(sizeof(tile_coords) + sizeof(row_storage) + 15 +
                      storage_t::bytes <= 48 * 1024,
                  "V2 exceeds 48 KiB of static shared memory per block");
    __shared__ __align__(16) unsigned char buffer[storage_t::bytes];
    storage_t slots(buffer);
    swpf::run_buffered<configuration_t>(G, state_prefetch, slots, next, consume);
  } else {
    swpf::register_slots_t<graph_t, slots_count> slots;
    swpf::run_buffered<configuration_t>(G, state_prefetch, slots, next, consume);
  }
}

template <advance_io_type_t input_type,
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
             const swpf_options_t& options,
             state_prefetch_t state_prefetch = {}) {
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

  const auto max_x =
      std::size_t(gcuda::properties::get_max_grid_dimension_x(context.ordinal()));
  constexpr bool async_fields_supported =
      sizeof(typename graph_t::vertex_type) == 4 &&
      (!state_prefetch_t::uses_edge_weights ||
       sizeof(typename graph_t::weight_type) == 4);
#if defined(SM_TARGET) && SM_TARGET < 80
  constexpr bool async_supported = false;
#else
  constexpr bool async_supported = async_fields_supported;
#endif
  const bool launched = swpf::visit_v2_configurations([&](auto configuration) {
    using configuration_t = decltype(configuration);
    if (!configuration.matches(options))
      return false;

    if constexpr (configuration_t::policy == swpf_algorithm_t::imv &&
                  !swpf::permits_edge_reordering<state_prefetch_t>::value) {
      error::throw_if_exception(hipErrorInvalidValue,
                                 "IMV requires an operator that permits reordering");
    } else if constexpr (configuration_t::mechanism ==
                             swpf_mechanism_t::async_copy &&
                         !async_supported) {
      error::throw_if_exception(hipErrorInvalidValue,
                                 "async CSR staging requires SM80 and 4-byte fields");
    } else {
      constexpr int threads = configuration_t::threads;
      constexpr int tile_size = threads * configuration_t::items;
      const auto tiles =
          math::divide_round_up(elements + atoms, std::size_t(tile_size));
      const dim3 grid(std::min(tiles, max_x), math::divide_round_up(tiles, max_x));
      kernel<configuration_t, input_type, output_type>
          <<<grid, threads, 0, context.stream()>>>(
              G, op, input_data, output_data, row_ends, elements, atoms, tiles,
              state_prefetch);
    }
    return true;
  });

  error::throw_if_exception(!launched, swpf::v2_configuration_unavailable);
  error::throw_if_exception(hipGetLastError(), "merge_path_v2_optimized launch");
  context.synchronize();
}

}  // namespace gunrock::operators::advance::merge_path_v2_optimized
