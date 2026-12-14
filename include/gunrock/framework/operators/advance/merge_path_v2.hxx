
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

#include <cassert>

#include <gunrock/util/math.hxx>
#include <gunrock/cuda/context.hxx>

#include <gunrock/framework/operators/advance/swpf/types.hxx>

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

constexpr std::size_t tile_index(std::size_t x,
                                 std::size_t y,
                                 std::size_t grid_y) {
  return x * grid_y + y;
}

template <int items_per_thread,
          int threads_per_block,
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
                                     state_prefetch_t state_prefetch) {
  constexpr int tile_size = items_per_thread * threads_per_block;
  using vertex_t = typename graph_t::vertex_type;
  using edge_t = typename graph_t::edge_type;

  __shared__ coordinate_t<diagonal_t> tile_coords[2];
  __shared__ offset_t tile_row_ends[tile_size + 1];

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
  for (int i = threadIdx.x; i < row_ends; i += threads_per_block)
    tile_row_ends[i] = row_end_offsets[first.x + i];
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
        assert(gunrock::util::limits::is_valid(record.source));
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

  swpf::edge_record_t<graph_t> record;
  while (next(record)) {
    swpf::load_csr<state_prefetch_t>(G, record);
    consume(record);
  }
}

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
    atoms = elements ? compute_output_offsets(G, input, segments, context) : 0;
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
  if (atoms == 0)
    return;

  constexpr int threads = 128;
  constexpr int items = 5;
  const auto tiles = math::divide_round_up(elements + atoms,
                                            std::size_t(threads * items));
  const auto max_x =
      std::size_t(gcuda::properties::get_max_grid_dimension_x(context.ordinal()));
  const dim3 grid(std::min(tiles, max_x), math::divide_round_up(tiles, max_x));
  merge_path_v2_kernel<items, threads, input_type, output_type>
      <<<grid, threads, 0, context.stream()>>>(
          G, op, input_data, output_data, row_ends, elements, atoms, tiles,
          state_prefetch);
  error::throw_if_exception(hipGetLastError(), "merge_path_v2 launch");
  context.synchronize();
}
}  // namespace merge_path_v2
}  // namespace advance
}  // namespace operators
}  // namespace gunrock
