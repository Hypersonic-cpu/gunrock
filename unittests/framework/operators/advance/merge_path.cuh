/**
 * @file merge_path.cuh
 * @brief Unit test for merge_path load balancing advance operator.
 * @date 2026-01-16
 */

#include <gunrock/framework/operators/advance/merge_path.hxx>
#include <gunrock/framework/operators/advance/advance.hxx>
#include <gunrock/framework/operators/advance/block_mapped.hxx>
#include <gunrock/framework/frontier/vector_frontier.hxx>
#include <gunrock/algorithms/bfs.hxx>
#include <gunrock/graph/graph.hxx>
#include <gunrock/io/sample.hxx>
#include <gunrock/cuda/context.hxx>

#include <gtest/gtest.h>
#include <thrust/device_vector.h>
#include <thrust/fill.h>
#include <thrust/host_vector.h>
#include <vector>

using namespace gunrock;
using namespace memory;

TEST(operators_advance, merge_path_coordinate_struct) {
  // Test that the coordinate_t struct exists and works
  using index_t = int;
  
  operators::advance::merge_path::coordinate_t<index_t> coords;
  coords.x = 5;
  coords.y = 10;
  EXPECT_EQ(coords.x, 5);
  EXPECT_EQ(coords.y, 10);
}

TEST(operators_advance, merge_path_enum_exists) {
  // Test that merge_path enum is recognized in load_balance_t
  operators::load_balance_t lb = operators::load_balance_t::merge_path;
  EXPECT_EQ(lb, operators::load_balance_t::merge_path);
  
  // Verify it's different from other load balance types
  EXPECT_NE(lb, operators::load_balance_t::block_mapped);
  EXPECT_NE(lb, operators::load_balance_t::thread_mapped);
}

#if __HIP_PLATFORM_NVIDIA__
TEST(operators_advance, merge_path_v2_bfs_multiple_tiles) {
  constexpr int middle_vertices = 129;
  constexpr int leaves_per_middle = 4;
  constexpr int first_leaf = 1 + middle_vertices;
  constexpr int vertices = first_leaf + middle_vertices * leaves_per_middle;

  std::vector<int> row_offsets(vertices + 1);
  std::vector<int> column_indices;
  for (int middle = 1; middle < first_leaf; ++middle)
    column_indices.push_back(middle);

  // Expanding level 1 takes 129 rows + 516 edges, crossing the 640-item tile.
  for (int middle = 1; middle < first_leaf; ++middle) {
    row_offsets[middle] = column_indices.size();
    for (int leaf = 0; leaf < leaves_per_middle; ++leaf)
      column_indices.push_back(first_leaf + (middle - 1) * leaves_per_middle +
                               leaf);
  }
  for (int row = first_leaf; row <= vertices; ++row)
    row_offsets[row] = column_indices.size();

  format::csr_t<memory_space_t::device, int, int, float> csr(
      vertices, vertices, column_indices.size());
  csr.row_offsets = row_offsets;
  csr.column_indices = column_indices;
  thrust::fill(csr.nonzero_values.begin(), csr.nonzero_values.end(), 1.0f);

  graph::graph_properties_t properties;
  properties.directed = true;
  properties.symmetric = false;
  auto graph = graph::build<memory_space_t::device>(properties, csr);

  thrust::device_vector<int> distances(vertices);
  thrust::device_vector<int> predecessors(vertices);
  const options_t options(operators::load_balance_t::merge_path_v2);
  bfs::param_t<int> params(0, options);
  bfs::result_t<int> result(distances.data().get(), predecessors.data().get());
  bfs::run(graph, params, result);

  thrust::host_vector<int> actual = distances;
  EXPECT_EQ(actual[0], 0);
  for (int middle = 1; middle < first_leaf; ++middle)
    EXPECT_EQ(actual[middle], 1) << middle;
  for (int leaf = first_leaf; leaf < vertices; ++leaf)
    EXPECT_EQ(actual[leaf], 2) << leaf;
}

template <typename graph_t>
struct count_merge_path_edges_t {
  graph_t graph;
  int* counts;

  __device__ bool operator()(int src, int dst, int edge, float weight) const {
    if (edge < graph.get_starting_edge(src) ||
        edge >= graph.get_starting_edge(src) + graph.get_number_of_neighbors(src) ||
        dst != graph.get_destination_vertex(edge) || weight != 2.5f)
      asm volatile("trap;");
    math::atomic::add(counts + edge, 1);
    return true;
  }
};

TEST(operators_advance, merge_path_v2_frontier_edge_occurrences) {
  using namespace operators;
  using frontier_t = frontier::frontier_t<int, int>;
  constexpr int vertices = 7;
  const int invalid = gunrock::numeric_limits<int>::invalid();
  const std::vector<int> source_rows{4, invalid, 0, 1, 1, 2, 6, 5, 3};
  const std::vector<int> degrees{0, 1, 0, 1288, 1, 0, 0};

  for (int long_degree : {0, 1, 3, 4, 5, 6, 627, 628, 629, 630, 631, 632, 1288}) {
    SCOPED_TRACE(long_degree);
    std::vector<int> offsets{0};
    std::vector<int> columns;
    for (int v = 0; v < vertices; ++v) {
      const int degree = v == 3 ? long_degree : degrees[v];
      for (int i = 0; i < degree; ++i)
        columns.push_back((i + v) % vertices);
      offsets.push_back(columns.size());
    }

    format::csr_t<memory_space_t::device, int, int, float> csr(
        vertices, vertices, columns.size());
    csr.row_offsets = offsets;
    csr.column_indices = columns;
    thrust::fill(csr.nonzero_values.begin(), csr.nonzero_values.end(), 2.5f);
    auto graph = graph::build<memory_space_t::device>(
        graph::graph_properties_t{}, csr);
    frontier_t input(source_rows.size()), output;
    thrust::copy(source_rows.begin(), source_rows.end(),
                 thrust::device_pointer_cast(input.data()));
    thrust::device_vector<int> segments, visits(columns.size());
    gcuda::multi_context_t context(0);
    count_merge_path_edges_t<decltype(graph)> visit{graph, visits.data().get()};

    std::vector<int> expected_output;
    std::vector<int> expected_visits(columns.size());
    for (int src : source_rows) {
      if (src == invalid)
        continue;
      for (int edge = offsets[src]; edge < offsets[src + 1]; ++edge) {
        expected_output.push_back(columns[edge]);
        ++expected_visits[edge];
      }
    }
    constexpr auto lb = load_balance_t::merge_path_v2;
    constexpr auto direction = advance_direction_t::forward;
    advance::execute<lb, direction, advance_io_type_t::vertices,
                     advance_io_type_t::vertices>(
        graph, visit, &input, &output, segments, context);
    const thrust::host_vector<int> actual_visits(visits);
    EXPECT_TRUE(std::equal(actual_visits.begin(), actual_visits.end(),
                           expected_visits.begin(), expected_visits.end()));
    const thrust::host_vector<int> actual_output(
        thrust::device_pointer_cast(output.data()),
        thrust::device_pointer_cast(output.data()) + output.get_number_of_elements());
    EXPECT_TRUE(std::equal(actual_output.begin(), actual_output.end(),
                           expected_output.begin(), expected_output.end()));

    thrust::fill(visits.begin(), visits.end(), 0);
    advance::execute<lb, direction, advance_io_type_t::vertices,
                     advance_io_type_t::none>(
        graph, visit, &input, static_cast<frontier_t*>(nullptr), segments,
        context);
    EXPECT_EQ(thrust::host_vector<int>(visits), actual_visits);

    thrust::fill(visits.begin(), visits.end(), 0);
    advance::execute<lb, direction, advance_io_type_t::graph,
                     advance_io_type_t::none>(
        graph, visit, static_cast<frontier_t*>(nullptr),
        static_cast<frontier_t*>(nullptr), segments, context);
    const thrust::host_vector<int> graph_visits(visits);
    for (int count : graph_visits)
      EXPECT_EQ(count, 1);

    if (long_degree == 1288) {
      // Three tiles across a 2x2 grid leave one padded block to return early.
      thrust::fill(visits.begin(), visits.end(), 0);
      swpf_options_t options;
      auto device_context = context.get_context(0);
      advance::merge_path_v2::launcher_t<
          advance_io_type_t::graph, advance_io_type_t::none, decltype(graph),
          decltype(visit), int, advance::swpf::no_state_prefetch_t>
          launch{graph, visit, nullptr, nullptr, graph.get_row_offsets() + 1,
                 vertices, columns.size(), 3, options, dim3(2, 2),
                 *device_context, {}};
      launch.template run<swpf_algorithm_t::none, swpf_mechanism_t::off,
                          swpf_target_t::l2, swpf_scope_t::csr,
                          swpf_storage_t::reg, 0>();
      device_context->synchronize();
      EXPECT_EQ(thrust::host_vector<int>(visits), graph_visits);
    }
  }
}

TEST(operators_advance, merge_path_v2_grid_flattening) {
  using operators::advance::merge_path_v2::tile_index;
  for (std::size_t x = 0; x < 3; ++x)
    for (std::size_t y = 0; y < 2; ++y)
      EXPECT_EQ(tile_index(x, y, 2), x * 2 + y);
  EXPECT_EQ(tile_index(2147483647, 1, 3), 6442450942ull);
}
#endif
