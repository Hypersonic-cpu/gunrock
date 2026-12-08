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
#endif
