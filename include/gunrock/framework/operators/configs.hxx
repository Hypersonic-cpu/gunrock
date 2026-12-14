/**
 * @file configs.hxx
 * @author Muhammad Osama (mosama@ucdavis.edu)
 * @brief
 * @date 2020-10-20
 *
 * @copyright Copyright (c) 2020
 *
 */

#pragma once

#include <algorithm>

namespace gunrock {
namespace operators {

/**
 * @brief Load balancing techniques options (for now, solely for advance).
 *
 * @par Overview
 * The following enum defines load-balancing techniques supported (or to be
 * supported) within gunrock. Right now these techniques are only valid for
 * advance, but we envision future operators can also benefit from them. This
 * enum can be passed into advance template parameter list to select the
 * respective underlying load-balanced advance kernel to use. The following
 * table attempts to summarize these techniques:
 *  https://gist.github.com/neoblizz/fc4a3da5f4fc51f2f2a90753b5c49762
 *
 * clang-format off
 *
 * | Technique | Thread-Mapped | Block-Mapped | Warp-Mapped | Bucketing |
 * Non-Zero Split | Merge-Path | Work Stealing |
 * |-|-|-|-|-|-|-|-|
 * | Summary | 1 element per thread | Block-sized elements per block |
 * Warp-sized elements per warp | Buckets per threads, warps, blocks | Equal
 * non-zeros per thread | Equal work-item (input and output) per thread | Steal
 * work from threads when starving | | Number of Scans | 1 | 2 | 2 | Unknown |
 * Unknown | 1 | Unknown | | Type of Scans | Device | Device (not-required),
 * Block | Device, Warp | Unknown | Unknown | Device | Unknown | | Binary-Search
 * | N/A | N/A | N/A | N/A | 1 | 2 | N/A | | Static or Dynamic | Static | Static
 * | Static | Dynamic | Static | Static | Dynamic | | Overall Estimated Overhead
 * | None | Minor | Minor | Medium | High | Very High | High | | Quality of
 * Balancing | Poor (Data dependent) | HW Block-Scheduler dependent (Fair) | HW
 * Warp-Scheduler dependent (Fair) | Good | Perfect Non-zeros quality | Perfect
 * input and output | Medium | | Storage Requirement | Input Size (for scan) |
 * Input Size (for scan) | Input Size (for scan) | Unknown | Unknown | Unknown |
 * Unknown |
 *
 * clang-format on
 *
 * @todo somehow make that gist part of the in-code comments.
 */
// Legacy Merge Path supports none, GP and three-stage SPP.
enum class swpf_algorithm_t { none, gp, spp, amac, imv };
enum class swpf_mechanism_t { legacy, off, hint, async_copy };
enum class swpf_scope_t { csr, state, both };
enum class swpf_storage_t { reg, shared };
enum class swpf_target_t { l1, l2 };

struct swpf_options_t {
  swpf_algorithm_t algorithm = swpf_algorithm_t::none;
  swpf_target_t target = swpf_target_t::l2;
  int distance = 2;
  swpf_mechanism_t mechanism = swpf_mechanism_t::legacy;
  swpf_scope_t scope = swpf_scope_t::both;
  swpf_storage_t storage = swpf_storage_t::reg;
  int threads = 128;
  int items = 5;
  int spp_stages = 3;
  int vector_width = 32;
  bool gp_interleaved = false;
  bool report_work = false;
};

inline constexpr int swpf_v2_max_slots = 8;

inline int v2_slots(const swpf_options_t& options) {
  switch (options.algorithm) {
    case swpf_algorithm_t::spp:
      return std::min(options.items, (options.spp_stages - 1) * options.distance + 1);
    case swpf_algorithm_t::none:
      return options.mechanism == swpf_mechanism_t::hint
                 ? std::min(options.items, options.distance + 1)
                 : 0;
    case swpf_algorithm_t::imv:
      return options.distance + 1;
    default:
      return std::min(options.items, options.distance);
  }
}

inline swpf_options_t resolve_v2(swpf_options_t options) {
  if (options.mechanism == swpf_mechanism_t::legacy) {
    options.mechanism = options.algorithm == swpf_algorithm_t::none
                            ? swpf_mechanism_t::off
                            : swpf_mechanism_t::hint;
    options.gp_interleaved = options.algorithm == swpf_algorithm_t::gp;
  }
  return options;
}

// Core validation is also used for callers that construct options directly.
inline const char* v2_configuration_error(const swpf_options_t& o) {
  if (o.threads != 64 && o.threads != 128 && o.threads != 256)
    return "threads-per-block must be 64, 128 or 256";
  if (o.items != 5 && o.items != 8 && o.items != 11 && o.items != 16 && o.items != 32)
    return "items-per-thread must be 5, 8, 11, 16 or 32";
  if (o.distance < 1 || o.distance > swpf_v2_max_slots)
    return "group size, distance or inflight count must be between 1 and 8";
  if (o.spp_stages != 2 && o.spp_stages != 3)
    return "SPP must have 2 or 3 stages";
  if (o.algorithm == swpf_algorithm_t::imv) {
    if (o.storage != swpf_storage_t::shared ||
        (o.vector_width != 8 && o.vector_width != 16 && o.vector_width != 32))
      return "IMV requires shared storage and a subgroup width of 8, 16 or 32";
    if (o.distance < 2 || o.distance >= swpf_v2_max_slots)
      return "IMV needs 2 to 7 in-flight vectors plus a residual slot";
  }
  if (v2_slots(o) > swpf_v2_max_slots)
    return "this policy needs more than 8 live slots per thread";
  if (o.algorithm == swpf_algorithm_t::none &&
      (o.storage != swpf_storage_t::reg ||
       (o.mechanism == swpf_mechanism_t::hint && o.scope != swpf_scope_t::csr)))
    return "serial uses register storage and supports CSR lookahead only";
  if (o.mechanism == swpf_mechanism_t::async_copy &&
      (o.algorithm != swpf_algorithm_t::gp || o.storage != swpf_storage_t::shared))
    return "async_copy requires GP and shared storage";
  if (o.mechanism == swpf_mechanism_t::async_copy && o.gp_interleaved)
    return "async_copy requires split GP issue order";
  return nullptr;
}

enum load_balance_t {
  thread_mapped,  ///< 1 element per thread
  warp_mapped,    ///< (wip) Equal # of elements per warp
  block_mapped,   ///< Equal # of elements per block
  bucketing,      ///< (wip) Davidson et al. (SSSP)
  merge_path,     ///< Merrill & Garland (SpMV):: DEPRECATED (use merge_path_v2)
  merge_path_v2,  ///< Merrill & Garland (SpMV):: CUSTOM
  work_stealing,  ///< (wip) <cite>
};

/**
 * @brief Type of the input and output for advance. E.g. none imples that there
 * will be no output for the advance.
 */
enum advance_io_type_t {
  graph,     ///< Entire graph as an input frontier
  vertices,  ///< Vertex input or output frontier
  edges,     ///< Edge input or output frontier
  none       ///< No output frontier
};

/**
 * @brief Direction of the advance operator. Forward is push-based, backwards is
 * pull-based, optimized is both forwards and backwards controlled by a
 * threshold.
 */
enum advance_direction_t {
  forward,   ///< Push-based approach
  backward,  ///< Pull-based approach
  optimized  ///< Push-pull optimized
};

/**
 * @brief Underlying filter algorithm to use.
 *
 * @par Overview
 * Each of the following algorithm options may have certain overhead versus
 * quality and storage requirements of the filtering process. For e.g. the
 * cheapest algorithm bypass, where we simply mark the frontier item as invalid
 * instead of explicitly removing it from the frontier.
 */
enum filter_algorithm_t {
  remove,      ///< Remove if predicate = true
  predicated,  ///< Copy if predicate = true
  compact,     ///< 2-Pass Transform compact (DEPRECATED - ModernGPU removed)
  bypass       ///< Marks as invalid, instead of culling
};

enum uniquify_algorithm_t {
  unique,  ///< Keep only the unique item for each consecutive group. Sort for
           ///< 100% uniqueness.
  unique_copy  ///< Copy the unique items for each consecutive group. Sort for
               ///< 100% uniqueness.
};

enum parallel_for_each_t {
  vertex,  ///< for each vertex in the graph
  edge,    ///< for each edge in the graph
  weight,  ///< for each weight in the graph
  element  ///< for each element in the frontier
};

}  // namespace operators
}  // namespace gunrock