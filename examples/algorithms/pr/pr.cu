#include <gunrock/algorithms/pr.hxx>
#include <gunrock/util/performance.hxx>
#include <gunrock/io/parameters.hxx>

#include <cmath>
#include <numeric>

using namespace gunrock;
using namespace memory;

template <typename csr_t>
bool validate_pr(csr_t& csr, const thrust::device_vector<float>& ranks,
                 double alpha, double tolerance) {
  const std::size_t n = ranks.size();
  thrust::host_vector<int> offsets(csr.row_offsets);
  thrust::host_vector<int> columns(csr.column_indices);
  thrust::host_vector<float> weights(csr.nonzero_values);
  thrust::host_vector<float> gpu(ranks);
  std::vector<double> inverse(n);
  std::vector<double> previous(n, 1.0 / n), current(n);
  for (std::size_t v = 0; v < n; ++v) {
    double sum = 0;
    for (int e = offsets[v]; e < offsets[v + 1]; ++e)
      sum += weights[e];
    inverse[v] = sum == 0 ? 0 : alpha / sum;
  }

  auto step = [&](const auto& from, auto& to) {
    double dangling = 0;
    for (std::size_t v = 0; v < n; ++v)
      if (inverse[v] == 0)
        dangling += alpha * from[v];
    std::fill(to.begin(), to.end(), (1 - alpha + dangling) / n);
    for (std::size_t v = 0; v < n; ++v) {
      const double factor = from[v] * inverse[v];
      for (int e = offsets[v]; e < offsets[v + 1]; ++e)
        to[columns[e]] += factor * weights[e];
    }
  };
  auto difference = [&](const auto& lhs, const auto& rhs) {
    double l1 = 0, max_diff = 0;
    for (std::size_t v = 0; v < n; ++v) {
      const double delta = std::abs(lhs[v] - rhs[v]);
      l1 += delta;
      max_diff = std::max(max_diff, delta);
    }
    return std::pair{l1, max_diff};
  };

  int iterations = 0;
  double cpu_residual;
  do {
    step(previous, current);
    cpu_residual = difference(previous, current).second;
    previous.swap(current);
    ++iterations;
  } while (cpu_residual >= tolerance);

  const bool finite = std::all_of(gpu.begin(), gpu.end(),
      [](float rank) { return std::isfinite(rank) && rank >= 0; });
  const double mass = std::accumulate(gpu.begin(), gpu.end(), 0.0);
  const auto [l1, max_diff] = difference(gpu, previous);
  step(gpu, current);
  const auto [gpu_l1_residual, gpu_max_residual] = difference(gpu, current);
  step(previous, current);
  const double cpu_l1_residual = difference(previous, current).first;
  // The weighted update is an alpha-contraction in L1 on nonnegative graphs.
  const double l1_bound = (gpu_l1_residual + cpu_l1_residual) / (1 - alpha);
  // Allow float atomic summation error in the independent double-precision
  // residual check. The GPU stopping tolerance itself remains unchanged.
  constexpr double float_sum_slack = 32 * std::numeric_limits<float>::epsilon();
  const bool valid = finite && std::abs(mass - 1) <= float_sum_slack &&
                     gpu_max_residual <= tolerance + float_sum_slack &&
                     l1 <= l1_bound + float_sum_slack;
  std::cout << "PR CPU iterations : " << iterations
            << "\nPR CPU last step max : " << cpu_residual
            << "\nPR mass : " << mass
            << "\nPR L1 error : " << l1
            << "\nPR max error : " << max_diff
            << "\nPR independent max residual : " << gpu_max_residual
            << "\nNumber of errors : " << !valid << std::endl;
  return valid;
}

void test_pr(int num_arguments, char** argument_array) {
  // --
  // Define types

  using vertex_t = int;
  using edge_t = int;
  using weight_t = float;

  using csr_t =
      format::csr_t<memory_space_t::device, vertex_t, edge_t, weight_t>;

  // --
  // IO

  gunrock::io::cli::parameters_t arguments(num_arguments, argument_array,
                                        "Page Rank");

  csr_t csr;
  graph::graph_properties_t properties;

  if (arguments.binary) {
    csr.read_binary(arguments.filename);
  } else {
    io::matrix_market_t<vertex_t, edge_t, weight_t> mm;
    auto [market_properties, coo] = mm.load(arguments.filename);
    properties = market_properties;
    csr.from_coo(coo);
  }

  // --
  // Build graph

  auto G = graph::build<memory_space_t::device>(properties, csr);

  // --
  // Params and memory allocation

  srand(time(NULL));

  weight_t alpha = 0.85;
  weight_t tol = 1e-6;

  size_t n_vertices = G.get_number_of_vertices();
  size_t n_edges = G.get_number_of_edges();
  thrust::device_vector<weight_t> p(n_vertices);

  // Parse tags
  std::vector<std::string> tag_vect;
  gunrock::io::cli::parse_tag_string(arguments.tag_string, &tag_vect);

  // --
  // GPU Run

  // Get optimization options from CLI arguments
  gunrock::options_t options = arguments.get_options();

  // Create context
  auto context = std::make_shared<gcuda::multi_context_t>(0);

  std::vector<float> run_times;
  std::vector<int> iterations;

  auto benchmark_metrics =
      std::vector<benchmark::host_benchmark_t>(arguments.num_runs);
  for (int i = 0; i < arguments.num_runs; i++) {
    // Synchronize before each run to ensure clean state
    // This is critical for multiple runs to prevent segfaults
    context->get_context(0)->synchronize();
    
    benchmark::INIT_BENCH();

    // Create param and result structs with CLI options
    gunrock::pr::param_t<weight_t> param(alpha, tol, options);
    gunrock::pr::result_t<weight_t> result(p.data().get());

    int iteration_count = 0;
    result.iterations = &iteration_count;
    run_times.push_back(gunrock::pr::run(G, param, result, context));
    iterations.push_back(iteration_count);

    benchmark::host_benchmark_t metrics = benchmark::EXTRACT();
    benchmark_metrics[i] = metrics;

    benchmark::DESTROY_BENCH();
    
    // Synchronize after each run to ensure all operations complete
    context->get_context(0)->synchronize();
  }

  // Placeholder since PR does not use sources
  std::vector<int> src_placeholder;

  auto configuration = arguments.v2_config;
  if (!configuration.is_null()) {
    configuration["iterations"] = iterations;
    configuration["alpha"] = alpha;
    configuration["tolerance"] = tol;
  }

  // Export metrics
  if (arguments.export_metrics) {
    gunrock::util::stats::export_performance_stats(
        benchmark_metrics, n_edges, n_vertices, run_times, "pr",
        arguments.filename, "market", arguments.json_dir, arguments.json_file,
        src_placeholder, tag_vect, num_arguments, argument_array, configuration);
  }

  if (arguments.validate && !validate_pr(csr, p, alpha, tol))
    std::exit(EXIT_FAILURE);

  std::cout << "PR GPU iterations : " << iterations.back() << std::endl;

  // Log

  print::head(p, 40, "GPU rank");

  std::cout << "GPU Elapsed Time : " << run_times[arguments.num_runs - 1]
            << " (ms)" << std::endl;
}

int main(int argc, char** argv) {
  test_pr(argc, argv);
}
