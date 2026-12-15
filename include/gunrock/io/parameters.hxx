#include <cxxopts.hpp>
#include <nlohmann/json.hpp>
#include <string>
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <gunrock/framework/operators/configs.hxx>
#include <gunrock/framework/operators/advance/swpf/v2_configurations.hxx>
#include <gunrock/algorithms/algorithms.hxx>

namespace gunrock {
namespace io {
namespace cli {

// Forward declarations
operators::load_balance_t parse_load_balance(std::string str);
operators::filter_algorithm_t parse_filter_algorithm(std::string str);
operators::uniquify_algorithm_t parse_uniquify_algorithm(std::string str);

struct parameters_t {
  std::string filename;
  std::string source_string = "";
  std::string json_dir = ".";
  std::string json_file = "";
  std::string tag_string = "";
  int num_runs = 1;
  cxxopts::Options options;
  bool export_metrics = false;
  bool validate = false;
  bool binary = false;

  operators::swpf_options_t swpf;
  nlohmann::json v2_config;

  // Operator configuration parameters
  operators::load_balance_t advance_load_balance =
      operators::load_balance_t::block_mapped;
  operators::filter_algorithm_t filter_algorithm =
      operators::filter_algorithm_t::predicated;
  bool enable_filter = false;

  // Uniquify operator configuration
  bool enable_uniquify = false;
  operators::uniquify_algorithm_t uniquify_algorithm =
      operators::uniquify_algorithm_t::unique;
  bool best_effort_uniquify = true;
  float uniquify_percent = 100.0f;

  /**
   * @brief Construct a new parameters object and parse command line arguments.
   *
   * @param argc Number of command line arguments.
   * @param argv Command line arguments.
   */
  parameters_t(int argc, char** argv, std::string algorithm)
      : options(argv[0], algorithm + " example") {
    // Add command line options
    options.add_options()("help", "Print help")  // help
        ("export_metrics",
         "export performance analysis metrics")  // performance evaluation
        ("m,market", "Input file (.mtx, .mmio or .csr)",
         cxxopts::value<std::string>())(
            "d,json_dir", "JSON output directory",
            cxxopts::value<std::string>())  // json output directory
        ("f,json_file", "JSON output file",
         cxxopts::value<std::string>())  // json output file
        ("t,tag", "Tags for the JSON output; comma-separated string of tags",
         cxxopts::value<std::string>())  // tags
        ("advance_load_balance",
         "Load balancing technique for advance operator (thread_mapped, "
         "block_mapped, merge_path, etc.)",
         cxxopts::value<std::string>())  // advance load balance
        ("advance", "Alias for --advance_load_balance",
         cxxopts::value<std::string>())(
            "swpf", "Software prefetch algorithm (none, gp, spp)",
            cxxopts::value<std::string>()->default_value("none"))(
            "swpf-target", "Software prefetch cache target (l1, l2)",
            cxxopts::value<std::string>()->default_value("l2"))(
            "swpf-distance", "Software prefetch lookahead (1, 2, 4, 8)",
            cxxopts::value<std::string>()->default_value("2"))(
            "list-v2-configurations", "Print the compiled Merge Path V2 configurations")(
            "schedule", "Optimized V2 scheduling policy (serial, gp, spp, amac, imv)",
            cxxopts::value<std::string>())(
            "prefetch", "V2 prefetch mechanism (off, hint, async_copy)",
            cxxopts::value<std::string>())(
            "prefetch-target", "V2 hint cache (l1, l2)",
            cxxopts::value<std::string>())(
            "prefetch-scope", "V2 hint scope (csr, state, both)",
            cxxopts::value<std::string>())(
            "schedule-storage", "V2 state storage (reg, shared)",
            cxxopts::value<std::string>())(
            "threads-per-block", "V2 threads per CTA",
            cxxopts::value<int>())(
            "items-per-thread", "V2 merge items per thread",
            cxxopts::value<int>())(
            "group-size", "GP group size",
            cxxopts::value<int>())(
            "gp-order", "GP hint order (split, interleaved)",
            cxxopts::value<std::string>())(
            "pipeline-distance", "SPP or serial hint lead",
            cxxopts::value<int>())(
            "spp-stages", "SPP stages (2, 3)",
            cxxopts::value<int>())(
            "inflight", "AMAC live records or IMV live vectors",
            cxxopts::value<int>())(
            "vector-width", "IMV subgroup width",
            cxxopts::value<int>())(
            "filter_algorithm",
            "Filter algorithm (remove, predicated, compact, bypass)",
            cxxopts::value<std::string>())               // filter algorithm
        ("enable_filter", "Enable filter operator")      // enable filter
        ("enable_uniquify", "Enable uniquify operator")  // enable uniquify
        ("uniquify_algorithm", "Uniquify algorithm (unique, unique_copy)",
         cxxopts::value<std::string>())  // uniquify algorithm
        ("best_effort_uniquify",
         "Best-effort uniquification (skip sorting)")  // best effort
        ("uniquify_percent", "Percentage of elements to uniquify (0-100)",
         cxxopts::value<float>());  // uniquify percent

    // Algorithms with sources
    if (algorithm == "Betweenness Centrality" ||
        algorithm == "Breadth First Search" ||
        algorithm == "Single Source Shortest Path") {
      options.add_options()("s,src",
                            "Source(s) (random if omitted); "
                            "comma-separated string of ints",
                            cxxopts::value<std::string>())  // source
          ("n,num_runs", "Number of runs (ignored if multiple sources passed)",
           cxxopts::value<int>());  // runs
      options.add_options()("validate", "CPU validation");
    } else {
      options.add_options()("n,num_runs", "Number of runs",
                            cxxopts::value<int>());  // runs
    }
    if (algorithm == "Page Rank")
      options.add_options()("validate", "CPU validation");

    // Parse command line arguments
    auto result = options.parse(argc, argv);
    auto fail = [](const std::string& message) {
      std::cerr << "Error: " << message << std::endl;
      std::exit(EXIT_FAILURE);
    };
    const bool graph_apps = algorithm == "Breadth First Search" ||
        algorithm == "Single Source Shortest Path" || algorithm == "Page Rank";
    if (result.count("list-v2-configurations")) {
#if __HIP_PLATFORM_NVIDIA__
      if (!graph_apps)
        fail("Optimized V2 is available for bfs, sssp and pr");
      auto configurations = nlohmann::json::array();
      operators::advance::swpf::visit_v2_configurations([&](auto cfg) {
        configurations.push_back(effective_v2_config(cfg.options()));
        return false;
      });
      std::cout << configurations.dump(2) << '\n';
      std::exit(0);
#else
      fail("Optimized V2 requires the NVIDIA backend");
#endif
    }
    if (result.count("help") || !result.count("market")) {
      std::cout << options.help({""}) << std::endl;
      std::exit(0);
    }

    filename = result["market"].as<std::string>();
    binary = util::is_binary_csr(filename);
    if (!binary && !util::is_market(filename)) {
      fail("--market requires a .mtx, .mmio or .csr file");
    }

    if (result.count("validate") == 1) {
      validate = true;
    }

    if (result.count("export_metrics") == 1) {
      export_metrics = true;
    }

    if (result.count("num_runs") == 1) {
      num_runs = result["num_runs"].as<int>();
      if (num_runs < 1)
        fail("--num_runs must be positive");
    }

    if (result.count("tag") == 1) {
      tag_string = result["tag"].as<std::string>();
    }

    if (result.count("src") == 1) {
      source_string = result["src"].as<std::string>();
    }

    if (result.count("json_dir") == 1) {
      json_dir = result["json_dir"].as<std::string>();
    }

    if (result.count("json_file") == 1) {
      json_file = result["json_file"].as<std::string>();
    }

    if (result.count("advance_load_balance") == 1) {
      advance_load_balance =
          parse_load_balance(result["advance_load_balance"].as<std::string>());
    }

    if (result.count("advance") != 0) {
      if (result.count("advance_load_balance") != 0)
        fail("use either --advance or --advance_load_balance");
      advance_load_balance =
          parse_load_balance(result["advance"].as<std::string>());
    }

    const auto swpf_name = result["swpf"].as<std::string>();
    if (swpf_name == "none")
      swpf.algorithm = operators::swpf_algorithm_t::none;
    else if (swpf_name == "gp")
      swpf.algorithm = operators::swpf_algorithm_t::gp;
    else if (swpf_name == "spp")
      swpf.algorithm = operators::swpf_algorithm_t::spp;
    else
      fail("--swpf must be none, gp, or spp");

    const auto target_name = result["swpf-target"].as<std::string>();
    if (target_name == "l1")
      swpf.target = operators::swpf_target_t::l1;
    else if (target_name == "l2")
      swpf.target = operators::swpf_target_t::l2;
    else
      fail("--swpf-target must be l1 or l2");
    const auto distance_name = result["swpf-distance"].as<std::string>();
    if (distance_name != "1" && distance_name != "2" && distance_name != "4" &&
        distance_name != "8")
      fail("--swpf-distance must be 1, 2, 4, or 8");
    swpf.distance = std::stoi(distance_name);
    using namespace operators;
    const bool legacy =
        result.count("swpf") || result.count("swpf-target") ||
        result.count("swpf-distance");
    const bool modern = result.count("schedule") || result.count("prefetch") ||
        result.count("prefetch-target") || result.count("prefetch-scope") ||
        result.count("schedule-storage") || result.count("threads-per-block") ||
        result.count("items-per-thread") || result.count("group-size") ||
        result.count("gp-order") || result.count("pipeline-distance") ||
        result.count("spp-stages") || result.count("inflight") ||
        result.count("vector-width");
    const bool v2 = advance_load_balance == load_balance_t::merge_path_v2;
    const bool optimized =
        advance_load_balance == load_balance_t::merge_path_v2_optimized;

    if (modern && legacy)
      fail("use either --swpf flags or the V2 scheduling and prefetch flags");
    if (modern && !optimized)
      fail("V2 scheduling and prefetch flags require --advance=merge_path_v2_optimized");
    if (optimized && !graph_apps)
      fail("Optimized V2 is available for bfs, sssp and pr");
#if !__HIP_PLATFORM_NVIDIA__
    if (v2 || optimized)
      fail("Merge Path V2 requires the NVIDIA backend");
#endif
    if (!optimized && swpf.algorithm != swpf_algorithm_t::none) {
      if (algorithm != "Breadth First Search" &&
          algorithm != "Single Source Shortest Path" &&
          algorithm != "Betweenness Centrality")
        fail("legacy software prefetch is available for bfs, sssp and bc");
      if (algorithm != "Betweenness Centrality" &&
          advance_load_balance != load_balance_t::merge_path)
        fail("legacy software prefetch requires --advance=merge_path");
    }

    if (modern) {
      auto string_arg = [&](const char* name, const char* fallback) {
        return result.count(name) ? result[name].as<std::string>() : fallback;
      };
      const auto policy = string_arg("schedule", "serial");
      if (policy == "gp")
        swpf.algorithm = swpf_algorithm_t::gp;
      else if (policy == "spp")
        swpf.algorithm = swpf_algorithm_t::spp;
      else if (policy == "amac")
        swpf.algorithm = swpf_algorithm_t::amac;
      else if (policy == "imv")
        swpf.algorithm = swpf_algorithm_t::imv;
      else if (policy != "serial")
        fail("unknown --schedule " + policy);

      const auto mechanism = string_arg("prefetch", "off");
      if (mechanism == "off")
        swpf.mechanism = swpf_mechanism_t::off;
      else if (mechanism == "hint")
        swpf.mechanism = swpf_mechanism_t::hint;
      else if (mechanism == "async_copy")
        swpf.mechanism = swpf_mechanism_t::async_copy;
      else
        fail("unknown --prefetch " + mechanism);
      if (mechanism != "hint" &&
          (result.count("prefetch-target") || result.count("prefetch-scope")))
        fail("--prefetch-target and --prefetch-scope require --prefetch=hint");

      const auto target = string_arg("prefetch-target", "l2");
      if (target != "l1" && target != "l2")
        fail("--prefetch-target must be l1 or l2");
      swpf.target = target == "l1" ? swpf_target_t::l1 : swpf_target_t::l2;
      const auto scope = string_arg("prefetch-scope", policy == "serial" ? "csr" : "both");
      if (scope == "csr")
        swpf.scope = swpf_scope_t::csr;
      else if (scope == "state")
        swpf.scope = swpf_scope_t::state;
      else if (scope != "both")
        fail("--prefetch-scope must be csr, state or both");

      const auto storage = string_arg("schedule-storage", "reg");
      if (storage != "reg" && storage != "shared")
        fail("--schedule-storage must be reg or shared");
      swpf.storage = storage == "shared" ? swpf_storage_t::shared
                                         : swpf_storage_t::reg;
      const auto order = string_arg("gp-order", "split");
      if (order != "split" && order != "interleaved")
        fail("--gp-order must be split or interleaved");
      swpf.gp_interleaved = order == "interleaved";

      auto policy_int = [&](const char* name, bool allowed, int& value) {
        if (result.count(name)) {
          if (!allowed)
            fail(std::string("--") + name + " is incompatible with this schedule");
          value = result[name].as<int>();
        }
      };
      policy_int("threads-per-block", true, swpf.threads);
      policy_int("items-per-thread", true, swpf.items);
      policy_int("group-size", policy == "gp", swpf.distance);
      policy_int("pipeline-distance", policy == "spp" ||
                     (policy == "serial" && mechanism == "hint"), swpf.distance);
      policy_int("spp-stages", policy == "spp", swpf.spp_stages);
      policy_int("inflight", policy == "amac" || policy == "imv", swpf.distance);
      policy_int("vector-width", policy == "imv", swpf.vector_width);
      if (result.count("gp-order") && policy != "gp")
        fail("--gp-order requires --schedule=gp");
      if ((result.count("group-size") || (policy == "amac" && result.count("inflight"))) &&
          swpf.distance > swpf.items)
        fail("group size or inflight count exceeds items-per-thread");
    }
    if (v2 || optimized) {
      swpf.report_work = std::getenv("GUNROCK_V2_REPORT_WORK") != nullptr;
      nlohmann::json config = {{"advance", "merge_path_v2"}};
      if (optimized) {
        const auto effective = resolve_v2(swpf);
        if (!advance::swpf::has_v2_configuration(effective))
          fail(advance::swpf::v2_configuration_unavailable);
        config = effective_v2_config(effective);
      }
      const auto requested = requested_v2_flags(result);
      v2_config = {
          {"requested", {{"interface", legacy ? "legacy" : modern ? "v2" : "default"},
                         {"flags", requested}, {"distance", swpf.distance}}},
          {"effective", config}};

      std::cout << "V2 configuration " << v2_config.dump() << '\n';
    }

    if (result.count("filter_algorithm") == 1) {
      filter_algorithm =
          parse_filter_algorithm(result["filter_algorithm"].as<std::string>());
    }

    if (result.count("enable_filter") == 1) {
      enable_filter = true;
    }

    if (result.count("enable_uniquify") == 1) {
      enable_uniquify = true;
    }

    if (result.count("uniquify_algorithm") == 1) {
      uniquify_algorithm = parse_uniquify_algorithm(
          result["uniquify_algorithm"].as<std::string>());
    }

    if (result.count("best_effort_uniquify") == 1) {
      best_effort_uniquify = true;
    }

    if (result.count("uniquify_percent") == 1) {
      uniquify_percent = result["uniquify_percent"].as<float>();
    }
  }

  static nlohmann::json effective_v2_config(
      const operators::swpf_options_t& effective) {
    using namespace operators;
    const char* schedule[] = {"serial", "gp", "spp", "amac", "imv"};
    const char* prefetch[] = {"legacy", "off", "hint", "async_copy"};
    const char* scope[] = {"csr", "state", "both"};
    nlohmann::json config = {
        {"advance", "merge_path_v2_optimized"},
        {"schedule", schedule[static_cast<int>(effective.algorithm)]},
        {"prefetch", prefetch[static_cast<int>(effective.mechanism)]},
        {"threads_per_block", effective.threads},
        {"items_per_thread", effective.items},
        {"schedule_storage", effective.storage == swpf_storage_t::shared ? "shared" : "reg"},
        {"slots", v2_slots(effective)},
    };
    if (effective.mechanism == swpf_mechanism_t::hint) {
      config["prefetch_target"] = effective.target == swpf_target_t::l1 ? "l1" : "l2";
      config["prefetch_scope"] = scope[static_cast<int>(effective.scope)];
    }
    if (effective.algorithm == swpf_algorithm_t::gp) {
      config["group_size"] = v2_slots(effective);
      config["gp_order"] = effective.gp_interleaved ? "interleaved" : "split";
    } else if (effective.algorithm == swpf_algorithm_t::amac ||
               effective.algorithm == swpf_algorithm_t::imv) {
      config["inflight"] = effective.algorithm == swpf_algorithm_t::imv
                                  ? effective.distance : v2_slots(effective);
      if (effective.algorithm == swpf_algorithm_t::imv)
        config["vector_width"] = effective.vector_width;
    } else {
      if (effective.algorithm == swpf_algorithm_t::spp)
        config["spp_stages"] = effective.spp_stages;
      if (effective.algorithm == swpf_algorithm_t::spp ||
          effective.mechanism == swpf_mechanism_t::hint)
        config["pipeline_distance"] = effective.distance;
    }
    return config;
  }

  static nlohmann::json requested_v2_flags(const cxxopts::ParseResult& result) {
    auto flags = nlohmann::json::object();
    for (const auto* flag : {"advance", "advance_load_balance", "swpf",
                             "swpf-target", "swpf-distance", "schedule",
                             "prefetch", "prefetch-target", "prefetch-scope",
                             "schedule-storage", "gp-order"})
      if (result.count(flag))
        flags[flag] = result[flag].as<std::string>();
    for (const auto* flag : {"threads-per-block", "items-per-thread", "group-size",
                             "pipeline-distance", "spp-stages", "inflight",
                             "vector-width"})
      if (result.count(flag))
        flags[flag] = result[flag].as<int>();
    return flags;
  }

  /**
   * @brief Create an options_t struct from the parsed CLI arguments.
   *
   * This helper method converts the CLI parameters into a gunrock::options_t
   * struct that can be passed to algorithm param_t constructors.
   *
   * @return gunrock::options_t Options struct with CLI values.
   */
  gunrock::options_t get_options() const {
    gunrock::options_t opts;
    opts.swpf = swpf;
    opts.advance_load_balance = advance_load_balance;
    opts.filter_algorithm = filter_algorithm;
    opts.enable_filter = enable_filter;
    opts.enable_uniquify = enable_uniquify;
    opts.uniquify_algorithm = uniquify_algorithm;
    opts.best_effort_uniquify = best_effort_uniquify;
    opts.uniquify_percent = uniquify_percent;
    return opts;
  }
};

void parse_source_string(std::string source_str,
                         std::vector<int>* source_vect,
                         int n_vertices,
                         int n_runs) {
  if (source_str == "") {
    // Generate random starting source
    std::random_device seed;
    std::mt19937 engine(seed());
    for (int i = 0; i < n_runs; i++) {
      std::uniform_int_distribution<int> dist(0, n_vertices - 1);
      source_vect->push_back(dist(engine));
    }
  } else {
    std::stringstream ss(source_str);
    while (ss.good()) {
      std::string source;
      getline(ss, source, ',');
      int source_int;
      try {
        source_int = std::stoi(source);
      } catch (...) {
        std::cout << "Error: Invalid source"
                  << "\n";
        exit(1);
      }
      if (source_int >= 0 && source_int < n_vertices) {
        source_vect->push_back(source_int);
      } else {
        std::cout << "Error: Invalid source"
                  << "\n";
        exit(1);
      }
    }
    if (source_vect->size() == 1) {
      source_vect->insert(source_vect->end(), n_runs - 1, source_vect->at(0));
    }
  }
}

void parse_tag_string(std::string tag_str, std::vector<std::string>* tag_vect) {
  std::stringstream ss(tag_str);
  while (ss.good()) {
    std::string tag;
    getline(ss, tag, ',');
    if (tag != "") {
      tag_vect->push_back(tag);
    }
  }
}

/**
 * @brief Parse load_balance_t enum from string.
 *
 * @param str String representation (case-insensitive).
 * @return operators::load_balance_t Enum value.
 */
operators::load_balance_t parse_load_balance(std::string str) {
  std::transform(str.begin(), str.end(), str.begin(), ::tolower);

  if (str == "thread_mapped")
    return operators::load_balance_t::thread_mapped;
  if (str == "warp_mapped")
    return operators::load_balance_t::warp_mapped;
  if (str == "block_mapped")
    return operators::load_balance_t::block_mapped;
  if (str == "bucketing")
    return operators::load_balance_t::bucketing;
  if (str == "merge_path")
    return operators::load_balance_t::merge_path;
  if (str == "merge_path_v2")
    return operators::load_balance_t::merge_path_v2;
  if (str == "merge_path_v2_optimized")
    return operators::load_balance_t::merge_path_v2_optimized;
  if (str == "work_stealing")
    return operators::load_balance_t::work_stealing;

  // Default to block_mapped
  return operators::load_balance_t::block_mapped;
}

/**
 * @brief Parse filter_algorithm_t enum from string.
 *
 * @param str String representation (case-insensitive).
 * @return operators::filter_algorithm_t Enum value.
 */
operators::filter_algorithm_t parse_filter_algorithm(std::string str) {
  std::transform(str.begin(), str.end(), str.begin(), ::tolower);

  if (str == "remove")
    return operators::filter_algorithm_t::remove;
  if (str == "predicated")
    return operators::filter_algorithm_t::predicated;
  if (str == "compact")
    return operators::filter_algorithm_t::compact;
  if (str == "bypass")
    return operators::filter_algorithm_t::bypass;

  // Default to predicated
  return operators::filter_algorithm_t::predicated;
}

/**
 * @brief Parse uniquify_algorithm_t enum from string.
 *
 * @param str String representation (case-insensitive).
 * @return operators::uniquify_algorithm_t Enum value.
 */
operators::uniquify_algorithm_t parse_uniquify_algorithm(std::string str) {
  std::transform(str.begin(), str.end(), str.begin(), ::tolower);

  if (str == "unique")
    return operators::uniquify_algorithm_t::unique;
  if (str == "unique_copy")
    return operators::uniquify_algorithm_t::unique_copy;

  // Default to unique
  return operators::uniquify_algorithm_t::unique;
}

}  // namespace cli
}  // namespace io
}  // namespace gunrock
