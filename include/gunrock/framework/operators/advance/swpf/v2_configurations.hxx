#pragma once

#include <gunrock/framework/operators/configs.hxx>

namespace gunrock::operators::advance::swpf {

template <int Threads, int Items, swpf_algorithm_t Policy,
          swpf_mechanism_t Mechanism, swpf_target_t Target, swpf_scope_t Scope,
          swpf_storage_t Storage, int Distance, int Variant>
struct v2_configuration {
  static constexpr int threads = Threads;
  static constexpr int items = Items;
  static constexpr auto policy = Policy;
  static constexpr auto mechanism = Mechanism;
  static constexpr auto target = Target;
  static constexpr auto scope = Scope;
  static constexpr auto storage = Storage;
  static constexpr int distance = Distance;
  // GP issue order, SPP stage count, or IMV subgroup width.
  static constexpr int variant = Variant;

  static constexpr swpf_options_t options() {
    swpf_options_t o;
    o.threads = threads;
    o.items = items;
    o.algorithm = policy;
    o.mechanism = mechanism;
    o.target = target;
    o.scope = scope;
    o.storage = storage;
    o.distance = distance;
    if constexpr (policy == swpf_algorithm_t::spp)
      o.spp_stages = variant;
    if constexpr (policy == swpf_algorithm_t::imv)
      o.vector_width = variant;
    if constexpr (policy == swpf_algorithm_t::gp)
      o.gp_interleaved = variant != 0;
    return o;
  }

  static constexpr int slots = v2_slots(options());

  static_assert(threads > 0 && threads <= 1024 && threads % 32 == 0);
  static_assert(items > 0 && distance > 0);
  static_assert(mechanism != swpf_mechanism_t::legacy);
  static_assert(policy != swpf_algorithm_t::none ||
                (storage == swpf_storage_t::reg &&
                 (mechanism == swpf_mechanism_t::off || scope == swpf_scope_t::csr)));
  static_assert((policy != swpf_algorithm_t::gp &&
                 policy != swpf_algorithm_t::amac) ||
                distance <= items);
  static_assert(policy != swpf_algorithm_t::gp || variant == 0 || variant == 1);
  static_assert(policy != swpf_algorithm_t::spp ||
                ((variant == 2 || variant == 3) && distance <= items));
  static_assert(policy != swpf_algorithm_t::imv ||
                (storage == swpf_storage_t::shared && distance >= 2 &&
                 variant > 0 && variant <= 32 &&
                 (variant & (variant - 1)) == 0));
  static_assert(mechanism != swpf_mechanism_t::async_copy ||
                (policy == swpf_algorithm_t::gp &&
                 storage == swpf_storage_t::shared && variant == 0));

  static bool matches(const swpf_options_t& o) {
    if (o.threads != threads || o.items != items || o.algorithm != policy ||
        o.mechanism != mechanism || o.storage != storage)
      return false;
    if constexpr (mechanism == swpf_mechanism_t::hint)
      if (o.target != target || o.scope != scope)
        return false;
    if constexpr (policy != swpf_algorithm_t::none ||
                  mechanism != swpf_mechanism_t::off)
      if (o.distance != distance)
        return false;
    if constexpr (policy == swpf_algorithm_t::spp)
      return o.spp_stages == variant;
    if constexpr (policy == swpf_algorithm_t::imv)
      return o.vector_width == variant;
    if constexpr (policy == swpf_algorithm_t::gp)
      return o.gp_interleaved == (variant != 0);
    return true;
  }
};

// A single roster serves both CLI discovery and host-to-kernel dispatch.
// A visitor can stop enumeration by returning true.
template <typename visitor_t>
bool visit_v2_configurations(visitor_t visit) {
#define GUNROCK_MPV2_CONFIG(threads, items, policy, mechanism, target, scope, \
                            storage, distance, variant)                    \
  if (visit(v2_configuration<threads, items, swpf_algorithm_t::policy,      \
                             swpf_mechanism_t::mechanism,                  \
                             swpf_target_t::target, swpf_scope_t::scope,    \
                             swpf_storage_t::storage, distance, variant>{})) \
    return true;
#ifdef GUNROCK_MPV2_CONFIGURATIONS
#include GUNROCK_MPV2_CONFIGURATIONS
#else
#include <gunrock/framework/operators/advance/swpf/v2_configurations.inc>
#endif
#undef GUNROCK_MPV2_CONFIG
  return false;
}

inline bool has_v2_configuration(const swpf_options_t& options) {
  return visit_v2_configurations(
      [&](auto configuration) { return configuration.matches(options); });
}

inline constexpr auto v2_configuration_unavailable =
    "V2 combination was not compiled. See --list-v2-configurations "
    "or set ESSENTIALS_MPV2_CONFIGURATIONS at build time.";

}  // namespace gunrock::operators::advance::swpf
