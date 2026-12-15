#!/usr/bin/env python3
"""Build and run staged Merge Path V2 campaigns using the native suite runner."""

import argparse
from dataclasses import replace
import csv
import itertools
import json
import os
import math
import statistics
from pathlib import Path
import subprocess
import sys

import yaml

from run_native_suite import NativeRunner, REPO, Suite


THREADS = (64, 128, 256)
ITEMS = (5, 8, 11, 16, 32)
DEFAULT = (128, 5)
MAX_SLOTS = 8
CUDA_HOME = Path("/usr/local/cuda-12.8")


def base_suite(root, runs, seed, warmups):
    old = yaml.safe_load((REPO / "profiling/swpf_suite.yaml").read_text())
    common = [
        "--market", "{binary}", "--num_runs", "{runs}", "--export_metrics",
        "--json_dir", "{output_dir}", "--json_file", "native.json",
    ]
    apps = {}
    graph_cases = old["applications"]["bfs"]["cases"]
    for app in ("bfs", "sssp", "pr"):
        has_source = app != "pr"
        apps[app] = {
            "repeat_mode": "runs_in_one_process",
            "load_balance": {"flag": "--advance", "policy": "merge_path_v2_optimized"},
            "args": common + (["--src", "{source}"] if has_source else []),
            "cases": graph_cases if has_source else [{"graph": c["graph"]} for c in graph_cases],
        }
    return dict(runs=runs, seed=seed, warmups=warmups, binary_root=str(root),
                supported_load_balances=["merge_path_v2_optimized"], graphs=old["graphs"],
                applications=apps)


def config(policy, shape=DEFAULT, storage="reg", **kwargs):
    threads, items = shape
    return {"schedule": policy, "prefetch": "off", "schedule-storage": storage,
            "threads-per-block": threads, "items-per-thread": items, **kwargs}


def group_sizes(items, budget):
    # Keep the full-group point explicit, even when it exceeds the slot cap.
    # The manifest will then show why that point was skipped.
    sizes = {4, min(MAX_SLOTS, items), items} if budget == "screen" else (
        set(range(1, min(MAX_SLOTS, items) + 1)) | {items})
    return sorted(sizes)


def knobs(shape):
    for storage in ("reg", "shared"):
        for group in group_sizes(shape[1], "broad"):
            yield config("gp", shape, storage, **{"group-size": group})
        for stages, distance in itertools.product((2, 3), (1, 2, 4, 8)):
            yield config("spp", shape, storage, **{
                "spp-stages": stages, "pipeline-distance": distance,
            })
        for slots in (2, 4, 8, 16):
            yield config("amac", shape, storage, inflight=slots)
    for slots, width in itertools.product((2, 4, 8), (8, 16, 32)):
        yield config("imv", shape, "shared", inflight=slots, **{"vector-width": width})


def skip_reason(cfg, app):
    policy = cfg["schedule"]
    items = cfg["items-per-thread"]
    threads = cfg["threads-per-block"]
    slots = 0
    if policy == "gp":
        slots = cfg["group-size"]
    elif policy == "amac":
        slots = cfg["inflight"]
    elif policy == "spp":
        distance = cfg["pipeline-distance"]
        if distance >= items:
            return "distance cannot overlap this thread's merge items"
        slots = min(items, 1 + distance * (cfg["spp-stages"] - 1))
    elif policy == "imv":
        slots = cfg["inflight"] + 1
    elif cfg["prefetch"] == "hint":
        distance = cfg["pipeline-distance"]
        if distance >= items:
            return "serial lookahead has no overlap with retirement at this tile size"
        slots = min(items, 1 + distance)
    if policy in {"gp", "amac"} and slots > items:
        return "size exceeds the thread's merge items"
    if slots > MAX_SLOTS:
        return "implementation limit of eight live slots"
    if cfg["schedule-storage"] == "shared":
        rows = ((4 * (threads * items + 1) + 15) // 16) * 16
        state = (16 if app == "bfs" else 20) * threads * slots
        if rows + state + 32 > 48 * 1024:
            return "compiled shared-memory layout exceeds the 48 KiB launch limit"
    if (app in {"bfs", "sssp"} and cfg.get("prefetch-scope") == "state"
            and cfg.get("prefetch-target") == "l1"):
        return f"{app.upper()} state-only hook uses L2 for all addresses"
    return ""


def shape_of(cfg):
    return cfg["threads-per-block"], cfg["items-per-thread"]


def policy_key(cfg):
    return cfg["schedule"], cfg.get("spp-stages")


def hint_variants(cfg):
    scopes = ("csr",) if cfg["schedule"] == "serial" else ("csr", "state", "both")
    for target, scope in itertools.product(("l1", "l2"), scopes):
        yield {**cfg, "prefetch": "hint", "prefetch-target": target, "prefetch-scope": scope}
    if cfg["schedule"] == "gp" and cfg["schedule-storage"] == "shared":
        yield {**cfg, "prefetch": "async_copy"}


def canonical(cfg):
    cfg = dict(cfg)
    if cfg["schedule"] == "gp":
        if cfg["prefetch"] != "hint" or cfg.get("prefetch-scope") == "csr":
            cfg["gp-order"] = "split"
        else:
            cfg.setdefault("gp-order", "split")
    return cfg


def config_key(cfg):
    return tuple(sorted(canonical(cfg).items()))


def select(rows, limit, group):
    used = {}
    # Use the latest measurement of each configuration. Repeated controls
    # from earlier stages must not consume several places in the shortlist.
    distinct = {config_key(row["requested"]): row for row in rows}
    for row in sorted(distinct.values(), key=lambda r: float(r["gpu_median_ms"])):
        cfg = canonical(row["requested"])
        key = group(cfg)
        if used.get(key, 0) < limit:
            used[key] = used.get(key, 0) + 1
            yield cfg


def candidates(stage, history, budget, app):
    if stage == "A":
        for shape in itertools.product(THREADS, ITEMS):
            yield config("serial", shape)
    if stage == "B":
        if budget == "screen":
            best = list(select(history, 1, lambda _: None))
            shape_list = [DEFAULT, (128, 11), (128, 16), *map(shape_of, best)]
        else:
            best = list(select(history, 3, lambda _: None))
            shape_list = [DEFAULT, (128, 16), (128, 32), *map(shape_of, best)]
        for shape in dict.fromkeys([*shape_list, (64, 5)]):
            if budget == "screen":
                for storage, group in itertools.product(
                        ("reg", "shared"), group_sizes(shape[1], budget)):
                    yield config("gp", shape, storage, **{"group-size": group})
                for policy, storage, kwargs in [
                    ("spp", "reg", {"spp-stages": 2, "pipeline-distance": 2}),
                    ("spp", "reg", {"spp-stages": 3, "pipeline-distance": 2}),
                    ("spp", "shared", {"spp-stages": 3, "pipeline-distance": 2}),
                    ("amac", "reg", {"inflight": 4}),
                    ("imv", "shared", {"inflight": 2, "vector-width": 32}),
                ]:
                    yield config(policy, shape, storage, **kwargs)
            else:
                yield from knobs(shape)
    if stage == "C":
        for distance in (1, 2, 4, 8):
            cfg = config("serial", **{"pipeline-distance": distance})
            yield from hint_variants(cfg)
        scheduled = [r for r in history if r["requested"]["schedule"] != "serial"]
        picks = list(select(scheduled, 1 if budget == "screen" else 2, policy_key))
        # An off-mode ranking cannot rule out a different outcome under hints
        # or async copy. Keep both sides of the 4-vs-5 comparison under both
        # five-item geometries and both storage layouts.
        for shape, storage, group in itertools.product(
                ((64, 5), DEFAULT), ("reg", "shared"), (4, 5)):
            picks.append(config("gp", shape, storage, **{"group-size": group}))
        for cfg in picks:
            yield cfg
            yield from hint_variants(cfg)
            if cfg["schedule"] == "gp":
                interleaved = {**cfg, "gp-order": "interleaved", "prefetch": "hint",
                               "prefetch-target": "l2", "prefetch-scope": "both"}
                yield interleaved
                if cfg["schedule-storage"] == "reg":
                    shared = {**cfg, "schedule-storage": "shared"}
                    yield shared
                    yield {**shared, "prefetch": "async_copy"}
            if budget != "screen":
                shape = shape_of(cfg)
                legal = [c for c in knobs(shape) if policy_key(c) == policy_key(cfg)
                         and c["schedule-storage"] == cfg["schedule-storage"]
                         and not skip_reason(c, app)]
                if legal:
                    for alternative in (legal[0], legal[-1]):
                        yield alternative
                        yield from hint_variants(alternative)
    if stage == "D":
        group = (lambda c: c["prefetch"]) if budget == "screen" else (
            lambda c: (*policy_key(c), c["prefetch"]))
        for cfg in select(history, 1, group):
            for key, values in (("threads-per-block", THREADS), ("items-per-thread", ITEMS),
                                ("group-size", range(1, min(MAX_SLOTS, cfg["items-per-thread"]) + 1)),
                                ("pipeline-distance", (1, 2, 4, 8)),
                                ("inflight", (2, 4, 8)), ("vector-width", (8, 16, 32))):
                if key not in cfg:
                    continue
                # For G=4 at I=5, G=5 is the useful boundary case when
                # the screen budget permits only one equally near neighbor.
                adjacent = sorted((v for v in values if v != cfg[key]),
                                  key=lambda v: (abs(v - cfg[key]), -v))
                neighbors = []
                for value in adjacent:
                    neighbor = {**cfg, key: value}
                    if key == "items-per-thread" and cfg["schedule"] == "gp":
                        group = cfg["group-size"]
                        if group == min(MAX_SLOTS, cfg["items-per-thread"]):
                            neighbor["group-size"] = min(MAX_SLOTS, value)
                    if not skip_reason(neighbor, app):
                        neighbors.append(neighbor)
                yield from neighbors[:1 if budget == "screen" else 2]
    if stage == "E":
        yield config("serial")
        yield from select(history, 3, lambda _: None)
        best_by_mechanism = list(select(history, 1, lambda c: c["prefetch"]))
        yield from best_by_mechanism
        five_item_gp = [r for r in history if r["requested"]["schedule"] == "gp"
                        and r["requested"]["items-per-thread"] == 5
                        and r["requested"]["group-size"] in (4, 5)]
        yield from select(five_item_gp, 1, lambda _: None)


def key_for(app, graph, source):
    return f"{app}/{graph}/{source}"


def load_history(folder, through):
    history = {}
    for stage in through:
        rows_by_case = {}
        # A repair run supersedes original rows by exact case and variant.
        for name in (stage, stage + "-repair"):
            here = folder / name / "native-summary.csv"
            if not here.exists():
                continue
            with here.open() as stream:
                for row in csv.DictReader(stream):
                    key = key_for(row["benchmark"], row["graph"], row["source"])
                    rows_by_case[key, row["variant"]] = row
        for (key, _), row in rows_by_case.items():
            if row["status"] != "OK":
                continue
            cfg = json.loads(row["v2_configuration"])
            row["requested"] = canonical({
                k.replace("_", "-"): v for k, v in cfg.items()
                if k not in {"slots", "advance", "implementation"}})
            row["stage"] = stage
            history.setdefault(key, []).append(row)
    return history


def paired_off(cfg):
    off = {key: value for key, value in cfg.items()
           if key not in {"prefetch-target", "prefetch-scope"}}
    off["prefetch"] = "off"
    if off["schedule"] == "serial":
        off.pop("pipeline-distance", None)
    return canonical(off)


def common_configs(history):
    references = {}
    times = {}
    for key, rows in history.items():
        default = [r for r in rows if r["requested"] == config("serial")]
        if not default:
            continue
        references[key] = float(default[-1]["gpu_median_ms"])
        for row in rows:
            identity = config_key(row["requested"])
            times.setdefault(identity, {})[key] = float(row["gpu_median_ms"])
    if len(references) != 9:
        return []
    scores = [(math.exp(sum(math.log(values[key] / baseline)
                            for key, baseline in references.items()) / len(references)),
               dict(identity))
              for identity, values in times.items() if set(values) == set(references)]
    return sorted(scores, key=lambda row: row[0])


def make_suite(args):
    counts = {"A": 3, "B": 3 if args.budget == "screen" else 10,
              "C": 3 if args.budget == "screen" else 10, "D": 10, "E": 20}
    stage = args.stage
    spec = base_suite(args.data_root, args.runs or counts[stage],
                      args.seed + ord(stage), args.warmups)
    if args.validate:
        spec["runs"], spec["warmups"] = 1, 0
    history = load_history(args.output_dir, "ABCDE"[: "ABCDE".index(stage)])
    history = {case: [r for r in rows if not skip_reason(r["requested"], case.split("/")[0])]
               for case, rows in history.items()}
    roster = json.loads(subprocess.check_output(
        [str((args.build_bin / "bfs").resolve()), "--list-v2-configurations"],
        text=True))
    compiled = [canonical({k.replace("_", "-"): v for k, v in c.items()
                           if k not in {"slots", "advance", "implementation"}})
                for c in roster]
    available = {config_key(c) for c in compiled}
    configs, rows, selection = [], [], {}
    for app, application in spec["applications"].items():
        for case in application["cases"]:
            source = case.get("source", [0])[0]
            key = key_for(app, case["graph"], source)
            seen = set()
            proposed = list(candidates(stage, history.get(key, []), args.budget, app))
            if stage == "A":
                proposed += [c for c in compiled if c["schedule"] == "serial"
                             and c["prefetch"] == "off"]
            if stage == "B":
                proposed += [c for c in compiled if c["schedule"] != "serial"
                             and c["prefetch"] == "off"]
            if stage == "C":
                proposed += [c for c in compiled if c["prefetch"] != "off"]
                proposed += [paired_off(c) for c in proposed if c["prefetch"] != "off"
                             and config_key(paired_off(c)) in available]
            if stage == "D" and not any(config_key(c) in available for c in proposed):
                proposed += list(select(history.get(key, []), 1, policy_key))
            if stage == "E":
                proposed.extend(cfg for _, cfg in common_configs(history)[:1])
                proposed += [{**cfg, "group-size": 5 if cfg["group-size"] == 4 else 4}
                             for cfg in proposed if cfg["schedule"] == "gp"
                             and cfg["items-per-thread"] == 5
                             and cfg["group-size"] in (4, 5)]
                proposed += [paired_off(cfg) for cfg in proposed
                             if cfg["prefetch"] != "off"]
            for cfg in proposed:
                cfg = canonical(cfg)
                identity = config_key(cfg)
                if identity in seen:
                    continue
                seen.add(identity)
                skip = "" if identity in available else "configuration absent from the executable"
                rows.append({"case": key, "requested": cfg, "skip_reason": skip})
                if not skip:
                    if cfg not in configs:
                        configs.append(cfg)
                    selection.setdefault(key, []).append(configs.index(cfg))
    if not configs:
        raise ValueError(f"no candidates for stage {stage}")
    spec.update(v2_variants=configs, v2_selection=selection)
    return spec, rows


def resource_key(app, cfg):
    policy = cfg["schedule"]
    variant = cfg.get("spp-stages", 0)
    if policy == "gp":
        variant = int(cfg.get("gp-order") == "interleaved")
    return (app, policy, cfg["prefetch"], cfg.get("prefetch-target", "l2"),
            cfg.get("prefetch-scope", "csr"), cfg["schedule-storage"], str(variant),
            str(cfg["threads-per-block"]), str(cfg["items-per-thread"]))


def fastest_with_ties(rows):
    fastest = min(rows, key=lambda r: float(r["gpu_median_ms"]))
    minimum = float(fastest["gpu_median_ms"])
    tied = [row for row in rows
            if float(row["gpu_median_ms"]) - minimum <=
            max(float(row["gpu_mad_ms"]), float(fastest["gpu_mad_ms"]))]
    policy_rank = {"serial": 0, "gp": 1, "spp": 2, "amac": 3, "imv": 4}
    mechanism_rank = {"off": 0, "hint": 1, "async_copy": 2}
    selected = min(tied, key=lambda row: (
        policy_rank[row["requested"]["schedule"]], mechanism_rank[row["requested"]["prefetch"]],
        row["dynamic_shared_bytes"], float(row["gpu_median_ms"])))
    return {**selected, "fastest_observed_ms": minimum, "within_mad": len(tied)}


def report(folder):
    history = load_history(folder, "ABCDE")
    references = {}
    reference_file = folder.parent / "reference" / "native-summary.csv"
    if reference_file.exists():
        with reference_file.open() as stream:
            for row in csv.DictReader(stream):
                if row["status"] == "OK":
                    references[key_for(row["benchmark"], row["graph"], row["source"])] = float(
                        row["gpu_median_ms"])
    resources = {}
    resources_file = folder.parent / "resources" / "kernel-resources.csv"
    if resources_file.exists():
        with resources_file.open() as stream:
            for row in csv.DictReader(stream):
                key_columns = ("app", "schedule", "prefetch", "target", "scope",
                               "storage", "variant", "threads", "items")
                resources[tuple(row[key] for key in key_columns)] = row
    resource_columns = ("registers_per_thread", "local_bytes_per_thread",
                        "static_shared_bytes", "sass_code_bytes", "symbol")
    columns = ["case", "stage", "variant", "gpu_median_ms", "gpu_mad_ms",
               "original_ms", "reference_ms", "speedup", "vs_original",
               "paired_off_ms", "vs_paired_off", "samples", "iterations", "v2_configuration",
               "first_run_ms", "gpu_mean_ms", "gpu_stddev_ms", "gpu_min_ms", "gpu_max_ms",
               "process_wall_s", "host_user_cpu_s", "host_system_cpu_s", "dynamic_shared_bytes", "fastest_observed_ms", "within_mad", *resource_columns]
    all_rows = []
    finalists = {}
    for key, rows in sorted(history.items()):
        # Use the independent finalist round for headline comparisons once present.
        finalists[key] = [row for row in rows if row["stage"] == "E"] or rows
        baseline = next((float(r["gpu_median_ms"]) for r in reversed(rows)
                         if r["requested"] == config("serial")), None)
        original = references.get(key)
        for row in rows:
            median = float(row["gpu_median_ms"])
            row["case"] = key
            row["reference_ms"] = baseline
            row["original_ms"] = original
            row["speedup"] = baseline / median if baseline else ""
            row["vs_original"] = original / median if original else ""
            cfg = row["requested"]
            compiled = resources.get(resource_key(row["benchmark"], cfg), {})
            row.update({field: compiled.get(field, "") for field in resource_columns})
            threads, items = shape_of(cfg)
            row_bytes = 4 * (threads * items + 1)
            slots = json.loads(row["v2_configuration"])["slots"]
            row["dynamic_shared_bytes"] = 0 if json.loads(row["v2_configuration"]).get(
                "advance") == "merge_path_v2_optimized" else (
                    row_bytes if cfg["schedule-storage"] == "reg" else
                    ((row_bytes + 15) // 16) * 16 +
                    threads * slots * (16 if row["benchmark"] == "bfs" else 20))
            if row["requested"]["prefetch"] != "off":
                pair = paired_off(row["requested"])
                off = next((float(r["gpu_median_ms"]) for r in reversed(rows)
                            if r["stage"] == row["stage"] and r["requested"] == pair), None)
                row["paired_off_ms"] = off
                row["vs_paired_off"] = off / median if off else ""
            all_rows.append(row)

    def write(name, rows):
        with (folder / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)

    write("summary.csv", all_rows)
    for name, include in [
        ("best_schedule_only", lambda c: c["prefetch"] == "off"),
        ("best_prefetch", lambda c: c["prefetch"] != "off"),
        ("best_overall", lambda c: True),
    ]:
        write(name + ".csv", [fastest_with_ties(eligible) for rows in finalists.values()
                             if (eligible := [r for r in rows if include(r["requested"])])])
    with (folder / "common-configuration.json").open("w") as stream:
        json.dump([{"normalized_geomean": score, "configuration": cfg}
                   for score, cfg in common_configs(finalists)], stream, indent=2)



def run_finalist_rounds(runner, out):
    """Interleave configs in two fresh randomized rounds and pool raw samples."""
    original = runner.suite
    out.mkdir()
    per_case = {}
    status = 0
    total_rounds = min(2, original.runs)
    for round_index in range(total_rounds):
        runs, extra = divmod(original.runs, total_rounds)
        runner.suite = replace(original, seed=original.seed + round_index,
                               runs=runs + (round_index < extra))
        runner.root = out / f"round-{round_index + 1}"
        runner.rows = []
        runner.root.mkdir()
        runner.write_dry_run()
        # Keep the dry-run manifest beside the actual command logs.
        runner.root = out / f"round-{round_index + 1}-measured"
        status |= runner.run()
        for (app, case), row in zip(runner.suite.cases(), runner.rows):
            key = app.name, case.graph, case.source, case.variant_name()
            data = per_case.setdefault(key, {"row": row.copy(), "samples": [],
                                             "iterations": [],
                                             "process_wall_s": 0.0,
                                             "host_user_cpu_s": 0.0,
                                             "host_system_cpu_s": 0.0})
            if row["status"] != "OK":
                data["row"].update(status="FAILED", notes=row["notes"])
                continue
            native = json.loads((runner.case_dir(app, case) / "native.json").read_text())
            measured = native["native_campaign"]["gpu_times_ms"]
            data["samples"].extend(measured)
            data["iterations"].extend(json.loads(row["iterations"]))
            for field in ("process_wall_s", "host_user_cpu_s", "host_system_cpu_s"):
                data[field] += float(row[field])

    output_rows = []
    for data in per_case.values():
        row, samples = data["row"], data["samples"]
        if samples:
            stats = runner.timing_stats(samples)
            middle = stats["gpu_median_ms"]
            row.update(stats, samples=len(samples), iterations=json.dumps(data["iterations"]),
                       gpu_mad_ms=statistics.median(abs(v - middle) for v in samples))
            for field in ("process_wall_s", "host_user_cpu_s", "host_system_cpu_s"):
                row[field] = data[field]
        output_rows.append(row)
    with (out / "native-summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=tuple("ABCDE"))
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--build-bin", type=Path, default=REPO / "build/sm86_debug/bin")
    parser.add_argument("--data-root", type=Path, default=Path("/data/Graph-Datasets/csr"))
    parser.add_argument("--budget", choices=("screen", "broad"), default="broad")
    parser.add_argument("--seed", type=int, default=20261214)
    parser.add_argument("--runs", type=int)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--validate", choices=("small", "large"))
    parser.add_argument("--validate-before-timing", action="store_true",
                        help="require a weighted multi-tile fixture pass for every candidate")
    args = parser.parse_args()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.report:
        report(args.output_dir)
        return 0
    if args.stage is None:
        parser.error("--stage is required unless --report is supplied")
    mode = "-validate-" + args.validate if args.validate else ""
    spec, manifest = make_suite(args)
    stem = args.stage + mode
    spec_path = args.output_dir / (stem + "-search-space.yaml")
    with spec_path.open("x") as stream:
        yaml.safe_dump(spec, stream, sort_keys=False)
    with (args.output_dir / (stem + "-candidates.json")).open("x") as stream:
        json.dump(manifest, stream, indent=2)
    suite = Suite.load(spec_path)
    device = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    plan = args.output_dir / (stem + "-plan")
    plan.mkdir()
    runner = NativeRunner(suite, plan, args.data_root, args.build_bin, CUDA_HOME, device)
    runner.preflight()
    runner.write_dry_run()
    if args.plan_only:
        return 0
    output_dir = args.output_dir / stem
    if args.validate or args.validate_before_timing:
        validation = [sys.executable, str(REPO / "profiling/validate_swpf.py"),
                      "--suite-config", str(spec_path), "--output-dir",
                      str(output_dir if args.validate else args.output_dir / (stem + "-gate")),
                      "--build-bin", str(args.build_bin)]
        if args.validate == "large":
            validation.append("--large")
        if not args.validate:
            validation.extend(["--fixture", "tile-crossing"])
        status = subprocess.run(validation, check=False).returncode
        if args.validate:
            return status
        if status:
            rejected_path = args.output_dir / (stem + "-gate") / "validation-summary.csv"
            if not rejected_path.is_file():
                return status
            with rejected_path.open() as stream:
                rejected = {(row["app"], row["variant"]) for row in csv.DictReader(stream)
                            if row["status"] != "OK"}
            if not rejected:
                return status
            (args.output_dir / (stem + "-validation-rejections.json")).write_text(
                json.dumps(sorted(rejected), indent=2))
            accepted = tuple(replace(app, cases=tuple(
                c for c in app.cases if (app.name, c.variant_name()) not in rejected
            )) for app in suite.applications)
            runner.suite = replace(suite, applications=accepted)
            if not runner.suite.cases():
                return status
    if args.stage == "E":
        return run_finalist_rounds(runner, output_dir)
    runner.root = output_dir
    return runner.run()


if __name__ == "__main__":
    raise SystemExit(main())
