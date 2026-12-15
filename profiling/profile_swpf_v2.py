#!/usr/bin/env python3
"""Profile validated V2 finalists and corrected serial on the selected A40."""

import argparse
import csv
import json
import os
from pathlib import Path
import re
import shlex
import subprocess

from run_native_suite import REPO


V2_KERNEL = re.compile(r"merge_path_v2_kernel|merge_path_v2_optimized(?:::|6)kernel")


def run_logged(command, folder, name, env=None):
    (folder / f"{name}.command").write_text(
        "CUDA_VISIBLE_DEVICES=" + os.environ.get("CUDA_VISIBLE_DEVICES", "")
        + (" GUNROCK_V2_REPORT_WORK=1" if env else "")
        + " " + shlex.join(command) + "\n")
    with (folder / f"{name}.log").open("w") as logfile:
        result = subprocess.run(command, stdout=logfile, stderr=subprocess.STDOUT,
                                env=env, check=False)
    return result.returncode


def options(cfg):
    return [f"--{key.replace('_', '-')}={value}" for key, value in cfg.items()
            if key not in {"advance", "slots", "implementation"}]


def read_trace(path):
    with path.open() as stream:
        result = list(csv.DictReader(stream))
    if not result:
        raise ValueError(f"empty CUDA trace: {path}")
    return result


def profile(args, app, graph, source, cfg, name):
    folder = args.output_dir / app / graph / name
    folder.mkdir(parents=True)
    command = [str(args.build_bin / app), "--market", str(args.data_root / f"{graph}.csr"),
               "--advance=merge_path_v2_optimized", *options(cfg)]
    if app != "pr":
        command.extend(("--src", source))
    if run_logged([str(item) for item in [*command, "--validate"]],
                  folder, "validation"):
        return dict(app=app, graph=graph, variant=name, status="validation failed")
    validation = (folder / "validation.log").read_text()
    if not re.search(r"Number of errors\s*:\s*0\b", validation):
        return dict(app=app, graph=graph, variant=name, status="CPU comparison failed")
    report = folder / "trace"
    trace_env = dict(os.environ, GUNROCK_V2_REPORT_WORK="1")
    if run_logged(["nsys", "profile", "--trace=cuda", "--sample=none",
                   "--cpuctxsw=none", "-o", str(report), *command], folder, "nsys", trace_env):
        return dict(app=app, graph=graph, variant=name, status="NSYS capture failed")
    if run_logged(["nsys", "stats", "--report", "cuda_gpu_trace:mangled,cuda_gpu_kern_sum",
                   "--format=csv", "--output", str(report), str(report) + ".nsys-rep"],
                  folder, "nsys-stats"):
        return dict(app=app, graph=graph, variant=name, status="NSYS export failed")
    trace = read_trace(folder / "trace_cuda_gpu_trace_mangled.csv")
    advance = [row for row in trace if V2_KERNEL.search(row.get("Name", ""))]
    if not advance:
        return dict(app=app, graph=graph, variant=name, status="no advance launches")
    work = [
        (i, int(rows), int(edges)) for i, (rows, edges) in enumerate(
            re.findall(r"V2 work rows=(\d+) edges=(\d+)", (folder / "nsys.log").read_text()), 1)
        if int(edges)
    ]
    if len(work) != len(advance):
        return dict(app=app, graph=graph, variant=name, status="trace/work count mismatch",
                    trace_launches=len(advance), reported_launches=len(work))
    for row, (iteration, frontier_rows, edges) in zip(advance, work):
        row.update(advance_iteration=iteration, frontier_rows=frontier_rows, edge_occurrences=edges)
    with (folder / "advance-launches.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(advance[0]))
        writer.writeheader()
        writer.writerows(advance)
    durations = [int(row["Duration (ns)"]) for row in advance]
    # PR spreads the full graph on every iteration. Match the second spread
    # when available to keep the phase and graph work constant across variants.
    ncu_status = "skipped"
    if args.ncu and app == "pr" and graph == args.ncu_graph:
        launch_skip = min(1, len(advance) - 1)
        metrics = [
            "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
            "smsp__warps_eligible.avg.per_cycle_active",
            "smsp__issue_active.avg.pct_of_peak_sustained_active",
            "sm__warps_active.avg.pct_of_peak_sustained_active",
            "smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct",
            "smsp__warp_issue_stalled_lg_throttle_per_warp_active.pct",
            "smsp__inst_executed.sum",
            "smsp__thread_inst_executed_per_inst_executed.ratio",
            "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum",
            "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
            "l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum",
            "l1tex__t_sectors_lookup_hit.sum",
            "l1tex__t_sectors.sum",
            "lts__t_sectors_op_read.sum",
            "lts__t_sectors_op_read_lookup_hit.sum",
            "lts__t_sectors_op_write.sum",
            "lts__t_sectors_op_write_lookup_hit.sum",
            "lts__t_sectors_op_atom.sum",
            "dram__bytes_read.sum", "dram__bytes_write.sum",
            "dram__throughput.avg.pct_of_peak_sustained_elapsed",
            "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
            "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum",
            "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum",
            "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum",
        ]
        query_file = args.output_dir / "ncu-metric-query.txt"
        if not query_file.is_file():
            metric_query = subprocess.check_output(
                ["ncu", "--query-metrics", "--chip", "ga102", "--query-metrics-mode", "all"],
                text=True)
            query_file.write_text(metric_query)
        else:
            metric_query = query_file.read_text()
        supported = {line.split()[0] for line in metric_query.splitlines() if line.split()}
        missing = [metric for metric in metrics if metric not in supported]
        (folder / "ncu-unavailable-metrics.txt").write_text("\n".join(missing))
        available = [metric for metric in metrics if metric in supported]
        if available:
            ncu_status = run_logged([
                "ncu", "--replay-mode", "application", "--clock-control", "none",
                "--cache-control", "none", "--kernel-name-base", "mangled",
                "--kernel-name", "regex:" + V2_KERNEL.pattern, "--launch-skip",
                str(launch_skip), "--launch-count", "1", "--metrics", ",".join(available),
                "--export", str(folder / "hotspot"), *command,
            ], folder, "ncu")
        else:
            ncu_status = "no matching metrics"
        (folder / "hotspot-provenance.json").write_text(json.dumps(
            {"trace_launch": advance[launch_skip],
             "work": "all CSR edges", "ncu_status": ncu_status}, indent=2))

    start = int(advance[0]["Start (ns)"])
    end = int(advance[-1]["Start (ns)"]) + durations[-1]
    phase_ns = {"advance": 0, "scan": 0, "filter": 0, "other": 0}
    for row in trace:
        if not row.get("GrdX") or not start <= int(row["Start (ns)"]) < end:
            continue
        kernel = row["Name"].lower()
        phase = ("advance" if V2_KERNEL.search(kernel) else
                 "scan" if "scan" in kernel else
                 "filter" if "bypass" in kernel or "select" in kernel else "other")
        phase_ns[phase] += int(row["Duration (ns)"])
    return dict(app=app, graph=graph, variant=name, status="OK",
                advance_launches=len(advance), advance_total_ms=sum(durations) / 1e6,
                edge_occurrences=sum(edges for _, _, edges in work),
                gpu_kernel_ms_by_phase={phase: ns / 1e6 for phase, ns in phase_ns.items()},
                trace_advance_window_ms=(end - start) / 1e6, ncu_status=ncu_status)


def validate_alternate_sources(args, best):
    metadata = json.loads(args.robustness_metadata.read_text())
    rows = []
    for (app, graph, _), cfg in sorted(best.items()):
        if app == "pr":
            continue
        for label in ("low", "high"):
            source = metadata[graph][f"{label}_degree_source"]
            folder = args.output_dir / "alternate-sources" / app / graph / str(source)
            folder.mkdir(parents=True)
            status = run_logged([
                str(args.build_bin / app), "--market", str(args.data_root / f"{graph}.csr"),
                "--src", str(source), "--advance=merge_path_v2_optimized", "--validate", *options(cfg),
            ], folder, "validation")
            log = (folder / "validation.log").read_text()
            passed = status == 0 and bool(re.search(r"Number of errors\s*:\s*0\b", log))
            rows.append(dict(app=app, graph=graph, source=source, degree=metadata[graph][f"{label}_degree"],
                             status="OK" if passed else "FAILED", config=cfg))
    (args.output_dir / "alternate-sources.json").write_text(json.dumps(rows, indent=2))
    return all(row["status"] == "OK" for row in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--build-bin", type=Path, default=REPO / "build/sm86_debug/bin")
    parser.add_argument("--data-root", type=Path, default=Path("/data/Graph-Datasets/csr"))
    parser.add_argument("--ncu", action="store_true")
    parser.add_argument("--robustness-metadata", type=Path,
                        help="validate winners at the recorded high and low outdegree sources")
    parser.add_argument("--ncu-graph", default="roadNet-CA")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True)
    args.build_bin = args.build_bin.resolve()
    configs = {}
    best = {}
    for file, label in (("best_overall.csv", "best"), ("best_prefetch.csv", "prefetch"),
                        ("best_schedule_only.csv", "schedule-only")):
        with (args.campaign / file).open() as stream:
            for row in csv.DictReader(stream):
                key = tuple(row["case"].split("/"))
                cfg = json.loads(row["v2_configuration"])
                if label == "best":
                    best[key] = cfg
                variants = configs.setdefault(key, {"serial": {"schedule": "serial"}})
                if (cfg.get("schedule"), cfg.get("prefetch"), cfg.get("threads_per_block"),
                        cfg.get("items_per_thread")) == ("serial", "off", 128, 5):
                    continue
                if cfg not in variants.values():
                    variants[label] = cfg
    rows = []
    for (app, graph, source), variants in sorted(configs.items()):
        for name, cfg in variants.items():
            row = profile(args, app, graph, source, cfg, name)
            rows.append(row)
            print(json.dumps(row), flush=True)
            (args.output_dir / "profile-summary.json").write_text(json.dumps(rows, indent=2))
    robust = not args.robustness_metadata or validate_alternate_sources(args, best)
    return int(not robust or any(row["status"] != "OK" for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
