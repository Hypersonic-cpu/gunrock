#!/usr/bin/env python3
"""Validate matched Merge Path V2 configurations before timing them on one A40."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import random
import re
from statistics import median
import subprocess


APPS = ("bfs", "sssp", "pr")
GRAPHS = ("roadNet-CA", "indochina-2004", "soc-orkut")
SOURCE = 13331
ERRORS = re.compile(r"Number of errors\s*:\s*(\d+)")


@dataclass(frozen=True)
class Case:
    app: str
    graph: str
    implementation: str
    candidate: int
    config: dict
    executable: Path

    @property
    def label(self):
        return f"{self.app}/{self.graph}/{self.implementation}-{self.candidate:02d}"

    def argv(self, datasets):
        advance = (self.config["advance"] if self.implementation == "specialized"
                   else "merge_path_v2")
        argv = [str(self.executable), f"--advance={advance}",
                "--market", str(datasets / f"{self.graph}.csr")]
        if self.app != "pr":
            argv += ["--src", str(SOURCE)]
        if self.implementation in {"runtime", "specialized"}:
            argv += [
                f"--{key.replace('_', '-')}={value}"
                for key, value in self.config.items()
                if key not in {"advance", "implementation", "slots"}
            ]
        return argv


def call(argv, log, timeout):
    log.parent.mkdir(parents=True, exist_ok=True)
    log.with_suffix(".argv.json").write_text(json.dumps(argv, indent=2) + "\n")
    with log.open("w") as stream:
        try:
            result = subprocess.run(argv, stdout=stream, stderr=subprocess.STDOUT,
                                    timeout=timeout, check=False)
            return result.returncode
        except subprocess.TimeoutExpired:
            stream.write(f"\nTimed out after {timeout} seconds\n")
            return 124


def validate(args, case):
    log = args.out / "validation" / case.label / "run.log"
    argv = case.argv(args.datasets) + ["--validate"]
    status = call(argv, log, args.timeout)
    matches = ERRORS.findall(log.read_text())
    valid = status == 0 and matches == ["0"]
    return valid, dict(case=case.label, status=status, errors=",".join(matches),
                       valid=valid, evidence=str(log))


def reference_results(args, metadata, cases):
    if args.validated_reference is None:
        return {}
    root = args.validated_reference.resolve()
    previous = json.loads((root / "manifest.json").read_text())
    if any(previous[key] != metadata[key] for key in ("gpu", "source", "inputs")):
        raise ValueError("Reference validations used different hardware, source, or inputs")
    with (root / "validation.csv").open() as stream:
        rows = {row["case"]: row for row in csv.DictReader(stream)}
    passed = {}
    for case in cases:
        if case.implementation not in {"original", "runtime"}:
            continue
        executable = str(case.executable)
        if previous["executables"].get(executable) != metadata["executables"][executable]:
            continue
        row = rows.get(case.label)
        if not row or row["status"] != "0" or row["errors"] != "0":
            continue
        evidence = Path(row.get("evidence") or root / "validation" / case.label / "run.log")
        command_log = evidence.with_suffix(".argv.json")
        if not evidence.is_file() or not command_log.is_file():
            continue
        argv = json.loads(command_log.read_text())
        if argv == case.argv(args.datasets) + ["--validate"] and ERRORS.findall(
                evidence.read_text()) == ["0"]:
            passed[case.label] = {**row, "evidence": str(evidence)}
    return passed


def checked_timing(args, case):
    folder = args.out / "timing" / case.label
    argv = case.argv(args.datasets) + [
        "--num_runs", str(args.samples + args.warmups), "--export_metrics",
        "--json_dir", str(folder), "--json_file", "native.json",
    ]
    status = call(argv, folder / "run.log", args.timeout)
    if status:
        raise RuntimeError(f"{case.label} timing exited {status}")
    native = json.loads((folder / "native.json").read_text())
    samples = native["process_times"]
    if len(samples) != args.samples + args.warmups:
        raise RuntimeError(f"{case.label} returned {len(samples)} samples")
    advance_config = native.get("advance_configuration", {})
    effective = advance_config.get("effective", {})
    expected = {**case.config, "advance": argv[1].split("=", 1)[1]}
    if case.implementation in {"runtime", "specialized"} and effective != expected:
        raise RuntimeError(f"{case.label} ran {effective}, expected {expected}")
    return dict(app=case.app, graph=case.graph, implementation=case.implementation,
                candidate=case.candidate, policy=case.config["schedule"],
                config=json.dumps({**expected, "implementation": case.implementation},
                                  sort_keys=True),
                median_ms=median(samples[args.warmups:]), samples_ms=json.dumps(samples),
                iterations=json.dumps(advance_config.get("iterations")))


def records(path, fields):
    stream = path.open("w", newline="")
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    return stream, writer


def append(stream, writer, row):
    writer.writerow(row)
    stream.flush()


def timing_order(cases, seed):
    rng = random.Random(seed)
    by_candidate = defaultdict(list)
    for case in sorted(cases, key=lambda c: c.label):
        by_candidate[case.app, case.graph, case.candidate].append(case)
    by_policy = defaultdict(list)
    for (app, graph, _), pair in by_candidate.items():
        by_policy[app, graph, pair[0].config["schedule"]].append(pair)
    for (_, _, policy), pairs in by_policy.items():
        rng.shuffle(pairs)
        if policy == "serial":
            pairs.sort(key=lambda pair: min(pair[0].candidate, 2))

    # Sample every workload and policy early. Place matched old/new timings
    # close together while randomizing policy and implementation order.
    while any(by_policy.values()):
        pairs = [bucket.pop(0) for bucket in by_policy.values() if bucket]
        rng.shuffle(pairs)
        for pair in pairs:
            rng.shuffle(pair)
            yield from pair


def best_results(out, measurements):
    medians = {
        (r["app"], r["graph"], r["implementation"], r["candidate"]): r["median_ms"]
        for r in measurements
    }
    best = {}
    for row in measurements:
        app, graph, impl, cand = (row[k] for k in
                                  ("app", "graph", "implementation", "candidate"))
        if impl not in {"runtime", "specialized"}:
            continue
        key = (app, graph, impl, row["policy"])
        if key not in best or row["median_ms"] < best[key]["median_ms"]:
            baseline = medians.get((app, graph, "restored", 0))
            runtime = medians.get((app, graph, "runtime", cand))
            serial = medians.get((app, graph, impl, 1))
            best[key] = dict(
                **row,
                speedup_vs_original=baseline / row["median_ms"] if baseline else "",
                speedup_vs_corrected_serial=serial / row["median_ms"] if serial else "",
                speedup_vs_matched_runtime=runtime / row["median_ms"] if runtime else "",
            )
    if best:
        ordered = [best[k] for k in sorted(best)]
        stream, writer = records(out / "best-by-policy.csv", ordered[0].keys())
        with stream:
            writer.writerows(ordered)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--original-pr", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--restored", type=Path, required=True)
    parser.add_argument("--datasets", type=Path, default=Path("/data/Graph-Datasets/csr"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--validation-workers", type=int, default=3)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=240)
    parser.add_argument("--seed", type=int, default=261215)
    parser.add_argument("--validated-reference", type=Path,
                        help="Reuse matching passes for the original/runtime reference binaries")
    parser.add_argument("--candidates", type=int, nargs="+",
                        help="One-based specialized list positions to measure")
    args = parser.parse_args()
    for key in ("original", "original_pr", "runtime", "restored", "datasets", "out"):
        setattr(args, key, getattr(args, key).resolve())
    args.out.mkdir(parents=True, exist_ok=False)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    gpu = subprocess.check_output([
        "nvidia-smi", "-i", visible,
        "--query-gpu=uuid,name,driver_version,pci.bus_id,memory.total",
        "--format=csv,noheader",
    ], text=True).strip() if visible.startswith("GPU-") else ""
    if not gpu or "NVIDIA A40" not in gpu or "\n" in gpu:
        parser.error("Pin a single A40 by UUID with profiling/run_on_idle_a40.sh")

    compiled = json.loads(subprocess.check_output(
        [str(args.restored / "pr"), "--list-v2-configurations"], text=True))
    roster = [{"advance": "merge_path_v2", "schedule": "serial"}, *compiled]
    candidates = [(i, c) for i, c in enumerate(roster[1:], 1)
                  if args.candidates is None or i in args.candidates]
    if args.candidates is not None and {i for i, _ in candidates} != set(args.candidates):
        parser.error("Specialized candidate index is outside the compiled roster")
    cases = []
    for graph in GRAPHS:
        for app in APPS:
            original = args.original_pr if app == "pr" else args.original / app
            cases += [Case(app, graph, "original", 0, roster[0], original),
                      Case(app, graph, "restored", 0, roster[0], args.restored / app)]
            for number, config in candidates:
                cases += [
                    Case(app, graph, "specialized", number, config, args.restored / app),
                    Case(app, graph, "runtime", number, config, args.runtime / app),
                ]

    def sha(path):
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
        return digest.hexdigest()

    metadata = dict(gpu=gpu, samples=args.samples, warmups=args.warmups,
                    seed=args.seed, source=SOURCE, roster=roster,
                    executables={str(p): sha(p) for p in sorted({c.executable for c in cases})},
                    inputs={str(p): sha(p) for p in
                            (args.datasets / f"{g}.csr" for g in GRAPHS)})
    (args.out / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")

    approved = []
    previous = reference_results(args, metadata, cases)
    log, writer = records(args.out / "validation.csv",
                          ("case", "status", "errors", "valid", "evidence"))
    with log, ThreadPoolExecutor(max_workers=args.validation_workers) as pool:
        pending = {}
        for case in cases:
            if case.label in previous:
                append(log, writer, previous[case.label])
                approved.append(case)
            else:
                pending[pool.submit(validate, args, case)] = case
        reused = len(approved)
        if reused:
            print(f"Reused {reused} matching original/runtime validation passes", flush=True)
        for count, future in enumerate(as_completed(pending), reused + 1):
            valid, row = future.result()
            append(log, writer, row)
            if valid:
                approved.append(pending[future])
            else:
                print(f"Validation failure: {row}", flush=True)
            if count % 30 == 0 or count == len(cases):
                print(f"Validation {count}/{len(cases)} ({len(approved)} passed)", flush=True)

    results = []
    failed_timing = []
    for count, case in enumerate(timing_order(approved, args.seed), 1):
        try:
            results.append(checked_timing(args, case))
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            failed_timing.append(case.label)
            print(f"Timing failure: {exc}", flush=True)
        if results and (count % 15 == 0 or count == len(approved)):
            stream, writer = records(args.out / "timing.csv", results[0].keys())
            with stream:
                writer.writerows(results)
            best_results(args.out, results)
            print(f"Timing {count}/{len(approved)}", flush=True)

    if len(approved) != len(cases) or failed_timing:
        raise SystemExit("One or more cases failed. Inspect validation.csv and command logs.")


if __name__ == "__main__":
    main()
