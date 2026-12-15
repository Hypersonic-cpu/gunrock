#!/usr/bin/env python3
"""CPU-reference checks for every software prefetch variant before native runs."""

import argparse
import csv
import json
import os
from pathlib import Path
import re
import subprocess

from run_native_suite import Suite


ERRORS = re.compile(r"Number of errors\s*:\s*(\d+)")


def fixtures(folder):
    """Exercise weighted paths, empty rows, duplicate edges and tile crossings."""
    folder.mkdir(parents=True, exist_ok=True)
    cases = {
        "empty": (6, []),
        "single": (6, [(1, 4, 3.75)]),
        "branching": (24, [(0, 1, 0.5), (0, 2, 0.25), (1, 3, 1.5),
                            (2, 3, 0.75), (3, 4, 1.25), (1, 4, 3.0),
                            (2, 3, 0.75), (3, 3, 1.0), (4, 5, 0.5),
                            (5, 6, 1.0), (8, 9, 2.0)]),
        "tile-crossing": (5000, [(0, v, 0.5 + (v % 7) * 0.25)
                                  for v in range(1, 3501)] +
                                 [(v, 4000, 0.5) for v in range(1, 3501)] +
                                 [(4000, 4001, 1.0), (4001, 4002, 1.0)]),
        "deep-chain": (1105, [(v, v + 1, 0.5) for v in range(1100)]),
    }
    paths = []
    for name, (vertices, edges) in cases.items():
        path = folder / (name + ".mtx")
        with path.open("w") as stream:
            stream.write("%%MatrixMarket matrix coordinate real general\n")
            stream.write(f"{vertices} {vertices} {len(edges)}\n")
            for src, dst, weight in edges:
                stream.write(f"{src + 1} {dst + 1} {weight}\n")
        paths.append((name, path, (1 if name == "single" else 0, vertices - 1)))
    return paths


def validate_schedule_models():
    """Check retirement, ring ownership and residual drain over small streams."""
    # A merge item can be a row end, including the last item in the lane.
    for length in range(6):
        for mask in range(1 << length):
            items = [i if mask & (1 << i) else None for i in range(length)]
            edges = [item for item in items if item is not None]
            for group in (4, 5):
                cursor = 0
                batches = []
                while cursor < length:
                    batch = []
                    while len(batch) < group and cursor < length:
                        item = items[cursor]
                        cursor += 1
                        if item is not None:
                            batch.append(item)
                    if batch:
                        batches.append(batch)
                assert [edge for batch in batches for edge in batch] == edges
                assert len(batches) == (len(edges) + group - 1) // group

    for count in range(33):
        expected = list(range(count))
        for distance in range(1, 9):
            gp = [edge for start in range(0, count, distance)
                  for edge in expected[start:start + distance]]
            assert gp == expected
            for stages in (2, 3):
                lead = (stages - 1) * distance
                capacity = min(count, lead + 1)
                ring = [None] * capacity
                consumed = []
                for step in range(count + lead):
                    if step < count:
                        slot = step % capacity
                        assert ring[slot] is None
                        ring[slot] = (step, stages == 2)
                    if stages == 3 and 0 <= step - distance < count:
                        edge = step - distance
                        slot = edge % capacity
                        assert ring[slot] == (edge, False)
                        ring[slot] = (edge, True)
                    if 0 <= step - lead < count:
                        edge = step - lead
                        slot = edge % capacity
                        assert ring[slot] == (edge, True)
                        consumed.append(edge)
                        ring[slot] = None
                assert consumed == expected and all(value is None for value in ring)

            live = [(edge, False) for edge in expected[:distance]]
            live.extend([None] * (distance - len(live)))
            next_edge = min(distance, count)
            consumed = []
            slot = 0
            while any(item is not None for item in live):
                if live[slot] is not None:
                    edge, loaded = live[slot]
                    if loaded:
                        consumed.append(edge)
                        live[slot] = (next_edge, False) if next_edge < count else None
                        next_edge += 1
                    else:
                        live[slot] = edge, True
                slot = (slot + 1) % distance
            assert consumed == expected

        for width in (8, 16, 32):
            for vectors in range(2, 8):
                for skew in (0, 7):
                    cursors = [iter([(lane, i) for i in range((count + lane * skew) % 33)])
                               for lane in range(width)]
                    residual = []
                    exhausted = False
                    admitted = []

                    def refill():
                        nonlocal residual, exhausted
                        while not exhausted:
                            wave = [edge for cursor in cursors
                                    if (edge := next(cursor, None)) is not None]
                            admitted.extend(wave)
                            residual += wave
                            if len(residual) >= width:
                                vector, residual = residual[:width], residual[width:]
                                return vector
                            if not wave:
                                exhausted = True
                                vector, residual = residual, []
                                return vector
                        return []

                    live = [(refill(), False) for _ in range(vectors)]
                    slot = 0
                    consumed = []
                    while any(vector for vector, _ in live):
                        vector, loaded = live[slot]
                        if vector:
                            if loaded:
                                consumed.extend(vector)
                                live[slot] = refill(), False
                            else:
                                live[slot] = vector, True
                        slot = (slot + 1) % vectors
                    expected_pairs = [(lane, i) for lane in range(width)
                                      for i in range((count + lane * skew) % 33)]
                    assert sorted(admitted) == sorted(consumed) == expected_pairs
                    assert not residual
    print("Host schedule models passed", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite-config", type=Path, required=True)
    parser.add_argument("--build-bin", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--large", action="store_true")
    parser.add_argument("--sources-from", type=Path,
                        help="use low/high outdegree IDs from a graph metadata JSON")
    parser.add_argument("--fixture", action="append",
                        help="restrict small validation to named fixtures")
    parser.add_argument("--device", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    validate_schedule_models()
    suite = Suite.load(args.suite_config)
    folder = args.output_dir.resolve()
    if folder.exists() and any(folder.iterdir()):
        parser.error(f"output directory is not empty: {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=args.device, OMP_NUM_THREADS=str(args.threads),
               OMP_DYNAMIC="FALSE")
    if args.large:
        metadata = json.loads(args.sources_from.read_text()) if args.sources_from else {}
        inputs = [(g.name, (suite.binary_root / g.matrix_file),
                   (metadata[g.name]["low_degree_source"], metadata[g.name]["high_degree_source"])
                   if g.name in metadata else (13331,))
                  for g in suite.graphs]
    else:
        inputs = fixtures(folder / "fixtures")
        if args.fixture:
            inputs = [item for item in inputs if item[0] in args.fixture]
            if not inputs:
                parser.error("no matching fixture")
    rows = []
    fields = ["app", "graph", "source", "swpf", "target", "distance",
              "variant", "returncode", "errors", "status", "log"]
    for app in suite.applications:
        has_source = any("{source}" in flag for flag in app.args)
        for graph, path, sources in inputs:
            variants = {case.variant_name(): case for case in app.cases
                        if not args.large or case.graph == graph}
            for source in sources if has_source else (None,):
                for variant, case in variants.items():
                    algorithm, target, distance = case.swpf, case.swpf_target, case.swpf_distance
                    output = folder / app.name / graph / f"src-{source}" / variant
                    output.mkdir(parents=True, exist_ok=True)
                    command = [str((args.build_bin / app.name).resolve()),
                               "--market", str(path), "--num_runs", "2", "--validate"]
                    if has_source:
                        command.extend(["--src", str(source)])
                    if app.load_balance_flag:
                        command.extend([app.load_balance_flag, app.load_balance_policy])
                    if case.v2_config:
                        command.extend(f"--{key}={value}" for key, value in case.v2_config)
                    elif suite.swpf_variants:
                        command.extend(["--swpf", algorithm, "--swpf-target", target,
                                        "--swpf-distance", str(distance)])
                    (output / "command.txt").write_text(" ".join(command) + "\n")
                    log = output / "run.log"
                    with log.open("w") as stream:
                        try:
                            result = subprocess.run(command, env=env, text=True,
                                                    stdout=stream, stderr=subprocess.STDOUT,
                                                    timeout=1800)
                            returncode = result.returncode
                        except subprocess.TimeoutExpired:
                            stream.write("\nValidation timed out after 1800 seconds\n")
                            returncode = 124
                    stdout = log.read_text()
                    matches = ERRORS.findall(stdout)
                    errors = int(matches[-1]) if matches else -1
                    ok = returncode == 0 and errors == 0
                    rows.append(dict(app=app.name, graph=graph, source=source,
                                     swpf=algorithm, target=target, distance=distance, variant=variant,
                                     returncode=returncode, errors=errors,
                                     status="OK" if ok else "FAILED", log=str(log)))
                    with (folder / "validation-summary.csv").open("w", newline="") as stream:
                        writer = csv.DictWriter(stream, fieldnames=fields)
                        writer.writeheader()
                        writer.writerows(rows)
                    print(f"[{len(rows)}] {app.name}/{graph}/src-{source}/{variant}: "
                          f"{rows[-1]['status']} errors={errors}", flush=True)
                    if not ok:
                        print(stdout[-4000:], flush=True)
    failures = sum(row["status"] != "OK" for row in rows)
    print(f"CPU validation: {len(rows) - failures} passed, {failures} failed", flush=True)
    return int(failures != 0)


if __name__ == "__main__":
    raise SystemExit(main())
