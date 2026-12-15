#!/usr/bin/env python3
"""Check original Merge Path V2 SASS and inventory the specialized kernels."""

import argparse
import csv
import hashlib
import json
import re
import subprocess
from pathlib import Path


APPS = ("bfs", "sssp", "pr")
BASELINE = "13merge_path_v220merge_path_v2_kernelILm5ELm128ELm640E"
RUNTIME = "13merge_path_v220merge_path_v2_kernelILNS"
SPECIALIZED = "23merge_path_v2_optimized6kernel"
FUNCTION = re.compile(r"^\s*Function\s+:\s+(\S+)\s*$", re.M)
INSTRUCTION = re.compile(
    r"^\s*/\*([0-9a-f]+)\*/\s+(.*?)\s*;\s+/\* 0x([0-9a-f]{16}) \*/\s*\n"
    r"\s*/\* 0x([0-9a-f]{16}) \*/", re.M
)
SPECS = re.compile(
    r"16v2_configurationILi(\d+)ELi(\d+)E"
    r"LNS\w*?_16swpf_algorithm_tE(\d+)E"
    r"LNS\w*?_16swpf_mechanism_tE(\d+)E"
    r"LNS\w*?_13swpf_target_tE(\d+)E"
    r"LNS\w*?_12swpf_scope_tE(\d+)E"
    r"LNS\w*?_14swpf_storage_tE(\d+)E"
    r"Li(\d+)ELi(\d+)E"
)
RUNTIME_SPEC = re.compile(
    r"merge_path_v2_kernelILNS\w*?_16swpf_algorithm_tE(\d+)E"
    r"LNS\w*?_16swpf_mechanism_tE(\d+)E"
    r"LNS\w*?_13swpf_target_tE(\d+)E"
    r"LNS\w*?_12swpf_scope_tE(\d+)E"
    r"LNS\w*?_14swpf_storage_tE(\d+)E"
    r"Li(\d+)E"
)


def inventory(cuobjdump, binary, marker, arch, output):
    def dump(*flags):
        return subprocess.check_output(
            [str(cuobjdump), "--gpu-architecture", arch, *flags, str(binary)],
            text=True,
        )

    resources = {
        name: {field: int(value) for field, value in re.findall(r"(\S+):(\d+)", fields)}
        for name, fields in re.findall(r"^ Function (\S+):\n\s+([^\n]+)", dump("--dump-resource-usage"), re.M)
        if marker in name
    }
    if not resources:
        raise RuntimeError(f"No {marker} kernels in {binary}")
    sass = dump("--dump-sass", "--function", ",".join(resources))
    output.with_suffix(".sass").write_text(sass)
    disassembly = FUNCTION.split(sass)
    decoded = {
        name: INSTRUCTION.findall(body)
        for name, body in zip(disassembly[1::2], disassembly[2::2])
    }
    if decoded.keys() != resources.keys() or not all(decoded.values()):
        raise RuntimeError(f"Incomplete SASS for {binary}")
    if any(int(pc, 16) != i * 16 for body in decoded.values()
           for i, (pc, _, _, _) in enumerate(body)):
        raise RuntimeError(f"Noncontiguous kernel PCs in {binary}")
    return resources, decoded


def resource_row(implementation, app, name, resource, instructions):
    config = {}
    tables = (
        ("serial", "gp", "spp", "amac", "imv"),
        ("legacy", "off", "hint", "async_copy"),
        ("l1", "l2"),
        ("csr", "state", "both"),
        ("reg", "shared"),
    )
    if implementation in {"specialized", "initial-specialized"}:
        threads, items, *enums, distance, variant = map(int, SPECS.search(name).groups())
    elif implementation == "runtime":
        *enums, variant = map(int, RUNTIME_SPEC.search(name).groups())
        threads = items = distance = "runtime"
    else:
        threads, items, distance, variant = 128, 5, "", ""
        enums = [0, 1, 1, 0, 0]
    config.update(zip(("policy", "prefetch", "target", "scope", "storage"),
                      (table[value] for table, value in zip(tables, enums))))
    config.update(threads=threads, items=items, distance=distance, variant=variant)
    opcodes = [op.split()[int(op.lstrip().startswith("@"))]
               for _, op, _, _ in instructions]
    return dict(
        implementation=implementation, app=app, **config, symbol=name,
        sass_instructions=len(instructions), sass_bytes=int(instructions[-1][0], 16) + 16,
        registers=resource["REG"], local_bytes=resource["LOCAL"],
        stack_bytes=resource["STACK"], static_shared_bytes=resource["SHARED"],
        prefetch_hints=sum(op.startswith("CCTL") and ".PF" in op for op in opcodes),
        async_loads=sum(op.startswith("LDGSTS") for op in opcodes),
        local_accesses=sum(op.startswith(("LDL", "STL")) for op in opcodes),
        warp_syncs=sum(op.startswith("WARPSYNC") for op in opcodes),
        branches=sum(op.startswith("BRA") for op in opcodes),
    )


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def paired_resources(rows, roster):
    def kernel_key(row):
        target, scope = (
            (row["target"], row["scope"]) if row["prefetch"] == "hint"
            else ("l2", "csr")
        )
        return (row["app"], row["policy"], row["prefetch"], target, scope,
                row["storage"], row["variant"])

    previous = {kernel_key(row): row for row in rows
                if row["implementation"] == "runtime"}
    initial = {(row["app"], row["symbol"]): row for row in rows
               if row["implementation"] == "initial-specialized"}
    matched = []
    fields = ("sass_bytes", "registers", "local_bytes", "stack_bytes",
              "local_accesses", "static_shared_bytes", "branches", "warp_syncs")
    for candidate, cfg in enumerate(roster):
        if cfg["advance"] != "merge_path_v2_optimized":
            continue
        policy, prefetch = cfg["schedule"], cfg["prefetch"]
        storage = cfg["schedule_storage"]
        target, scope = cfg.get("prefetch_target", "l2"), cfg.get("prefetch_scope", "csr")
        threads, items = cfg["threads_per_block"], cfg["items_per_thread"]
        distance = next((cfg[k] for k in ("group_size", "pipeline_distance", "inflight")
                         if k in cfg), None)
        runtime_variant = cfg.get("spp_stages", int(cfg.get("gp_order") == "interleaved"))
        variant = cfg.get("vector_width", runtime_variant)
        for app in APPS:
            key = (app, policy, prefetch, target, scope, storage)
            prev = previous.get((*key, runtime_variant))
            candidates = [r for r in rows if r["implementation"] == "specialized"
                          and kernel_key(r) == (*key, variant)
                          and (r["threads"], r["items"]) == (threads, items)
                          and (distance is None or r["distance"] == distance)]
            if len(candidates) != 1:
                raise RuntimeError(f"Expected one compiled {app} kernel for {cfg}")
            current = candidates[0]
            before_branches = initial.get((app, current["symbol"]))
            diff = dict(candidate=candidate, app=app,
                        config=json.dumps(cfg, sort_keys=True))
            for label, resource in (("runtime", prev), ("initial", before_branches),
                                    ("specialized", current)):
                for field in fields:
                    diff[f"{label}_{field}"] = resource[field] if resource else ""
            # The previous runtime kernel's row ends and slots were dynamic.
            # All three examples use 32-bit CSR indices and state fields.
            row_bytes = 4 * (threads * items + 1)
            dynamic = (((row_bytes + 15) // 16) * 16 +
                       threads * cfg["slots"] * (16 if app == "bfs" else 20)
                       if storage == "shared" else row_bytes)
            diff["runtime_dynamic_shared_bytes"] = dynamic if prev else ""
            diff["runtime_total_shared_bytes"] = prev["static_shared_bytes"] + dynamic if prev else ""
            diff["specialized_dynamic_shared_bytes"] = 0
            diff["specialized_total_shared_bytes"] = current["static_shared_bytes"]
            matched.append(diff)
    return matched


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True, help="Original build bin directory")
    parser.add_argument("--original-pr", type=Path, required=True, help="Original PR V2 bridge binary")
    parser.add_argument("--runtime", type=Path, help="Previous runtime build bin directory")
    parser.add_argument("--initial-specialized", type=Path,
                        help="Specialized binaries before simplifying device branches")
    parser.add_argument("--restored", type=Path, required=True, help="Restored/specialized build bin directory")
    parser.add_argument("--arch", default="sm_86")
    parser.add_argument("--cuobjdump", type=Path, default=Path("/usr/local/cuda-12.8/bin/cuobjdump"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    resources = []
    comparisons = []
    for app in APPS:
        original = args.original_pr if app == "pr" else args.original / app
        datasets = {}
        variants = [
            ("original", original, BASELINE),
            ("restored", args.restored / app, BASELINE),
            ("specialized", args.restored / app, SPECIALIZED),
        ]
        if args.runtime:
            variants.append(("runtime", args.runtime / app, RUNTIME))
        if args.initial_specialized:
            variants.append(("initial-specialized", args.initial_specialized / app,
                             SPECIALIZED))
        for implementation, binary, marker in variants:
            info, code = inventory(args.cuobjdump, binary, marker, args.arch,
                                   args.out / f"{app}-{implementation}")
            datasets[implementation] = (info, code)
            resources.extend(resource_row(implementation, app, name, info[name], body)
                             for name, body in code.items())

        original_info, original_code = datasets["original"]
        restored_info, restored_code = datasets["restored"]
        if len(original_code) != 1 or len(restored_code) != 1:
            raise RuntimeError(f"Expected one original and one restored {app} kernel")
        name, code = next(iter(original_code.items()))
        restored_name, restored_body = next(iter(restored_code.items()))
        encoding = b"".join(int(word, 16).to_bytes(8, "little")
                            for _, _, low, high in code for word in (low, high))
        comparisons.append(dict(
            app=app, same_symbol=name == restored_name,
            same_sass_and_pcs=code == restored_body,
            same_resources=original_info[name] == restored_info[restored_name],
            registers=original_info[name]["REG"],
            static_shared_bytes=original_info[name]["SHARED"],
            sass_instructions=len(code), first_pc=code[0][0], last_pc=code[-1][0],
            encoding_sha256=hashlib.sha256(encoding).hexdigest(),
        ))

    write_csv(args.out / "resources.csv", resources)
    write_csv(args.out / "baseline-sass.csv", comparisons)
    if args.arch == "sm_86":
        roster = [{"advance": "merge_path_v2"}, *json.loads(subprocess.check_output(
            [str((args.restored / "pr").resolve()), "--list-v2-configurations"],
            text=True))]
        write_csv(args.out / "resource-pairs.csv", paired_resources(resources, roster))
    if not all(row["same_symbol"] and row["same_sass_and_pcs"] and row["same_resources"]
               for row in comparisons):
        raise SystemExit("Baseline comparison failed. Inspect baseline-sass.csv.")
    if any(row["implementation"] == "specialized" and row["prefetch"] == "off" and
           (row["prefetch_hints"] or row["async_loads"]) for row in resources):
        raise SystemExit("Explicit prefetch instructions found in a prefetch-off kernel.")


if __name__ == "__main__":
    main()
