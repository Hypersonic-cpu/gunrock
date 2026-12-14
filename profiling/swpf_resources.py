#!/usr/bin/env python3
"""Inspect compiled prefetch kernels and CUDA theoretical occupancy (no profiler)."""

import argparse
import csv
import ctypes as ct
from pathlib import Path
import re
import subprocess


def checked(code):
    if code:
        raise RuntimeError(f"CUDA driver call failed with error {code}")


def driver():
    cuda = ct.CDLL("libcuda.so.1")
    signatures = {
        "cuInit": [ct.c_uint],
        "cuDeviceGet": [ct.POINTER(ct.c_int), ct.c_int],
        "cuDeviceGetAttribute": [ct.POINTER(ct.c_int), ct.c_int, ct.c_int],
        "cuDevicePrimaryCtxRetain": [ct.POINTER(ct.c_void_p), ct.c_int],
        "cuCtxSetCurrent": [ct.c_void_p],
        "cuModuleLoad": [ct.POINTER(ct.c_void_p), ct.c_char_p],
        "cuModuleUnload": [ct.c_void_p],
        "cuModuleGetFunction": [ct.POINTER(ct.c_void_p), ct.c_void_p, ct.c_char_p],
        "cuFuncGetAttribute": [ct.POINTER(ct.c_int), ct.c_int, ct.c_void_p],
        "cuOccupancyMaxActiveBlocksPerMultiprocessor": [
            ct.POINTER(ct.c_int), ct.c_void_p, ct.c_int, ct.c_size_t],
    }
    for name, signature in signatures.items():
        getattr(cuda, name).argtypes = signature
        getattr(cuda, name).restype = ct.c_int
    checked(cuda.cuInit(0))
    device = ct.c_int()
    checked(cuda.cuDeviceGet(ct.byref(device), 0))
    context = ct.c_void_p()
    checked(cuda.cuDevicePrimaryCtxRetain(ct.byref(context), device))
    checked(cuda.cuCtxSetCurrent(context))
    max_threads = ct.c_int()
    checked(cuda.cuDeviceGetAttribute(ct.byref(max_threads), 39, device))
    return cuda, max_threads.value


def audit_v2(args, folder, cuda, max_threads):
    rows = []
    for app in ("bfs", "sssp", "pr"):
        executable = (args.build_bin / app).resolve()
        here = folder / app
        here.mkdir()
        subprocess.run([args.cuobjdump, "--extract-elf", "all", str(executable)],
                       cwd=here, check=True, capture_output=True, text=True)
        cubin = next(here.glob("*.sm_86.cubin"))
        module = ct.c_void_p()
        checked(cuda.cuModuleLoad(ct.byref(module), str(cubin).encode()))

        def dump(mode, *options):
            return subprocess.check_output([args.cuobjdump, mode, *options,
                                            str(executable)], text=True)

        usage = dump("--dump-resource-usage")
        ptx = dump("--dump-ptx")
        (here / "resource-usage.txt").write_text(usage)
        entries = list(re.finditer(r"\.visible \.entry ([^\s(]+)", ptx))
        functions = {m[1]: ptx[m.start():entries[i + 1].start()
                     if i + 1 < len(entries) else len(ptx)]
                     for i, m in enumerate(entries) if "merge_path_v2_kernel" in m[1]}
        if not functions:
            raise RuntimeError(f"no V2 kernels in {executable}")
        with (here / "v2.ptx").open("w") as stream:
            stream.write("\n".join(functions.values()))
        sass = dump("--dump-sass", "--function", ",".join(functions))
        (here / "v2.sass").write_text(sass)
        sass_parts = re.split(r"Function\s*:\s*(\S+)", sass)
        sass_bodies = dict(zip(sass_parts[1::2], sass_parts[2::2]))

        for name, body in functions.items():
            demangled = subprocess.check_output(["c++filt", name], text=True).strip()
            enums = dict(re.findall(
                r"\(gunrock::operators::(swpf_\w+)_t\)(\d+)", demangled))
            policy = ("serial", "gp", "spp", "amac", "imv")[int(enums["swpf_algorithm"])]
            mechanism = ("legacy", "off", "hint", "async_copy")[int(enums["swpf_mechanism"])]
            target = ("l1", "l2")[int(enums["swpf_target"])]
            scope = ("csr", "state", "both")[int(enums["swpf_scope"])]
            storage = ("reg", "shared")[int(enums["swpf_storage"])]
            variant = int(re.search(r"swpf_storage_t\)\d+, (\d+),", demangled)[1])
            l1 = body.count("prefetch.global.L1")
            l2 = body.count("prefetch.global.L2")
            copies = body.count("cp.async.ca.shared.global")
            sass_body = sass_bodies[name]
            if mechanism == "off" and (l1 or l2 or "cp.async" in body or "LDGSTS" in sass_body):
                raise RuntimeError(f"off variant issues prefetch: {name}")
            if mechanism == "hint" and (not (l1 or l2) or (target == "l2" and l1)):
                raise RuntimeError(f"incorrect PTX hint lowering: {name}")
            if mechanism == "async_copy" and not (
                    copies and "cp.async.wait" in body and "LDGSTS" in sass_body):
                raise RuntimeError(f"missing hardware async pipeline: {name}")
            function = ct.c_void_p()
            checked(cuda.cuModuleGetFunction(ct.byref(function), module, name.encode()))
            resources = {}
            for field, attr in (("registers_per_thread", 4), ("static_shared_bytes", 1),
                                ("local_bytes_per_thread", 3)):
                value = ct.c_int()
                checked(cuda.cuFuncGetAttribute(ct.byref(value), attr, function))
                resources[field] = value.value
            offsets = [int(pc, 16) for pc in re.findall(r"/\*([a-f0-9]{4,})\*/", sass_body)]
            for threads in (64, 128, 256):
                for items in (5, 8, 11, 16, 32):
                    slots = args.slots if storage == "shared" else 0
                    row_bytes = (threads * items + 1) * 4
                    shared_bytes = row_bytes if not slots else (
                        ((row_bytes + 15) // 16) * 16 +
                        slots * threads * (16 if app == "bfs" else 20))
                    if shared_bytes + resources["static_shared_bytes"] > 48 * 1024:
                        continue
                    blocks = ct.c_int()
                    checked(cuda.cuOccupancyMaxActiveBlocksPerMultiprocessor(
                        ct.byref(blocks), function, threads, shared_bytes))
                    rows.append(dict(
                        app=app, schedule=policy, prefetch=mechanism, target=target,
                        scope=scope, storage=storage, variant=variant, threads=threads,
                        items=items, assumed_shared_slots=slots, **resources,
                        dynamic_shared_bytes=shared_bytes,
                        active_blocks_per_sm=blocks.value,
                        theoretical_occupancy=blocks.value * threads / max_threads,
                        ptx_l1=l1, ptx_l2=l2, ptx_async_copies=copies,
                        sass_code_bytes=max(offsets, default=-16) + 16, symbol=name))
        checked(cuda.cuModuleUnload(module))
    with (folder / "kernel-resources.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Verified {len(set(row['symbol'] for row in rows))} V2 kernel variants")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-bin", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cuobjdump", default="/usr/local/cuda/bin/cuobjdump")
    parser.add_argument("--v2", action="store_true", help="audit Merge Path V2")
    parser.add_argument("--slots", default=4, type=int, choices=range(1, 9),
                        help="assumed number of shared slots for occupancy estimates")
    args = parser.parse_args()
    folder = args.output_dir.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    cuda, max_threads = driver()
    if args.v2:
        return audit_v2(args, folder, cuda, max_threads)
    rows = []
    for app in ("bfs", "sssp", "bc"):
        executable = (args.build_bin / app).resolve()
        app_folder = folder / app
        app_folder.mkdir(exist_ok=True)
        subprocess.run([args.cuobjdump, "--extract-elf", "all", str(executable)],
                       cwd=app_folder, check=True, capture_output=True, text=True)
        cubin = next(app_folder.glob("*.sm_86.cubin"))
        module = ct.c_void_p()
        checked(cuda.cuModuleLoad(ct.byref(module), str(cubin).encode()))
        usage = subprocess.check_output([args.cuobjdump, "--dump-resource-usage",
                                         str(executable)], text=True)
        ptx = subprocess.check_output([args.cuobjdump, "--dump-ptx",
                                       str(executable)], text=True)
        (app_folder / "resource-usage.txt").write_text(usage)
        (app_folder / "kernels.ptx").write_text(ptx)
        entries = list(re.finditer(r"\.visible \.entry ([^\s(]+)", ptx))
        ptx_bodies = {match[1]: ptx[match.start():entries[i + 1].start()
                                  if i + 1 < len(entries) else len(ptx)]
                      for i, match in enumerate(entries)}
        functions = re.findall(r" Function (\S+):\n\s+([^\n]+)", usage)
        for name, resources in functions:
            if "merge_path_kernel" not in name:
                continue
            demangled = subprocess.check_output(["c++filt", name], text=True).strip()
            variant = re.search(r"swpf_algorithm_t\)(\d+), .*?swpf_target_t\)(\d+), (\d+),", demangled)
            if not variant:
                raise RuntimeError(f"Cannot identify kernel variant: {demangled}")
            algorithm, target, distance = map(int, variant.groups())
            phase = app
            if app == "bc":
                output_type = re.findall(r"advance_io_type_t\)(\d+)", demangled)[1]
                phase = "bc_backward" if output_type == "3" else "bc_forward"
            function = ct.c_void_p()
            checked(cuda.cuModuleGetFunction(ct.byref(function), module, name.encode()))
            attributes = {}
            for field, attr in (("registers_per_thread", 4), ("shared_bytes", 1),
                                ("local_bytes_per_thread", 3)):
                value = ct.c_int()
                checked(cuda.cuFuncGetAttribute(ct.byref(value), attr, function))
                attributes[field] = value.value
            blocks = ct.c_int()
            checked(cuda.cuOccupancyMaxActiveBlocksPerMultiprocessor(
                ct.byref(blocks), function, 256, 0))
            body = ptx_bodies[name]
            l1 = body.count("prefetch.global.L1")
            l2 = body.count("prefetch.global.L2")
            if algorithm == 0 and (l1 or l2):
                raise RuntimeError(f"none kernel contains prefetch: {name}")
            if algorithm != 0 and l2 == 0:
                raise RuntimeError(f"missing L2 atomic prefetch: {name}")
            if target == 1 and l1:
                raise RuntimeError(f"l2 variant contains L1 prefetch: {name}")
            rows.append(dict(app=app, phase=phase, swpf=("none", "gp", "spp")[algorithm],
                             target=("l1", "l2")[target], distance=distance,
                             **attributes, active_blocks_per_sm=blocks.value,
                             theoretical_occupancy=blocks.value * 256 / max_threads,
                             ptx_l1_instructions=l1, ptx_l2_instructions=l2,
                             resource_usage=resources, symbol=name))
        checked(cuda.cuModuleUnload(module))
    if len(rows) != 68:
        raise RuntimeError(f"Expected 68 kernel variants, found {len(rows)}")
    with (folder / "kernel-resources.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Verified {len(rows)} kernels: none contains no explicit prefetch; "
          "atomic targets use L2; occupancy is a CUDA resource estimate.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
