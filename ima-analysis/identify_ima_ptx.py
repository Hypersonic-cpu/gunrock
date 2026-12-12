#!/usr/bin/env python3
"""PTX-namespace IMA identification for FlashGPU-Sim's PTX frontend.

The SASS-level identify_ima.py produces cubin coordinates, but production
BFS runs on FlashGPU-Sim's PTX execution frontend whose producer PCs are
PTX assembly coordinates (docs/ima-apps/bfs-extract-ima-pc.md §4: a SASS
table must never be applied to PTX).  This tool bridges that gap using the
simulator's own namespace dump: run once with -gpgpu_ima_dump_kernel_pcs 1
and feed the IMA_PC lines to this script.  Every emitted row is therefore
guaranteed to be in the coordinate system the simulator itself verifies
(function symbol, instruction-memory slot index, base opcode).

Analysis mirrors identify_ima.py: per-function reaching definitions over
the CFG (predicated writes and cross-block joins keep old definitions as
*possible*), backward slicing of memory-op effective addresses, SCC-based
loop-carried separation, and the same membership policy: definite
data-load chains are IMA, ld.param-only chains are NON_IMA (parameter/ABI
setup, listed separately), anything unresolved stays UNKNOWN.

Usage:
  python3 identify_ima_ptx.py --dump <simulation stdout.log> \
      --kernel <mangled symbol> [--kernel ...] \
      --table-out ima_pc_table_ptx.csv --report-out ima_manifest_ptx.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone

DUMP_HEADER_RE = re.compile(r"^IMA kernel pc namespace dump for '(\S+)'")
DUMP_LINE_RE = re.compile(r"^IMA_PC (\S+) (0x[0-9a-f]+) (\S+) (.*)$")

# Base opcode vocabularies (PTX base tokens as printed by get_opcode_cstr).
MEM_BASES = {"ld", "st", "atom", "red", "du", "prd"}
LOAD_BASES = {"ld", "du"}
ATOMIC_BASES = {"atom", "red"}
KNOWN_ALU_BASES = {
    # Pure value-dataflow operations: destination is their first operand and
    # every remaining register operand is a source.  Anything not listed
    # (tensor ops, textures, exotic formats) is treated as unmodelled
    # dataflow and keeps the slice UNKNOWN (docs §3.3: never kill silently).
    "add", "sub", "mul", "mad", "fma", "div", "rem", "abs", "neg", "min",
    "max", "shf", "shl", "shr", "and", "or", "xor", "not", "cnot", "lop3",
    "mov", "selp", "slct", "setp", "set", "cvt", "cvta", "testp",
    "copysign", "rcp", "sqrt", "rsqrt", "lg2", "ex2", "sin", "cos", "sad",
    "popc", "clz", "bfind", "brev", "vadd", "vmnmx", "prmt",
}
# Deduplicate while keeping the set literal readable.
KNOWN_ALU_BASES = {k.strip() for k in KNOWN_ALU_BASES}

REG_RE = re.compile(r"%(p|r|rd|f|d|ur|urd)(\d+)")
ADDR_RE = re.compile(r"\[([^\[\]]+)\]")


def base_opcode(opcode: str) -> str:
    return opcode.split(".")[0]


def space_of(opcode: str, src: str) -> str:
    # The dump's opcode column is only the base token ("ld"); the real
    # modifier (ld.global / ld.param / ...) lives at the head of the
    # source text, after any @%p predicate.
    body = re.sub(r"^@!?%p\d+\s+", "", src.strip())
    tok = body.split()[0] if body.split() else opcode
    if ".param" in tok or "_param_" in tok:
        return "param"
    if ".shared" in tok:
        return "shared"
    if ".local" in tok:
        return "local"
    if ".const" in tok:
        return "const"
    if ".global" in tok or "cvta.to.global" in src:
        return "global"
    return "global" if opcode.startswith(("ld", "st", "atom", "red")) else "reg"


class PInst:
    __slots__ = ("pc", "opcode", "base", "pred", "operands", "src", "space", "target")

    def __init__(self, pc, opcode, pred, src):
        self.pc = pc
        self.target = None
        self.opcode = opcode          # full token, e.g. ld.global.u32
        self.base = base_opcode(opcode)
        self.pred = pred
        self.src = src                # full source text for evidence
        # operands = the full operand text (dst first); dst_regs extracts
        # the destination, src_regs strips it.
        self.operands = src.strip()
        self.space = space_of(opcode, src)

    def regs(self, text):
        return {(m.group(1), int(m.group(2)))
                for m in REG_RE.finditer(text)}


def parse_dump(text):
    """{function: {pc: PInst}} from IMA_PC dump lines."""
    functions = {}
    current = None
    seen = set()
    for raw in text.splitlines():
        if raw.startswith("IMA_EDGE "):
            _, fn, source, target = raw.split()
            inst = functions[fn][int(source, 16)]
            resolved = int(target, 16)
            if inst.target is not None and inst.target != resolved:
                raise ValueError(f"conflicting branch target in {fn} at {source}")
            inst.target = resolved
            continue
        hm = DUMP_HEADER_RE.match(raw.strip())
        if hm:
            current = hm.group(1)
            functions.setdefault(current, {})
            continue
        lm = DUMP_LINE_RE.match(raw.strip())
        if not lm or current is None:
            continue
        fn, pc_s, opcode, src = lm.groups()
        if fn != current:
            continue
        pc = int(pc_s, 16)
        key = (fn, pc)
        if key in seen:
            continue  # function assembled twice (sm_90 + sm_90a images)
        seen.add(key)
        pred = None
        # The dump annotates the source with the projected SASS PC and the
        # sass_ptxline reference before the actual PTX text; strip them
        # first so predicate and opcode parsing see the PTX text.
        body = re.sub(r"^PC=0x[0-9a-fA-F]+\s+(?:\([^)]*\)\s*)?", "",
                      src.strip())
        pm = re.match(r"^@!?(%p\d+)\s+(.*)$", body)
        if pm:
            pred, body = pm.group(1), pm.group(2)
        pt = body.split()[0] if body.split() else opcode
        inst = PInst(pc, pt, pred, body)
        functions[fn][pc] = inst
    return functions


def parse_images(text):
    """Read all assembled images without conflating same-named functions."""
    images = {}
    records = []
    for line in text.splitlines():
        if DUMP_HEADER_RE.match(line.strip()):
            if records:
                add_image(images, records)
            records = [line]
        elif line.startswith(("IMA_PC ", "IMA_EDGE ", "IMA_IMAGE ")) and records:
            records.append(line)
        elif records:
            add_image(images, records)
            records = []
    if records:
        add_image(images, records)
    return images


def add_image(images, records):
    first = next((line for line in records if line.startswith("IMA_IMAGE ")), None)
    if first is None:
        raise ValueError("PTX dump has no assembled image identity")
    _, symbol, arch, image_id = first.split()
    if not re.fullmatch(r"[a-f0-9]{64}", image_id):
        raise ValueError(f"invalid image digest for {symbol}")
    key = (symbol, arch, image_id)
    if key not in images:
        images[key] = parse_dump("\n".join(records))[symbol]


def addr_regs(inst: PInst):
    """Effective-address registers of a memory instruction."""
    regs = set()
    ambiguous = not ADDR_RE.search(inst.operands)
    for g in ADDR_RE.findall(inst.operands):
        if "%" not in g:
            continue  # named symbol address (parameter): no dataflow
        regs |= {r for r in inst.regs(g) if r[0] in ("rd", "r", "ur")}
    return regs, ambiguous


def dst_regs(inst: PInst):
    """Registers a known instruction defines (first operand after the
    full PTX opcode token)."""
    body = _after_opcode(inst.operands)
    m = re.match(r"^(\{[^}]*\}|%[a-z]+\d+)", body)
    if not m:
        return set()
    text = m.group(1)
    regs = inst.regs(text)
    return {r for r in regs if r[0] in ("r", "rd", "f", "d", "p")}


def src_regs(inst: PInst):
    """Registers a known instruction reads (dst stripped)."""
    body = _after_opcode(inst.operands)
    m = re.match(r"^(\{[^}]*\}|%[a-z]+\d+)", body)
    if m:
        body = body[m.end():]
    return {r for r in inst.regs(body)
            if r[0] in ("r", "rd", "f", "d", "ur")}


def _after_opcode(operands: str) -> str:
    i = operands.find(" ")
    return operands[i + 1:] if i >= 0 else ""


def reaching_definitions(insts):
    """Solve register definitions on reachable PTX basic blocks."""
    pcs = sorted(insts)
    leaders = {pcs[0]}
    unresolved = False
    stops = {"exit", "ret", "trap"}
    unsupported = {"brx", "call", "callp", "break", "breakaddr", "jmp"}
    for i, pc in enumerate(pcs):
        inst = insts[pc]
        if inst.base == "bra":
            # The simulator resolves labels after instruction reordering.
            if inst.target in insts:
                leaders.add(inst.target)
            elif inst.target is None or inst.target <= pcs[-1]:
                unresolved = True
        if inst.base in unsupported:
            unresolved = True
        if inst.base in stops | unsupported | {"bra"} and i + 1 < len(pcs):
            leaders.add(pcs[i + 1])

    blocks = {}
    for pc in pcs:
        if pc in leaders:
            leader = pc
            blocks[leader] = []
        blocks[leader].append(pc)
    order = list(blocks)
    successors = {}
    for i, (leader, body) in enumerate(blocks.items()):
        last = insts[body[-1]]
        next_blocks = set()
        if last.base == "bra" and last.target in blocks:
            next_blocks.add(last.target)
        if i + 1 < len(order) and (
            last.pred or last.base not in stops | {"bra"}
        ):
            next_blocks.add(order[i + 1])
        successors[leader] = next_blocks

    no_defs = stops | unsupported | {"bra", "bar", "membar", "fence", "barrier"}
    writes = {}
    for pc, inst in insts.items():
        registers = set() if inst.base in no_defs else dst_regs(inst)
        known = inst.base in KNOWN_ALU_BASES or inst.base in MEM_BASES
        kind = ("possible" if inst.pred else "value") if known else "unknown"
        writes[pc] = registers, kind

    # Include an undefined definition on the entry path for each referenced
    # register. A join with a path lacking a definition remains ambiguous.
    entry = {
        reg: frozenset({(None, "undefined")})
        for inst in insts.values() for reg in inst.regs(inst.operands)
    }

    def transfer(state, pc):
        registers, kind = writes[pc]
        value = frozenset({(pc, kind)})
        for reg in registers:
            state[reg] = state[reg] | value if insts[pc].pred else value

    incoming = {pcs[0]: entry}
    pending = {pcs[0]}
    while pending:
        leader = min(pending)
        pending.remove(leader)
        state = incoming[leader].copy()
        for pc in blocks[leader]:
            transfer(state, pc)
        for successor in successors[leader]:
            previous = incoming.get(successor)
            merged = state.copy() if previous is None else {
                reg: previous[reg] | definitions
                for reg, definitions in state.items()
            }
            if merged != previous:
                incoming[successor] = merged
                pending.add(successor)

    result = {}
    for leader, initial in incoming.items():
        state = initial.copy()
        for pc in blocks[leader]:
            result[pc] = state.copy()
            transfer(state, pc)
    return result, unresolved


def analyze(fn, insts):
    """Trace effective addresses through CFG-aware reaching definitions."""
    pcs = sorted(insts)
    rd, unresolved_cfg = reaching_definitions(insts) if insts else ({}, False)

    edges = []        # (def_pc, use_pc, kind, to_mem)
    unresolved = []
    mem_results = {}
    for pc in pcs:
        inst = insts[pc]
        if inst.base not in MEM_BASES:
            continue
        aregs, ambiguous = addr_regs(inst)
        unreachable = pc not in rd
        res = {
            "pc": pc,
            "opcode": inst.opcode,
            "is_load": inst.base in LOAD_BASES,
            "atomic_return": inst.base == "atom",
            "space": inst.space,
            "producers": set(),
            "unknown": unresolved_cfg or unreachable,
            "definite": not (ambiguous or unresolved_cfg or unreachable),
            "addr_regs": sorted(f"%{k}{n}" for k, n in aregs),
        }
        if ambiguous:
            res["definite"] = False
            unresolved.append((pc, "no address operand parsed"))
        if unresolved_cfg or unreachable:
            unresolved.append((pc, "unsupported control flow" if unresolved_cfg
                               else "unreachable instruction"))
            mem_results[pc] = res
            continue
        visited = set()
        for reg in aregs:
            stack = [(reg, pc, True)]
            while stack:
                r, use_pc, definite = stack.pop()
                if (r, use_pc, definite) in visited:
                    continue
                visited.add((r, use_pc, definite))
                definitions = rd.get(use_pc, {}).get(r, ())
                for def_pc, kind in definitions:
                    if def_pc is None:
                        continue
                    di = insts.get(def_pc)
                    if di is None:
                        continue
                    still = definite and len(definitions) == 1 and kind == "value"
                    if kind == "unknown":
                        res["unknown"] = True
                        res["definite"] = False
                        unresolved.append(
                            (pc, f"address depends on unmodelled opcode "
                                 f"{di.opcode} at 0x{def_pc:x}"))
                        continue
                    if di.base in MEM_BASES:
                        # A supplying load/atomic: the IMA producer.
                        edges.append((def_pc, use_pc, still, use_pc == pc))
                        res["producers"].add(def_pc)
                        if not still:
                            res["definite"] = False
                        continue
                    if di.base not in KNOWN_ALU_BASES:
                        res["unknown"] = True
                        res["definite"] = False
                        unresolved.append(
                            (pc, f"unmodelled producer {di.opcode} "
                                 f"at 0x{def_pc:x}"))
                        continue
                    edges.append((def_pc, use_pc, still, use_pc == pc))
                    if not still:
                        res["definite"] = False
                    for sr in src_regs(di):
                        stack.append((sr, def_pc, still))
        mem_results[pc] = res

    # value graph for the transitive classification
    chain_fwd = defaultdict(set)
    chain_rev = defaultdict(set)
    edge_kind = {}
    for a, b, kind, _to_mem in edges:
        chain_fwd[a].add(b)
        chain_rev[b].add(a)
        if edge_kind.get((a, b)) != "value":
            edge_kind[(a, b)] = "value" if kind else "possible"
    return mem_results, chain_fwd, chain_rev, edge_kind, unresolved


def classify(fn, insts, mem_results, chain_fwd=None, chain_rev=None,
             edge_kind=None):
    """Table rows with transitive load tracing (docs §3.2 policy)."""
    chain_fwd = chain_fwd if chain_fwd is not None else defaultdict(set)
    chain_rev = chain_rev if chain_rev is not None else defaultdict(set)
    edge_kind = edge_kind if edge_kind is not None else {}
    loads = {pc for pc, r in mem_results.items()
             if r["is_load"] or r["atomic_return"]}
    param_loads = {pc for pc in loads if mem_results[pc]["space"] == "param"}
    data_loads = loads - param_loads

    # Walk chains through non-memory ALU nodes transitively.
    def derived(pc):
        def_data = def_param = possible = False
        seen = set()
        stack = [(pc, True)]
        while stack:
            node, all_value = stack.pop()
            for a in chain_rev.get(node, ()):
                still = all_value and edge_kind.get((a, node)) == "value"
                if a in loads:
                    if still:
                        if a in data_loads:
                            def_data = True
                        else:
                            def_param = True
                    else:
                        possible = True
                    continue
                if (a, still) in seen:
                    continue
                seen.add((a, still))
                stack.append((a, still))
        return def_data, def_param, possible

    def feeds_address(load_pc):
        def_data = def_param = possible = False
        seen = set()
        stack = [(load_pc, True)]
        while stack:
            node, all_value = stack.pop()
            for b in chain_fwd.get(node, ()):
                still = all_value and edge_kind.get((node, b)) == "value"
                if b in mem_results:
                    if still:
                        if mem_results[b]["space"] != "param":
                            def_data = True
                        else:
                            def_param = True
                    else:
                        possible = True
                    continue
                if (b, still) in seen:
                    continue
                seen.add((b, still))
                stack.append((b, still))
        return def_data, def_param, possible

    rows = []
    param_pcs = []
    for pc, res in sorted(mem_results.items()):
        t_data, t_param, t_poss = derived(pc)
        is_param_read = res["space"] == "param"
        if res["unknown"] and not (t_data and not is_param_read):
            cls, role = "UNKNOWN", "unknown"
        elif is_param_read:
            cls = "UNKNOWN" if not res["definite"] else "NON_IMA"
            role = "none"
        elif res["is_load"] or res["atomic_return"]:
            r_data, r_param, r_poss = feeds_address(pc)
            if (r_data and not r_param) or t_data:
                cls, role = "IMA", ("root_and_target" if r_data and t_data
                                    else "root" if r_data else "target")
            elif r_poss or t_poss:
                cls, role = "UNKNOWN", "none"
            elif r_param or t_param or res["definite"]:
                cls, role = "NON_IMA", "none"
                if (t_param or r_param) and not t_data:
                    param_pcs.append(f"0x{pc:x}")
            else:
                cls, role = "UNKNOWN", "none"
        else:
            # indirect store / no-return atomic endpoint
            cls = "IMA" if t_data else (
                "UNKNOWN" if (t_poss or not res["definite"]) else "NON_IMA")
            role = "target" if t_data else "none"
        access = ("atomic_return" if res["atomic_return"]
                  else "load" if res["is_load"] else "other")
        rows.append({
            "function_symbol": fn,
            "pc": f"0x{pc:x}",
            "opcode": res["opcode"],
            "memory_space": res["space"],
            "access_kind": access,
            "ima_class": cls,
            "ima_role": role,
        })
    return rows, param_pcs


def write_evidence(stream, symbol, arch, image_id, insts,
                   forward, edge_kinds, unresolved, rows):
    """Write one reproducible graph record per verified image."""
    from identify_ima import tarjan_scc

    cyclic = {}
    for i, component in enumerate(tarjan_scc(forward)):
        if len(component) > 1 or any(pc in forward[pc] for pc in component):
            cyclic.update({pc: i for pc in component})
    edges = []
    cycles = []
    for (source, target), kind in sorted(edge_kinds.items()):
        edge = {"from": hex(source), "to": hex(target), "certainty": kind}
        if source in cyclic and cyclic[source] == cyclic.get(target):
            cycles.append(edge)
        else:
            edges.append(edge)
    nodes = {pc for edge in edge_kinds for pc in edge}
    nodes.update(int(row["pc"], 16) for row in rows)
    print(json.dumps({
        "function_symbol": symbol, "arch": arch, "image_id": image_id,
        "nodes": {hex(pc): insts[pc].src for pc in sorted(nodes)},
        "edges": edges, "cycle_edges": cycles,
        "unresolved": [{"pc": hex(pc), "reason": reason}
                       for pc, reason in unresolved],
        "memberships": [{key: row[key] for key in (
            "pc", "memory_space", "access_kind", "ima_class", "ima_role")}
            for row in rows],
    }), file=stream)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dump", required=True)
    ap.add_argument("--kernel", action="append", required=True)
    ap.add_argument("--table-out", required=True)
    ap.add_argument("--report-out", required=True)
    ap.add_argument("--evidence-out", help="JSON Lines with dependencies and unresolved edges")
    ap.add_argument("--binary", help="executable used to produce the dump")
    args = ap.parse_args()

    with open(args.dump, errors="replace") as fh:
        text = fh.read()
    images = parse_images(text)
    symbols = {symbol for symbol, _, _ in images}

    missing = [k for k in args.kernel if k not in symbols]
    if missing:
        print("kernels absent from dump: %s" % missing, file=sys.stderr)
        print("available: %s" % sorted(symbols)[:5], file=sys.stderr)
        return 2

    all_rows = []
    coverage = {}
    evidence = open(args.evidence_out, "w") if args.evidence_out else None
    for (k, arch, image_id), insts in images.items():
        if k not in args.kernel:
            continue
        mem, chain_fwd, chain_rev, edge_kind, unresolved = analyze(k, insts)
        rows, param_pcs = classify(k, insts, mem, chain_fwd, chain_rev,
                                   edge_kind)
        for r in rows:
            r["image_id"] = image_id
            r["arch"] = arch
            r["dag_ids"] = ""
        if evidence:
            write_evidence(evidence, k, arch, image_id, insts, chain_fwd,
                           edge_kind, unresolved, rows)
        all_rows.extend(rows)
        counts = defaultdict(int)
        for r in rows:
            counts[r["ima_class"]] += 1
        coverage[f"{k}/{arch}/{image_id}"] = {
            "rows": len(rows),
            "ima": counts["IMA"],
            "non_ima": counts["NON_IMA"],
            "unknown": counts["UNKNOWN"],
            "param_abi_only_chain_pcs": param_pcs,
            "unresolved": len(unresolved),
        }

    if evidence:
        evidence.close()

    with open(args.table_out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=[
            "image_id", "arch", "function_symbol", "pc", "opcode",
            "memory_space", "access_kind", "ima_class", "ima_role", "dag_ids"])
        w.writeheader()
        w.writerows(all_rows)
    with open(args.table_out, "rb") as fh:
        table_sha = hashlib.sha256(fh.read()).hexdigest()

    binary_sha256 = None
    if args.binary:
        with open(args.binary, "rb") as binary:
            binary_sha256 = hashlib.sha256(binary.read()).hexdigest()
    with open(args.report_out, "w") as fh:
        json.dump({
            "schema_version": 1,
            "table_sha256": table_sha,
            "binary_sha256": binary_sha256,
            "pc_coordinate": "FlashGPU-Sim PTX instruction-memory slot index "
                             "(== global PC - function start_PC)",
            "source": "simulator -gpgpu_ima_dump_kernel_pcs dump",
            "image_identity": "SHA-256 of assembled PTX coordinates, operands and branch targets",
            "membership_policy": "same as identify_ima.py; ld.param-only "
                                 "chains NON_IMA and listed separately",
            "coverage_counts": coverage,
            "generated_utc": datetime.now(timezone.utc).isoformat(),
        }, fh, indent=2)
    print(json.dumps(coverage, indent=2))
    print("table: %s (%d rows)" % (args.table_out, len(all_rows)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
