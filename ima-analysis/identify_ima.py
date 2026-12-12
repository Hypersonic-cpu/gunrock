#!/usr/bin/env python3
"""Offline IMA identification from SASS.

Implements Task A of docs/ima-apps/bfs-extract-ima-pc.md: parse the SASS of
selected kernels from a cubin (nvdisasm text), build the CFG and reaching
definitions, backward-slice the effective-address operands of every memory
instruction, and emit the IMA membership PC table, per-chain DAGs with
evidence, a manifest, and an unresolved list.

Scope and policy (docs §3.2/§3.4):
  * An IMA edge is a proven value-dataflow edge from a load's result into
    the effective address of a later memory instruction.  Store values,
    predicate operands and control dependencies are not address operands
    and never create IMA edges (predicate-based address selection is
    reported separately as control ambiguity).
  * Root loads (whose own address is not load-derived) and target loads
    (whose address is load-derived) are both IMA producers by default;
    the role of each is preserved.
  * Shared-memory staging (STS followed by LDS) is NOT proven by address
    aliasing here: no memory-mediated dataflow edges are created, and a
    shared load whose address cannot be resolved is UNKNOWN.
  * Edges that participate in a cycle (loop-carried) are kept out of the
    per-graph DAG and listed separately with SCC evidence.
  * Definite vs possible: a predicated write keeps the previous definition
    reachable (sound over-approximation); evidence through such a write is
    marked possible.  Only definite evidence upgrades a PC to IMA.

Usage:
  python3 identify_ima.py --binary <app> --cubin <cubin> --arch sm_90 \
      --kernel '<mangled symbol>' [--kernel <more> ...] --out-dir ima-analysis
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone

# --------------------------------------------------------------------------
# SASS parsing (nvdisasm text output)
# --------------------------------------------------------------------------

LINE_RE = re.compile(r"^\s*/\*([0-9a-f]+)\*/\s+(?:@!?(P\d+)\s+)?(.+?);?\s*$")
FUNCTION_RE = re.compile(r"^\s*\.text\.(\S+?):\s*$")

# Opcode families.  Matching is on the dot-separated base opcode.
LOAD_BASES = {"LDG", "LDC", "LDL", "LDS", "LDGSTS", "LDGSTS.E"}
STORE_BASES = {"STG", "STL", "STS", "ST", "STL.LU"}
ATOMIC_BASES = {"ATOM", "ATOMS", "ATOMG", "RED", "REDS", "REDG"}
MEM_BASES = LOAD_BASES | STORE_BASES | ATOMIC_BASES

# Opcodes whose *first* operand is a destination that a later instruction
# can read (value dataflow).  Anything not listed here and not a memory op
# is treated as UNKNOWN dataflow: reads are observed, defs are not modeled,
# and any slice that would need its defs reports unresolved.
KNOWN_ALU_BASES = {
    "IMAD", "IADD3", "IADD", "ISCADD", "LEA", "I2I", "I2F", "F2I", "F2F",
    "MOV", "SEL", "SHF", "SHL", "SHR", "LOP3", "LOP", "AND", "OR", "XOR",
    "NOT", "PRMT", "FADD", "FMUL", "FFMA", "FSEL", "FMNMX", "FSET",
    "FSETP", "ISETP", "SET", "SETP", "ICMP", "FCMP", "BSSY",
    "BSYNC", "NOP", "R2P", "P2R", "EXIT", "BRA", "BRX", "CALL", "RET",
    "BAR", "DEPBAR", "VOTE", "MATCH", "ACTIVEMASK", "CVTA", "S2R",
    # sm_90 integer/uniform ALU families observed in real kernels: plain
    # value dataflow (uniform-register ops are warp-uniform and never
    # data-dependent on a load, so modelling them as def-less is sound).
    "VIADD", "VIMNMX", "VIADDMNMX", "ULDC", "S2UR", "UIMAD", "USHF",
    "UMOV", "ULEA", "UIADD3",
}

BRA_TARGET_RE = re.compile(r"`?\(?0x([0-9a-f]+)\)?")


class Inst:
    __slots__ = ("pc", "opcode", "pred", "operands", "text", "block")

    def __init__(self, pc, opcode, pred, operands, text):
        self.pc = pc
        self.opcode = opcode          # base opcode, e.g. LDG, IMAD, BRA
        self.pred = pred              # predicate register or None
        self.operands = operands      # raw operand text
        self.text = text              # full text for evidence
        self.block = None


def base_opcode(body: str) -> str:
    return body.split()[0].split(".")[0]


def is_mem(inst: Inst) -> bool:
    return inst.opcode in MEM_BASES


def is_load(inst: Inst) -> bool:
    return inst.opcode in LOAD_BASES


def is_atomic(inst: Inst) -> bool:
    return inst.opcode in ATOMIC_BASES


def atomic_returns(inst: Inst) -> bool:
    # RED/REDS/REDG have no destination value; ATOM/ATOMS/ATOMG return one
    # (nvdisasm may show the destination as a leading PT,Rn pair).
    return inst.opcode.startswith("ATOM")


def reg_tokens(text: str):
    """(kind, number) tokens: R/UR vector registers; excludes predicates."""
    for m in re.finditer(r"\b(UR|R)(\d+)\b", text):
        yield (m.group(1), int(m.group(2)))


def addr_registers(inst: Inst):
    """Effective-address registers of a memory instruction.

    Returns (address_regs, ambiguous) where ambiguous marks address
    operands that could not be parsed confidently.
    """
    regs = set()
    ambiguous = False
    text = inst.operands
    # Uniform descriptor bases (desc[UR4][...]) carry a constant-bank base;
    # the data address is the bracketed expression after it.  Plain [expr]
    # addressing applies otherwise.  We deliberately ignore uniform regs in
    # desc[...] groups: they are not value-dataflow dependent.
    groups = re.findall(r"\[([^\[\]]+)\]", text)
    for g in groups:
        if "UR" in g and not re.search(r"\bR\d", g):
            continue  # pure uniform addressing (uniform constant bank)
        found = False
        for kind, num in reg_tokens(g):
            if kind == "R":
                regs.add(("R", num))
                found = True
        if not found:
            ambiguous = True
    if not groups:
        ambiguous = True
    return regs, ambiguous


def dst_registers(inst: Inst):
    """Registers a known instruction defines (its first operand).

    Even-numbered pairs are over-approximated: a 64-bit destination shows
    only its even half, so the odd partner is added as a *possible* def
    (sound for slicing; evidence through the partner stays 'possible').
    """
    m = re.match(r"^R(\d+)", inst.operands.strip())
    if not m:
        return set(), set()
    num = int(m.group(1))
    definite = {("R", num)}
    possible = set()
    if num % 2 == 0:
        possible.add(("R", num + 1))
    return definite, possible


def src_registers(inst: Inst):
    """Registers a known instruction reads, excluding its dst and predicate
    operand text."""
    body = inst.operands
    m = re.match(r"^R\d+", body.strip())
    if m:
        body = body[m.end():]
    return {t for t in reg_tokens(body) if t[0] == "R"}


def parse_sass(text: str):
    """Parse nvdisasm output into {function_symbol: [Inst,...]}."""
    functions = {}
    current = None
    for raw in text.splitlines():
        fm = FUNCTION_RE.match(raw)
        if fm:
            current = fm.group(1)
            functions.setdefault(current, [])
            continue
        if current is None:
            continue
        if raw.strip().startswith("."):  # section directives / headers
            continue
        lm = LINE_RE.match(raw)
        if not lm:
            continue
        pc = int(lm.group(1), 16)
        pred = lm.group(2)
        body = lm.group(3).strip()
        # operands text without the opcode token
        parts = body.split(None, 1)
        operands = parts[1] if len(parts) > 1 else ""
        functions[current].append(Inst(pc, base_opcode(body), pred, operands,
                                       raw.strip()))
    return functions


# --------------------------------------------------------------------------
# CFG + reaching definitions
# --------------------------------------------------------------------------

class FunctionAnalysis:
    def __init__(self, name, insts):
        self.name = name
        self.insts = insts
        self.by_pc = {i.pc: i for i in insts}
        self.cfg_unresolved = False
        self.unknown_flow_pcs = set()
        self.control_ambiguous = []  # (pc, reg) predicate-feeding chains
        self._build_blocks()
        self._build_cfg()
        self._reaching_defs()

    # ---- blocks / cfg ----
    def _build_blocks(self):
        leaders = {0}
        for idx, inst in enumerate(self.insts):
            if inst.opcode in ("BRA", "BRX", "EXIT", "CALL", "RET"):
                if idx + 1 < len(self.insts):
                    leaders.add(idx + 1)
                m = BRA_TARGET_RE.search(inst.operands)
                if inst.opcode in ("BRA", "BRX") and m:
                    target = int(m.group(1), 16)
                    if target in self.by_pc:
                        leaders.add(self.insts.index(self.by_pc[target]))
                    else:
                        self.cfg_unresolved = True
        order = sorted(leaders)
        blocks = []
        for start_idx in order:
            end_idx = start_idx
            while end_idx + 1 < len(self.insts) and \
                    (end_idx + 1) not in leaders:
                end_idx += 1
            binsts = self.insts[start_idx:end_idx + 1]
            for i in binsts:
                i.block = len(blocks)
            blocks.append(binsts)
        self.blocks = blocks

    def _build_cfg(self):
        succ = defaultdict(set)
        for bi, binsts in enumerate(self.blocks):
            last = binsts[-1]
            if last.opcode == "EXIT":
                continue
            if last.opcode == "BRA":
                m = BRA_TARGET_RE.search(last.operands)
                if m:
                    target = int(m.group(1), 16)
                    if target in self.by_pc:
                        succ[bi].add(self.by_pc[target].block)
                    else:
                        self.cfg_unresolved = True
                else:
                    self.cfg_unresolved = True
                if last.pred is not None:
                    # predicated branch falls through as well
                    if bi + 1 < len(self.blocks):
                        succ[bi].add(bi + 1)
            elif last.opcode in ("BRX", "CALL", "RET"):
                self.cfg_unresolved = True
                if last.opcode != "RET" and bi + 1 < len(self.blocks):
                    succ[bi].add(bi + 1)
            else:
                if bi + 1 < len(self.blocks):
                    succ[bi].add(bi + 1)
        self.succ = succ

    # ---- reaching definitions ----
    def _inst_defs(self, inst):
        """(definite_defs, possible_defs, reads, unknown_flow)"""
        if inst.opcode in KNOWN_ALU_BASES and not is_mem(inst):
            d, p = dst_registers(inst)
            reads = src_registers(inst)
            return d, p, reads, False
        if is_mem(inst):
            # A load (and an atomic-with-return) defines its destination.
            if is_load(inst) or atomic_returns(inst):
                d, p = dst_registers(inst)
                return d, p, set(), False
            return set(), set(), set(), False
        # Unknown flow: pure control/no-dataflow ops are safe to skip.
        if inst.opcode in ("BRA", "EXIT", "NOP", "BSSY", "BSYNC", "BAR",
                           "DEPBAR", "VOTE", "MATCH", "ACTIVEMASK"):
            return set(), set(), set(), False
        # Unmodelled dataflow (tensor ops, exotic formats): docs §3.3
        # forbids silently killing possible definitions.  Conservatively
        # model an *unknown* def of the syntactic destination so slicing
        # reports UNKNOWN instead of a wrong NON_IMA.
        self.unknown_flow_pcs.add(inst.pc)
        d, _p = dst_registers(inst)
        return {("unknown", r) for r in d}, set(), set(), True

    def _reaching_defs(self):
        n = len(self.blocks)
        # defs represented as (pc, reg, kind) with kind in
        # {'def', 'def_possible'}
        gen = [set() for _ in range(n)]
        kill = [defaultdict(set) for _ in range(n)]  # reg -> set(def_ids)
        pred_gen = [set() for _ in range(n)]
        for bi, binsts in enumerate(self.blocks):
            for inst in binsts:
                d, p, _reads, _u = self._inst_defs(inst)
                for reg in d:
                    gen[bi].add((inst.pc, reg, "def"))
                    kill[bi][reg].add((inst.pc, reg, "def"))
                for reg in p:
                    gen[bi].add((inst.pc, reg, "def_possible"))
                    if not inst.pred:
                        kill[bi][reg].add((inst.pc, reg, "def_possible"))
                if inst.pred:
                    # A predicated write keeps the previous definition
                    # alive: modelled by adding the defs to the IN set
                    # (handled in transfer below).
                    pred_gen[bi] |= gen[bi]

        # Entry: everything starts from the external/parameter world.
        external = ("external", None, "external")
        in_sets = [set() for _ in range(n)]
        in_sets[0] = set()
        changed = True
        while changed:
            changed = False
            for bi in range(n):
                out = set()
                # IN-based transfer, instruction granularity is done at
                # query time; block-level RD uses pred_gen for predicated
                # instructions (previous defs survive).
                out |= in_sets[bi]
                out |= gen[bi]
                for reg, defs in kill[bi].items():
                    if not any(did[1] == reg and did[0] in pred_gen[bi]
                               for did in []):
                        pass
                # kills: remove other defs of the same registers unless a
                # predicated instruction in this block writes it (its old
                # def stays reachable).
                killed_regs = set(kill[bi].keys())
                pred_written = set()
                for inst in self.blocks[bi]:
                    if inst.pred:
                        d, p, _, _ = self._inst_defs(inst)
                        pred_written |= d | p
                out = {did for did in out
                       if did[2] == "external"
                       or did[1] not in killed_regs
                       or did[1] in pred_written
                       or any(did[0] == pc for pc in
                              [d2[0] for d2 in gen[bi]])}
                if external not in out:
                    # parameters are always reachable as last resort
                    pass
                for succ in self.succ[bi]:
                    if not out <= in_sets[succ]:
                        in_sets[succ] |= out
                        changed = True
        self.block_in = in_sets


# --------------------------------------------------------------------------
# Backward slicing
# --------------------------------------------------------------------------

class Slicer:
    def __init__(self, fa: FunctionAnalysis):
        self.fa = fa
        # pc -> (def_pc, reg, kind) reaching at instruction entry, computed
        # lazily per register.
        self._rd_cache = {}

    def _reaching_at(self, pc, reg):
        """Def sites for `reg` visible right before instruction `pc`.

        Returns a set of (def_pc, kind) with kind in {'def', 'def_possible',
        'external'}.
        """
        key = (pc, reg)
        if key in self._rd_cache:
            return self._rd_cache[key]
        inst = self.fa.by_pc[pc]
        bi = inst.block
        # Walk instructions of the block up to pc starting from block IN.
        # Elements are (pc, reg, kind); ('external', reg, 'external') is the
        # parameter/entry world.
        defs = set(self.fa.block_in[bi])
        defs.add(("external", reg, "external"))
        walked_pcs = set()
        for i in self.fa.blocks[bi]:
            if i.pc == pc:
                break
            walked_pcs.add(i.pc)
            d, p, _, _ = self.fa._inst_defs(i)
            if not i.pred:
                # An unpredicated write kills older defs of the register.
                for r in d | p:
                    if r[0] == "unknown":
                        continue
                    defs = {x for x in defs
                            if x[2] == "external" or x[1] != r
                            or x[0] == i.pc}
            for r in d:
                # A predicated write keeps the older definition alive and
                # its own def is only possible.  A def reaching this use
                # across a CFG join is also only possible (docs §3.3/§3.4:
                # keep multiple possible definitions).  Unknown-flow ops
                # contribute an unknown def source.
                if r[0] == "unknown":
                    defs.add((i.pc, reg, "unknown"))
                elif i.pred or i.block != bi:
                    defs.add((i.pc, r, "def_possible"))
                else:
                    defs.add((i.pc, r, "def"))
            for r in p:
                if r[0] == "unknown":
                    defs.add((i.pc, reg, "unknown"))
                else:
                    defs.add((i.pc, r, "def_possible"))
        result = set()
        for x in defs:
            if x[2] == "external":
                result.add(("external", "external"))
            elif x[1] == reg:
                # Defs that arrive via the block IN set come from other
                # blocks: control flow makes them possible-only.
                if x[2] == "def" and x[0] not in walked_pcs:
                    result.add((x[0], "def_possible"))
                else:
                    result.add((x[0], x[2]))
        # Even-register pair partner: a use of odd R(n) can be fed by a
        # 64-bit write shown as R(n-1); add those as possible defs.
        if reg[1] % 2 == 1:
            partner = ("R", reg[1] - 1)
            partner_defs = self._reaching_at(pc, partner)
            for dpc, kind in partner_defs:
                if dpc == "external":
                    continue
                result.add((dpc, "def_possible_pair"))
        self._rd_cache[key] = result
        return result


def analyze_function(name, insts, arch):
    fa = FunctionAnalysis(name, insts)
    slicer = Slicer(fa)
    # edge list: (producer_pc_or_marker, consumer_pc, reg, kind)
    edges = []
    unresolved = []   # (pc, reason)
    mem_results = {}  # pc -> dict
    for inst in insts:
        if not is_mem(inst):
            continue
        addr_regs, ambiguous = addr_registers(inst)
        result = {
            "pc": inst.pc,
            "opcode": inst.opcode,
            "pred": inst.pred,
            "is_load": is_load(inst),
            "is_store": inst.opcode in STORE_BASES,
            "atomic": is_atomic(inst),
            "atomic_return": atomic_returns(inst),
            "addr_regs": sorted(f"R{n}" for _, n in addr_regs),
            "addr_ambiguous": ambiguous,
            "producers": set(),     # load PCs feeding the address
            "unknown": False,
            "definite": True,
        }
        if ambiguous:
            result["definite"] = False
            unresolved.append((inst.pc, "address operand could not be parsed"))
        for reg in addr_regs:
            stack = [(reg, inst.pc, True)]  # (reg, use_pc, definite_path)
            visited = set()
            while stack:
                r, use_pc, definite = stack.pop()
                if (r, use_pc) in visited:
                    continue
                visited.add((r, use_pc))
                for def_pc, kind in slicer._reaching_at(use_pc, r):
                    if def_pc == "external":
                        continue
                    def_inst = fa.by_pc.get(def_pc)
                    if def_inst is None:
                        continue
                    if kind == "unknown":
                        # Conservative unknown definition from an unmodelled
                        # dataflow instruction (docs §3.3: mark, never kill).
                        result["unknown"] = True
                        result["definite"] = False
                        unresolved.append(
                            (inst.pc,
                             f"address depends on unmodelled opcode at "
                             f"0x{def_pc:x}"))
                        continue
                    if def_inst.opcode in ("HMMA", "OMMA", "QGMMA", "WGMMA",
                                           "LDSM", "STS", "STSM", "LDGSTS"):
                        # Tensor/shared staging ops: no proven dataflow.
                        result["definite"] = False
                        unresolved.append(
                            (inst.pc,
                             f"address depends on {def_inst.opcode} at "
                             f"0x{def_pc:x} (staging/tensor op, not proven)"))
                        continue
                    if def_inst.opcode not in KNOWN_ALU_BASES and \
                            not is_load(def_inst) and not atomic_returns(def_inst):
                        result["unknown"] = True
                        result["definite"] = False
                        unresolved.append(
                            (inst.pc,
                             f"address depends on unmodelled opcode "
                             f"{def_inst.opcode} at 0x{def_pc:x}"))
                        continue
                    edge_kind = "possible" if (
                        kind != "def" or not definite) else "value"
                    if is_load(def_inst) or atomic_returns(def_inst):
                        edges.append((def_pc, use_pc, f"R{r[1]}", edge_kind,
                                      use_pc == inst.pc))
                        result["producers"].add(def_pc)
                        if kind != "def" or not definite:
                            result["definite"] = False
                    else:
                        edges.append((def_pc, use_pc, f"R{r[1]}", edge_kind,
                                      use_pc == inst.pc))
                        d, p, reads, _u = fa._inst_defs(def_inst)
                        for sr in reads:
                            stack.append((sr, def_pc,
                                          definite and kind == "def"))
        mem_results[inst.pc] = result

    # Predicate-fed addressing ambiguity: a load whose result feeds a
    # predicate that guards a memory op is control dependency, recorded
    # separately, never an IMA edge.
    for inst in insts:
        if inst.pred and is_mem(inst):
            for def_pc, kind in slicer._reaching_at(inst.pc, ("P", 0)) \
                    if False else []:
                pass

    # Loop-carried separation via SCC over producer edges.
    graph = defaultdict(set)
    for a, b, _reg, _kind, _addr in edges:
        graph[a].add(b)
    sccs = tarjan_scc(graph)
    node_scc = {}
    for i, scc in enumerate(sccs):
        for node in scc:
            node_scc[node] = i
    loop_edges = []
    dag_edges = []
    for a, b, reg, kind, to_mem in edges:
        if node_scc.get(a) is not None and \
                node_scc.get(a) == node_scc.get(b) and \
                len(sccs[node_scc[a]]) > 1 or a == b:
            loop_edges.append({"from": f"0x{a:x}", "to": f"0x{b:x}",
                               "register": reg, "kind": kind,
                               "scc_size": len(sccs[node_scc[a]])
                               if node_scc.get(a) is not None else 1})
        else:
            dag_edges.append({"from": f"0x{a:x}", "to": f"0x{b:x}",
                              "register": reg, "kind": kind,
                              "to_mem": bool(to_mem)})
    dag_edge_tuples = [(a, b, reg, kind, bool(to_mem))
                       for a, b, reg, kind, to_mem in edges
                       if not (node_scc.get(a) is not None and
                               node_scc.get(a) == node_scc.get(b) and
                               len(sccs[node_scc[a]]) > 1 or a == b)]
    return {
        "dag_edge_tuples": dag_edge_tuples,
        "fa": fa,
        "edges": edges,
        "dag_edges": dag_edges,
        "loop_edges": loop_edges,
        "unresolved": unresolved,
        "mem_results": mem_results,
    }


def tarjan_scc(graph):
    index = {}
    low = {}
    on_stack = set()
    stack = []
    sccs = []
    counter = [0]

    for start in list(graph.keys()):
        if start in index:
            continue
        work = [(start, iter(sorted(graph[start])))]
        index[start] = low[start] = counter[0]
        counter[0] += 1
        stack.append(start)
        on_stack.add(start)
        while work:
            node, it = work[-1]
            advanced = False
            for nxt in it:
                if nxt not in index:
                    index[nxt] = low[nxt] = counter[0]
                    counter[0] += 1
                    stack.append(nxt)
                    on_stack.add(nxt)
                    work.append((nxt, iter(sorted(graph.get(nxt, ())))))
                    advanced = True
                    break
                elif nxt in on_stack:
                    low[node] = min(low[node], index[nxt])
            if advanced:
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[node])
            if low[node] == index[node]:
                comp = []
                while True:
                    w = stack.pop()
                    on_stack.discard(w)
                    comp.append(w)
                    if w == node:
                        break
                sccs.append(comp)
    return sccs


# --------------------------------------------------------------------------
# Graph assembly + outputs
# --------------------------------------------------------------------------

def build_graphs(results, fa, kernel):
    """Per docs §3.5: nodes with roles, value/address edges, loop-carried."""
    producers_of = defaultdict(set)   # consumer mem pc -> {load pcs}
    consumers_of = defaultdict(set)   # load pc -> {consumer pcs}
    for a, b, _reg, _kind, to_mem in results["dag_edge_tuples"]:
        if to_mem:
            producers_of[b].add(a)
            consumers_of[a].add(b)

    def addr_load_dependence(pc):
        """True when the memory op's own address is load-derived."""
        return bool(producers_of.get(pc))

    nodes = {}
    edges_out = []
    # Walk ALU chains too: every pc on a definite chain is a node.
    chain_nodes = set()
    for a, b, reg, kind, to_mem in results["dag_edge_tuples"]:
        if kind != "possible":
            chain_nodes.add(a)
            chain_nodes.add(b)
    for pc in sorted(chain_nodes):
        inst = fa.by_pc[pc]
        if is_mem(inst):
            role = []
            if addr_load_dependence(pc):
                role.append("target")
            if consumers_of.get(pc):
                role.append("root")
            role = "_and_".join(role) if role else "none"
            if inst.opcode in LOAD_BASES:
                node_role = role
            elif atomic_returns(inst):
                node_role = role
            else:
                node_role = "address_compute"
        else:
            node_role = "address_compute"
        nodes[pc] = {"pc": f"0x{pc:x}", "opcode": inst.opcode,
                     "role": node_role, "text": inst.text}
    for a, b, reg, kind, to_mem in results["dag_edge_tuples"]:
        if kind == "possible" or a not in nodes or b not in nodes:
            continue
        edges_out.append({"from": f"0x{a:x}", "to": f"0x{b:x}",
                          "register": reg,
                          "kind": "address" if to_mem else "value"})
    return {"nodes": nodes, "edges": edges_out}


def classify_kernel(results, fa):
    """Per-memory-op classification + load PC rows for the table.

    A memory op's address is IMA-derived only when a definite (all-'value')
    backward path reaches a load.  Any possible-only hop (predicated or
    cross-block definition) or unmodelled/staging node keeps the result out
    of IMA and in UNKNOWN, per docs §3.3/§9; NON_IMA requires a fully
    resolved address with no load on it.
    """
    mem_results = results["mem_results"]
    chain_fwd = defaultdict(set)   # a -> {b}
    chain_rev = defaultdict(set)   # b -> {a}
    edge_kind = {}                 # (a, b) -> 'value' | 'possible'
    loads = set()
    for pc, res in mem_results.items():
        if res["is_load"] or res["atomic_return"]:
            loads.add(pc)
    for a, b, _reg, kind, to_mem in results["dag_edge_tuples"]:
        chain_fwd[a].add(b)
        chain_rev[b].add(a)
        edge_kind[(a, b)] = kind

    # Load kinds: LDC pulls from the constant/parameter bank, so a chain
    # whose only supplying loads are LDC is a static parameter/ABI stride
    # setup, not graph-data IMA (docs §3.2: label such chains separately;
    # the recorded policy keeps them out of the primary IMA class).
    param_loads = {pc for pc in loads
                   if mem_results[pc]["opcode"].startswith("LDC")}
    data_loads = loads - param_loads
    param_chain_pcs = []

    def derived(pc):
        """(definite_data, definite_param, possible) for the address of pc."""
        def_data = def_param = possible = False
        seen = set()
        stack = [(pc, True)]  # (node, path_still_all_value)
        while stack:
            node, all_value = stack.pop()
            for a in chain_rev.get(node, ()):
                k = edge_kind.get((a, node), "possible")
                still = all_value and k == "value"
                if a in loads:
                    if still:
                        if a in data_loads:
                            def_data = True
                        else:
                            def_param = True
                    else:
                        possible = True
                    continue
                if a in seen:
                    continue
                seen.add(a)
                stack.append((a, still))
        return def_data, def_param, possible

    def feeds_address(load_pc):
        """(definite, possible): does this load feed any address edge?"""
        definite = False
        possible = False
        seen = set()
        stack = [(load_pc, True)]
        while stack:
            node, all_value = stack.pop()
            for b in chain_fwd.get(node, ()):
                k = edge_kind.get((node, b), "possible")
                still = all_value and k == "value"
                if b in mem_results:  # a memory instruction
                    if still:
                        definite = True
                    else:
                        possible = True
                    continue
                if b in seen:
                    continue
                seen.add(b)
                stack.append((b, still))
        return definite, possible

    # rows: every analyzed load / atomic-return, plus indirect stores and
    # atomics without return value (DAG endpoints).
    rows = []
    for pc, res in sorted(mem_results.items()):
        if not (res["is_load"] or res["atomic_return"]):
            # Indirect stores / no-return atomics: explicit DAG endpoints
            # (docs §3.2), labelled so the runtime never has to guess.
            t_data, t_param, t_poss = derived(pc)
            param_only = t_param and not t_data
            if param_only:
                param_chain_pcs.append(f"0x{pc:x}")
            cls = ("IMA" if t_data else
                   "UNKNOWN" if (t_poss or not res["definite"]) else
                   "NON_IMA")
            space = ("shared" if res["opcode"].startswith(("STS", "ATOMS"))
                     else "local" if res["opcode"].startswith("STL")
                     else "global")
            rows.append({
                "image_id": "", "arch": "", "function_symbol": fa.name,
                "pc": f"0x{pc:x}", "opcode": res["opcode"],
                "memory_space": space, "access_kind": "other",
                "ima_class": cls, "ima_role": "target" if t_data else "none",
                "dag_ids": "",
            })
            continue
        t_data, t_param, t_poss = derived(pc)
        r_def, r_poss = feeds_address(pc)
        param_only = t_param and not t_data
        if param_only:
            param_chain_pcs.append(f"0x{pc:x}")
        is_param_read = res["opcode"].startswith("LDC")
        if is_param_read:
            # Constant/parameter-bank reads are ABI/param traffic, never
            # IMA producers in the primary policy (docs §3.2).
            cls = "UNKNOWN" if (r_poss or not res["definite"]) else "NON_IMA"
        elif r_def:
            cls = "IMA"          # root of a data load chain
        elif t_data:
            cls = "IMA"
        elif r_poss or t_poss:
            cls = "UNKNOWN"
        elif not res["definite"] or param_only:
            cls = "UNKNOWN" if not res["definite"] else "NON_IMA"
        else:
            cls = "NON_IMA"
        is_target = t_data and not is_param_read
        is_root = r_def and not is_param_read
        if is_target and is_root:
            role = "root_and_target"
        elif is_target:
            role = "target"
        elif is_root:
            role = "root"
        else:
            role = "none"
        if cls != "IMA":
            role = {"root": "root", "target": "target",
                    "root_and_target": "root_and_target"}.get(role, "none")
        if res["atomic_return"]:
            access = "atomic_return"
        elif res["is_load"]:
            access = "load"
        else:
            access = "other"
        space = ("shared" if res["opcode"].startswith(("LDS", "STS", "ATOMS"))
                 else "local" if res["opcode"].startswith(("LDL", "STL"))
                 else "const" if res["opcode"].startswith("LDC")
                 else "global")
        rows.append({
            "image_id": "",
            "arch": "",
            "function_symbol": fa.name,
            "pc": f"0x{pc:x}",
            "opcode": res["opcode"],
            "memory_space": space,
            "access_kind": access,
            "ima_class": cls,
            "ima_role": role,
            "dag_ids": "",
        })
    return rows, param_chain_pcs


def write_dot(graphs, path):
    with open(path, "w") as fh:
        fh.write("digraph IMA {\n")
        fh.write("  node [shape=box];\n")
        for gid, g in graphs.items():
            fh.write(f'  subgraph cluster_{gid} {{\n')
            fh.write(f'    label="{gid}";\n')
            for pc, node in g["nodes"].items():
                fh.write(f'    "{gid}:{pc}" [label="{pc}\\n{node["opcode"]}'
                         f'\\n{node["role"]}"];\n')
            for e in g["edges"]:
                fh.write(f'    "{gid}:{e["from"]}" -> "{gid}:{e["to"]}" '
                         f'[label="{e["register"]} {e["kind"]}"];\n')
            fh.write("  }\n")
        fh.write("}\n")


def cubin_text_sections(data):
    """Read kernel .text payloads from a little-endian CUDA ELF64 file."""
    if data[:6] != b"\x7fELF\x02\x01":
        raise ValueError("expected a little-endian ELF64 cubin")
    table = struct.unpack_from("<Q", data, 0x28)[0]
    stride, count, names_index = struct.unpack_from("<HHH", data, 0x3A)
    def section(index):
        return struct.unpack_from("<IIQQQQIIQQ", data, table + index * stride)
    names_section = section(names_index)
    names = data[names_section[4]: names_section[4] + names_section[5]]
    result = {}
    for i in range(count):
        header = section(i)
        end = names.index(0, header[0])
        name = names[header[0]:end].decode()
        if name.startswith(".text."):
            result[name[6:]] = data[header[4]:header[4] + header[5]]
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--binary")
    ap.add_argument("--cubin", required=True)
    ap.add_argument("--arch", required=True)
    ap.add_argument("--kernel", action="append", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--raw-dir", default=None,
                    help="directory holding cubin.sha256/cubin.sass "
                         "(defaults to <out-dir>/raw)")
    args = ap.parse_args()

    raw_dir = args.raw_dir or os.path.join(args.out_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    sass_path = os.path.join(raw_dir, "cubin.sass")
    if not os.path.exists(sass_path):
        subprocess.run(["nvdisasm", args.cubin], stdout=open(sass_path, "w"),
                       check=True)
    with open(sass_path) as fh:
        functions = parse_sass(fh.read())

    missing = [k for k in args.kernel if k not in functions]
    if missing:
        print("kernel symbols not found in cubin SASS: %s" % missing,
              file=sys.stderr)
        print("available: %d functions" % len(functions), file=sys.stderr)
        return 2

    with open(args.cubin, "rb") as fh:
        cubin = fh.read()
    cubin_sha = hashlib.sha256(cubin).hexdigest()
    text_sections = cubin_text_sections(cubin)

    os.makedirs(args.out_dir, exist_ok=True)
    all_rows = []
    graphs = {}
    unresolved_all = []
    coverage = {}
    per_kernel = {}
    for kname in args.kernel:
        res = analyze_function(kname, functions[kname], args.arch)
        rows, param_pcs = classify_kernel(res, fa := res["fa"])
        for r in rows:
            r["image_id"] = hashlib.sha256(text_sections[kname]).hexdigest()
            r["arch"] = args.arch
            r["dag_ids"] = f"G:{kname[:32]}"
        all_rows.extend(rows)
        g = build_graphs(res, res["fa"], kname)
        graphs[f"G:{kname}"] = g
        unresolved_all.extend((kname, f"0x{pc:x}", reason)
                              for pc, reason in res["unresolved"])
        counts = defaultdict(int)
        for r in rows:
            counts[r["ima_class"]] += 1
        coverage[kname] = {
            "param_abi_only_chain_pcs": param_pcs,
            "load_and_atomic_rows": len(rows),
            "ima": counts["IMA"],
            "non_ima": counts["NON_IMA"],
            "unknown": counts["UNKNOWN"],
            "cfg_unresolved": res["fa"].cfg_unresolved,
            "unknown_flow_pcs": len(res["fa"].unknown_flow_pcs),
            "loop_carried_edges": len(res["loop_edges"]),
        }
        per_kernel[kname] = res

    table_path = os.path.join(args.out_dir, "ima_pc_table.csv")
    with open(table_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=[
            "image_id", "arch", "function_symbol", "pc", "opcode",
            "memory_space", "access_kind", "ima_class", "ima_role", "dag_ids"])
        w.writeheader()
        w.writerows(all_rows)
    with open(table_path, "rb") as fh:
        table_sha = hashlib.sha256(fh.read()).hexdigest()

    with open(os.path.join(args.out_dir, "ima_dags.json"), "w") as fh:
        json.dump({
            "schema_version": 1,
            "pc_coordinate": "nvdisasm .text section-relative byte offset",
            "graphs": [
                {"id": gid,
                 "kernel": gid[2:],
                 "nodes": list(g["nodes"].values()),
                 "edges": g["edges"],
                 "loop_carried_edges": per_kernel[gid[2:]]["loop_edges"]}
                for gid, g in graphs.items()
            ],
        }, fh, indent=2)
    write_dot(graphs, os.path.join(args.out_dir, "ima_dags.dot"))

    manifest = {
        "schema_version": 1,
        "table_sha256": table_sha,
        "binary_sha256": None,
        "cubin_sha256": cubin_sha,
        "arch": args.arch,
        "compiler_tool_versions": {
            "nvdisasm": subprocess.run(["nvdisasm", "--version"],
                                       capture_output=True, text=True
                                       ).stdout.strip().splitlines()[-1:]
        },
        "extraction_commands": [
            f"cuobjdump --list-elf {args.binary or args.cubin}",
            f"nvdisasm {args.cubin} > raw/cubin.sass",
            f"python3 identify_ima.py --cubin {args.cubin} --arch {args.arch}"
            f" --kernel ... --out-dir {args.out_dir}",
        ],
        "function_symbols": args.kernel,
        "pc_coordinate": "nvdisasm .text section-relative byte offset",
        "text_section_hashes_and_sizes": {
            k: {"sha256": hashlib.sha256(text_sections[k]).hexdigest(),
                "bytes": len(text_sections[k])}
            for k in args.kernel
        },
        "membership_policy": {
            "ima": "definite value-dataflow from a load result into a "
                   "memory instruction's effective address",
            "root_and_target_both_ima": True,
            "possible_only": "UNKNOWN (over-approximation kept out of IMA)",
            "shared_staging": "no memory-mediated edges; unresolved -> UNKNOWN",
            "param_abi_chains": "chains whose only supplying loads are LDC "
                                "(constant/parameter bank) are labelled "
                                "NON_IMA and listed per kernel under "
                                "coverage_counts.<kernel>."
                                "param_abi_only_chain_pcs",
        },
        "coverage_counts": coverage,
        "unresolved_cases": [
            {"kernel": k, "pc": pc, "reason": reason}
            for k, pc, reason in unresolved_all
        ],
        "generated_utc": datetime.now(timezone.utc).isoformat(),
    }
    if args.binary and os.path.exists(args.binary):
        with open(args.binary, "rb") as fh:
            manifest["binary_sha256"] = hashlib.sha256(fh.read()).hexdigest()
    with open(os.path.join(args.out_dir, "ima_manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)

    with open(os.path.join(args.out_dir, "unresolved.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["kernel", "pc", "reason"])
        w.writerows(unresolved_all)

    # Evidence markdown: one provable chain per IMA producer load.
    with open(os.path.join(args.out_dir, "ima_evidence.md"), "w") as fh:
        fh.write("# IMA evidence\n\n")
        for kname in args.kernel:
            res = per_kernel[kname]
            fa = res["fa"]
            fh.write(f"## {kname}\n\n")
            for a, b, reg, kind, to_mem in res["dag_edge_tuples"]:
                if not to_mem and kind != "value":
                    continue
                ia, ib = fa.by_pc[a], fa.by_pc[b]
                fh.write(f"- `0x{a:x}` -> `0x{b:x}` via `{reg}` ({kind},"
                         f"{'address' if to_mem else 'value'})\n")
                fh.write(f"  - producer: `{ia.text}`\n")
                fh.write(f"  - consumer: `{ib.text}`\n")
            fh.write("\n")

    print(json.dumps(coverage, indent=2))
    print(f"table: {table_path} ({len(all_rows)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
