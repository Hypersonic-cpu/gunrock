#!/usr/bin/env python3
"""Unit tests for identify_ima_ptx.py on synthetic IMA_PC dumps.

Mirrors the identify_ima.py acceptance matrix in the PTX coordinate
namespace the FlashGPU-Sim frontend actually verifies against.
"""

import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "identify_ima_ptx", os.path.join(HERE, "identify_ima_ptx.py"))
iptx = importlib.util.module_from_spec(spec)
spec.loader.exec_module(iptx)

FAILURES = []


def check(name, cond, detail=""):
    if cond:
        print(f"PASS {name}")
    else:
        print(f"FAIL {name} {detail}")
        FAILURES.append(name)


def dump_for(lines):
    # Faithful to the simulator dump: base opcode column, then a
    # PC=<sass projection> (sass_ptxline ref) annotation, then the full
    # PTX text.
    out = "IMA kernel pc namespace dump for '_Zk' (slot_index opcode source):\n"
    for pc, ptx in lines:
        out += (f"IMA_PC _Zk 0x{pc:x} ld PC=0x{pc:04x} "
                f"(sass_ptxline/m/guide.input.ptx:1) {ptx}\n")
    return out


def run(lines):
    funcs = iptx.parse_dump(dump_for(lines))
    insts = funcs["_Zk"]
    mem, cfwd, crev, ek, _unres = iptx.analyze("_Zk", insts)
    rows, param_pcs = iptx.classify("_Zk", insts, mem, cfwd, crev, ek)
    by_pc = {r["pc"]: r for r in rows}
    return mem, rows, by_pc, param_pcs


# 1. direct load: address from param + immediates -> NON_IMA
mem, rows, by_pc, param_pcs = run([
    (0x00, "ld.param.u64 %rd1, [_Zk__param_0];"),
    (0x01, "cvta.to.global.u64 %rd2, %rd1;"),
    (0x02, "mov.u32 %r1, %tid.x;"),
    (0x03, "mul.wide.s32 %rd3, %r1, 4;"),
    (0x04, "add.s64 %rd4, %rd2, %rd3;"),
    (0x05, "ld.global.u32 %r2, [%rd4];"),
])
check("ptx direct-load NON_IMA", by_pc["0x5"]["ima_class"] == "NON_IMA",
      by_pc["0x5"])
check("ptx param load NON_IMA", by_pc["0x0"]["ima_class"] == "NON_IMA",
      by_pc["0x0"])

# 2. single-level IMA: values[idx]
mem, rows, by_pc, param_pcs = run([
    (0x00, "ld.param.u64 %rd1, [_Zk__param_0];"),
    (0x01, "ld.global.u32 %r1, [%rd1];"),
    (0x02, "mul.wide.s32 %rd2, %r1, 4;"),
    (0x03, "add.s64 %rd3, %rd1, %rd2;"),
    (0x04, "ld.global.u32 %r2, [%rd3];"),
])
check("ptx single-level target", by_pc["0x4"]["ima_class"] == "IMA"
      and by_pc["0x4"]["ima_role"] == "target", by_pc["0x4"])
check("ptx single-level root", by_pc["0x1"]["ima_class"] == "IMA"
      and by_pc["0x1"]["ima_role"] == "root", by_pc["0x1"])

# 3. plain multi-hop chain through ALU stays IMA
mem, rows, by_pc, param_pcs = run([
    (0x00, "ld.global.u32 %r1, [%rd1];"),
    (0x01, "mad.lo.s32 %r2, %r1, 4, 8;"),
    (0x02, "cvt.s64.s32 %rd2, %r2;"),
    (0x03, "ld.global.u32 %r3, [%rd2];"),
    (0x04, "setp.gt.s32 %p1, %r1, 0;"),
    (0x05, "ld.global.u32 %r4, [%rd1];"),
])
check("ptx plain chain target", by_pc["0x3"]["ima_class"] == "IMA",
      by_pc["0x3"])

# 4. store value only: load feeds the store VALUE, address from param
mem, rows, by_pc, param_pcs = run([
    (0x00, "ld.param.u64 %rd1, [_Zk__param_1];"),
    (0x01, "ld.global.u32 %r1, [%rd1];"),
    (0x02, "st.global.u32 [%rd1], %r1;"),
])
check("ptx store value not IMA", by_pc["0x2"]["ima_class"] == "NON_IMA",
      by_pc["0x2"])
check("ptx plain load NON_IMA", by_pc["0x1"]["ima_class"] == "NON_IMA",
      by_pc["0x1"])

# 5. atomic target (returns value, .global space)
mem, rows, by_pc, param_pcs = run([
    (0x00, "ld.global.u32 %r1, [%rd1];"),
    (0x01, "mul.wide.s32 %rd2, %r1, 4;"),
    (0x02, "atom.global.min.s32 %r2, [%rd2], %r3;"),
])
check("ptx atomic target", by_pc["0x2"]["ima_class"] == "IMA"
      and by_pc["0x2"]["access_kind"] == "atomic_return", by_pc["0x2"])

# 6. shared staging: same-register handoff through shared memory
mem, rows, by_pc, param_pcs = run([
    (0x00, "st.shared.u32 [%rd1], %r1;"),
    (0x01, "ld.shared.u64 %rd2, [%rd1];"),
    (0x02, "ld.global.u32 %r3, [%rd2];"),
])
check("ptx shared staging root proven (register chain)",
      by_pc["0x1"]["ima_role"] == "root", by_pc["0x1"])

# 7. two kernels with the same slot indices stay distinct
text = (
    "IMA kernel pc namespace dump for '_Za' (slot_index opcode source):\n"
    "IMA_PC _Za 0x0 ld PC=0x00 (m/g.ptx:1) ld.global.u32 %r1, [%rd1];\n"
    "IMA_PC _Za 0x1 ld PC=0x08 (m/g.ptx:2) ld.global.u32 %r2, [%r1];\n"
    "IMA kernel pc namespace dump for '_Zb' (slot_index opcode source):\n"
    "IMA_PC _Zb 0x0 ld PC=0x00 (m/g.ptx:1) ld.param.u64 %rd1, [_Zb__param_0];\n"
    "IMA_PC _Zb 0x1 ld PC=0x08 (m/g.ptx:2) ld.global.u32 %r2, [%rd1];\n"
)
funcs = iptx.parse_dump(text)
mem_a, cfwd_a, crev_a, ek_a, _ = iptx.analyze("_Za", funcs["_Za"])
mem_b, cfwd_b, crev_b, ek_b, _ = iptx.analyze("_Zb", funcs["_Zb"])
rows_a = {r["pc"]: r for r in iptx.classify("_Za", funcs["_Za"], mem_a,
                                            cfwd_a, crev_a, ek_a)[0]}
rows_b = {r["pc"]: r for r in iptx.classify("_Zb", funcs["_Zb"], mem_b,
                                            cfwd_b, crev_b, ek_b)[0]}
check("ptx same PC different kernels", rows_a["0x1"]["ima_class"] == "IMA"
      and rows_b["0x1"]["ima_class"] == "NON_IMA", (rows_a, rows_b))

# 8. unmodelled opcode producer -> UNKNOWN, never silent NON_IMA
mem, rows, by_pc, param_pcs = run([
    (0x00, "wgmma.mma_async %r1, %r2, %r3;"),
    (0x01, "ld.global.u32 %r4, [%r1];"),
])
check("ptx unmodelled -> UNKNOWN", by_pc["0x1"]["ima_class"] == "UNKNOWN",
      by_pc["0x1"])

# 9. predicated address chain -> possible evidence -> UNKNOWN
mem, rows, by_pc, param_pcs = run([
    (0x00, "ld.global.u32 %r1, [%rd1];"),
    (0x01, "@%p1 mad.lo.s32 %r2, %r1, 4, 8;"),
    (0x02, "cvt.s64.s32 %rd2, %r2;"),
    (0x03, "ld.global.u32 %r3, [%rd2];"),
])
check("ptx predicated possible -> UNKNOWN", by_pc["0x3"]["ima_class"] == "UNKNOWN",
      by_pc["0x3"])

print()
# An unconditional branch must not allow a skipped load to define an address.
branches = [
    (0x00, "ld.param.u64 %rd1, [_Zk__param_0];"),
    (0x08, "bra DONE;"),
    (0x10, "ld.global.u64 %rd1, [%rd2];"),
    (0x18, "ld.global.u32 %r1, [%rd1];"),
]
for conditional in (False, True):
    if conditional:
        branches[1] = (0x08, "@%p1 bra DONE;")
    dump = dump_for(branches) + "IMA_EDGE _Zk 0x8 0x18\n"
    instructions = iptx.parse_dump(dump)["_Zk"]
    mem, forward, reverse, kinds, _ = iptx.analyze("_Zk", instructions)
    rows, _ = iptx.classify("_Zk", instructions, mem, forward, reverse, kinds)
    target = next(row for row in rows if row["pc"] == "0x18")
    expected = "UNKNOWN" if conditional else "NON_IMA"
    check(f"ptx branch skip conditional={conditional}", target["ima_class"] == expected,
          target)

if FAILURES:
    print("FAILED:", FAILURES)
    sys.exit(1)
print("ALL PASS")
