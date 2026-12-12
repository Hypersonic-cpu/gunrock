#!/usr/bin/env python3
"""Unit tests for identify_ima.py on synthetic SASS fixtures.

Covers the acceptance matrix of docs/ima-apps/bfs-extract-ima-pm.md §3.5:
direct load, single/multi-level IMA, fanout/fanin, predicated writes,
branch, loop-carried, unrelated load, store-value-only, atomic target,
shared staging unknown, two kernels with the same PC.
"""

import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "identify_ima", os.path.join(HERE, "identify_ima.py"))
ima = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ima)

FAILURES = []


def check(name, cond, detail=""):
    if cond:
        print(f"PASS {name}")
    else:
        print(f"FAIL {name} {detail}")
        FAILURES.append(name)


def run(kernel_lines):
    """Parse a synthetic .text.<k> section and classify it."""
    text = ".text._Zk:\n" + "\n".join(kernel_lines) + "\n"
    funcs = ima.parse_sass(text)
    name = next(iter(funcs))
    res = ima.analyze_function(name, funcs[name], "sm_90")
    rows, _param_pcs = ima.classify_kernel(res, res["fa"])
    rows_by_pc = {r["pc"]: r for r in rows}
    return res, rows, rows_by_pc


# 1. direct load: address from parameters/immediates only -> NON_IMA
res, rows, by_pc = run([
    "        /*0000*/                   IMAD R2, RZ, 0x4, RZ ;",
    "        /*0010*/                   LDG.E R4, [R2] ;",
])
check("direct-load NON_IMA", by_pc["0x10"]["ima_class"] == "NON_IMA",
      by_pc["0x10"])

# 2. single-level IMA
res, rows, by_pc = run([
    "        /*0000*/                   LDG.E R4, [R2] ;",
    "        /*0010*/                   LDG.E R6, [R4] ;",
])
check("single-level root", by_pc["0x0"]["ima_class"] == "IMA"
      and by_pc["0x0"]["ima_role"] == "root", by_pc["0x0"])
check("single-level target", by_pc["0x10"]["ima_class"] == "IMA"
      and by_pc["0x10"]["ima_role"] == "target", by_pc["0x10"])

# 3. multi-level IMA: three loads in a chain
res, rows, by_pc = run([
    "        /*0000*/                   LDG.E R4, [R2] ;",
    "        /*0010*/                   LDG.E R6, [R4] ;",
    "        /*0020*/                   LDG.E R8, [R6] ;",
])
check("multi-level mid root_and_target",
      by_pc["0x10"]["ima_class"] == "IMA"
      and by_pc["0x10"]["ima_role"] == "root_and_target", by_pc["0x10"])
check("multi-level end target", by_pc["0x20"]["ima_role"] == "target",
      by_pc["0x20"])

# 4. fanout: one load feeding two consumers
res, rows, by_pc = run([
    "        /*0000*/                   LDG.E R4, [R2] ;",
    "        /*0010*/                   LDG.E R6, [R4] ;",
    "        /*0020*/                   LDG.E R8, [R4+0x10] ;",
])
check("fanout both targets", by_pc["0x10"]["ima_class"] == "IMA"
      and by_pc["0x20"]["ima_class"] == "IMA", (by_pc["0x10"], by_pc["0x20"]))

# 5. fanin: two loads feeding one address
res, rows, by_pc = run([
    "        /*0000*/                   LDG.E R4, [R2] ;",
    "        /*0010*/                   LDG.E R6, [R3] ;",
    "        /*0020*/                   IADD3 R8, R4, R6, RZ ;",
    "        /*0030*/                   LDG.E R10, [R8] ;",
])
check("fanin target", by_pc["0x30"]["ima_class"] == "IMA", by_pc["0x30"])
check("fanin roots", by_pc["0x0"]["ima_role"] == "root"
      and by_pc["0x10"]["ima_role"] == "root", (by_pc["0x0"], by_pc["0x10"]))

# 6. predicated writes keep the previous definition (possible evidence)
res, rows, by_pc = run([
    "        /*0000*/                   LDG.E R4, [R2] ;",
    "        /*0010*/                   IMAD R6, RZ, RZ, 0x8 ;",
    "        /*0020*/                   @P1 IMAD R6, R4, 0x4, RZ ;",
    "        /*0030*/                   LDG.E R8, [R6] ;",
])
check("predicated possible -> UNKNOWN not IMA",
      by_pc["0x30"]["ima_class"] == "UNKNOWN", by_pc["0x30"])

# 7. branch: the load defines the address only on one path
res, rows, by_pc = run([
    "        /*0000*/                   @P0 BRA `(0x30) ;",
    "        /*0010*/                   LDG.E R4, [R2] ;",
    "        /*0020*/                   IMAD R5, R4, 0x4, RZ ;",
    "        /*0030*/                   LDG.E R8, [R5] ;",
])
check("branch path -> possible evidence -> UNKNOWN",
      by_pc["0x30"]["ima_class"] == "UNKNOWN", by_pc["0x30"])

# 8. loop-carried: load feeds its own address through a backedge
res, rows, by_pc = run([
    "        /*0000*/                   LDG.E R4, [R2] ;",
    "        /*0010*/                   IADD3 R2, R2, 0x4, RZ ;",
    "        /*0020*/                   ISETP LT P0, R2, R5, RZ ;",
    "        /*0030*/                   @P0 BRA `(0x00) ;",
])
check("loop-carried edges separated", len(res["loop_edges"]) > 0,
      res["loop_edges"])

# 9. unrelated load: slicing the second load never reaches the first
res, rows, by_pc = run([
    "        /*0000*/                   LDG.E R4, [R2] ;",
    "        /*0010*/                   IMAD R6, RZ, RZ, 0xc ;",
    "        /*0020*/                   LDG.E R8, [R6] ;",
])
check("unrelated NON_IMA", by_pc["0x20"]["ima_class"] == "NON_IMA",
      by_pc["0x20"])

# 10. store-value-only: load feeds the STORE VALUE, not the address
res, rows, by_pc = run([
    "        /*0000*/                   LDG.E R4, [R2] ;",
    "        /*0010*/                   STG.E [R6], R4 ;",
])
check("store value is not IMA", "0x10" not in by_pc or
      by_pc.get("0x10", {}).get("ima_class") != "IMA", by_pc)

# 11. atomic target: ATOM whose address is load-derived
res, rows, by_pc = run([
    "        /*0000*/                   LDG.E R4, [R2] ;",
    "        /*0010*/                   IMAD R6, R4, 0x4, RZ ;",
    "        /*0020*/                   ATOM.E.ADD R8, RZ, [R6], R8 ;",
])
check("atomic target", by_pc["0x20"]["ima_class"] == "IMA"
      and by_pc["0x20"]["access_kind"] == "atomic_return", by_pc["0x20"])

# 12. shared staging: STS then LDS is not a proven edge
res, rows, by_pc = run([
    "        /*0000*/                   STS [R2], R4 ;",
    "        /*0010*/                   LDS R6, [R2] ;",
    "        /*0020*/                   LDG.E R8, [R6] ;",
])
check("shared staging root IMA (register proof)",
      by_pc["0x10"]["ima_class"] == "IMA" and
      by_pc["0x10"]["ima_role"] == "root", by_pc["0x10"])

# 13. two kernels with the same PC stay distinct
text = (
    ".text._Za:\n"
    "        /*0000*/                   LDG.E R4, [R2] ;\n"
    "        /*0010*/                   LDG.E R6, [R4] ;\n"
    ".text._Zb:\n"
    "        /*0000*/                   LDG.E R4, [R2] ;\n"
    "        /*0010*/                   IMAD R6, RZ, RZ, 0x4 ;\n"
    "        /*0020*/                   LDG.E R8, [R6] ;\n"
)
funcs = ima.parse_sass(text)
res_a = ima.analyze_function("_Za", funcs["_Za"], "sm_90")
res_b = ima.analyze_function("_Zb", funcs["_Zb"], "sm_90")
rows_a = {r["pc"]: r for r in ima.classify_kernel(res_a, res_a["fa"])[0]}
rows_b = {r["pc"]: r for r in ima.classify_kernel(res_b, res_b["fa"])[0]}
check("same PC different kernels", rows_a["0x10"]["ima_class"] == "IMA" and
      rows_b["0x20"]["ima_class"] == "NON_IMA" and
      rows_a["0x10"]["function_symbol"] != rows_b["0x20"]["function_symbol"],
      (rows_a["0x10"], rows_b["0x20"]))

# 14. unmodelled opcode on the chain -> UNKNOWN, never silent NON_IMA
res, rows, by_pc = run([
    "        /*0000*/                   LDG.E R4, [R2] ;",
    "        /*0010*/                   HMMA.16816.F32 R8, R4, R6, R8 ;",
    "        /*0020*/                   LDG.E R10, [R8] ;",
])
check("unmodelled flow -> UNKNOWN", by_pc["0x20"]["ima_class"] == "UNKNOWN",
      by_pc["0x20"])

# 15. LDC-only chain: parameter/ABI stride setup, policy = NON_IMA
res, rows, by_pc = run([
    "        /*0000*/                   LDC.64 R4, c[0x0][0x2a0] ;",
    "        /*0010*/                   IMAD.WIDE R2, R10, 0x4, R4 ;",
    "        /*0020*/                   LDG.E R8, [R2] ;",
])
check("ldc-only chain NON_IMA", by_pc["0x20"]["ima_class"] == "NON_IMA",
      by_pc["0x20"])

# 16. data load + LDC mixed chain stays IMA
res, rows, by_pc = run([
    "        /*0000*/                   LDG.E R4, [R2] ;",
    "        /*0010*/                   LDC.64 R6, c[0x0][0x2a0] ;",
    "        /*0020*/                   IMAD.WIDE R8, R4, 0x4, R6 ;",
    "        /*0030*/                   LDG.E R10, [R8] ;",
])
check("data+ldc chain IMA", by_pc["0x30"]["ima_class"] == "IMA"
      and by_pc["0x30"]["ima_role"] == "target", by_pc["0x30"])
check("data root IMA", by_pc["0x0"]["ima_class"] == "IMA"
      and by_pc["0x0"]["ima_role"] == "root", by_pc["0x0"])
check("ldc param load not root", by_pc["0x10"]["ima_role"] == "none",
      by_pc["0x10"])

# 17. indirect no-return atomic target gets an explicit IMA row
res, rows, by_pc = run([
    "        /*0000*/                   LDG.E R11, [R10] ;",
    "        /*0010*/                   IMAD.WIDE R12, R11, 0x4, R12 ;",
    "        /*0020*/                   ATOMG.E.MIN.S32.STRONG.GPU PT, R13, [R12], R6 ;",
])
check("atomg indirect target", by_pc["0x20"]["ima_class"] == "IMA"
      and by_pc["0x20"]["access_kind"] == "atomic_return", by_pc["0x20"])

print()
if FAILURES:
    print("FAILED:", FAILURES)
    sys.exit(1)
print("ALL PASS")
