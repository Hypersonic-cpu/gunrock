# Merge-path software prefetch

BFS, SSSP, and both BC traversals support NVIDIA cache prefetch instructions in
`merge_path` advance. Select `--advance=merge_path` for BFS/SSSP; BC already uses
this traversal. Existing callers and CLI defaults use `--swpf=none`.

Pass a Matrix Market (`.mtx`) or binary CSR (`.csr`) file to `--market`.
Use `csr_binary` to generate a CSR file. The optional output path defaults
to the input path with `.csr` appended.

```bash
./build-v2/bin/csr_binary graph.mtx graph.csr
./build-v2/bin/bfs --market graph.csr --src 13331 \
  --advance=merge_path --swpf=spp --swpf-target=l2 --swpf-distance=2
```

Supported algorithms are `none`, `gp`, and `spp`. Targets are `l1` and `l2`;
distances are `1`, `2`, `4`, and `8` (default `2`). The target defaults to `l2`.

The merge scheduler supplies actual edge records, skipping row boundaries and
invalid frontier entries. GP gathers up to `distance` edges, prefetches CSR
addresses, resolves destinations and weights, prefetches application state, and
consumes the group in order. SPP uses a small ring: CSR prefetch at step `i`,
destination resolution/state prefetch at `i + distance`, and the original
operation at `i + 2 * distance`. Pipeline drain handles partial groups and empty
rows. Each thread owns at most 11 merge items; large distances may have little
opportunity to overlap work on sparse rows.

Application hooks declare whether an operator uses edge weights. BFS and both
BC phases skip weight prefetches and weight loads in GP/SPP; SSSP retains them
because relaxation uses the weight. Original-loop hint and lookahead controls
apply the same rule. Generic operators without an application hook retain
weighted behavior.

`profiling/validate_swpf_weight_usage.cu` is a compile-only regression for this
policy. Its mock graph deletes both weight accessors; BFS and both BC hooks
must compile for L1/L2 targets, while static assertions require SSSP and generic
hooks to retain weighted behavior. Compile it with the benchmark CUDA flags.

`swpf/` contains the reusable PTX wrappers, policies, and application address
hooks. Read prefetches follow the cache target; atomic targets always use L2.
The actual loads and atomic operations remain in the original application
operators. SSSP source distances are not memoized: a source distance can improve
while the kernel runs. Source distance addresses also prefetch to L2 because
other edges can update them atomically. The `none` specialization retains the original serial
merge loop and omits explicit prefetch instructions and state-hook arguments.

BC validation uses a parallel, level-synchronous CPU Brandes reference with
OpenMP. It matches single-source BC, excluding the source and using the existing
0.5 scale. CPU double intermediates are compared to GPU float output using
`1e-4 + 1e-4 * max(abs(a), abs(b))`. SSSP validation uses relative tolerance
`1e-5`; BFS compares distances exactly. Validation failures exit with nonzero
status. BC benchmark repeats clear the output before each timed run, preserving
the library's API for accumulating contributions across sources. BC frontiers
grow when traversal depth exceeds the initial allocation.

Reproducible validation and measurement:

```bash
cmake --build build-v2 --target bfs sssp bc --parallel 6
python3 profiling/validate_swpf.py --suite-config profiling/swpf_suite.yaml \
  --build-bin build-v2/bin --output-dir RESULTS/validation-small
python3 profiling/validate_swpf.py --suite-config profiling/swpf_suite.yaml \
  --build-bin build-v2/bin --output-dir RESULTS/validation-large --large
python3 profiling/run_native_suite.py --suite-config profiling/swpf_suite.yaml \
  --build-bin build-v2/bin --output-dir RESULTS/native
python3 profiling/swpf_resources.py --build-bin build-v2/bin \
  --output-dir RESULTS/resources
```

The YAML specifies the CSR root and filenames, graph dimensions, source,
repeat count, and all prefetch variants. The native runner keeps every one of
10 program-reported CUDA-event algorithm timings and reports median, mean,
standard deviation, and range. Algorithm timing includes all traversal kernels,
scans/filters, and host scheduling inside `enact`; it is not an isolated main
kernel measurement. The first sample is retained without an unreported warmup.

Resource inspection uses `cuobjdump` and CUDA driver attribute/occupancy queries.
It verifies that `none` contains no explicit prefetch, collects compiled register
and local/shared-memory usage, and records theoretical occupancy. It does not
execute a profiler or collect hardware counters. Cache hit rates, DRAM traffic,
long-scoreboard stalls, eligible warps, and achieved occupancy cannot be inferred
from native timings and are not reported as measured results.

## Merge Path V2 on CUDA

BFS, SSSP and PR accept `--advance=merge_path_v2`. The default is serial
traversal with 128 threads per block, five merge items per thread and prefetch
off. A merge item can be a row boundary or an edge. PR uses its original
edge-parallel loop by default and switches to CSR graph traversal with
`--advance=merge_path_v2`. The graph path consumes edges without an output
frontier or a frontier-degree scan.

| Flag | Values and use |
|---|---|
| `--schedule` | `serial`, `gp`, `spp`, `amac`, `imv` |
| `--prefetch` | `off`, `hint`, `async_copy` |
| `--prefetch-target` | `l1` or `l2` for read hints, default `l2` |
| `--prefetch-scope` | `csr`, `state`, or `both`. Serial supports `csr` lookahead. |
| `--schedule-storage` | `reg` or `shared`. Serial uses `reg`. IMV requires `shared`. |
| `--threads-per-block` | 64, 128, 256 |
| `--items-per-thread` | 5, 8, 11, 16, 32 |
| `--group-size`, `--gp-order` | GP batch size and `split` or `interleaved` issue order |
| `--pipeline-distance`, `--spp-stages` | SPP lead and two or three stages. The distance also sets the serial CSR hint lead. |
| `--inflight` | AMAC records or IMV vector states |
| `--vector-width` | IMV subgroup width 8, 16, or 32 |

A launch supports up to eight slots per thread, including the IMV residual
slot, and up to 48 KiB of shared memory per block. The configuration is
printed and included in exported JSON. Existing `--swpf=none|gp|spp` flags
remain valid. On V2, legacy GP uses interleaved issue order and legacy SPP
uses three stages. Both use CSR plus application-state hints and retain
the requested legacy target and distance. Use one flag interface per command.

GP batches CSR loads. Group size counts actual edges per lane. Merge items
include both edges and row ends. A lane assigned five edges uses batches of
four and one with `--group-size=4`, or a single batch with
`--group-size=5`. The tuning driver compares both sizes at 64×5 and 128×5
in the register and shared layouts. Shapes with more than eight merge
items can use several GP batches. Their full-group candidates appear as
skipped in the manifest because the implementation caps live slots at eight.
GP's split issue order resolves all valid destinations before deriving
dependent state hints. SPP pipelines CSR discovery, data
loads and consumption with a bounded ring. AMAC interleaves per-record
states and refills retired slots. These policies preserve each thread's
consumption order. IMV buffers partial subgroups between merge-cursor
discovery and CSR resolution, runs several vector states and drains the
residual vector. An operator must explicitly allow edge reordering to
use IMV. SSSP reads the current source distance only when it consumes an
edge. PR can round differently when its atomic updates arrive in a
different order.

The `reg` buffer gives the compiler constant-index record selection. Check
compiled local memory and spills for the selected kernel. The `shared`
buffer stores each field as `field[slot][lane]` and omits unused BFS weights.
`async_copy` uses CUDA pipeline intrinsics to transfer 4-byte CSR fields
into shared storage for split GP. Each lane waits before reading its copy
destinations. The matched `off` configuration stages synchronous CSR
loads in the same layout. Atomic-target hints use L2 regardless of the
read-hint target. The policies adapt the GPUDB-Prefetch artifact's
slot-major staging and CUDA pipeline intrinsics to Gunrock's CSR edge
stages. Reference implementation at
[GPUDB-Prefetch 75fc452](https://github.com/DBGroup-SUSTech/GPUDB-Prefetch/tree/75fc452138e8c120467834ee9cd28b0480757399/include/join).

```bash
cmake --build build/sm86_debug --target bfs sssp pr --parallel 4
profiling/run_on_idle_a40.sh build/sm86_debug/bin/bfs \
  --market /data/Graph-Datasets/csr/roadNet-CA.csr --src 13331 \
  --advance=merge_path_v2 --schedule=gp --group-size=4 --prefetch=off --validate
profiling/run_on_idle_a40.sh build/sm86_debug/bin/pr \
  --market /data/Graph-Datasets/csr/roadNet-CA.csr --advance=merge_path_v2 \
  --schedule=gp --group-size=4 --schedule-storage=shared \
  --prefetch=async_copy --validate
```

For staged experiments, invoke `profiling/tune_swpf_v2.py --stage A` through
`--stage E` with the same new `--output-dir`. The driver uses
`profiling/swpf_suite.yaml` for the graph definitions and BFS/SSSP source IDs
and saves the exact candidate selection and dry-run plan before each stage.
It supports `--budget=screen` for a narrower scheduling search. Wrap the
whole campaign with `profiling/run_on_idle_a40.sh` to keep one GPU UUID.
`--validate=small` exercises weighted fixtures with CPU references and
`--validate=large` uses the study graphs. The driver records warmup and
measured samples separately. Run `--report` to aggregate the recorded stages.

`GUNROCK_V2_REPORT_WORK=1` adds row and edge counts for each advance call.
`profiling/profile_swpf_v2.py` aligns those counts with the CUDA kernel
trace by launch order. Native timing runs clear the variable. The CLI
exports algorithm iteration counts with each V2 run.

```bash
profiling/run_on_idle_a40.sh bash -c '
  set -e
  for stage in A B C D E; do
    python3 profiling/tune_swpf_v2.py --stage "$stage" --budget screen \
      --validate-before-timing --output-dir "$1"
  done
  python3 profiling/tune_swpf_v2.py --report --output-dir "$1"
' bash /path/to/new-results/campaign
```
