# Merge Path V2 specialization

The default `--advance=merge_path_v2` launches the original kernel from
`10cfca3d49da8ea7b7a7e41e521b1fcc428db33c`. It uses 128 threads per block and
five merge items per thread. A merge item is an edge or a row boundary.
`--swpf=none` also selects this kernel with the default geometry.

`--advance=merge_path_v2_optimized` selects the corrected traversal.
Its default policy is serial with explicit prefetch off. GP, SPP, AMAC, IMV,
and serial CSR lookahead use the same corrected merge cursor in
`merge_path_v2_optimized.hxx`. The historical PageRank default
remains edge-parallel unless `--advance=merge_path_v2` is supplied.

```bash
cmake --build build/sm86_debug --target bfs sssp pr --parallel 8
cmake --build build/sm90_sim --parallel 12

build/sm86_debug/bin/bfs --list-v2-configurations
profiling/run_on_idle_a40.sh build/sm86_debug/bin/bfs \
  --market /data/Graph-Datasets/csr/roadNet-CA.csr --src 13331 \
  --advance=merge_path_v2 --validate
profiling/run_on_idle_a40.sh build/sm86_debug/bin/sssp \
  --market /data/Graph-Datasets/csr/soc-orkut.csr --src 13331 \
  --advance=merge_path_v2_optimized --schedule=gp --group-size=5 \
  --schedule-storage=shared --prefetch=async_copy --validate
profiling/run_on_idle_a40.sh build/sm86_debug/bin/pr \
  --market /data/Graph-Datasets/csr/indochina-2004.csr \
  --advance=merge_path_v2_optimized --schedule=spp --spp-stages=2 \
  --threads-per-block=128 --items-per-thread=8 --pipeline-distance=5 \
  --prefetch=off --validate
```

## Compiled configurations

The default roster in `swpf/v2_configurations.inc` has 34 specialized
combinations. The original kernel has its own entry point. The host resolves every CLI setting
against that roster. Each matching entry names a kernel with compile-time
geometry, policy, prefetch mechanism, cache target, scope, storage, and
policy-specific parameters. The kernel parameter list contains graph, operator,
work range, and application data. Every specialized launch uses zero dynamic
shared-memory bytes.

To use a different roster, copy the `.inc` file, select or add combinations,
and configure the build with
`-DESSENTIALS_MPV2_CONFIGURATIONS=/absolute/path/to/variants.inc`. Each line
specifies one combination. Register or shared capacity follows from the policy, including IMV's
residual slot. Shared storage is bounded by 48 KiB per block. The CLI rejects combinations absent from the
roster. Legacy GP/SPP flags can select their compiled interleaved GP and
three-stage SPP equivalents.

| Policy | Compile-time controls and behavior |
| --- | --- |
| Serial | The serial loop has an unrolled full-lane path and a short tail. The explicit-hint option uses a CSR-only lookahead. |
| GP | A group covers up to G actual edges. Discovery, CSR loads, dependent state hints, and consumption run in phases. A five-edge lane with G=4 has a four-edge batch and a one-edge batch. G=5 handles it in one batch. Full groups use unchecked retirement. CSR async copies use shared storage, with a commit and wait per batch. |
| SPP | Two stages lead consumption by D admitted edges and three stages lead by 2D. A bounded compile-time timeline covers fill, steady state, and drain. Ring positions are constant and validity tracks short streams. D=5 is included with eight merge items per thread so it can overlap work. |
| AMAC | K chains advance one CSR dependency at a time. In this fixed-length dependency graph, a pass over K slots advances every live chain to the same stage. Retirement refills a slot immediately. A per-record state switch and dynamically indexed record array would duplicate information already available from the phase and occupied prefix. |
| IMV | A subgroup of W lanes compacts divergent admissions into each of K live vectors. A residual vector holds excess admissions for the next refill. Subgroup synchronization publishes packed records and protects slot reuse. IMV requires an operator that explicitly allows reordering. |

The corrected merge cursor clamps the last diagonal to the work range.
It uses 64-bit diagonals, stages a row lookahead, and synchronizes the row
end copy before consuming it. The staged frontier prefix includes the
preceding row end, so each edge uses the same shared-memory calculation
for its row offset. A lane traverses only the merge items assigned by its
diagonal range. The last row boundary follows all valid edges and invalid
frontier entries contribute zero edges to the scan. These invariants
replace per-edge bounds and invalid-vertex branches in the optimized
cursor. The original kernel retains its original loop, frontier fill,
and shared-memory layout.

Off mode still schedules CSR demand loads. It compiles away explicit hints,
async copies, and the address calculations used only for hints. The register
storage indexes the required slots by compile-time constants. The shared
layout stores each field contiguously across lanes, omits BFS weights, and
omits the output index for PR. The application operator still loads mutable
state and performs the original atomic operations at consumption time. PR
can round differently when atomic updates arrive in a different order.

The implementations follow batch and pipeline staging from [Chen et al.](https://pdl.cmu.edu/ftp/Database/icde04.pdf), immediate chain refill from
[Kocberber et al.](https://www.vldb.org/pvldb/vol9/p252-kocberber.pdf), and
vector compaction with residual states from [Fang et al.](https://www.vldb.org/pvldb/vol13/p226-fang.pdf). The DA-MON GPU adaptation
uses hash joins and B-tree searches, whose individual lookups may take
different stages. Gunrock's merge cursor varies in the number of row
boundaries it encounters, and the load and consume stages have a fixed
dependency graph once it admits an edge. [Deng et al. slides](https://dengyangshen.netlify.app/assets/pdf/damon24slide.pdf)
[GPUDB-Prefetch reference implementation](https://github.com/DBGroup-SUSTech/GPUDB-Prefetch/tree/75fc452138e8c120467834ee9cd28b0480757399/include/join)

## SASS and native validation

The comparison uses CUDA 12.8.93, GCC 11.4.0, and Release CUDA flags
`-O3 -DNDEBUG --expt-extended-lambda --expt-relaxed-constexpr --use_fast_math`
on both reference and restored builds. The original source is an untouched
detached checkout for BFS and SSSP. The commit had no V2 PageRank route.
The PR reference adds the existing weighted PageRank callback to the original
V2 launch and uses the current CPU validator. Its launch and kernel body come
from the original header. The experiment saves the reference-only patch.

`profiling/compare_mpv2_sass.py` compares the mangled symbol, every instruction's
relative PC, mnemonic, both encoding words, and compiled resource table.
It captures the original and restored paths on both architectures. It also
exports static code size, register and local memory usage, shared memory,
explicit hint and copy counts, and branch counts. A static SASS count includes each instruction in the compiled stream once,
regardless of how often it executes on a particular graph.

`profiling/evaluate_mpv2.py` discovers the compiled roster and runs the same
candidate parameters on the current and previous binaries. The previous
binary comes from the worktree snapshot at `2e47714be`, including the tracked
edits present before this refactor. BFS and SSSP use source 13331.
Validation runs use CPU reference results for every binary and candidate.
The timing phase runs alone on the selected A40 in seeded randomized order,
with one warmup and five CUDA-event timings per configuration. Matched runtime
and specialized configurations run next to each other in randomized order.
The reported median covers the full application. In addition to advance,
it includes operations such as the frontier scan, filtering, and PR reductions.

```bash
profiling/run_on_idle_a40.sh python3 profiling/evaluate_mpv2.py \
  --original /path/to/original-build/bin \
  --original-pr /path/to/pr-reference-build/bin/pr \
  --runtime /path/to/previous-runtime-build/bin \
  --restored build/sm86_debug/bin --out /path/to/new-campaign
```

## Baseline binary comparison

All six original/restored comparisons had identical kernel symbols,
instruction encodings, kernel-relative PCs, and compiler-reported resources.
The extracted CUBIN `.text` sections also matched byte for byte.

| Architecture | App | Registers per thread | Static shared bytes | SASS bytes | Last PC |
| --- | --- | ---: | ---: | ---: | --- |
| SM86 | BFS | 18 | 2600 | 4608 | `0x11f0` |
| SM86 | SSSP | 24 | 2608 | 6272 | `0x1870` |
| SM86 | PR | 24 | 2600 | 4608 | `0x11f0` |
| SM90 | BFS | 22 | 3624 | 5376 | `0x14f0` |
| SM90 | SSSP | 22 | 3632 | 7040 | `0x1b70` |
| SM90 | PR | 22 | 3624 | 5248 | `0x1470` |

The original kernels have zero local and dynamic shared memory on both
architectures. The SM86 examples and full SM90 simulation build compiled
successfully. The SM90 check covers native machine code produced by the
simulation build configuration.

## Specialized kernel resources on SM86

The matched comparison covers 34 configurations for each of the three apps.
It holds geometry, policy, prefetch, and storage settings fixed. The mean
register count decreased from 47.7 to 33.2 per thread. Thirty previous
kernels used stack storage, with a maximum of 48 bytes per thread. All 102
specialized kernels have zero stack/local bytes and zero SASS local-memory
accesses. All 63 prefetch-off kernels contain zero explicit prefetch or async
copy instructions. All 30 hint and nine async configurations contain their
selected mechanism. Shape-specific code is larger for 84 of the 102 matched candidates.
The table reports the range across matched candidates for each app.

| App | SASS bytes, runtime → specialized | Registers per thread, runtime → specialized | Total shared bytes per CTA, runtime → specialized |
| --- | --- | --- | --- |
| BFS | 3,584–14,592 → 6,528–15,744 | 24–56 → 22–36 | 1,316–12,848 → 1,320–12,848 |
| SSSP | 3,712–16,768 → 6,912–16,512 | 26–71 → 22–48 | 1,316–15,408 → 1,328–15,408 |
| PR | 3,328–12,160 → 7,424–16,128 | 26–62 → 30–48 | 1,316–15,408 → 1,316–12,848 |

The later cursor and scheduler changes reduced the static branch count in
95 of 102 kernels compared with the first specialized implementation.
The mean decreased from 70.0 to 52.2. The previous runtime-parameterized
kernels have a mean of 40.5 static branch instructions. A loop body reused
on each iteration occupies fewer static instructions. The specialized paths
eliminate loop and stage checks from full groups and assigned merge items
even when separately emitted paths raise the static count. For BFS's
128×5 shared async GP with G=5, the static branch count is 105 in the
runtime kernel, 71 before the cursor and scheduling changes, and 35
in the final kernel.

The following files are in
`/data/kyj-simspace/Benchmarks/mpv2-specialization.s0fdYK3B/`.

- `explicit-final-sass-sm86/baseline-sass.csv` and `explicit-final-sass-sm90/baseline-sass.csv` record the baseline comparisons.
- `baseline-text-sections.json` records the CUBIN section sizes and byte hashes.
- `explicit-final-sass-sm86/resource-pairs.csv` contains the matched runtime and specialized resources, including the previous kernel's launch-time shared memory.
- `pr-reference.patch` records the experimental PR route and validator used on the reference checkout.
- `campaign/manifest.json` records the GPU, input and executable hashes, and exact roster.

## A40 correctness

All 630 workload/configuration checks passed CPU validation. This covers nine
app/graph pairs, each with the original and restored baseline, 34 matched
runtime configurations, and 34 specialized configurations. The final
campaign reran all 315 restored or specialized checks. It imported the
315 previous original or runtime checks after matching the GPU and input
manifest, executable hashes, complete command lines, and zero-error logs.
A separate build using a 96×7, three-stage SPP roster with distance 3
emitted one specialized kernel and the original 128×5 entry point.

The validation ledger is in `campaign/validation.csv`. Each row records the
exit status, reference error count, and location of the command log.

## Indochina input locality

A sample of 1,024 equally spaced windows of 640 stored edges each touched an
average of 47.1 distinct destination-state sectors on indochina-2004 and
546.7 on soc-orkut. The calculation uses four bytes per state value and
32-byte sectors. In the 128×5 PR partition, 89.0% of Indochina edges and
94.5% of Orkut edges are assigned to lanes that own five edges. Indochina
therefore has many opportunities for a five-edge group, and its more
concentrated destination IDs give explicit prefetching less independent
state traffic to overlap. The sector counts describe CSR order. GPU
cache hits and contention depend on the iterations and how the hardware
executes them. The samples and method are saved in `csr-locality.csv` and
`indochina-locality.py`.

## A40 timing results

The table reports application CUDA-event medians in milliseconds after
discarding one warmup from each of 630 runs of six samples. Original and
restored timings are application timings. In particular, the original PR
launch performs a graph-wide degree scan, while the corrected graph launcher
can read CSR offsets directly. For comparisons that hold the policy and
launch geometry fixed, use the matched runtime column in the second table.

| App | Graph | Original | Restored | Runtime serial | Specialized serial | Runtime best | Specialized best | Speedup vs original |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BFS | roadNet-CA | 201.13 | 231.72 | 259.82 | 238.26 | gp 176.26 | gp 184.07 | 1.093× |
| BFS | indochina-2004 | 81.00 | 88.55 | 64.04 | 62.95 | spp 62.98 | amac 62.76 | 1.291× |
| BFS | soc-orkut | 68.43 | 64.24 | 67.39 | 71.58 | gp 48.49 | gp 49.54 | 1.381× |
| SSSP | roadNet-CA | 41.31 | 41.03 | 34.62 | 37.64 | serial 34.25 | serial 34.29 | 1.204× |
| SSSP | indochina-2004 | 42.51 | 43.00 | 39.70 | 43.22 | serial 39.70 | spp 38.74 | 1.097× |
| SSSP | soc-orkut | 82.51 | 82.14 | 78.13 | 84.42 | gp 52.85 | gp 51.33 | 1.607× |
| PR | roadNet-CA | 7.17 | 8.54 | 4.17 | 4.12 | serial 4.09 | spp 4.06 | 1.766× |
| PR | indochina-2004 | 505.87 | 448.59 | 419.71 | 433.53 | serial 419.71 | spp 416.59 | 1.214× |
| PR | soc-orkut | 392.80 | 372.72 | 392.89 | 389.17 | gp 355.43 | gp 372.42 | 1.055× |

| App | Graph | Policy | Best specialized tuple | ms | vs matched runtime |
| --- | --- | --- | --- | ---: | ---: |
| BFS | roadNet-CA | serial | 128×8 reg, off | 208.79 | 0.957× |
| BFS | roadNet-CA | GP | 64×5 shared, G=5, async copy | 184.07 | 1.094× |
| BFS | roadNet-CA | SPP | 128×5 shared, D=2, 3 stages, off | 206.46 | 1.039× |
| BFS | roadNet-CA | AMAC | 128×5 reg, K=4, off | 187.89 | 1.094× |
| BFS | roadNet-CA | IMV | 128×5 shared, W=32, K=2, off | 193.38 | 1.102× |
| BFS | indochina-2004 | serial | 128×5 reg, off | 62.95 | 1.017× |
| BFS | indochina-2004 | GP | 128×5 reg, G=2, L2 both interleaved | 62.97 | 1.024× |
| BFS | indochina-2004 | SPP | 128×8 reg, D=5, 2 stages, off | 63.14 | 1.076× |
| BFS | indochina-2004 | AMAC | 128×5 reg, K=4, L2 state | 62.76 | 1.024× |
| BFS | indochina-2004 | IMV | 128×5 shared, W=8, K=2, off | 62.95 | 1.031× |
| BFS | soc-orkut | serial | 128×5 reg, D=2, L2 csr | 62.15 | 1.017× |
| BFS | soc-orkut | GP | 128×5 shared, G=5, L2 state | 49.54 | 1.192× |
| BFS | soc-orkut | SPP | 128×5 shared, D=2, 3 stages, off | 52.69 | 1.020× |
| BFS | soc-orkut | AMAC | 128×5 reg, K=4, off | 52.69 | 1.119× |
| BFS | soc-orkut | IMV | 128×5 shared, W=32, K=3, off | 52.72 | 1.338× |
| SSSP | roadNet-CA | serial | 128×5 reg, D=2, L2 csr | 34.29 | 1.029× |
| SSSP | roadNet-CA | GP | 128×5 shared, G=5, async copy | 34.40 | 1.094× |
| SSSP | roadNet-CA | SPP | 128×5 reg, D=2, 2 stages, off | 34.50 | 1.086× |
| SSSP | roadNet-CA | AMAC | 128×5 reg, K=2, off | 34.86 | 1.099× |
| SSSP | roadNet-CA | IMV | 128×5 shared, W=32, K=3, off | 34.92 | 1.053× |
| SSSP | indochina-2004 | serial | 128×5 reg, D=2, L2 csr | 41.61 | 1.045× |
| SSSP | indochina-2004 | GP | 128×5 reg, G=5, off | 38.83 | 1.152× |
| SSSP | indochina-2004 | SPP | 128×5 reg, D=2, 2 stages, off | 38.74 | 1.207× |
| SSSP | indochina-2004 | AMAC | 128×5 reg, K=2, off | 39.01 | 1.226× |
| SSSP | indochina-2004 | IMV | 128×5 shared, W=32, K=2, off | 44.24 | 1.086× |
| SSSP | soc-orkut | serial | 64×5 reg, off | 76.81 | 0.970× |
| SSSP | soc-orkut | GP | 128×5 shared, G=5, L2 state | 51.33 | 1.074× |
| SSSP | soc-orkut | SPP | 128×5 shared, D=2, 3 stages, off | 56.20 | 1.007× |
| SSSP | soc-orkut | AMAC | 128×5 shared, K=4, off | 56.33 | 1.110× |
| SSSP | soc-orkut | IMV | 128×5 shared, W=32, K=3, off | 56.27 | 1.374× |
| PR | roadNet-CA | serial | 128×5 reg, off | 4.12 | 1.013× |
| PR | roadNet-CA | GP | 128×5 reg, G=5, L2 state | 4.14 | 1.055× |
| PR | roadNet-CA | SPP | 128×5 reg, D=2, 3 stages, off | 4.06 | 1.053× |
| PR | roadNet-CA | AMAC | 128×5 reg, K=2, off | 4.07 | 1.076× |
| PR | roadNet-CA | IMV | 128×5 shared, W=32, K=2, off | 4.16 | 1.363× |
| PR | indochina-2004 | serial | 128×5 reg, off | 433.53 | 0.968× |
| PR | indochina-2004 | GP | 128×5 reg, G=2, off | 429.95 | 1.095× |
| PR | indochina-2004 | SPP | 128×5 reg, D=2, 3 stages, off | 416.59 | 1.132× |
| PR | indochina-2004 | AMAC | 128×5 reg, K=2, off | 433.37 | 1.157× |
| PR | indochina-2004 | IMV | 128×5 shared, W=16, K=2, off | 463.29 | 1.273× |
| PR | soc-orkut | serial | 64×5 reg, off | 378.68 | 1.003× |
| PR | soc-orkut | GP | 128×5 shared, G=4, async copy | 372.42 | 1.054× |
| PR | soc-orkut | SPP | 128×5 reg, D=2, 2 stages, off | 372.45 | 1.056× |
| PR | soc-orkut | AMAC | 128×5 reg, K=4, off | 392.12 | 1.142× |
| PR | soc-orkut | IMV | 128×5 shared, W=32, K=3, off | 407.43 | 1.380× |

Across the 306 matched workload/configuration pairs, the median of the
runtime-to-specialized time ratios is 1.042×. The specialized median is
lower in 209 pairs. Median ratios by policy are 0.993× for serial,
1.026× for GP, 1.053× for SPP, 1.083× for AMAC, and 1.159× for IMV.
This comparison holds tuning parameters fixed. It differs from comparing
each implementation's independently selected winner.

The best specialized tuples are the lowest observed medians among the 34
candidates. Their medians are within 4.8% of the best previous runtime tuple
in all nine workloads. Broad selection can favor a sample with a low median
when several configurations have overlapping distributions. The raw
warmup and five measured samples, iteration counts, and exact configurations
are recorded in `campaign/timing.csv`. `campaign/best-by-policy.csv` contains
all 90 policy winners for the runtime and specialized binaries.

RoadNet-CA BFS illustrates the difference between kernel time and end-to-end
timing. The follow-up traces measured 5.138 ms across 597 original advance
launches and 5.146 ms across 597 restored advance launches. Scan time was
6.499 ms and 6.476 ms respectively. Across six warmed samples from three
fresh processes per binary, application times ranged from 176.97 to
230.38 ms for the original and from 189.35 to 417.64 ms for the restored
build. The two traces differ by 0.008 ms for advance and 0.023 ms for scan. The raw data is in `roadnet-baseline-kernels/summary.csv` and
`baseline-timing-repeat/samples.csv`.

### Interpreting the soc-orkut speedups

The earlier BFS result of 1.29× divides the 65.29 ms serial V2 time with
prefetch off by 50.60 ms with async GP. Its matched synchronous GP control
took 55.85 ms, giving 1.10× for changing only the prefetch mechanism. The
two baselines answer different questions. [Earlier A40 report](../../software-opt-v2.6KvHsc/verified-20261214T151609Z/results.md)

| App | Specialized best (ms) | Speedup vs specialized 128×5 serial off | Speedup vs specialized best off | Speedup vs previous runtime best |
| --- | ---: | ---: | ---: | ---: |
| BFS | 49.54 | 1.445× | 1.021× | 0.979× |
| SSSP | 51.33 | 1.645× | 1.055× | 1.030× |
| PR | 372.42 | 1.045× | 1.000× | 0.954× |

The within-configuration comparison for 128×5 split GP with five edges
per group and shared async copy runs from 48.49 to 50.58 ms for BFS,
52.85 to 53.19 ms for SSSP, and 355.43 to 375.24 ms for PR. All three
apps retain their iteration counts. This tuple uses fewer registers and
has fewer static branch instructions after specialization. The
measurements establish an end-to-end regression for this tuple. They
leave the device-level cause unresolved. PR's five warmed timings have
overlapping ranges between the two binaries.

### Indochina

| App | Runtime time for the selected tuple | Specialized time for the same tuple | Best previous runtime time | Best specialized time |
| --- | ---: | ---: | ---: | ---: |
| BFS | 64.29 | 62.76 | 62.98 | 62.76 |
| SSSP | 46.75 | 38.74 | 39.70 | 38.74 |
| PR | 471.70 | 416.59 | 419.71 | 416.59 |

The specialized SPP tuples reduce elapsed time by 17.1% for SSSP and
11.7% for PR at the same settings. The previous runtime serial path
already ran close to the specialized winners. Relative to the previous
best per application, the speedups are 1.004×, 1.025×, and 1.007× for
BFS, SSSP, and PR respectively. The winning SSSP and PR tuples use
prefetch off. PR's 3.12 ms difference between the best medians is
within the observed repeat spread. Compile-time specialization improves
some schedules materially, while changing the best available time
only slightly for this input.

The Indochina CUDA trace separates advance from the other kernels. Each row
below sums the advance kernel durations from one profiled run. The shared
async GP tuple is split-order 128×5 with G=5. All three apps took longer
in that mode than in the corresponding serial traversal. The new code's
elimination of spills and dispatch work cannot remove the CSR staging,
commit/wait, and shared reads that this configuration requires.

| App | Runtime serial | Specialized serial | Runtime async GP | Specialized async GP |
| --- | ---: | ---: | ---: | ---: |
| BFS | 15.55 ms | 15.41 ms | 20.17 ms | 20.35 ms |
| SSSP | 27.06 ms | 27.71 ms | 35.43 ms | 34.83 ms |
| PR | 367.57 ms | 367.39 ms | 466.83 ms | 480.14 ms |

The trace CSV is `indochina-kernels/summary.csv`. These are kernel duration
sums from a separate Nsight Systems capture. The campaign medians come
from uninstrumented runs. Hardware cache and stall counters were outside
this comparison.

## Additional boundary checks

Compute Sanitizer found zero errors in memcheck for corrected serial BFS
and two-stage SPP SSSP with distance 5. Racecheck found zero hazards in
shared async GP SSSP and packed IMV PR. Synccheck passed for PR's width-16
IMV with L2 state hints. The weighted multi-tile fixture passes CPU
validation in all five runs and in the custom 96×7 SPP build. An exhaustive
host cursor check tested 3,900 row-degree sequences at 15 tile geometries
and visited each edge exactly once. See `cuda-sanitizer/`,
`explicit-custom-roster.json`, and `check-cursor.log`.

The SM90 simulation build was verified at compile and disassembly time.
Native correctness and performance numbers in this report are from the A40.
