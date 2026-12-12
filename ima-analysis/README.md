# Gunrock offline IMA extraction

The scripts accept either the actual CUDA cubin or an assembled PTX dump from
FlashGPU-Sim. Generated tables and disassembly are experiment artifacts.

## SASS

Run `identify_ima.py` with the BFS executable, selected cubin, kernel symbol and
architecture. It hashes the actual ELF `.text.<symbol>` bytes for each table
image and records the full cubin digest separately in the manifest. The SASS
analyzer emits per-kernel DAGs, unresolved cases and instruction evidence.

```bash
python3 -B test_identify_ima.py
python3 -B identify_ima.py --binary ../build/sm90_sim/bin/bfs \
  --cubin raw/bfs.1.sm_90.cubin --arch sm_90 --kernel '<mangled symbol>' \
  --raw-dir raw --out-dir verified-sass
```

## PTX

Generate a fresh dump with `-gpgpu_ima_dump_kernel_pcs 1`. The simulator reports
an `IMA_IMAGE` identity and resolved `IMA_EDGE` branch targets alongside each
image's instructions. The analyzer follows reachable blocks and merges reaching
definitions at joins. Unsupported control flow yields UNKNOWN. Set
`--evidence-out` to preserve the address-dependence graph and unresolved cases
for each analyzed image. Older dumps lack image identity and cannot produce a
verified table.

```bash
python3 -B test_identify_ima_ptx.py
python3 -B identify_ima_ptx.py --dump /path/to/stdout.log \
  --kernel '<mangled symbol>' --binary ../build/sm90_sim/bin/bfs \
  --table-out ima_pc_table_ptx.csv --report-out ima_manifest_ptx.json \
  --evidence-out ima_ptx_dags.jsonl
```

Use one `--kernel` argument per symbol. Pass the generated CSV and manifest
together to FlashGPU-Sim.
