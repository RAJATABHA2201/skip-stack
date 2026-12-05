# SkipStack: sparsity skipping in a 3D ReRAM-crossbar and DRAM stack for batch-1 LLM decode

Course project, *Advanced Memory Circuits and Systems*, IIIT Hyderabad (instructor: Prof. Priyesh Shukla).
Rajatabha Chakraborty and Lokendra Singh.

**Problem.** Pruned and sparse LLMs are full of zeros, but a compute-in-memory (CIM) array cannot skip them: it still
stores, drives and ADC-converts every one.

**SkipStack** keeps all LLM weights in analog ReRAM crossbar dies and the KV cache in DRAM dies with attention next
to the banks, in one 3D stack on a base logic die. The logic die skips only work whose result is known to be zero:

- **at load (L3):** all-zero 32-row column segments are never written, and every segment gets only the ADC bits
  its largest possible sum needs;
- **every token (L2):** input bit-planes that hold no 1s are never driven;
- **L1** adds the partial sums and re-quantises to int8.

Outputs are unchanged by skipping: the connected Verilog system matches the Python reference bit for bit.

## What is in this repository

Only the files needed to reproduce the results are tracked. They are listed in [`TRACKED_FILES.txt`](TRACKED_FILES.txt)
(an allowlist, used instead of a `.gitignore`).

| Folder | What it holds | Tools |
|---|---|---|
| `sim/sky130/` | analog blocks at 130 nm: 1T1R cell, wordline driver, column, sample-and-hold, 6-bit SAR ADC, shift-add, full 128x128 tile; activation bit-plane and weight-aware ADC statistics | ngspice-41, SkyWater SKY130 |
| `sim/ptm65/` | the same blocks re-designed at 65 nm (predictive, not a foundry kit) | ngspice, PTM 65 nm |
| `sim/spectre/` | Spectre 65 nm testbench kit (the licensed PDK is **not** included) | Spectre |
| `sim/logic/` | base logic die: RTL, testbenches, synthesis and place-and-route flow | Icarus Verilog, Yosys, OpenROAD (ORFS) |
| `sim/dram/` | KV cache reads and near-bank attention | Ramulator 2.1, AttAcc timing |
| `sim/system/` | connected system (logic die + crossbar dies + DRAM dies over TSV links), event-level workload simulator, paper comparisons | Icarus Verilog, PyTorch |
| `skipstack/`, `runs/` | Wanda / magnitude pruning, crossbar-tile statistics, perplexity | PyTorch, Hugging Face |
| `docs/` | architecture, workloads, step-by-step build guide, paper baselines, course presentation | |

Each `sim/*/out/` folder keeps the small result files (`*.json`, `*.md`) that the slides and tables are built from,
so the numbers can be checked without re-running the long simulations.

## Setup

```
conda env create -f environment/skipstack.yml       # ngspice, pruning, statistics (CPU)
conda env create -f environment/skipstack-gpu.yml   # real-model runs (CUDA 12.x)
conda env create -f environment/eda.yml             # Icarus Verilog
podman pull docker.io/openroad/orfs:26Q4-229-g64939f371   # synthesis / place-and-route
```

- SKY130 PDK: install with `volare` into `../tools/pdk` next to the repo, or set `PDK_ROOT`.
- PTM 65 nm model card: `sim/ptm65/fetch_ptm65.sh` (checks the sha256).
- Models (`HuggingFaceTB/SmolLM2-135M`, `TinyLlama-1.1B`, `unsloth/Llama-3.2-1B`, `NousResearch/Llama-2-7b-hf`,
  `NousResearch/Meta-Llama-3-8B`) and WikiText-2 download from Hugging Face on first use.

## Reproduce

Run from the repo root. The full step-by-step guide, with expected outputs, is
[`docs/SkipStack_Build_Guide.pdf`](docs/SkipStack_Build_Guide.pdf); per-folder details are in
[`sim/system/README.md`](sim/system/README.md) and [`sim/ptm65/README.md`](sim/ptm65/README.md).

1. **Analog circuits, 130 nm**
   ```
   python sim/sky130/tb_cell.py        # also tb_wldriver.py, tb_column.py, tb_shmux.py, tb_adc.py, tb_shiftadd.py
   python sim/sky130/tile_workload.py && python sim/sky130/tb_tile.py --workers 8   # 128x128 tile on real data (~7 h)
   ```
2. **Logic die** (RTL check, gate-level check, place-and-route, power)
   ```
   python sim/logic/run_psum_reduce.py      # L1
   python sim/logic/run_bitplane_sched.py   # L2
   python sim/logic/run_sparse_prog.py      # L3 and the integrated ld_top
   ```
3. **DRAM**: `python sim/dram/kv_hbm.py` and `python sim/dram/attn_pim.py`
4. **Pruning**
   ```
   python -m skipstack.prune prune --model smollm2-135m --pattern unstructured --sparsity 0.5 --eval
   python -m skipstack.tilestats runs/ && python -m skipstack.summary   # -> runs/summary.csv
   ```
5. **Connected system in Verilog** (SmolLM2-135M, all 30 layers + lm_head)
   ```
   python sim/system/ref_model.py --layers 30 --tokens 3 --eval-tokens 0
   python sim/system/run_system.py --tag _full          # ~70 min; 614,016 / 614,016 outputs match
   ```
6. **Paper workloads** (energy and time per generated token, sparsity on and off)
   ```
   python sim/system/workload_sim.py --validate         # simulator counters = RTL counters
   python sim/system/workload_sim.py --model NousResearch/Meta-Llama-3-8B --workload fixed:1024/1024
   python sim/system/workload_sim.py --model NousResearch/Llama-2-7b-hf --workload mtbench --prompts 4 --new 512
   python sim/system/compare_workloads.py               # -> sim/system/out/compare_workloads.md
   ```
7. **65 nm (PTM)**: the `run_ptm65.py` steps in `sim/ptm65/README.md`, then
   `python sim/system/reprice65.py sim/ptm65/out/results65_ptm.json`

## Evidence labels

Every number is labelled by where it comes from: **SIMULATED** (SPICE, RTL, place-and-route, Ramulator),
**MEASURED** (perplexity on real models), **PUBLISHED** (other papers' printed numbers, used only as baselines) or
**DERIVED** (simple arithmetic on the above, formula stated). 65 nm PTM results are predictive. Device noise and
variation are not simulated yet. Prefill and the non-linear operations run on the host and are not counted.

## Keeping the repository clean

```
scripts/sync_tracked.sh --check   # what would change
scripts/sync_tracked.sh           # stage exactly the files in TRACKED_FILES.txt, untrack the rest
```

To track a new file, add a line to `TRACKED_FILES.txt` and run the script. The script also installs a pre-commit
hook that refuses files outside the list, and it never tracks the licensed foundry PDK.
