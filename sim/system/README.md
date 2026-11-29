# SkipStack connected system

The base logic die, the ReRAM crossbar dies and the DRAM dies, joined by TSV links. One simulation runs real
SmolLM2-135M layers end to end: weights are programmed once, then each token runs q/k/v → KV store → attention in
DRAM → o_proj → gate/up → down. Every result is checked bit-exact against a Python reference.

```
 host (non-linear ops: RMSNorm, RoPE, SiLU, residual, per-token int8 quantization)
   |
   v
 +---------------------------- base logic die (RTL, sim/logic/rtl) ----------------------------+
 |  sparse_prog (L3)      weight sparsity, at programming: per 32-row column segment, 8 arrays  |
 |                        (sign x 2-bit slice); zero segments not written, ADC code per segment |
 |                        (0 = skip the conversion), arrays allocated only when non-zero        |
 |  ld_gemv               activation buffer -> NT x bitplane_sched (L2, activation sparsity:    |
 |                        only needed bit planes) -> round-robin onto the down-link; READ ->    |
 |                        psum_reduce (L1: final reduce + requantize)                           |
 |  kv_ctrl               KV store (K, V of the new token) and attention request (Q, GO)       |
 |  copy engine           attention output -> activation buffer (feeds o_proj directly)        |
 +----------+------------------------------+------------------------------+---------------------+
            | DN TSVs (128 b)              ^ UP TSVs (16 x 24 b + 2)       | KV TSVs (290 b / 263 b)
            v                              |                              v
 +---------------------- ReRAM crossbar dies (models/xbar_die.v) --+   +-- DRAM dies (models/dram_die.v) --+
 |  1T1R 128x128 arrays, 2-bit cells, OU = 32 rows, ideal column  |   | KV cache int8, attention at the    |
 |  sum, SAR with per-segment code (skip if 0), shift-and-add,    |   | banks (q.k, softmax, p.v), output  |
 |  per-die pre-reduction of the row tiles' partial sums          |   | int8                               |
 +----------------------------------------------------------------+   +------------------------------------+
```

All TSV links use `tsv_tx` / `tsv_rx` (sim/logic/rtl/tsv_link.v): registered at both ends, credit flow control.

| Piece | What it is | Evidence |
|---|---|---|
| sparse_prog, ld_gemv, kv_ctrl, tsv_link, ld_top, bitplane_sched, psum_reduce | synthesizable Verilog | SIMULATED (Icarus); placed and routed with ORFS (sky130hd, asap7) |
| xbar_die | bit-true behavioral model of the crossbar dies (analog part characterized in SPICE, sim/sky130) | functional model |
| dram_die | behavioral KV cache + near-bank attention (timing/energy from Ramulator/AttAcc, sim/dram) | functional model |
| host ops | in the Python reference (`ref_model.py`), entered through the buffer ports | not hardware yet |

## Packets

| Link | Packet | Bits | Fields |
|---|---|---|---|
| DN | PLANE | 57 | op, proj, row tile, row group, bit, sign plane, last, 32 wordline enables |
| DN | PROG | 125 | op, physical array (20 bits), proj, row tile, col tile, sign, slice, row group, column, ADC code, 64 level bits |

Column tile is 8 bits and the READ output count 16 bits: one GEMV covers at most 256 column tiles (32,768 outputs); `write_stim` splits lm_head by columns and asserts every field width.
| DN | READ | 34 | op, proj, row tiles, outputs |
| UP | beat | 2 + 16 x 24 | first, last, partial sums (one per pre-reducing die, or one per row tile) |
| KV down | KV_WR / Q / GO | 290 / 290 / 98 | op, K or V, layer, head, position, chunk, 32 bytes (GO: query scale) |
| KV up | beat | 263 | head, chunk, 32 bytes of attention output |

## Run

```
python sim/system/ref_model.py --layers 2 --tokens 6 --eval-tokens 4096   # stimulus + whole-model accuracy
python sim/system/run_system.py --ndie 4                                   # connected simulation (~10 min)
python sim/system/tsv_traffic.py                                           # validate traffic formula, 70B table
python sim/logic/run_sparse_prog.py                                        # L3 block + ld_top place-and-route
python sim/system/ref_model.py --layers 30 --tokens 3 --eval-tokens 0     # whole model + lm_head stimulus
python sim/system/run_system.py --tag _full                               # whole-model RTL run (~70 min, ~2 GB)
MALLOC_MMAP_THRESHOLD_=1048576 MALLOC_ARENA_MAX=4 \
  python sim/system/workload_sim.py --model NousResearch/Meta-Llama-3-8B --workload mtbench --prompts 4 --new 512
python sim/system/compare_workloads.py                                    # paper table
```
Use the `skipstack-gpu` conda env for `ref_model.py` (working torch/transformers) and `skipstack` for the rest.

## Results (2026-11-28)

| What | Result |
|---|---|
| Connected run, SmolLM2-135M layers 0-1, 6 decode tokens | 62,208 / 62,208 GEMV outputs bit-exact (accumulator and int8), every attention output byte exact; with and without per-die pre-reduction |
| **Whole model**, SmolLM2-135M 30 layers + lm_head (2 column chunks), 3 decode tokens | 75,359 arrays programmed from 4.2 M segments; 633 GEMVs, 90 KV stores, 90 attentions; **614,016 / 614,016 GEMV outputs bit-exact, 0 attention mismatches**; next tokens [30237, 216, 372] = exact decode (67 min) |
| Papers' workloads (event-exact, `workload_sim.py`) | see `out/compare_workloads.md`: Llama-3.2-1B and Llama-3-8B at 1024/1024 and 2048/2048 (PRIMAL); Llama-2-7B and Llama-3-8B on MT-Bench (Dong) |
| Weight sparsity at programming (L3) | 221,184 segments -> 1,632,147 of 1,769,472 array-segments written (7.8 % all-zero, never written); 4,000 arrays |
| ADC conversions skipped (code 0) | 13.3 % (includes padded columns of SmolLM2's 576 / 192 widths; Llama-2-7B, no padding: 11.7 %) |
| Activation sparsity (L2) | 5.5 bit planes per 32-input group instead of 8 (these tokens and layers) |
| TSV traffic formula (roll-up) vs RTL link counters | identical on all four links |
| Whole model, system numerics vs float (WikiText-2 perplexity) | SmolLM2-135M 22.37 vs 20.85 (4096 tokens, 88 % top-1 agreement); TinyLlama-1.1B 9.48 vs 9.27 (2048 tokens, 94 %) |
| sparse_prog layout (with input register stage) | sky130hd 0.089 mm2, 200 MHz met (3.1 ns slack), 1.04 nJ per segment (once, at programming); asap7 1163 um2, 28 pJ per segment; 8.5 cycles per segment |
| psum_reduce (L1) with its multiply in its own stage | sky130hd 4.28 pJ per partial sum (was 4.04), 3.2 ns slack at 200 MHz |
| ld_top, integrated logic die (NT = 4, register buffers) | asap7: 0.0126 mm2, 200 MHz met (2.2 ns slack). sky130hd: 1.01 mm2, 200 MHz MISSED by 2.8 ns (closes ~128 MHz): every block alone meets 200 MHz with ~3 ns slack; integrated, wires and fanout cost 1-3 ns in all of them |

Llama-3.1-70B per token (roll-up, sim/system/tsv_traffic.py): without pre-reduction the partial sums are 13.1 Gbit
and add 2.0 ms to TPOT; with 4 / 8 / 16 pre-reducing dies 0.67 / 1.33 / 2.64 Gbit, +0.10 / 0.20 / 0.40 ms and
0.4 / 0.7 / 1.3 mJ. The plane down-link (41 Mbit) and the KV store (1.5 Mbit) are small.

## Not built yet

RMSNorm, RoPE, SiLU, residual adds and per-token quantization on the logic die (the host does them now); SRAM macros for the buffers (registers
in the RTL); the TSV electrical model (energy uses the published 0.5 pJ/bit); analog non-idealities in the crossbar
model (ideal column sums); timing of the DRAM-die attention inside this simulation (taken from the AttAcc runs).
