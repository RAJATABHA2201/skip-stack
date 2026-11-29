# SkipStack — complete architecture (28 Nov 2026)

SkipStack is an HBM-style 3D stack for batch-1 LLM decode: **analog ReRAM crossbar dies** hold the weights (programmed
once, never moved), **DRAM dies** hold the KV cache and compute attention next to the banks, and a **base logic die**
schedules everything, exploits sparsity and reduces the crossbar results. TSVs connect the dies.

Evidence labels: **SIMULATED** (SPICE, RTL/gate-level, place-and-route, Ramulator/AttAcc), **MEASURED** (statistics of
real model checkpoints), **PUBLISHED** (numbers from papers/standards), **MODEL** (our roll-up of the above).

---

## 1. The stack

```
              ┌───────────────────────────────────────────────┐
              │  ReRAM crossbar die  (x N, weights, analog)   │  1T1R 128x128 arrays, 2-bit cells
              │  ReRAM crossbar die                           │  OU = 32 rows, 6-bit SAR per column
              │  ...                                          │  per-die partial-sum adder tree
              ├───────────────────────────────────────────────┤
              │  DRAM die (x M, KV cache + near-bank attention)│  HBM3-class banks, attention units at banks
              │  DRAM die                                     │
              ├───────────────────────────────────────────────┤
              │  Base logic die                               │  L1, L2, L3, GEMV engine, KV controller,
              │                                               │  TSV links (+ host ops, see §7)
              └───────────────────────────────────────────────┘
                 TSVs: DN (logic→ReRAM), UP (ReRAM→logic), KV (logic↔DRAM)
```

## 2. One generated token, end to end

```
 h ─► RMSNorm ─► int8 quant ─► q,k,v GEMVs (crossbars) ─► RoPE ─► KV store (TSV → DRAM)
                                                                       │
                                     attention at the DRAM banks ◄─────┘   (q down, o up over the KV TSVs)
                                                │ int8 output, feeds o_proj directly (on-die copy)
 ◄─ + residual ◄─ o GEMV ◄──────────────────────┘
 ─► RMSNorm ─► int8 quant ─► gate, up GEMVs ─► SiLU(gate)·up ─► int8 quant ─► down GEMV ─► + residual ─► next layer
 last layer ─► RMSNorm ─► lm_head GEMV (crossbars) ─► next token
```
Every GEMV: input bit planes go **down**, the crossbars convert and shift-add, partial sums come **up**, the logic die
reduces and requantizes.

## 3. ReRAM crossbar die (analog, SIMULATED in SKY130 130 nm, ngspice)

| Block | Design | Result |
|---|---|---|
| 1T1R cell | SkyWater ReRAM model + access NMOS; low-conductance 2-bit levels 3.26 MΩ / 582 k / 319 k / 220 k at 0.2 V | 7.96 µm² cell |
| Column (128 cells) | OTA clamp holds the bitline at 0.2 V, cell currents integrate on 575 fF; met4 bitline strap | 32-row OU within the 0.5 LSB budget after popcount correction |
| Wordline driver | 1.8 V | 1.36 pJ per pulse |
| Sample-and-hold | per column | 0.071 pJ per sample |
| SAR ADC | 6-bit, one per column, 3.35 mV LSB; can start at a lower bit (weight-aware code) | 2.31 pJ, 120 ns at 6 bits (7-bit version failed validation) |
| Shift-and-add | 1.2 V | 0.32 pJ per accumulate |
| Full 128×128 tile | real SmolLM2 data | simulated |
| Per-die pre-reduction | adds the partial sums of the row tiles on that die before the TSVs | modelled in the system simulation |

Mapping: int8 weights per output channel; signed → positive and negative arrays; 4 slices of 2 bits → **8 arrays per
128×128 weight tile**; inputs are bit-serial (two's complement).

## 4. Base logic die (Verilog RTL, verified, placed and routed — SIMULATED)

| Block | Function | Verification | Result (sky130hd 130 nm / asap7 7 nm) |
|---|---|---|---|
| **L3 sparse_prog** | **weight sparsity, at programming**: splits int8 weights into the 8 arrays, finds all-zero 32-row column segments, writes only non-zero ones, gives each a 3-bit ADC code (0 = skip conversion), allocates an array only when it has non-zeros | bit-exact on 4,096 real weight segments, RTL and routed netlist | 0.089 mm², 200 MHz; 1.04 nJ per segment (once) / 1163 µm² |
| **L2 bitplane_sched** (×NT) | **activation sparsity, every token**: per 32-input group, drives only the bit planes that are non-zero and within the group's two's-complement width | exact on 4,096 real activation groups | 180 pJ per group, 0.025 mm² / 4.5 pJ, 311 µm² |
| L1 psum_reduce | adds partial sums (16 per cycle), requantizes to int8 (multiply in its own pipeline stage) | bit-exact | 4.28 pJ per partial sum, 0.060 mm² |
| ld_gemv | activation buffer → NT L2s → round-robin onto the DN TSVs, pass timers (T_OU), READ, L1 | in the system run | — |
| kv_ctrl | KV store (K, V of each token), attention request (Q, GO), output buffer | in the system run | — |
| tsv_tx / tsv_rx | registered both ends, credit flow control, one beat per cycle | in the system run | — |
| SAR controller | digital SAR logic | bit-exact | 606 µm² |
| **ld_top (integrated)** | all of the above connected | full system run | 1.01 mm² (NT=4, register buffers), **closes ~128 MHz at 130 nm**; **0.0126 mm², 200 MHz at 7 nm** |

Layouts: `docs/layout/orfs_*` (routed die images from OpenROAD).

## 5. DRAM dies (SIMULATED)

* KV-cache streaming: Ramulator 2.1 + HBM power model (HBM3/HBM4): 3.42 pJ/bit to the base die (3.29 published).
* Attention at the banks: AttAcc's PIM-Ramulator timing + published per-bit energies (Fine-Grained DRAM, MICRO'17).
* KV int8 with static per-layer scales; attention in double precision; output int8.

## 6. TSV links (RTL packet formats; energy PUBLISHED)

| Link | Packet | Bits |
|---|---|---|
| DN | PLANE (32 wordline enables + bit, sign, row tile, row group, proj) | 57 |
| DN | PROG (array id, coordinates, ADC code, 64 level bits) | 125 |
| DN | READ | 34 |
| UP | beat: 16 × 24-bit partial sums + first/last | 386 |
| KV | KV_WR / Q (32 bytes) / GO | 290 / 290 / 98 |
| KV up | attention output (32 bytes) | 263 |

Field widths: PROG/READ carry an 8-bit column tile and a 16-bit output count, so one GEMV covers at most 256 column
tiles (32,768 outputs). The compiler splits larger matrices by output columns into several GEMVs (SmolLM2's lm_head =
2 GEMVs, Llama-3's 128,256-entry vocabulary = 4), all reading the same input vector. The stimulus writer checks every
field width. The RTL runs the chunks back to back; the event simulator treats lm_head as one GEMV (all columns in
parallel, as with a 10-bit column-tile field — the intended fix, after 2 Dec).

Energy 0.5 pJ/bit (Chatterjee et al., MICRO'17); readout time at one HBM3 stack's bandwidth (1024 × 6.4 Gb/s, JEDEC).
**Finding:** without per-die pre-reduction a 70B token sends 13 Gbit of partial sums and TPOT triples; with 8 dies
pre-reducing, the TSVs add 0.2 ms and 0.7 mJ per token.

## 7. What runs where, and what is not built yet

| Function | Where | Status |
|---|---|---|
| Weight GEMVs (all projections + lm_head) | ReRAM dies + logic die | built (analog SPICE, logic RTL), verified |
| Weight sparsity (L3), activation sparsity (L2) | logic die | built, verified, laid out |
| KV store, attention | logic die controller + DRAM dies | controller RTL; DRAM behavioral + simulated timing/energy |
| RMSNorm, RoPE, SiLU, residual, per-token quantization | **host (Python) for now** | next block (vector unit) |
| Buffers | logic die | registers in RTL; SRAM macros next |
| Analog noise / mismatch | — | next: Spectre TSMC 65 nm (kit in sim/spectre/tb65) |

## 8. Verification chain

1. **Circuits**: SPICE per block (SKY130), energies from ∫V·I.
2. **Logic blocks**: RTL and routed-netlist simulation bit-exact against Python golden models on real data.
3. **Connected system** (`sim/system`): logic-die RTL + crossbar and DRAM die models + TSV links run real SmolLM2
   layers (programming → q/k/v → KV store → attention → o → MLP); **62,208 / 62,208 outputs bit-exact**.
   **Whole model** (SmolLM2-135M, all 30 layers + lm_head, 3 decode tokens): 4.2 M weight segments programmed into
   75,359 arrays, 633 GEMVs + 90 KV stores + 90 attentions, **614,016 / 614,016 GEMV outputs bit-exact, 0 attention
   mismatches**; the lm_head outputs give the same next tokens as the exact Python decode ([30237, 216, 372]).
   (`sim/system/out/system_full_ndie4.json`, 67 min in Icarus.)
   **Whole model pruned 50 %** (Wanda unstructured masks): also **614,016 / 614,016 bit-exact, 0 attention
   mismatches**. In hardware terms pruning changes little: 30.19 M vs 30.23 M segments written, the same 75,359 arrays,
   +0.8 % conversions skipped; the gain is a lower ADC code (6-bit conversions 24.2 M -> 4.3 M, mean code 4.23 -> 3.74).
   (`sim/system/out/system_full_pruned50_ndie4.json`.)
4. **Event-exact workload simulator** (`sim/system/workload_sim.py`): counts exactly the RTL's events (planes,
   conversions per ADC code, skips, array passes, TSV bits) on real models and real workloads; validated equal to the
   RTL counters on every count. Runs the papers' workloads (Llama-2-7B / Llama-3-8B on MT-Bench; Llama-3.2-1B /
   Llama-3-8B at 1024/1024 and 2048/2048).
5. **Accuracy**: whole models in the system's integer arithmetic: SmolLM2 perplexity 22.37 vs 20.85 float, TinyLlama
   9.48 vs 9.27.

## 9. Results on the papers' own models and workloads (event-exact, decode, batch 1)

`sim/system/workload_sim.py` on the real checkpoints and real prompts; per generated token. SkipStack side: event
counts exact, energies SIMULATED + PUBLISHED (TSV). Paper side: PUBLISHED, converted per generated token (DERIVED).
Table: `sim/system/out/compare_workloads.md`.

| Paper | Model, workload | Paper mJ/token | Paper ms/token | SkipStack mJ/token | SkipStack ms/token | Energy | Speed |
|---|---|---|---|---|---|---|---|
| PRIMAL | Llama-3.2-1B, 1024/1024 | 4.6 (incl. prefill) | — | 5.0 | 0.256 | 0.93× | — |
| PRIMAL | Llama-3.2-1B, 2048/2048 | 7.9 (incl. prefill) | — | 5.2 | 0.273 | 1.50× | — |
| PRIMAL | Llama-3-8B, 1024/1024 | 54.9 (decode) | 5.73 | 27.0 | 0.517 | 2.03× | 11.1× |
| PRIMAL | Llama-3-8B, 2048/2048 | 77.1 (decode) | 8.05 | 27.4 | 0.551 | 2.82× | 14.6× |
| Dong ISSCC'26 | LLaMA2-7B, MT-Bench (4 prompts × 512) | 232.8 (incl. prefill) | 56.1 | 23.1 | 0.501 | 10.1× | 112× |
| Dong ISSCC'26 | LLaMA3-8B, MT-Bench (4 prompts × 512) | 286.0 (incl. prefill) | 71.0 | 26.2 | 0.497 | 10.9× | 143× |

Caveats: PRIMAL is a 7 nm simulation; Dong is 55 nm silicon (W4A8, speculative decoding) with modelled LPDDR3, and its
per-token figure includes prefill while SkipStack's does not (the host runs prefill). CHIME's VLM workloads were not run.

What the exact counts show (all six runs):
* ADC is 54–59 % of the energy; the weight-aware code averages 4.3 bits (max 6) instead of 6.
* Activation sparsity (L2): 5.5–6.2 of 8 bit planes driven per 32-input group.
* Weight sparsity (L3): 12–13 % of column conversions skipped (all-zero segments); dense checkpoints, no pruning.
* Attention at the DRAM banks: 1–10 % of the energy; TSVs 1 %.

**Sparsity on vs off** (same hardware, same tokens; off = every array allocated, all 8 bit planes driven, every
column converted at 6 bits). Files: `sim/system/out/workload_*_nosparsity.json`.

| Model, workload | mJ/token on / off | Energy saved | ms/token on / off | Time saved |
|---|---|---|---|---|
| Llama-3.2-1B, 1024/1024 | 4.99 / 8.43 | 1.69× | 0.256 / 0.282 | 1.10× |
| Llama-3.2-1B, 2048/2048 | 5.24 / 8.69 | 1.66× | 0.273 / 0.300 | 1.10× |
| Llama-2-7B, MT-Bench | 23.1 / 44.4 | 1.92× | 0.501 / 0.571 | 1.14× |
| Llama-3-8B, 1024/1024 | 27.0 / 50.0 | 1.85× | 0.517 / 0.574 | 1.11× |
| Llama-3-8B, 2048/2048 | 27.4 / 50.6 | 1.85× | 0.551 / 0.610 | 1.11× |
| Llama-3-8B, MT-Bench | 26.2 / 49.7 | 1.90× | 0.497 / 0.557 | 1.12× |
| SmolLM2-135M, 1024/1024 | 0.68 / 1.08 | 1.59× | 0.432 / 0.501 | 1.16× |
| TinyLlama-1.1B, 1024/1024 | 3.99 / 7.04 | 1.76× | 0.335 / 0.378 | 1.13× |

The sparsity techniques give most of the energy advantage (without them, Llama-3-8B at 1024/1024 is 50.0 mJ vs
PRIMAL's 54.9). Time improves little: each pass still waits for the widest ADC code in its group, and the TSV readout
is unchanged. Pruning on top (SmolLM2/TinyLlama, Wanda 30 % / 50 % / 2:4) lowers energy only 3-9 %, through a lower
ADC code; it creates no extra all-zero segments.

**Pruned models** (WikiText-2, 1024 prompt / 1024 decode, sparsity on; perplexity = whole model in the system's
int8 numerics, 512-token windows; files `workload_<model>_wanda_*` and `system_accuracy_*`):

| Model | Pruning | Perplexity (int8 system) | mJ/token | Mean ADC code |
|---|---|---|---|---|
| SmolLM2-135M | none / 30 % / 50 % / 2:4 | 22.37 / 25.07 / 48.69 / 137.1 | 0.679 / 0.661 / 0.634 / 0.626 | 4.23 / 4.03 / 3.75 / 3.72 |
| TinyLlama-1.1B | none / 30 % / 50 % / 2:4 | 9.48 / 9.97 / 13.23 / 27.50 | 3.99 / 3.85 / 3.65 / 3.62 | 4.25 / 4.01 / 3.68 / 3.65 |

**Roll-up vs exact.** The earlier roll-up (`sim/sky130/compare_papers.py`, best design) applied Llama-2-7B activation
statistics to Llama-3-8B and predicted 16.4 mJ, 0.356 ms at 1024/1024. The exact simulation on the 8B's own
activations gives 27.0 mJ, 0.517 ms: the bit-plane saving is smaller than assumed (73 % of planes driven). The exact
numbers supersede the roll-up for these models. The 70B figures (0.150 J, 1.13 ms) are still roll-up only (a 70B
checkpoint cannot run on this machine) and should be read as optimistic by a similar margin.

## 10. Tools used (and not used)

Used: ngspice 41 + SKY130 (circuits), Icarus Verilog (RTL / gate level), Yosys + OpenROAD-flow-scripts (layout,
sky130hd and asap7), OpenSTA (power from VCD + SPEF), Ramulator 2.1 + HBM power model, AttAcc simulator,
PyTorch/Transformers (models), our Python roll-up and event simulator.
Installed but **not used for results yet**: NVSim, NeuroSim V1.5, CiMLoop, HotSpot, LLMCompass.
