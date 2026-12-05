# SkipStack at 65 nm with the PTM predictive models (ngspice)

The circuit blocks of the SkipStack crossbar tile, re-simulated at 65 nm on this machine with the public
**Predictive Technology Model (PTM) 65 nm bulk CMOS** cards (BSIM4, Arizona State / U. Minnesota). No foundry PDK,
no licence, no lab machine. It's the open counterpart of the TSMC 65 nm Spectre kit in `sim/spectre/tb65`, which
hasn't been run.

**Evidence label:** SIMULATED with a *predictive* model. PTM is not a foundry PDK: it has no layout rules, no
corners and no mismatch statistics, and its 65 nm card behaves like a high-performance, high-leakage process
(NMOS Ioff 67 nA/um at 1.1 V). Every number from this folder must say "PTM 65 nm".

## Method: one porting rule, then the 130 nm acceptance tests

* The validated SKY130 circuits keep their topology, currents, capacitors, timing, ReRAM cell (SkyWater model),
  bitline and wordline wires, test patterns and analysis code.
* Every transistor W and L is multiplied by 65/150 (the minimum-length ratio, the factor the lab kit already uses),
  with L >= 65 nm and W >= 0.12 um. All supplies become 1.1 V (the PTM 65 nm nominal).
* Standard cells (inverters, mux2, fa, flip-flops) are the SkyWater cells' own transistor netlists, ported by the
  same rule (`models/sc_hd_ptm65.spice`, written by `port_blocks.py`).
* Junction (diffusion) areas are not given, the same as in every 130 nm netlist, so both nodes are priced with the
  same method.

Where a ported block failed its 130 nm acceptance test, it was re-designed with a sweep or a standard fix, chosen
by that block's own simulation and documented here:

| Block | 65 nm design step | Why |
|---|---|---|
| 1T1R access transistor | core NMOS, L = 130 nm, W = 0.2 um (smallest W whose top-level access drop is no worse than 130 nm's 1.25 %) | L = 2 x Lmin cuts off-state leakage of unselected rows 6x |
| Column clamp | bleed = NMOS sink only (2 units, no PMOS source), OTA L x2, picked by `run_ptm65.py tune` (INL < 0.25 LSB, lowest energy) | the straight port had 1.7 LSB error: the clamp starved at low current (the 130 nm study's finding) |
| SAR ADC comparator | evaluates for 1.5 ns before each capture edge (was the whole 7.5 ns half-cycle) | gate tunnelling through the input pair discharged the 103 fF held input by ~1.6 mV per cycle (gone when the model's gate-current terms are switched off, as a diagnostic) |
| SAR ADC V_top | DAC reset trimmed by -0.4 LSB | constant comparator kickback offset, trimmed as at 130 nm |

## Run

```
sim/ptm65/fetch_ptm65.sh                       # model card, checksum-verified
python sim/ptm65/run_ptm65.py devices          # Ion / Ioff / Vth, access leakage
python sim/ptm65/run_ptm65.py cell             # 1T1R levels, access width
python sim/ptm65/run_ptm65.py tune             # column clamp sweep
python sim/ptm65/run_ptm65.py column           # k = 32 column: linearity + energy (near/far, 12 random patterns each)
python sim/ptm65/run_ptm65.py sar --trim-lsb -0.4    # 6-bit SAR at b = 1..6 (~12 min, 8 workers)
python sim/ptm65/port_blocks.py                # wordline driver, sample-and-hold, shift-add
python sim/ptm65/run_ptm65.py leakage          # static share of the SAR / shift-add energies
python sim/ptm65/run_ptm65.py results          # out/results65_ptm.json (the lab kit's results65.json format)
python sim/system/reprice65.py sim/ptm65/out/results65_ptm.json   # -> sim/system/out/reprice65_ptm.{json,md}
```

Run with the `skipstack` conda env (ngspice 41).

## Results (2026-11-30, PTM 65 nm, 27 C)

| Block | 65 nm (PTM) | 130 nm (SKY130) | 65 nm acceptance check |
|---|---|---|---|
| Column read, k = 32, random data | 0.223 pJ | 0.399 pJ | error after one per-column calibration 0.35 LSB (budget 0.5) |
| SAR ADC, b = 1 / 2 / 3 / 4 / 5 / 6 bits | 0.310 / 0.509 / 0.742 / 1.010 / 1.325 / 1.716 pJ | 0.466 / 0.722 / 1.032 / 1.386 / 1.803 / 2.307 pJ | b = 1..5: every code centre right; b = 6: monotonic, no missing codes, INL 0.24, DNL 0.26 LSB (0.25 LSB test resolution) |
| Wordline driver, per pulse | 0.216 pJ | 1.364 pJ | far-end rise 0.07 ns |
| Sample-and-hold, per column sample | 0.042 pJ | 0.071 pJ | gain 0.851 (ideal 0.852), INL 0.02 LSB |
| Shift-add, per accumulate | 0.292 pJ | 0.321 pJ | 40 / 40 cycles exact |

Leakage is a large part of the 65 nm logic energy because PTM 65 nm leaks heavily: 0.40 pJ of the 1.72 pJ 6-bit
conversion (23 %) and 0.044 pJ of the 0.292 pJ accumulate (15 %) are static (`out/leakage65_ptm.json`). The
energies above include it. A low-power 65 nm process would remove most of it.

Re-priced workloads (`sim/system/out/reprice65_ptm.md`). The event counts are exact. Wordline driver, column,
sample-and-hold, ADC and shift-add are at 65 nm; the logic die, TSVs and DRAM attention keep their 130 nm or
published prices.

| Workload | 130 nm | 65 nm (PTM) | vs PRIMAL / Dong, energy |
|---|---|---|---|
| Llama-3-8B, 1k/1k | 27.0 mJ | 18.7 mJ | 2.03x -> 2.93x less than PRIMAL |
| Llama-3-8B, 2k/2k | 27.4 mJ | 19.2 mJ | 2.82x -> 4.02x |
| Llama-3.2-1B, 1k/1k | 5.0 mJ | 3.5 mJ | 0.93x -> 1.31x (PRIMAL's number includes its prefill) |
| Llama-2-7B, MT-Bench | 23.1 mJ | 16.2 mJ | 10.1x -> 14.4x less than Dong ISSCC'26 |

Latency per token is unchanged (0.517 ms for the 8B at 1k/1k). Sparsity on vs off still saves 1.90x at 65 nm.

Known gap: the 8:1 column mux path is slow at 65 nm (settles in 57 ns, INL 2.7 LSB through the mux). The design
point uses one ADC per column, so that path isn't priced, the same as at 130 nm.

## What is still at 130 nm or published

The logic die (L1 reduction, L2 scheduler: synthesized SkyWater standard cells, about 1 % of the energy), the TSVs
and the DRAM attention (published energies). Latency per token is unchanged: the ADC clock (15 ns) and column cycle
are kept, so a faster 65 nm clock isn't credited.
