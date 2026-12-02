# SkipStack: Sparsity-Aware Analog ReRAM Compute-in-Memory in a 3D Memory Stack for Single-User LLM Decoding at the Edge

**Problem and motivation.** On-device and edge assistants serve one user at a time, so every generated token must read all of a large language model's weights while doing little arithmetic per weight. This batch-1 decode is limited by memory bandwidth and energy, not by compute. GPUs and DRAM processing-in-memory accelerators recover efficiency by batching many users, which an edge device cannot do. Analog compute-in-memory (CIM) avoids moving weights at all, but its analog-to-digital converters (ADCs) usually dominate its energy.

**Architecture.** SkipStack is an HBM-style 3D stack built for batch-1 decode. ReRAM 1T1R crossbar dies hold the weights and compute matrix-vector products in place. DRAM dies hold the KV cache and compute attention at the banks. A logic die, connected through TSVs, reduces partial sums and exploits sparsity at three levels: (i) each 32-row column segment is converted only at the ADC resolution its stored weights need, (ii) all-zero weight segments are never written or converted, and (iii) each group of 32 activations is applied only for the bit planes it uses.

**Methodology.** Every number comes from simulation, with no hand-written analytical estimates: transistor-level SPICE (ngspice, SkyWater 130 nm) of the cell, column, sample-and-hold and 6-bit SAR ADC; Verilog RTL of the logic die, placed and routed with OpenROAD, with power from post-layout switching activity; Ramulator-based DRAM traffic with published bank and TSV energies; and an event-exact simulator, validated against the RTL counters, that decodes real checkpoints on real prompts (WikiText-2, MT-Bench) and counts every conversion, bit plane and TSV transfer.

**Preliminary findings.**
- Whole-model RTL simulation of SmolLM2-135M (30 layers plus LM head) matches the reference model bit-exactly on all 614,016 matrix-vector outputs and every attention result.
- The 6-bit SAR ADC reaches INL ≤ 0.13 LSB with no missing codes at 2.31 pJ per conversion; the weight-aware code averages 4.3 bits instead of 6.
- Across eight model and workload pairs, from SmolLM2-135M to Llama-3-8B, the three sparsity levels cut decode energy by 1.6–1.9× and latency by 1.10–1.16× against the same hardware with sparsity off.
- Llama-3-8B decodes at 26–27 mJ and 0.50–0.55 ms per token at the 130 nm reference node: 2.0–2.8× less energy and 11–15× lower latency than the published 7 nm PRIMAL design on its Llama-3-8B workloads (0.9–1.5× on its Llama-3.2-1B workloads), at the cost of a much larger cell-array area.
- The system's 8-bit integer numerics keep TinyLlama-1.1B's WikiText-2 perplexity at 9.48, against 9.27 in floating point.

**Ongoing work.** Transistor-level characterization of the column and ADC in a commercial 65 nm process (Spectre) is under way, followed by noise and mismatch analysis and array-area scaling, the main open challenge.

**Showcase.** An A0 poster and a laptop walk-through of the bit-exact system model decoding a small LLM, showing energy per token by block and the ADC work skipped, alongside SPICE waveforms and the routed logic-die layout. Setup: one table and one power socket; no network needed.
