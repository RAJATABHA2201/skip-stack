# Closest published works: benchmark extraction

Compiled 2026-11-27. These are the published numbers we will reproduce workloads against: J/token, TPOT, tok/s, tok/s/W, tok/s/mm², area and capacity.

**Rules used in this file**
- Every number is what the paper prints, with its location: Table / Fig. / Section, plus a line number in our pdftotext copy. Line numbers are written `L<n>`.
- Anything computed by us, or read off a plot, is marked **DERIVED** with its formula.
- **Evidence labels:**
  - **SILICON**: measured on fabricated hardware.
  - **SIM**: simulated or modelled; the tool is named.
  - **MIXED**: some numbers are SILICON and some are SIM.
- **Paper copies:** downloaded PDFs and text are in `/home/rajatabha/SkipStack/tools/dl/papers/<shortname>/`.
  - Raptor is the exception: it is in `/home/rajatabha/SkipStack/tools/dl/raptor/raptor.txt`.
  - Raptor figure digitisations are in `docs/references/raptor_digitized/`.

**Fetch status**

| Work | Status |
|---|---|
| Raptor | Fetched (local) |
| AttAcc | Fetched. Copy taken from a third-party mirror of the ACM PDF; title, authors and the ASPLOS'24 header were checked. |
| NeuPIMs, Duplex, H2-LLM, Stratum, Tri-Stack-PIM, TokenStack, CHIME, ThAME, HeTraX, ReXpert, PRIMAL, HALO | Fetched |
| Dong ISSCC'26 | Fetched. The spec tables are images, read from renders of page 3: `isscc26_dong/fig6top-3.png`, `fig6cmp-3.png`, `fig7spec-3.png`, `fig6foot-3.png`. |
| Samsung HBM-PIM, ISCA'21 paper | **NOT fetched.** Closed access; OpenAlex reports no open copy. Used instead: Samsung's Hot Chips 2023 slides `hbmpim/hc35_samsung_pim_pnm.pdf`, which hold the LLM evaluations on real MI100-PIM GPUs. |
| IBM 3D-AIMC MoE (Büchel et al., Nat. Comput. Sci. 2025) | **Full text NOT fetched** (paywalled, no preprint). Used instead: the abstract and figure titles from the Nature landing page, the simulator README, and the authors' Zenodo source data (doi 10.5281/zenodo.14146703). The source data is a set of torch pickles, read by disassembly only, without executing them. |
| H3DAtten (TVLSI 2023) | **NOT fetched.** IEEE paywall; no preprint or open copy found. |

---

## 1. Summary table

**Abbreviations:**
- "b1-Llama?" asks whether the setup is directly comparable to batch-1 dense decode of a Llama-class model.
- W/KV/A means weight / KV-cache / activation precision.
- Ctx is input/output length in tokens.

| # | Work (venue) | Evidence | Models | W/KV/A | Ctx (in/out) | Batch | Phase | Hardware | Key absolute numbers (location) | Key normalised numbers | Baselines | b1-Llama? |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **Raptor** (ISCA'26) | MIXED. DRAM energy, bandwidth, latency and refresh are SILICON. tok/s and TPOT are SIM (bandwidth/capacity parameter model; tool not named). | Llama-3.1-70B; DeepSeek-V3 671B; Kimi K2 1T; GPT-OSS 20B/120B; Whisper; Canary-1B | 8-bit weights and KV in the §I sizing example; evaluation precision not stated | 4K (Fig 14), 64K (Fig 18) | swept from 1; 32 is the "practical operating point" | decode only | TSMC N4P logic F2F on a 3D-DRAM die; 4 chiplets/MCM; 2-4 MCM/card; per card 100 TB/s, 32 GB, 10 PFLOPS (Table III); 422 W/MCM; LPDDR5X 128 GB/MCM as second tier | 0.376 pJ/bit (stream-flip), 0.455 pJ/bit worst case (Fig 10); ~105 TB/s/card, ~2.5 ns (Fig 9). No printed tok/s. **DERIVED** (digitised): Llama-70B 4K at b=1 has TPOT ≈ 0.34 ms and 736 tok/s/card | 9.96× lower TPOT, 4.71× tok/s/card vs HBM; 2.44× vs SRAM | same XPU with HBM (18 TB/s, 192 GB) or SRAM (150 TB/s, 4 GB); H2-LLM; Stratum | Partly. Batch 1 exists only as a plot point; no J/token. |
| 2 | **Samsung HBM-PIM / Aquabolt-XL** (ISCA'21; LLM evals at Hot Chips 2023) | SILICON (real MI100-PIM GPUs; vendor slides) | GPT-J 6B; T5-large MoE | FP16 PIM | 32 / 64 and 32 / 256 | not stated | end-to-end generation | MI100-PIM: 24 GB (4 cubes), 4.9 TFLOPS PIM, 184.6 TFLOPS FP16 GPU; 96-GPU cluster, 2.25 TB | none per token | GPT-J: 1.79× / 2.24× energy efficiency, 2.16× / 2.33× speed-up | MI100 with plain HBM | No |
| 3 | **AttAcc** (ASPLOS'24) | SIM (Ramulator-based in-house; ASAP7; FinCACTI) | LLAMA-65B; GPT-3 175B; MT-NLG 530B | FP16 (INT8 for MT-NLG) | Lin, Lout ∈ {128, 2048} | maximum allowed by capacity or SLO | both (Gen-stage attention on PIM) | DGX A100 + 40 HBM3-PIM stacks: 1,280 GB, 242 TB/s internal; 13.12 mm² per DRAM die (10.84%) | DGX_Base energy per output token (Fig 15): LLAMA-65B 84 to 412 mJ; GPT-3 232 to 1278 mJ | up to 2.81× performance, 2.67× energy efficiency | DGX_Base, DGX_Large, 2×DGX | No (large batch, MHA) |
| 4 | **NeuPIMs** (ASPLOS'24) | SIM (ONNXim + DRAMsim3; CACTI 7). GPU baseline measured. | GPT3-7B/13B/30B/175B | not stated | ShareGPT 80/296; Alpaca 12/56 (means) | 64-512 | batched generation | NPU (8× 128×128 SA) + 32 GB HBM-PIM with dual row buffers (+3.11% area) | power 364.1 vs 634.8 mW (Table 5) | 3× / 2.4× / 1.6× vs GPU / NPU / NPU+PIM; ~25% energy reduction | A100; NPU; NPU+PIM; TransPIM | No |
| 5 | **Duplex** (MICRO'24) | SIM (Ramulator-based; ASAP7; FinCACTI) | Mixtral 47B; GLaM 143B; Grok1 314B; OPT-66B; Llama3-70B | FP16 weights | 256-4096 | 32 / 64 / 128; continuous batching | both | H100-class xPU + Logic-PIM HBM3, 80 GB (16 GB/stack); 4× HBM3 bandwidth; 21.3 TFLOPS/stack; 17.80 mm²/stack | none | up to 2.67× throughput, −42.0% energy vs GPU | H100; 2×H100; Bank-PIM | Partly (Llama3-70B only at b ≥ 32) |
| 6 | **H2-LLM** (ISCA'25) | SIM (Ramulator2 + Tileflow; hybrid-bonding parameters from a tape-out) | OPT-6.7B; LLaMA3-8B; PaLM-8B | FP16 | dataset means 157/67, 783/209, 1886/97, 1971/17 | 1 / 4 / 16 | both (energy reported for decode) | edge processor + LPDDR5-6400 (8 ch) + hybrid-bonded NMP; HB I/O 0.88 pJ/bit vs LPDDR5 7.0 pJ/bit | energy constants only | 2.72× speed-up, 1.48× energy efficiency (geomean) | CP; ID-NMP (LPDDR5-PIM); ID-NMP+ (AiM-like) | Partly (b=1 LLaMA3-8B, normalised only) |
| 7 | **Stratum** (MICRO'25) | SIM (SEMulator3D, NeuroSim, ASAP7, FinCACTI, HotSpot, in-house). GPUs measured. | OLMoE-1B-7B; Mixtral-8×7B; Qwen2.5-32B (dense); Llama-4-Scout 109B | FP16 | Lin = Lout, 512-8192 | dynamic; 32-128 sweep | decode | Mono3D DRAM: 1024 layers, 32 GB/chip, 0.429 pJ/bit; 7 nm logic die 128 TFLOPS, 43 W; peak 144.53 W/stack; Stratum-L = H100 + 6 chips | 144.53 W/stack peak | 4.48-8.29× decode throughput; up to 2.74-7.66× tok/J vs GPU | A6000; 2× and 4× H100; Duplex | No |
| 8 | **Tri-Stack-PIM** (ICCAD'26) | SIM (Ramulator2; ASAP7 / NanGate45; FinCACTI; HotSpot-7) | OPT-6.7B; LLaMA3-8B; PaLM-8B | FP16 compute | (128,64), (512,256), (1024,64), (1024,16) | 1, 4, 8, 16, 32 | decode attention only | DRAM die + 45 nm buffer die + 7 nm base die (SIMD, 1.3 GHz) | 11.97 W per stack at full load | attention 4.95× / 2.57× / 1.68× vs GPU / AttAcc / H2-LLM | edge GPU; AttAcc; H2-LLM | Partly (attention only) |
| 9 | **TokenStack** (arXiv 2605.05639) | SIM (AttAcc frontend + Ramulator2; CACTI 7) | Qwen3-4B; Qwen3-32B; Devstral2-123B; GPT-175B | W16A16; KV FP16 hot, K8V4 cold | production traces 914/91 to 4766/3644 | continuous batching (QPS sweep) | both | DGX-A100 (8 GPUs, 5 stacks each); +1.53 mm² base-die logic | none | 1.62× throughput, 1.70× SLO capacity; −47% / −30% energy per token vs AttAcc | Full-GPU; Uniform-PIM; AttAcc; Duplex | No |
| 10 | **CHIME** (DATE'26; text names no venue) | SIM (in-house + NeuroSim; DC 40 nm scaled to 7 nm) | FastVLM 0.6B/1.7B; MobileVLM 1.7B/3B | FP16, digital | 1 image + 128 text in / 488 out | "small-batch" | end-to-end | M3D DRAM chiplet (KV + attention) + M3D RRAM chiplet (2 GB, 512 GB/s; weights); UCIe; logic dies 28.71 + 24.85 mm²; 2 W | 233-533 tok/s; 116.5-266.5 tok/J; 4.35-9.95 tok/s/mm² (Table V) | ~41× speed, ~185× energy vs Jetson Orin NX | Jetson Orin NX; FACIL; DRAM-only | Partly (closest architecture; tiny VLMs) |
| 11 | **ThAME** (arXiv 2607.17074; text names no venue) | SIM (SCALE-Sim, NeuroSim-FeFET, BookSim2, HotSpot). GPU/TPU via vLLM. | DeepSeek-MoE 16B; OLMoE; Qwen1.5-MoE; Qwen3-30B-MoE; Llama3-8B dense | 16-bit fixed point | 128 / 512-4096 | 32 (sweep 1-64) | both | 2 FeFET-NAND chiplets (64 GB) + 2 HBM-PNM chiplets + TPU v6e host on an interposer | Qwen1.5-MoE at B=32: TBT 2.17-2.22 ms; ~6.7 mJ/token; 147.47 tok/s/W; 184.33 tok/s/kW/mm² (Tables VI, VII) | up to 10.2× / 15.7× TBT vs Stratum / H3D-T | Stratum; H3D-T; A100; TPU v6e | No (MoE, B=32) |
| 12 | **HeTraX** (ISLPED'24) | SIM (NeuroSim, AccelWattch, BookSim2, HotSpot) | BERT-Tiny/Base/Large; BART-Base/Large | 16-bit; ReRAM 2 b/cell; 8-bit ADC | sequence 64 / 512 / 2048 | not stated | full forward | 4-tier 3D: 3 GPU-SM tiers + 1 ReRAM tier (32 nm); DRAM below | none | up to 5.6× speed-up, 14.5× EDP | HAIMA; TransPIM | No |
| 13 | **ReXpert** (arXiv 2608.13962) | SIM (calibrated roofline, BookSim2+DSENT, 12 nm RTL). Routing traces measured on H20. | Qwen3.5-35B-A3B; Qwen3.5-397B-A17B; GLM-5.2 | FP8 / MXFP8 weights | 4K, 32K | 8, 64, 128, 205 | decode, MoE FFN pool only | 12 nm 400 mm² die: 1.25 GiB ReRAM, 16.4 TB/s, 128 TFLOPS FP8, ~47 W; 25 dies for the 35B model | 1.93 µs/token FFN pool at B=8; 66 µJ/token weight movement; ReRAM read 0.20 pJ/B | 9.5× / 75.6× FFN-pool latency vs H20 / H100 | H20; H100/H800 pools | No |
| 14 | **PRIMAL** (arXiv 2601.13628) | SIM (cycle-accurate; DC/Innovus; CACTI) | Llama-3.2-1B; Llama-3-8B; Llama-2-13B (+ LoRA rank 8) | not stated | 1024/1024, 2048/2048 | **1** | both | 7 nm compute-tile chiplet, 227.5 mm²; 32×32 PEs with RRAM-ACIM 256×256 + SRAM-DCIM; KV in on-chip SRAM | Llama-3-8B: 308.76 / 221.37 tok/s; 32.23 / 23.11 tok/J; ITL 5.726 / 8.052 ms; 9.58 W (Tables II, III) | 1.5× throughput, 25× tok/J vs H100 (13B) | H100 | **Yes** (closest) |
| 15 | **HALO** (arXiv 2510.02675) | SIM (AttAcc simulator extended; COMET; Genus 65 nm scaled to 7 nm) | LLaMA-2-7B; Qwen3-8B | 8-bit in-DRAM multipliers; 7-bit ADC | Lin 128-8192 × Lout 128 / 2048 | **1** (sweep 1-64) | both (prefill on analog CiM, decode in DRAM) | HBM3 80 GB (5 stacks) with in-bank 8-bit MACs + 8T-SRAM analog CiM on the interposer | figure only | 18× / 2.5× vs AttAcc / CENT; decode 34× vs AttAcc; energy 2× / 1.8× lower | AttAcc; CENT (re-mapped) | Partly (b=1 LLaMA-2-7B; normalised) |
| 16 | **IBM 3D-AIMC MoE** (Nat. Comput. Sci. 2025) | SIM (3D-SiM). Full text paywalled. | GPT-2 0.40B / 0.84B / 1.64B; Megatron 1.29B; MoE 7.44B / 26.3B (source data) | n/a | prompt 64 → 72 (source data) | 4 sequences (source data) | generation | abstract 3D NVM AIMC: tiles of 256 tiers × 512×512 | raw totals only, e.g. MoE-base 10.95 ms, 24.87 mJ (source data) | vs A100 in Fig 4 (not read) | A100 | No |
| 17 | **H3DAtten** (TVLSI'23) | NOT FETCHED | — | — | — | — | — | — | — | — | — | — |
| 18 | **Dong et al., ISSCC'26 31.1** (arXiv 2605.09375) | SILICON chip (55 nm) + modelled LPDDR3 (120 pJ/B) for the system figure | target Vicuna-1B, LLaMA2-7B, LLaMA3-8B; drafts LLaMA-160M / 296M | target W4A8; draft W4A8 BVQ (2 bit/value) | MT-Bench: mean 454 prefill / 512 decode | 1 (speculative decoding) | both | 55 nm logic die 55.98 mm² + 4 ReRAM dies (8 MB, 25.6 GB/s); 4-chip system on LPDDR3 | LLaMA2-7B 17.82 tok/s, 123.41 mJ/token; LLaMA3-8B 14.08 tok/s, 151.59 mJ/token (Fig 31.1.6) | 4.46-7.17× speed-up, 3.74-4.85× energy vs BF16 speculative decoding | 5 edge LLM chips (VLSI'25, ISSCC'25/'24) | Partly (measured b=1 Llama, but speculative decoding and W4; ReRAM holds only draft codebooks) |

**Where absolute numbers exist:**
- Absolute per-token numbers are printed only by:
  - PRIMAL
  - CHIME
  - ThAME
  - ReXpert (pool-level only)
  - Dong ISSCC'26
  - AttAcc (baseline DGX only)
- Raptor's absolute TPOT and tok/s/card exist only as plot coordinates (DERIVED by digitisation).
- Every other work reports only normalised ratios.

---

## 2. Per-work notes, with the location of each number

### 2.1 Raptor: "Early Silicon of Raptor: The First 3D-DRAM Accelerator for Generative Inference" (Nair, Hadidi et al., d-Matrix / UBC; ISCA 2026, DOI 10.1109/ISCA66397.2026.00183)

File: `/home/rajatabha/SkipStack/tools/dl/raptor/raptor.txt`.

**Workloads**
- Models (§VII-B, L806-821): Llama-70B (Llama-3.1-70B in the figures), DeepSeek-V3 671B, GPT-OSS 20B/120B, Kimi K2 1T, Whisper and Canary-1B.
- Context: 4K (Fig 14, L798) and 64K (Fig 18, L998). Fig 19 uses speech.
- Precision: the paper never states an evaluation precision. The intro sizes Llama-70B weights at "about 70GB at 8-bit precision", with an 8-bit KV cache of ~0.16 MB/token/user (L22-31). Fig 2 uses BF16 KV.
- Batch: Figs 14 and 18 sweep the batch along each curve (L839-841). Batch 32 is fixed "as a practical operating point" (Table IV, L800-828) and is used in Figs 15-16.
- Phase: "we focus on the decode phase" (L735).

**Hardware**
- Logic die: TSMC N4P, F2F on the 3D-DRAM through 36 µm-pitch µbumps (L250-258).
- DRAM die: 840 banks, each 1364 × 124 (L259, L271).
- Card: 2-4 MCMs per card, 4 chiplets per MCM at 1.2 GHz (L215-216). Eight LPDDR5X-9600 parts give 128 GB per MCM as a secondary tier (L265-268).
- Power: 422 W per MCM TDP (L107, L253). The operating point is ~106 W per chiplet (L567-568).
- Table III (L737-755):
  - 3D-DRAM: 100 TB/s, 32 GB per card, 10 PFLOPS.
  - HBM baseline: 18 TB/s, 192 GB.
  - SRAM baseline: 150 TB/s, 4 GB.
- Die area: **not stated**.

**SILICON measurements**
- Fig 10 (L526-543, L596-601): 0.455 pJ/bit worst case and 0.376 pJ/bit with stream flipping, at 8 banks, 500 MHz, read-only.
  - The 1.1 V array rail is 87% of active power (L542). The paper calls this "I/O energy", but the array rail dominates it.
- Fig 9 caption (L510-512): ~2.5 ns latency and ~105 TB/s per card at 700 MHz with the 3-bank design.
- Table I (L545-549): refresh costs 0.0137-0.0546 of bandwidth, leaving 99.26-103.57 TB/s.

**Simulated results (all normalised in the text)**
- 9.96× lower TPOT and 4.71× higher tok/s/card than HBM (L116-117).
- 4.71× and 2.44× throughput vs HBM and SRAM (abstract, L36-37).
- 4.38× over HBM and 3.15× over SRAM at 4K and (0.5 µs, 1 TB/s) (§VIII-C, L921).
- Table V (L1142-1150) lists H2-LLM at 0.28 PFLOPS and 0.4 TB/s, and Stratum at ~10-35 TB/s effective.

**DERIVED, by vector-path digitisation** (`raptor_digitized/fig14_digitized.txt`, `fig14_batch32_derived.txt`, `fig18_19_digitized.txt`)
- Points are (1/TPOT, tok/s/card). The digitisation assumes the first point is batch 1 and that tok/s/card = B·(1/TPOT)/cards.

| Llama-3.1-70B, 4K, minimal-card | b=1: 1/TPOT, TPOT, tok/s/card | b=32: TPOT, tok/s/card | Implied cards |
|---|---|---|---|
| 3D-DRAM | 2.94e3 /s, 0.340 ms, 736 | 0.483 ms, 1.66e4 | ≈4 |
| HBM | 255 /s, 3.92 ms, 255 | — | ≈1 |
| SRAM | 4.5e3 /s, 0.222 ms, 562 | — | ≈8 |

- At 64K (Fig 18), 3D-DRAM at b=1 gives 1/TPOT = 2.74e3 /s (TPOT 0.365 ms) and 685 tok/s/card.

**Inconsistency to resolve:** Table II (L709) lists Llama3.1-70B on 3D-DRAM as `1|1|1|0|1, U, 32`, i.e. 32 GB in aggregate. That cannot hold 70 GB of 8-bit weights. The digitised Fig 14 ratio implies about 4 cards (= 2940/736).

**Energy per token: the paper reports none.**
- **DERIVED lower bound**, DRAM read of weights only: E = 70e9 B × 8 bit × 0.376 pJ/bit = 0.21 J/token.
- **DERIVED upper band**, at TDP: E = P × TPOT with P = 4 cards × (2-4 MCM × 422 W) = 3.38-6.75 kW and TPOT = 0.34 ms. This gives **1.15-2.30 J/token** at b=1, or 0.43-0.87 tok/s/W.
- Both are assumption-laden. Neither is a measured system energy.

**Comparable?** Partly. It is the only work with a batch-1 70B decode point near our target, and our 70B comparison must use these DERIVED values.

### 2.2 Samsung HBM-PIM / Aquabolt-XL (Lee et al., ISCA 2021) and LLM evaluations (Hot Chips 35, 2023)

- **The ISCA'21 paper itself was not fetched.** Its specifications are therefore not reported here.
- Slides: `hbmpim/hc35_samsung_pim_pnm.txt`, "Samsung PIM/PNM for Transformer based AI: Energy Efficiency on PIM/PNM Cluster".

**GPT-J on one MI100-PIM** (slide 12, L318-348)
- Setup: GPT-J 6B, 32 input tokens, one AMD MI100-PIM GPU.

| (in, out) | Energy efficiency vs plain HBM | Speed-up |
|---|---|---|
| (32, 64) | 1.79× | 2.16× |
| (32, 256) | 2.24× | 2.33× |

- The slide summarises this as "About 2x greater system energy efficiency".
- Batch and precision are not stated; the PIM units are FP16.

**Cluster** (slide 13, L352-371)
- MI100-PIM: 24 GB (4 cubes), 4.9 TFLOPS PIM, 184.6 TFLOPS FP16 GPU.
- 96 GPUs in 12 nodes, 2.25 TB in total, 471.9 TFLOPS of PIM.

**T5-MoE** (slide 15, L413-448)

| Cluster size | Energy efficiency | Speed-up |
|---|---|---|
| 32 GPUs | 3.61× | 2.71× |
| 64 GPUs | 2.88× | 2.06× |

**LPDDR5-PIM** (simulation; L624-638)
- 102.4 GB/s internal bandwidth and 102.4 GFLOPS FP16.
- GPT-2: 4.47× performance and −70.6% energy.

**Profiling reference** (L225-228): GPT-J 6B FP16 on A100, input/output 7/46 tokens. The SUM (prefill) stage is 78.95 GFLOP and 7.62 ms; the GEN stage is 11.28 GFLOP and 6.58 ms.

**Evidence:** SILICON (real system), but vendor-reported and normalised only.

**Comparable?** No: it gives no absolute numbers and does not state the batch.

### 2.3 AttAcc: "AttAcc! Unleashing the Power of PIM for Batched Transformer-based Generative Model Inference" (Park et al., ASPLOS'24, DOI 10.1145/3620665.3640422)

File: `attacc/attacc.txt`.

**Workloads**
- Models: LLAMA-65B, GPT-3 175B and MT-NLG 530B.
- Precision: FP16, except INT8 for MT-NLG (L1978). Fig 16 is an INT8 sensitivity study.
- Context (Lin, Lout): {128, 2048}².
- Batch: the maximum allowed by capacity or SLO (Fig 14).

**Hardware**
- DGX A100 + AttAcc_s: 40 HBM3 8-Hi stacks at 5.2 Gbps/pin, 1,280 GB.
- 242 TB/s internal, "9× the aggregate memory bandwidth of DGX_Base" (L1392-1394).
- GEMV units in the 1z-nm DRAM process at 666 MHz. Softmax runs on the 7 nm buffer die.
- Area (§7.7, L2676-2687): 13.12 mm² per DRAM die (10.84% of a 121 mm² die) and 1.40 mm² per buffer die.

**Headline results**
- Up to 2.81× performance and 2.67× energy efficiency (abstract, L89).
- Fig 13 (§7.2, L2080-2091): 4.84× over DGX_Base and 2.48× over DGX_Large.
- Energy reduction (§7.4, L2576): up to 66.7% (62.6%) for LLAMA, 65.9% (48.8%) for GPT-3 and 66.8% (29.1%) for MT-NLG, vs DGX_Base (DGX_Large).
- 56× over DGX_Large at a 30 ms SLO (§7.3).

**Absolute baseline energy per output token, DGX_Base** (Fig 15 labels, page 13; read from the rendered figure)

| Model | (128,128) | (128,2048) | (2048,128) | (2048,2048) |
|---|---|---|---|---|
| LLAMA-65B | 84 mJ | 208 mJ | 291 mJ | 412 mJ |
| GPT-3 175B | 232 mJ | 685 mJ | 835 mJ | 1278 mJ |
| MT-NLG 530B | 524 mJ | 1573 mJ | 1710 mJ | 2512 mJ |

- The text extraction carries a second, hidden set of labels; we ignored it and used the rendered figure.

**DERIVED**
- DGX+AttAcc_s, LLAMA-65B at (2048, 2048): about 0.33 × 412 ≈ 137 mJ per output token.
- The 0.33 is read off the plot; the paper's "up to 66.7%" reduction is consistent with it.

**Evidence:** SIM. Ramulator-based (scale-snu/attacc_simulator), Design Compiler on ASAP7, FinCACTI.

**Comparable?** No: large batch and MHA.

### 2.4 NeuPIMs: "NPU-PIM Heterogeneous Acceleration for Batched LLM Inferencing" (Heo et al., ASPLOS'24)

File: `neupims/neupims.txt`.

**Workloads**
- Models (Table 3, L755-760): GPT3-7B, 13B, 30B and 175B, with TP/PP of 4/1, 4/1, 4/2 and 8/4.
- Context: ShareGPT means 80/296 and Alpaca means 12/56 (L784-788).
- Batch: 64-512 (Figs 12-13).
- Precision: not stated.

**Hardware** (Table 2)
- NPU: 8 systolic arrays of 128×128.
- Memory: 32 HBM channels × 1 GB, 32 banks per channel.
- Dual row buffers add 3.11% area (CACTI 7, 22 nm).

**Absolute numbers**
- Average power (Table 5, L907-912): 364.1 mW for the NPU-only HBM baseline vs 634.8 mW for NeuPIMs.
- Fig 14 has a throughput axis (1k tok/s) but no printed values.

**Normalised results**
- 3×, 2.4× and 1.6× vs GPU-only, NPU-only and NPU+PIM (abstract).
- "2.4× speedup … 25% energy reduction" (L905-907).
- Utilisation for GPT3-30B at batch 256: NPU 64.9%, PIM 26.4% (Table 4).

**Evidence:** SIM (ONNXim + DRAMsim3); the A100 baseline is measured.

**Comparable?** No.

### 2.5 Duplex: "A Device for LLMs with MoE, GQA and Continuous Batching" (Yun et al., MICRO'24)

File: `duplex/duplex.txt`.

**Workloads**
- Models (Table I, L1008-1015): Mixtral 47B, GLaM 143B, Grok1 314B, OPT-66B and Llama3-70B.
- Precision: FP16 weights (L1118).
- Context: Lin and Lout from 256 to 4096. The QPS study uses (4096, 512).
- Batch: 32, 64 and 128; Llama3 and OPT use only 32 and 64.

**Hardware**
- H100-class xPU. HBM3 is replaced by Logic-PIM at 16 GB per stack and 80 GB per device (L1062-1069; DERIVED: 5 stacks).
- Logic-PIM gives 4× HBM3 bandwidth and 21.3 TFLOPS per stack (L1019).
- Area: 17.80 mm² per stack, 14.71% of a 121 mm² logic die (§VII-E, L1454-1466).

**Results (all normalised)**
- Up to 2.67× throughput (L1143-1144).
- Energy per token down 33.28%, 42.03% and 34.59% for Mixtral, GLaM and Grok1 (L1476-1477).
- Median TBT 58.3% lower than GPU.
- Llama3-70B results are normalised bars only (Fig 14).

**Evidence:** SIM (Ramulator-based, ASAP7, FinCACTI).

**Comparable?** Partly. It covers a Llama-70B-class model, but only at b ≥ 32.

### 2.6 H2-LLM: "Hardware-Dataflow Co-Exploration for Heterogeneous Hybrid-Bonding-based Low-Batch LLM Inference" (Li et al., ISCA'25)

File: `h2llm/h2llm.txt`.

**Workloads**
- Models (Table 4, L729-734): OPT-6.7B (MHA), LLaMA3-8B (GQA 32/8) and PaLM-8B (MQA).
- Precision: "All models are under FP16" (L793).
- Batch: 1, 4 and 16 (L795).
- Context, as dataset means (Table 1, L150-180), with a 2048 maximum:
  - HumanEval: 157/67
  - ShareGPT: 783/209
  - LongBench: 1886/97
  - LooGLE: 1971/17

**Hardware** (L1189-1206)
- Edge processor: 8 systolic arrays of 128×128 and a 128 MB SRAM.
- Memory: LPDDR5-6400, 8 channels × 16 banks × 256 MB (DERIVED: 32 GB).
- Energy constants:
  - MAC: 0.682 pJ (processor) and 0.974-1.365 pJ (HB-NMP)
  - LPDDR5 I/O: 7.0 pJ/bit
  - Hybrid-bonding I/O: 0.88 pJ/bit
- Hybrid-bonding area comes from the authors' tape-out (L1202-1203).

**Results (normalised to ID-NMP+)**
- 2.72× speed-up and 1.48× energy efficiency, geomean (abstract L35-36).
- 3.81× on decode-heavy and 1.94× on prefill-heavy workloads (L1503-1505).
- Decode energy efficiency 1.54× vs ID-NMP+ (L1511-1512).
- No absolute values.

**Evidence:** SIM (Ramulator2 + Tileflow).

**Comparable?** Partly: b=1 LLaMA3-8B, but FP16, end-to-end and normalised.

### 2.7 Stratum: "System-Hardware Co-Design with Tiered Monolithic 3D-Stackable DRAM for Efficient MoE Serving" (Pan et al., MICRO'25)

File: `stratum/stratum.txt`.

**Workloads**
- Models (Table 2, L906-914): OLMoE-1B-7B, Mixtral-8×7B, Qwen2.5-32B (dense) and Llama-4-Scout.
- Precision: FP16.
- Context: Lin = Lout from 512 to 8192 (Fig 16).

**Hardware**
- Mono3D DRAM (Table 1, L926-945):
  - 1024 layers, 32 GB per chip, 121 mm², 0.429 pJ/bit.
  - 8 tiers; 1024-bit interface at 6.4 Gbps.
  - Internal bandwidth 19.01-30.34 TB/s (L964-966). Table 3 prints 34.34 TB/s instead, an inconsistency within the paper.
- Logic die (Table 3, L981-995): 7 nm, 128 TFLOPS FP16, 43 W peak.
- Stack: peak 144.53 W (L1064-1066), of which the DRAM is ~70.5%.

**Results (normalised to GPU)**
- Decode throughput 8.29×, 5.39×, 6.13× and 4.48× (L1174-1176).
- Up to 7.66×, 2.74×, 3.51× and 4.87× tok/J (L1161-1163).
- vs Duplex: up to 2.2-3.0× throughput (L1165-1167).

**Evidence:** SIM; GPU baselines measured with vLLM and nvidia-smi.

**Comparable?** No: MoE, batched, GPU-hosted.

### 2.8 Tri-Stack-PIM: "A Heterogeneous Multi-Die 3D-Integrated PIM Architecture for Efficient LLM Inference" (ICCAD'26, arXiv 2611.13644)

File: `tristackpim/tristackpim.txt`.

**Workloads**
- Models: the same three as H2-LLM (L451-453).
- Batch: 1, 4, 8, 16 and 32.
- (prompt, generation): (128,64), (512,256), (1024,64) and (1024,16) (L453-455).
- Metric: per-token attention latency over 32 layers. FC and FFN layers are not evaluated (L420-421).

**Hardware**
- Dies: 7 nm base die (SIMD, 64 or 256 lanes, 1.3 GHz) and 45 nm buffer die.
- 11.97 W per stack at full load; peak temperature 63.7 °C under liquid cooling.

**Results (normalised)**
- Geomean attention speed-up of 4.95×, 2.57× and 1.68× vs GPU-only, AttAcc and H2-LLM (L427-428).

**Evidence:** SIM.

**Comparable?** Partly: it isolates attention-in-DRAM at b=1 for LLaMA3-8B.

### 2.9 TokenStack: "A Heterogeneous HBM-PIM Architecture and Runtime for Efficient LLM Inference" (arXiv 2605.05639v2; no venue stated)

File: `tokenstack/tokenstack.txt`.

**Workloads**
- Models (Table 2, L612-625): Qwen3-4B, Qwen3-32B, Devstral2-123B and GPT-175B.
- Precision: W16A16. Hot KV is FP16; cold KV is K8V4 (L266-270).
- Context: Aliyun traces (L605-609) with prompt/generation means 914/91, 2322/430, 5832/802 and 4766/3644.

**Hardware**
- DGX-A100 with 5 HBM stacks per GPU.
- Base-die logic: 1.53 mm², 1.3% of a 121 mm² die (L651-652).

**Results (normalised to AttAcc)**
- 1.62× throughput (L784-786).
- 1.70× SLO capacity.
- Energy per token −47% on traceA and −30% on traceB (Fig 8).

**Evidence:** SIM (AttAcc frontend + Ramulator2; within 3% of AttAcc's published throughput).

**Comparable?** No.

### 2.10 CHIME: "Chiplet-based Heterogeneous Near-Memory Acceleration for Edge Multimodal LLM Inference" (Chen, Tian et al., UCSD; arXiv 2601.19908)

- File: `chime/chime.txt`. The text names no venue; ThAME's reference [8] cites it as DATE 2026.
- Note: ReXpert's reference [11], also called "CHIME", is a different paper (DIMM-PIM + GPU).

**Workloads**
- Models (Table II, L277-285): FastVLM 0.6B and 1.7B (Qwen2 backbones); MobileVLM 1.7B and 3B (LLaMA backbones).
- Precision: FP16, digital. The paper rejects analog crossbars (L67-76).
- Context: one 512×512 image plus 128 text tokens, with 488 output tokens (L226-229).

**Hardware**
- M3D DRAM (Table IV): 200 layers, 5 × 1.25 GB (DERIVED: 6.25 GB), 0.429 pJ/bit.
- M3D RRAM (Table III): 2 GB, 128 channels, 512 GB/s; read 0.4 pJ/bit.
- Near-memory processors: 2 TFLOPS / 0.671 W (DRAM side) and 32 TFLOPS / 2.584 W (RRAM side).
- Unexplained mismatches:
  - The two peak powers sum to 3.26 W, above the 2 W system figure; the paper does not separate peak from operating power.
  - The logic-die areas in Tables III/IV (33.6 and 121 mm²) conflict with Table V (28.71 and 24.85 mm²).

**Table V** (L313-323)

| Platform | tok/s | tok/J | tok/s/mm² | Power | Area |
|---|---|---|---|---|---|
| CHIME | 233-533 | 116.5-266.5 | 4.35-9.95 | 2 W | 28.71 & 24.85 mm² |
| Jetson Orin NX | 7.4-11 | 0.28-0.74 | — | 10-40 W | — |
| FACIL | 7.7-19.3 | 0.50-1.35 | — | — | — |

- vs Jetson: ~41× speed and ~185× energy efficiency (L302-306).

**DERIVED**
- tok/J = tok/s ÷ 2 W exactly.
- tok/s/mm² = tok/s ÷ 53.56 mm² exactly.
- J/token = 1/(tok/J) = 3.75-8.58 mJ/token.
- It is unknown whether image or input tokens are counted, and which model gives 233 vs 533 tok/s.

**Evidence:** SIM.

**Comparable?** Partly. It is the closest architecture (RRAM weights + DRAM KV/attention), but digital, ≤ 3B models, VLM.

### 2.11 ThAME: "3D Memory-Enabled Heterogeneous Accelerator for LLM Mixture of Experts" (Dhingra, Pal, Doppa, Pande; arXiv 2607.17074)

- File: `thame/thame.txt`.
- **No venue is stated in the text.** The header is a blank IEEE template line, and ESWEEK is never mentioned.

**Workloads**
- Models (Table I, L558-571): DeepSeek-MoE 16B, OLMoE-1B-7B, Qwen1.5-MoE 2.7B, Qwen3-30B-MoE and Llama3-8B (dense).
- Precision: 16-bit fixed point (L582-583).
- Context: input 128, output n ∈ {512, 1024, 2048, 4096}, on MMLU (L992-993).
- Batch: B = 32. Fig 14 sweeps 1-64, normalised.

**Hardware**
- 2 FeFET-NAND chiplets, 32 GB each, with a 7 nm base die of 32 cores.
- 2 HBM-PNM chiplets.
- TPU v6e host, on a Si interposer.

**Table VI** (L965-981): Qwen1.5-MoE, B = 32

| System | TBT (ms) | TBT energy (J/token) | TTFT (ms) |
|---|---|---|---|
| ThAME | 2.17-2.22 | 0.0067-0.0069 | 89.77-96.31 |
| Stratum | 10.09-10.32 | 0.0378-0.0387 | same as ThAME |
| A100 | 22.93 | 0.214-0.2149 | 119.32-125.42 |
| TPU v6e | 18.12 | 0.141-0.1415 | same as ThAME |

**Table VII** (L1005-1012)

| System | tok/s/W | tok/s/kW/mm² |
|---|---|---|
| ThAME | 147.47 | 184.33 |
| Stratum | 26.43 | 33.03 |
| A100 | 4.65 | 5.17 |
| TPU v6e | 7.06 | 8.83 |

**DERIVED**
- tok/s = B/TBT = 32 / 2.17 ms ≈ 14,750 tok/s.
- The implied power is a constant ≈ 100 W for ThAME (from tok/s ÷ tok/s/W).
- The implied area is ≈ 800 mm². The paper states neither.

**Evidence:** SIM (SCALE-Sim, NeuroSim-FeFET, BookSim2, HotSpot).

**Comparable?** No (MoE, B = 32).

### 2.12 HeTraX: "Energy Efficient 3D Heterogeneous Manycore Architecture for Transformer Acceleration" (Dhingra, Doppa, Pande; ISLPED'24)

File: `hetrax/hetrax.txt`.

**Workloads**
- Models: BERT and BART variants only (L240-245).
- Precision: 16-bit. ReRAM stores 2 bits per cell, with 8-bit ADCs.
- Sequence lengths: 64, 512 and 2048.

**Hardware**
- Four tiers: 3 SM tiers + 1 ReRAM tier. Each ReRAM tile has 96 crossbars of 128×128, at 0.34 W and 0.37 mm² (Table 2).

**Results (normalised only)**
- Up to 5.6× speed-up and 14.5× EDP (L21-22).

**Note:** weights are rewritten into ReRAM from DRAM for each layer (L127-131).

**Evidence:** SIM.

**Comparable?** No.

### 2.13 ReXpert: "MoE Expert Execution in Disaggregated LLM Serving with a High-Bandwidth ReRAM Near-Memory Architecture" (Shao et al.; arXiv 2608.13962)

- File: `rexpert/rexpert.txt`. The name "ReXpert" appears at L51, L54 and L269.

**Workloads**
- Models: Qwen3.5-35B-A3B, Qwen3.5-397B-A17B and GLM-5.2.
- Precision: FP8 / MXFP8 weights, read out to digital FP8 PEs. This is not analog in-array compute.
- Context: 4K and 32K.
- Batch: 8-205.

**Hardware**
- Die (Table III, L283-296): 12 nm, 400 mm², 1.25 GiB of ReRAM, 16.4 TB/s, 128 TFLOPS FP8, ~47 W.
- Pool: 25 dies for the 35B model.
- Read energy: 0.20 pJ/B for ReRAM vs 4.00 pJ/B for HBM.

**Results**
- FFN-pool latency for Qwen3.5-35B at B = 8: 1.93 µs/token, vs 18.26 (H20) and 145.8 (H100/H800) (L540-541).
- Weight-movement energy at B = 64: 66 vs 1326 µJ/token (Table VII).
- Pool power: ~1.2 kW vs 4.3 kW TDP for H20.

**Evidence:** SIM/modelled. The authors write: "We do not claim silicon measurements of ReXpert itself" (L459-466).

**Comparable?** No. Its useful data point for us is resident-ReRAM read energy.

### 2.14 PRIMAL: "Processing-In-Memory based Low-Rank Adaptation for LLM Inference Accelerator" (Chong, Wang, Wu, Fong; NUS; arXiv 2601.13628)

File: `primal/primal.txt`.

**Workloads**
- Models: Llama-3.2-1B, Llama-3-8B and Llama-2-13B, each with LoRA rank 8 on Q or on Q,V.
- Context: 1024/1024 and 2048/2048.
- Batch: 1 (L236).
- Precision: not stated. Table I gives only "Bit-width 64".

**Hardware**
- 7 nm, 1 GHz. Each compute-tile chiplet is 227.5 mm² (L191) with 32×32 PEs.
- Per PE (Table IV):
  - RRAM-ACIM 256×256 (from NeuRRAM): 120 µW, 0.1442 mm²
  - SRAM-DCIM: 950 µW, 0.035 mm²
- KV is held in on-chip SRAM scratchpads (L174-179).
- Not stated: the number of compute tiles per model, so total area is unknown.

**Table II** (L99-126, LoRA on Q)

| Model | 1024/1024: tok/s, tok/J | 2048/2048: tok/s, tok/J | Power (W) |
|---|---|---|---|
| Llama-3-8B | 308.76, 32.23 | 221.37, 23.11 | 9.58 |
| Llama-2-13B | 191.68, 12.99 | 145.81, 9.88 | 14.76 |
| Llama-3.2-1B | 966.32, 433.33 | 565.46, 253.57 | 2.23 |

**Table III** (L128-152), TTFT / ITL

| Model | 1024/1024 | 2048/2048 |
|---|---|---|
| Llama-3-8B | 0.710 s / 5.726 ms | 2.012 s / 8.052 ms |
| Llama-2-13B | 0.962 s / 9.494 ms | 2.494 s / 12.499 ms |

**Claim** (L234-236): 1.5× throughput and 25× energy efficiency vs H100 (9.85 vs 0.4 tok/J; Llama-13B, 2048/2048, batch 1).

**What tok/J counts: input plus output tokens.**
- Check: tok/s = (N_in + N_out)/(TTFT + N_out·ITL). For 13B, Q,V, 2048: 4096 / (2.533 + 2048 × 0.012518) = 145.40, an exact match.
- tok/J = tok/s ÷ average power (308.76 / 9.58 = 32.23).

**DERIVED, Llama-3-8B (Q)**

| Quantity | Formula | 1024/1024 | 2048/2048 |
|---|---|---|---|
| J per generated token | 2 / (tok/J) | 0.062 J | 0.087 J |
| Decode-only J/token | P × ITL | 0.055 J | 0.077 J |
| Decode tok/s | 1/ITL | 174.6 | 124.2 |

- Llama-2-13B: 0.154 / 0.202 J per generated token, and decode-only 0.140 / 0.185 J.
- H100 per generated token, DERIVED: 2 / 0.4 = 5 J. This assumes the same counting rule, which the paper does not state.

**Evidence:** SIM. Macro numbers are borrowed from 130 nm and 22 nm chips.

**Comparable?** **Yes.** It is the closest published batch-1 dense Llama decode with analog RRAM weights. It differs from us in two ways: KV is in SRAM, not DRAM, and context stops at 4K.

### 2.15 HALO: "Memory-Centric Heterogeneous Accelerator with 2.5D Integration for Low-Batch LLM Inference" (Negi, Roy; Purdue; arXiv 2510.02675)

File: `halo/halo.txt`.

**Workloads**
- Models: LLaMA-2-7B and Qwen3-8B (L306-307).
- Batch: 1 for all main results (L311-313). Fig 9 sweeps 1, 4, 16 and 64.
- Lin/Lout grid: 128-8192 × 128 / 2048 (Figs 7, 8, 10).

**Hardware** (Table I)
- HBM3, 80 GB over 5 stacks, with 32 8-bit multipliers per bank.
- 8T-SRAM analog CiM on the interposer, with 7-bit SAR ADCs.

**Results (normalised)**
- 18× vs AttAcc and 2.4× vs CENT end-to-end; the abstract says 2.5× (L47-48, L1076-1078).
- Decode: 34× vs AttAcc (L1061-1063).
- Energy: 2× lower than AttAcc and 1.8× lower than CENT.
- Fully in-DRAM vs fully analog CiM: 39× lower TPOT and 3.9× lower decode energy (L480-491).
- Absolute TTFT, TPOT and J values exist only in Figs 5, 6 and 9, with no readable values.

**Evidence:** SIM.

**Comparable?** Partly: b=1 LLaMA-2-7B decode with attention and FC in HBM-PIM.

### 2.16 IBM: "Efficient scaling of large language models with mixture of experts and 3D analog in-memory computing" (Büchel et al., Nat. Comput. Sci. 5, 2025, DOI 10.1038/s43588-024-00753-x)

- **Full text not fetched** (paywalled; no arXiv version).
- Available sources, in `ibm_moe3d/`: the abstract and figure titles (`nature_page_extract.txt`), the 3D-SiM README, and the Zenodo source data (`source_data/raw_data/`).
- Fig 4 title: "Comparison of throughput, area efficiency and energy efficiency between simulated pipelined execution of LLMs on 3D AIMC against the NVIDIA A100".

**Fig 4 source data**
- Read by disassembling the pickles, without loading them. Units are ns and nJ, per the simulator README.
- Common configuration: tiles of 256 tiers × 512×512; 4 sequences; generation from 64 to 72 tokens.

| Model | Params | Time | Energy |
|---|---|---|---|
| MoE-base (24 layers, 128 experts, top-1) | 7.44 B | 10.95 ms | 24.87 mJ |
| MoE-large | 26.3 B | 26.17 ms | 59.83 mJ |
| GPT-2 1.6B | 1.64 B | 88.76 ms | 196.0 mJ |
| Megatron 1.3B | 1.29 B | 57.99 ms | 107.3 mJ |
| GPT-2 0.40B (file `gpt2_3hml`) | 0.40 B | 38.08 ms | 29.96 mJ |
| GPT-2 0.84B (file `gpt2_7hml`) | 0.84 B | 50.20 ms | 85.62 mJ |

**DERIVED, interpretation unverified:** if the totals cover 4 × 8 = 32 generated tokens, MoE-base uses 24.87 mJ / 32 ≈ 0.78 mJ per generated token. Whether prompt processing is included cannot be checked without the paper.

**Evidence:** SIM (3D-SiM).

**Comparable?** No: small GPT-2-class models and MoE.

### 2.17 H3DAtten (Li, Manley, Read, Kaul, Bakir, Yu; IEEE TVLSI 31(10), 2023, DOI 10.1109/TVLSI.2023.3299509)

- **Not fetched.** No open version was found, so no numbers are recorded.
- Per its abstract, it is a vision-transformer self-attention accelerator: 40 nm RRAM analog CiM plus 16 nm SRAM digital CiM, integrated in 3D.

### 2.18 Dong et al., "A 14.08-to-135.69 Token/s ReRAM-on-Logic Stacked Outlier-Free LLM Accelerator with Block-Clustered Weight-Compression and Adaptive Parallel-Speculative-Decoding" (ISSCC 2026, 31.1; arXiv 2605.09375)

- File: `isscc26_dong/isscc26_dong.txt`. The numeric tables are images; we used the page-3 renders `fig6top-3.png`, `fig6cmp-3.png`, `fig7spec-3.png` and `fig6foot-3.png`.

**Chip**
- 55 nm logic die: 55.98 mm², 0.89-1.40 V, 62.5-285 MHz, 3.43 MB SRAM. Peak 0.51-2.33 TOPS at 0.265-3.060 W.
- 4 ReRAM dies, each 5.553 mm² at 100 MHz and 49.54 mW read power.
- 2048 data bumps give 8 MB at 25.6 GB/s (Fig 31.1.7; text).

**System and workload**
- 4 chips in parallel, each with LPDDR3 at 6.4 GB/s, 75% bandwidth utilisation and 120 pJ/Byte. The LPDDR3 is modelled following Tetris [21].
- MT-Bench: mean prefill 454 and decode 512 (Fig 31.1.6, footnotes *3 and *4).
- Precision: target W4A8; the draft model uses BVQ at 2 bit/value.
- Batch 1 with speculative decoding.
- **The ReRAM holds only the draft model's codebooks; target weights stream from LPDDR3.**

**Fig 31.1.6 (top table)**

| Target / draft | Decode throughput (tok/s) | Energy (mJ/token) | Speed-up | Energy saving |
|---|---|---|---|---|
| Vicuna-1B / LLaMA-160M | 135.69 | 18.26 | 7.17× | 4.85× |
| LLaMA2-7B / LLaMA-160M | 17.82 | 123.41 | 4.46× | 3.74× |
| LLaMA3-8B / LLaMA-296M | 14.08 | 151.59 | 5.33× | 3.95× |

- Definitions from the footnotes:
  - Decode throughput = decode length ÷ decoding latency (*5).
  - **Energy per token = total energy ÷ (prefill + decode length)** (*6).
- LLaMA3-8B ablation: throughput 2.64 → 14.08 tok/s; energy 574.9 → 151.6 mJ/token; average DRAM traffic 4.33 → 0.87 GB/token.

**System-level comparison in the same figure, LLaMA2-7B** (each prior chip enhanced by Dong et al. with LPDDR3 and 4-chip parallelism)

| Chip | tok/s | mJ/token |
|---|---|---|
| VLSI'25 [6] | 5.46 | 223.69 |
| VLSI'25 [7] | 6.76 | 181.48 |
| ISSCC'25 [4] | 5.63 | 218.25 |

**DERIVED**
- J per generated token = E × (454 + 512)/512:
  - LLaMA2-7B: 232.8 mJ
  - LLaMA3-8B: 286.0 mJ
  - Vicuna-1B: 34.5 mJ
  - These are approximate because 454 is a mean.
- tok/s/mm² on a footprint of 4 × 55.98 mm² (logic die; ReRAM stacked on top; LPDDR3 excluded):
  - LLaMA2-7B: 17.82 / 223.92 = 0.080
  - LLaMA3-8B: 0.063

**Evidence:** SILICON for chip-level throughput and energy at 1.40 V and 285 MHz; the system figure adds modelled LPDDR3 energy.

**Comparable?** Partly. It is measured batch-1 Llama-7B/8B, but speculative decoding, W4 and DRAM-streamed target weights make a per-token comparison with dense W8 decode inexact.

---

## 3. Workload overlap

| Model | Works (★ = absolute per-token numbers available) |
|---|---|
| **Llama-3-8B / LLaMA3-8B** | PRIMAL ★ (b=1); Dong ISSCC'26 ★ (b=1, speculative decoding); H2-LLM (b=1/4/16); Tri-Stack-PIM (b=1-32, attention only); ThAME (dense, B=32, normalised) |
| **Llama-2-7B** | Dong ISSCC'26 ★, plus VLSI'25 [6], [7] and ISSCC'25 [4] through Dong's table ★; HALO (b=1, figure only) |
| Llama-2-13B | PRIMAL ★ |
| **Llama-70B class** (Llama-3.1-70B / Llama3-70B / LLAMA-65B) | Raptor (Llama-3.1-70B, DERIVED from plot); Duplex (Llama3-70B, b ≥ 32); AttAcc (LLAMA-65B, baseline ★) |
| OPT-6.7B, PaLM-8B | H2-LLM; Tri-Stack-PIM |
| GPT-3 175B | AttAcc (baseline ★); NeuPIMs (GPT3-175B); TokenStack (GPT-175B) |
| GPT-J 6B | HBM-PIM (silicon, normalised) |
| Mixtral-8×7B | Duplex; Stratum |
| OLMoE-1B-7B | Stratum; ThAME |
| DeepSeek | Raptor (V3 671B); ThAME (DeepSeek-MoE 16B) |
| Qwen family | ThAME (Qwen1.5-MoE ★, Qwen3-30B-MoE); ReXpert (Qwen3.5 MoE); TokenStack (Qwen3-4B, 32B); HALO (Qwen3-8B); Stratum (Qwen2.5-32B) |

---

## 4. Best common comparison points

1. **Llama-3-8B, batch 1, dense decode, 1K-2K context.**
   - Run 1024/1024 and 2048/2048 to match PRIMAL Tables II-III, and 454/512 (MT-Bench means) to match Dong ISSCC'26.
   - Report J/token both ways, because the papers count differently:
     - per generated token, and per decode step only;
     - per (input + output) token, which is PRIMAL's and Dong's convention.
   - Also report TPOT, tok/s, tok/s/W and tok/s/mm².
   - H2-LLM (ShareGPT 783/209, HumanEval 157/67) and Tri-Stack-PIM ((1024,64), (512,256)) give relative points at b=1.
   - Shared by 5 works; absolute numbers from PRIMAL and Dong.

2. **Llama-2-7B, batch 1, MT-Bench (~454/512) and Lin = 2048 / Lout = 128.**
   - Dong ISSCC'26 gives 17.82 tok/s and 123.41 mJ/token, both measured. Three other edge chips appear on the same LLaMA2-7B row (5.46-6.76 tok/s, 181-224 mJ/token).
   - HALO runs b=1 LLaMA-2-7B over a Lin 128-8192 × Lout 128/2048 grid; Fig 4 uses 2048/128.
   - This is the most measured-silicon-backed comparison point.

3. **Llama-70B class, decode at 4K (and 64K), batch 1 and batch 32.**
   - Raptor Llama-3.1-70B at 4K. **DERIVED**:
     - b=1: TPOT ≈ 0.34 ms, ~736 tok/s/card, about 4 cards
     - b=32: TPOT ≈ 0.48 ms
   - Raptor's 64K point is DERIVED: b=1, TPOT ≈ 0.37 ms.
   - Duplex Llama3-70B at b=32/64 with Lin/Lout up to 4096, normalised.
   - AttAcc LLAMA-65B at (2048, 2048): DGX_Base 412 mJ/output token.
   - This setting tests whether 70 GB of 8-bit weights fits in our ReRAM capacity, and it is the only route to a head-to-head with Raptor.

4. **Edge 7-8B trio, OPT-6.7B (MHA), LLaMA3-8B (GQA) and PaLM-8B (MQA), at batch 1/4/16.**
   - Uses the H2-LLM dataset means and the Tri-Stack-PIM pairs (128,64), (512,256), (1024,64), (1024,16).
   - Isolates how our near-bank DRAM attention scales with KV-head count.
   - Both papers report only normalised results, so we need to re-run their baselines (AttAcc-style PIM, LPDDR5-PIM) in the same simulator to compare.

5. **GPT-3 175B, Lin/Lout ∈ {128, 2048}.** Optional, only if we evaluate batching.
   - Shared by AttAcc, NeuPIMs and TokenStack.
   - AttAcc gives absolute DGX_Base energy per output token: 232 / 685 / 835 / 1278 mJ.
   - It is far from our batch-1 target. Use it only for a batched-mode sanity check.

**Caveats**
- Counting conventions differ:
  - PRIMAL and Dong count input + output tokens.
  - ThAME counts generated tokens at B = 32, at an implied constant power.
  - CHIME does not say what it counts.
  - Raptor gives no energy at all.
- Always state which convention a SkipStack number uses, next to the number.
