# SkipStack — Roadmap, Novelty and Publication Plan

Updated 2026-11-25. Evidence rule for every result: **MEASURED** (real hardware we run), **SIMULATED** (established tools: Spectre/ngspice, NVSim, NeuroSim, CiMLoop, Ramulator 2.0, aihwkit, HotSpot) or **PUBLISHED-MEASURED** (silicon data from papers, baselines only). No hand-written analytical estimates in results.

---

## 1. The novelty (checked against ~70 papers and a patent search, Nov 2026)

**Main claim (architecture).** Analog crossbar compute inside a Raptor-style 3D-DRAM stack: weight-stationary analog ReRAM/PCM crossbar dies stacked in the same hybrid-bonded stack as DRAM dies that hold the KV cache and run attention near the banks, over a shared logic die. Pruned weights are programmed once and never move per token. *No published paper or patent found describing this.*

How it differs from the closest work:
- Raptor, Tri-Stack-PIM, H²-LLM, Stratum: 3D-DRAM with **digital** compute; every weight is still read from DRAM every token.
- HALO: analog CIM (SRAM) used for **prefill**, **beside** HBM (2.5D).
- CHIME, ThAME: non-volatile weights + DRAM for attention, but **digital**, as **separate 2.5D chiplets**.
- HeTraX: analog ReRAM tier in a 3D stack, but weights are **rewritten every layer**.
- IBM 3D analog IMC: analog 3D NVM for LLMs, **no DRAM/KV tier**.
- Closest patents (Micron US11989141B2, Samsung US11531871B2): stacked memristive compute dies + memory dies, **not** for LLMs, KV cache or attention.

**Supporting claim (pruning co-design).** First analysis of retraining-free one-shot LLM pruning (Wanda) on analog-crossbar tile / OU / ADC geometry: LLM masks look random at crossbar scale; GMR-style density reordering recovers skippable ADC conversions at high sparsity because Wanda's activation term makes input channels uneven; 2:4 masks give a guaranteed lower ADC resolution without retraining.

**Methodological.** Every crossbar-sparsity effect is tested against an i.i.d. random-mask null model.

**Do not claim:** "first"; 3D analog CIM for transformers in general; RRAM + DRAM for LLMs in general; row reordering; sparsity-aware ADC resolution; OU-level skipping. Define "weight-stationary" as *in-array, zero weight traffic* (Raptor uses the term differently).

Full evidence: `docs/LITERATURE_REVIEW.md` (sections 3–6).

---

## 2. TODO

Legend: owner **[U]** you · **[C]** Claude · **[P]** professor. Status ✅ done · ⏳ in progress · ☐ open.

### Phase 0 — Setup (this week)
- ☐ [U] Cadence 65 nm access + move to the main lab CPU account
- ☐ [U] Send machine specs: `uname -a; nproc; free -g; nvidia-smi`
- ☐ [U] Send PDK basics (foundry/kit, simulator, VDD and L_min, NMOS/PMOS names + model-section syntax, ReRAM device in kit?) — never the PDK files
- ☐ [U] Check the PDK license / lab policy on sharing simulation *results*
- ☐ [U] Push the repo to a **private** GitHub/GitLab and clone it on the lab machine
- ☐ [C] Commit the current work (code, runs, docs) once you approve
- ☐ [U] Decide slide 10 of the v4 deck (remove, or label "preliminary estimate, to be replaced by simulation")
- ☐ [U][P] Talk to the institute IP cell **before** any public disclosure (arXiv, talk, paper) if a patent is wanted
- ✅ [C] Raptor's published setup and results (digitized from its figures: `docs/references/raptor_digitized/`) + CIM parameter sources (`docs/references/`). Raptor's tok/s are d-Matrix *simulation* results; only its 0.376–0.455 pJ/bit I/O energy is silicon-measured

### Phase 1 — Circuit level, Cadence Spectre 65 nm (SIMULATED)
- ☐ [C] Spectre testbench: 1T1R cell (PDK transistor + public Verilog-A ReRAM model) → read current LRS/HRS, read energy, leakage
- ☐ [C] 128-cell column + bitline clamp/TIA → summation linearity, IR-drop error, energy per column read
- ☐ [C] Wordline drivers / 1-bit DAC, sample & hold, 8:1 column mux → energy, settling time
- ☐ [C] SAR ADC at 3, 4, 5 bits → **energy per conversion vs bits** (measures the mask-aware ADC saving)
- ☐ [C] Shift-and-add digital block → energy per op
- ☐ [C] Full 128×128 tile loaded with a **real pruned mask** → energy and latency per GEMV: dense vs 2:4 vs pruned + sorted
- ☐ [U] Run the testbenches in the lab and send back the result CSVs
- ✅ ngspice demo: 8×4 1T1R slice, OU skipping, exact dot product (`sim/spice/crossbar_ou.py`)

### Phase 2 — Measured accuracy and GPU baseline (MEASURED)
- ☐ [C][U] Llama-2-7B Wanda with C4 calibration; reproduce Wanda's published perplexities (credibility check)
- ☐ [C][U] Sweep on TinyLlama-1.1B and Llama-2-7B: unstructured 30–90%, 2:4, 4:8 → perplexity + crossbar statistics
- ☐ [C][U] GPU energy per token on the lab GPU (NVML power counters), Llama-2-7B decode, batch 1 / 8 / 32
- ✅ SmolLM2-135M: 20 runs, tile/OU/ADC statistics vs null model, reordering, sensitivity analysis

### Phase 3 — Pruning for crossbars (MEASURED accuracy + SIMULATED hardware)
- ☐ [C] OU-shaped (k×1) pruning pattern
- ☐ [C] Reorder-then-prune (permute first, then prune N:M — keeps the ADC guarantee)
- ☐ [C] Unify bits per cell (Bc = 2) across all tools
- ☐ [C] Per-layer sparsity (layer 0 dense / OWL-style) at equal total sparsity

### Phase 4 — System simulation (SIMULATED)
- ☐ [C][U] NVSim: ReRAM array area / latency / energy at 65 nm (and scaled nodes)
- ☐ [C][U] NeuroSim: crossbar + ADC + periphery, **calibrated against the Spectre tile**, then full Llama layers with our masks
- ☐ [C][U] CiMLoop (Timeloop + Accelergy): mapping of whole transformer layers onto tiles
- ☐ [C][U] Ramulator 2.0: 3D-DRAM KV-cache traffic and near-bank attention timing
- ☐ [C][U] aihwkit: perplexity under ReRAM/PCM noise, drift and ADC quantization
- ☐ [C][U] HotSpot 3D: temperature of crossbar dies over DRAM + logic
- ☐ [C] Capacity study: crossbar dies needed for 7B / 8B / 70B, with pruning and cell bits

### Phase 5 — Baselines and comparison
- ☐ [C] Raptor: published results (and a simulated Raptor-style design via ATLAS or LLMCompass if available)
- ☐ [C][U] GPU + HBM3: measured on the lab GPU (Phase 2)
- ☐ [C] AttAcc simulator (HBM-PIM attention) as a digital-PIM baseline
- ☐ [C] Head-to-head at **equal accuracy** and **equal area / power**: tokens/s, J/token, tokens/s/W, tokens/s/mm²
- ☐ [C] Sensitivity: ADC energy, cell bits, batch size, context length, temperature

### Phase 6 — Paper
- ☐ [C][U] Figures and tables from simulation and measurement only
- ☐ [U][C] Draft; [P] review
- ☐ [C] Artifact: scripts + configs to reproduce every figure (PDK-dependent parts documented, not shared)
- ☐ [U] Locate the unverified Northern IC Innovation Center CN filing on CNIPA before submission

### Later — Agentic SkipStack (future-work section)
- ☐ KV persistence across tool calls in the DRAM dies; many concurrent agent sessions; frozen base model + digital LoRA adapters; agent-driven design-space exploration

---

## 3. How to publish it

### What reviewers will require
1. **Full-stack simulated evaluation** with established tools (Phases 1, 4) — not analytical estimates.
2. **Accuracy on real LLMs** (≥ 7B, C4 calibration, published-number reproduction) **including analog noise** (aihwkit).
3. **Fair baselines** at equal accuracy and equal area/power: GPU (measured), Raptor-style, HBM-PIM.
4. **Feasibility answers** for the three known objections: capacity (crossbar dies per model), retention/drift at stack temperature (HotSpot), analog variability (aihwkit).
5. **Ablations**: dense vs 2:4 vs pruned + reordered; OU height; ADC sharing; bits per cell.
6. **Reproducibility**: open scripts and configs.

### Venues (typical deadlines — always check the current call for papers)
| Venue | Type | Fit | Typical deadline |
|---|---|---|---|
| **IEEE Computer Architecture Letters (CAL)** | 4-page letter, rolling | Fast way to stake the idea once the tile + LLM-mask results exist (GMR was a CAL paper) | Rolling |
| **DAC / ICCAD / DATE** | Design-automation conferences | Strong fit: CIM, 3D integration, circuit + system simulation (CHIME at DATE, Tri-Stack-PIM at ICCAD) | DAC ~Nov, DATE ~Sep, ICCAD ~Apr |
| **ESWEEK (CODES+ISSS / CASES)**, **ISLPED** | Embedded / low-power | Good fit (ThAME at ESWEEK, HeTraX at ISLPED) | ESWEEK ~Apr, ISLPED ~Mar |
| **ISCA / MICRO / HPCA / ASPLOS** | Top architecture | Highest bar: full evaluation vs Raptor-class baselines (Raptor at ISCA) | ISCA ~Nov, MICRO ~Apr, HPCA ~Jul–Aug, ASPLOS multiple cycles |
| **IEEE TCAD / TVLSI / JETCAS** | Journals | Extended version with circuit detail | Rolling |

### Recommended path
1. **Short paper / letter (~3–4 months):** Spectre tile results + LLM-mask crossbar analysis + measured accuracy → IEEE CAL, or a DATE/DAC short paper.
2. **Full paper (~6–9 months):** complete stack simulation, Raptor/GPU comparison at iso-area, analog-noise accuracy, thermal and capacity → DAC/ICCAD, then MICRO/HPCA/ISCA if the results are strong.
3. **Patent first, if wanted:** file through the institute IP cell before the first public disclosure (rules on grace periods differ by country; Europe has none).
4. Post on arXiv only after (3) is settled.
