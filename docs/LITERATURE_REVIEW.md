# SkipStack — Literature Review and Novelty Assessment

Review date: November 2026. Four parallel searches over primary sources (arXiv, publisher and author pages, full PDFs where available):
(A) analog CIM for transformers/LLMs, (B) 3D-DRAM / HBM processing-in-memory, (C) sparsity in crossbar CIM, (D) agentic AI inference hardware.
"Verified" = read from a primary source. Items marked UNVERIFIED must be checked before formal citation. A non-lawyer patent search follows in Section 6.

---

## 1. Verdict in one paragraph

No published design or patent was found that places **weight-stationary analog NVM crossbar compute dies inside one 3D-DRAM stack together with DRAM dies that hold the KV cache and run attention**, for LLM decode. Every ingredient has prior art: digital compute on 3D-DRAM (Raptor, Tri-Stack-PIM, H²-LLM, Stratum), NVM-for-weights + DRAM-for-KV as separate 2.5D chiplets (CHIME, ThAME), analog ReRAM tiers stacked with logic (HeTraX, H3DAtten), and weight-stationary 3D analog NVM for LLMs without a DRAM/KV tier (IBM). The **combination** is new. On the pruning side, crossbar row reordering (GMR, Lin et al., SWS) and mask-aware ADC resolution (TinyADC) are **already published for CNNs**; what is new is applying retraining-free one-shot LLM pruning (Wanda) to analog-crossbar OU/ADC geometry and explaining why it works for LLMs.

## 2. Final novelty statements

**Primary (architecture).** *No published paper or patent was found (November 2026) describing an LLM-decode architecture like SkipStack, which vertically integrates weight-stationary analog non-volatile (1T1R ReRAM/PCM) crossbar dies inside a single hybrid-bonded/TSV 3D-DRAM stack (Raptor-style), together with DRAM dies that hold the KV cache and execute attention with near-bank compute and a shared base logic die, so that pruned weights are programmed once and never move per token.*

**Supporting (pruning co-design).** *To our knowledge, retraining-free one-shot LLM pruning (Wanda) has not previously been analyzed on analog-crossbar tile / operation-unit / ADC geometry. We find: LLM masks are statistically indistinguishable from random masks at crossbar scale, density reordering (known from CNN work, GMR) recovers skippable ADC conversions at high sparsity because Wanda's activation-norm term makes input-channel densities uneven, and hardware-standard 2:4 masks give a guaranteed lower ADC resolution without the retraining that TinyADC-style methods need.*

**Methodological.** Every crossbar-sparsity effect is evaluated against an i.i.d. random-mask null model at the same sparsity (not found in prior crossbar work; modest contribution).

**Do NOT claim:** first 3D analog CIM for transformers (HeTraX, H3DAtten, IBM); first RRAM + DRAM for LLMs (CHIME, ThAME); crossbar row reordering (GMR, Lin et al., SWS, RePIM); mask-aware / sparsity-aware ADC resolution (TinyADC, Ibrayev et al., Xue et al.); OU-level sparsity skipping (SRE). Also define "weight-stationary" precisely (weights resident in the array, zero weight traffic): Raptor calls itself weight-stationary but streams weights from DRAM every step.

---

## 3. Closest prior work to the architecture (claim C1)

| Work | Venue | What it does | Analog? | Weights read per token? | Integration | Difference from SkipStack |
|---|---|---|---|---|---|---|
| Raptor (d-Matrix; Nair, Hadidi, …, Bhoja) | ISCA 2026; Hot Chips 2026 | N4P logic die face-to-face bonded on one 3D-DRAM die; ~100 TB/s, 32 GB/card; 4.71× tok/s vs HBM (simulation; same 10-PFLOPS logic, only memory BW/capacity changed; decode, batch 32) | Digital | Yes (streamed from DRAM to weight buffers) | 3D logic-on-DRAM | No NVM, no analog, no pruning |
| Tri-Stack-PIM (Jia et al.) | ICCAD 2026 | DRAM die + mature-node buffer die + advanced-node MAC die; attention only | Digital | Yes | 3-die hybrid bond + TSV | All-DRAM storage |
| H²-LLM (Li et al., PKU) | ISCA 2025 | Hybrid-bonded logic-on-DRAM for low-batch edge LLMs | Digital | Yes | 3D | DRAM only |
| Stratum (Pan et al.) | MICRO 2025 | Monolithic 3D DRAM + near-memory logic; MoE tiering | Digital | Activated experts | 3D + interposer | DRAM only |
| TokenStack (Li et al.) | arXiv 2026 | HBM4 stack with heterogeneous layers (capacity + PIM for hot KV) | Digital | Yes | 3D | All DRAM |
| HBM-PIM / Aquabolt-XL (Samsung) | ISCA 2021 | SIMD units inside HBM2 dies | Digital | Yes | In-HBM | Dense, digital |
| AttAcc; NeuPIMs; Duplex; TransPIM; IANUS | ASPLOS'24; ASPLOS'24; MICRO'24; HPCA'22; ASPLOS'24 | HBM-PIM for attention / low-Op/B work; xPU for FC | Digital | Yes | HBM | Weights stream to xPU |
| **HALO** (Negi, Roy) | arXiv 2510.02675 (no venue found) | 8T-SRAM analog CiM for **prefill**; HBM compute-in-DRAM for **decode** | Analog (SRAM) + digital | Decode: yes, from HBM | **2.5D** co-packaged with HBM | Inverse split; SRAM not NVM; beside, not inside, the stack |
| **CHIME** (Chen, …, Rosing) | DATE 2026 (archive URL; PDF 404) | M3D RRAM chiplet holds FFN weights; M3D DRAM chiplet holds KV + attention; decode; edge VLMs ≤ 3B | **Digital** near-memory (explicitly rejects analog for variability) | Read locally from RRAM | **2.5D** UCIe chiplets | Not analog, not one stack, no pruning |
| **ThAME** (Dhingra, Pal, Doppa, Pande) | ESWEEK 2026 | 3D FeFET-NAND (MoE expert weights) hybrid-bonded to digital systolic base die; HBM-PNM chiplets hold KV and run attention | Digital (FeFET = storage) | Yes, locally | **2.5D** chiplets on interposer | Not analog CIM; separate chiplets; MoE only; no pruning |
| ReXpert (Shao et al.) | arXiv 2608.13962 | Resident ReRAM pool for MoE expert weights, digital FP8 PEs; GPUs do attention/KV | Digital | Locally | 2.5D | No DRAM stack, not analog |
| **HeTraX** (Dhingra, Doppa, Pande) | ISLPED 2024 | TSV stack: logic tiers for attention + **analog ReRAM crossbar tier** (128×128, 2 b/cell, 8-bit ADC) for FFN; 3D-DRAM supplies weights | **Analog** | **Yes: FFN weights rewritten into ReRAM every layer** | 3D | Not weight-stationary; encoder models; DRAM is not a KV/attention die |
| **IBM 3D analog IMC for MoE** (Büchel et al.) | Nature Computational Science, Jan 2025 | One MoE expert per 3D NVM analog tier; all weights on-chip and stationary | **Analog** | No | 3D NVM (abstract) | No DRAM KV / attention tier described |
| H3DAtten (Li, …, Yu) | IEEE TVLSI 2023 | 5-tier stack: analog RRAM CIM for linear weights + SRAM digital CIM for attention | Analog + digital | No | 3D | Vision transformers; SRAM, no KV cache |
| M3D-SFP (Yang et al.) | UNVERIFIED | Monolithic 3D analog RRAM (weights) + CFET 2T0C gain cell (attention) | Analog | No | Monolithic 3D | Prototype scale (128 Kb), generic transformer |
| ReRAM-on-Logic LLM accelerator (Dong et al.) | ISSCC 2026 (31.1) | 55 nm ReRAM dies bonded on logic, ~8 MB/die, VQ weights, speculative decoding | Near-memory (analog not indicated) | Read from ReRAM | 3D | No DRAM; tiny capacity |
| PRIMAL; HaLoRA; CHIPSMORE | ISCAS 2026; TODAES; arXiv 2026 | RRAM analog CIM for frozen LLM weights + SRAM for LoRA | Analog | No | 2D / chiplets | No DRAM stack |
| PIM-LLM | arXiv 2025 | RRAM crossbars for 1-bit LLM projections | Analog | No | 2D | 1-bit, no DRAM stack |
| X-Former; ReTransformer | arXiv 2023; ICCAD 2020 | ReRAM/NVM crossbars for transformers | Analog | No | 2D | Encoders, 2D |
| HPIM; CompAir; Sangam; PIM-AI; Helios; LaMoSys3.5D | arXiv 2025–26 | DRAM/SRAM PIM hybrids for LLMs | Digital | Yes | various | DRAM only |
| High Bandwidth Flash (SanDisk + SK hynix) | Industry 2025–26 | HBM-like NAND stack as weight capacity tier | **Storage only** | Yes | 3D | No compute |
| Cambricon-LLM; KVNAND; 3D-NAND PIM | MICRO'24; arXiv'25; ICCD'25 | Compute in/near flash for LLMs | Not stated | In-flash | — | Not DRAM-stacked |

Feasibility supports: **Analog Foundation Models** (Büchel et al., NeurIPS 2025) show hardware-aware training lets Phi-3-mini / Llama-3.2-1B tolerate analog noise; Rasch et al. (Nature Communications 2023); Leroux et al. (Nature Computational Science 2025) do attention in analog gain cells (complementary to our DRAM attention).

Risks reviewers will raise (from this literature): **capacity** (ReRAM-on-logic silicon ~8 MB/die at 55 nm vs 32 GB per Raptor card; a 7B model needs ~52 G cells at INT8, 2 b/cell, differential), **retention/drift at stack temperatures** (Raptor reports junction temperatures up to 105 °C), **analog variability** (CHIME's reason for rejecting analog).

## 4. Prior work on the pruning side (claims C2–C5)

| Work | Venue | What it does | Overlap |
|---|---|---|---|
| Sparse ReRAM Engine (SRE; Yang et al.) | ISCA 2019 | OU-based execution; OU-row/column weight compression; skips zero inputs | Origin of OU skipping (we assume it) |
| **GMR** (Mikhailenko, Nakamoto, Feinberg, Ipek) | IEEE CAL 2020 | Sorts crossbar rows then columns by density (per crossbar block) to create all-zero crossbars; zero accuracy loss; CNNs; −28% energy at 64×64 | **Same mechanism as our reordering** |
| Lin, Zhu, Wang, Xie | ASP-DAC 2019 | k-means on zero patterns of columns to eliminate all-zero crossbars | Reordering by zero-pattern clustering |
| **SWS** (Farias, Kung) | ISCAS 2025 | Sorts crossbar rows by magnitude for unstructured-sparse ViT/BERT/GPT-2; −89.5% ADC energy on sparse BERT | Closest LLM-adjacent reordering work |
| RePIM (Tsai et al.) | DAC 2021 | Reported: row reordering for all-zero OU columns (mechanism UNVERIFIED) | OU-level reordering |
| **TinyADC** (Yuan et al.) | DATE 2021 | Fixes non-zeros per crossbar column (ADMM retraining) → lower ADC resolution, same log formula | **Mask-aware ADC principle** |
| Ibrayev, Garg, Chakraborty, Roy | arXiv 2024 | Column-balanced power-of-2 sparsity; shared-ADC precision set by least-sparse column | Mask-aware shared ADC |
| Xue et al. | DATE 2023 | ≤ n non-zeros per bitline per array → 2–3-bit ADC | Mask-aware ADC |
| PIM-Prune; ReaLPrune; Liang et al.; ReCom; APQ; CRIMP; SME; TraNNsformer | DAC'20; arXiv/TETC; IEEE Access'18; DATE'18; TPDS'23; TECS'23; arXiv'21; ICCAD'17 | Crossbar-aware pruning for CNNs (all retrained) | Crossbar-aware pruning is mature for CNNs |
| Channel Permutations for N:M (Pool, Yu); RIA; PermLLM | NeurIPS 2021; ICLR 2024; NeurIPS 2025 | Permute input channels, then prune N:M | Fixes our "reordering breaks N:M" caution: permute first, then prune |
| FlexCiM / FLOW | arXiv 2025 | LLM N:M sparsity on a **digital** CIM macro | LLM sparsity on CIM, but no ADC |
| Block-diagonal sparse LLMs on CIM (de Lima et al.) | CCMCC 2025 | Mapping structured sparse LLMs on CIM | Structured, fine-tuned |
| HyFlexPIM | ISCA 2025 | SVD-based compression co-designed with SLC/MLC RRAM | Compression + RRAM precision, not pruning |

Verdicts: **C2** (one-shot LLM pruning co-designed with analog crossbar OU/ADC geometry): novel as a combination. **C3** (reordering): mechanism anticipated (GMR, Lin, SWS); new = LLM masks ≈ random at crossbar scale, the activation-norm explanation, gains counted in OU ADC conversions. **C4** (mask-aware ADC): principle anticipated (TinyADC); new = standard 2:4 masks from one-shot pruners satisfy it without retraining; the N:M/reordering conflict is resolved by permute-then-prune. **C5** (i.i.d. null model): not found in crossbar literature; modest, methodological.

## 5. Agentic AI workloads (future work)

| Work | Venue | Finding relevant to hardware |
|---|---|---|
| Agentic AI Workload Characteristics (Yuan, Nayak, Kundu, Talati) | IISWC 2026 | With context caching, agentic serving becomes decode-dominated and depends on long-lived KV state |
| The Cost of Dynamic Reasoning (Kim, Shin, Chung, Rhu) | HPCA 2026 | First system-level characterization of agents; high infrastructure/power cost |
| AgentSysBench (Chang et al.) | arXiv 2026 | Sessions hold idle state for minutes to hours; state offload cuts memory 4.6× |
| Sutradhara (Biswas et al.); CPU-centric agentic AI (Raj et al.) | arXiv 2026 | Tool calls are a large share of latency (30–85% / up to 90.6%) |
| Memory-centric KV-cache servers (Kiyawat, Skadron) | HotInfra 2026 | 75–95% KV reuse in multi-agent workloads; decode ~0.5 ops/byte |
| Continuum; TokenCake; KVFlow; CacheWise | arXiv 2026; EuroSys'27; NeurIPS 2025; arXiv 2026 | KV pinning with TTL across tool calls; agent-aware prefix caching and eviction |
| PLENA | ISCA 2026 | Long-context agentic inference hits bandwidth and capacity walls |
| SpecPIM; SuffixDecoding | ASPLOS 2024; NeurIPS 2025 | Speculative decoding on PIM; agent outputs are repetitive (suffix drafting) |
| PRIMAL; HaLoRA | ISCAS 2026; TODAES | Frozen weights in RRAM + LoRA adapters in SRAM; adapter swap instead of rewrite |
| ChatNeuroSim (Lee, Yu); Beacon; LLM-DSE | arXiv 2026; arXiv 2026; arXiv 2025 | LLM agents driving CIM / accelerator design-space exploration |

Gap: no work runs analog CIM for agentic workloads. Directions for SkipStack: (1) frozen base model in crossbars + per-tool LoRA adapters in digital memory (never rewrite ReRAM); (2) agent-session KV persistence and shared-prefix storage in the DRAM dies, pinned across tool calls; (3) interleave many low-batch agent sessions through the weight-stationary crossbars during tool stalls; (4) on-stack speculative decoding (draft model in spare crossbars, suffix drafting for repetitive tool-call JSON); (5) specialist small models / MoE experts on separate crossbar dies; (6) agent-in-the-loop design-space exploration of tile size, OU height, ADC bits and sparsity, driven by agentic traces. Open risks: analog noise compounding over multi-step reasoning and tool-call validity; prefill does not vanish (tool results add tokens each turn); DRAM capacity bounds concurrent sessions.

## 6. Patent search (November 2026; non-lawyer search, not legal advice)

Method: keyword web search plus reading each patent's abstract/claims on Google Patents (EP filings on the EPO server). Google Patents' query endpoint, Espacenet, Patentscope, CNIPA and USPTO full text were not reachable; applications filed after ~May 2025 are not yet published.

**Verdict.** No patent or application found claims or discloses SkipStack's main combination (analog NVM crossbar compute dies + DRAM dies holding the KV cache and running attention near-bank + logic die, in one stack, for LLM decode). The hardware skeleton is close to two granted patents, and each half of the system is well covered separately.

| Patent | Assignee | Status | What it covers | Closeness |
|---|---|---|---|---|
| US11989141B2 / US12639236B2 | Micron | Granted 2024 / 2026 (priority 2019) | Controller die + memory-die stack + "neuromorphic layers"; dependent claims: DRAM dies (cl. 7), PCM (cl. 8), memristor (cl. 9), TSVs; weights programmed into the layers | **Closest skeleton**; no LLM, KV, attention or ADC control. '236 drops DRAM from the independent claims |
| US11531871B2 | Samsung | Granted 2022 | Logic die + TSV-stacked neuromorphic core dies (memristor synapses, ADC) + a memory core die storing results | Close skeleton; not transformers/KV; logic die supplies the weights |
| US11410026B2 | Samsung | Granted 2022 | Synaptic cores in HBM core dies + logic die (DRAM/PCM/ReRAM/MRAM listed) | NVM compute inside HBM dies; no separate KV DRAM dies |
| US20250203881A1 (+ EP4571746/497/527) | Hangzhou Zhicun (WitMem) | Pending | Analog CIM chips + separate ADC/DAC peripheral chip + interposer; DRAM optional in the interposer | Analog CIM + logic + optional DRAM in a package; not LLM/KV |
| US12648157B2 | IBM | Granted 2026 | DRAM + NVM + logic regions on HBM dies (process/structure) | NVM as storage in HBM |
| WO2024057114A1; US20250217440A1 | IBM | Ceased / pending | 3D analog resistive tiers, one MoE expert per tier; multi-tier analog IMC | Analog 3D NVM, no DRAM/KV |
| US20260056891A1 (family US12353985B2) | d-Matrix | Pending | Stacked digital SRAM in-memory-compute chiplets + memory (Raptor-style); LLM, KV in LPDDR/stash | Digital |
| US20250292066A1 | SK hynix | Pending | PIM devices storing K/V and computing multi-head attention | The "KV + attention in DRAM PIM" half |
| US12656968B2; US20240403254A1; US20250028563A1 | Samsung; Google; U. Michigan | Granted / pending | PIM-HBM; 3D-DRAM chiplets for LLM serving; GDDR6 PIM transformer accelerator | Digital DRAM PIM |
| US12321603B2; US12572786B2; US12430274B2; Kepler US11637090B2; TSMC US11171076B2 | Macronix; IBM; SanDisk; Kepler; TSMC | Granted | NVM stacked with logic/DRAM as weight storage; compute on logic | NVM as storage |
| US11397886B2; US12165048B2; US12640198B2; US11620505B2 | SanDisk; Google; Samsung | Granted | Stacked analog/NVM compute (crossbar stacks, NVM+CMOS pairs) | Analog NVM stacks, no DRAM |
| US11544540B2 | HPE | Granted 2023 | Pruned crossbar columns → sense amps/ADCs powered off | Prior art: pruning-driven ADC skipping |
| US12288142B2 | Qualcomm | Granted 2025 | Re-sequence weights by sparsity and inputs to match (SRAM CIM) | Prior art: row/input permutation |
| US11929141B2 | Purdue | Granted 2024 | Sparsity selects ADC precision (sub-ADCs) | Prior art: sparsity-set ADC precision |
| US12154034B2 | Shanghai Jiao Tong Univ. | Granted 2024 | Crossbar-aware row/column/block pruning, skipping deleted rows | Pruning prior art |
| CN121352033A | Iluvatar CoreX | Published (filed Dec 2025) | RRAM in-memory computing server for MoE experts; attention/routing on a GPU client | Near miss: no DRAM layer, not stacked (Baidu Baike listing; claims not read) |
| **No number found** | Northern Integrated Circuit Technology Innovation Center (2025) | UNVERIFIED | Reported only by a PatSnap blog: 3D heterogeneous CIM with a DRAM-PIM top layer for self-attention and RRAM-CIM expert arrays below, for MoE transformers | **Potentially the closest**: must be located on CNIPA before publication |

Also relevant (research, not patents): Peking University (Wang Zongwei, Cai Yimao) heterogeneous CIM integrating capacitorless DRAM with RRAM; the M3D RRAM + 2T0C transformer work (Section 3).

Implications: (1) the novelty claim stands "to our knowledge", but say "no published paper or patent found", not "first"; (2) a patentable claim would rest on the system integration for decode (KV + attention on near-bank DRAM, analog NVM crossbar weights, mask-derived ADC skip/precision control on the logic die), not on any single element; (3) the secondary pruning features (ADC skipping, permutation, sparsity-set ADC bits) are covered by HPE, Qualcomm and Purdue patents; (4) before any filing or publication: locate the Northern IC CN filing, search CNIPA/Espacenet by CPC (G06N3/065 with H01L25/0657 or H10B80), check the forward citations of Micron '141 and Samsung '871, and get a patent attorney's freedom-to-operate review.

## 7. Source links (primary)

Raptor: ramyadhadidi.github.io/files/dMatrix-Raptor-ISCA.pdf · Tri-Stack-PIM: arxiv.org/abs/2611.13644 · HALO: arxiv.org/abs/2510.02675 · CHIME: arxiv.org/abs/2601.19908 · ThAME: arxiv.org/abs/2607.17074 · ReXpert: arxiv.org/abs/2608.13962 · HeTraX: arxiv.org/abs/2408.03397 · IBM 3D AIMC: research.ibm.com/publications/efficient-scaling-of-large-language-models-with-mixture-of-experts-and-3d-analog-in-memory-computing · H3DAtten: wantongli.ucr.edu/projects/2-1project/ · ISSCC 2026 ReRAM-on-logic: arxiv.org/abs/2605.09375 · PRIMAL: arxiv.org/abs/2601.13628 · HaLoRA: arxiv.org/abs/2502.19747 · PIM-LLM: arxiv.org/abs/2504.01994 · Analog Foundation Models: arxiv.org/abs/2505.09663 · Leroux et al.: arxiv.org/abs/2409.19315 · Stratum: arxiv.org/abs/2510.05245 · Helios: arxiv.org/abs/2603.04797 · TokenStack: arxiv.org/abs/2605.05639 · HPIM: arxiv.org/abs/2509.12993 · SRE: ieeexplore.ieee.org/document/8980300 · GMR: osti.gov/pages/servlets/purl/1691454 · Lin et al.: par.nsf.gov/servlets/purl/10111332 · SWS: arxiv.org/abs/2410.11298 · TinyADC: par.nsf.gov/servlets/purl/10310428 · Ibrayev et al.: arxiv.org/abs/2403.13082 · Xue et al.: past.date-conference.com/proceedings-archive/2023/DATA/615.pdf · Pool & Yu: proceedings.neurips.cc (NeurIPS 2021, "Channel Permutations for N:M Sparsity") · FlexCiM: arxiv.org/abs/2504.14365 · Yuan et al. (agentic): arxiv.org/abs/2605.26297 · Kim et al.: arxiv.org/abs/2506.04301 · PLENA: arxiv.org/abs/2509.09505 · Continuum: arxiv.org/abs/2511.02230 · KVFlow: arxiv.org/abs/2507.07400 · SpecPIM: leesou.github.io/publications/2024-2-specpim · SuffixDecoding: arxiv.org/abs/2411.04975 · ChatNeuroSim: arxiv.org/abs/2603.08745 · Beacon: arxiv.org/abs/2608.30932 · Kiyawat & Skadron: cs.virginia.edu/~skadron/Papers/KVserver_hotinfra26.pdf
