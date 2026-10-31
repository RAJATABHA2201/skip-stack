# SkipStack — Workload Specification (Phase 1)

SkipStack is a 3D-stacked memory with in-memory compute for pruned LLM inference: analog crossbar
compute dies (ReRAM/PCM, 1T1R) hold the pruned weights, which stay in place; DRAM dies with
near-bank digital compute hold the KV cache; the base logic die holds sparse indexing, routing,
accumulation and control.

## 1. Inference phase

| Item | Choice | Reason |
|---|---|---|
| Phase | **Decode** (token by token), batch 1–8 | Matrix–vector bound and limited by weight movement: the compute-in-memory sweet spot. Prefill is reported separately or offloaded to the host. |
| Context | 2K and 4K tokens | Sets KV-cache traffic on the DRAM dies. |
| Main metrics | J/token, tokens/s, mm², arrays, ADC conversions, WikiText-2 perplexity | The review's gaps G1–G4: hardware metrics and accuracy reported together. |

## 2. Models

| Name | HF repo | Role | Crossbar shapes (R=in × C=out) |
|---|---|---|---|
| smollm2-135m | HuggingFaceTB/SmolLM2-135M | smoke test | 576×576, 576×192, 576×1536, 1536×576 |
| tinyllama-1.1b | TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T | development (Llama-2 architecture) | 2048×2048, 2048×256, 2048×5632, 5632×2048 |
| qwen2.5-1.5b | Qwen/Qwen2.5-1.5B | development (heavy GQA) | 1536×1536, 1536×256, 1536×8960, 8960×1536 |
| **llama-2-7b** | NousResearch/Llama-2-7b-hf (ungated mirror) | **primary**: Wanda/SparseGPT reference results | 4096×4096 (Q,K,V,O), 4096×11008, 11008×4096 |
| llama-3.1-8b | meta-llama/Llama-3.1-8B (gated) | stretch | 4096×1024 (K,V), 4096×14336, 14336×4096 |

Prunable weights = all decoder-layer projections. Embeddings and lm_head stay dense, as in Wanda and SparseGPT.

## 3. Sparsity patterns (one-shot pruning, no retraining)

| Pattern | Levels | Generator |
|---|---|---|
| Unstructured | 30, 40, 50, 60, 70, 80, 90 % | Wanda (main), magnitude (ablation), SparseGPT (later) |
| N:M | 2:4, 4:8 (50 %) | Wanda; groups run along the **input** dimension, which becomes crossbar **rows** |
| Block-B | B ∈ {16, 32, 64}, 50–90 % | Wanda metric summed per B×B block (crossbar-aligned) |
| Non-uniform per layer | OWL | later |

Weight precision: INT8 (main) and INT4. Cells: 1–2 bits/cell, differential encoding.

## 4. Mapping convention

`nn.Linear.weight` is `[out, in]`. Crossbar matrix = Wᵀ: inputs drive rows (R = in), outputs are
read on columns (C = out). N:M groups therefore fall along crossbar rows: any aligned M-row
operation unit (OU) has exactly N non-zeros per column, so mask-based ADC precision is
deterministic for N:M.

## 5. Baseline numbers (dense, `python -m skipstack.workload`)

Decode, batch 1, context 4K; crossbar 8-bit weights, 2 bits/cell, differential (S = 8):

| Model | Prunable | GMAC/token | FP16 weights | KV/token | GPU bound (3.35 TB/s) | Dense arrays @256 |
|---|---|---|---|---|---|---|
| tinyllama-1.1b | 0.97 B | 1.03 | 2.1 GB | 23 KB | ~1550 tok/s | 118 K |
| llama-2-7b | 6.48 B | 6.61 | 13.2 GB | 524 KB | ~218 tok/s | 791 K |
| llama-3.1-8b | 6.98 B | 7.50 | 15.0 GB | 131 KB | ~215 tok/s | 852 K |

## 6. Artifacts produced per run (`runs/<model>_<method>_<pattern>/`)

- `masks/layer_XXX.npz`: packed keep-masks per projection plus Wanda input-channel norms (used later for reordering)
- `meta.json`: achieved sparsity and perplexity
- `tilestats.json` / `tilestats_random.json`: RQ1 statistics for real masks vs. an i.i.d. null model
