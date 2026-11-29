"""SkipStack workload definitions: decoder-only LLM layer shapes and decode-phase cost.

Convention used everywhere in SkipStack: a PyTorch nn.Linear weight has shape [out, in].
On a crossbar the INPUTS drive the rows and the OUTPUTS are read on the columns, so the
crossbar matrix is W^T with R = in_features rows and C = out_features columns.

Run:  python -m skipstack.workload            (prints the workload table)
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class LLMConfig:
    name: str
    hf_repo: str
    hidden: int
    intermediate: int
    layers: int
    heads: int
    kv_heads: int
    vocab: int
    head_dim: int | None = None
    tied_embeddings: bool = False
    role: str = ""

    @property
    def hd(self) -> int:
        return self.head_dim or self.hidden // self.heads

    def linear_shapes(self) -> list[tuple[str, int, int]]:
        """(module name, in_features, out_features) for one decoder layer."""
        d, f = self.hidden, self.intermediate
        q, kv = self.heads * self.hd, self.kv_heads * self.hd
        return [
            ("self_attn.q_proj", d, q),
            ("self_attn.k_proj", d, kv),
            ("self_attn.v_proj", d, kv),
            ("self_attn.o_proj", q, d),
            ("mlp.gate_proj", d, f),
            ("mlp.up_proj", d, f),
            ("mlp.down_proj", f, d),
        ]

    @property
    def linear_params(self) -> int:
        """Prunable weights: all decoder-layer projections (embeddings / lm_head excluded, as in Wanda/SparseGPT)."""
        return self.layers * sum(i * o for _, i, o in self.linear_shapes())

    @property
    def lm_head_params(self) -> int:
        return self.hidden * self.vocab


MODELS: dict[str, LLMConfig] = {
    m.name: m
    for m in [
        LLMConfig("smollm2-135m", "HuggingFaceTB/SmolLM2-135M", 576, 1536, 30, 9, 3, 49152,
                  tied_embeddings=True, role="smoke test (seconds per experiment)"),
        LLMConfig("tinyllama-1.1b", "TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T", 2048, 5632, 22, 32, 4, 32000,
                  role="dev model: Llama-2 architecture, fast local sweeps"),
        LLMConfig("qwen2.5-1.5b", "Qwen/Qwen2.5-1.5B", 1536, 8960, 28, 12, 2, 151936,
                  tied_embeddings=True, role="dev model: aggressive GQA, rectangular FFN"),
        LLMConfig("llama-3.2-1b", "unsloth/Llama-3.2-1B", 2048, 8192, 16, 32, 8, 128256, head_dim=64,
                  tied_embeddings=True, role="PRIMAL's small model (ungated mirror of meta-llama/Llama-3.2-1B)"),
        LLMConfig("llama-2-7b", "NousResearch/Llama-2-7b-hf", 4096, 11008, 32, 32, 32, 32000,
                  role="PRIMARY: Wanda/SparseGPT reference model"),
        LLMConfig("llama-3.1-8b", "meta-llama/Llama-3.1-8B", 4096, 14336, 32, 32, 8, 128256,
                  role="stretch: GQA (4096x1024 K/V), gated repo"),
        LLMConfig("llama-3.1-70b", "meta-llama/Llama-3.1-70B", 8192, 28672, 80, 64, 8, 128256,
                  role="Raptor's dense evaluation model (architecture comparison only, not pruned here)"),
    ]
}


def slices_per_weight(wbits: int, cell_bits: int, differential: bool) -> int:
    """Eq. (1) of the review: S = ceil(Bw/Bc) * (1 + delta_diff)."""
    return math.ceil(wbits / cell_bits) * (2 if differential else 1)


def dense_arrays(cfg: LLMConfig, m: int, S: int) -> int:
    """Eq. (2): ceil(R/m) * ceil(C/m) * S, summed over all decoder-layer projections."""
    per_layer = sum(math.ceil(i / m) * math.ceil(o / m) for _, i, o in cfg.linear_shapes())
    return cfg.layers * per_layer * S


def decode_cost(cfg: LLMConfig, ctx: int, wbytes: float = 2.0, kvbytes: float = 2.0) -> dict:
    """Per-token decode cost at batch 1 and context length `ctx`."""
    lin_mac = cfg.linear_params + cfg.lm_head_params
    attn_mac = cfg.layers * 2 * cfg.heads * cfg.hd * ctx              # QK^T and AV
    kv_per_tok = cfg.layers * 2 * cfg.kv_heads * cfg.hd * kvbytes     # bytes appended per token
    return {
        "linear_GMAC": lin_mac / 1e9,
        "attn_GMAC": attn_mac / 1e9,
        "weight_GB": (cfg.linear_params + cfg.lm_head_params) * wbytes / 1e9,
        "kv_MB_per_token": kv_per_tok / 1e6,
        "kv_GB_read": kv_per_tok * ctx / 1e9,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--wbits", type=int, default=8)
    ap.add_argument("--cell-bits", type=int, default=2)
    ap.add_argument("--single-ended", action="store_true", help="disable differential encoding")
    ap.add_argument("--hbm-tbps", type=float, default=3.35, help="GPU HBM bandwidth for the roofline bound")
    a = ap.parse_args()
    S = slices_per_weight(a.wbits, a.cell_bits, not a.single_ended)

    print(f"Decode, batch 1, ctx={a.ctx}, FP16 weights+KV on GPU; crossbar: {a.wbits}b weights, "
          f"{a.cell_bits}b/cell, S={S} slices/weight\n")
    hdr = f"{'model':16}{'prunable':>10}{'GMAC/tok':>10}{'W GB':>7}{'KV MB/tok':>11}{'KV GB':>7}{'GPU tok/s≤':>12}" \
          + "".join(f"{'arr@'+str(m):>11}" for m in (64, 128, 256))
    print(hdr + "\n" + "-" * len(hdr))
    for cfg in MODELS.values():
        c = decode_cost(cfg, a.ctx)
        bound = a.hbm_tbps * 1e12 / ((c["weight_GB"] + c["kv_GB_read"]) * 1e9)
        print(f"{cfg.name:16}{cfg.linear_params/1e9:>9.2f}B{c['linear_GMAC']:>10.2f}{c['weight_GB']:>7.1f}"
              f"{c['kv_MB_per_token']:>11.3f}{c['kv_GB_read']:>7.2f}{bound:>12.0f}"
              + "".join(f"{dense_arrays(cfg, m, S):>11,}" for m in (64, 128, 256)))

    print("\nPer-layer crossbar shapes (R = in rows, C = out columns):")
    for cfg in MODELS.values():
        shapes = ", ".join(f"{n.split('.')[-1]} {i}x{o}" for n, i, o in cfg.linear_shapes())
        print(f"  {cfg.name:16}{shapes}")


if __name__ == "__main__":
    main()
