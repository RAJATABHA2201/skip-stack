"""First-order energy per decode token: GPU + HBM vs Raptor-style logic-on-3D-DRAM vs SkipStack.

ANALYTICAL ESTIMATE, not a simulation: event counts per token come from the model shapes (workload.py) and,
for SkipStack, from MEASURED pruning-mask statistics (ADC bits and skippable conversions per operation unit,
recomputed here with tilestats.analyze); each event is multiplied by a published per-event energy from
skipstack/energy_params.json (every value carries its source). Three corners: optimistic / nominal / conservative.

Counted per token (batch B, context L):
  GPU, Raptor  weights read once per batch step (amortised over B) + KV read + MACs
  SkipStack    ADC conversions (bit-serial inputs x weight slices x OU groups x columns, minus skipped ones,
               each costing E(bits) = FOM_W * 2^bits) + cell reads + wordline drives + shift-add
               + KV read and attention MACs near-bank on the DRAM dies (no off-stack I/O)
               Nothing is amortised over the batch: every token needs its own conversions.
Not counted: static/leakage power, softmax/norm/activation functions, host traffic, prefill.

Run:  python -m skipstack.energy [--model llama-2-7b] [--ctx 4096] [--batch 1 32] [--bc 2]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .reorder import reorder
from .tilestats import adc_bits, iter_masks
from .workload import MODELS, decode_cost

PARAMS = Path(__file__).with_name("energy_params.json")
CORNERS = ("optimistic", "nominal", "conservative")

# SkipStack configurations: label -> (run directory or None for dense, reorder method, accuracy note)
CONFIGS = {
    "dense": (None, "none", "dense"),
    "Wanda 50%": ("runs/smollm2-135m_wanda_unstructured_s50", "none", "PPL 33.9 on SmolLM2"),
    "2:4": ("runs/smollm2-135m_wanda_2-4", "none", "PPL 111 on SmolLM2"),
    "Wanda 80% + sort": ("runs/smollm2-135m_wanda_unstructured_s80", "rowsort", "accuracy collapsed on SmolLM2"),
}


def mask_stats(run: str | None, method: str, k: int, bc: int, adc_group: int) -> dict:
    """Fraction of ADC conversions skipped and mean ADC bits per (shared) conversion, from measured masks."""
    if run is None:
        return {"skip": 0.0, "bits": float(adc_bits(np.array(k), bc)), "density": 1.0}
    conv = skipped = nnz = cells = 0
    e2 = 0.0  # sum of 2^bits over performed conversions (ADC energy ~ 2^bits, so average 2^bits, not bits)
    for _layer, _name, X in iter_masks(Path(run), False, 0):
        Y = reorder(X, method, k).astype(np.int32)
        Y = np.pad(Y, ((0, -Y.shape[0] % k), (0, -Y.shape[1] % adc_group)))
        G = Y.reshape(-1, k, Y.shape[1]).sum(1)                      # non-zeros per (OU, column)
        worst = adc_bits(G, bc).reshape(G.shape[0], -1, adc_group).max(2)  # shared ADC: worst column sets bits
        worst = np.repeat(worst, adc_group, axis=1)
        conv += G.size
        skipped += int((G == 0).sum())
        e2 += float((2.0 ** worst)[G > 0].sum())
        nnz += int(X.sum())
        cells += X.size
    done = conv - skipped
    return {"skip": skipped / conv, "bits": math.log2(e2 / max(done, 1)), "density": nnz / cells}


def counts(cfg, ctx: int) -> dict:
    c = decode_cost(cfg, ctx)
    shapes = [(i, o) for _, i, o in cfg.linear_shapes()] * cfg.layers + [(cfg.hidden, cfg.vocab)]  # + lm_head
    return {"weights": sum(i * o for i, o in shapes), "shapes": shapes,
            "kv_bytes": c["kv_GB_read"] * 1e9, "attn_mac": c["attn_GMAC"] * 1e9}


def gpu_like(n: dict, B: int, e_mem_bit: float, e_mac: float, e_onchip_bit: float, wbytes: float = 2.0) -> dict:
    wbits = n["weights"] * wbytes * 8 / B
    kvbits = n["kv_bytes"] * 8
    macs = n["weights"] + n["attn_mac"]
    return {"weight traffic": wbits * (e_mem_bit + e_onchip_bit), "KV traffic": kvbits * (e_mem_bit + e_onchip_bit),
            "MACs": macs * e_mac}


def skipstack(n: dict, st: dict, p: dict, k: int, bc: int, wbits_int: int, in_bits: int) -> dict:
    slices = math.ceil(wbits_int / bc) * 2                       # differential: separate + and - arrays
    groups = sum(math.ceil(i / k) * o for i, o in n["shapes"])    # (OU, column) pairs per input bit per slice
    conv = groups * slices * in_bits * (1 - st["skip"])
    e_conv = p["adc_fom_walden_fJ"] * 1e-15 * 2 ** st["bits"]
    cells = n["weights"] * slices * in_bits                      # every cell is read once per input bit
    rows = sum(i * math.ceil(o / p["tile"]) for i, o in n["shapes"]) * slices * in_bits
    return {"ADC": conv * e_conv,
            "array reads": cells * st["density"] * p["cell_read_fJ"] * 1e-15,
            "wordline drive": rows * p["wordline_fJ"] * 1e-15,
            "shift-add": conv * p["shift_add_fJ"] * 1e-15,
            # INT8 inputs up to the crossbar dies, 16-bit outputs down to the logic die
            "vertical links": sum(i * 8 + o * 16 for i, o in n["shapes"]) * p["vertical_pJ_bit"] * 1e-12,
            # same 3D-DRAM technology as the Raptor-style baseline
            "KV traffic": n["kv_bytes"] * 8 * p["dram3d_read_pJ_bit"] * 1e-12,
            "attention MACs": n["attn_mac"] * p["digital_mac_pJ"] * 1e-12}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="llama-2-7b")
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--batch", type=int, nargs="+", default=[1, 32])
    ap.add_argument("--bc", type=int, default=2, help="bits per cell")
    ap.add_argument("--k", type=int, default=8, help="OU height (rows active per conversion)")
    ap.add_argument("--adc-group", type=int, default=8)
    ap.add_argument("--wbits", type=int, default=8)
    ap.add_argument("--in-bits", type=int, default=8)
    ap.add_argument("--out", type=Path, default=Path("runs/energy.json"))
    a = ap.parse_args()

    P = json.loads(PARAMS.read_text())
    val = lambda name, corner: P[name]["value"][CORNERS.index(corner)]  # noqa: E731
    n = counts(MODELS[a.model], a.ctx)
    stats = {lab: mask_stats(run, meth, a.k, a.bc, a.adc_group) for lab, (run, meth, _) in CONFIGS.items()}

    res = {"model": a.model, "ctx": a.ctx, "bc": a.bc, "k": a.k, "mask_stats": stats, "corners": {}}
    for corner in CORNERS:
        g = {name: val(name, corner) for name in P}
        rows = {}
        for B in a.batch:
            rows[f"GPU + HBM3, batch {B}"] = gpu_like(n, B, g["hbm_pJ_bit"] * 1e-12, g["gpu_mac_pJ"] * 1e-12,
                                                       g["gpu_onchip_pJ_bit"] * 1e-12)
            rows[f"Raptor-style, batch {B}"] = gpu_like(n, B, g["dram3d_read_pJ_bit"] * 1e-12,
                                                         g["digital_mac_pJ"] * 1e-12, 0.0)
        for lab in CONFIGS:
            rows[f"SkipStack {lab}"] = skipstack(n, stats[lab], g, a.k, a.bc, a.wbits, a.in_bits)
        res["corners"][corner] = {r: {"total_J": sum(v.values()), **v} for r, v in rows.items()}
        # batch size above which the Raptor-style design (weight reads amortised over the batch) uses less energy
        r1 = gpu_like(n, 1, g["dram3d_read_pJ_bit"] * 1e-12, g["digital_mac_pJ"] * 1e-12, 0.0)
        res["corners"][corner]["breakeven_batch_vs_raptor"] = {
            lab: (r1["weight traffic"] / max(sum(rows[f"SkipStack {lab}"].values()) - r1["KV traffic"] - r1["MACs"], 1e-30)
                  if sum(rows[f"SkipStack {lab}"].values()) > r1["KV traffic"] + r1["MACs"] else float("inf"))
            for lab in CONFIGS}

    a.out.write_text(json.dumps(res, indent=1))
    print(f"{a.model}, decode, context {a.ctx}, Bc={a.bc}, k={a.k}: energy per token in mJ  (ANALYTICAL ESTIMATE)")
    print("mask stats (measured on SmolLM2-135M masks, applied to the target model's shapes):")
    for lab, s in stats.items():
        print(f"  {lab:18} skip {s['skip']:.3f}  ADC bits {s['bits']:.2f}  density {s['density']:.2f}")
    print(f"\n{'configuration':32}" + "".join(f"{c:>14}" for c in CORNERS))
    rows = [r for r in res["corners"]["nominal"] if r != "breakeven_batch_vs_raptor"]
    for r in rows:
        print(f"{r:32}" + "".join(f"{res['corners'][c][r]['total_J'] * 1e3:>14.2f}" for c in CORNERS))
    print("\nbreak-even batch vs Raptor-style (SkipStack uses less energy below this batch size):")
    for lab in CONFIGS:
        print(f"  {lab:30}" + "".join(f"{res['corners'][c]['breakeven_batch_vs_raptor'][lab]:>14.1f}" for c in CORNERS))
    print("\nnominal breakdown (mJ/token):")
    for r in rows:
        parts = {k: v for k, v in res["corners"]["nominal"][r].items() if k != "total_J"}
        print(f"  {r:30}" + ", ".join(f"{k} {v * 1e3:.1f}" for k, v in parts.items()))
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
