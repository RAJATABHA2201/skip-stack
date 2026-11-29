"""Dense (unpruned) SkipStack vs Raptor on Raptor's own Llama-3.1-70B decode workloads: 4K and 64K context.

INTERNAL ROLL-UP under the evidence rule: SIMULATED SKY130 (130 nm) circuit blocks x operation counts
(rollup_raptor.skipstack); Raptor is PUBLISHED (ISCA 2026): tok/s and TPOT digitized from its Fig. 14 (4K) and
Fig. 18 (64K) (their simulation, 4 cards), energy = its silicon-measured 0.376 pJ/bit x DRAM traffic, which leaves out
its N4P logic, SRAM and static power (a LOWER BOUND). SkipStack counts its logic die's SIMULATED blocks L1
(partial-sum reduction) and L2 (bit-plane scheduler, when used), but not its norm/softmax units, die-to-die
links or static power.

Designs (all 8-bit weights and activations, attention at the DRAM banks of our own stack):
  dense            no pruning: 32 rows per conversion, 7-bit SAR (dense 32-row sums reach 96); only if a 7-bit SAR
                   passes its sweep (the 15 ns version fails: INL 4.1 LSB, 17 missing codes)
  dense + WA       no pruning, weight-aware ADC start bit / skip (statistics MEASURED on an unpruned checkpoint)
  dense + WA + bit-planes   the same, plus input bit-plane scheduling on the logic die (exact; activation statistics
                   MEASURED on the largest model run so far and applied to 70B: a transfer, not a 70B measurement)
  2:4 (reference)  the current best pruned design (6-bit SAR)

Run:  python sim/sky130/compare_dense.py            Out: sim/sky130/out/compare_dense.json
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import rollup_raptor as R

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
DIG = R.REPO / "docs/references/raptor_digitized"


def raptor_points(ctx: int) -> dict[int, tuple[float, float]]:
    """batch -> (1/TPOT [1/s], tok/s per card), Raptor 3D-DRAM, Llama-3.1-70B (digitized; batches inferred)."""
    if ctx == 4096:
        f, tag = DIG / "fig14_digitized.txt", "Llama3.1-70B"
    else:
        f, tag = DIG / "fig18_19_digitized.txt", "F18-Llama"
    for line in f.read_text().splitlines():
        if line.startswith(tag) and line.split()[1] == "3D-DRAM":
            vals = [tuple(map(float, p.strip("()").split(","))) for p in line.split("n=")[1].split(None, 1)[1].split()]
            return dict(zip([1, 2, 4, 8, 16, 32, 64], vals))
    raise KeyError(tag)


def raptor(batch: int, ctx: int) -> dict:
    cfg = R.MODELS["llama-3.1-70b"]
    wbytes = cfg.linear_params + cfg.lm_head_params
    kv_tok = cfg.layers * 2 * cfg.kv_heads * cfg.hd
    e_w = wbytes * 8 * R.RAPTOR_PJ_PER_BIT * 1e-12 / batch
    e_kv = (ctx + 1) * kv_tok * 8 * R.RAPTOR_PJ_PER_BIT * 1e-12
    inter, tps_card = raptor_points(ctx)[batch]
    tok_s = tps_card * R.RAPTOR_CARDS_70B
    j = e_w + e_kv
    return {"tpot_ms": 1e3 / inter, "tok_s": tok_s, "J_per_token": j, "tok_per_J": 1 / j, "J_weights": e_w, "J_kv": e_kv,
            "power_W_lower_bound": j * tok_s, "cards": R.RAPTOR_CARDS_70B}


def main() -> None:
    c = R.load_circuits()
    best24 = R.Design(k=32, cols_per_adc=1, pattern="2:4", cell="vwl_1.8_lowG_v2", bitline="met4:1.0", adc_n=6,
                      adc="k32", shmux="k32", kv="pim_bank", shift_add="1.2",
                      logic_die=True, tsv=8)   # TSV traffic counted, 8 ReRAM dies pre-reduce
    dense = replace(best24, pattern="dense", adc_n=7, adc="k32_7b")
    designs = {}
    # plain dense needs a 7-bit SAR in the worst case; only a 7-bit converter that passed its sweep is used
    # (out/adc_k32_7b.json; the 15 ns, 2x-switch version FAILS: out/adc_k32_7b_FAILS_tclk15.json)
    if "k32_7b" in c["adc"] and c["adc"]["k32_7b"].get((7, 7), (0, 0, 1))[2] == 0:
        designs["dense, 7-bit"] = dense
    for stem in ("llama-2-7b-hf_dense", "tinyllama-1.1b-intermediate-step-1431k-3t_dense", "smollm2-135m_dense"):
        f = OUT / f"weight_aware_bits_{stem}_k32.json"
        if not f.exists():
            continue
        w, short = json.loads(f.read_text()), stem.split("_")[0].split("-1.1b")[0]
        if w["max_bits"] <= 6:        # MEASURED: no 32-row conversion of this checkpoint needs 7 bits -> 6-bit SAR
            designs[f"dense+WA 6b ({short})"] = replace(best24, pattern=f"wa:{stem}")
            # + input bit-plane scheduling on the logic die (exact), activation statistics MEASURED on the largest
            # model run so far (act_bitplanes.py), applied to 70B. Only for the first (largest) weight stem: the label
            # does not name the weight stem, so a later, smaller stem must not overwrite it
            if not any("bit-planes" in n for n in designs):
                designs[f"dense+WA 6b + bit-planes ({R.act_stem().split('-intermediate')[0]})"] = \
                    replace(best24, pattern=f"wa:{stem}", act=R.act_stem())
        elif all((7, b) in c["adc"]["k32_7b"] for b in range(1, 8)):
            designs[f"dense+WA 7b ({short})"] = replace(dense, pattern=f"wa:{stem}")
    designs["2:4 (reference)"] = best24
    out = {"evidence": "INTERNAL ROLL-UP of SIMULATED SKY130 (130 nm) blocks; Raptor PUBLISHED (digitized simulation "
                       "points; energy = measured pJ/bit x DRAM traffic, a lower bound)",
           "designs": {n: vars(d) for n, d in designs.items()}, "rows": []}
    for ctx in (4096, 65536):
        batches = sorted(raptor_points(ctx))
        print(f"\nLlama-3.1-70B, {ctx // 1024}K context. Raptor (4 cards) vs SkipStack designs; "
              f"tok/J = tokens per joule (= tokens/s per watt)")
        print(f"{'batch':>5} | {'Raptor TPOT ms':>14} {'tok/s':>7} {'J/tok':>7} {'tok/J':>6} | " +
              " | ".join(f"{n[:34]:>34} TPOT  J/tok tok/J" for n in designs))
        for b in batches:
            r = raptor(b, ctx)
            row = {"ctx": ctx, "batch": b, "raptor": r, "skipstack": {}}
            cells = []
            for n, d in designs.items():
                s = R.skipstack(d, c, b, ctx)
                s["tok_per_J"] = 1 / s["J_per_token"]
                s["power_W"] = s["J_per_token"] * s["tok_s"]
                row["skipstack"][n] = s
                cells.append(f"{'':>34} {s['tpot_ms']:5.2f} {s['J_per_token']:6.3f} {s['tok_per_J']:5.1f}")
            out["rows"].append(row)
            print(f"{b:>5} | {r['tpot_ms']:>14.3f} {r['tok_s']:>7.0f} {r['J_per_token']:>7.3f} {r['tok_per_J']:>6.1f} | "
                  + " | ".join(cells))
    s = R.skipstack(best24, c, 1)                  # same arrays and cells for every design
    out["hardware"] = {"arrays": s["arrays"], "cells": s["cells"], "cell_array_m2_130nm": s["cell_array_mm2"] / 1e6,
                       "raptor_cards": R.RAPTOR_CARDS_70B, "raptor_card_GB": R.RAPTOR_CARD_GB}
    print(f"\nHardware for 8-bit Llama-3.1-70B: SkipStack {s['arrays']:,} arrays, {s['cells'] / 1e9:.0f} G cells, "
          f"{s['cell_array_mm2'] / 1e6:.2f} m^2 of 130 nm cell array; Raptor {R.RAPTOR_CARDS_70B} cards x {R.RAPTOR_CARD_GB:.0f} GB")
    (OUT / "compare_dense.json").write_text(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
