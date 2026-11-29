"""Collect every number the progress slides show into docs/report/slides_data.json.

Reads runs/*/meta.json, tilestats*.json, reorder*.json, sensitivity.json and skipstack.workload, so the
deck (build_slides.js) never hard-codes a measured value.

Run (from the repo root):  .venv/bin/python docs/report/build_slides_data.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from skipstack.workload import MODELS, decode_cost, dense_arrays, slices_per_weight  # noqa: E402

RUNS = ROOT / "runs"
P = "smollm2-135m_"


def load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def run(name: str) -> dict:
    d = RUNS / (P + name)
    meta, ts, tn = load(d / "meta.json"), load(d / "tilestats.json"), load(d / "tilestats_random.json")
    ro, rn = load(d / "reorder.json"), load(d / "reorder_random.json")
    r = {"name": name, "sparsity": meta["achieved_sparsity"], "ppl": meta.get("ppl_wikitext2"),
         "pattern": meta["pattern"], "method": meta["method"], "dense_layers": meta.get("dense_layers", [])}
    for tag, t in (("real", ts), ("null", tn)):
        if t:
            a = t["all"]
            r[tag] = {"row_cv": a["row_density_cv"], "tile32": a["m32"]["empty_tiles"],
                      "skip_k8": a["m128"]["k8"]["conv_skip"], "skip_k16": a["m128"]["k16"]["conv_skip"],
                      "bits_conv_k8": a["m128"]["k8"]["adc_bits_mask_per_conv"],
                      "bits_grp_k8": a["m128"]["k8"]["adc_bits_mask_shared_group"]}
    for tag, t in (("reorder_real", ro), ("reorder_null", rn)):
        if t:
            r[tag] = {meth: {"skip_k8": v["all"]["m128"]["k8"]["conv_skip"],
                             "skip_k16": v["all"]["m128"]["k16"]["conv_skip"],
                             "tile32": v["all"]["m32"]["empty_tiles"],
                             "bits_grp_k8": v["all"]["m128"]["k8"]["adc_bits_mask_shared_group"]}
                      for meth, v in t["methods"].items()}
    sens = load(d / "sensitivity.json")
    if sens:
        r["sensitivity"] = sens
    return r


def main() -> None:
    names = sorted(p.parent.name[len(P):] for p in RUNS.glob(P + "*/meta.json"))
    runs = {n: run(n) for n in names}

    l2 = MODELS["llama-2-7b"]
    c = decode_cost(l2, 4096)
    S8 = slices_per_weight(8, 2, True)
    workload = {"model": l2.name, "weight_GB": c["weight_GB"], "kv_GB_read": c["kv_GB_read"],
                "kv_MB_per_token": c["kv_MB_per_token"], "linear_GMAC": c["linear_GMAC"],
                "gpu_tok_s": 3.35e12 / ((c["weight_GB"] + c["kv_GB_read"]) * 1e9),
                "arrays_256": dense_arrays(l2, 256, S8), "S_int8_2b": S8,
                "S_int8_1b": slices_per_weight(8, 1, True), "S_int4_2b": slices_per_weight(4, 2, True),
                "S_int4_1b": slices_per_weight(4, 1, True), "prunable_B": l2.linear_params / 1e9}
    workload_all = []
    for m in MODELS.values():
        cm = decode_cost(m, 4096)
        workload_all.append({"model": m.name, "role": m.role, "prunable_B": m.linear_params / 1e9,
                             "gmac": cm["linear_GMAC"], "weight_GB": cm["weight_GB"], "kv_GB_read": cm["kv_GB_read"],
                             "arrays_256": dense_arrays(m, 256, S8)})
    adc = {f"k{k}": {f"bc{b}": math.ceil(math.log2(k * (2**b - 1) + 1)) for b in (1, 2)} for k in (8, 16, 32, 64)}
    # ADC bits at 2 bits/cell (all stored tilestats use 1 bit/cell); computed in memory, run files untouched
    from collections import defaultdict
    from skipstack.tilestats import analyze, iter_masks, summarize
    bc2 = {}
    for name in ("wanda_unstructured_s50", "wanda_2-4"):
        tot: dict = defaultdict(float)
        for _, _, X in iter_masks(RUNS / (P + name), False, 0):
            for k, v in analyze(X, 2, 8).items():
                tot[k] = tot[k] + v if k in tot else v
        s = summarize(tot)["m128"]["k8"]
        bc2[name.removeprefix("wanda_")] = {"dense": s["adc_bits_dense"], "per_conv": s["adc_bits_mask_per_conv"],
                                            "shared": s["adc_bits_mask_shared_group"]}
    sens = runs["wanda_block32_s30"]["sensitivity"]["by_layer"]
    others = sorted(v for k, v in sens.items() if k != "0")
    out = {"runs": runs, "workload": workload, "workload_all": workload_all, "adc_dense_bits": adc, "bc2": bc2,
           "sens_median_other": others[len(others) // 2],
           "dense_ppl_full": 15.416,  # `python -m skipstack.prune eval --model smollm2-135m` (stdout, not stored in runs/)
           "n_runs": len(runs)}
    dst = Path(__file__).with_name("slides_data.json")
    dst.write_text(json.dumps(out, indent=1))
    print(f"{len(runs)} runs -> {dst}")


if __name__ == "__main__":
    main()
