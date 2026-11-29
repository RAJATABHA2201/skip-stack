"""SkipStack vs the closest published batch-1 LLM decode accelerators, each on its own workload.

INTERNAL ROLL-UP under the evidence rule: SkipStack = SIMULATED SKY130 (130 nm) circuit blocks x the model's operation
counts (rollup_raptor.skipstack), attention = SIMULATED near-bank DRAM (sim/dram/attn_pim.py), logic die =
SIMULATED blocks L1 + L2 (sim/logic; norm/softmax units and links not built, not counted). Paper numbers are
PUBLISHED, typed from docs/references/closest_work_benchmarks.md (location given per number); conversions to a common
basis are DERIVED and say so.

Common basis: decode only, per GENERATED token, batch 1. SkipStack does not run prefill (the host GPU does), so
its J/token is decode-only; PRIMAL and Dong count input + output tokens, so their numbers are converted:
  PRIMAL decode J/token = power x ITL (DERIVED); Dong J per generated token = E x (454 + 512) / 512 (DERIVED).
SkipStack is evaluated at each workload's mean context, L_in + L_out / 2 (attention cost is linear in context).

Run:  python sim/sky130/compare_papers.py        Out: sim/sky130/out/compare_papers.json
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import rollup_raptor as R

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"

PAPERS = [
    {"work": "PRIMAL (arXiv 2601.13628)", "evidence": "SIM, 7 nm; macros from 130/22 nm chips", "model": "llama-3.1-8b",
     "model_paper": "Llama-3-8B (+LoRA r8 on Q)", "io": "1024/1024", "ctx": 1536, "precision": "not stated",
     "tpot_ms": 5.726, "J_gen_decode": 9.58 * 5.726e-3, "area_mm2": "227.5 per compute-tile chiplet (count not stated)",
     "src": "Table III ITL (L128-152); Table II power 9.58 W (L99-126); J = P x ITL DERIVED"},
    {"work": "PRIMAL (arXiv 2601.13628)", "evidence": "SIM, 7 nm; macros from 130/22 nm chips", "model": "llama-3.1-8b",
     "model_paper": "Llama-3-8B (+LoRA r8 on Q)", "io": "2048/2048", "ctx": 3072, "precision": "not stated",
     "tpot_ms": 8.052, "J_gen_decode": 9.58 * 8.052e-3, "area_mm2": "227.5 per compute-tile chiplet (count not stated)",
     "src": "Table III ITL; Table II power; J = P x ITL DERIVED"},
    {"work": "Dong et al., ISSCC'26 31.1", "evidence": "SILICON 55 nm chip + modelled LPDDR3", "model": "llama-2-7b",
     "model_paper": "LLaMA2-7B, speculative decoding (LLaMA-160M draft)", "io": "454/512 (MT-Bench means)", "ctx": 710,
     "precision": "W4A8", "tpot_ms": 1e3 / 17.82, "J_gen_decode": 0.12341 * (454 + 512) / 512, "area_mm2": "223.9 (4 x 55.98 logic dies)",
     "src": "Fig 31.1.6: 17.82 tok/s, 123.41 mJ per (prefill + decode) token; per generated token DERIVED"},
    {"work": "Dong et al., ISSCC'26 31.1", "evidence": "SILICON 55 nm chip + modelled LPDDR3", "model": "llama-3.1-8b",
     "model_paper": "LLaMA3-8B, speculative decoding (LLaMA-296M draft)", "io": "454/512 (MT-Bench means)", "ctx": 710,
     "precision": "W4A8", "tpot_ms": 1e3 / 14.08, "J_gen_decode": 0.15159 * (454 + 512) / 512, "area_mm2": "223.9 (4 x 55.98 logic dies)",
     "src": "Fig 31.1.6: 14.08 tok/s, 151.59 mJ per (prefill + decode) token; per generated token DERIVED"},
]


def main() -> None:
    c = R.load_circuits()
    best24 = R.Design(k=32, cols_per_adc=1, pattern="2:4", cell="vwl_1.8_lowG_v2", bitline="met4:1.0", adc_n=6,
                      adc="k32", shmux="k32", kv="pim_bank", shift_add="1.2",
                      logic_die=True, tsv=8)   # TSV traffic counted, 8 ReRAM dies pre-reduce
    designs = {}
    if "k32_7b" in c["adc"]:
        designs["SkipStack dense, 7-bit ADC"] = replace(best24, pattern="dense", adc_n=7, adc="k32_7b")
    for stem in ("llama-2-7b-hf_dense", "tinyllama-1.1b-intermediate-step-1431k-3t_dense", "smollm2-135m_dense"):
        f = OUT / f"weight_aware_bits_{stem}_k32.json"
        if f.exists() and json.loads(f.read_text())["max_bits"] <= 6:
            designs[f"SkipStack dense + weight-aware bits ({stem.split('-')[0]} stats)"] = replace(best24, pattern=f"wa:{stem}")
            designs[f"SkipStack dense + weight-aware bits + bit-planes ({R.act_stem().split('-intermediate')[0]} acts)"] = \
                replace(best24, pattern=f"wa:{stem}", act=R.act_stem())
            break
    designs["SkipStack 2:4 pruned (accuracy loss not measured on this model)"] = best24
    rows = []
    for p in PAPERS:
        row = {"paper": p, "skipstack": {}}
        print(f"\n{p['work']} | {p['model_paper']} | {p['io']} | {p['evidence']} | {p['precision']}")
        print(f"  paper:  {p['tpot_ms']:8.2f} ms/token  {p['J_gen_decode'] * 1e3:7.1f} mJ per generated token  area {p['area_mm2']}")
        for n, d in designs.items():
            s = R.skipstack(d, c, 1, p["ctx"], p["model"])
            row["skipstack"][n] = {k: s[k] for k in ("tpot_ms", "J_per_token", "J_breakdown", "cells", "cell_array_mm2", "t_attn_ms")}
            print(f"  {n[:76]:76} {s['tpot_ms']:8.3f} ms/token  {s['J_per_token'] * 1e3:7.1f} mJ  "
                  f"cells {s['cells'] / 1e9:5.1f} G = {s['cell_array_mm2']:,.0f} mm2 of 130 nm array  "
                  f"| {p['tpot_ms'] / s['tpot_ms']:5.1f}x faster, {p['J_gen_decode'] / s['J_per_token']:5.2f}x less energy")
        rows.append(row)
    (OUT / "compare_papers.json").write_text(json.dumps(
        {"evidence": "INTERNAL ROLL-UP of SIMULATED SKY130 (130 nm) blocks vs PUBLISHED numbers (DERIVED to per generated "
                     "decode token)", "designs": {n: vars(d) for n, d in designs.items()}, "rows": rows}, indent=1, default=str))


if __name__ == "__main__":
    main()
