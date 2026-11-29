"""SkipStack (exact event simulation on each paper's own model and workload) vs the published numbers.

SkipStack side: sim/system/out/workload_<model>_<workload>.json from workload_sim.py: decode only, batch 1, per
generated token, event counts exact on real int8 weights/activations, energies SIMULATED (+ PUBLISHED TSV pJ/bit).
Paper side: PUBLISHED (docs/references/closest_work_benchmarks.md), converted to per generated token (DERIVED, formula
given). Where a paper only reports tokens counting input + output, the per-generated-token figure includes prefill;
SkipStack's does not (the host runs prefill), and the table says which.
Run:  python sim/system/compare_workloads.py        Out: sim/system/out/compare_workloads.json + .md
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"

PAPERS = [
    {"paper": "PRIMAL", "model_key": "llama-3.2-1b", "workload": "fixed1024-1024", "model": "Llama-3.2-1B", "io": "1024/1024",
     "mJ": 2 / 433.33 * 1e3, "basis": "J per generated token incl. prefill = 2 / (tok/J) (DERIVED, Table II)",
     "ms": None, "ms_basis": "no decode time printed for 1B", "evidence": "SIM, 7 nm"},
    {"paper": "PRIMAL", "model_key": "llama-3.2-1b", "workload": "fixed2048-2048", "model": "Llama-3.2-1B", "io": "2048/2048",
     "mJ": 2 / 253.57 * 1e3, "basis": "J per generated token incl. prefill = 2 / (tok/J) (DERIVED, Table II)",
     "ms": None, "ms_basis": "no decode time printed for 1B", "evidence": "SIM, 7 nm"},
    {"paper": "PRIMAL", "model_key": "llama-3.1-8b", "workload": "fixed1024-1024", "model": "Llama-3-8B", "io": "1024/1024",
     "mJ": 9.58 * 5.726, "basis": "decode-only = power x ITL (DERIVED, Tables II, III)", "ms": 5.726,
     "ms_basis": "ITL (Table III)", "evidence": "SIM, 7 nm"},
    {"paper": "PRIMAL", "model_key": "llama-3.1-8b", "workload": "fixed2048-2048", "model": "Llama-3-8B", "io": "2048/2048",
     "mJ": 9.58 * 8.052, "basis": "decode-only = power x ITL (DERIVED, Tables II, III)", "ms": 8.052,
     "ms_basis": "ITL (Table III)", "evidence": "SIM, 7 nm"},
    {"paper": "Dong ISSCC'26", "model_key": "llama-2-7b", "workload": "mtbench", "model": "LLaMA2-7B (W4A8, spec. decoding)",
     "io": "MT-Bench 454/512", "mJ": 123.41 * (454 + 512) / 512, "basis": "per generated token incl. prefill = E x 966/512 (DERIVED, Fig 31.1.6)",
     "ms": 1e3 / 17.82, "ms_basis": "1 / (17.82 tok/s)", "evidence": "SILICON 55 nm + modelled LPDDR3"},
    {"paper": "Dong ISSCC'26", "model_key": "llama-3.1-8b", "workload": "mtbench", "model": "LLaMA3-8B (W4A8, spec. decoding)",
     "io": "MT-Bench 454/512", "mJ": 151.59 * (454 + 512) / 512, "basis": "per generated token incl. prefill = E x 966/512 (DERIVED, Fig 31.1.6)",
     "ms": 1e3 / 14.08, "ms_basis": "1 / (14.08 tok/s)", "evidence": "SILICON 55 nm + modelled LPDDR3"},
]


def main() -> None:
    rows = []
    for p in PAPERS:
        f = OUT / f"workload_{p['model_key']}_{p['workload']}.json"
        if not f.exists():
            rows.append({**p, "skipstack": None})
            continue
        r = json.loads(f.read_text())
        s = {"mJ": r["J_per_token"] * 1e3, "ms": r["tpot_ms"], "decode_tokens": r["decode_tokens"],
             "max_adc_code": r["max_adc_code"], "planes_per_group": r["per_token"]["planes_per_group"],
             "conv_skip_fraction": r["per_token"]["conv_skip_fraction"],
             "adc_share": r["J_breakdown"]["adc"] / r["J_per_token"]}
        rows.append({**p, "skipstack": s, "energy_ratio": p["mJ"] / s["mJ"],
                     "speed_ratio": (p["ms"] / s["ms"]) if p["ms"] else None})
    (OUT / "compare_workloads.json").write_text(json.dumps(rows, indent=1))
    md = ["| Paper | Model, workload | Paper mJ/token (basis) | Paper ms/token | SkipStack mJ/token (decode) | SkipStack ms/token | Energy ratio | Speed ratio |",
          "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        s = r["skipstack"]
        if s is None:
            md.append(f"| {r['paper']} | {r['model']}, {r['io']} | {r['mJ']:.1f} | {r['ms'] or '—'} | not run yet | | | |")
            continue
        sp = f"{r['speed_ratio']:.1f}× faster" if r["speed_ratio"] else "—"
        md.append(f"| {r['paper']} | {r['model']}, {r['io']} | {r['mJ']:.1f} ({'incl. prefill' if 'prefill' in r['basis'] else 'decode'}) | "
                  f"{r['ms']:.2f} | {s['mJ']:.1f} | {s['ms']:.3f} | {r['energy_ratio']:.2f}× | {sp} |" if r["ms"] else
                  f"| {r['paper']} | {r['model']}, {r['io']} | {r['mJ']:.1f} (incl. prefill) | — | {s['mJ']:.1f} | {s['ms']:.3f} | {r['energy_ratio']:.2f}× | — |")
    (OUT / "compare_workloads.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
