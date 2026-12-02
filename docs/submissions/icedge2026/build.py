"""ICEdge 2026 Research Showcase abstract (IEEE conference format, anonymous).

Tables are generated from the result files (sim/system/out), then main.tex is compiled with pdflatex.
Run:  python docs/submissions/icedge2026/build.py      Out: docs/submissions/icedge2026/SkipStack_ICEdge2026_abstract.pdf
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[2] / "sim" / "system" / "out"

RUNS = [("smollm2-135m_fixed1024-1024", "SmolLM2-135M", "1024/1024"),
        ("tinyllama-1.1b_fixed1024-1024", "TinyLlama-1.1B", "1024/1024"),
        ("llama-3.2-1b_fixed1024-1024", "Llama-3.2-1B", "1024/1024"),
        ("llama-3.2-1b_fixed2048-2048", "Llama-3.2-1B", "2048/2048"),
        ("llama-2-7b_mtbench", "Llama-2-7B", "MT-Bench"),
        ("llama-3.1-8b_fixed1024-1024", "Llama-3-8B", "1024/1024"),      # checkpoint: Meta-Llama-3-8B
        ("llama-3.1-8b_fixed2048-2048", "Llama-3-8B", "2048/2048"),
        ("llama-3.1-8b_mtbench", "Llama-3-8B", "MT-Bench")]
X = "$\\times$"


def mj(x: float) -> str:
    return f"{x:.3f}" if x < 1 else f"{x:.2f}" if x < 10 else f"{x:.1f}"


def tab_results() -> str:
    """One row per run: skipping on / off (same hardware) and, where PRIMAL ran the same workload, PRIMAL and ratios."""
    primal = {(c["model_key"], c["workload"]): c
              for c in json.loads((OUT / "compare_workloads.json").read_text()) if c["paper"] == "PRIMAL"}
    rows, prev = [], None
    for key, model, wl in RUNS:
        on = json.loads((OUT / f"workload_{key}.json").read_text())
        off = json.loads((OUT / f"workload_{key}_nosparsity.json").read_text())
        e1, e0 = on["J_per_token"] * 1e3, off["J_per_token"] * 1e3
        t1, t0 = on["tpot_ms"], off["tpot_ms"]
        c = primal.get(tuple(key.split("_", 1)))
        pe = pms = re = rs = ""
        if c:
            pe = f"{c['mJ']:.1f}" + ("" if c["ms"] else "$^{\\mathrm{c}}$")
            pms = f"{c['ms']:.2f}" if c["ms"] else ""
            re = f"{c['energy_ratio']:.2f}{X}"
            rs = f"{c['speed_ratio']:.1f}{X}" if c["speed_ratio"] else ""
        if prev is not None and model != prev:
            rows.append("\\addlinespace[2pt]")
        rows.append(f"{model if model != prev else ''} & {wl} & {mj(e1)} & {mj(e0)} & {e0 / e1:.2f}{X} & "
                    f"{t1:.3f} & {t0:.3f} & {t0 / t1:.2f}{X} & {pe} & {pms} & {re} & {rs} \\\\")
        prev = model
    return "\n".join(rows) + "\n"


def main() -> None:
    (HERE / "tab_results.tex").write_text(tab_results())
    for _ in range(2):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"], cwd=HERE,
                           capture_output=True, text=True)
        if r.returncode:
            print(r.stdout[-3000:])
            raise SystemExit("pdflatex failed")
    shutil.copy(HERE / "main.pdf", HERE / "SkipStack_ICEdge2026_abstract.pdf")
    print("wrote", HERE / "SkipStack_ICEdge2026_abstract.pdf")


if __name__ == "__main__":
    main()
