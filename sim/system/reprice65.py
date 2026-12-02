"""Re-price the event-exact workload results with the 65 nm Spectre circuit energies (column read + ADC).

workload_sim.py stores, per workload, the exact event counts (conversions per ADC code, column reads, ...) and the
energy per block priced with the 130 nm SKY130 circuits. Energy is linear in the per-event energies, so swapping the
column-read and ADC energies for the 65 nm SIMULATED ones (results65.json from the lab: tb3r random-data column read,
tb5 SAR at every weight-aware width) re-prices every workload exactly, without re-running anything:
    adc_65    = adc_130    * sum_b conv[b] * E_adc65[b] / sum_b conv[b] * E_adc130[b]
    column_65 = column_130 * E_col65 / E_col130
Everything else keeps its 130 nm / published price (wordline driver, sample-and-hold, shift-add, logic die, TSV,
DRAM attention), so the result is labelled MIXED: 65 nm column + ADC, 130 nm rest. Time per token is unchanged
(same 15 ns ADC clock and column cycle); a faster 65 nm clock would need a workload_sim re-run.

A PTM run (sim/ptm65/run_ptm65.py, results65_ptm.json, "tag": "ptm65") is labelled as predictive-model results and
written to reprice65_ptm.json / .md, so it never mixes with the lab's foundry-PDK numbers.

Run:  python sim/system/reprice65.py [path/to/results65.json]      Out: sim/system/out/reprice65[_<tag>].json / .md
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
sys.path.insert(0, str(HERE))
from workload_sim import Energy  # noqa: E402

DEFAULT = HERE.parent / "spectre" / "tb65" / "out" / "results65.json"


def energies65(res: dict) -> dict:
    """Per-event energies (pJ) from results65.json; raises if a needed block is missing or failed its check."""
    sar = res.get("tb5_sar", {})
    e_adc = [0.0] * 8
    for b in range(1, 7):
        d = sar.get(f"b{b}")
        if not d or "energy_pJ" not in d:
            raise SystemExit(f"results65.json: tb5 b{b} missing ({sar.get('error', 'not run')})")
        tr = d.get("transfer")
        if tr:      # b = 6 transfer sweep (4 points per LSB): points next to a transition read +-1 by design
            ok = d.get("monotonic") and not tr.get("missing_codes") and tr.get("inl_max_lsb", 9) < 0.5
        else:       # code-centre sweep: every code must be right after the integer offset
            ok = d.get("monotonic") and d.get("codes_wrong_after_offset", 1) == 0
        if not ok:
            print(f"WARNING: tb5 b{b} code check failed: monotonic={d.get('monotonic')} "
                  f"wrong_after_offset={d.get('codes_wrong_after_offset')} transfer={tr} (energy used anyway)")
        e_adc[b] = d["energy_pJ"]
    e_adc[7] = e_adc[6]                              # code 7 clips on the 6-bit SAR, as in workload_sim
    col = res.get("tb3r_column_random", {}).get("energy_random_pJ")
    if col is None:
        raise SystemExit("results65.json: tb3r random-data column energy missing")
    out = {"E_adc_pJ": e_adc, "E_col_pJ": col}
    out.update({k: v for k, v in res.get("blocks", {}).items() if k in ("E_wl_pJ", "E_sample_pJ", "E_add_pJ")})
    return out


def reprice(w: dict, en130: Energy, e65: dict) -> dict:
    cc = w["counts_total"]["conv_code"]
    a130 = sum(c * e for c, e in zip(cc, en130.E_adc))
    a65 = sum(c * e for c, e in zip(cc, e65["E_adc_pJ"]))
    jb = dict(w["J_breakdown"])
    jb["adc"] *= a65 / a130
    jb["column"] *= e65["E_col_pJ"] / en130.E_col
    # optional (PTM run, port_blocks.py): wordline driver, sample-and-hold, shift-add; each term is count x energy
    for key, attr, term in (("E_wl_pJ", "E_wl", "wordline"), ("E_sample_pJ", "E_sh", "sample_hold"),
                            ("E_add_pJ", "E_add", "shift_add")):
        if key in e65:
            jb[term] *= e65[key] / getattr(en130, attr)
    return {"J_per_token": sum(jb.values()), "J_breakdown": jb}


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    res = json.loads(path.read_text())
    en = Energy()
    e65 = energies65(res)
    rows, table = {}, []
    for f in sorted(glob.glob(str(OUT / "workload_*.json"))):
        name = Path(f).name[len("workload_"):-len(".json")]
        if name == "validation":
            continue
        w = json.loads(Path(f).read_text())
        r = reprice(w, en, e65)
        rows[name] = {"mode": w.get("mode"), "J_per_token_130": w["J_per_token"], "J_per_token_65mix": r["J_per_token"],
                      "J_breakdown_65mix": r["J_breakdown"], "tpot_ms": w["tpot_ms"],
                      "gain_vs_130": w["J_per_token"] / r["J_per_token"]}
    cw = json.loads((OUT / "compare_workloads.json").read_text())
    for c in cw:
        stem = f"{c['model_key']}_{c['workload']}"
        on, off = rows.get(stem), rows.get(stem + "_nosparsity")
        if not on:
            continue
        table.append({"paper": c["paper"], "model": c["model"], "io": c["io"], "paper_mJ": c["mJ"], "paper_ms": c["ms"],
                      "mJ_130": on["J_per_token_130"] * 1e3, "mJ_65mix": on["J_per_token_65mix"] * 1e3,
                      "mJ_65mix_sparsity_off": off["J_per_token_65mix"] * 1e3 if off else None,
                      "energy_ratio_130": c["mJ"] / (on["J_per_token_130"] * 1e3),
                      "energy_ratio_65mix": c["mJ"] / (on["J_per_token_65mix"] * 1e3),
                      "ms": on["tpot_ms"], "speed_ratio": c["speed_ratio"], "paper_basis": c["basis"]})
    tag = res.get("tag", "")
    src = ("PTM 65 nm predictive models (ngspice, sim/ptm65; not a foundry PDK)" if tag == "ptm65"
           else "Spectre, lab, foundry 65 nm PDK")
    blocks65 = ["column read", "ADC"] + [n for k, n in (("E_wl_pJ", "wordline driver"), ("E_sample_pJ", "sample-and-hold"),
                                                       ("E_add_pJ", "shift-add")) if k in e65]
    out = {"evidence": f"{', '.join(blocks65)} energies SIMULATED at 65 nm ({src}, {path.name}); all other blocks "
                       "at their 130 nm SIMULATED / PUBLISHED prices; event counts EXACT (workload_sim.py)", "tag": tag,
           "blocks_at_65nm": blocks65,
           "results65": str(path), "E65": e65,
           "E130": {"E_adc_pJ": [float(x) for x in en.E_adc], "E_col_pJ": float(en.E_col), "E_wl_pJ": float(en.E_wl),
                    "E_sample_pJ": float(en.E_sh), "E_add_pJ": float(en.E_add)},
           "workloads": rows, "papers": table}
    stem = "reprice65" + (f"_{tag.replace('65', '')}" if tag else "")
    (OUT / f"{stem}.json").write_text(json.dumps(out, indent=1))
    lab65 = ("65 nm (PTM) " + ("analog + periphery" if "E_add_pJ" in e65 else "column+ADC")) if tag == "ptm65" \
        else "65 nm column+ADC"
    md = [f"| Paper | Model, workload | Paper mJ | SkipStack mJ, 130 nm | SkipStack mJ, {lab65} | "
          "same, sparsity off | Energy ratio 130 -> 65 | Speed ratio |", "|---|---|---|---|---|---|---|---|"]
    for t in table:
        off = f"{t['mJ_65mix_sparsity_off']:.1f}" if t["mJ_65mix_sparsity_off"] else "-"
        sr = f"{t['speed_ratio']:.1f}x" if t["speed_ratio"] else "-"
        md.append(f"| {t['paper']} | {t['model']}, {t['io']} | {t['paper_mJ']:.1f} | {t['mJ_130']:.1f} | "
                  f"{t['mJ_65mix']:.1f} | {off} | {t['energy_ratio_130']:.2f}x -> {t['energy_ratio_65mix']:.2f}x | {sr} |")
    (OUT / f"{stem}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"E_adc 130: {[round(x, 3) for x in en.E_adc[1:7]]}  65: {[round(x, 3) for x in e65['E_adc_pJ'][1:7]]}")
    print(f"E_col 130: {en.E_col:.3f}  65: {e65['E_col_pJ']:.3f}")
    print("wrote", OUT / f"{stem}.json", OUT / f"{stem}.md")


if __name__ == "__main__":
    main()
