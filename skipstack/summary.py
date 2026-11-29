"""One table over all runs: accuracy next to the crossbar statistics (real masks vs i.i.d. null, before/after reordering).

Reads runs/*/meta.json, tilestats*.json and reorder*.json; prints a table and writes runs/summary.csv.

Run:  python -m skipstack.summary [--runs runs] [--m 128] [--k 8]
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def load(p: Path) -> dict | None:
    return json.loads(p.read_text()) if p.exists() else None


def row(run: Path, m: int, k: int) -> dict:
    meta = load(run / "meta.json") or {}
    r = {"run": run.name, "method": meta.get("method"), "pattern": meta.get("pattern"),
         "sparsity": meta.get("achieved_sparsity"), "ppl": meta.get("ppl_wikitext2")}
    for tag, fn in (("real", "tilestats.json"), ("null", "tilestats_random.json")):
        t = load(run / fn)
        if t is None:
            continue
        a = t["all"]
        r[f"rowCV_{tag}"] = a["row_density_cv"]
        r[f"empty_tile_m32_{tag}"] = a["m32"]["empty_tiles"]
        r[f"empty_tile_m{m}_{tag}"] = a[f"m{m}"]["empty_tiles"]
        r[f"skip_k{k}_{tag}"] = a[f"m{m}"][f"k{k}"]["conv_skip"]
        r[f"bits_grp_k{k}_{tag}"] = a[f"m{m}"][f"k{k}"]["adc_bits_mask_shared_group"]
    for tag, fn in (("real", "reorder.json"), ("null", "reorder_random.json")):
        t = load(run / fn)
        if t is not None:
            g = t["methods"]["greedy"]["all"][f"m{m}"]
            r[f"skip_k{k}_greedy_{tag}"] = g[f"k{k}"]["conv_skip"]
            r[f"empty_tile_m{m}_greedy_{tag}"] = g["empty_tiles"]
    return r


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--m", type=int, default=128)
    ap.add_argument("--k", type=int, default=8)
    a = ap.parse_args()

    rows = [row(p.parent, a.m, a.k) for p in sorted(a.runs.glob("*/meta.json"))]
    rows.sort(key=lambda r: (r["method"] or "", r["pattern"] or "", r["sparsity"] or 0))
    cols = list(dict.fromkeys(c for r in rows for c in r))
    with open(a.runs / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    m, k = a.m, a.k
    show = [("run", 40, "s"), ("sparsity", 6, ".2f"), ("ppl", 12, ".2f"), ("rowCV_real", 7, ".3f"),
            ("empty_tile_m32_real", 8, ".3f"), (f"skip_k{k}_real", 8, ".3f"), (f"skip_k{k}_null", 8, ".3f"),
            (f"skip_k{k}_greedy_real", 8, ".3f"), (f"skip_k{k}_greedy_null", 8, ".3f"),
            (f"bits_grp_k{k}_real", 7, ".2f"), (f"bits_grp_k{k}_null", 7, ".2f")]
    heads = ["run", "spars", "PPL", "rowCV", "tile32∅", "skip", "skip0", "skipRO", "skipRO0", "bits", "bits0"]
    print(f"m={m}, k={k};  ∅ = empty tiles, skip = skippable ADC conversions, 0 = i.i.d. null, RO = greedy reordering")
    print("".join(f"{h:>{wd}}" if i else f"{h:<{wd}}" for i, (h, (_, wd, _)) in enumerate(zip(heads, show))))
    for r in rows:
        cells = []
        for i, (c, wd, fmt) in enumerate(show):
            v = r.get(c)
            s = "-" if v is None else format(v, fmt)
            cells.append(f"{s:<{wd}}" if i == 0 else f"{s:>{wd}}")
        print("".join(cells))
    print(f"-> {a.runs / 'summary.csv'}")


if __name__ == "__main__":
    main()
