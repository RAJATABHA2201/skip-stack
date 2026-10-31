"""Crossbar tile / operation-unit (OU) statistics of pruning masks  (answers RQ1).

Each projection's keep-mask [out,in] is transposed to crossbar orientation X = mask^T
(R = in rows, C = out columns) and cut into m x m tiles. Within a tile, an OU activates
k rows at a time; every (k-row group, column) pair is one ADC conversion.

Reported per tile size m and OU height k:
  empty_tiles      fraction of m x m tiles with no non-zero  -> arrays freed by naive skipping
  empty_rowseg     fraction of (tile, row) segments that are all-zero  -> rows that need no drive
  empty_colseg     fraction of (tile, column) segments that are all-zero
  conv_skip        fraction of (k-group, column) ADC conversions whose k cells are ALL zero
  adc_bits_*       ADC bits needed when precision follows the mask (nnz in the k active cells)
                   instead of k: per conversion (mean) and per shared-ADC group (worst column)

  bits(n) = ceil(log2(n * (2^Bc - 1) + 1))    n = non-zero cells summed on the bitline

Run:
  python -m skipstack.tilestats runs/<run>            # real masks
  python -m skipstack.tilestats runs/<run> --random   # i.i.d. masks of identical shape/density (null model)
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

TILE_SIZES = (32, 64, 128, 256)
OU_HEIGHTS = (8, 16, 32, 64)


def adc_bits(n: np.ndarray, cell_bits: int) -> np.ndarray:
    return np.ceil(np.log2(n * (2**cell_bits - 1) + 1)).astype(np.int32)


def pad_to(x: np.ndarray, m: int) -> np.ndarray:
    R, C = x.shape
    pr, pc = -R % m, -C % m
    return np.pad(x, ((0, pr), (0, pc))) if (pr or pc) else x


def analyze(X: np.ndarray, cell_bits: int, adc_group: int) -> dict:
    """X: bool [R, C] in crossbar orientation. Returns additive counters keyed by (m, k)."""
    c: dict = defaultdict(float)
    R, C = X.shape
    c["cells"] += R * C
    c["nnz"] += X.sum()
    rd, cd = X.mean(1), X.mean(0)
    c["row_density_cv_x_cells"] += (rd.std() / max(rd.mean(), 1e-9)) * R * C
    c["col_density_cv_x_cells"] += (cd.std() / max(cd.mean(), 1e-9)) * R * C
    Xi = X.astype(np.int32)
    for m in TILE_SIZES:
        # Padding cells are not weights: segments / conversions lying wholly in padding are not counted.
        P, V = pad_to(Xi, m), pad_to(np.ones_like(Xi), m)
        tr, tc = P.shape[0] // m, P.shape[1] // m
        T, TV = P.reshape(tr, m, tc, m), V.reshape(tr, m, tc, m)
        tile_nnz = T.sum((1, 3))
        c[f"m{m}.tiles"] += tile_nnz.size
        c[f"m{m}.empty_tiles"] += (tile_nnz == 0).sum()
        row_ok, col_ok = TV.sum(3) > 0, TV.sum(1) > 0
        c[f"m{m}.rowseg"] += row_ok.sum()
        c[f"m{m}.empty_rowseg"] += ((T.sum(3) == 0) & row_ok).sum()
        c[f"m{m}.colseg"] += col_ok.sum()
        c[f"m{m}.empty_colseg"] += ((T.sum(1) == 0) & col_ok).sum()
        dens = tile_nnz[tile_nnz > 0] / (m * m)
        c[f"m{m}.dens_hist"] = c.get(f"m{m}.dens_hist", 0) + np.histogram(dens, bins=10, range=(0, 1))[0]
        for k in OU_HEIGHTS:
            if k > m:
                continue
            # nnz per (k-row group, column): shape [R/k, C]
            G = P.reshape(P.shape[0] // k, k, P.shape[1]).sum(1)
            ok = V.reshape(V.shape[0] // k, k, V.shape[1]).sum(1) > 0
            dense_bits = int(adc_bits(np.array(k), cell_bits))
            b = adc_bits(G, cell_bits)
            key = f"m{m}.k{k}"
            c[f"{key}.conv"] += ok.sum()
            c[f"{key}.conv_skip"] += ((G == 0) & ok).sum()
            c[f"{key}.bits_dense_x_conv"] += dense_bits * ok.sum()
            c[f"{key}.bits_mask_x_conv"] += b[G > 0].sum()  # skipped conversions cost 0
            # shared ADC: `adc_group` adjacent columns share one ADC; precision = worst column
            g = adc_group
            Cg = G.shape[1] // g * g
            if Cg:
                worst = b[:, :Cg].reshape(b.shape[0], Cg // g, g).max(2)
                n_ok = ok[:, :Cg].reshape(ok.shape[0], Cg // g, g).sum(2)
                c[f"{key}.bits_group_x_conv"] += (worst * n_ok).sum()
                c[f"{key}.conv_group"] += n_ok.sum()
    return c


def iter_masks(run: Path, random_null: bool, seed: int):
    rng = np.random.default_rng(seed)
    for f in sorted((run / "masks").glob("layer_*.npz")):
        z = np.load(f)
        for key in z.files:
            if not key.endswith(".keep"):
                continue
            name = key[: -len(".keep")]
            shape = tuple(int(s) for s in z[f"{name}.shape"])
            keep = np.unpackbits(z[key], count=int(np.prod(shape))).reshape(shape).astype(bool)
            if random_null:
                keep = rng.random(shape) < keep.mean()
            yield f.stem, name, keep.T  # crossbar orientation


def summarize(c: dict) -> dict:
    s = {"density": c["nnz"] / c["cells"],
         "row_density_cv": c["row_density_cv_x_cells"] / c["cells"],
         "col_density_cv": c["col_density_cv_x_cells"] / c["cells"]}
    for m in TILE_SIZES:
        s[f"m{m}"] = {
            "empty_tiles": c[f"m{m}.empty_tiles"] / c[f"m{m}.tiles"],
            "empty_rowseg": c[f"m{m}.empty_rowseg"] / c[f"m{m}.rowseg"],
            "empty_colseg": c[f"m{m}.empty_colseg"] / c[f"m{m}.colseg"],
            "nonempty_tile_density_hist": [int(v) for v in c[f"m{m}.dens_hist"]],
        }
        for k in OU_HEIGHTS:
            key = f"m{m}.k{k}"
            if f"{key}.conv" not in c:
                continue
            s[f"m{m}"][f"k{k}"] = {
                "conv_skip": c[f"{key}.conv_skip"] / c[f"{key}.conv"],
                "adc_bits_dense": c[f"{key}.bits_dense_x_conv"] / c[f"{key}.conv"],
                "adc_bits_mask_per_conv": c[f"{key}.bits_mask_x_conv"] / c[f"{key}.conv"],
                "adc_bits_mask_shared_group": c[f"{key}.bits_group_x_conv"] / max(c[f"{key}.conv_group"], 1),
            }
    return s


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--random", action="store_true", help="i.i.d. null-model masks with identical density")
    ap.add_argument("--cell-bits", type=int, default=1, help="bits per cell (Bc) for the ADC-bit estimate")
    ap.add_argument("--adc-group", type=int, default=8, help="columns sharing one ADC")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    total: dict = defaultdict(float)
    by_proj: dict = defaultdict(lambda: defaultdict(float))
    for _layer, name, X in iter_masks(a.run, a.random, a.seed):
        c = analyze(X, a.cell_bits, a.adc_group)
        for d in (total, by_proj[name.split(".")[-1]]):
            for k, v in c.items():
                d[k] = d[k] + v if k in d else v

    result = {"run": str(a.run), "null_model": a.random, "cell_bits": a.cell_bits, "adc_group": a.adc_group,
              "all": summarize(total), "by_projection": {p: summarize(c) for p, c in by_proj.items()}}
    out = a.run / f"tilestats{'_random' if a.random else ''}.json"
    out.write_text(json.dumps(result, indent=1))

    s = result["all"]
    print(f"{a.run}  {'[i.i.d. null]' if a.random else '[real masks]'}  density={s['density']:.3f}  "
          f"row-density CV={s['row_density_cv']:.3f}  col-density CV={s['col_density_cv']:.3f}")
    print(f"{'m':>4}{'empty tile':>12}{'empty row':>11}{'empty col':>11}   "
          f"{'k':>3}{'conv skip':>11}{'bits dense':>12}{'bits/conv':>11}{'bits/grp':>10}")
    for m in TILE_SIZES:
        t = s[f"m{m}"]
        first = True
        for k in OU_HEIGHTS:
            if f"k{k}" not in t:
                continue
            o = t[f"k{k}"]
            lead = (f"{m:>4}{t['empty_tiles']:>12.4f}{t['empty_rowseg']:>11.4f}{t['empty_colseg']:>11.4f}   "
                    if first else " " * 41)
            print(f"{lead}{k:>3}{o['conv_skip']:>11.4f}{o['adc_bits_dense']:>12.2f}"
                  f"{o['adc_bits_mask_per_conv']:>11.2f}{o['adc_bits_mask_shared_group']:>10.2f}")
            first = False
    print(f"-> {out}")


if __name__ == "__main__":
    main()
