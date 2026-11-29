"""Function-preserving row / column reordering of crossbar masks  (RQ2: can reordering create skippable work?).

Permuting crossbar rows = permuting the input vector before the DACs; permuting columns = permuting the
outputs, re-indexed when the logic die accumulates them. Neither changes the layer's function, so accuracy
is untouched and only the tile / OU / ADC statistics of tilestats.py change.

Methods (applied per projection, one permutation per matrix):
  none            identity
  rowsort         rows sorted by nnz, sparsest first: near-empty input channels share tiles and OUs
  greedy          rows clustered into OU-height groups of k: each group starts from the sparsest remaining
                  row and adds the row that least enlarges the group's union of non-zero columns
                  (every column outside the union is a skipped ADC conversion); ties go to the densest row
  greedy+colsort  greedy rows, columns additionally sorted by nnz so shared-ADC groups hold similar columns

Run:
  python -m skipstack.reorder runs/<run>              # real masks  -> reorder.json
  python -m skipstack.reorder runs/<run> --random     # i.i.d. null -> reorder_random.json
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .tilestats import OU_HEIGHTS, analyze, iter_masks, summarize

METHODS = ("none", "rowsort", "greedy", "greedy+colsort")


def greedy_rows(X: np.ndarray, k: int) -> np.ndarray:
    """Row order grouping X's rows k at a time so each group's non-zero columns overlap as much as possible."""
    R, C = X.shape
    W = np.packbits(X, axis=1)
    W = np.ascontiguousarray(np.pad(W, ((0, 0), (0, -W.shape[1] % 8)))).view(np.uint64)
    nnz = X.sum(1)
    rem = np.ones(R, dtype=bool)
    order = []
    while rem.any():
        idx = np.flatnonzero(rem)
        seed = idx[np.argmin(nnz[idx])]
        union = W[seed].copy()
        rem[seed] = False
        order.append(seed)
        for _ in range(k - 1):
            idx = np.flatnonzero(rem)
            if not idx.size:
                break
            cost = np.bitwise_count(W[idx] | union).sum(1).astype(np.int64) * (C + 1) - nnz[idx]
            j = idx[np.argmin(cost)]
            union |= W[j]
            rem[j] = False
            order.append(j)
    return np.array(order)


def reorder(X: np.ndarray, method: str, k: int) -> np.ndarray:
    if method == "none":
        return X
    if method == "rowsort":
        return X[np.argsort(X.sum(1), kind="stable")]
    Y = X[greedy_rows(X, k)]
    if method == "greedy+colsort":
        Y = Y[:, np.argsort(Y.sum(0), kind="stable")]
    return Y


def add(d: dict, c: dict) -> None:
    for key, v in c.items():
        d[key] = d[key] + v if key in d else v


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--random", action="store_true", help="i.i.d. null-model masks with identical density")
    ap.add_argument("--k", type=int, default=8, help="OU height the greedy clustering targets")
    ap.add_argument("--m", type=int, default=128, help="tile size shown in the printed table (all are saved)")
    ap.add_argument("--cell-bits", type=int, default=1)
    ap.add_argument("--adc-group", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    total = {meth: defaultdict(float) for meth in METHODS}
    by_proj = {meth: defaultdict(lambda: defaultdict(float)) for meth in METHODS}
    for _layer, name, X in iter_masks(a.run, a.random, a.seed):
        for meth in METHODS:
            c = analyze(reorder(X, meth, a.k), a.cell_bits, a.adc_group)
            add(total[meth], c)
            add(by_proj[meth][name.split(".")[-1]], c)

    result = {"run": str(a.run), "null_model": a.random, "greedy_k": a.k, "cell_bits": a.cell_bits,
              "adc_group": a.adc_group,
              "methods": {meth: {"all": summarize(total[meth]),
                                 "by_projection": {p: summarize(c) for p, c in by_proj[meth].items()}}
                          for meth in METHODS}}
    out = a.run / f"reorder{'_random' if a.random else ''}.json"
    out.write_text(json.dumps(result, indent=1))

    ks = [k for k in OU_HEIGHTS if k <= a.m]
    print(f"{a.run}  {'[i.i.d. null]' if a.random else '[real masks]'}  m={a.m}  greedy k={a.k}")
    print(f"{'method':16}{'empty tile':>11}{'empty row':>10}{'empty col':>10}"
          + "".join(f"{'skip k'+str(k):>10}" for k in ks) + f"{'bits/conv':>10}{'bits/grp':>9}  (k={a.k})")
    for meth in METHODS:
        t = result["methods"][meth]["all"][f"m{a.m}"]
        print(f"{meth:16}{t['empty_tiles']:>11.4f}{t['empty_rowseg']:>10.4f}{t['empty_colseg']:>10.4f}"
              + "".join(f"{t[f'k{k}']['conv_skip']:>10.4f}" for k in ks)
              + f"{t[f'k{a.k}']['adc_bits_mask_per_conv']:>10.2f}{t[f'k{a.k}']['adc_bits_mask_shared_group']:>9.2f}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
