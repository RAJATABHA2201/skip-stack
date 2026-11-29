"""Weight-aware ADC resolution, MEASURED on real pruned weights (all layers and projections of a model).

Weights are programmed once, so for every column and OU row group the largest possible column sum is known ahead of
time: the sum of the stored cell levels over the k rows (every input bit 1). The SAR then needs only
ceil(log2(bound + 1)) bits (it already supports starting at a lower bit: Block 5's mask-aware start), and a bound of
0 means the conversion can be skipped. This is stored per (column, row group) as a few bits of metadata.

Mapping (as in the roll-up): int8 per output channel; rows = inputs, columns = outputs, 128 x 128 tiles (partial
tiles zero-padded); signed weights split into a positive and a negative array; four 2-bit slices; OU height k.
Run (GPU or CPU env):  python sim/sky130/weight_aware_bits.py [--k 32] [--run runs/smollm2-135m_wanda_2-4]
                       python sim/sky130/weight_aware_bits.py --k 32 --dense HuggingFaceTB/SmolLM2-135M   (unpruned)
Out: sim/sky130/out/weight_aware_bits_<run>_k<k>.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from huggingface_hub import snapshot_download
from safetensors import safe_open

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
M = 128


def bits_hist(W: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Histogram (index = bits needed, 0 = skip) over every conversion of the weight matrix W [out, in], and the
    histogram of the widest conversion of each OU pass (one tile x slice x sign x row group: its 128 columns convert in
    parallel, so the pass lasts as long as its widest one)."""
    scale = np.abs(W).max(axis=1, keepdims=True) / 127.0
    scale[scale == 0] = 1.0
    q = np.round(W / scale).astype(np.int64).T                          # [in, out] = crossbar orientation
    rows = math.ceil(q.shape[0] / k) * k
    cols = math.ceil(q.shape[1] / M) * M
    qp = np.zeros((rows, cols), np.int64)
    qp[: q.shape[0], : q.shape[1]] = q
    h = np.zeros(8, np.int64)
    hp = np.zeros(8, np.int64)
    for mag in (np.maximum(qp, 0), np.maximum(-qp, 0)):                 # positive and negative arrays
        for s in range(4):
            lv = (mag >> (2 * s)) & 3
            bound = lv.reshape(rows // k, k, cols).sum(1)               # [row group, column]
            b = np.where(bound == 0, 0, np.ceil(np.log2(bound + 1))).astype(int)
            h += np.bincount(b.ravel(), minlength=8)[:8]
            hp += np.bincount(b.reshape(rows // k, cols // M, M).max(-1).ravel(), minlength=8)[:8]
    return h, hp


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/smollm2-135m_wanda_2-4")
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--dense", default="", help="Hugging Face repo: unpruned weights, no masks")
    a = ap.parse_args()
    run = None if a.dense else REPO / a.run
    meta = {"repo": a.dense} if a.dense else json.loads((run / "meta.json").read_text())
    name = f"{a.dense.split('/')[-1].lower()}_dense" if a.dense else run.name
    path = Path(snapshot_download(meta["repo"], allow_patterns=["*.json", "*.safetensors"]))
    files = sorted(path.glob("*.safetensors"))
    total = np.zeros(8, np.int64)
    passes = np.zeros(8, np.int64)
    per_proj: dict[str, np.ndarray] = {}
    for f in files:
        with safe_open(f, "pt") as h:
            for key in h.keys():
                if ".layers." not in key or not key.endswith("_proj.weight"):
                    continue
                li = int(key.split(".layers.")[1].split(".")[0])
                proj = key.split(f".layers.{li}.")[1].rsplit(".weight", 1)[0]
                W = h.get_tensor(key).float().numpy()
                z = np.load(run / "masks" / f"layer_{li:03d}.npz") if run else None
                if run and f"{proj}.keep" in z.files:
                    shp = z[f"{proj}.shape"]
                    W = W * np.unpackbits(z[f"{proj}.keep"])[: shp.prod()].reshape(shp)
                hh, hp = bits_hist(W, a.k)
                total += hh
                passes += hp
                per_proj[proj.split(".")[-1]] = per_proj.get(proj.split(".")[-1], 0) + hh
    n = total.sum()
    worst = math.ceil(math.log2((a.k // 2 if (run and "2-4" in a.run) else a.k) * 3 + 1))
    summ = lambda h: {"hist_bits_0_to_7": h.tolist(), "skip_fraction": float(h[0] / h.sum()),
                      "mean_bits_incl_skips": float((np.arange(8) * h).sum() / h.sum()),
                      "max_bits": int(np.nonzero(h)[0].max())}
    out = {"evidence": ("MEASURED weight statistics (real checkpoint" + (" + pruning masks" if run else ", unpruned") +
                        "); circuit energy per bit width comes from Block 5"), "model": meta["repo"], "run": a.run if run else "dense (no pruning)", "k": a.k, "conversions": int(n),
           "mask_only_bits": worst, **summ(total),
           "pass_max_bits_hist_0_to_7": passes.tolist(),
           "mean_pass_max_bits": float((np.arange(8) * passes).sum() / passes.sum()), "per_projection": {p: summ(h) for p, h in per_proj.items()}}
    (HERE / "out" / f"weight_aware_bits_{name}_k{a.k}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "per_projection"}, indent=1))
    for p, v in out["per_projection"].items():
        print(f"  {p:10s} skip {v['skip_fraction']:.3f}  mean bits {v['mean_bits_incl_skips']:.2f}  max {v['max_bits']}")


if __name__ == "__main__":
    main()
