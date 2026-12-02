"""Single-column version of docs/layout/plot_blocks.py for the ICEdge abstract (no title, legend below).
Run from the repo root with the skipstack env:  python docs/submissions/icedge2026/fig_layout.py"""
import csv
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[3]
rows = list(csv.reader(open(ROOT / "sim/logic/flow/sky130hd_ld_top/insts.csv")))


def block(n):
    n = n.replace("\\", "")
    if n.startswith("l3"): return "L3 weight-sparsity programmer"
    if re.match(r"gemv\.tile\[\d+\]\.l2", n): return "L2 bit-plane schedulers"
    if n.startswith("gemv.l1"): return "L1 partial-sum reduce"
    if n.startswith("gemv.xb"): return "Activation buffer"
    if n.startswith("gemv"): return "GEMV control"
    if re.match(r"kvc\.(kb|vb|qb|ob)", n): return "KV, query and output buffers"
    if n.startswith("kvc"): return "KV-cache controller"
    if n.startswith(("dn_tx", "up_rx", "kd_tx", "ku_rx")): return "TSV link ends"
    if n.startswith("cp_"): return "Copy engine"
    return None


xy = np.array([(float(r[2]), float(r[3])) for r in rows]); wh = np.array([(float(r[4]), float(r[5])) for r in rows])
lab = [block(r[0]) for r in rows]
known = np.array([l is not None for l in lab]); kl = [l for l in lab if l is not None]
_, idx = cKDTree(xy[known] + wh[known] / 2).query(xy[~known] + wh[~known] / 2)
it = iter(idx)
lab = [l if l is not None else kl[next(it)] for l in lab]
colors = {"L3 weight-sparsity programmer": "#d62728", "L2 bit-plane schedulers": "#1f77b4",
          "L1 partial-sum reduce": "#2ca02c", "GEMV control": "#17becf", "Activation buffer": "#9ecae1",
          "KV-cache controller": "#ff7f0e", "KV, query and output buffers": "#fdd0a2", "TSV link ends": "#9467bd",
          "Copy engine": "#8c564b"}
plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman", "TeX Gyre Termes", "Times New Roman",
                     "DejaVu Serif"], "font.size": 8})
fig, ax = plt.subplots(figsize=(3.45, 4.1))
for (x, y), (w, h), l in zip(xy, wh, lab):
    ax.add_patch(Rectangle((x, y), w, h, color=colors[l], lw=0))
die = 1626.1
ax.add_patch(Rectangle((0, 0), die, die, fill=False, lw=0.8, color="k"))
ax.set_xlim(-10, die + 10); ax.set_ylim(-10, die + 10); ax.set_aspect("equal")
ax.set_xlabel("Position (µm)"); ax.set_ylabel("Position (µm)")
ks = [k for k in colors if k != "Copy engine"]
ax.legend([Rectangle((0, 0), 1, 1, color=colors[k]) for k in ks], ks, loc="upper center",
          bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=7, frameon=False, handlelength=1.0, columnspacing=1.0)
out = Path(__file__).resolve().parent / "fig_layout.png"
plt.savefig(out, dpi=600, bbox_inches="tight")
print("wrote", out)
