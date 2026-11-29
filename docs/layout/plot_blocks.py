"""Routed SkipStack logic die (sky130hd) colored by block. Input: sim/logic/flow/sky130hd_ld_top/insts.csv (dumped from
the routed ODB with sim/logic/flow/dump_insts.tcl). Flip-flops keep their hierarchical names after synthesis; the
flattened combinational cells are assigned to the block of the nearest flip-flop (approximation, stated in the title)."""
import csv, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.spatial import cKDTree
rows = list(csv.reader(open("sim/logic/flow/sky130hd_ld_top/insts.csv")))
def block(n):
    n = n.replace("\\", "")
    if n.startswith("l3"): return "L3 weight-sparsity programmer"
    if re.match(r"gemv\.tile\[\d+\]\.l2", n): return "L2 bit-plane schedulers (x4)"
    if n.startswith("gemv.l1"): return "L1 partial-sum reduce"
    if n.startswith("gemv.xb"): return "activation buffer"
    if n.startswith("gemv"): return "GEMV control (arbiter, timers)"
    if re.match(r"kvc\.(kb|vb|qb|ob)", n): return "KV / Q / output buffers"
    if n.startswith("kvc"): return "KV-cache controller"
    if n.startswith(("dn_tx", "up_rx", "kd_tx", "ku_rx")): return "TSV link ends"
    if n.startswith("cp_"): return "copy engine"
    return None
xy = np.array([(float(r[2]), float(r[3])) for r in rows]); wh = np.array([(float(r[4]), float(r[5])) for r in rows])
lab = [block(r[0]) for r in rows]
known = np.array([l is not None for l in lab])
kl = [l for l in lab if l is not None]
_, idx = cKDTree(xy[known] + wh[known] / 2).query(xy[~known] + wh[~known] / 2)
it = iter(idx)
lab = [l if l is not None else kl[next(it)] for l in lab]
colors = {"L3 weight-sparsity programmer": "#d62728", "L2 bit-plane schedulers (x4)": "#1f77b4",
          "L1 partial-sum reduce": "#2ca02c", "GEMV control (arbiter, timers)": "#17becf", "activation buffer": "#9ecae1",
          "KV-cache controller": "#ff7f0e", "KV / Q / output buffers": "#fdd0a2", "TSV link ends": "#9467bd",
          "copy engine": "#8c564b"}
area = {}
fig, ax = plt.subplots(figsize=(12, 9))
for (x, y), (w, h), l in zip(xy, wh, lab):
    ax.add_patch(Rectangle((x, y), w, h, color=colors[l], lw=0)); area[l] = area.get(l, 0) + w * h
die = 1626.1
ax.add_patch(Rectangle((0, 0), die, die, fill=False, lw=1.2, color="k"))
ax.set_xlim(-10, die + 10); ax.set_ylim(-10, die + 10); ax.set_aspect("equal"); ax.set_xlabel("µm"); ax.set_ylabel("µm")
ax.set_title("SkipStack base logic die, routed layout, SKY130 HD (130 nm), 1.63 × 1.63 mm (scaled config: 4 row tiles)\n"
             "cells colored by block (flip-flops by name; combinational cells assigned to the nearest flip-flop's block)", fontsize=10)
tot = sum(area.values()); ks = [k for k in colors if k in area]
ax.legend([Rectangle((0, 0), 1, 1, color=colors[k]) for k in ks],
          [f"{k}  {area[k] / 1e6:.3f} mm² ({100 * area[k] / tot:.0f}%)" for k in ks],
          loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=9, frameon=False)
plt.savefig("docs/layout/logic_die_blocks_sky130hd.png", dpi=150, bbox_inches="tight")
