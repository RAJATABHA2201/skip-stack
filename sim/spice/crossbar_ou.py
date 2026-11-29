"""Circuit-level (ngspice) demo of one SkipStack crossbar slice: 8 rows x 4 columns of 1T1R ReRAM cells.

What it shows, at transistor level:
  * a weight bit is a resistance: LRS (10 kOhm) = 1, HRS (1 MOhm) = 0 or pruned
  * multiply = Ohm's law (I = V/R), add = Kirchhoff's current law on the bitline
  * inputs are bit-serial (one input bit per step, V_read on the row's source line if the bit is 1)
  * operation units (OUs): only k = 4 rows' wordlines are on at a time, so a column sums at most 4 cells
  * a column whose cells in the active OU are all pruned draws ~no current: that ADC conversion is skipped
  * the ADC needs ceil(log2(n+1)) bits for n non-zero cells in the OU column (mask-aware precision)
The digital side (ADC rounding, shift-add over input bits) is reconstructed from the simulated currents
and checked against the exact integer dot product.

Run:  .venv/bin/python sim/spice/crossbar_ou.py      (needs ngspice on PATH)
Out:  sim/spice/out/crossbar_ou.cir, .txt (waveforms), crossbar_ou.png, crossbar_ou.md (conversion table)
"""
from __future__ import annotations

import math
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

OUT = Path(__file__).parent / "out"
R_LRS, R_HRS, V_READ, V_WL = 10e3, 1e6, 0.2, 1.2
K = 4                    # OU height (rows on at once)
STEP = 100e-9            # one OU evaluation
W = np.array([           # weight bit-slice (crossbar orientation: rows = inputs, columns = outputs)
    [1, 1, 0, 0],
    [1, 0, 1, 0],
    [1, 1, 0, 0],
    [1, 0, 0, 0],
    [1, 0, 1, 0],
    [1, 1, 0, 0],
    [1, 0, 0, 1],
    [1, 1, 0, 1]])       # column 3 is pruned (all HRS) inside OU 1 (rows 0-3)
X = np.array([3, 1, 2, 3, 1, 0, 3, 2])  # 2-bit input activations, fed bit-serially
ROWS, COLS = W.shape
STEPS = [(ou, b) for b in range(2) for ou in range(ROWS // K)]  # (OU index, input bit): OU1 b0, OU2 b0, OU1 b1, OU2 b1
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # validated categorical slots 1-4 (dataviz reference palette)
INK, MUTED, GRID = "#2b2b2b", "#6b6b66", "#d9d8d2"


def pwl(levels: list[float]) -> str:
    """Piecewise-linear source holding one level per STEP, with 1 ns edges."""
    pts, t = [], 0.0
    for lv in levels:
        pts += [f"{t + 1e-9:.3e} {lv}", f"{t + STEP:.3e} {lv}"]
        t += STEP
    return "PWL(0 0 " + " ".join(pts) + ")"


def netlist() -> str:
    lines = ["* SkipStack crossbar slice: 8x4 1T1R ReRAM, bit-serial inputs, OU of 4 rows",
             ".model nch nmos level=1 vto=0.4 kp=200u",
             ".option reltol=1e-4"]
    for i in range(ROWS):
        wl = [V_WL if ou == i // K else 0.0 for ou, _ in STEPS]           # wordline: on only in its OU's steps
        sl = [V_READ if (X[i] >> b) & 1 else 0.0 for _, b in STEPS]       # source line: input bit b of row i
        lines += [f"Vwl{i} wl{i} 0 {pwl(wl)}", f"Vsl{i} sl{i} 0 {pwl(sl)}"]
        for j in range(COLS):
            r = R_LRS if W[i, j] else R_HRS
            lines += [f"R{i}_{j} sl{i} n{i}_{j} {r:g}",                    # ReRAM cell
                      f"M{i}_{j} n{i}_{j} wl{i} bl{j} 0 nch W=1u L=0.1u"]  # access transistor -> bitline
    for j in range(COLS):
        lines.append(f"Vbl{j} bl{j} 0 0")                                  # bitline held at 0 V; its current = column sum
    vecs = " ".join([f"i(Vbl{j})" for j in range(COLS)] + [f"v(wl{i})" for i in (0, K)])
    lines += [".tran 0.5n {:.3e}".format(STEP * len(STEPS)), ".control", "set wr_singlescale", "set wr_vecnames",
              "run", f"wrdata {OUT / 'crossbar_ou.txt'} {vecs}", "quit", ".endc", ".end"]
    return "\n".join(lines) + "\n"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cir = OUT / "crossbar_ou.cir"
    cir.write_text(netlist())
    subprocess.run(["ngspice", "-b", str(cir)], check=True, capture_output=True)
    data = np.genfromtxt(OUT / "crossbar_ou.txt", names=True)
    t = data[data.dtype.names[0]]
    cur = np.stack([data[n] for n in data.dtype.names[1:1 + COLS]], 1)   # bitline current into Vbl (A)

    # ---- digital side: sample mid-step, ADC = round(I / I_unit), skip empty OU columns, shift-add over input bits
    i_unit = V_READ / R_LRS
    rows_md = ["| Step | OU (rows) | Input bit | Column | Non-zero cells n | Current (µA) | ADC code | ADC bits | Note |",
               "|---|---|---|---|---|---|---|---|---|"]
    y = np.zeros(COLS, dtype=int)
    conv = skipped = 0
    for s, (ou, b) in enumerate(STEPS):
        idx = np.argmin(np.abs(t - (s + 0.6) * STEP))
        rows = slice(ou * K, ou * K + K)
        for j in range(COLS):
            n = int(W[rows, j].sum())
            bits = math.ceil(math.log2(n + 1)) if n else 0
            code = int(round(cur[idx, j] / i_unit))
            conv += 1
            if n == 0:
                skipped += 1
                note = "**skipped** (all cells pruned)"
            else:
                y[j] += code << b
                note = ""
            rows_md.append(f"| {s + 1} | {ou + 1} ({ou * K}-{ou * K + K - 1}) | {b} | {j} | {n} | "
                           f"{cur[idx, j] * 1e6:.2f} | {code if n else '-'} | {bits if n else '-'} | {note} |")
    exact = X @ W
    summary = (f"\nDense ADC for k = {K} rows needs {math.ceil(math.log2(K + 1))} bits; mask-aware ADC uses the bits column. "
               f"Skipped conversions: {skipped} of {conv}.\n\nReconstructed outputs (shift-add over input bits): {y.tolist()}; "
               f"exact integer dot product X·W: {exact.tolist()} -> {'match' if (y == exact).all() else 'MISMATCH'}.\n")
    (OUT / "crossbar_ou.md").write_text("\n".join(rows_md) + "\n" + summary)
    print("\n".join(rows_md) + "\n" + summary)

    # ---- figure: (a) the array and its OUs, (b) bitline currents per step
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
    fig = plt.figure(figsize=(13, 5.6))
    ax0 = fig.add_axes([0.04, 0.12, 0.25, 0.76])
    ax1 = fig.add_axes([0.37, 0.14, 0.6, 0.72])
    ax0.imshow(W, cmap=plt.matplotlib.colors.ListedColormap(["#f4f3ef", "#256abf"]), aspect="equal")
    for i in range(ROWS):
        for j in range(COLS):
            ax0.text(j, i, "LRS" if W[i, j] else "HRS", ha="center", va="center", fontsize=9,
                     color="white" if W[i, j] else MUTED)
    for ou in range(ROWS // K):
        ax0.add_patch(Rectangle((-0.5, ou * K - 0.5), COLS, K, fill=False, lw=2, ec=INK))
        ax0.text(COLS - 0.3, ou * K + K / 2 - 0.5, f"OU {ou + 1}", rotation=90, ha="left", va="center", fontsize=10)
    ax0.add_patch(Rectangle((2.5, -0.5), 1, K, fill=False, lw=2, ec="#eb6834", ls="--"))
    ax0.set_xticks(range(COLS), [f"BL{j}" for j in range(COLS)])
    ax0.set_yticks(range(ROWS), [f"x{i}={X[i]}" for i in range(ROWS)])
    ax0.tick_params(length=0)
    for sp in ax0.spines.values():
        sp.set_visible(False)
    ax0.set_title("(a) 8×4 slice of 1T1R cells\nblue = weight bit 1, grey = 0 / pruned", fontsize=11, loc="left")

    for s, (ou, b) in enumerate(STEPS):
        ax1.axvspan(s * 100, (s + 1) * 100, color="#f4f3ef" if s % 2 == 0 else "white", zorder=0)
        ax1.text(s * 100 + 50, 86, f"OU {ou + 1}, input bit {b}", ha="center", fontsize=10, color=MUTED)
    for j in range(COLS):
        ax1.plot(t * 1e9, cur[:, j] * 1e6, color=COLORS[j], lw=2, label=f"BL{j}")
    # direct end labels, nudged apart where lines end at the same current
    ends = sorted((cur[-5, j] * 1e6, j) for j in range(COLS))
    placed: list[float] = []
    for yv, j in ends:
        yl = max(yv, placed[-1] + 5) if placed else yv
        placed.append(yl)
        ax1.text(402, yl, f"BL{j}", color=INK, fontsize=10, va="center")
    for lvl in range(1, K + 1):
        ax1.axhline(lvl * i_unit * 1e6, color=GRID, lw=0.8, zorder=0)
    ax1.annotate("BL3: all cells in OU 1 pruned, ≈ 0 µA,\nso this ADC conversion is skipped", xy=(50, 1.5), xytext=(104, 68),
                 fontsize=10, color=INK, arrowprops={"arrowstyle": "->", "color": MUTED})
    ax1.set_xlim(0, 400)
    ax1.set_ylim(-3, 92)
    ax1.set_xlabel("time (ns)")
    ax1.set_ylabel("bitline current (µA); grid = 1, 2, 3, 4 cells on")
    ax1.legend(loc="upper right", bbox_to_anchor=(1.0, 0.9), frameon=False, ncol=4, fontsize=10)
    for sp in ("top", "right"):
        ax1.spines[sp].set_visible(False)
    ax1.set_title("(b) ngspice transient: each bitline sums the currents of its active cells", fontsize=11, loc="left")
    fig.savefig(OUT / "crossbar_ou.png", dpi=150)
    print(f"-> {OUT / 'crossbar_ou.png'}")


if __name__ == "__main__":
    main()
