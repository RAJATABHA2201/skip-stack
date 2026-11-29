"""Block 1 — 1T1R ReRAM cell (SKY130 fallback, ngspice). SIMULATED.

Cell = SKY130 5 V access NMOS (sky130_fd_pr__nfet_g5v0d10v5, as in SkyWater's 1T1R cell) + SkyWater ReRAM model.
Read scheme (used by the column/tile testbenches): input bit on the wordline (gate), bitline (top electrode)
clamped at V_read, source line at 0 V; the cell current flows into the bitline sense circuit.

Measures:
  1. access-transistor on-resistance vs width and wordline voltage  -> choose the access device
  2. four filament states with evenly spaced read conductances (2 bits/cell), I-V of each level
  3. read current per level through the full 1T1R at V_read, and its error vs the ideal linear level
  4. leakage: pruned cell (HRS, wordline on) and unselected row (LRS, wordline off)
  5. read energy per cell from integral(V*I dt) over one read pulse
at 27 C and 105 C (Raptor reports junction temperatures up to 105 C).

Run:  python sim/sky130/tb_cell.py        Out: sim/sky130/out/cell.json, cell_iv.png
"""
from __future__ import annotations

import json
import math

import matplotlib.pyplot as plt
import numpy as np

from spice import NFET_HV, OUT, header, read_wrdata, run

# ReRAM model constants (models/reram_sky130.lib)
TOX, TFMIN, TFMAX, IK1, TFREF, VREF = 5.0e-9, 3.3e-9, 4.9e-9, 6.140e-5, 4.7249e-9, 0.430

V_READ = 0.2          # bitline read voltage [V]
# access transistor as drawn in SkyWater's 1T1R cell layout (cells/1T1R_larger/1T1R_larger.gds):
# poly-over-diffusion gate 0.5 um x 1.5 um, HVI layer present (5 V device); cell boundary 2.335 x 3.410 um
W_ACC, L_ACC = 1.5, 0.5
CELL_AREA_UM2 = 2.335 * 3.410
T_READ = 10e-9        # read pulse used for the energy measurement [s]
TEMPS = (27.0, 105.0)


def g_read(tf: float, v: float = V_READ) -> float:
    """Chord conductance I/V of the ReRAM at filament thickness tf (model equation)."""
    return IK1 * math.exp(-(TOX - tf) / (TOX - TFREF)) * math.sinh(v / VREF) / v


def tf_for_g(g: float, v: float = V_READ) -> float:
    """Filament thickness that gives chord conductance g at bias v (inverse of g_read)."""
    return TOX + (TOX - TFREF) * math.log(g * v / (IK1 * math.sinh(v / VREF)))


def levels(n_levels: int = 4, r_min: float | None = None) -> list[float]:
    """Filament thicknesses for n evenly spaced conductances between HRS (Tf_min) and G_max (r_min or Tf_max)."""
    g_hrs = g_read(TFMIN)
    g_max = g_read(TFMAX) if r_min is None else 1.0 / r_min
    return [tf_for_g(g_hrs + k * (g_max - g_hrs) / (n_levels - 1)) for k in range(n_levels)]


def ron_sweep(temp: float) -> dict:
    """Access NMOS on-resistance at V_DS = 50 mV for a grid of widths and wordline voltages."""
    widths, vwls = [0.42, 0.84, W_ACC, 3.0], [1.8, 2.5, 3.3]
    lines = [header(temp=temp)]
    for i, w in enumerate(widths):
        lines.append(f"Xm{i} d{i} g 0 0 {NFET_HV} W={w} L={L_ACC}\nVd{i} d{i} 0 0.05")
    lines += ["Vg g 0 1.8", ".dc Vg 1.8 3.3 0.05", ".control", "set wr_singlescale", "set wr_vecnames", "run",
              "wrdata out/ron.txt " + " ".join(f"i(Vd{i})" for i in range(len(widths))), ".endc", ".end"]
    run(f"cell_ron_{int(temp)}", "\n".join(lines))
    d = read_wrdata(OUT / "ron.txt")
    vg = d[list(d)[0]]
    out = {}
    for i, w in enumerate(widths):
        i_d = -d[list(d)[i + 1]]
        out[w] = {f"{v:.1f}": float(0.05 / np.interp(v, vg, i_d)) for v in vwls}
    return out


def cell_tb(tfs: list[float], w: float, vwl: float, temp: float) -> dict:
    """I-V of each level (ReRAM alone and 1T1R), read currents, leakage, read energy."""
    n = len(tfs)
    lines = [header(temp=temp), f"Vbl bl 0 {V_READ}", f"Vwl wl 0 {vwl}", "Vwloff wloff 0 0"]
    for k, tf in enumerate(tfs):
        lines += [f"Xr{k} bl m{k} reram_read tf={tf:.6e}",                 # 1T1R, wordline on
                  f"Xa{k} m{k} wl s{k} 0 {NFET_HV} W={w} L={L_ACC}", f"Vs{k} s{k} 0 0",
                  f"Xo{k} bl o{k} reram_read tf={tf:.6e}", f"Vo{k} o{k} 0 0"]   # ReRAM alone
    # unselected row: LRS cell, wordline off
    lines += [f"Xru bl mu reram_read tf={tfs[-1]:.6e}", f"Xau mu wloff su 0 {NFET_HV} W={w} L={L_ACC}", "Vsu su 0 0"]
    vecs = " ".join([f"i(Vs{k})" for k in range(n)] + [f"i(Vo{k})" for k in range(n)] + ["i(Vsu)"])
    lines += [f".dc Vbl 0 0.4 0.005", ".control", "set wr_singlescale", "set wr_vecnames", "run",
              f"wrdata out/cell_iv.txt {vecs}", ".endc", ".end"]
    run(f"cell_iv_{int(temp)}", "\n".join(lines))
    d = read_wrdata(OUT / "cell_iv.txt")
    keys = list(d)
    v = d[keys[0]]
    i_1t1r = [d[keys[1 + k]] for k in range(n)]
    i_rr = [d[keys[1 + n + k]] for k in range(n)]
    i_unsel = d[keys[1 + 2 * n]]
    at = lambda arr: float(np.interp(V_READ, v, arr))
    i_read = [at(a) for a in i_1t1r]
    ideal = [i_read[0] + k * (i_read[-1] - i_read[0]) / (n - 1) for k in range(n)]
    step = (i_read[-1] - i_read[0]) / (n - 1)

    # read energy: transient pulse on the bitline, energy drawn from the read source
    tl = [header(temp=temp), "Vwl wl 0 {}".format(vwl)]
    for k, tf in enumerate(tfs):
        tl += [f"Vb{k} b{k} 0 PULSE(0 {V_READ} 1n 100p 100p {T_READ} 50n)",
               f"Xr{k} b{k} m{k} reram_read tf={tf:.6e}", f"Xa{k} m{k} wl 0 0 {NFET_HV} W={w} L={L_ACC}"]
    tl += [f".tran 10p {T_READ + 5e-9}", ".control", "set wr_singlescale", "set wr_vecnames", "run",
           "wrdata out/cell_tran.txt " + " ".join(f"v(b{k}) i(Vb{k})" for k in range(n)), ".endc", ".end"]
    run(f"cell_tran_{int(temp)}", "\n".join(tl))
    t = read_wrdata(OUT / "cell_tran.txt")
    tk = list(t)
    time = t[tk[0]]
    e_read = []
    for k in range(n):
        vb, ib = t[tk[1 + 2 * k]], t[tk[2 + 2 * k]]
        e_read.append(float(np.trapezoid(vb * -ib, time)))  # source current is negative when delivering

    return {"v": v, "i_1t1r": i_1t1r, "i_rr": i_rr,
            "read_current_uA": [x * 1e6 for x in i_read],
            "ideal_current_uA": [x * 1e6 for x in ideal],
            "level_error_pct_of_step": [100 * (a - b) / step for a, b in zip(i_read, ideal)],
            "reram_alone_uA": [at(a) * 1e6 for a in i_rr],
            "access_drop_pct": [100 * (1 - at(a) / at(b)) for a, b in zip(i_1t1r, i_rr)],
            "leak_pruned_cell_nA": i_read[0] * 1e9,
            "leak_unselected_row_nA": at(i_unsel) * 1e9,
            "nonlinearity_lrs_pct": 100 * (math.sinh(V_READ / VREF) / (V_READ / VREF) - 1),
            "read_energy_fJ": [e * 1e15 for e in e_read],
            "read_pulse_ns": T_READ * 1e9}


ACCESS_FRACTION = 0.05   # design rule: access R_on below 5 % of the lowest cell resistance used
# (key, V_WL, forced R_min): the two access-limited windows, plus a low-conductance window at 1.8 V whose top level
# draws ~4x less current, so a 4x taller OU carries the same bitline current (the k = 32 experiment)
DESIGNS = (("vwl_1.8", 1.8, None), ("vwl_3.3", 3.3, None), ("vwl_1.8_lowG", 1.8, 220e3))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"evidence": "SIMULATED (ngspice 41, SKY130 tt, fallback node 130 nm)", "v_read_V": V_READ,
           "cell_area_um2": CELL_AREA_UM2, "access_W_L_um": [W_ACC, L_ACC],
           "R_LRS_full_ohm": 1 / g_read(TFMAX), "R_HRS_ohm": 1 / g_read(TFMIN), "designs": {}}
    ron = ron_sweep(27.0)
    res["access_ron_ohm"] = {str(w): r for w, r in ron.items()}
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for key, vwl, forced in DESIGNS:
        r_on = ron[W_ACC][f"{vwl:.1f}"]
        r_min = forced or max(1 / g_read(TFMAX), r_on / ACCESS_FRACTION)   # window set by the access device
        tfs = levels(4, r_min)
        d = {"V_WL": vwl, "R_on_ohm": r_on, "R_min_ohm": r_min, "G_max_uS": 1e6 / r_min,
             "levels_tf_nm": [t * 1e9 for t in tfs], "levels_R_ohm_model": [1 / g_read(t) for t in tfs],
             "by_temp": {}}
        for temp in TEMPS:
            r = cell_tb(tfs, W_ACC, vwl, temp)
            if temp == TEMPS[0]:
                for k in range(len(tfs)):
                    axs[0].plot(r["v"], r["i_1t1r"][k] * 1e6, ("-" if key == "vwl_1.8" else "--"),
                                label=f"{key}, level {k}")
            axs[1].plot(range(len(tfs)), r["read_current_uA"], "o-", label=f"{key}, {temp:.0f} C")
            d["by_temp"][f"{temp:.0f}C"] = {k: v for k, v in r.items() if k not in ("v", "i_1t1r", "i_rr")}
        res["designs"][key] = d
    axs[0].axvline(V_READ, color="0.5", lw=0.8)
    axs[0].set(xlabel="bitline voltage (V)", ylabel="1T1R current (uA)", title="1T1R I-V per weight level")
    axs[0].legend(fontsize=6)
    axs[1].set(xlabel="weight level (2 bits/cell)", ylabel=f"read current at {V_READ} V (uA)", title="Read current per level")
    axs[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "cell_iv.png", dpi=150)
    (OUT / "cell.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
