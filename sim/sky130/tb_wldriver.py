"""Block 3 — wordline driver / 1-bit input DAC (SKY130 fallback, ngspice). SIMULATED.

Bit-serial inputs: in each OU step, row i's wordline pulses high if bit b of input x_i is 1. The driver therefore
works as a 1-bit DAC, and its energy is paid once per (row, input bit) with a 1.

Load = one full crossbar row: 128 SkyWater access transistors (sky130_fd_pr__nfet_g5v0d10v5, W/L from the 1T1R
layout), each with its ReRAM to a column bitline held at V_read, plus the distributed wordline wire (one RC segment
per cell pitch). Drivers:
  V_WL = 1.8 V : SKY130 standard cells inv_1 -> inv_2 -> inv_4 -> inv_16 (taper, non-inverting)
  V_WL = 3.3 V : 1.8 V input -> cross-coupled 5 V level shifter -> 5 V inverter chain (5 V devices, as in ReRAM macros)
Measures: energy per wordline pulse (rise + fall) from integral(V*I dt) of every supply, far-end 10-90 % rise time,
time to settle within 1 % (sets the OU step time), and idle leakage power.

Run:  python sim/sky130/tb_wldriver.py        Out: sim/sky130/out/wldriver.json, wldriver.png
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np

from spice import NFET_HV, OUT, PFET_HV, header, read_wrdata, run
from tb_cell import CELL_AREA_UM2, L_ACC, V_READ, W_ACC
from wires import wire_rc

COLS = 128
CELL_W_UM = 2.335            # cell pitch along the wordline (layout width of the 1T1R cell)
T_PULSE = 20e-9


def row_load(levels_tf: float) -> list[str]:
    """128 access transistors + ReRAMs on a distributed wordline wl0..wl128 (driver at wl0)."""
    r_seg, c_seg = wire_rc("met1", CELL_W_UM, width_um=0.14)
    lines = ["Vbl blr 0 {}".format(V_READ)]
    for j in range(COLS):
        lines += [f"Rw{j} wl{j} wl{j + 1} {r_seg:.4g}", f"Cw{j} wl{j + 1} 0 {c_seg:.4g}",
                  f"Xa{j} m{j} wl{j + 1} 0 0 {NFET_HV} W={W_ACC} L={L_ACC}",
                  f"Xr{j} blr m{j} reram_read tf={levels_tf:.6e}"]
    return lines


def driver_lv() -> list[str]:
    """1.8 V standard-cell taper (4 stages, non-inverting) driving wl0 from input 'in'."""
    sc = "sky130_fd_sc_hd__"
    return [f"Xd1 in 0 0 vdd vdd n1 {sc}inv_1", f"Xd2 n1 0 0 vdd vdd n2 {sc}inv_2",
            f"Xd3 n2 0 0 vdd vdd n3 {sc}inv_4", f"Xd4 n3 0 0 vdd vdd wl0 {sc}inv_16"]


def driver_hv() -> list[str]:
    """1.8 V input -> 5 V-device level shifter -> 5 V-device inverter taper, output at V_WL on wl0."""
    sc = "sky130_fd_sc_hd__"
    lines = [f"Xi0 in 0 0 vdd vdd inb {sc}inv_1"]
    # cross-coupled level shifter: pull-downs driven by in / inb, cross-coupled pull-ups on vddh
    lines += [f"Xls1 lsb in 0 0 {NFET_HV} W=2 L=0.5", f"Xls2 ls inb 0 0 {NFET_HV} W=2 L=0.5",
              f"Xls3 lsb ls vddh vddh {PFET_HV} W=0.84 L=0.5", f"Xls4 ls lsb vddh vddh {PFET_HV} W=0.84 L=0.5"]
    # ls follows 'in' at the high level; three-stage taper (odd count inverts, so drive from lsb)
    prev, sizes = "lsb", [(1.0, 2.0), (4.0, 8.0), (16.0, 32.0)]
    for i, (wn, wp) in enumerate(sizes):
        out = "wl0" if i == len(sizes) - 1 else f"h{i}"
        lines += [f"Xhn{i} {out} {prev} 0 0 {NFET_HV} W={wn} L=0.5", f"Xhp{i} {out} {prev} vddh vddh {PFET_HV} W={wp} L=0.5"]
        prev = out
    return lines


def simulate(vwl: float, tf: float, temp: float = 27.0) -> dict:
    hv = vwl > 1.8 + 1e-9
    lines = [header(temp=temp, stdcells=True), "Vdd vdd 0 1.8"]
    if hv:
        lines.append(f"Vddh vddh 0 {vwl}")
    # input: idle 5 ns, high for T_PULSE, low again; second identical pulse to check repeatability
    lines.append(f"Vin in 0 PULSE(0 1.8 5n 50p 50p {T_PULSE} {2 * T_PULSE + 10e-9})")
    lines += driver_hv() if hv else driver_lv()
    lines += row_load(tf)
    t_end = 5e-9 + 2 * (2 * T_PULSE + 10e-9)
    vecs = "v(in) v(wl0) v(wl64) v(wl128) i(Vdd)" + (" i(Vddh)" if hv else "")
    lines += [f".tran 5p {t_end:.3e}", ".control", "set wr_singlescale", "set wr_vecnames", "run",
              f"wrdata out/wl_{vwl}.txt {vecs}", ".endc", ".end"]
    run(f"wldriver_{vwl}_{int(temp)}", "\n".join(lines))
    d = read_wrdata(OUT / f"wl_{vwl}.txt")
    t = d["time"]
    p = 1.8 * -d["i(Vdd)"] + (vwl * -d["i(Vddh)"] if hv else 0)
    period = 2 * T_PULSE + 10e-9
    # energy over the second full pulse period (first one settles initial conditions)
    w = (t >= 5e-9 + period - 2e-9) & (t <= 5e-9 + 2 * period - 2e-9)
    e_pulse = float(np.trapezoid(p[w], t[w]))
    # idle leakage: average power in the last 3 ns before the second pulse (input low, wordline low)
    idle = (t >= 5e-9 + period - 5e-9) & (t <= 5e-9 + period - 1e-9)
    p_idle = float(np.mean(p[idle]))
    e_pulse -= p_idle * (t[w][-1] - t[w][0])  # dynamic energy only; leakage reported separately
    far = d["v(wl128)"]
    t0 = 5e-9 + period          # second rising input edge
    seg = t >= t0
    tt, vf = t[seg], far[seg]
    t10 = tt[np.argmax(vf >= 0.1 * vwl)]
    t90 = tt[np.argmax(vf >= 0.9 * vwl)]
    t99 = tt[np.argmax(vf >= 0.99 * vwl)]
    c_wl = e_pulse / vwl ** 2 if not hv else None
    return {"V_WL": vwl, "energy_per_pulse_pJ": e_pulse * 1e12, "energy_per_cell_fJ": e_pulse / COLS * 1e15,
            "far_end_rise_10_90_ns": (t90 - t10) * 1e9, "delay_to_99pct_ns": (t99 - t0) * 1e9,
            "idle_leakage_nW": p_idle * 1e9, "effective_C_fF": c_wl * 1e15 if c_wl else None,
            "_wave": (t, d["v(wl0)"], far)}


def main() -> None:
    cell = json.loads((OUT / "cell.json").read_text())
    res = {"evidence": "SIMULATED (ngspice 41, SKY130 tt, fallback node 130 nm)", "columns": COLS,
           "cell_area_um2": CELL_AREA_UM2, "designs": {}}
    fig, ax = plt.subplots(figsize=(7, 4))
    for key, d in cell["designs"].items():
        vwl = d["V_WL"]
        tf = d["levels_tf_nm"][-1] * 1e-9           # load with the highest-conductance level (worst case)
        r = simulate(vwl, tf)
        t, near, far = r.pop("_wave")
        ax.plot(t * 1e9, far, label=f"far end, V_WL {vwl} V")
        ax.plot(t * 1e9, near, ":", color=ax.lines[-1].get_color(), label=f"near end, V_WL {vwl} V")
        res["designs"][key] = r
    ax.set(xlabel="time (ns)", ylabel="wordline voltage (V)", title=f"Wordline pulse, {COLS} cells")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "wldriver.png", dpi=150)
    (OUT / "wldriver.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
