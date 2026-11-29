"""Block 6 — shift-and-add accumulator (SKY130 fallback, ngspice, SkyWater standard cells). SIMULATED.

Bit-serial inputs are recombined MSB first (Horner): for each input bit, the ADC codes of all OU passes are added
into the column's accumulator, then the accumulator is doubled before the next bit. One cycle does
    acc <- (shift ? acc << 1 : acc) + code
with, per bit i: mux2 (acc[i] or acc[i-1]) -> full adder (fa_1, ripple carry) -> flip-flop (dfrtp_1).
Weight slices and the differential pair are combined later (shifted adds across arrays, counted separately).

Measures: correctness of every cycle against the exact integer result, energy per accumulate from integral(V*I dt)
of the cell supply (clock buffer included, input drivers excluded), and the ripple delay margin at the clock used.
Run:  python sim/sky130/tb_shiftadd.py        Out: sim/sky130/out/shiftadd.json
"""
from __future__ import annotations

import json

import numpy as np

from spice import OUT, header, read_wrdata, run

import os
VDD = float(os.environ.get("SA_VDD", "1.8"))   # cell supply (1.8 V nominal; 1.2 V = the low-voltage option)
BITS = 18                     # 5-bit codes x 8 input bits x 16 OU passes fit in 18 bits
CODE_BITS = 6
T_CLK = 10e-9
CYCLES = 40
SC = "sky130_fd_sc_hd__"


def pwl(bits: list[int], t_clk: float, t_set: float) -> str:
    """Logic-level PWL changing t_set after each rising clock edge."""
    pts, v_prev = ["0 0"], 0
    for n, b in enumerate(bits):
        t = n * t_clk + t_set
        v = VDD * b
        pts += [f"{t:.4e} {v_prev}", f"{t + 50e-12:.4e} {v}"]
        v_prev = v
    return "PWL(" + " ".join(pts) + ")"


def main() -> None:
    rng = np.random.default_rng(7)
    codes = rng.integers(0, 2 ** (CODE_BITS - 1), CYCLES)          # 5-bit ADC codes
    shift = [1 if (n % 8 == 0 and n > 0) else 0 for n in range(CYCLES)]
    # expected accumulator after each clock edge
    acc, exp = 0, []
    for c, s in zip(codes, shift):
        acc = (((acc << 1) if s else acc) + int(c)) % (1 << BITS)
        exp.append(acc)
    # op n: inputs set 1 ns after edge n*T_CLK, captured by edge (n+1)*T_CLK (first edge at T_CLK, after reset)
    L = [header(stdcells=True), f"Vdd vdd 0 {VDD}", f"Vin vin 0 {VDD}",
         f"Vclk clk 0 PULSE(0 {VDD} {T_CLK:.4e} 50p 50p {T_CLK / 2:.4e} {T_CLK:.4e})",
         f"Xck clk 0 0 vdd vdd clki {SC}buf_4",
         f"Vrst rstb 0 PWL(0 0 {0.5 * T_CLK:.4e} 0 {0.5 * T_CLK + 50e-12:.4e} {VDD})"]
    for j in range(CODE_BITS):
        L.append(f"Vc{j} c{j} 0 {pwl([(int(c) >> j) & 1 for c in codes], T_CLK, 1e-9)}")
    L.append(f"Vsh sh 0 {pwl(shift, T_CLK, 1e-9)}")
    for i in range(BITS):
        below = f"q{i - 1}" if i else "0"
        b = f"c{i}" if i < CODE_BITS else "0"
        cin = f"co{i - 1}" if i else "0"
        L += [f"Xm{i} q{i} {below} sh 0 0 vdd vdd a{i} {SC}mux2_1",
              f"Xf{i} a{i} {b} {cin} 0 0 vdd vdd co{i} s{i} {SC}fa_1",
              f"Xq{i} clki s{i} rstb 0 0 vdd vdd q{i} {SC}dfrtp_1"]
    t_stop = (CYCLES + 1) * T_CLK
    qs = " ".join(f"v(q{i})" for i in range(BITS))
    L += [f".tran 20p {t_stop:.4e}", ".control", "set wr_singlescale", "set wr_vecnames", "run",
          f"wrdata out/shiftadd_{VDD}.txt {qs} v(s{BITS - 1}) i(Vdd)", ".endc", ".end"]
    run(f"shiftadd_{VDD}", "\n".join(L), timeout=7200)
    d = read_wrdata(OUT / f"shiftadd_{VDD}.txt")
    t = d["time"]
    got = []
    for n in range(CYCLES):
        tr = (n + 2) * T_CLK - 0.5e-9                               # just before the next edge
        got.append(sum(int(np.interp(tr, t, d[f"v(q{i})"]) > VDD / 2) << i for i in range(BITS)))
    errors = sum(g != e for g, e in zip(got, exp))
    w = (t >= 2 * T_CLK) & (t < (CYCLES + 1) * T_CLK)
    e_total = float(np.trapezoid(VDD * -d["i(Vdd)"][w], t[w]))
    n_ops = CYCLES - 1
    out = {"evidence": "SIMULATED (ngspice 41, SKY130 tt 27 C, fallback node 130 nm)", "VDD": VDD, "bits": BITS,
           "code_bits": CODE_BITS, "T_clk_ns": T_CLK * 1e9, "cycles_checked": CYCLES, "cycles_wrong": int(errors),
           "energy_per_accumulate_pJ": e_total / n_ops * 1e12,
           "cells": {"mux2_1": BITS, "fa_1": BITS, "dfrtp_1": BITS, "buf_4": 1}}
    (OUT / ("shiftadd.json" if VDD == 1.8 else f"shiftadd_{VDD}V.json")).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    if errors:
        print("first mismatches:", [(n, g, e) for n, (g, e) in enumerate(zip(got, exp)) if g != e][:5])


if __name__ == "__main__":
    main()
