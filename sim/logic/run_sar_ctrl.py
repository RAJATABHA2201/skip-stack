"""SAR ADC control logic at 130 nm and 7 nm. SIMULATED.

The ADC's standard-cell SAR logic is 80% of its energy at 130 nm. Here the same logic (rtl/sar_ctrl.v, identical to
sar_logic() in sim/sky130/tb_adc.py) goes through the digital flow (flow_lib.py) on two platforms, driven by the same
comparator decisions:
  1. reference : the transistor-level SKY130 cells in ngspice (logic only: no DAC, no comparator; ideal clock into the
                 flip-flops, so the clock-net charging is excluded as in OpenSTA's port-driven clock)
  2. sky130hd  : OpenROAD place-and-route + gate-level VCD + OpenSTA power -> must agree with 1 (method check)
  3. asap7     : the same flow on the ASAP7 7 nm predictive PDK (TT, 0.70 V)
Energy per conversion = average power over the simulated window x window / conversions.

Run:  python sim/logic/run_sar_ctrl.py [--clk-ns 10]      Out: sim/logic/out/sar_ctrl.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import flow_lib as F

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
SKY = HERE.parent / "sky130"
N, M = 6, 48                       # 6-bit SAR, 48 conversions


def reference(dec: list[int], T: float) -> dict:
    """Transistor-level SKY130 SAR logic (ngspice), the same schedule as tb_tile/tb_adc."""
    sys.path.insert(0, str(SKY))
    from tb_adc import sar_logic           # noqa: E402
    from spice import header, read_wrdata, run   # noqa: E402
    vdd = 1.8
    t_conv = (N + 2) * T
    rst, cmp_ = [], ["0 0"]
    for m, d in enumerate(dec):
        t0 = m * t_conv
        rst += [f"{t0 + 0.05e-9:.7e} 0", f"{t0 + 0.75 * T:.7e} 0", f"{t0 + 0.75 * T + 0.05e-9:.7e} {vdd}",
                f"{t0 + t_conv - 0.1e-9:.7e} {vdd}"]
        prev = float(cmp_[-1].split()[1])
        for k in range(N):
            tc, val = t0 + (k + 1.5) * T, vdd * ((d >> (N - 1 - k)) & 1)
            cmp_ += [f"{tc:.7e} {prev}", f"{tc + 50e-12:.7e} {val}"]
            prev = val
    lines = [header(stdcells=True), f"Vlog vlog 0 {vdd}", f"Vclk clki 0 PULSE(0 {vdd} {T:.4e} 50p 50p {T / 2:.4e} {T:.4e})",
             f"Vrst rstb 0 PWL({' '.join(rst)})", f"Vcmp comp 0 PWL({' '.join(cmp_)})"] + sar_logic(N, N)
    t_stop = M * t_conv + 0.2 * T
    bits = " ".join(f"v(b{i})" for i in range(N))
    lines += [f".save i(Vlog) {bits}", f".tran 10p {t_stop:.4e}", ".control", "set wr_singlescale", "set wr_vecnames", "run",
              f"wrdata out/sarref.txt i(Vlog) {bits}", ".endc", ".end"]
    run("sarref", "\n".join(lines))
    d = read_wrdata(SKY / "out" / "sarref.txt")
    t = d[list(d)[0]]
    e = float(np.trapezoid(vdd * -d["i(Vlog)"], t))
    wrong = 0
    for m, dv in enumerate(dec):
        tr = m * t_conv + (N + 1.75) * T
        code = sum(int(np.interp(tr, t, d[f"v(b{i})"]) > vdd / 2) << (N - 1 - i) for i in range(N))
        wrong += code != dv
    return {"energy_per_conversion_pJ": e / M * 1e12, "conversions": M, "codes_wrong": wrong, "vdd": vdd, "clk_ns": T * 1e9}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clk-ns", type=float, default=10.0)
    ap.add_argument("--platforms", default="sky130hd,asap7")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(7)
    dec = [int(x) for x in rng.integers(0, 2 ** N, M)]
    (OUT / "sar_dec.hex").write_text("".join(f"{x:02x}\n" for x in dec))
    base = {"N_CONV": M, "CLK_NS": a.clk_ns, "DEC": f'\\"{OUT}/sar_dec.hex\\"'}
    tb = HERE / "tb/tb_sar_ctrl.v"
    out = {"evidence": "SIMULATED: ngspice transistor-level reference (SKY130 cells); OpenROAD/ORFS + Icarus gate-level "
                       "VCD + OpenSTA on sky130hd and asap7 (7 nm predictive PDK, TT 0.70 V)",
           "N": N, "conversions": M, "clk_ns": a.clk_ns,
           "rtl_check": F.iverilog([HERE / "rtl/sar_ctrl.v", tb], base, "sar_rtl", OUT)}
    assert out["rtl_check"]["errors"] == 0, out["rtl_check"]
    out["reference_sky130_transistor"] = reference(dec, a.clk_ns * 1e-9)
    print("reference:", out["reference_sky130_transistor"])
    window_s = M * (N + 2) * a.clk_ns * 1e-9 + 0.2 * a.clk_ns * 1e-9
    for plat in a.platforms.split(","):
        res = F.pnr("sar_ctrl", plat, ["/work/rtl/sar_ctrl.v"], a.clk_ns, util=20)
        cells = F.cell_models(plat)
        vcd = OUT / f"sar_ctrl_{plat}.vcd"
        gate = F.iverilog([cells, res / "6_final.v", tb], base | {"VCD": f'\\"{vcd}\\"'}, f"sar_gate_{plat}", OUT)
        assert gate["errors"] == 0, (plat, gate)
        p = F.power("sar_ctrl", plat, res, vcd)
        tot = p["power_W"]["Total"]["total"]
        clock = p["power_W"].get("Clock", {}).get("total", 0.0)
        out[plat] = {"gate_check": gate, **p, "vdd": F.PLATFORMS[plat]["vdd"],
                     "energy_per_conversion_pJ": tot * window_s / M * 1e12,
                     "energy_per_conversion_no_clock_tree_pJ": (tot - clock) * window_s / M * 1e12}
        print(plat, {k: out[plat][k] for k in ("energy_per_conversion_pJ", "energy_per_conversion_no_clock_tree_pJ",
                                               "slack_ns", "cell_area_um2")})
    (OUT / "sar_ctrl.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
