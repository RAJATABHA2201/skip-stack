"""Block 4 — sample-and-hold + 8:1 column mux (SKY130 fallback, ngspice). SIMULATED.

Pipelining: while the ADC converts the previous OU pass, each column already integrates the next one, so the held
integration voltage is first copied to a per-column hold capacitor C_sh. Sampling is charge sharing: C_sh is reset
to VDD (the integration node's precharge level), then a transmission gate connects it to the integration node for
T_SAMPLE. Both start at VDD, so the signal dV is scaled by the fixed gain C_int / (C_int + C_sh). An 8:1
transmission-gate mux then connects one column's C_sh at a time to the shared ADC input (a comparator gate, plus the
mux and wire parasitics) for one conversion.

Measures, for 8 columns with random held signals:
  sample gain and its linearity, charge-injection offset (in column LSB), settling time;
  energy per column sample (reset of C_sh + switch drive) and per mux selection (decoder + switch drive),
  from integral(V*I dt) of every supply.
Run:  python sim/sky130/tb_shmux.py        Out: sim/sky130/out/shmux.json
"""
from __future__ import annotations

import json

import numpy as np

from blocks import VDD, mim
from spice import NFET, OUT, PFET, header, read_wrdata, run
from tb_column import DV_FS

import os

# Defaults = the k = 8 design. Other operating points via environment variables (e.g. k = 32 below):
#   SH_C_INT=574.5e-15 SH_C_SH=100e-15 SH_T_CONV=120e-9 SH_DV_FS=0.62 SH_LSB=4.853e-3 SH_NAME=k32 python tb_shmux.py
COLS = 8
C_INT = float(os.environ.get("SH_C_INT", "349e-15"))   # column integration cap (k = 8: 349 fF, Block 2)
C_SH = float(os.environ.get("SH_C_SH", "100e-15"))     # per-column hold cap
T_SAMPLE = 2e-9
T_CONV = float(os.environ.get("SH_T_CONV", "70e-9"))   # mux dwell per column = one conversion (5-bit at 10 ns)
NAME = os.environ.get("SH_NAME", "")
DV_FS = float(os.environ.get("SH_DV_FS", DV_FS))       # held signal range (k = 32: 0.5 V signal + 0.114 V offset)
SC = "sky130_fd_sc_hd__"
LSB_COL = float(os.environ.get("SH_LSB", DV_FS / 24))  # column LSB (k = 8: 24 level steps over the full scale)


def tg(name: str, a: str, b: str, en: str, enb: str, w: float = 0.84) -> list[str]:
    """Transmission gate between a and b, on when en = 1 (enb = its complement)."""
    return [f"X{name}n {a} {en} {b} 0 {NFET} W={w} L=0.15", f"X{name}p {a} {enb} {b} vdd {PFET} W={2 * w} L=0.15"]


def netlist(dvs: list[float], tag: str) -> tuple[str, float]:
    """8 columns: integration node held at VDD - dv (ideal source through C_INT), sample at t_s, then mux each."""
    t_rst, t_s = 1.9e-9, 2e-9         # C_sh reset from 0.25 ns to 1.9 ns (a 0.75 ns reset left 0.5 LSB of memory)
    t_mux0 = t_s + T_SAMPLE + 0.5e-9
    t_end = t_mux0 + COLS * T_CONV
    L = [header(stdcells=True), f"Vdd vdd 0 {VDD}", f"Vsw vsw 0 {VDD}", f"Vmx vmx 0 {VDD}"]
    # sample control: reset C_sh to VDD (PMOS) for t_rst, then the sampling TG for T_SAMPLE (shared by 8 columns)
    # C_sh starts at the previous pass's held value, so the reset energy of a real cycle is measured
    L += [f"Vrb rstb 0 PWL(0 {VDD} 0.2n {VDD} 0.25n 0 {t_rst:.4e} 0 {t_rst + 0.05e-9:.4e} {VDD})",
          f"Vs smp 0 PWL(0 0 {t_s:.4e} 0 {t_s + 0.05e-9:.4e} {VDD} {t_s + T_SAMPLE:.4e} {VDD} {t_s + T_SAMPLE + 0.05e-9:.4e} 0)",
          f"Xsi smp 0 0 vsw vsw smpb {SC}inv_4"]
    for c, dv in enumerate(dvs):
        # held integration node: C_INT charged to VDD - dv (as left by Block 2), then floating
        prev = float(np.random.default_rng(100 + c).uniform(0, DV_FS)) * C_INT / (C_INT + C_SH)
        L += [mim(f"ci{c}", f"int{c}", "0", C_INT), f".ic v(int{c})={VDD - dv:.5f} v(sh{c})={VDD - prev:.5f}",
              f"Xr{c} sh{c} rstb vsw vsw {PFET} W=0.84 L=0.15", mim(f"cs{c}", f"sh{c}", "0", C_SH)]
        L += tg(f"s{c}", f"int{c}", f"sh{c}", "smp", "smpb")
        # mux: one-hot select from a 3-bit counter decoded by standard cells (decoder energy on vmx)
        L += tg(f"m{c}", f"sh{c}", "adc", f"sel{c}", f"selb{c}")
        t0 = t_mux0 + c * T_CONV
        # the ADC node is reset to VDD for 0.3 ns before each selection: without it the node keeps the previous
        # column's voltage and charge sharing leaks ~C_adc/(C_sh+C_adc) of it into the next column
        L += [f"Vsel{c} seld{c} 0 PWL(0 0 {t0 + 0.35e-9:.4e} 0 {t0 + 0.4e-9:.4e} {VDD} {t0 + T_CONV - 0.3e-9:.4e} {VDD} "
              f"{t0 + T_CONV - 0.25e-9:.4e} 0)",
              f"Xbs{c} seld{c} 0 0 vmx vmx selb{c} {SC}inv_2", f"Xbt{c} selb{c} 0 0 vmx vmx sel{c} {SC}inv_2"]
    ar = " ".join(f"{t_mux0 + c * T_CONV:.4e} {VDD} {t_mux0 + c * T_CONV + 0.02e-9:.4e} 0 "
                  f"{t_mux0 + c * T_CONV + 0.3e-9:.4e} 0 {t_mux0 + c * T_CONV + 0.32e-9:.4e} {VDD}" for c in range(COLS))
    L += [f"Var arstd 0 PWL(0 {VDD} {ar})", f"Xab arstd 0 0 vmx vmx arst {SC}inv_1",
          f"Xai arst 0 0 vmx vmx arstb {SC}inv_1", f"Xra adc arstb vmx vmx {PFET} W=0.84 L=0.15",
          "Cadc adc 0 15f"]                                                   # comparator gate + mux wire (note below)
    vec = " ".join([f"v(sh{c})" for c in range(COLS)] + [f"v(int{c})" for c in range(COLS)])
    L += [f".tran 10p {t_end:.4e}", ".control", "set wr_singlescale", "set wr_vecnames", "run",
          f"wrdata out/shmux{NAME}_{tag}.txt v(adc) {vec} i(Vsw) i(Vmx)", ".endc", ".end"]
    return "\n".join(L), t_mux0


def main() -> None:
    rng = np.random.default_rng(3)
    res_all = []
    for trial in range(3):
        dvs = list(rng.uniform(0, DV_FS, COLS))
        if trial == 0:
            dvs = list(np.linspace(0, DV_FS, COLS))
        net, t_mux0 = netlist(dvs, str(trial))
        run(f"shmux{NAME}_{trial}", net)
        d = read_wrdata(OUT / f"shmux{NAME}_{trial}.txt")
        t = d["time"]
        at = lambda n, tt: float(np.interp(tt, t, d[n]))
        smp_end = 2e-9 + T_SAMPLE + 0.3e-9
        held = [VDD - at(f"v(sh{c})", smp_end) for c in range(COLS)]
        adc_seen = [VDD - at("v(adc)", t_mux0 + (c + 0.5) * T_CONV) for c in range(COLS)]
        # settling of the mux: time for the ADC node to come within 0.1 LSB of its final value
        settle = []
        for c in range(COLS):
            t0 = t_mux0 + c * T_CONV
            seg = (t >= t0) & (t <= t0 + T_CONV / 2)
            fin = at("v(adc)", t0 + T_CONV / 2)
            ok = np.abs(d["v(adc)"][seg] - fin) < 0.1 * LSB_COL
            idx = np.argmax(~ok[::-1]) if not ok.all() else len(ok)
            settle.append(float((t[seg][len(ok) - idx] - t0) * 1e9) if idx < len(ok) else 0.0)
        # sampling settling: the sample node within 0.1 LSB of its value at the end of the sample window
        e_sample = float(np.trapezoid(VDD * -d["i(Vsw)"][t <= smp_end], t[t <= smp_end]))
        e_mux = float(np.trapezoid(VDD * -d["i(Vmx)"][t >= t_mux0], t[t >= t_mux0]))
        res_all.append({"dv": dvs, "held": held, "adc": adc_seen, "settle_ns": settle,
                        "e_sample_total": e_sample, "e_mux_total": e_mux})
    dv = np.concatenate([r["dv"] for r in res_all])
    held = np.concatenate([r["held"] for r in res_all])
    seen = np.concatenate([r["adc"] for r in res_all])
    g1, o1 = np.polyfit(dv, held, 1)
    g2, o2 = np.polyfit(dv, seen, 1)
    out = {"evidence": "SIMULATED (ngspice 41, SKY130 tt 27 C, fallback node 130 nm)",
           "C_int_fF": C_INT * 1e15, "C_sh_fF": C_SH * 1e15, "T_sample_ns": T_SAMPLE * 1e9,
           "sample_gain": float(g1), "sample_gain_ideal": C_INT / (C_INT + C_SH),
           "sample_offset_lsb": float(o1 / LSB_COL),
           "sample_inl_max_lsb": float(np.abs(held - (g1 * dv + o1)).max() / (g1 * LSB_COL)),
           "through_mux_gain": float(g2), "through_mux_gain_ideal": C_INT / (C_INT + C_SH) * C_SH / (C_SH + 15e-15), "through_mux_inl_max_lsb": float(np.abs(seen - (g2 * dv + o2)).max() / (g2 * LSB_COL)),
           "mux_settle_to_0.1lsb_ns_max": float(max(max(r["settle_ns"]) for r in res_all)),
           "energy_per_column_sample_pJ": float(np.mean([r["e_sample_total"] for r in res_all]) / COLS * 1e12),
           "energy_per_mux_select_pJ": float(np.mean([r["e_mux_total"] for r in res_all]) / COLS * 1e12),
           "note": "ADC input node modelled as 15 fF (comparator input ~2 fF + 8 TG junctions + wire); the column "
                   "signal reaches the ADC scaled by the sample gain, so the ADC reference range is set to match."}
    (OUT / (f"shmux_{NAME}.json" if NAME else "shmux.json")).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
