"""Block 5 — SAR ADC with mask-aware resolution (SKY130 fallback, ngspice). SIMULATED.

Transistor-level: StrongARM comparator + NAND SR latch, binary-weighted capacitor DAC of unit MIM caps
(sky130_fd_pr__cap_mim_m3_1) with bottom-plate switching between VRP and ground, and SAR logic built from SkyWater
standard cells (dfrtp/dfstp flip-flops, mux2, or2). The held column voltage drives the comparator gate directly,
so the DAC never loads the column.

DAC: top plate reset to VDD; switching bit i's caps from VRP to ground lowers it by VRP * C_i / C_total, so the
search covers V_in in [VDD - VRP, VDD] with LSB = VRP / 2^N. Code = floor((VDD - V_in) / LSB).
Mask-aware resolution: an N-bit converter run at b < N bits starts its search at bit N-b (the upper bits are known
to be 0 because the mask bounds the sum), keeping the same LSB. b + 1 clock cycles per conversion.

Measures, per design (N = 3, 4, 5, 6 at full resolution, and the 5- and 6-bit designs at every b):
  code correctness at every code centre, energy per conversion split by supply (comparator, logic, DAC reference,
  DAC reset) over back-to-back conversions (so the reset from the previous code is included), conversion time.
Run:  python sim/sky130/tb_adc.py        Out: sim/sky130/out/adc.json, adc.png
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
import numpy as np

from blocks import mim
from spice import NFET, OUT, PFET, header, read_wrdata, run

VDD, VRP = 1.8, 0.8
C_UNIT = 9.5e-15              # 2 um x 2 um MIM unit cap (2.0 fF/um^2 * 4 um^2 + perimeter 0.19 fF/um * 8 um)
T_CLK = 10e-9                 # 5 ns gave wrong 5-bit codes (DAC settling); 10 ns: all codes correct
PMOS_X = 2                    # VRP pull-up PMOS width multiplier (keeps settling when the logic runs below 1.8 V)
C_HOLD = 349e-15              # held input = column integration cap at k = 8 (Block 2)  [inp = "hold"]
C_SH = 100e-15                # per-column hold cap of Block 4                          [inp = "shmux"]
C_ADC_PAR = 13e-15            # ADC node parasitics besides the comparator gate (Block 4 models the node as 15 fF)
CONV_PER_SIM = 9
SC = "sky130_fd_sc_hd__"


def cell(name: str, typ: str, *pins: str) -> str:
    """Standard cell instance on the logic supply; pins in the cell's order with supplies inserted."""
    *ins, out = pins
    return f"X{name} {' '.join(ins)} 0 0 vlog vlog {out} {SC}{typ}"


def ff(name: str, typ: str, clk: str, d: str, rst: str, q: str) -> str:
    return f"X{name} {clk} {d} {rst} 0 0 vlog vlog {q} {SC}{typ}"


def preamp(i_bias: float, r_load: float, w_pa: float, l_pa: float) -> list[str]:
    """Static pre-amplifier ahead of the StrongARM: NMOS pair (dac, vin) with xhigh-poly resistor loads and a mirrored
    tail of i_bias (1:4 mirror; its reference current is drawn from the comparator supply, so it is counted too).
    Outputs pb (rises with dac) and pa (rises with vin). The latch's rail-to-rail kickback lands on pa/pb, whose
    swing reaches the inputs only through the pair's small Cgd, so the held input is shielded."""
    l_r = r_load / 2000.0 * 0.35                        # res_xhigh_po: 2 kOhm/sq, 0.35 um wide
    return [f"Ipa vcmp pbias {i_bias / 4:.4g}", f"Xpd pbias pbias 0 0 {NFET} W=1 L=1",   # 1:4 mirror
            f"Xpt ptail pbias 0 0 {NFET} W=4 L=1",
            f"Xp1 pa dac ptail 0 {NFET} W={w_pa:g} L={l_pa:g}", f"Xp2 pb vin ptail 0 {NFET} W={w_pa:g} L={l_pa:g}",
            f"Xra vcmp pa 0 sky130_fd_pr__res_xhigh_po_0p35 l={l_r:.3f}",
            f"Xrb vcmp pb 0 sky130_fd_pr__res_xhigh_po_0p35 l={l_r:.3f}"]


def comparator(w_in: float = 1.0, l_in: float = 0.15, w_tail: float = 2.0, pa: dict | None = None) -> list[str]:
    """StrongARM latch (inp = DAC, inn = V_in) + buffered NOR SR latch. comp = 1 when V_dac > V_in (keep the bit).

    The StrongARM outputs drive identical inverters, not the SR latch directly: the first version loaded them with the
    latch's NAND inputs, whose capacitance depends on the latch state, and that gave a 43-67 mV offset toward the
    previous decision (hysteresis), i.e. wrong codes.
    """
    pos, neg = ("pb", "pa") if pa else ("dac", "vin")
    return (preamp(**pa) if pa else []) + [f"Xct tail clkc 0 0 {NFET} W={w_tail:g} L=0.15",
            f"Xc1 x1 {pos} tail 0 {NFET} W={w_in:g} L={l_in:g}", f"Xc2 x2 {neg} tail 0 {NFET} W={w_in:g} L={l_in:g}",
            f"Xc3 outa outb x1 0 {NFET} W=1 L=0.15", f"Xc4 outb outa x2 0 {NFET} W=1 L=0.15",
            f"Xc5 outa outb vcmp vcmp {PFET} W=1 L=0.15", f"Xc6 outb outa vcmp vcmp {PFET} W=1 L=0.15",
            f"Xc7 outa clkc vcmp vcmp {PFET} W=0.5 L=0.15", f"Xc8 outb clkc vcmp vcmp {PFET} W=0.5 L=0.15",
            f"Xc9 x1 clkc vcmp vcmp {PFET} W=0.5 L=0.15", f"Xc10 x2 clkc vcmp vcmp {PFET} W=0.5 L=0.15",
            cell("ba", "inv_1", "outa", "sa"), cell("bb", "inv_1", "outb", "sb"),
            cell("sr1", "nor2_1", "sb", "compb", "comp"), cell("sr2", "nor2_1", "sa", "comp", "compb")]


def sar(n: int, b: int, pmos_x: float = None, c_unit: float = None, merge: bool = False) -> list[str]:
    """SAR logic (every flip-flop clocked every cycle) + DAC for an n-bit converter searching only bits start..n-1
    (start = n - b). Bit 0 is the MSB."""
    return sar_logic(n, b) + dac(n, b, pmos_x, c_unit, merge)


def sar_logic(n: int, b: int) -> list[str]:
    start = n - b
    lines = [f"Xts clki 0 rstb 0 0 vlog vlog ts {SC}dfstp_1"]   # start flag: set by reset, cleared at the first edge
    prev_t = "ts"
    for i in range(start, n + 1):                       # token chain: t_i is high while bit i is under trial
        lines.append(ff(f"t{i}", "dfrtp_1", "clki", prev_t, "rstb", f"t{i}"))
        prev_t = f"t{i}"
    for i in range(start, n):                           # bit i: set when its trial starts, then keep comparator result
        before = "ts" if i == start else f"t{i - 1}"
        lines += [cell(f"m{i}", "mux2_1", f"b{i}", "comp", f"t{i}", f"mx{i}"),
                  cell(f"o{i}", "or2_1", before, f"mx{i}", f"d{i}"),
                  ff(f"b{i}", "dfrtp_1", "clki", f"d{i}", "rstb", f"b{i}")]
    return lines


def dac(n: int, b: int, pmos_x: float = None, c_unit: float = None, merge: bool = False) -> list[str]:
    """Binary-weighted unit-cap DAC with bottom-plate switches; bits above the mask-aware range stay at VRP."""
    start = n - b
    pmos_x = PMOS_X if pmos_x is None else pmos_x
    cu = C_UNIT if c_unit is None else c_unit
    lines = []
    for i in range(n):                                  # DAC: weight 2^(n-1-i) unit caps per bit
        wt = 2 ** (n - 1 - i)
        if i >= start:
            # bottom-plate switch: NMOS to ground (b=1) and a transmission gate to VRP (b=0); widths scale with the
            # bit's capacitance so every bit settles with the same time constant. (A lone PMOS to VRP = 0.8 V has
            # only 0.8 V of drive and settled in ~2 ns: the first version gave wrong codes.)
            w = max(0.42, 0.42 * wt)
            lines += [cell(f"bi{i}", "inv_1", f"b{i}", f"bn{i}"),
                      f"Xbn{i} bot{i} b{i} 0 0 {NFET} W={w:.2f} L=0.15",
                      f"Xbu{i} bot{i} bn{i} vrp 0 {NFET} W={w:.2f} L=0.15",
                      f"Xbp{i} bot{i} b{i} vrp vrp {PFET} W={pmos_x * w:.2f} L=0.15"]
        else:
            lines.append(f"Vbt{i} bot{i} vrp 0")        # bit above the mask-aware range: bottom stays at VRP
        if merge:   # one capacitor per bit with the bit's exact total capacitance (same ratios, 7 models not 65)
            lines.append(mim(f"cd{i}", "dac", f"bot{i}", wt * cu))
        else:
            lines += [mim(f"cd{i}_{u}", "dac", f"bot{i}", cu) for u in range(wt)]
    lines += [mim("cdum", "dac", "vrp", cu),        # dummy unit: total = 2^n units
              f"Xrs dac rstb vtop vtop {PFET} W=2 L=0.15"]
    return lines


def sar_gated(n: int, b: int, pmos_x: float = None) -> list[str]:
    """Clock-gated SAR logic: identical DAC, but bit position i's token and bit flip-flops get a gated clock
    (SkyWater latch-based clock gate dlclkp_1) enabled only by (previous token OR own token), i.e. only in the two
    cycles where they change. The bit's next state then simplifies to D = t_(i-1) OR comp (no mux)."""
    start = n - b
    lines = [f"Xgs clki ts 0 0 vlog vlog gcks {SC}dlclkp_1",            # start flag clocked only while set
             f"Xts gcks 0 rstb 0 0 vlog vlog ts {SC}dfstp_1"]
    for i in range(start, n + 1):
        prev = "ts" if i == start else f"t{i - 1}"
        lines += [cell(f"e{i}", "or2_1", prev, f"t{i}", f"en{i}"),
                  f"Xg{i} clki en{i} 0 0 vlog vlog gck{i} {SC}dlclkp_1",
                  ff(f"t{i}", "dfrtp_1", f"gck{i}", prev, "rstb", f"t{i}")]
        if i < n:
            lines += [cell(f"o{i}", "or2_1", prev, "comp", f"d{i}"),
                      ff(f"b{i}", "dfrtp_1", f"gck{i}", f"d{i}", "rstb", f"b{i}")]
    return lines + dac(n, b, pmos_x)


def simulate(job: dict) -> dict:
    n, b, vins, tag = job["n"], job["b"], job["vins"], job["tag"]
    tclk = job.get("t_clk", T_CLK)
    vrp, vtop = job.get("vrp", VRP), job.get("vtop", VDD)
    cyc = b + 2                                         # 1 reset cycle + b trials + 1 final capture edge
    t_conv = cyc * tclk
    lines = [header(stdcells=True), f"Vlog vlog 0 {job.get('vlog', VDD)}", f"Vcmp vcmp 0 {VDD}", f"Vrp vrp 0 {vrp}", f"Vtop vtop 0 {vtop}",
             # clock: rising edges at tclk, 2 tclk, ... ; reset low for the first 0.75 cycle of each conversion
             f"Vclk clk 0 PULSE(0 {VDD} {tclk:.4e} 50p 50p {tclk / 2:.4e} {tclk:.4e})",
             cell("ck", "buf_2", "clk", "clki"), cell("ckn", "inv_1", "clki", "clkc")]
    rst, vin = [], []
    for m, v in enumerate(vins):
        t0 = m * t_conv
        rst += [f"{t0 + 0.05e-9:.7e} 0", f"{t0 + 0.75 * tclk:.7e} 0", f"{t0 + 0.75 * tclk + 0.05e-9:.7e} {VDD}",
                f"{t0 + t_conv - 0.1e-9:.7e} {VDD}"]
        vin += [f"{t0 + 0.05e-9:.7e} {v}", f"{t0 + t_conv - 0.05e-9:.7e} {v}"]
    # the input is a held capacitor, refreshed during reset by a sampling switch on its own ideal controls (its
    # energy belongs to the S&H block, not the ADC).
    #   inp = "hold":  the comparator gate sits directly on C_HOLD (first version: the k = 8 integration cap)
    #   inp = "shmux": the tile's real input network (Block 4): the per-column hold cap C_SH behind the ON 8:1-mux
    #                  transmission gate, and the ADC node itself = comparator gate + C_ADC_PAR (mux junctions, wire).
    #                  Kickback from the comparator lands on this small node, so this is the honest test.
    lines += [f"Vrst rstb 0 PWL({' '.join(rst)})", f"Vsrc vsrc 0 PWL({' '.join(vin)})",
              f"Vrstn rst 0 PWL({' '.join(p.split()[0] + ' ' + str(round(VDD - float(p.split()[1]), 3)) for p in rst)})",
              f"Vsw vsw 0 {VDD}"]
    if job.get("inp", "hold") == "shmux":
        lines += [f"Xsw vsrc rst vsh 0 {NFET} W=1 L=0.15", f"Xswp vsh rstb vsrc vsw {PFET} W=2 L=0.15",
                  mim("chsh", "vsh", "0", job.get("c_sh", C_SH)),
                  f"Xmxn vsh vsw vin 0 {NFET} W=0.84 L=0.15", f"Xmxp vsh 0 vin vsw {PFET} W=1.68 L=0.15",
                  f"Cadc vin 0 {C_ADC_PAR:.4g}"]
    else:
        lines += [f"Xsw vsrc rst vin 0 {NFET} W=1 L=0.15", f"Xswp vin rstb vsrc vsw {PFET} W=2 L=0.15",
                  mim("chold", "vin", "0", job.get("c_hold", C_HOLD))]
    lines += comparator(**job.get("cmp", {})) + (sar_gated(n, b, job.get("pmos_x")) if job.get("logic") == "gated"
                                               else sar(n, b, job.get("pmos_x"), job.get("c_unit"), job.get("merge_dac", False)))
    t_stop = len(vins) * t_conv
    bits = " ".join(f"v(b{i})" for i in range(n - b, n))
    probes = " v(vin) v(dac)" if job.get("probe") else ""
    # keep only the vectors written below: unsaved, every DAC/logic node at every 20 ps step held ~4 GB per 7-bit
    # sweep run and 8 parallel runs exhausted the 30 GB machine (OOM, 2026-11-27); results are unchanged
    lines += [f".save {bits} i(Vlog) i(Vcmp) i(Vrp) i(Vtop){probes}",
              f".tran 20p {t_stop:.4e}", ".control", "set wr_singlescale", "set wr_vecnames", "run",
              f"wrdata out/adc_{tag}.txt {bits} i(Vlog) i(Vcmp) i(Vrp) i(Vtop){probes}", ".endc", ".end"]
    run(f"adc_{tag}", "\n".join(lines))
    d = read_wrdata(OUT / f"adc_{tag}.txt")
    t = d["time"]
    lsb = vrp / 2 ** n
    out = []
    for m, v in enumerate(vins):
        t_read = (m + 1) * t_conv - 0.3e-9              # just before the next reset
        code = sum(int(np.interp(t_read, t, d[f"v(b{i})"]) > VDD / 2) << (n - 1 - i) for i in range(n - b, n))
        ideal = int(min(max(np.floor((vtop - v) / lsb), 0), 2 ** b - 1))
        w = (t >= m * t_conv) & (t < (m + 1) * t_conv)
        e = {s: float(np.trapezoid(vs * -d[f"i({s})"][w], t[w])) for s, vs in
             (("Vlog", job.get("vlog", VDD)), ("Vcmp", VDD), ("Vrp", vrp), ("Vtop", vtop))}
        rec = {"vin": v, "code": code, "ideal": ideal, "energy": e}
        if job.get("probe"):
            # how far the held input and the DAC top plate are pushed by the comparator (kickback) during the search:
            # at each decision instant (falling clkc = rising clki edge + half a period) vs the value set at reset end
            t_set = m * t_conv + 0.75 * tclk + 1e-9
            v0 = float(np.interp(t_set, t, d["v(vin)"]))
            dec = [m * t_conv + (c + 1) * tclk + 0.45 * tclk for c in range(1, b + 1)]
            rec["vin_shift_mV"] = [round((float(np.interp(tt, t, d["v(vin)"])) - v0) * 1e3, 3) for tt in dec]
            rec["vin_end_mV"] = round((float(np.interp(t_read, t, d["v(vin)"])) - v0) * 1e3, 3)
        out.append(rec)
    return {"n": n, "b": b, "logic": job.get("logic", "plain"), "conv": out[1:], "t_conv_ns": t_conv * 1e9}


ALL_DESIGNS = [(n, n) for n in (3, 4, 5, 6)] + [(5, b) for b in (1, 2, 3, 4)] + [(6, b) for b in (1, 2, 3, 4, 5)]


def jobs(designs=ALL_DESIGNS, logic: str = "plain", vrp: float = VRP, vtop: float = VDD) -> list[dict]:
    rng = np.random.default_rng(1)
    js = []
    for n, b in designs:
        lsb = vrp / 2 ** n
        centres = [vtop - (c + 0.5) * lsb for c in range(2 ** b)]
        rng.shuffle(centres)                            # random code sequence: realistic reset/switching history
        for s in range(0, len(centres), CONV_PER_SIM - 1):
            chunk = centres[s:s + CONV_PER_SIM - 1]
            js.append({"n": n, "b": b, "vins": [centres[(s + 7) % len(centres)]] + chunk, "logic": logic,
                       "vrp": vrp, "vtop": vtop,
                       "tag": f"{n}_{b}_{s}" + ("" if logic == "plain" else f"_{logic}")})
    return js


def sweep_jobs(n: int, b: int, vrp: float, vtop: float, per_lsb: int, seed: int = 3, per_sim: int = CONV_PER_SIM) -> list[dict]:
    """Transfer-curve test: per_lsb inputs per LSB across the whole b-bit range, converted in a RANDOM order (so every
    conversion starts from a random previous code, as in the tile), CONV_PER_SIM - 1 per simulation plus a warm-up."""
    lsb = vrp / 2 ** n
    vins = [vtop - (i + 0.5) * lsb / per_lsb for i in range(2 ** b * per_lsb)]
    order = np.random.default_rng(seed).permutation(len(vins))
    js = []
    for s in range(0, len(order), per_sim - 1):
        chunk = [vins[i] for i in order[s:s + per_sim - 1]]
        js.append({"n": n, "b": b, "vins": [vins[order[(s + 7) % len(order)]]] + chunk, "vrp": vrp, "vtop": vtop,
                   "tag": f"{n}_{b}_sw{s}"})
    return js


def transfer(conv: list[dict], n: int, b: int, vrp: float, vtop: float, per_lsb: int) -> dict:
    """Static linearity from a transfer-curve sweep. Transition k (code k-1 -> k) is located by counting the inputs
    that converted below k (histogram method, robust to a non-monotonic sparkle); a straight line through the
    transitions is the per-column gain/offset calibration the tile applies anyway, so INL/DNL are what is left."""
    lsb = vrp / 2 ** n
    x = np.array([(vtop - c["vin"]) / lsb for c in conv])         # ideal analog position, LSB
    code = np.array([c["code"] for c in conv])
    o = np.argsort(x)
    x, code = x[o], code[o]
    step = 1.0 / per_lsb
    inversions = int(np.sum(np.diff(code) < 0))
    ks = np.arange(1, 2 ** b)
    t = np.array([x[0] - step / 2 + step * np.sum(code < k) for k in ks])   # transition positions
    inside = (t > x[0]) & (t < x[-1])                              # transitions that fall inside the swept range
    g, off = np.polyfit(ks[inside], t[inside], 1)
    inl = (t - (g * ks + off)) / g
    dnl = np.diff(t) / g - 1
    present = set(code.tolist())
    return {"points_per_lsb": per_lsb, "conversions": len(conv), "gain": float(1 / g), "offset_lsb": float(-off / g),
            "transitions_inside": [bool(v) for v in inside],
            "inl_max_lsb": float(np.abs(inl[inside]).max()), "dnl_max_lsb": float(np.abs(dnl[inside[1:] & inside[:-1]]).max()),
            "missing_codes": [int(k) for k in range(int(code.min()), int(code.max()) + 1) if k not in present],
            "non_monotonic_steps": inversions, "resolution_lsb": step,
            "inl_lsb": [round(float(v), 3) for v in inl], "dnl_lsb": [round(float(v), 3) for v in dnl]}


def characterize(a) -> None:
    """One converter at a chosen operating point (e.g. the k = 32 column): code-centre test (--sweep 0) or a
    transfer-curve sweep (--sweep P points per LSB). Writes out/adc_<name>.json in the same format as adc.json."""
    n, b = map(int, a.designs.split(":"))
    cmp_ = json.loads(a.cmp) if a.cmp else {}
    # each ngspice run spends ~1 min loading the SKY130 library and throughput saturates at ~8 parallel runs
    # (measured), so a sweep packs its conversions into about `workers` long runs
    per_sim = max(CONV_PER_SIM, -(-2 ** b * a.sweep // a.workers) + 1) if a.sweep else CONV_PER_SIM
    js = sweep_jobs(n, b, a.vrp, a.vtop, a.sweep, per_sim=per_sim) if a.sweep else jobs([(n, b)], vrp=a.vrp, vtop=a.vtop)
    for j in js:
        j.update(vlog=a.vlog, t_clk=a.tclk * 1e-9, pmos_x=a.pmos_x, inp=a.inp, c_sh=a.c_sh * 1e-15,
                 c_unit=a.c_unit * 1e-15, cmp=cmp_, probe=True, merge_dac=a.merge_dac, c_hold=a.c_hold * 1e-15)
        j["tag"] += f"_{a.name}"
    with ProcessPoolExecutor(min(a.workers, len(js))) as ex:
        res = list(ex.map(simulate, js))
    conv = [c for r in res for c in r["conv"]]
    e = {s: float(np.mean([c["energy"][s] for c in conv]) * 1e12) for s in ("Vlog", "Vcmp", "Vrp", "Vtop")}
    d = {"N_dac": n, "bits_converted": b, "conversions_checked": len(conv),
         "energy_pJ": sum(e.values()), "energy_by_supply_pJ": {"logic": e["Vlog"], "comparator": e["Vcmp"],
                                                              "dac_reference": e["Vrp"], "dac_reset": e["Vtop"]},
         "conversion_time_ns": (b + 2) * a.tclk, "dac_units": 2 ** n}
    if a.sweep:
        d["transfer"] = transfer(conv, n, b, a.vrp, a.vtop, a.sweep)
        tr = d["transfer"]                                    # transitions inside the sweep, off by > 0.5 LSB
        d["codes_wrong"] = int(sum(abs(v) > 0.5 for v, ok in zip(tr["inl_lsb"], tr["transitions_inside"]) if ok))
    else:
        errs = [c["code"] - c["ideal"] for c in conv]
        d["codes_wrong"] = int(sum(x != 0 for x in errs))
        d["max_code_error"] = int(max(abs(x) for x in errs))
    if True:
        sh = np.array([c["vin_shift_mV"] for c in conv])
        d["input_kick_mV"] = {"mean": float(sh.mean()), "min": float(sh.min()), "max": float(sh.max())}
    summary = {"evidence": "SIMULATED (ngspice 41, SKY130 tt 27 C, fallback node 130 nm; no device noise, no mismatch)",
               "VDD": VDD, "VRP": a.vrp, "V_top": a.vtop, "LSB_mV": a.vrp / 2 ** n * 1e3, "C_unit_fF": a.c_unit,
               "T_clk_ns": a.tclk, "V_logic": a.vlog, "pmos_x": a.pmos_x, "input": a.inp, "C_sh_fF": a.c_sh,
               "C_hold_fF": a.c_hold,
               "comparator": cmp_, "designs": {f"N{n}_b{b}": d}}
    (OUT / f"adc_{a.name}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in d.items() if k != "transfer"}, indent=1))
    if a.sweep:
        print(json.dumps({k: v for k, v in d["transfer"].items() if k not in ("inl_lsb", "dnl_lsb")}, indent=1))


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--logic", choices=("plain", "gated"), default="plain")
    ap.add_argument("--vlog", type=float, default=VDD, help="SAR logic supply (comparator stays at VDD)")
    ap.add_argument("--tclk", type=float, default=T_CLK * 1e9, help="clock period, ns")
    ap.add_argument("--pmos-x", type=float, default=PMOS_X)
    ap.add_argument("--name", default="", help="output stem suffix")
    # single-converter characterization (e.g. the k = 32 operating point); any of these selects characterize()
    ap.add_argument("--designs", default="", help="'N:b' -> characterize one converter instead of the full table")
    ap.add_argument("--vrp", type=float, default=VRP, help="DAC reference (LSB = VRP / 2^N)")
    ap.add_argument("--vtop", type=float, default=VDD, help="DAC top-plate reset level (top of the input range)")
    ap.add_argument("--inp", choices=("hold", "shmux"), default="hold", help="input network (see simulate())")
    ap.add_argument("--c-sh", type=float, default=C_SH * 1e15, help="hold cap for --inp shmux, fF")
    ap.add_argument("--c-hold", type=float, default=C_HOLD * 1e15,
                    help="hold cap for --inp hold, fF (one ADC per column: the S&H cap sits on the comparator)")
    ap.add_argument("--c-unit", type=float, default=C_UNIT * 1e15, help="DAC unit cap, fF")
    ap.add_argument("--cmp", default="", help="comparator JSON, e.g. '{\"pa\": {...preamp...}}'")
    ap.add_argument("--sweep", type=int, default=0, help="transfer-curve points per LSB (0 = code centres)")
    ap.add_argument("--workers", type=int, default=8, help="parallel ngspice runs (throughput saturates near 8)")
    ap.add_argument("--merge-dac", action="store_true", help="one MIM per bit (not faster; ratios slightly off)")
    a = ap.parse_args()
    if a.designs:
        characterize(a)
        return
    designs = ALL_DESIGNS if (a.logic == "plain" and not a.name) else [(3, 3), (4, 4)] + [(5, b) for b in (1, 2, 3, 4, 5)]
    js = jobs(designs, a.logic)
    for j in js:
        j.update(vlog=a.vlog, t_clk=a.tclk * 1e-9, pmos_x=a.pmos_x)
        j["tag"] += f"_{a.name}" if a.name else ""
    with ProcessPoolExecutor(48) as ex:
        res = list(ex.map(simulate, js))
    summary = {"evidence": "SIMULATED (ngspice 41, SKY130 tt 27 C, fallback node 130 nm)", "VDD": VDD, "VRP": VRP,
               "C_unit_fF": C_UNIT * 1e15, "T_clk_ns": a.tclk, "V_logic": a.vlog, "pmos_x": a.pmos_x, "designs": {}}
    for n, b in sorted({(r["n"], r["b"]) for r in res}):
        conv = [c for r in res if (r["n"], r["b"]) == (n, b) for c in r["conv"]]
        errs = [c["code"] - c["ideal"] for c in conv]
        e = {s: float(np.mean([c["energy"][s] for c in conv]) * 1e12) for s in ("Vlog", "Vcmp", "Vrp", "Vtop")}
        summary["designs"][f"N{n}_b{b}"] = {
            "N_dac": n, "bits_converted": b, "conversions_checked": len(conv),
            "codes_wrong": int(sum(e_ != 0 for e_ in errs)), "max_code_error": int(max(abs(x) for x in errs)),
            "energy_pJ": sum(e.values()), "energy_by_supply_pJ": {"logic": e["Vlog"], "comparator": e["Vcmp"],
                                                                 "dac_reference": e["Vrp"], "dac_reset": e["Vtop"]},
            "conversion_time_ns": (b + 2) * a.tclk, "dac_units": 2 ** n}
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for n in (5, 6):
        bs = sorted(d["bits_converted"] for d in summary["designs"].values() if d["N_dac"] == n)
        ax.plot(bs, [summary["designs"][f"N{n}_b{b}"]["energy_pJ"] for b in bs], "o-", label=f"{n}-bit ADC run at b bits")
    full = [(d["N_dac"], d["energy_pJ"]) for d in summary["designs"].values() if d["N_dac"] == d["bits_converted"]]
    ax.plot(*zip(*sorted(full)), "s--", label="separate N-bit ADC")
    ax.set(xlabel="bits converted", ylabel="energy per conversion (pJ)", title="SAR ADC energy vs resolution (SKY130)")
    ax.legend()
    fig.tight_layout()
    summary["logic"] = a.logic
    stem = "adc" + ("" if a.logic == "plain" else f"_{a.logic}") + (f"_{a.name}" if a.name else "")
    fig.savefig(OUT / f"{stem}.png", dpi=150)
    (OUT / f"{stem}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
