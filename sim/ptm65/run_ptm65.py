"""SkipStack circuits at 65 nm with the PTM predictive models (ngspice). SIMULATED, predictive 65 nm models.

The same measurements as the lab's Spectre kit (sim/spectre/tb65), run locally, with the validated SKY130 circuits
ported by one rule (ptm65.py: sizes x 65/150, VDD 1.1 V); the ReRAM cell, bitline wire, capacitors, currents,
timing and test patterns are the 130 nm ones, so the comparison isolates the transistor node.

  devices  Id-Vg of nmos / pmos (W 1 um, L 65 nm): Ion, Ioff, Vth; access-device leakage at the 0.2 V read bias
  cell     1T1R read current per level at V_read = 0.2 V, wordline at VDD; access width chosen so the access drop at
           the top level is no worse than the 130 nm cell's; leakage of an unselected row
  column   k = 32 OU on a 128-cell column (met4 1.0 um bitline, the 130 nm wire): near/far ramps and 12 random
           patterns per position from sim/sky130/tb_column.jobs (same generator and seed as the 130 nm run);
           the 130 nm analysis: one gain/offset calibration per column + popcount term, INL, energy per read
  sar      the 6-bit SAR of the 65 nm kit (sim/spectre/sar65.py, dialect ngspice65) at every weight-aware width
           b = 1..6, every code centre (and 4 points per LSB at b = 6); post65.py's own analysis
  results  out/results65_ptm.json in the lab kit's results65.json format (so sim/system/reprice65.py reads it)

Run:  python sim/ptm65/run_ptm65.py all         (or devices / cell / column / sar / results)
Out:  sim/ptm65/out/{devices,cell,column,sar}65_ptm.json, results65_ptm.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SIM = HERE.parent
sys.path[:0] = [str(HERE), str(SIM / "spectre"), str(SIM / "spectre" / "tb65"), str(SIM / "sky130")]

import post65                               # noqa: E402
import ptm65 as T                           # noqa: E402
import sar65                                # noqa: E402

OUT = T.OUT
EVID = ("SIMULATED: ngspice + PTM 65 nm bulk (Predictive Technology Model, BSIM4; a predictive model, not a foundry "
        "PDK: no corners, no mismatch statistics), 27 C; SkyWater ReRAM model; 130 nm circuits ported by one sizing "
        "rule (x 65/150, VDD 1.1 V)")
V_READ = 0.2
TF = [3.3e-9, 3.774391831720701e-9, 3.9393925359631923e-9, 4.041812611465593e-9]   # 130 nm low-G levels
CELL130 = SIM / "sky130" / "out" / "cell.json"
COL130 = SIM / "sky130" / "out" / "column_vwl_1.8_lowG_v2.json"
OP65 = dict(VDD=T.VDD, VLOG=T.VDD, VRP=0.2659, VTOP=T.VDD - 0.088, CU=9.5e-15, CHOLD=103e-15, TCLK=15e-9,
            TEVAL=1.5e-9)   # short comparator evaluate window at 65 nm (sar65.core short_eval; see sar())
WORKERS = 8


def op_currents(name: str, lines: list[str], sources: list[str]) -> dict:
    """DC operating point; returns the current (A, flowing out of the + terminal) of each named source."""
    net = [f"* {name}", T.header(), *lines, ".control", "op"] + [f"print i({s})" for s in sources] + [".endc", ".end"]
    log = T.run(name, "\n".join(net))["log"]
    out = {}
    for s in sources:
        m = re.search(rf"^i\({s.lower()}\)\s*=\s*([-+0-9.eE]+)", log, re.M | re.I)
        out[s] = -float(m.group(1))
    return out


# ---------------------------------------------------------------- devices
def devices() -> dict:
    net = [f"* devices", T.header(), f"Vdn dn 0 {T.VDD}", "Vgn gn 0 0", T.mos("n", "dn", "gn", "0", "0", "n", 1, T.LMIN),
           "Vsp sp 0 0", f"Vgp gp 0 0", f"Vdp dp 0 {-T.VDD}", T.mos("p", "dp", "gp", "sp", "sp", "p", 1, T.LMIN),
           ".control", "dc Vgn 0 1.1 0.005", "wrdata out/dev_n.txt -i(Vdn)", "dc Vgp 0 -1.1 -0.005",
           "wrdata out/dev_p.txt i(Vdp)", ".endc", ".end"]
    T.run("devices", "\n".join(net))
    res = {}
    icrit = 100e-9 * 1 / T.LMIN                     # constant-current Vth criterion: 100 nA x W/L
    for pol in ("n", "p"):
        a = np.loadtxt(OUT / f"dev_{pol}.txt")
        vg, i = np.abs(a[:, 0]), np.abs(a[:, 1])
        res[f"{pol}mos"] = {"W_um": 1, "L_um": T.LMIN, "Ion_uA_per_um": float(i[-1] * 1e6),
                            "Ioff_nA_per_um": float(i[0] * 1e9), "Vth_cc_V": float(np.interp(icrit, i, vg))}
    # access transistor at the read bias (Vds = 0.2 V): off-state leakage and on-current vs L
    lines = [f"Vd d 0 {V_READ}", "Vg0 g0 0 0", f"Vg1 g1 0 {T.VDD}"]
    srcs = []
    for j, l in enumerate((0.065, 0.13, 0.26)):
        for st, g in (("off", "g0"), ("on", "g1")):
            lines += [f"Vm{st}{j} d d{st}{j} 0", T.mos(f"{st}{j}", f"d{st}{j}", g, "0", "0", "n", 1, l)]
            srcs.append(f"Vm{st}{j}")
    c = op_currents("access_dev", lines, srcs)
    res["access_at_vds_0.2V"] = [{"L_um": l, "Ioff_nA_per_um": -c[f"Vmoff{j}"] * 1e9, "Ion_uA_per_um": -c[f"Vmon{j}"] * 1e6}
                                 for j, l in enumerate((0.065, 0.13, 0.26))]
    return res


# ---------------------------------------------------------------- cell
def cell() -> dict:
    ws = (0.12, 0.15, 0.2, 0.3, 0.4)
    lines = [f"Vbl bl 0 {V_READ}", f"Vwl wl 0 {T.VDD}", "Vwloff wloff 0 0"]
    srcs = []
    for lv, tf in enumerate(TF):
        lines += [f"Vr{lv} bl r{lv} 0", f"Xr{lv} r{lv} 0 reram_read tf={tf:.6e}"]
        srcs.append(f"Vr{lv}")
        for j, w in enumerate(ws):
            lines += [f"Va{lv}_{j} bl a{lv}_{j} 0", f"Xa{lv}_{j} a{lv}_{j} m{lv}_{j} reram_read tf={tf:.6e}",
                      T.mos(f"a{lv}_{j}", f"m{lv}_{j}", "wl", "0", "0", "n", w, T.L_ACC)]
            srcs.append(f"Va{lv}_{j}")
    for j, w in enumerate(ws):                       # unselected row: wordline off, top-level ReRAM
        lines += [f"Vu{j} bl u{j} 0", f"Xu{j} u{j} mu{j} reram_read tf={TF[3]:.6e}",
                  T.mos(f"u{j}", f"mu{j}", "wloff", "0", "0", "n", w, T.L_ACC)]
        srcs.append(f"Vu{j}")
    c = {k: -v for k, v in op_currents("cell", lines, srcs).items()}   # current into the cell from the bitline
    drop130 = json.loads(CELL130.read_text())["designs"]["vwl_1.8_lowG"]["by_temp"]["27C"]["access_drop_pct"][3]
    table = []
    for j, w in enumerate(ws):
        i = [c[f"Va{lv}_{j}"] for lv in range(4)]
        rr = [c[f"Vr{lv}"] for lv in range(4)]
        table.append({"W_acc_um": w, "read_current_uA": [x * 1e6 for x in i],
                      "access_drop_pct": [100 * (1 - a / b) for a, b in zip(i, rr)],
                      "leak_unselected_row_nA": c[f"Vu{j}"] * 1e9})
    ok = [t for t in table if t["access_drop_pct"][3] <= drop130 + 1e-9]
    chosen = min(ok, key=lambda t: t["W_acc_um"]) if ok else table[-1]
    return {"evidence": EVID, "V_read": V_READ, "V_WL": T.VDD, "L_acc_um": T.L_ACC, "levels_tf_nm": [x * 1e9 for x in TF],
            "reram_alone_uA": [c[f"Vr{lv}"] * 1e6 for lv in range(4)], "access_drop_130nm_top_pct": drop130,
            "rule": "smallest W whose top-level access drop <= the 130 nm cell's", "widths": table, "chosen": chosen}


# ---------------------------------------------------------------- column
def simulate_col(job: dict) -> dict:
    """tb_column.simulate() with the ported blocks (ptm65.py)."""
    from tb_column import CELL_H_UM, T_EDGE, T_HOLD, T_INT, T_PRE, ROWS, bl_spec
    from wires import wire_rc
    cell, k, pos, lv, x, tag = job["cell"], job["k"], job["pos"], job["levels"], job["inputs"], job["tag"]
    t_int, t_edge, dv_fs = T_INT, T_EDGE, job["dv_fs"]
    c_int = k * cell["i"][-1] * t_int / dv_fs
    rows = range(0, k) if pos == "near" else range(ROWS - k, ROWS)
    tfs = [cell["tf"][l] for l in lv]
    t0, t1 = T_PRE, T_PRE + t_int
    t_end = t1 + t_edge + T_HOLD
    vdd = T.VDD
    lines = [T.header(), f"Vdd vdd 0 {vdd}", f"Vref vref 0 {V_READ}", *T.bias_gen(),
             f"Vpre preb 0 PWL(0 0 {t0 - 0.2e-9:.4e} 0 {t0:.4e} {vdd} {t_end:.4e} {vdd} {t_end + 0.2e-9:.4e} 0)"]
    wl = []
    for i in range(ROWS):
        if i in rows and x[i]:
            lines.append(f"Vwl{i} wl{i} 0 PWL(0 0 {t0:.4e} 0 {t0 + t_edge:.4e} {cell['vwl']} "
                         f"{t1:.4e} {cell['vwl']} {t1 + t_edge:.4e} 0)")
            wl.append(f"wl{i}")
        else:
            wl.append("0")
    layer, width = bl_spec(job["blw"])
    r_seg, c_seg = wire_rc(layer, CELL_H_UM, width)
    lines += T.column_cells("c", tfs, wl, r_seg, c_seg, cell["w_acc"])
    lines += T.sense("c", c_int, **job.get("sense", {}))
    t_stop = t_end + T_PRE
    lines += [f".tran 10p {t_stop:.4e}", ".control", "set wr_singlescale", "set wr_vecnames", "run",
              f"wrdata out/col_{tag}.txt v(c_int) v(c_b0) i(Vdd) i(Vbref)", ".endc", ".end"]
    T.run(f"col_{tag}", "\n".join(lines))
    d = T.read_wrdata(OUT / f"col_{tag}.txt")
    t, vint = d["time"], d["v(c_int)"]
    at = lambda tt: float(np.interp(tt, t, vint))
    dv = at(t0 - 0.05e-9) - at(t_end - 0.05e-9)
    settle = at(t1 + t_edge + 0.5e-9) - at(t_end - 0.05e-9)
    win = (t >= t0) & (t <= t_stop)
    p = vdd * (-d["i(vdd)"] - d["i(vbref)"])
    energy = float(np.trapezoid(p[win], t[win]))
    ideal = sum(cell["i"][lv[i]] for i in rows if x[i]) * t_int / c_int
    vb = d["v(c_b0)"]
    integ = (t > t0 + 1e-9) & (t < t1)
    i_step = (cell["i"][-1] - cell["i"][0]) / 3
    return {**{k_: job[k_] for k_ in ("k", "pos", "blw", "kind")}, "dv": dv, "ideal": ideal, "settle": settle,
            "energy": energy, "c_int": c_int, "lsb": i_step * t_int / c_int, "cycle_ns": (t_stop - T_PRE) * 1e9,
            "vbl_min": float(vb[integ].min()), "vbl_max": float(vb[integ].max()), "n_on": int(sum(x[i] for i in rows))}


def analyze_col(col: list, k: int) -> dict:
    """The 130 nm analysis (tb_column.main): one calibration per column, popcount term, per-position INL, energy."""
    lsb = col[0]["lsb"]
    dv, ideal = np.array([r["dv"] for r in col]), np.array([r["ideal"] for r in col])
    g, o = np.polyfit(ideal, dv, 1)
    err_col = (dv - (g * ideal + o)) / lsb
    n_on = np.array([r["n_on"] for r in col], float)
    A_ = np.column_stack([ideal, n_on, np.ones_like(ideal)])
    (gp_, ap_, op_), *_ = np.linalg.lstsq(A_, dv, rcond=None)
    err_pc = (dv - A_ @ np.array([gp_, ap_, op_])) / lsb
    out = {"C_int_fF": col[0]["c_int"] * 1e15, "lsb_mV": lsb * 1e3, "cycle_ns": col[0]["cycle_ns"],
           "column_cal_gain": float(g), "column_cal_offset_lsb": float(o / lsb),
           "error_after_column_cal_max_lsb": float(np.abs(err_col).max()),
           "popcount_charge_lsb_per_row": float(ap_ / lsb),
           "error_after_column_cal_popcount_max_lsb": float(np.abs(err_pc).max()),
           "zero_input_drop_mV": float(op_ * 1e3)}
    for pos in ("near", "far"):
        rs = [r for r in col if r["pos"] == pos]
        dvp, idp = np.array([r["dv"] for r in rs]), np.array([r["ideal"] for r in rs])
        gp, op = np.polyfit(idp, dvp, 1)
        out[f"inl_{pos}_max_lsb"] = float(np.abs(dvp - (gp * idp + op)).max() / lsb)
        fs = [r for r in rs if r["kind"] == "ramp" and r["n_on"] == k]
        out[f"energy_full_scale_{pos}_pJ"] = float(fs[0]["energy"] * 1e12)
        out[f"energy_random_{pos}_pJ"] = float(np.mean([r["energy"] for r in rs if r["kind"] == "random"]) * 1e12)
        out[f"bitline_V_range_{pos}"] = [min(r["vbl_min"] for r in rs), max(r["vbl_max"] for r in rs)]
    ramp = {(r["pos"], r["n_on"]): r["dv"] for r in col if r["kind"] == "ramp"}
    ir = [(ramp[("far", n)] - ramp[("near", n)]) / lsb for (p, n) in ramp if p == "far" and ("near", n) in ramp]
    out["ir_drop_error_max_lsb"] = float(np.abs(ir).max())
    out["settle_after_wl_off_mV"] = float(max(abs(r["settle"]) for r in col) * 1e3)
    out["meets_budget_with_popcount"] = bool(out["error_after_column_cal_popcount_max_lsb"] < 0.5)
    return out


def column(cellres: dict, sense: dict | None = None, tag: str = "") -> dict:
    from tb_column import jobs
    ch = cellres["chosen"]
    c = {"tf": TF, "vwl": T.VDD, "i": [x * 1e-6 for x in ch["read_current_uA"]], "w_acc": ch["W_acc_um"]}
    c130 = json.loads(COL130.read_text())
    js = jobs(c, False, (32,), ("met4:1.0",))
    for j in js:
        j["dv_fs"] = c130["dv_full_scale_V"]
        j["tag"] = f"{tag}{j['tag']}"
        if sense:
            j["sense"] = sense
    with ProcessPoolExecutor(WORKERS) as ex:
        res = list(ex.map(simulate_col, js))
    a = analyze_col(res, 32)
    ref = c130["configs"]["k32_blmet4:1.0"]
    return {"evidence": EVID, "k": 32, "bitline": "met4:1.0 (the 130 nm wire)", "dv_full_scale_V": c130["dv_full_scale_V"],
            "sense_130nm": c130["sense"], "sense_override": sense, "W_acc_um": ch["W_acc_um"], "L_acc_um": T.L_ACC,
            "result": a, "ref_130nm": {k_: ref[k_] for k_ in a if k_ in ref},
            "points": [{k_: r[k_] for k_ in ("pos", "kind", "n_on", "dv", "ideal", "energy")} for r in res]}


SENSE_KEYS = ("tail_m", "w_clamp", "bleed_m", "l_ota", "l_bleed", "c_comp", "bleed_src_m")
SENSE_FILE = OUT / "sense_tune65_ptm.json"


def tune(cellres: dict) -> dict:
    """Re-tune the ported clamp the way the 130 nm one was chosen (tb_column.tune_k): near-end ramps of the k = 32 OU
    (n = 0..32 top-level cells, no IR drop), INL after a gain/offset fit; keep INL < 0.25 LSB and |gain - 1| < 0.2,
    choose the lowest full-scale energy. Knobs (130 nm units, ported by the same rule): the bleed sink (the standing
    clamp current the 130 nm study found linearizes the clamp), with or without the PMOS source, tail, OTA length."""
    ch = cellres["chosen"]
    c = {"tf": TF, "vwl": T.VDD, "i": [x * 1e-6 for x in ch["read_current_uA"]], "w_acc": ch["W_acc_um"]}
    variants = [{"tail_m": tm, "w_clamp": 4.0, "bleed_m": bm, "bleed_src_m": src, "l_ota": lo, "l_bleed": lb}
                for bm in (1, 2, 3) for src in (0, None) for lb in (0.5, 2.0) for tm in (1, 2) for lo in (0.5, 1.0)]
    js = []
    for vi, v in enumerate(variants):
        for n in sorted(set(np.linspace(0, 32, 9).astype(int))):
            x = [1 if i < n else 0 for i in range(128)]
            js.append({"cell": c, "k": 32, "pos": "near", "blw": "met4:1.0", "levels": [3] * 128, "inputs": x,
                       "kind": "ramp", "dv_fs": 0.5, "sense": v, "tag": f"tune{vi}_{n}", "variant": vi})
    with ProcessPoolExecutor(WORKERS) as ex:
        res = list(ex.map(simulate_col, js))
    table = []
    for vi, v in enumerate(variants):
        rs = [r for r, j in zip(res, js) if j["variant"] == vi]
        dv, ideal = np.array([r["dv"] for r in rs]), np.array([r["ideal"] for r in rs])
        g, o = np.polyfit(ideal, dv, 1)
        lsb = rs[0]["lsb"]
        table.append({**v, "gain": float(g), "inl_near_max_lsb": float(np.abs(dv - (g * ideal + o)).max() / lsb),
                      "zero_input_drop_mV": float(rs[0]["dv"] * 1e3), "energy_full_scale_pJ": float(rs[-1]["energy"] * 1e12),
                      "energy_zero_input_pJ": float(rs[0]["energy"] * 1e12)})
    ok = [t for t in table if t["inl_near_max_lsb"] < 0.25 and abs(t["gain"] - 1) < 0.2]
    chosen = min(ok, key=lambda t: t["energy_full_scale_pJ"]) if ok else None
    return {"evidence": EVID, "criterion": "near-end k=32 ramp INL < 0.25 LSB after gain/offset fit, |gain-1| < 0.2; "
            "lowest full-scale energy (as tb_column.tune / tune_k at 130 nm)", "variants": table,
            "chosen": {k: chosen[k] for k in SENSE_KEYS if k in chosen} if chosen else None}


# ---------------------------------------------------------------- SAR
CHUNK = 16


def sar_job(arg):
    b, j, xs, op = arg
    name = f"sar_b{b}_{j}"
    net = sar65.ngspice_tb(b, xs, f"out/{name}.txt", T.header(), op, dialect="ngspice65")
    T.run(name, net, timeout=7200)
    d = T.read_wrdata(OUT / f"{name}.txt")
    t = d["time"].tolist()
    tconv = (b + 2) * op["TCLK"]
    volts = {"vcmp": op["VDD"], "vlog": op["VLOG"], "vrp": op["VRP"], "vtop": op.get("VTOP_DAC", op["VTOP"])}
    res = []
    for k, x in enumerate(xs):
        t0, t1 = (2 * k + 1) * tconv, (2 * k + 2) * tconv
        bits = {i: d[f"v(b{i})"].tolist() for i in range(sar65.N_BITS - b, sar65.N_BITS)}
        curs = {s: d[f"i({s}s)"].tolist() for s in sar65.SUPPLIES}
        code, e = post65.sar_conv(t, bits, curs, volts, op["VLOG"] / 2, t0, t1)
        res.append((x, code, e))
    return b, res


def sar(bits=range(1, sar65.N_BITS + 1), op: dict = OP65) -> dict:
    """65 nm ADC. Two design steps beyond the porting rule, both standard and both from this model's own simulation:
    (1) short evaluate window (TEVAL): with the comparator evaluating for the whole 7.5 ns low half of the clock,
        gate tunnelling through the input pair (PTM 1.85 nm oxide) discharged the 103 fF held input by ~1.6 mV per
        cycle (gone with the model's gate-current terms switched off: a diagnostic only), so codes were wrong and
        non-monotonic; the comparator decides in < 0.1 ns, so it now evaluates for 1.5 ns before each capture edge;
    (2) V_top trim, as at 130 nm: the comparator's constant kickback offset is removed by shifting V_top by the
        offset measured on the b = 6 transfer sweep (--vtop)."""
    jobs = []
    for b in bits:
        x0, dx, npt = sar65.sweep_points(b)
        xs = [x0 + dx * i for i in range(npt)]
        for j in range(0, len(xs), CHUNK):
            jobs.append((b, j // CHUNK, xs[j:j + CHUNK], op))
    per_b: dict = {}
    with ProcessPoolExecutor(WORKERS) as ex:
        for b, res in ex.map(sar_job, jobs):
            per_b.setdefault(b, []).extend(res)
    ref = json.loads((SIM / "spectre" / "out" / "sar65_sky130_check.json").read_text())["designs"]
    out = {"evidence": EVID, "operating_point": op, "designs": {}}
    for b in sorted(per_b):
        rows = sorted(per_b[b])
        s = post65.sar_summary(b, [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows],
                               (b + 2) * op["TCLK"])
        s["energy_130nm_same_circuit_pJ"] = ref[f"b{b}"]["energy_pJ"]
        s["energy_130nm_stdcell_pJ"] = ref[f"b{b}"]["stdcell_130nm_energy_pJ"]
        out["designs"][f"b{b}"] = s
    return out


# ---------------------------------------------------------------- leakage
def leakage(op: dict) -> dict:
    """Static (leakage) share of the as-simulated 65 nm energies: DC operating point of the b = 6 SAR netlist and of
    the shift-add netlist (port_blocks.py) with the clock stopped; power x the conversion / accumulate time. PTM 65 nm
    is a high-leakage model (Ioff 67 nA/um); the 130 nm SKY130 leakage is negligible in the same energies."""
    def dc(name, net, srcs):
        net = net[:net.index(".tran")] + ".control\nop\n" + "".join(f"print i({s})\n" for s in srcs) + ".endc\n.end\n"
        log = T.run(name, net)["log"]
        return {s.lower(): -float(re.search(rf"^i\({s.lower()}\)\s*=\s*([-+0-9.eE]+)", log, re.M | re.I).group(1))
                for s in srcs}
    c = dc("leak_sar", sar65.ngspice_tb(6, [10.5], "out/leak_sar.txt", T.header(), op, dialect="ngspice65"),
           ["VLOGS", "VCMPS"])
    p_sar = c["vlogs"] * op["VLOG"] + c["vcmps"] * op["VDD"]
    out = {"evidence": EVID, "sar_b6_static_uW": p_sar * 1e6,
           "sar_b6_static_pJ_per_conversion": p_sar * 8 * op["TCLK"] * 1e12}
    if (OUT / "shiftadd_1.1.cir").exists():
        s = dc("leak_sa", (OUT / "shiftadd_1.1.cir").read_text(), ["Vdd"])
        out["shiftadd_static_uW"] = s["vdd"] * T.VDD * 1e6
        out["shiftadd_static_pJ_per_accumulate"] = s["vdd"] * T.VDD * 10e-9 * 1e12
    return out


# ---------------------------------------------------------------- results
def results(dev: dict, cel: dict, col: dict, sr: dict) -> dict:
    r = col["result"]
    return {"evidence": EVID, "tag": "ptm65", "model": str(T.MODEL.name), "model_sha256": T.MODEL_SHA256,
            "devices": dev, "cell": {"W_acc_um": cel["chosen"]["W_acc_um"], "L_acc_um": T.L_ACC,
                                     **{k: v for k, v in cel["chosen"].items() if k != "W_acc_um"}},
            "tb3_column": r,
            "tb3r_column_random": {"energy_random_pJ": 0.5 * (r["energy_random_near_pJ"] + r["energy_random_far_pJ"]),
                                   "cycle_ns": r["cycle_ns"], "patterns": 24},
            "tb4_comparator": {"note": "no Monte Carlo: PTM has no mismatch statistics; the ADC transfer test (tb5 b6) "
                                       "includes the nominal comparator offset"},
            "tb5_sar": sr["designs"], "sar_operating_point": sr["operating_point"],
            **({"blocks": json.loads((OUT / "blocks65_ptm.json").read_text())["E65"]}
               if (OUT / "blocks65_ptm.json").exists() else {}),
            **({"leakage": load("leakage")} if (OUT / "leakage65_ptm.json").exists() else {})}


def load(name: str) -> dict:
    return json.loads((OUT / f"{name}65_ptm.json").read_text())


def save(name: str, obj: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}65_ptm.json").write_text(json.dumps(obj, indent=1))
    print("wrote", OUT / f"{name}65_ptm.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("devices", "cell", "tune", "column", "sar", "leakage", "results", "all"))
    ap.add_argument("--sense", default="", help="JSON dict overriding the ported sense amplifier (column)")
    ap.add_argument("--bits", default="1,2,3,4,5,6", help="sar: weight-aware widths to run")
    ap.add_argument("--trim-lsb", type=float, default=0.0, help="sar: DAC reset (V_top) trim in LSB; inputs stay "
                    "referenced to the untrimmed V_top")
    ap.add_argument("--name", default="sar", help="sar: output stem (out/<name>65_ptm.json)")
    a = ap.parse_args()
    T.check_model()
    w = a.what
    if w in ("devices", "all"):
        save("devices", devices())
        print(json.dumps(load("devices"), indent=1))
    if w in ("cell", "all"):
        save("cell", cell())
        c = load("cell")
        for t in c["widths"]:
            print(f"W_acc {t['W_acc_um']}: I = {[round(x, 4) for x in t['read_current_uA']]} uA, access drop "
                  f"{[round(x, 2) for x in t['access_drop_pct']]} %, unselected-row leak {t['leak_unselected_row_nA']:.3f} nA")
        print("chosen W_acc", c["chosen"]["W_acc_um"], "(130 nm top-level drop", round(c["access_drop_130nm_top_pct"], 2), "%)")
    if w == "tune":
        tr = tune(load("cell"))
        SENSE_FILE.write_text(json.dumps(tr, indent=1))
        for t in sorted(tr["variants"], key=lambda t: t["inl_near_max_lsb"])[:12]:
            print(f"tail {t['tail_m']} sink {t['bleed_m']} src {t['bleed_src_m']} L_bleed {t['l_bleed']} L_ota {t['l_ota']}: "
                  f"INL {t['inl_near_max_lsb']:.3f} LSB gain {t['gain']:.3f} zero-in {t['zero_input_drop_mV']:.1f} mV "
                  f"E_fs {t['energy_full_scale_pJ']:.3f} pJ E_0 {t['energy_zero_input_pJ']:.3f} pJ")
        print("chosen:", tr["chosen"])
    if w in ("column", "all"):
        sense = json.loads(a.sense) if a.sense else None
        if sense is None and SENSE_FILE.exists():
            sense = json.loads(SENSE_FILE.read_text())["chosen"]
        col = column(load("cell"), sense)
        save("column", col)
        print(json.dumps(col["result"], indent=1))
        print("130 nm:", json.dumps(col["ref_130nm"]))
    if w in ("sar", "all"):
        op = dict(OP65, VTOP_DAC=OP65["VTOP"] + a.trim_lsb * OP65["VRP"] / 2 ** sar65.N_BITS, TRIM_LSB=a.trim_lsb)
        s = sar([int(x) for x in a.bits.split(",")], op)
        save(a.name, s)
        for b, d in s["designs"].items():
            print(f"{b}: {d['energy_pJ']:.3f} pJ (130 nm same circuit {d['energy_130nm_same_circuit_pJ']:.3f}, std-cell "
                  f"{d['energy_130nm_stdcell_pJ']:.3f}) by supply {({k: round(v, 3) for k, v in d['energy_by_supply_pJ'].items()})} "
                  f"| offset {d['offset_codes']} wrong {d['codes_wrong_after_offset']}/{d['conversions_checked']} "
                  f"monotonic {d['monotonic']}" + (f" | transfer {d['transfer']}" if "transfer" in d else ""))
    if w in ("leakage", "all"):
        sop = load("sar")["operating_point"]
        save("leakage", leakage(sop))
        print(json.dumps(load("leakage"), indent=1))
    if w in ("results", "all"):
        r = results(load("devices"), load("cell"), load("column"), load("sar"))
        (OUT / "results65_ptm.json").write_text(json.dumps(r, indent=1))
        print("wrote", OUT / "results65_ptm.json")


if __name__ == "__main__":
    main()
