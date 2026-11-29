"""Block 2 — one crossbar column: 128 1T1R cells on a bitline + clamp + charge integrator (SKY130, ngspice). SIMULATED.

One read cycle: precharge (integration node to VDD, bitline regulated to V_read) -> integrate (the OU's wordlines
pulse with the input bits for T_INT) -> hold. The held drop dV = sum(I_cell) * T_INT / C_int is what the ADC reads.
C_int is sized so that a full-scale OU (k cells at the top level, all inputs 1) gives DV_FS.

Measures, for OU height k in {8, 16, 32}, OU at the near and the far end of the bitline, two bitline widths:
  * linearity: dV vs the ideal sum of isolated cell currents (Block 1), raw and after a per-column gain/offset
    calibration, in units of 1 LSB (= one level step of one cell)
  * IR-drop error: far-end minus near-end dV for the same pattern, in LSB
  * energy per column read: integral(VDD * I_VDD dt) over one full cycle including the next precharge
  * settling: change of the held voltage after the wordlines turn off
Run:  python sim/sky130/tb_column.py [--quick]      Out: sim/sky130/out/column.json, column.png
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
import numpy as np

from blocks import VDD, bias_bleed, bias_gen, column_cells, sense
from spice import OUT, header, read_wrdata, run
from tb_cell import L_ACC, V_READ, W_ACC

ROWS = 128
CELL_H_UM = 3.41               # cell pitch along the bitline (layout height of the 1T1R cell)
T_PRE, T_INT, T_HOLD = 3e-9, 10e-9, 3e-9
T_EDGE = 0.4e-9                # wordline edge, from Block 3 (far-end 10-90 % rise 0.38 ns)
DV_FS = 0.8                    # full-scale swing of the integration node
DESIGN = "vwl_1.8"
SENSE = {"c_comp": 30e-15, "tail_m": 1, "w_clamp": 4.0, "bleed_m": 0}   # replaced by the --tune result
SENSE_FILE = OUT / "sense_design.json"
SENSE_KEYS = ("c_comp", "tail_m", "w_clamp", "bleed_m", "l_ota", "l_bleed", "bleed_bias", "bleed_src_m")
if SENSE_FILE.exists() and json.loads(SENSE_FILE.read_text())["chosen"]:
    SENSE = json.loads(SENSE_FILE.read_text())["chosen"]


def load_cell() -> dict:
    d = json.loads((OUT / "cell.json").read_text())["designs"][DESIGN]
    return {"tf": [t * 1e-9 for t in d["levels_tf_nm"]], "vwl": d["V_WL"],
            "i": [x * 1e-6 for x in d["by_temp"]["27C"]["read_current_uA"]]}


def simulate(job: dict) -> dict:
    cell, k, pos, blw, lv, x, tag = job["cell"], job["k"], job["pos"], job["blw"], job["levels"], job["inputs"], job["tag"]
    sp = job.get("sense", SENSE)
    t_int, t_edge = job.get("t_int", SENSE.get("t_int", T_INT)), job.get("t_edge", SENSE.get("t_edge", T_EDGE))
    i_fs = k * cell["i"][-1]
    c_int = i_fs * t_int / job.get("dv_fs", DV_FS)
    rows = range(0, k) if pos == "near" else range(ROWS - k, ROWS)
    tfs = [cell["tf"][l] for l in lv]
    t0, t1 = T_PRE, T_PRE + t_int
    t_end = t1 + t_edge + T_HOLD
    lines = [header(), f"Vdd vdd 0 {VDD}", f"Vref vref 0 {V_READ}", *bias_gen(),
             # precharge low (active) at start and again after the hold, to measure the restore energy
             f"Vpre preb 0 PWL(0 0 {t0 - 0.2e-9:.4e} 0 {t0:.4e} {VDD} {t_end:.4e} {VDD} {t_end + 0.2e-9:.4e} 0)"]
    wl = []
    for i in range(ROWS):
        if i in rows and x[i]:
            # trapezoid pulse; every active row has the same pulse, so the edge shape only changes the common gain
            lines.append(f"Vwl{i} wl{i} 0 PWL(0 0 {t0:.4e} 0 {t0 + t_edge:.4e} {cell['vwl']} "
                         f"{t1:.4e} {cell['vwl']} {t1 + t_edge:.4e} 0)")
            wl.append(f"wl{i}")
        else:
            wl.append("0")
    layer, width = bl_spec(blw)
    lines += column_cells("c", tfs, wl, CELL_H_UM, width, W_ACC, L_ACC, bl_layer=layer)
    if sp.get("bleed_bias") == "matched":
        lines += bias_bleed(sp.get("l_bleed", 0.5))
    lines += sense("c", c_int, **{k_: sp[k_] for k_ in SENSE_KEYS if k_ in sp})
    t_stop = t_end + T_PRE
    lines += [f".tran 10p {t_stop:.4e}", ".control", "set wr_singlescale", "set wr_vecnames", "run",
              f"wrdata out/col_{tag}.txt v(c_int) v(c_b0) i(Vdd) i(Vbref)", ".endc", ".end"]
    run(f"col_{tag}", "\n".join(lines), reuse=job.get("reuse", False))
    d = read_wrdata(OUT / f"col_{tag}.txt")
    t, vint = d["time"], d["v(c_int)"]
    at = lambda tt: float(np.interp(tt, t, vint))
    dv = at(t0 - 0.05e-9) - at(t_end - 0.05e-9)
    settle = at(t1 + t_edge + 0.5e-9) - at(t_end - 0.05e-9)
    win = (t >= t0) & (t <= t_stop)
    p = VDD * (-d["i(Vdd)"] - d["i(Vbref)"])  # the bias-reference current is drawn from VDD too
    energy = float(np.trapezoid(p[win], t[win]))
    ideal = sum(cell["i"][lv[i]] for i in rows if x[i]) * t_int / c_int
    vb = d["v(c_b0)"]
    integ = (t > t0 + 1e-9) & (t < t1)
    i_step = (cell["i"][-1] - cell["i"][0]) / 3
    return {**{k_: job[k_] for k_ in ("k", "pos", "blw", "kind")}, "dv": dv, "ideal": ideal, "settle": settle,
            "energy": energy, "c_int": c_int, "lsb": i_step * t_int / c_int, "cycle_ns": t_stop * 1e9 - T_PRE * 1e9,
            "vbl_min": float(vb[integ].min()), "vbl_max": float(vb[integ].max()), "n_on": int(sum(x[i] for i in rows))}


def bl_spec(blw) -> tuple[str, float]:
    """Bitline option: a width in um (met2, the layer the ReRAM top electrode lands on) or 'layer:width'."""
    if isinstance(blw, str) and ":" in blw:
        layer, w = blw.split(":")
        return layer, float(w)
    return "met2", float(blw)


def jobs(cell: dict, quick: bool, ks=(8, 16, 32), bls=(0.14, 0.42)) -> list[dict]:
    rng = np.random.default_rng(0)
    out = []
    ks = (8,) if quick else ks
    for k in ks:
        for pos in (("near", "far") if not quick else ("far",)):
            for blw in (bls if not quick else (0.14,)):
                base = rng.integers(0, 4, ROWS)                     # weights of all rows (others stay off)
                steps = sorted(set(np.linspace(0, k, min(k, 8) + 1).astype(int)))
                for n in steps:                                     # ramp: n top-level cells on
                    lv = base.copy()
                    rows = range(0, k) if pos == "near" else range(ROWS - k, ROWS)
                    for i in rows:
                        lv[i] = 3
                    x = np.zeros(ROWS, int)
                    for i in list(rows)[:n]:
                        x[i] = 1
                    out.append({"cell": cell, "k": k, "pos": pos, "blw": blw, "levels": lv.tolist(),
                                "inputs": x.tolist(), "kind": "ramp"})
                for _ in range(2 if quick else 12):                 # random weights and input bits
                    lv = rng.integers(0, 4, ROWS)
                    x = rng.integers(0, 2, ROWS)
                    out.append({"cell": cell, "k": k, "pos": pos, "blw": blw, "levels": lv.tolist(),
                                "inputs": x.tolist(), "kind": "random"})
    for i, j in enumerate(out):
        j["tag"] = f"{j['k']}_{j['pos']}_{str(j['blw']).replace(':', '-')}_{i}"
    return out


TUNE_K, INL_TARGET = 8, 0.25   # design OU height (the k of all our mask statistics); INL budget in LSB


def tune(cell: dict, workers: int) -> None:
    """Choose the sense amplifier from its own linearity: OU of k = 8 rows at the NEAR end (no bitline IR drop),
    ramp n = 0..k top-level cells. IR drop is a separate metric, measured by the main sweep (near vs far end).

    A per-column gain/offset calibration is assumed (as for any ADC front end), so the criterion is the INL left
    after a linear fit: keep designs with INL < INL_TARGET LSB and gain within 20 % of 1 (keeps the swing in range);
    choose the lowest full-scale energy. Earlier sweeps showed that a compensation capacitor only slows the clamp,
    that without the bleed current the bitline collapses, and that edge time and T_int barely change linearity.
    Writes out/sense_design.json.
    """
    variants = [{"c_comp": 0.0, "tail_m": tm, "w_clamp": 4.0, "bleed_m": bm, "t_edge": te, "t_int": ti}
                for tm in (1, 2, 4) for bm in (1, 2) for te in (0.4e-9, 2e-9) for ti in (10e-9,)]
    base = []
    for pos in ("near",):
        rows = range(0, TUNE_K)
        for n in range(TUNE_K + 1):
            lv, x = [3] * ROWS, [0] * ROWS
            for i in list(rows)[:n]:
                x[i] = 1
            base.append({"cell": cell, "k": TUNE_K, "pos": pos, "blw": 0.14, "levels": lv, "inputs": x, "kind": "ramp"})
    sense_keys = ("c_comp", "tail_m", "w_clamp", "bleed_m")
    js = [{**b, "sense": {k: v[k] for k in sense_keys}, "t_edge": v["t_edge"], "t_int": v["t_int"],
           "tag": f"tune{vi}_{bi}", "variant": vi} for vi, v in enumerate(variants) for bi, b in enumerate(base)]
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(simulate, js))
    i_step = (cell["i"][-1] - cell["i"][0]) / 3
    table = []
    for vi, v in enumerate(variants):
        rs = [r for r, j in zip(res, js) if j["variant"] == vi]
        lsb = rs[0]["lsb"]
        dv, ideal = np.array([r["dv"] for r in rs]), np.array([r["ideal"] for r in rs])
        gain, off = np.polyfit(ideal, dv, 1)
        inl = float(np.abs(dv - (gain * ideal + off)).max() / lsb)
        e_fs = float(np.mean([r["energy"] for r in rs if r["n_on"] == TUNE_K]) * 1e12)
        ok = bool(inl < INL_TARGET and abs(gain - 1) < 0.2)
        table.append({**v, "cycle_ns": rs[0]["cycle_ns"], "gain": float(gain), "offset_lsb": float(off / lsb), "inl_max_lsb": inl,
                      "vbl_range": [min(r["vbl_min"] for r in rs), max(r["vbl_max"] for r in rs)],
                      "energy_full_scale_pJ": e_fs, "ok": ok})
    good = [r for r in table if r["ok"]]
    chosen = min(good, key=lambda r: r["energy_full_scale_pJ"]) if good else None
    keys = ("c_comp", "tail_m", "w_clamp", "bleed_m", "t_edge", "t_int")
    SENSE_FILE.write_text(json.dumps({"rule": f"k={TUNE_K}, ramp at the near end: INL after gain/offset "
                                              f"calibration < {INL_TARGET} LSB, |gain-1| < 0.2; lowest full-scale energy",
                                      "chosen": {k: chosen[k] for k in keys} if chosen else None,
                                      "variants": table}, indent=1))
    for r in sorted(table, key=lambda r: (not r["ok"], r["energy_full_scale_pJ"])):
        print(f"ok={r['ok']!s:5} tail={r['tail_m']} bleed={r['bleed_m']} edge={r['t_edge'] * 1e9:.1f}ns Tint={r['t_int'] * 1e9:.0f}ns"
              f"  gain={r['gain']:.3f} "
              f"off={r['offset_lsb']:+.2f} LSB  INL={r['inl_max_lsb']:.3f} LSB  VBL={[round(x, 3) for x in r['vbl_range']]}"
              f"  E_fs={r['energy_full_scale_pJ']:.3f} pJ")
    print("chosen:", chosen and {k: chosen[k] for k in keys})


def tune_k(cell: dict, workers: int, design: str, bl: str, variants: list | None = None,
           out_name: str = "sense_k.json") -> None:
    """Step 3: a clamp linear enough for OU heights above 8. Low-conductance cells on a met4 strap keep the bitline
    current and IR drop at the k = 8 level, so what is left is the sense amplifier's own nonlinearity (~1.2 %
    relative, i.e. 0.7 LSB at k = 16 and 1.2 LSB at k = 32). Sweep the knobs that set it: OTA length (DC gain),
    tail current, bleed length (channel-length modulation as the integration node swings) and the full-scale swing.
    Near-end ramps (no IR drop), n = 0..k top-level cells; INL after a gain/offset fit. Writes out/sense_k.json."""
    variants = variants or [{"c_comp": 0.0, "w_clamp": 4.0, "bleed_m": 1, "tail_m": tm, "l_ota": lo, "l_bleed": lb,
                             "dv_fs": dv} for lo in (0.5, 1.0, 2.0) for tm in (1, 2) for lb in (0.5, 2.0) for dv in (0.8, 0.5)]
    tagp = "tk" if out_name == "sense_k.json" else out_name.split(".")[0]
    js = []
    for k in (16, 32):
        for vi, v in enumerate(variants):
            for n in sorted(set(np.linspace(0, k, 9).astype(int))):
                x = [0] * ROWS
                for i in range(n):
                    x[i] = 1
                js.append({"cell": cell, "k": k, "pos": "near", "blw": bl, "levels": [3] * ROWS, "inputs": x,
                           "kind": "ramp", "dv_fs": v["dv_fs"], "sense": {kk: v[kk] for kk in SENSE_KEYS if kk in v},
                           "tag": f"{tagp}{k}_{vi}_{n}", "variant": vi})
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(simulate, js))
    table = []
    for k in (16, 32):
        for vi, v in enumerate(variants):
            rs = [r for r, j in zip(res, js) if j["variant"] == vi and j["k"] == k]
            dv, ideal = np.array([r["dv"] for r in rs]), np.array([r["ideal"] for r in rs])
            g, o = np.polyfit(ideal, dv, 1)
            lsb = rs[0]["lsb"]
            table.append({**v, "k": k, "gain": float(g), "inl_near_max_lsb": float(np.abs(dv - (g * ideal + o)).max() / lsb),
                          "inl_rel_pct": float(np.abs(dv - (g * ideal + o)).max() / dv.max() * 100),
                          "energy_full_scale_pJ": float(rs[-1]["energy"] * 1e12), "lsb_mV": lsb * 1e3,
                          "zero_input_drop_mV": float(rs[0]["dv"] * 1e3), "c_int_fF": rs[0]["c_int"] * 1e15})
    for k in (16, 32):
        rows = sorted([t for t in table if t["k"] == k], key=lambda t: t["inl_near_max_lsb"])
        print(f"--- k = {k} (best 6 of {len(rows)})")
        for t in rows[:6]:
            print(f"  L_ota={t['l_ota']} tail={t['tail_m']} sink={t['bleed_m']}x src={t.get('bleed_src_m', t['bleed_m'])}x L={t['l_bleed']} "
                  f"{t.get('bleed_bias', 'shared')} swing={t['dv_fs']} V: zero-input drop {t['zero_input_drop_mV']:.1f} mV, "
                  f"INL {t['inl_near_max_lsb']:.2f} LSB ({t['inl_rel_pct']:.2f} %), gain {t['gain']:.3f}, "
                  f"E_fs {t['energy_full_scale_pJ']:.3f} pJ, LSB {t['lsb_mV']:.1f} mV")
    (OUT / out_name).write_text(json.dumps({"design": design, "bitline": bl, "variants": table}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--tune-k", action="store_true", help="step 3: clamp sweep for k = 16/32")
    ap.add_argument("--tune-bleed", action="store_true", help="v3: matched-bleed clamp sweep for k = 16/32")
    ap.add_argument("--tune-sink", action="store_true", help="v3b: NMOS-sink-only bleed sweep for k = 16/32")
    ap.add_argument("--sense", default="", help="JSON dict overriding the sense amplifier (e.g. the --tune-k winner)")
    ap.add_argument("--dv-fs", type=float, default=DV_FS, help="full-scale swing of the integration node, V")
    ap.add_argument("--name", default="", help="output stem suffix")
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--reuse", action="store_true", help="re-measure from saved waveforms whose netlist is unchanged")
    ap.add_argument("--design", default="vwl_1.8", help="cell design key in out/cell.json")
    ap.add_argument("--ks", default="8,16,32", help="OU heights")
    ap.add_argument("--bls", default="0.14,0.42", help="bitlines: met2 width in um, or layer:width (e.g. met4:1.0)")
    a = ap.parse_args()
    global DESIGN
    DESIGN = a.design
    cell = load_cell()
    if a.tune:
        tune(cell, a.workers)
        return
    if a.tune_k:
        tune_k(cell, a.workers, DESIGN, a.bls.split(",")[0])
        return
    if a.tune_bleed:
        # v3: the v2 clamp's L_bleed = 2 um devices sat on L = 0.5 um bias diodes (0.54 uA source vs 5.29 uA sink).
        # Re-tune with a MATCHED bleed of 1-3 units, which keeps a standing clamp current without discharging C_int.
        vs = [{"c_comp": 0.0, "w_clamp": 4.0, "bleed_m": bm, "tail_m": tm, "l_ota": 0.5, "l_bleed": lb,
               "bleed_bias": "matched", "dv_fs": dv}
              for bm in (1, 2, 3) for tm in (1, 2) for lb in (0.5, 2.0) for dv in (0.5, 0.6)]
        vs.append({"c_comp": 0.0, "w_clamp": 4.0, "bleed_m": 1, "tail_m": 2, "l_ota": 0.5, "l_bleed": 2.0, "dv_fs": 0.5})
        tune_k(cell, a.workers, DESIGN, a.bls.split(",")[0], vs, "sense_bleed.json")
        return
    if a.tune_sink:
        # v3b: the matched sweep showed the PMOS source is the nonlinearity (no headroom while the node is near VDD).
        # Deliberate design: an NMOS sink of 1-3 units (2-6 uA) and no (or a small) PMOS source.
        vs = [{"c_comp": 0.0, "w_clamp": 4.0, "bleed_m": bm, "bleed_src_m": src, "tail_m": tm, "l_ota": 0.5,
               "l_bleed": 0.5, "bleed_bias": "matched", "dv_fs": 0.5}
              for bm in (1, 2, 3) for src in (0, 0.25) for tm in (1, 2)]
        vs.append({"c_comp": 0.0, "w_clamp": 4.0, "bleed_m": 1, "tail_m": 2, "l_ota": 0.5, "l_bleed": 2.0, "dv_fs": 0.5})
        tune_k(cell, a.workers, DESIGN, a.bls.split(",")[0], vs, "sense_sink.json")
        return
    js = jobs(cell, a.quick, tuple(int(k) for k in a.ks.split(",")),
              tuple(b if ":" in b else float(b) for b in a.bls.split(",")))
    sense_override = json.loads(a.sense) if a.sense else None
    for j in js:
        j["dv_fs"] = a.dv_fs
        if sense_override:
            j["sense"] = sense_override
        j["tag"] += f"_{a.name}" if a.name else ""
        j["reuse"] = a.reuse
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(simulate, js))
    summary = {"evidence": "SIMULATED (ngspice 41, SKY130 tt 27 C, fallback node 130 nm)", "design": DESIGN,
               "sense": SENSE, "dv_full_scale_V": DV_FS, "inl_budget_lsb": 0.5, "configs": {}}

    def fit(rs):
        dv, ideal = np.array([r["dv"] for r in rs]), np.array([r["ideal"] for r in rs])
        g, o = np.polyfit(ideal, dv, 1)
        return g, o, dv, ideal

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for k, blw in sorted({(r["k"], r["blw"]) for r in res}, key=str):
        col = [r for r in res if (r["k"], r["blw"]) == (k, blw)]
        lsb = col[0]["lsb"]
        g, o, dv, ideal = fit(col)                       # ONE calibration per column (covers every OU position)
        err_col = (dv - (g * ideal + o)) / lsb
        # every pulsed row adds a fixed charge whatever its weight (wordline coupling into the bitline); the number
        # of pulsed rows (popcount of the OU's input bits) is known digitally, and a differential pair cancels it
        # exactly (both arrays see the same pulsed rows). Fit it as a third calibration term:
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
            gp, op, dvp, idp = fit(rs)
            out[f"inl_{pos}_max_lsb"] = float(np.abs(dvp - (gp * idp + op)).max() / lsb)   # sense linearity at that position
            fs = [r for r in rs if r["kind"] == "ramp" and r["n_on"] == k]
            out[f"energy_full_scale_{pos}_pJ"] = float(fs[0]["energy"] * 1e12)
            out[f"energy_random_{pos}_pJ"] = float(np.mean([r["energy"] for r in rs if r["kind"] == "random"]) * 1e12)
            out[f"bitline_V_range_{pos}"] = [min(r["vbl_min"] for r in rs), max(r["vbl_max"] for r in rs)]
            ax.plot(np.array([r["ideal"] for r in rs]) / lsb, (np.array([r["dv"] for r in rs]) - (g * np.array([r["ideal"] for r in rs]) + o)) / lsb,
                    "o" if pos == "near" else "x", ms=3, label=f"k={k} BL {blw} um {pos}")
        # IR drop: same ramp (n top-level cells on) at the far end minus the near end
        ramp = {(r["pos"], r["n_on"]): r["dv"] for r in col if r["kind"] == "ramp"}
        ir = [(ramp[("far", n)] - ramp[("near", n)]) / lsb for (p, n) in ramp if p == "far" and ("near", n) in ramp]
        out["ir_drop_error_max_lsb"] = float(np.abs(ir).max())
        out["settle_after_wl_off_mV"] = float(max(abs(r["settle"]) for r in col) * 1e3)
        out["meets_budget"] = bool(out["error_after_column_cal_max_lsb"] < summary["inl_budget_lsb"])
        out["meets_budget_with_popcount"] = bool(out["error_after_column_cal_popcount_max_lsb"] < summary["inl_budget_lsb"])
        summary["configs"][f"k{k}_bl{blw}"] = out
    ok = [c for c in summary["configs"].values() if c["meets_budget"]]
    summary["max_ou_height_k_with_popcount"] = {
        f"bl{w}": max([int(key.split("_")[0][1:]) for key, c in summary["configs"].items()
                       if c["meets_budget_with_popcount"] and key.endswith(f"bl{w}")] or [0])
        for w in sorted({r["blw"] for r in res}, key=str)}
    summary["max_ou_height_k"] = {f"bl{w}": max([int(key.split("_")[0][1:]) for key, c in summary["configs"].items()
                                                 if c["meets_budget"] and key.endswith(f"bl{w}")] or [0])
                                  for w in sorted({r["blw"] for r in res}, key=str)}
    ax.axhline(0, color="0.5", lw=0.8)
    ax.set(xlabel="ideal signal (LSB)", ylabel="error after one per-column calibration (LSB)",
           title="Column read error (o near end, x far end)")
    ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    stem = ("column_quick" if a.quick else "column") + ("" if DESIGN == "vwl_1.8" else f"_{DESIGN}") + \
        (f"_{a.name}" if a.name else "")
    summary["sense"] = sense_override or SENSE
    summary["dv_full_scale_V"] = a.dv_fs
    fig.savefig(OUT / f"{stem}.png", dpi=150)
    (OUT / f"{stem}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
