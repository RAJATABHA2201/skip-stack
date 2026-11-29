"""Block 7 — one 128 x 128 tile computing real OU passes (SKY130 fallback, ngspice). SIMULATED (+ the ADC through
its SIMULATED transfer curve).

What it checks: that the blocks, characterized one at a time, still work together on a full tile with real data:
wordline RC and driver delay across 128 columns, real programmed weights (2:4-pruned SmolLM2-135M, layer 15 q_proj,
from tile_workload.py), real input bit-planes, bitline IR drop, the clamp/integrator, the sample-and-hold, and a
per-column calibration (gain, offset, popcount) fitted on calibration passes and then applied to UNSEEN real passes.

Netlist (one OU pass, k = 32 active rows = row group G):
  * every active row whose input bit is 1: its own wordline driver (std-cell taper, Block 3) driving a 128-segment
    met1 wordline with all 128 access transistors on it (rows whose bit is 0 stay at 0 V);
  * 16 DETAILED columns (0, 8, ..., 120): all 128 cells on a met4-strapped bitline (Block 2), the v2 clamp/integrator,
    then the sample-and-hold (Block 4: C_sh reset to VDD, then a TG to the integration node) onto 100 fF + the 3 fF
    comparator gate of a per-column ADC;
  * the other 112 columns: their cells on the driven rows, to a bitline clamped at V_read (they load the wordlines
    exactly; their own read-out is the same circuit as the detailed columns);
  * the ADC: the measured 6-bit SAR transfer curve (Block 5, out/adc_k32.json: transitions incl. INL) on the held
    voltage, with its top reference trimmed so the zero-input level sits at code 2.5.
Read-out (analyze()): calibration passes are converted at four 1/4-LSB dither steps of the top reference to get a
sub-LSB position, and gain / popcount / offset are fitted per column; real passes are then decoded UNSEEN, for the ADC
as built and for a re-trimmed reference (V_RP at 1 code per unit + a shared per-pass popcount shift of the top
reference). At about 1 code per unit an integer sum is recovered exactly only while it sits near a code centre, so the
popcount offset (a fraction of a code per active row) must be removed in the reference, not after the conversion.
Out: out/tile.json, out/tile.png
Run:  python sim/sky130/tb_tile.py [--workers 9] [--quick] [--reuse] [--adc-trim k32_vrp2515_vt1712]
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
import numpy as np

import tb_column as TC
from blocks import VDD, bias_gen, column_cells, mim, sense
from spice import NFET, NFET_HV, OUT, PFET, header, read_wrdata, run
from tb_cell import L_ACC, V_READ, W_ACC
from tb_wldriver import CELL_W_UM
from wires import wire_rc

TC.DESIGN = "vwl_1.8_lowG"
K, GROUP, SLICE = 32, 0, "n1"                  # OU height, active row group, programmed slice (negative array, bits 3..2)
DET = list(range(0, 128, 8))                    # detailed columns
SENSE_V2 = {"c_comp": 0.0, "w_clamp": 4.0, "bleed_m": 1, "tail_m": 2, "l_ota": 0.5, "l_bleed": 2.0}
DV_FS, BL = 0.5, "met4:1.0"
C_SH, C_CMP = 100e-15, 3e-15                    # S&H cap; comparator input + local wire (Block 5 used 103 fF)
T_SAMPLE = 2e-9
SC = "sky130_fd_sc_hd__"


def netlist(levels: np.ndarray, x: np.ndarray, cell: dict, tag: str) -> tuple[str, dict]:
    t_int = TC.SENSE.get("t_int", TC.T_INT)
    c_int = K * cell["i"][-1] * t_int / DV_FS
    rows = list(range(GROUP * K, (GROUP + 1) * K))
    driven = [r for r in rows if x[r]]
    t0, t1 = TC.T_PRE, TC.T_PRE + t_int
    t_end = t1 + TC.T_EDGE + TC.T_HOLD
    ts0 = t_end + 0.25e-9                       # S&H: reset C_sh, then sample
    ts1 = t_end + 2.0e-9
    t_read = ts1 + T_SAMPLE + 0.3e-9
    L = [header(stdcells=True), f"Vdd vdd 0 {VDD}", f"Vddw vddw 0 {VDD}", f"Vref vref 0 {V_READ}",
         f"Vblc blc 0 {V_READ}", *bias_gen(),
         f"Vpre preb 0 PWL(0 0 {t0 - 0.2e-9:.7e} 0 {t0:.7e} {VDD})",
         # one input pulse for every driven row's driver (non-inverting 4-stage taper, Block 3)
         f"Vin win 0 PWL(0 0 {t0:.7e} 0 {t0 + 0.05e-9:.7e} {VDD} {t1:.7e} {VDD} {t1 + 0.05e-9:.7e} 0)",
         f"Vrb rstb 0 PWL(0 {VDD} {ts0:.7e} {VDD} {ts0 + 0.05e-9:.7e} 0 {ts1 - 0.1e-9:.7e} 0 {ts1 - 0.05e-9:.7e} {VDD})",
         f"Vs smp 0 PWL(0 0 {ts1:.7e} 0 {ts1 + 0.05e-9:.7e} {VDD} {ts1 + T_SAMPLE:.7e} {VDD} {ts1 + T_SAMPLE + 0.05e-9:.7e} 0)",
         f"Xsi smp 0 0 vdd vdd smpb {SC}inv_4"]
    r_w, c_w = wire_rc("met1", CELL_W_UM, width_um=0.14)
    wl_node = {}
    for r in driven:
        L += [f"Xd{r}a win 0 0 vddw vddw d{r}a {SC}inv_1", f"Xd{r}b d{r}a 0 0 vddw vddw d{r}b {SC}inv_2",
              f"Xd{r}c d{r}b 0 0 vddw vddw d{r}c {SC}inv_4", f"Xd{r}d d{r}c 0 0 vddw vddw w{r}_0 {SC}inv_16"]
        for j in range(128):
            L += [f"Rw{r}_{j} w{r}_{j} w{r}_{j + 1} {r_w:.4g}", f"Cw{r}_{j} w{r}_{j + 1} 0 {c_w:.4g}"]
            wl_node[(r, j)] = f"w{r}_{j + 1}"
        for j in range(128):                    # non-detailed columns: real cells, bitline clamped at V_read
            if j not in DET:
                L += [f"Xq{r}_{j} blc mq{r}_{j} reram_read tf={cell['tf'][levels[r, j]]:.6e}",
                      f"Xqa{r}_{j} mq{r}_{j} {wl_node[(r, j)]} 0 0 {NFET_HV} W={W_ACC} L={L_ACC}"]
    layer, width = TC.bl_spec(BL)
    for j in DET:
        c = f"c{j}"
        wl = [wl_node.get((r, j), "0") for r in range(128)]
        L += column_cells(c, [cell["tf"][lv] for lv in levels[:, j]], wl, TC.CELL_H_UM, width, W_ACC, L_ACC,
                          bl_layer=layer)
        L += sense(c, c_int, **SENSE_V2)
        L += [f"X{c}r {c}_sh rstb vdd vdd {PFET} W=0.84 L=0.15", mim(f"{c}cs", f"{c}_sh", "0", C_SH),
              f"C{c}g {c}_sh 0 {C_CMP:.3g}",
              f"X{c}sn {c}_int smp {c}_sh 0 {NFET} W=0.84 L=0.15", f"X{c}sp {c}_int smpb {c}_sh vdd {PFET} W=1.68 L=0.15"]
    vec = " ".join(f"v(c{j}_int) v(c{j}_sh)" for j in DET)
    # keep only the vectors the analysis reads: ngspice otherwise stores every node at every (sub-ps) step
    L += [f".save {vec} i(Vdd) i(Vddw) i(Vblc)",
          f".tran 10p {t_read:.7e}", ".control", "set wr_singlescale", "set wr_vecnames", "run",
          f"wrdata out/tile_{tag}.txt {vec} i(Vdd) i(Vddw) i(Vblc)", ".endc", ".end"]
    return "\n".join(L), {"t0": t0, "t_end": t_end, "t_read": t_read, "c_int": c_int, "driven": len(driven)}


def simulate(job: dict) -> dict:
    cell, levels, x, tag = job["cell"], np.array(job["levels"]), np.array(job["x"]), job["tag"]
    net, tm = netlist(levels, x, cell, tag)
    run(f"tile_{tag}", net, timeout=12 * 3600, reuse=job.get("reuse", False))
    d = read_wrdata(OUT / f"tile_{tag}.txt")
    t = d["time"]
    at = lambda v, tt: float(np.interp(tt, t, d[v]))
    rows = range(GROUP * K, (GROUP + 1) * K)
    w = (t >= tm["t0"] - 0.2e-9)
    e = {s: float(np.trapezoid(VDD * -d[f"i({s})"][w], t[w])) for s in ("Vdd", "Vddw")}
    return {"tag": tag, "kind": job["kind"], "n_on": int(sum(x[r] for r in rows)),
            "S": {j: int(sum(x[r] * levels[r, j] for r in rows)) for j in DET},
            "dv": {j: at(f"v(c{j}_int)", tm["t0"] - 0.05e-9) - at(f"v(c{j}_int)", tm["t_end"] - 0.05e-9) for j in DET},
            "v_sh": {j: at(f"v(c{j}_sh)", tm["t_read"] - 0.05e-9) for j in DET},
            "E_columns_pJ": e["Vdd"] * 1e12, "E_wordlines_pJ": e["Vddw"] * 1e12, "driven_rows": tm["driven"],
            "c_int_fF": tm["c_int"] * 1e15}


def adc_model(name: str = "k32") -> tuple[np.ndarray, float]:
    """Measured transition voltages of a k = 32 ADC characterization relative to its top reference (V_top - V_k), and
    its LSB."""
    a = json.loads((OUT / f"adc_{name}.json").read_text())
    tr = a["designs"]["N6_b6"]["transfer"]
    lsb = a["VRP"] / 64
    k = np.arange(1, 64)
    t_k = (k + np.array(tr["inl_lsb"]) - tr["offset_lsb"]) / tr["gain"]     # transition k in LSB below V_top
    return t_k * lsb, lsb


def convert(v: float, v_top: float, below: np.ndarray) -> int:
    """SAR code of a held voltage: the number of transitions at or above it (monotonic, measured)."""
    return int(np.sum(v <= v_top - below))


DITHER = np.array([-0.375, -0.125, 0.125, 0.375])     # calibration: top reference stepped in 1/4 LSB


def position(v: float, v_top: float, below: np.ndarray, lsb: float) -> float:
    """Sub-LSB position of a held voltage, as a calibration routine measures it: the same held sample converted once per
    dither step of the top reference (the comparator gate reads the S&H node non-destructively), codes averaged."""
    return float(np.mean([convert(v, v_top + d * lsb, below) for d in DITHER])) + 0.5


def analyze(res: list[dict], adc_built: str = "k32", adc_trim: str | None = None) -> dict:
    """Per-column calibration on the calibration passes, then decode the UNSEEN real passes, for two read-outs:
      built  : the ADC as characterized (adc_<adc_built>.json), static per-column top trim (zero input -> code 2.5),
               digital decode S = round((code + 0.5 - p n - o) / g);
      trimmed: the ADC reference V_RP re-trimmed so the mean column gain is 1 code per unit (transfer curve
               adc_<adc_trim>.json, scaled by the trim ratio, which must stay within 2 %), the static per-column offset
               moved into the top trim, and a shared per-pass top-reference shift p_mean * n (n = active rows, known
               before the conversion and the same for all columns), so every integer sum sits at a code centre."""
    cal = [i for i, r in enumerate(res) if r["kind"] == "cal"]
    test = [i for i, r in enumerate(res) if r["kind"] != "cal"]
    S = {j: np.array([r["S"][j] for r in res], float) for j in DET}
    n = np.array([r["n_on"] for r in res], float)
    out = {"calibration": "per column, on the calibration passes: each held sample converted at 4 top-reference dither "
                          "steps (1/4 LSB), codes averaged; least squares position = g S + p n + o", "readouts": {}}
    below, lsb = adc_model(adc_built)
    vt0 = {j: res[0]["v_sh"][j] + (below[1] + below[2]) / 2 for j in DET}  # static trim: zero input at code 2.5
    fit = {}
    X = {j: np.array([position(r["v_sh"][j], vt0[j], below, lsb) for r in res]) for j in DET}
    if len(cal) >= 4:
        for j in DET:
            A = np.column_stack([S[j], n, np.ones_like(n)])
            fit[j], *_ = np.linalg.lstsq(A[cal], X[j][cal], rcond=None)
    else:       # too few passes for 3 parameters per column (--quick): shared gain and popcount, per-column offset
        nd = len(DET)
        A = np.array([[S[j][i], n[i]] + [float(c == jj) for c in range(nd)] for jj, j in enumerate(DET) for i in cal])
        c, *_ = np.linalg.lstsq(A, np.concatenate([X[j][cal] for j in DET]), rcond=None)
        fit = {j: np.array([c[0], c[1], c[2 + jj]]) for jj, j in enumerate(DET)}
        out["calibration"] += " (quick: shared g, p across columns)"
    reads = {"built": None}
    if adc_trim:
        reads["trimmed"] = adc_trim
    for mode in reads:
        errs, cols, centre = [], {}, []
        if mode == "built":
            bl, ls = below, lsb
        else:
            g_mean = float(np.mean([fit[j][0] for j in DET]))
            ls = lsb * g_mean                                              # LSB that makes the mean gain 1 code/unit
            # the transfer curve is scaled from the nearest characterization, and the target LSB must lie inside the
            # range of characterized references (their INL and gain agree, so scaling within it is supported)
            chars = {nm: adc_model(nm) for nm in [adc_built, *adc_trim.split(",")]}
            lsbs = [v[1] for v in chars.values()]
            assert min(lsbs) * 0.995 <= ls <= max(lsbs) * 1.005, f"trim LSB {ls * 1e3:.3f} mV outside {lsbs}"
            near = min(chars, key=lambda nm: abs(chars[nm][1] - ls))
            bt, lt = chars[near]
            bl = bt * ls / lt
            p_mean = float(np.mean([fit[j][1] for j in DET])) * lsb        # V per active row (shared shift)
        for j in DET:
            g, p, o = fit[j]
            if mode == "built":
                codes = [convert(r["v_sh"][j], vt0[j], bl) for r in res]
                est = (np.array(codes) + 0.5 - p * n - o) / g
                cols[j] = {"g_codes_per_unit": float(g), "p_codes_per_row": float(p), "o_codes": float(o)}
            else:
                g1 = g * lsb / ls
                # top reference per pass: zero-input level of this column at popcount n, + 2.5 LSB (code centre)
                # (positions were measured from vt0: v = vt0 - lsb (g S + p n + o), so this puts v at 2.5 + g1 S)
                vt = [vt0[j] - (o * lsb + p_mean * r["n_on"]) + 2.5 * ls for r in res]
                codes = [convert(r["v_sh"][j], vt[i], bl) for i, r in enumerate(res)]
                est = (np.array(codes) - 2.0) / g1
                # margin: continuous position on the measured transfer curve vs the intended code centre 2.5 + S
                # (|distance| < 0.5 code <=> the code is exactly S + 2)
                kk = np.arange(1, 64)
                cd = [float(np.interp(vt[i] - res[i]["v_sh"][j], bl, kk) - 2.5 - S[j][i]) for i in test]
                centre += cd
                cols[j] = {"g_codes_per_unit": float(g1), "popcount_shift_mV_per_row": p_mean * 1e3,
                           "test_centre_dist_codes": [round(x, 3) for x in cd]}
            err = np.round(est) - S[j]
            errs += [(int(S[j][i]), float(est[i] - S[j][i]), int(err[i])) for i in test]
            cols[j].update(test_S=S[j][test].astype(int).tolist(), test_codes=[codes[i] for i in test],
                           test_err_rounded=[int(err[i]) for i in test])
        e = np.array([x[2] for x in errs])
        ec = np.array([x[1] for x in errs])
        out["readouts"][mode] = {
            "adc": adc_built if mode == "built" else f"{near} scaled x{ls / lt:.4f}", "lsb_mV": ls * 1e3,
            "vrp_V": ls * 64, "test_points": len(errs), "exact": int(np.sum(e == 0)),
            "off_by_1": int(np.sum(np.abs(e) == 1)), "off_by_2_or_more": int(np.sum(np.abs(e) >= 2)),
            "max_abs_err_units": int(np.abs(e).max()), "max_abs_err_before_rounding": float(np.abs(ec).max()),
            "rms_err_before_rounding": float(np.sqrt(np.mean(ec ** 2))), "max_test_S": int(max(x[0] for x in errs)),
            **({"worst_centre_dist_codes": float(np.abs(centre).max()),
                "rms_centre_dist_codes": float(np.sqrt(np.mean(np.square(centre))))} if centre else {}),
            "columns": cols}
    # analog accuracy, independent of the ADC: held voltage vs (S, n) per column, fitted on cal, tested on real passes
    worst = 0.0
    Y = {j: np.array([res[0]["v_sh"][j] - r["v_sh"][j] for r in res]) for j in DET}
    if len(cal) < 4:                                                       # quick: one shared fit (S, n)
        c, *_ = np.linalg.lstsq(np.array([[S[j][i], n[i]] for j in DET for i in cal]),
                                np.concatenate([Y[j][cal] for j in DET]), rcond=None)
    for j in DET:
        A = np.column_stack([S[j], n] + ([np.ones_like(n)] if len(cal) >= 4 else []))
        if len(cal) >= 4:
            c, *_ = np.linalg.lstsq(A[cal], Y[j][cal], rcond=None)
        worst = max(worst, float(np.abs((Y[j][test] - A[test] @ c) / c[0]).max()))
    out["analog_err_max_units_unseen"] = worst
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--quick", action="store_true", help="one calibration + one real pass (timing check)")
    ap.add_argument("--reuse", action="store_true", help="re-analyse saved runs whose netlist is unchanged")
    ap.add_argument("--adc-trim", default=None, help="ADC characterization at the trimmed V_RP, e.g. k32_vrp2515_vt1712")
    a = ap.parse_args()
    cell = TC.load_cell()
    wl = json.loads((OUT / "tile_workload.json").read_text())
    levels = np.array(wl["slices"][SLICE])
    X = np.array(wl["inputs_int8"]) & 0xFF
    rows = range(GROUP * K, (GROUP + 1) * K)
    rng = np.random.default_rng(11)
    jobs = [{"kind": "cal", "x": np.zeros(128, int)}]                       # zero input: sets the ADC top trim
    for _ in range(1 if a.quick else 9):                                    # calibration: random inputs
        x = np.zeros(128, int)
        x[list(rows)] = rng.integers(0, 2, K)
        jobs.append({"kind": "cal", "x": x})
    # test: real bit-planes; half the heaviest passes (largest summed column signal), half random
    cand = [(tk, b, int(sum(((X[tk, r] >> b) & 1) * levels[r, j] for r in rows for j in DET)))
            for tk in range(X.shape[0]) for b in range(8)]
    heavy = sorted(cand, key=lambda c: -c[2])[:4]
    other = [cand[i] for i in rng.choice(len(cand), 4, replace=False)]
    for tk, b, _ in (heavy[:1] if a.quick else heavy + other):
        x = np.zeros(128, int)
        x[list(rows)] = [(X[tk, r] >> b) & 1 for r in rows]
        jobs.append({"kind": f"real t{tk} b{b}", "x": x})
    for i, j in enumerate(jobs):
        j.update(cell=cell, levels=levels.tolist(), x=j["x"].tolist(), tag=f"{'q' if a.quick else ''}{i}", reuse=a.reuse)
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(simulate, jobs))

    out = {"evidence": "SIMULATED (ngspice 41, SKY130 tt 27 C, 130 nm): array, wordlines, sense, S&H transistor-level; "
                       "ADC = its simulated transfer curve (Block 5)",
           "workload": {k: wl[k] for k in ("model", "layer", "proj", "block")} | {"slice": SLICE, "row_group": GROUP},
           "detailed_columns": DET, "k": K}
    out |= analyze(res, adc_trim=a.adc_trim)
    out["summary"] = {"test_passes": len([r for r in res if r["kind"] != "cal"]),
                      "analog_err_max_units_unseen": out["analog_err_max_units_unseen"],
                      **{f"{m}_{k}": v[k] for m, v in out["readouts"].items()
                         for k in ("exact", "off_by_1", "off_by_2_or_more", "test_points", "max_abs_err_before_rounding",
                                   "worst_centre_dist_codes", "lsb_mV") if k in v},
                      "E_per_column_per_pass_pJ": float(np.mean([r["E_columns_pJ"] for r in res])) / len(DET),
                      "E_wordlines_per_driven_row_pJ": float(np.mean([r["E_wordlines_pJ"] / max(r["driven_rows"], 1)
                                                                      for r in res if r["driven_rows"]])),
                      "c_int_fF": res[0]["c_int_fF"]}
    out["passes"] = [{k: r[k] for k in ("tag", "kind", "n_on", "driven_rows", "E_columns_pJ", "E_wordlines_pJ", "S",
                                        "dv", "v_sh")} for r in res]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for m, v in out["readouts"].items():
        S_ = [s for c in v["columns"].values() for s in c["test_S"]]
        e_ = [e for c in v["columns"].values() for e in c["test_err_rounded"]]
        ax.plot(np.array(S_) + (0.15 if m == "trimmed" else -0.15), e_, "o", ms=3, label=f"{m} (LSB {v['lsb_mV']:.2f} mV)")
    ax.axhline(0, color="0.6", ls=":")
    ax.legend()
    ax.set(xlabel="exact integer column sum (real data, unseen passes)", ylabel="read-out error after rounding (units)",
           title="Block 7: 128x128 tile, real 2:4 SmolLM2 weights and activations, k = 32")
    fig.tight_layout()
    fig.savefig(OUT / ("tile_quick.png" if a.quick else "tile.png"), dpi=150)
    (OUT / ("tile_quick.json" if a.quick else "tile.json")).write_text(json.dumps(out, indent=1))
    print(json.dumps(out["summary"], indent=1))


if __name__ == "__main__":
    main()
