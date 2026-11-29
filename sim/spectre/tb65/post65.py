"""Post-processing of the SkipStack 65 nm Spectre runs (PSF ASCII). Prints and writes out/results65.json: NUMBERS
ONLY (currents, energies, offsets, codes), nothing from the PDK. Tolerant: a missing testbench is skipped.
Usage: python3 post65.py out        (out/tb1 ... out/tb5 = the -raw directories)
"""
from __future__ import annotations

import glob
import json
import math
import os
import re
import sys

VREAD, TF_LEVELS = 0.2, 4
TPRE, TINT, TEDGE = 3e-9, 10e-9, 0.2e-9           # tb3 defaults
TCLK4, TRAMP, VRAMP, VCM4 = 20e-9, 2e-6, 20e-3, 0.5  # tb4 defaults
TCLK5, VREFA = 20e-9, 0.5                          # tb5 defaults


def read_psf(path: str) -> dict:
    """PSF ASCII -> {name: [values]} (one value for a DC operating point, one per sweep point otherwise)."""
    data, sweep, section = {}, None, None
    for line in open(path, errors="replace"):
        s = line.strip()
        if s in ("HEADER", "TYPE", "SWEEP", "TRACE", "VALUE", "END"):
            section = s
            continue
        if section == "SWEEP" and s.startswith('"') and sweep is None:
            sweep = s.split('"')[1]
        if section != "VALUE" or not s.startswith('"'):
            continue
        name = s.split('"')[1]
        nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s.split('"')[-1])
        if not nums:
            continue
        data.setdefault(name, []).append(float(nums[-1]))
    data["__sweep__"] = sweep
    return data


def find(d: str, pat: str) -> list[str]:
    return sorted(glob.glob(os.path.join(d, pat)))


def cur(data: dict, src: str) -> list[float]:
    for k in (f"{src}:p", src, f"{src}:1"):
        if k in data:
            return data[k]
    raise KeyError(src)


def integ(t, y, t0, t1) -> float:
    e = 0.0
    for i in range(1, len(t)):
        a, b = max(t[i - 1], t0), min(t[i], t1)
        if b > a:
            e += 0.5 * (y[i - 1] + y[i]) * (b - a)
    return e


def at(t, y, tt) -> float:
    for i in range(1, len(t)):
        if t[i] >= tt:
            f = (tt - t[i - 1]) / (t[i] - t[i - 1]) if t[i] > t[i - 1] else 0
            return y[i - 1] + f * (y[i] - y[i - 1])
    return y[-1]


def linfit(x, y):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sxx = sum((a - mx) ** 2 for a in x)
    k = sum((a - mx) * (b - my) for a, b in zip(x, y)) / sxx if sxx else 0
    return k, my - k * mx


def tb1(d):
    out = {}
    f = find(d, "idvg_n*.dc")
    if f:
        x = read_psf(f[0])
        vg, i = x[x["__sweep__"]] if x["__sweep__"] in x else x.get("dc", []), [-v for v in cur(x, "VDN")]
        out["nmos_Ion_uA_per_um"] = i[-1] * 1e6
        thr = 100e-9                                # constant-current threshold, W/L-normalized later by hand
        out["nmos_Vth_cc100nA_V"] = next((v for v, a in zip(vg, i) if a > thr), None)
    f = find(d, "ron_n*.dc")
    if f:
        x = read_psf(f[0])
        vd, i = x.get(x["__sweep__"], []), [-v for v in cur(x, "VDN")]
        if len(vd) > 2:
            out["nmos_Ron_ohm_W1um_Vgs_VDD"] = (vd[2] - vd[0]) / (i[2] - i[0])
    f = find(d, "idvg_p*.dc")
    if f:
        x = read_psf(f[0])
        out["pmos_Ion_uA_per_um"] = abs(cur(x, "VDP")[0]) * 1e6
    return out


def tb2(d):
    out = {}
    f = find(d, "op27*.dc")
    if f:
        x = read_psf(f[0])
        i = [-cur(x, f"VB{k}")[0] for k in range(4)]
        out["read_current_nA"] = [v * 1e9 for v in i]
        out["read_R_kohm"] = [VREAD / v / 1e3 for v in i]
        k, b = linfit(list(range(4)), i)
        out["level_linearity_err_pct_of_step"] = [100 * (v - (k * n + b)) / k for n, v in enumerate(i)]
        out["leak_wl_off_LRS_pA"] = -cur(x, "VBL")[0] * 1e12
        out["read_power_top_level_nW"] = VREAD * i[3] * 1e9
    for tag, pat in (("by_width", "sweepW*opW*.dc"), ("at_105C", "op105*.dc")):
        rows = []
        for fp in find(d, pat):
            x = read_psf(fp)
            rows.append([-cur(x, f"VB{k}")[0] * 1e9 for k in range(4)] + [-cur(x, "VBL")[0] * 1e12])
        if rows:
            out[tag + "_nA_levels_and_leak_pA"] = rows
    return out


def tb3(d):
    out, pts = {}, []
    nacts = [0, 1, 2, 4, 8, 12, 16, 20, 24, 28, 32]
    files = find(d, "sweepN*tr*.tran")
    for n, fp in zip(nacts, files):
        x = read_psf(fp)
        t, v = x["time"], x["int"]
        t0, t1 = TPRE + 0.1e-9, TPRE + 0.2e-9 + TINT + TEDGE
        dv = at(t, v, t0) - at(t, v, t1)
        p_vdd = [-i for i in cur(x, "VSUP")]
        p_ref = [-i for i in cur(x, "VREF")]
        e_vdd = integ(t, p_vdd, TPRE, t1)          # charge; times VDD below
        e_ref = integ(t, p_ref, TPRE, t1)
        pts.append({"nact": n, "dV_mV": dv * 1e3, "charge_vdd_fC": e_vdd * 1e15, "charge_vref_fC": e_ref * 1e15})
    if pts:
        k, b = linfit([p["nact"] for p in pts], [p["dV_mV"] for p in pts])
        lsb = k
        for p in pts:
            p["inl_lsb"] = (p["dV_mV"] - (k * p["nact"] + b)) / lsb if lsb else None
        out["points"] = pts
        out["lsb_mV_per_row"] = lsb
        out["inl_max_lsb"] = max(abs(p["inl_lsb"]) for p in pts)
        out["note"] = "energy per read = charge_vdd x VDD + charge_vref x 0.2 V (VDD from your pdk.local.scs)"
    return out


def tb4(d):
    out = {}

    def offset(fp):
        x = read_psf(fp)
        t, op, ck = x["time"], x["outp"], x["clk"]
        vdd = max(ck)
        n = int(TRAMP / TCLK4)
        for c in range(1, n):
            ts = (c + 1) * TCLK4 - 0.3e-9           # end of the evaluate half of cycle c
            if at(t, op, ts) > vdd / 2:
                return (-VRAMP + 2 * VRAMP * ts / TRAMP), x
        return None, x

    f = find(d, "tr*.tran")
    f = [p for p in f if "mc" not in os.path.basename(p)]
    if f:
        off, x = offset(f[0])
        out["offset_mV_nominal"] = None if off is None else off * 1e3
        q = integ(x["time"], [-i for i in cur(x, "VSUP")], 0, TRAMP)
        out["charge_per_decision_fC"] = q / (TRAMP / TCLK4) * 1e15
    mc = [offset(fp)[0] for fp in find(d, "mc1*trmc*.tran")]
    mc = [m for m in mc if m is not None]
    if mc:
        mu = sum(mc) / len(mc)
        out["mc_runs"] = len(mc)
        out["offset_mean_mV"] = mu * 1e3
        out["offset_sigma_mV"] = math.sqrt(sum((m - mu) ** 2 for m in mc) / max(len(mc) - 1, 1)) * 1e3
    return out


def tb5(d):
    out, codes, vins = {}, [], []
    files = find(d, "sweepV*tr*.tran")
    for k, fp in enumerate(files):
        x = read_psf(fp)
        t = x["time"]
        ts = 1e-9 + 15.5 * TCLK5                     # inside cycle 7 of the second conversion (done high)
        vdd = max(x["done"]) or 1.0
        code = sum((1 << (5 - j)) for j, b in enumerate(["b5", "b4", "b3", "b2", "b1", "b0"])
                   if at(t, x[b], ts) > vdd / 2)
        codes.append(code)
        vins.append(0.004 + 0.0039 * k)
        if k == len(files) // 2:
            q_vdd = integ(t, [-i for i in cur(x, "VSUP")], 1e-9 + 8 * TCLK5, 1e-9 + 16 * TCLK5)
            q_ref = integ(t, [-i for i in cur(x, "VRA")], 1e-9 + 8 * TCLK5, 1e-9 + 16 * TCLK5)
            out["charge_per_conversion_fC"] = {"vdd": q_vdd * 1e15, "vrefa": q_ref * 1e15}
    if codes:
        ideal = [min(63, int(v / VREFA * 64)) for v in vins]
        out["codes"] = codes
        out["max_code_error"] = max(abs(a - b) for a, b in zip(codes, ideal))
        out["monotonic"] = all(b >= a for a, b in zip(codes, codes[1:]))
        out["missing_codes"] = sorted(set(range(64)) - set(codes))
    return out


def main() -> None:
    d = sys.argv[1] if len(sys.argv) > 1 else "out"
    res = {"evidence": "SIMULATED: Spectre, TSMC 65 nm (lab), SkyWater ReRAM Verilog-A model; numbers only"}
    for name, fn in (("tb1_devices", tb1), ("tb2_cell", tb2), ("tb3_column", tb3), ("tb4_comparator", tb4),
                     ("tb5_sar6", tb5)):
        sub = os.path.join(d, name.split("_")[0])
        if not os.path.isdir(sub):
            print(name, ": no raw directory", sub)
            continue
        try:
            res[name] = fn(sub)
        except Exception as ex:                     # keep going, report what failed
            res[name] = {"error": repr(ex)[:300], "files": [os.path.basename(p) for p in find(sub, "*")][:20]}
        print(name, json.dumps(res[name])[:600])
    with open(os.path.join(d, "results65.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("wrote", os.path.join(d, "results65.json"))


if __name__ == "__main__":
    main()
