"""Post-processing of the SkipStack 65 nm Spectre runs (PSF ASCII). Tolerant: a missing testbench is skipped.
Writes two files:
  out/results65.json          circuit-level numbers only (column read energy and linearity, comparator offset, ADC
                              codes and energy per conversion): the file that leaves the lab
  out/devices65_LAB_ONLY.json tb1/tb2 device and cell numbers (Ion, Vth, Ron, read currents): they characterise the
                              foundry models directly, so they stay on the lab machine (for debugging the mapping)
Usage: python3 post65.py out        (out/tb1 ... = the -raw directories)
"""

import glob
import json
import math
import os
import re
import sys

VREAD, TF_LEVELS = 0.2, 4
TPRE, TINT, TEDGE = 3e-9, 10e-9, 0.2e-9           # tb3 defaults
TCLK4, TRAMP, VRAMP, VCM4 = 20e-9, 2e-6, 20e-3, 0.5  # tb4 defaults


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


def find(d: str, pat: str) -> list:
    return sorted(glob.glob(os.path.join(d, pat)))


def cur(data: dict, src: str) -> list:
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


def nat_key(fp: str):
    """Sort Spectre sweep files by their point index (sweepX-12 after sweepX-2)."""
    m = re.search(r"-(\d+)_", os.path.basename(fp))
    return (int(m.group(1)) if m else -1, fp)


def col_read(x) -> dict:
    """One column read: drop of the integration node over the integration, and the energy over [TPRE, end], which
    includes restoring the node (precharge on again after the hold), as the 130 nm column energy (tb_column.py)."""
    t, v = x["time"], x["int"]
    vdd = sorted(x["vdd"])[len(x["vdd"]) // 2] if "vdd" in x else None
    t0, t1 = TPRE + 0.1e-9, TPRE + 0.2e-9 + TINT + TEDGE
    q_vdd = integ(t, [-i for i in cur(x, "VSUP")], TPRE, t[-1])
    q_ref = integ(t, [-i for i in cur(x, "VREF")], TPRE, t[-1])
    r = {"dV_mV": (at(t, v, t0) - at(t, v, t1)) * 1e3, "charge_vdd_fC": q_vdd * 1e15, "charge_vref_fC": q_ref * 1e15,
         "cycle_ns": (t[-1] - TPRE) * 1e9}
    if vdd is not None:
        r["VDD"] = vdd
        r["energy_pJ"] = (vdd * q_vdd + VREAD * q_ref) * 1e12
    return r


def tb3(d):
    out, pts = {}, []
    nacts = [0, 1, 2, 4, 8, 12, 16, 20, 24, 28, 32]
    files = sorted(find(d, "sweepN*tr*.tran"), key=nat_key)
    for n, fp in zip(nacts, files):
        pts.append({"nact": n, **col_read(read_psf(fp))})
    if pts:
        k, b = linfit([p["nact"] for p in pts], [p["dV_mV"] for p in pts])
        lsb = k
        for p in pts:
            p["inl_lsb"] = (p["dV_mV"] - (k * p["nact"] + b)) / lsb if lsb else None
        out["points"] = pts
        out["lsb_mV_per_row"] = lsb
        out["inl_max_lsb"] = max(abs(p["inl_lsb"]) for p in pts)
        if "energy_pJ" in pts[-1]:
            out["energy_full_scale_pJ"] = pts[-1]["energy_pJ"]
    return out


def tb3r(d):
    """Random-data column reads (tb3r_pNN): mean energy per read = the 65 nm counterpart of the 130 nm E_col."""
    reads = []
    for sub in sorted(glob.glob(os.path.join(d, "tb3r_p*"))):
        f = find(sub, "tr*.tran") if os.path.isdir(sub) else []
        if f:
            reads.append(col_read(read_psf(f[0])))
    if not reads:
        return {}
    e = [r["energy_pJ"] for r in reads if "energy_pJ" in r]
    return {"reads": reads, "patterns": len(reads), "energy_random_pJ": sum(e) / len(e) if e else None,
            "cycle_ns": reads[0]["cycle_ns"]}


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


SAR_N = 6
SAR_SUPPLIES = ("vcmp", "vlog", "vrp", "vtop")      # comparator core, logic, DAC reference, DAC reset


def sar_conv(t, bits: dict, curs: dict, volts: dict, vth: float, t0: float, t1: float, n: int = SAR_N):
    """One conversion in [t0, t1]: the code at its end (bit i = MSB-first index) and the energy per supply (J)."""
    tr = t1 - 0.3e-9
    code = sum(1 << (n - 1 - i) for i, w in bits.items() if at(t, w, tr) > vth)
    e = {s: volts[s] * integ(t, [-v for v in curs[s]], t0, t1) for s in curs}
    return code, e


def sar_sweep(b: int, n: int = SAR_N):
    """Input points X (LSB below V_top) of tb5_sar_b<b>: (start, step, count). Mirrors sim/spectre/sar65.py."""
    return (0.125, 0.25, 4 * 2 ** n) if b == n else (0.5, 1.0, 2 ** b)


def sar_transfer(xs: list, codes: list, b: int) -> dict:
    """Transfer curve from a fine sweep: transition T_k = first X with code >= k (resolution = the step); straight-
    line fit T_k = offset + gain * k; INL / DNL in LSB after that fit; missing codes."""
    top = 2 ** b - 1
    step = xs[1] - xs[0]
    trans = {}
    for k in range(1, top + 1):
        hit = [x for x, c in zip(xs, codes) if c >= k]
        if hit and min(hit) > xs[0]:
            trans[k] = min(hit) - step / 2              # midway between the last point below and the first at/above
    present = sorted(set(codes))
    missing = [k for k in range(min(present), max(present) + 1) if k not in present]
    if len(trans) < 3:
        return {"missing_codes": missing, "transitions": len(trans)}
    ks = sorted(trans)
    g, off = linfit(ks, [trans[k] for k in ks])
    inl = [(trans[k] - (off + g * k)) / g for k in ks]
    dnl = [(trans[k2] - trans[k1]) / g - 1 for k1, k2 in zip(ks, ks[1:]) if k2 == k1 + 1]
    return {"offset_lsb": off, "gain": g, "inl_max_lsb": max(abs(v) for v in inl),
            "dnl_max_lsb": max(abs(v) for v in dnl) if dnl else None, "resolution_lsb": step,
            "missing_codes": missing, "codes_seen": f"{min(present)}..{max(present)}", "transitions": len(ks)}


def sar_summary(b: int, xs: list, codes: list, energies: list, t_conv: float) -> dict:
    """Code check and mean energy per supply. Code centres (b < 6): offset = most common (code - ideal), wrong codes
    after it (a fractional kickback offset near 0.5 LSB shows up as off-by-one codes here, not as an error of the
    converter). Fine sweep (b = 6): the transfer curve (offset, gain, INL, DNL, missing codes)."""
    top = 2 ** b - 1
    ideals = [min(max(int(x // 1), 0), top) for x in xs]
    diffs = [c - i for c, i in zip(codes, ideals)]
    shift = max(set(diffs), key=diffs.count)
    inside = [(c, i) for c, i in zip(codes, ideals) if 0 <= i + shift <= top]
    by = {s: 1e12 * sum(e[s] for e in energies) / len(energies) for s in energies[0]}
    r = {"bits_converted": b, "conversions_checked": len(codes), "inputs_lsb": xs, "codes": codes,
         "offset_codes": shift, "codes_wrong_after_offset": sum(c - i != shift for c, i in inside),
         "monotonic": all(y >= x for x, y in zip(codes, codes[1:])),
         "energy_by_supply_pJ": by, "energy_pJ": sum(by.values()), "conversion_time_ns": t_conv * 1e9}
    if len(xs) > 1 and xs[1] - xs[0] < 1:
        r["transfer"] = sar_transfer(xs, codes, b)
    return r


def sweep_index(fp: str):
    m = re.search(r"sweepC-(\d+)", os.path.basename(fp))
    return int(m.group(1)) if m else None


def tb5(d):
    """tb5_sar_b<b>: one sweep point per input X (sar_sweep), two conversions, the second measured."""
    out = {}
    for b in range(1, SAR_N + 1):
        sub = os.path.join(d, f"tb5_b{b}")
        files = sorted(find(sub, "sweepC*tr*.tran"), key=lambda f: (sweep_index(f) is None, sweep_index(f) or 0, f))
        if not files:
            continue
        x0, dx, _ = sar_sweep(b)
        codes, xs, energies, t_conv = [], [], [], None
        for k, fp in enumerate(files):
            x = read_psf(fp)
            t = x["time"]
            t_conv = t[-1] / 2
            volts = {s: sorted(x[s])[len(x[s]) // 2] for s in SAR_SUPPLIES}
            bits = {i: x[f"b{i}"] for i in range(SAR_N - b, SAR_N)}
            curs = {s: cur(x, s.upper() + "S") for s in SAR_SUPPLIES}
            code, e = sar_conv(t, bits, curs, volts, volts["vlog"] / 2, t_conv, 2 * t_conv)
            codes.append(code)
            xs.append(x0 + dx * (k if sweep_index(fp) is None else sweep_index(fp)))
            energies.append(e)
        out[f"b{b}"] = sar_summary(b, xs, codes, energies, t_conv)
        out[f"b{b}"]["supply_V"] = volts
    return out


LAB_ONLY = ("tb1_devices", "tb2_cell")


def main() -> None:
    d = sys.argv[1] if len(sys.argv) > 1 else "out"
    res = {"evidence": "SIMULATED: Spectre, 65 nm foundry PDK (lab), SkyWater ReRAM Verilog-A model; circuit-level "
                       "numbers only"}
    lab = {"note": "device-level numbers: keep on the lab machine"}
    for name, fn in (("tb1_devices", tb1), ("tb2_cell", tb2), ("tb3_column", tb3), ("tb3r_column_random", tb3r),
                     ("tb4_comparator", tb4), ("tb5_sar", tb5)):
        sub = d if name in ("tb5_sar", "tb3r_column_random") else os.path.join(d, name.split("_")[0])
        if not os.path.isdir(sub):
            print(name, ": no raw directory", sub)
            continue
        try:
            r = fn(sub)
        except Exception as ex:                     # keep going, report what failed
            r = {"error": repr(ex)[:300], "files": [os.path.basename(p) for p in find(sub, "*")][:20]}
        (lab if name in LAB_ONLY else res)[name] = r
        print(name, json.dumps(r)[:600])
    for fn_, obj in (("results65.json", res), ("devices65_LAB_ONLY.json", lab)):
        with open(os.path.join(d, fn_), "w") as f:
            json.dump(obj, f, indent=1)
        print("wrote", os.path.join(d, fn_))


if __name__ == "__main__":
    main()
