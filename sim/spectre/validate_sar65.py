"""Local check of the 65 nm kit's SAR ADC before it goes to the lab (SIMULATED, ngspice + SKY130).

sar65.py writes the SAME circuit in two dialects. Here the ngspice/SKY130 version runs at the operating point of the
validated 130 nm k = 32 ADC (sim/sky130/out/adc_k32*.json: comparator 1.8 V, logic 1.2 V, V_RP 0.2659 V,
V_top 1.712 V, 9.5 fF units, 103 fF held input, 15 ns clock), at every weight-aware width b = 1..6 and every code
centre (and a 4-points-per-LSB transfer sweep at b = 6), and is analysed with the lab's own post-processing (tb65/post65.py: sar_conv, sar_summary).

Pass criteria: monotonic codes, no wrong code after the integer offset (the V_top trim), and energy per conversion
close to the SkyWater standard-cell version (same logic, same comparator topology). Then the transistor-level cells
are a fair stand-in for a standard-cell library at 65 nm.
Run:  python sim/spectre/validate_sar65.py      Out: sim/spectre/out/sar65_sky130_check.json
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "tb65"), str(HERE.parent / "sky130")]

import post65                       # noqa: E402
import sar65                        # noqa: E402
from spice import OUT as SPICE_OUT  # noqa: E402
from spice import header, read_wrdata, run  # noqa: E402

OP130 = dict(VDD=1.8, VLOG=1.2, VRP=0.2659, VTOP=1.712, CU=9.5e-15, CHOLD=103e-15, TCLK=15e-9)
CHUNK = 16
REF = HERE.parent / "sky130" / "out"
SUP130 = {"vcmp": "comparator", "vlog": "logic", "vrp": "dac_reference", "vtop": "dac_reset"}


def job(arg):
    b, j, xs = arg
    name = f"sar65chk_b{b}_{j}"
    net = sar65.ngspice_tb(b, xs, f"out/{name}.txt", header(), OP130)
    run(name, net, timeout=7200, reuse=True)
    d = {k.lower(): v for k, v in read_wrdata(SPICE_OUT / f"{name}.txt").items()}
    t = d["time"].tolist()
    tconv = (b + 2) * OP130["TCLK"]
    volts = {"vcmp": OP130["VDD"], "vlog": OP130["VLOG"], "vrp": OP130["VRP"], "vtop": OP130["VTOP"]}
    res = []
    for k, x in enumerate(xs):
        t0, t1 = (2 * k + 1) * tconv, (2 * k + 2) * tconv
        bits = {i: d[f"v(b{i})"].tolist() for i in range(sar65.N_BITS - b, sar65.N_BITS)}
        curs = {s: d[f"i({s}s)"].tolist() for s in sar65.SUPPLIES}
        code, e = post65.sar_conv(t, bits, curs, volts, OP130["VLOG"] / 2, t0, t1)
        res.append((x, code, e))
    return b, res


def main() -> None:
    jobs = []
    for b in range(1, sar65.N_BITS + 1):
        x0, dx, npt = sar65.sweep_points(b)
        xs = [x0 + dx * i for i in range(npt)]
        for j in range(0, len(xs), CHUNK):
            jobs.append((b, j // CHUNK, xs[j:j + CHUNK]))
    per_b: dict = {}
    with ProcessPoolExecutor(8) as ex:
        for b, res in ex.map(job, jobs):
            per_b.setdefault(b, []).extend(res)
    out = {"evidence": "SIMULATED (ngspice, SKY130 tt 27 C): the 65 nm kit's SAR circuit (sim/spectre/sar65.py) with "
                       "SKY130 devices at the 130 nm k32 operating point", "operating_point": OP130, "designs": {}}
    for b in sorted(per_b):
        rows = sorted(per_b[b])
        s = post65.sar_summary(b, [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows],
                               (b + 2) * OP130["TCLK"])
        f = REF / ("adc_k32.json" if b == 6 else f"adc_k32_b{b}.json")
        ref = json.loads(f.read_text())["designs"][f"N6_b{b}"]
        s["stdcell_130nm_energy_pJ"] = ref["energy_pJ"]
        s["stdcell_130nm_by_supply_pJ"] = ref["energy_by_supply_pJ"]
        s["ratio_to_stdcell"] = s["energy_pJ"] / ref["energy_pJ"]
        out["designs"][f"b{b}"] = s
        by = s["energy_by_supply_pJ"]
        print(f"b={b}: {s['energy_pJ']:.3f} pJ (std-cell {ref['energy_pJ']:.3f}, x{s['ratio_to_stdcell']:.2f}) "
              + " ".join(f"{SUP130[k]} {v:.3f}/{ref['energy_by_supply_pJ'][SUP130[k]]:.3f}" for k, v in by.items())
              + f" | offset {s['offset_codes']} wrong {s['codes_wrong_after_offset']}/{s['conversions_checked']}"
              f" monotonic {s['monotonic']}" + (f" | transfer {s['transfer']}" if "transfer" in s else ""))
    (HERE / "out").mkdir(exist_ok=True)
    (HERE / "out" / "sar65_sky130_check.json").write_text(json.dumps(out, indent=1))
    print("wrote", HERE / "out" / "sar65_sky130_check.json")


if __name__ == "__main__":
    main()
