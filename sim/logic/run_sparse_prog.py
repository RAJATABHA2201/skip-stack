"""Logic-die block L3: weight-sparsity programmer (rtl/sparse_prog.v), and the integrated logic die (rtl/ld_top.v).
SIMULATED.
 1. stimulus: N consecutive column segments of real SmolLM2-135M int8 weights (layer 0 gate_proj onward, from
    sim/system/out/stim_L2T6/wseg.hex); golden per segment = which of the 8 arrays are non-zero and their ADC codes
    (numpy, the same rule as sim/sky130/weight_aware_bits.py)
 2. RTL simulation: exactly the non-zero arrays are written, in order, with the right codes
 3. sky130hd and asap7: ORFS place-and-route, gate-level simulation of the routed netlist (same checks), OpenSTA power
    -> energy per programmed segment
 4. ld_top (scaled-down configuration: 4 row tiles, small buffers; the real buffers would be SRAM macros):
    place-and-route only -> area and timing of the connected logic die
Run:  python sim/logic/run_sparse_prog.py [--segments 4096]        Out: sim/logic/out/sparse_prog.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import flow_lib as F

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
STIM = OUT / "stim_sp"
SRC = HERE.parent / "system" / "out" / "stim_L2T6" / "wseg.hex"


def golden(lines: list[str]) -> list[int]:
    out = []
    for ln in lines:
        w = np.array([int(ln[12 + 2 * i:14 + 2 * i], 16) for i in range(32)][::-1], np.int64)   # byte r = row r
        w = np.where(w > 127, w - 256, w)
        nz, codes = 0, 0
        for a in range(8):
            mag = np.where(w > 0, w, 0) if a < 4 else np.where(w < 0, -w, 0)
            lv = (mag >> (2 * (a % 4))) & 3
            bound = int(lv.sum())
            code = 0 if bound == 0 else int(np.ceil(np.log2(bound + 1)))
            nz |= (bound != 0) << a
            codes |= code << (3 * a)
        out.append((nz << 24) | codes)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--segments", type=int, default=4096)
    ap.add_argument("--clk-ns", type=float, default=5.0)
    ap.add_argument("--platforms", default="sky130hd,asap7")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    STIM.mkdir(exist_ok=True)
    lines = SRC.read_text().split()
    start = next(i for i, ln in enumerate(lines) if int(ln[:2], 16) == 4)            # layer 0 gate_proj
    sel = lines[start:start + a.segments]
    gold = golden(sel)
    (STIM / "seg.hex").write_text("\n".join(sel) + "\n")
    (STIM / "gold.hex").write_text("".join(f"{g:08x}\n" for g in gold))
    n_wr = sum(bin(g >> 24).count("1") for g in gold)
    info = {"segments": a.segments, "source": str(SRC.relative_to(HERE.parent.parent)), "written_arrays": n_wr,
            "array_segments": 8 * a.segments, "zero_fraction": 1 - n_wr / (8 * a.segments)}
    base = {"N_SEG": a.segments, "CLK_NS": a.clk_ns, "STIM": f'\\"{STIM}/seg.hex\\"', "GOLD": f'\\"{STIM}/gold.hex\\"'}
    tb = HERE / "tb/tb_sparse_prog.v"
    out = {"evidence": "SIMULATED: Yosys + OpenROAD (ORFS) routed + extracted on sky130hd (tt 25 C 1.8 V) and asap7 "
                       "(7 nm predictive, TT 0.70 V); Icarus RTL and gate-level simulation with real SmolLM2 int8 "
                       "weight segments (zero-delay: no glitch power); OpenSTA power from the VCD",
           "stimulus": info, "rtl_check": F.iverilog([HERE / "rtl/sparse_prog.v", tb], base, "sp_rtl", OUT)}
    print("RTL:", out["rtl_check"], info)
    assert out["rtl_check"]["errors"] == 0 and out["rtl_check"]["beats"] == n_wr, out["rtl_check"]
    for plat in a.platforms.split(","):
        res = F.pnr("sparse_prog", plat, ["/work/rtl/sparse_prog.v"], a.clk_ns, util=30)
        vcd = OUT / f"sparse_prog_{plat}.vcd"
        gate = F.iverilog([F.cell_models(plat), res / "6_final.v", tb], base | {"VCD": f'\\"{vcd}\\"'},
                          f"sp_gate_{plat}", OUT)
        assert gate["errors"] == 0 and gate["beats"] == n_wr, (plat, gate)
        p = F.power("sparse_prog", plat, res, vcd)
        tot = p["power_W"]["Total"]["total"]
        win = gate["window_ns"] * 1e-9
        out[plat] = {"gate_check": gate, **p, "energy_per_segment_pJ": tot * win / a.segments * 1e12,
                     "energy_per_written_array_segment_pJ": tot * win / n_wr * 1e12,
                     "cycles_per_segment": win / (a.clk_ns * 1e-9) / a.segments}
        print(plat, {k: out[plat][k] for k in ("energy_per_segment_pJ", "slack_ns", "cell_area_um2",
                                                "cycles_per_segment")})
        # the connected logic die (scaled-down configuration), area + timing
        rtl = [f"/work/rtl/{f}" for f in ("tsv_link.v", "bitplane_sched.v", "psum_reduce.v", "sparse_prog.v",
                                          "ld_gemv.v", "kv_ctrl.v", "ld_top.v")]
        try:
            rt = F.pnr("ld_top", plat, rtl, a.clk_ns, util=30, extra="export VERILOG_DEFINES = -DPNR_SMALL\n")
            rep = F.podman(f"cd /work && grep -h -E 'Design area|slack' "
                           f"{'/work/' + str((rt.parent.parent.parent.parent / 'reports' / plat / 'ld_top' / 'base').relative_to(HERE))}"
                           f"/6_finish.rpt 2>/dev/null | head -5; echo")
            out[f"ld_top_{plat}"] = {"results": str(rt.relative_to(HERE)), "report": rep.strip(),
                                     "config": "NT=4 row tiles, KCH=4, QCH=8 (registers), W_IN=24"}
            print("ld_top", plat, rep.strip())
        except Exception as ex:                                   # report, keep the block results
            out[f"ld_top_{plat}"] = {"error": str(ex)[-800:]}
            print("ld_top", plat, "FAILED", str(ex)[-300:])
        (OUT / "sparse_prog.json").write_text(json.dumps(out, indent=1))
    (OUT / "sparse_prog.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
