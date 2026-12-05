"""Silicon area and stack footprint of SkipStack vs the papers it is compared with (130 nm, SkyWater).

SkipStack (ReRAM dies only; the logic die and the DRAM dies sit under the same footprint and are not added):
  cells     exact count per model, the roll-up mapping (sim/sky130/rollup_raptor.skipstack): 128 x 128 arrays,
            8-bit weights as four 2-bit slices, differential pair -> 8 cells per weight; area = the SkyWater 1T1R
            cell pitch (2.335 um x 3.41 um, sim/sky130/tb_cell.py).
  periphery summed instance by instance from the VALIDATED 130 nm netlists (sim/sky130/out/*.cir):
              per column: clamp + integrator (col_32_*_v2), sample-and-hold (shmuxk32), 6-bit SAR ADC
                          (adc_6_6_0_k32base_hold349: the k = 32 'hold' design), 18-bit shift-add (shiftadd_1.2);
              per row: wordline driver (wldriver_1.8); per array: one bias generator.
            MIM capacitors at their drawn W x L; standard cells at their SkyWater liberty area (tt_025C_1v80);
            analog transistors at their drawn gate area W x L only (no layout yet), so the periphery is a LOWER bound.
            Each element is counted once: the ADC's held input is the sample-and-hold's C_sh, and the column's
            integration capacitor belongs to the column.
  footprint total ReRAM-die silicon / ReRAM dies per stack (8 = the design's pre-reducing dies, NDIE_DEFAULT;
            16 shown as an HBM4-class height). A stack's die can't exceed a reticle (858 mm2), so the minimum
            number of stacks is also given.
PRIMAL (arXiv 2601.13628) reports 227.5 mm2 per compute-tile chiplet (2D chiplets, not stacked) holding 1024 PEs of
  256 x 256 RRAM; weights stay in place and larger models use more chiplets, but the count is not stated. Lower
  bound DERIVED here: one cell per weight, full use, LM head excluded -> ceil(layer weights / 67.1 M) chiplets.
Dong ISSCC'26 31.1: 4 ReRAM dies stacked face-to-face on a 55.98 mm2 logic die per chip, 4 chips = 223.9 mm2; the
  stacked ReRAM (8 MB per chip) holds only the draft model; the target model's W4 weights are in external LPDDR3,
  whose area the paper doesn't give.

Run:  python sim/system/footprint.py        Out: sim/system/out/footprint.json, footprint.md
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SKY = REPO / "sim" / "sky130" / "out"
LIB = REPO / "sim" / "logic" / "flow" / "libs_sky130hd" / "sky130_fd_sc_hd__tt_025C_1v80.lib"
sys.path[:0] = [str(REPO)]
from skipstack.workload import MODELS  # noqa: E402

M = 128
CELL_UM2 = 2.335 * 3.410            # SkyWater 1T1R cell pitch (sim/sky130/tb_cell.CELL_AREA_UM2)
SLICES = 8                          # ceil(8 bit / 2 bit) x differential
DIES = (8, 16)
RETICLE_MM2 = 26 * 33
PRIMAL_CT_MM2, PRIMAL_CELLS_PER_CT = 227.5, 1024 * 256 * 256
DONG_FOOTPRINT_MM2 = 4 * 55.98
MODEL_ROWS = [("llama-3.2-1b", "Llama-3.2-1B", "PRIMAL"), ("llama-3.1-8b", "Llama-3-8B", "PRIMAL"),
              ("llama-2-7b", "Llama-2-7B", "Dong"), ("llama-3.1-8b", "Llama-3-8B", "Dong")]


def lib_areas() -> dict:
    t = LIB.read_text()
    out = {}
    heads = list(re.finditer(r'\bcell\s*\(\s*"?(sky130_fd_sc_hd__\w+)"?\s*\)\s*\{', t))
    for m, nxt in zip(heads, heads[1:] + [None]):
        a = re.search(r"^\s*area\s*:\s*([0-9.]+)", t[m.end():nxt.start() if nxt else len(t)], re.M)
        if a:
            out[m.group(1)] = float(a.group(1))
    return out


def instances(cir: Path) -> list[tuple[str, str, dict]]:
    """(name, device-or-cell, params) of every X instance."""
    out = []
    for line in cir.read_text().splitlines():
        t = line.split()
        if not t or t[0][0] not in "Xx":
            continue
        dev = next((x for x in t if x.startswith("sky130_fd_") or x == "reram_read"), None)
        kv = {k.lower(): float(v) for k, v in (x.split("=", 1) for x in t if "=" in x and re.fullmatch(r"[-+0-9.eE]+", x.split("=", 1)[1]))}
        out.append((t[0], dev, kv))
    return out


def tally(insts, keep, sc) -> dict:
    """Area (um2) by kind of the instances whose name matches `keep`."""
    a = {"mim_um2": 0.0, "stdcell_um2": 0.0, "transistor_gate_um2": 0.0, "n": 0, "cells": {}}
    for name, dev, kv in insts:
        if not keep(name) or dev is None:
            continue
        a["n"] += 1
        if dev.startswith("sky130_fd_sc_hd__"):
            a["stdcell_um2"] += sc[dev]
            a["cells"][dev] = a["cells"].get(dev, 0) + 1
        elif dev.startswith("sky130_fd_pr__cap_mim"):
            a["mim_um2"] += kv["w"] * kv["l"]
        elif "fet" in dev:
            a["transistor_gate_um2"] += kv["w"] * kv["l"]
        else:
            raise ValueError(f"unclassified {name} {dev}")
    a["total_um2"] = a["mim_um2"] + a["stdcell_um2"] + a["transistor_gate_um2"]
    return a


def periphery() -> dict:
    sc = lib_areas()
    col = instances(next(SKY.glob("col_32_far_met4-1.0_*_v2.cir")))
    sense = {"Xct", "Xc1", "Xc2", "Xc3", "Xc4", "Xcc", "Xcp", "Xcci", "Xcbp", "Xcbn", "Xccc"}
    adc = instances(SKY / "adc_6_6_0_k32base_hold349.cir")
    sh = instances(SKY / "shmuxk32_0.cir")
    sa = instances(SKY / "shiftadd_1.2.cir")
    wl = instances(SKY / "wldriver_1.8_27.cir")
    blocks = {
        "column_sense": tally(col, lambda n: n in sense, sc),
        "sample_hold": tally(sh, lambda n: n in {"Xr0", "Xs0n", "Xs0p", "Xcs0"}, sc),
        "adc_6bit": tally(adc, lambda n: n not in {"Xchold", "Xsw", "Xswp"}, sc),
        "shift_add_18bit": tally(sa, lambda n: re.fullmatch(r"X[mfq]\d+|Xck", n) is not None, sc),
    }
    sh_drv = tally(sh, lambda n: n == "Xsi", sc)              # sample-control inverter shared by 8 columns
    per_col = sum(b["total_um2"] for b in blocks.values()) + sh_drv["total_um2"] / 8
    row = tally(wl, lambda n: re.fullmatch(r"Xd\d", n) is not None, sc)
    bias = tally(col, lambda n: n in {"Xbd", "Xbm", "Xbn"}, sc)
    per_array = M * per_col + M * row["total_um2"] + bias["total_um2"]
    return {"per_column_blocks": blocks, "sample_control_inv_per_8_columns": sh_drv, "per_column_um2": per_col,
            "wordline_driver_per_row": row, "bias_per_array": bias, "periphery_per_array_um2": per_array,
            "cell_array_per_array_um2": M * M * CELL_UM2,
            "lower_bound_note": "analog transistors at drawn gate area W x L (no layout); MIM and standard cells "
                                "at drawn / library area"}


def arrays(model: str) -> int:
    cfg = MODELS[model]
    per_layer = sum(math.ceil(i / M) * math.ceil(o / M) for _, i, o in cfg.linear_shapes())
    head = math.ceil(cfg.hidden / M) * math.ceil(cfg.vocab / M)
    return (cfg.layers * per_layer + head) * SLICES


def main() -> None:
    p = periphery()
    rows = {}
    for key, name, _ in MODEL_ROWS:
        if key in rows:
            continue
        cfg = MODELS[key]
        n = arrays(key)
        cells = n * M * M
        arr_mm2 = n * p["cell_array_per_array_um2"] * 1e-6
        per_mm2 = n * p["periphery_per_array_um2"] * 1e-6
        tot = arr_mm2 + per_mm2
        w_layers = sum(i * o for _, i, o in cfg.linear_shapes()) * cfg.layers
        ct = math.ceil(w_layers / PRIMAL_CELLS_PER_CT)
        rows[key] = {"model": name, "arrays": n, "cells": cells, "cell_array_mm2": arr_mm2, "periphery_mm2": per_mm2,
                     "silicon_mm2": tot, "footprint_mm2": {d: tot / d for d in DIES},
                     "min_stacks": {d: math.ceil(tot / (d * RETICLE_MM2)) for d in DIES},
                     "layer_weights": w_layers, "primal_min_chiplets": ct, "primal_min_mm2": ct * PRIMAL_CT_MM2}
    out = {"evidence": "SkipStack: cell count EXACT (mapping), cell pitch from the SkyWater 1T1R layout, periphery "
                       "summed from the validated 130 nm netlists (MIM drawn area, standard-cell library area, analog "
                       "transistors at gate area = LOWER bound); footprint = silicon / ReRAM dies per stack. PRIMAL: "
                       "227.5 mm2 per chiplet PUBLISHED, chiplet count DERIVED lower bound. Dong: PUBLISHED.",
           "periphery": p, "models": rows, "dies_per_stack": DIES, "reticle_mm2": RETICLE_MM2,
           "primal": {"chiplet_mm2": PRIMAL_CT_MM2, "cells_per_chiplet": PRIMAL_CELLS_PER_CT, "stacked": False},
           "dong": {"footprint_mm2": DONG_FOOTPRINT_MM2, "stacked": True,
                    "note": "target-model weights in external LPDDR3 (area not given)"}}
    (HERE / "out" / "footprint.json").write_text(json.dumps(out, indent=1))
    b = p["per_column_blocks"]
    md = ["Per column (um2; MIM + standard cells + analog gate area):"]
    for k, v in b.items():
        md.append(f"- {k}: {v['total_um2']:.0f} (MIM {v['mim_um2']:.0f}, std cells {v['stdcell_um2']:.0f}, "
                  f"transistor gates {v['transistor_gate_um2']:.1f})")
    md += [f"- wordline driver per row: {p['wordline_driver_per_row']['total_um2']:.0f}",
           f"Per array: cells {p['cell_array_per_array_um2'] / 1e6:.4f} mm2, periphery {p['periphery_per_array_um2'] / 1e6:.4f} mm2 "
           f"({p['periphery_per_array_um2'] / p['cell_array_per_array_um2']:.2f}x the cells)", "",
           "| Model | SkipStack silicon (mm2) | footprint, 8 ReRAM dies | footprint, 16 dies | min. stacks (8-high) | "
           "PRIMAL >= chiplets | PRIMAL >= mm2 (2D) | Dong footprint |", "|---|---|---|---|---|---|---|---|"]
    for key, r in rows.items():
        md.append(f"| {r['model']} | {r['silicon_mm2']:,.0f} (cells {r['cell_array_mm2']:,.0f} + periphery "
                  f"{r['periphery_mm2']:,.0f}) | {r['footprint_mm2'][8]:,.0f} | {r['footprint_mm2'][16]:,.0f} | "
                  f"{r['min_stacks'][8]} | {r['primal_min_chiplets']} | {r['primal_min_mm2']:,.0f} | "
                  f"{DONG_FOOTPRINT_MM2:.1f} + LPDDR3 |")
    (HERE / "out" / "footprint.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
