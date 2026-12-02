"""Build the SkipStack A0 poster (HTML -> PDF with headless Chromium).

Every number on the poster is read from a result file, never typed in by hand:
  sim/sky130/out/*.json   SIMULATED circuit blocks (ngspice-41, SKY130), the tile, the roll-up
  runs/summary.csv        MEASURED pruning results (SmolLM2-135M, WikiText-2)
  weight_aware_bits_*.json MEASURED weight statistics
The roll-up (rollup_raptor.json) is labelled ROLL-UP: simulated energy per operation x operation counts.
QR codes: qr_sarcslab.svg and qr_github.svg, written by make_qr.py.

Run:  python docs/poster/build_poster.py            (writes SkipStack_poster_A0.html/.pdf/_preview.png here)
"""
from __future__ import annotations

import csv
import html
import json
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = REPO / "sim" / "sky130" / "out"
CHROME = Path.home() / ".cache/ms-playwright/chromium_headless_shell-1223/chrome-headless-shell-linux64/chrome-headless-shell"


def J(name):
    return json.loads((OUT / name).read_text())


# ---------------------------------------------------------------- data
cell = J("cell.json")
col = J("column_vwl_1.8_lowG_v2.json")["configs"]["k32_blmet4:1.0"]
col8 = J("column_vwl_1.8_lowG_v2.json")["configs"]["k8_blmet4:1.0"]
wld = J("wldriver.json")["designs"]["vwl_1.8"]
shm = J("shmux_k32.json")
adc = J("adc_k32.json")
adc6 = adc["designs"]["N6_b6"]
sha = J("shiftadd_1.2V.json")
tile_full = (OUT / "tile.json").exists()
tile = J("tile.json" if tile_full else "tile_quick.json")
roll = J("rollup_raptor.json")
wab = J("weight_aware_bits_smollm2-135m_wanda_2-4_k32.json")
wl = J("tile_workload.json")
runs = {r["run"]: r for r in csv.DictReader(open(REPO / "runs" / "summary.csv"))}

ts = tile["summary"]
tr = tile["readouts"]["trimmed"]
tb = tile["readouts"]["built"]
t_exact, t_points = ts["trimmed_exact"], ts["trimmed_test_points"]
t_analog = ts["analog_err_max_units_unseen"]
pc_mV = next(iter(tr["columns"].values()))["popcount_shift_mV_per_row"]
pc_codes = pc_mV / tr["lsb_mV"]
b_exact, b_off1 = ts["built_exact"], ts["built_off_by_1"]
test_S = [s for c in tr["columns"].values() for s in c["test_S"]]
adc_inl = adc6["transfer"]["inl_max_lsb"]
adc_logic_share = adc6["energy_by_supply_pJ"]["logic"] / adc6["energy_pJ"]
lowg = cell["designs"]["vwl_1.8_lowG"]["levels_R_ohm_model"]

L = roll["levers_batch32"]
B1 = roll["best_batch_sweep"]
raptor_lb = B1["BEST k=32 | KV in our HBM, attention at the banks"]["1"]["raptor"]
steps = [  # (label, J/token at batch 1, pending accuracy check?)
    ("Start: 8 rows per conversion, 5-bit ADC shared by 8 columns",
     L["baseline (k=8, 8 cols/ADC, 8b in, dense)"]["J_per_token"], False),
    ("+ low-G cells, met4 bitline, 2:4 pruning, ADC per column",
     L["low-G + met4 + 2:4 + ADC/column"]["J_per_token"], False),
    ("+ ADC logic and shift-and-add at 1.2 V",
     L["BEST 8b: low-G+met4+2:4+ADC/col+1.2 V logic"]["J_per_token"], False),
    ("+ new clamp: 32 rows per conversion, 6-bit ADC",
     L["BEST k=32: v2 clamp + 6-bit ADC (k32)"]["J_per_token"], False),
    ("+ KV cache in our DRAM dies, attention at the banks: today",
     B1["BEST k=32 | KV in our HBM, attention at the banks"]["1"]["skipstack"]["J_per_token"], False),
    ("+ weight-aware ADC bits (SmolLM2 statistics)",
     B1["BEST k=32 + weight-aware ADC | attention at banks"]["1"]["skipstack"]["J_per_token"], True),
    ("+ 4-bit activations",
     B1["BEST k=32 + weight-aware + 4-bit | banks"]["1"]["skipstack"]["J_per_token"], True),
]
now = B1["BEST k=32 | KV in our HBM, attention at the banks"]["1"]["skipstack"]
_fp = json.loads((REPO / "sim/system/out/footprint.json").read_text())      # sim/system/footprint.py
FP8, FPP = _fp["models"]["llama-3.1-8b"], _fp["periphery"]
breakdown = now["J_breakdown"]
gain_total = steps[0][1] / steps[4][1]

hist = wab["hist_bits_0_to_7"][:7]
hist_tot = sum(wab["hist_bits_0_to_7"])

for need in ["smollm2-135m_wanda_unstructured_s50", "smollm2-135m_wanda_2-4", "smollm2-135m_magnitude_unstructured_s50",
             "smollm2-135m_wanda_block32_s50", "smollm2-135m_wanda_unstructured_s30", "smollm2-135m_wanda_unstructured_s80"]:
    assert need in runs, need
R = lambda run, k: float(runs[run][k])


def f(x, d=2):
    return f"{x:.{d}f}"


def ppl(x):
    return f"{x/1e6:.1f} M" if x >= 1e6 else (f"{x:,.0f}" if x >= 1000 else f"{x:.1f}")


E = html.escape


# ---------------------------------------------------------------- SVG helpers (units: mm)
def text(x, y, lines, size=8, weight=400, fill="var(--ink)", anchor="start", lh=1.22, style=""):
    if isinstance(lines, str):
        lines = [lines]
    out = [f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}" {style}>']
    for i, ln in enumerate(lines):
        out.append(f'<tspan x="{x}" dy="{0 if i == 0 else size * lh:.2f}">{ln}</tspan>')
    out.append("</text>")
    return "".join(out)


def badge(cx, cy, n, fill="var(--navy)", r=4.6):
    return (f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{fill}"/>'
            f'<text x="{cx}" y="{cy + 2.5}" font-size="7" font-weight="700" fill="#fff" text-anchor="middle">{n}</text>')


def arrow(x1, y1, x2, y2, color="var(--navy)", w=1.1):
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{w}" marker-end="url(#ah)"/>'


def mask_rects(levels, x0, y0, cell, shades):
    out = []
    for r, row in enumerate(levels):
        for c, v in enumerate(row):
            if v:
                out.append(f'<rect x="{x0 + c * cell:.2f}" y="{y0 + r * cell:.2f}" width="{cell:.2f}" height="{cell:.2f}" fill="{shades[v]}"/>')
    return "".join(out)


# ---------------------------------------------------------------- QR codes (made once by make_qr.py)
def qr(name):
    return (HERE / name).read_text().replace('class="segno"', 'class="qr"', 1)


# ---------------------------------------------------------------- architecture diagram
CIM, DRAM, LOGIC = "#b3245f", "#3451b2", "#4a5068"
A = ['<svg class="arch" viewBox="0 0 785 268" xmlns="http://www.w3.org/2000/svg">',
     '<defs><marker id="ah" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">'
     '<path d="M0,0 L10,5 L0,10 z" fill="context-stroke"/></marker>'
     '<pattern id="hatch" width="2.4" height="2.4" patternTransform="rotate(45)" patternUnits="userSpaceOnUse">'
     '<rect width="2.4" height="2.4" fill="#fff"/><line x1="0" y1="0" x2="0" y2="2.4" stroke="#3451b2" stroke-width="1.1"/></pattern></defs>']

# panel 1: the stack
A.append(text(0, 9, "1 · The stack, like an HBM", 10.5, 700, "var(--navy)"))
FX, FW, DX, DY = 30, 100, 22, 11


def slab(y, h, front, side, stroke, top=None, label=None):
    s = [f'<rect x="{FX}" y="{y}" width="{FW}" height="{h}" fill="{front}" stroke="{stroke}" stroke-width=".7"/>',
         f'<polygon points="{FX + FW},{y} {FX + FW + DX},{y - DY} {FX + FW + DX},{y + h - DY} {FX + FW},{y + h}" fill="{side}" stroke="{stroke}" stroke-width=".7"/>']
    if top:
        s.append(f'<polygon points="{FX},{y} {FX + DX},{y - DY} {FX + FW + DX},{y - DY} {FX + FW},{y}" fill="{top}" stroke="{stroke}" stroke-width=".7"/>')
    if label:
        s.append(text(FX + FW / 2, y + h / 2 + 2.3, label, 6.6, 600, stroke, "middle"))
    return "".join(s)


cim_y = [36, 48, 60, 72]
dram_y = [90, 102, 114, 126]
logic_y, logic_h = 143, 17
for i, y in enumerate(cim_y):
    A.append(slab(y, 10, "#f8e1eb", "#e8b2c9", CIM, top="#fcedf3" if i == 0 else None,
                  label="ReRAM crossbar die" if i == 0 else None))
for i, y in enumerate(dram_y):
    A.append(slab(y, 10, "#dfe5f8", "#b7c4ee", DRAM, label="DRAM die" if i == 0 else None))
A.append(slab(logic_y, logic_h, "#dcdee6", "#babecb", LOGIC, label="Logic die"))
A.append(f'<rect x="14" y="{logic_y + logic_h + 4}" width="{FW + DX + 30}" height="6" fill="#eceef2" stroke="#8a90a2" stroke-width=".6"/>')
A.append(text(14 + (FW + DX + 30) / 2, logic_y + logic_h + 8.6, "interposer: to the host and other stacks", 5.6, 500, "#626a80", "middle"))
for x in (50, 80, 110):     # TSVs
    A.append(f'<line x1="{x}" y1="{cim_y[1] - 1}" x2="{x}" y2="{logic_y}" stroke="#1c2040" stroke-width=".8" stroke-dasharray="2.2 1.4" opacity=".55"/>')
# data movement on the left of the stack
A.append(arrow(10, logic_y + 6, 10, cim_y[0] + 8, CIM, 1.3))
A.append(badge(10, 108, 1, LOGIC))
A.append(arrow(21, cim_y[-1] + 8, 21, logic_y + 2, LOGIC, 1.3))
A.append(badge(21, 66, 5, LOGIC))
# labels with brackets
BX = FX + FW + DX + 6


def bracket(y1, y2, color):
    return f'<path d="M{BX},{y1} h3 V{y2} h-3" fill="none" stroke="{color}" stroke-width=".9"/>'


A.append(bracket(cim_y[0] - DY, cim_y[-1] + 10 - DY, CIM))
A.append(text(BX + 7, cim_y[0] + 1, ["<tspan font-weight='700' fill='#b3245f'>Analog CIM dies</tspan>", "pruned 8-bit weights,", "programmed once,", "never moved"], 7.6))
A.append(bracket(dram_y[0] - DY, dram_y[-1] + 10 - DY, DRAM))
A.append(text(BX + 7, dram_y[0] + 3, ["<tspan font-weight='700' fill='#3451b2'>DRAM dies at the base</tspan>", "KV cache; attention", "runs near the banks"], 7.6))
A.append(bracket(logic_y - DY, logic_y + logic_h - DY, LOGIC))
A.append(text(BX + 7, logic_y - 1, ["<tspan font-weight='700' fill='#4a5068'>Base logic die</tspan>", "control, accumulation,", "norms, softmax, I/O"], 7.6))
A.append(text(0, 182, ["TSVs and hybrid bonds (dashed) link the dies.", "Numbered arrows: the decode steps below."], 6.8, 400, "#626a80"))

# panel 2: one tile, the real simulated array
P2 = 268
A.append(text(P2, 9, "2 · One CIM tile, 128 × 128 cells", 10.5, 700, "var(--navy)"))
AX, AY = P2 + 20, 24
lev = wl["slices"]["n1"]
A.append(f'<rect x="{AX}" y="{AY}" width="128" height="128" fill="#f6f7fa" stroke="#8a90a2" stroke-width=".6"/>')
A.append(mask_rects(lev, AX, AY, 1.0, {1: "#e7a8c3", 2: "#cc5c8d", 3: "#9b1d52"}))
A.append(f'<rect x="{AX - .6}" y="{AY - .6}" width="129.2" height="33.2" fill="none" stroke="{CIM}" stroke-width="1.4"/>')
A.append(f'<rect x="{P2 + 2}" y="{AY}" width="13" height="128" fill="#e3e6ef" stroke="#8a90a2" stroke-width=".6"/>')
A.append(f'<text transform="translate({P2 + 10.6},{AY + 64}) rotate(-90)" font-size="6.4" font-weight="600" fill="#4a5068" text-anchor="middle">wordline drivers · 1 input bit per pass</text>')
A.append(f'<rect x="{AX}" y="{AY + 132}" width="128" height="12" fill="#e3e6ef" stroke="#8a90a2" stroke-width=".6"/>')
A.append(text(AX + 64, AY + 140, "128 column readouts, one ADC each", 6.4, 600, "#4a5068", "middle"))
RX = AX + 136
A.append(text(RX, AY + 4, ["<tspan font-weight='700' fill='#b3245f'>Operation unit</tspan>", "32 rows driven", "together (outlined)"], 7.2))
A.append(text(RX, AY + 37, ["<tspan font-weight='700'>Cells</tspan>", "1T1R, 2 bits each", "8-bit weight = 4 slices,", "+ and − arrays"], 7.2))
A.append(text(RX, AY + 78, ["<tspan font-weight='700'>2:4 pruning</tspan>", "≤ 16 nonzero cells per", "column per pass, so a", "sum is ≤ 48: 6 bits"], 7.2))
# 1T1R cell symbol
CXs, CYs = RX + 74, AY + 132
A.append(f'<g stroke="#1c2040" stroke-width=".8" fill="none">'
         f'<line x1="{CXs}" y1="{CYs - 16}" x2="{CXs}" y2="{CYs - 11}"/>'
         f'<rect x="{CXs - 2.6}" y="{CYs - 11}" width="5.2" height="9" fill="#f3c6d9"/>'
         f'<line x1="{CXs}" y1="{CYs - 2}" x2="{CXs}" y2="{CYs + 1}"/><line x1="{CXs}" y1="{CYs + 1}" x2="{CXs - 5}" y2="{CYs + 1}"/>'
         f'<line x1="{CXs - 5}" y1="{CYs - 0.5}" x2="{CXs - 5}" y2="{CYs + 9.5}"/><line x1="{CXs - 7}" y1="{CYs + 0.5}" x2="{CXs - 7}" y2="{CYs + 8.5}"/>'
         f'<line x1="{CXs - 7}" y1="{CYs + 4.5}" x2="{CXs - 15}" y2="{CYs + 4.5}"/>'
         f'<line x1="{CXs - 5}" y1="{CYs + 8}" x2="{CXs}" y2="{CYs + 8}"/><line x1="{CXs}" y1="{CYs + 8}" x2="{CXs}" y2="{CYs + 13}"/></g>')
A.append(text(CXs + 3, CYs - 13, "BL", 5.6, 600, "#4a5068"))
A.append(text(CXs + 4, CYs - 4.5, "ReRAM", 5.6, 600, CIM))
A.append(text(CXs - 15, CYs + 2.5, "WL", 5.6, 600, "#4a5068"))
A.append(text(CXs + 3, CYs + 13, "SL", 5.6, 600, "#4a5068"))
A.append(text(RX, CYs - 8, ["1T1R cell:", "SKY130 NMOS", "+ ReRAM model"], 6.6, 400, "#626a80"))
A.append(text(P2, 182, ["Drawn from the simulated array: real 2:4-pruned SmolLM2-135M",
                        "weights, one 2-bit slice, 1 mm per cell, darker = higher conductance."], 6.8, 400, "#626a80"))

# panel 3: the column chain
P3 = 536
A.append(text(P3, 9, "3 · One column, block by block", 10.5, 700, "var(--navy)"))
chain = [(3, "Wordline driver", "1.8 V pulse for each input bit"),
         (1, "32 active 1T1R cells", "currents add on the bitline"),
         (2, "Clamp + integrator", f"C<tspan baseline-shift='sub' font-size='4.6'>int</tspan> = {col['C_int_fF']:.0f} fF, 0.5 V swing"),
         (4, "Sample and hold", f"{shm['C_sh_fF']:.0f} fF; frees the column"),
         (5, "6-bit SAR ADC", f"one per column, {adc6['conversion_time_ns']:.0f} ns"),
         (6, "Shift-and-add", f"{sha['bits']}-bit; input bit b weighted by 2<tspan baseline-shift='super' font-size='4.6'>b</tspan>")]
BXc, BW, BH, GAP = P3 + 14, 150, 19, 7.4
for i, (n, t1, t2) in enumerate(chain):
    y = 18 + i * (BH + GAP)
    fill = "#fcedf3" if n in (1, 2) else "#f1f3f8"
    A.append(f'<rect x="{BXc}" y="{y}" width="{BW}" height="{BH}" rx="2" fill="{fill}" stroke="#9aa0b4" stroke-width=".6"/>')
    A.append(badge(P3 + 5, y + BH / 2, n))
    A.append(text(BXc + 5, y + 8, t1, 7.6, 700))
    A.append(text(BXc + 5, y + 15.6, t2, 6.6, 400, "#4a5068"))
    if i < len(chain) - 1:
        A.append(arrow(BXc + BW / 2, y + BH + .4, BXc + BW / 2, y + BH + GAP - .6, "#4a5068", .9))
yb, ye = 18, 18 + 6 * (BH + GAP) - GAP
A.append(f'<path d="M{BXc + BW + 5},{yb} h3 V{ye} h-3" fill="none" stroke="#1c2040" stroke-width=".9"/>')
A.append(badge(BXc + BW + 15, (yb + ye) / 2 - 22, 7))
A.append(text(BXc + BW + 11, (yb + ye) / 2 - 10, ["Block 7:", "the whole", "tile in one", "netlist,", "128 columns", "loaded"], 6.6, 400, "#4a5068"))
A.append(text(P3, 182, ["Circled numbers: circuit blocks 1–7, each simulated in ngspice.",
                        "An 8-bit input takes 8 passes, one per bit."], 6.8, 400, "#626a80"))

# flow strip
A.append(text(0, 202, "One decode step through one layer", 10.5, 700, "var(--navy)"))
flow = [(1, "Logic die", LOGIC, "Broadcast the input", ["The layer input goes up the", "TSVs, one bit-plane per pass."]),
        (2, "CIM dies", CIM, "Project in place", ["Tiles compute Q, K and V;", "each conversion sums 32 rows."]),
        (3, "DRAM dies", DRAM, "Attend at the KV cache", ["New K and V are appended;", "attention reads the whole", "cache near the banks."]),
        (4, "CIM dies", CIM, "Output projection, MLP", ["The attention result goes", "back up for the O projection", "and the MLP."]),
        (5, "Logic die", LOGIC, "Add up, next layer", ["Tile partial sums are added,", "norms applied; the next", "layer starts."])]
FWb, FG = 143, 17.5
for i, (n, where, colr, title, body) in enumerate(flow):
    x = i * (FWb + FG)
    Y0 = 208
    A.append(f'<rect x="{x}" y="{Y0}" width="{FWb}" height="59" rx="2.5" fill="#fff" stroke="{colr}" stroke-width=".9"/>')
    A.append(f'<path d="M{x},{Y0 + 11} V{Y0 + 2.5} a2.5,2.5 0 0 1 2.5,-2.5 H{x + FWb - 2.5} a2.5,2.5 0 0 1 2.5,2.5 V{Y0 + 11} z" fill="{colr}"/>')
    A.append(text(x + 5, Y0 + 8, where.upper(), 6.2, 700, "#fff", style='letter-spacing="0.6"'))
    A.append(badge(x + 9, Y0 + 20, n, colr, 5.2))
    A.append(text(x + 18, Y0 + 22.8, title, 8.2, 700))
    A.append(text(x + 5, Y0 + 34, body, 7.4, 400, "var(--ink)"))
    if i < len(flow) - 1:
        A.append(arrow(x + FWb + 2, Y0 + 32, x + FWb + FG - 2, Y0 + 32, "#4a5068", 1.3))
A.append("</svg>")
arch = "".join(A)


# ---------------------------------------------------------------- charts (single hue; texture marks the pending steps)
def energy_chart():
    W, row, barh = 248, 16.4, 6.2
    xmax, pw = 2.95, 205
    top = 12
    H = top + row * len(steps) + 1
    s = [f'<svg class="chart" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">',
         '<defs><pattern id="hatch2" width="2.2" height="2.2" patternTransform="rotate(45)" patternUnits="userSpaceOnUse">'
         '<rect width="2.2" height="2.2" fill="#dfe5f8"/><line x1="0" y1="0" x2="0" y2="2.2" stroke="#3451b2" stroke-width="1"/></pattern></defs>']
    sx = lambda v: v / xmax * pw
    rx = sx(raptor_lb["J_per_token_lower_bound"])
    for i, (label, v, pend) in enumerate(steps):
        y = top + i * row
        s.append(text(0, y + 5.8, E(label), 7.0, 700 if i == 4 else 400, "var(--ink)"))
        fill = "url(#hatch2)" if pend else ("#3451b2" if i == 4 else "#8fa1dd")
        s.append(f'<rect x="0" y="{y + 7.6}" width="{sx(v):.2f}" height="{barh}" rx="1" fill="{fill}" stroke="{"#3451b2" if pend else "none"}" stroke-width=".5"/>')
        s.append(text(max(sx(v), rx) + 2.4, y + 7.6 + barh - 1.2, f"{v:.2f}", 7.2, 700, "var(--ink)"))
        s.append(f'<line x1="{rx}" y1="{y + 6.6}" x2="{rx}" y2="{y + 7.6 + barh + 1}" stroke="#b3245f" stroke-width="1.1"/>')
    s.append(text(0, 6.4, f"<tspan fill='#b3245f' font-weight='700'>|</tspan> Raptor, DRAM weight reads only, batch 1: "
                          f"<tspan font-weight='700'>{raptor_lb['J_per_token_lower_bound']:.2f} J</tspan>", 6.8, 400, "#b3245f"))
    s.append("</svg>")
    return "".join(s)


def breakdown_chart():
    names = [("adc", "ADC"), ("column", "Column (cells + clamp)"), ("shift_add", "Shift-and-add"),
             ("wordline", "Wordlines"), ("sample_hold", "Sample and hold"), ("kv_dram", "KV cache in DRAM")]
    tot = sum(breakdown.values())
    W, row = 248, 9.2
    H = row * len(names) + 1
    s = [f'<svg class="chart" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">']
    for i, (k, nm) in enumerate(names):
        v = breakdown[k]
        y = i * row
        s.append(text(0, y + 6.8, nm, 7.0, 400))
        w = v / tot * 140
        s.append(f'<rect x="82" y="{y + 1.6}" width="{max(w, .6):.2f}" height="6.2" rx="1" fill="{"#3451b2" if k == "adc" else "#8fa1dd"}"/>')
        s.append(text(82 + w + 2.2, y + 6.8, f"{v * 1e3:.0f} mJ · {v / tot * 100:.0f} %", 7.0, 600))
    s.append("</svg>")
    return "".join(s)


def bits_chart():
    W, H, bw, gap, base = 248, 78, 26, 7.5, 62
    mx = max(hist) / hist_tot
    s = [f'<svg class="chart" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">']
    for b, n in enumerate(hist):
        p = n / hist_tot
        h = p / mx * 48
        x = 8 + b * (bw + gap)
        s.append(f'<rect x="{x}" y="{base - h:.2f}" width="{bw}" height="{max(h, .5):.2f}" rx="1" fill="{"#b3245f" if b == 0 else "#3451b2"}"/>')
        s.append(text(x + bw / 2, base - h - 2, f"{p * 100:.1f} %" if p >= .001 else "&lt;0.1 %", 6.6, 600, "var(--ink)", "middle"))
        s.append(text(x + bw / 2, base + 7, str(b), 7, 600, "var(--ink)", "middle"))
    s.append(f'<line x1="4" y1="{base}" x2="{W - 4}" y2="{base}" stroke="#9aa0b4" stroke-width=".6"/>')
    s.append(text(W / 2, base + 15, "ADC bits needed (0 = conversion skipped)", 6.6, 400, "#626a80", "middle"))
    s.append("</svg>")
    return "".join(s)


# ---------------------------------------------------------------- page
tile_note = (f"{t_points} outputs = {t_points // 16} unseen passes × 16 columns, column sums {min(test_S)}–{max(test_S)}, "
             f"after calibration on {len(tile['passes']) - ts['test_passes']} other passes; the ADC enters as its simulated transfer curve" if tile_full else f"{t_points} test outputs (quick run)")

page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>SkipStack poster</title>
<style>
@font-face{{font-family:Fira;src:url(fonts/FiraSans-Light.ttf);font-weight:300}}
@font-face{{font-family:Fira;src:url(fonts/FiraSans-Regular.ttf);font-weight:400}}
@font-face{{font-family:Fira;src:url(fonts/FiraSans-Italic.ttf);font-weight:400;font-style:italic}}
@font-face{{font-family:Fira;src:url(fonts/FiraSans-Medium.ttf);font-weight:500}}
@font-face{{font-family:Fira;src:url(fonts/FiraSans-SemiBold.ttf);font-weight:600}}
@font-face{{font-family:Fira;src:url(fonts/FiraSans-Bold.ttf);font-weight:700}}
@font-face{{font-family:Fira;src:url(fonts/FiraSans-ExtraBold.ttf);font-weight:800}}
@font-face{{font-family:Fira;src:url(fonts/FiraSans-Black.ttf);font-weight:900}}
@page{{size:841mm 1189mm;margin:0}}
:root{{--navy:#1c2040;--ink:#1f2433;--mute:#5d6479;--line:#d5d9e3;--soft:#f2f4f8;--mag:#b3245f;--magsoft:#fbedf3;
      --blue:#3451b2;--bluesoft:#e9edfa;--logic:#4a5068}}
*{{box-sizing:border-box}}
html,body{{margin:0;padding:0}}
body{{width:841mm;height:1189mm;overflow:hidden;font-family:Fira,sans-serif;color:var(--ink);font-size:27pt;line-height:1.3;
     background:#fff;-webkit-print-color-adjust:exact;print-color-adjust:exact;display:flex;flex-direction:column}}
svg text{{font-family:Fira,sans-serif}}
b,strong{{font-weight:600}}
header{{background:var(--navy);color:#fff;padding:12mm 28mm 11mm;display:grid;grid-template-columns:1fr 150mm 148mm;gap:12mm;align-items:center}}
h1{{font-size:196pt;font-weight:900;line-height:.9;margin:0 0 3mm;letter-spacing:-.02em}}
.sub{{font-size:42pt;font-weight:300;line-height:1.12;margin:0 0 6mm;color:#dfe2f0}}
.who{{font-size:36pt;font-weight:700;margin:0}}
.aff{{font-size:28pt;font-weight:300;color:#c9cde0;margin:1mm 0 0}}
.status{{display:inline-block;margin-top:4mm;font-size:22pt;font-weight:600;letter-spacing:.08em;text-transform:uppercase;color:#f3b7d0;border:.5mm solid #f3b7d0;border-radius:2mm;padding:1.2mm 4mm}}
.labs{{display:flex;flex-direction:column;gap:8mm}}
.lab{{border-left:1.6mm solid #f06aa5;padding:1mm 0 1mm 6mm}}
.lab b{{display:block;font-size:44pt;font-weight:800;line-height:1.05;color:#fff}}
.lab span{{display:block;font-size:23pt;font-weight:300;line-height:1.22;color:#d3d6e6;margin-top:1.5mm}}
.qrs{{display:grid;grid-template-columns:1fr 1fr;gap:6mm}}
.qrt{{background:#fff;border-radius:3mm;padding:7mm 7mm 4.5mm;color:var(--ink);text-align:left}}
.qrt .qr{{width:100%;display:block}}
.qrt b{{display:block;font-size:22pt;font-weight:800;color:var(--navy);margin-top:3mm;line-height:1.1}}
.qrt span{{display:block;font-size:15pt;color:var(--mute);line-height:1.2;margin-top:1mm}}
main{{padding:0 28mm 14mm;flex:1;display:flex;flex-direction:column;justify-content:space-between}}
.intro{{display:grid;grid-template-columns:0.86fr 1.14fr;gap:20mm;padding:8mm 0 7mm;border-bottom:.5mm solid var(--line)}}
.intro p{{margin:0;font-size:26.5pt;line-height:1.3}}
.intro .prob{{color:var(--mute)}}
.intro .prob b{{color:var(--ink)}}
.nums{{display:grid;grid-template-columns:repeat(4,1fr);gap:16mm;padding:6mm 0 2mm}}
.num .v{{font-size:108pt;font-weight:900;color:var(--mag);line-height:1;letter-spacing:-.01em}}
.num .v small{{font-size:58pt;font-weight:800}}
.num p{{margin:2mm 0 0;font-size:24pt;line-height:1.28}}
.ev{{display:inline-block;font-size:15.5pt;font-weight:700;letter-spacing:.07em;padding:.7mm 2.4mm;border-radius:1.4mm;text-transform:uppercase;vertical-align:.25em;margin-right:2mm;white-space:nowrap}}
.ev.sim{{background:#e3e9fb;color:#263f97}}
.ev.meas{{background:#ddf0e4;color:#1d6439}}
.ev.pub{{background:#e9ebf0;color:#454b5e}}
.ev.roll{{background:#fbefd9;color:#7d4a00}}
.foot{{font-size:19pt;color:var(--mute);padding:2mm 0 6mm;border-bottom:.5mm solid var(--line)}}
h2{{font-size:42pt;font-weight:800;color:var(--navy);margin:0 0 3mm;line-height:1.1}}
h3{{font-size:31pt;font-weight:700;color:var(--navy);margin:5mm 0 2mm;line-height:1.15}}
.archsec{{padding:7mm 0 4mm;border-bottom:.5mm solid var(--line)}}
.arch{{width:785mm;height:268mm;display:block}}
.cols{{display:grid;grid-template-columns:repeat(3,1fr);gap:20mm;padding:7mm 0 5mm;border-bottom:.5mm solid var(--line)}}
.cols p{{margin:0 0 2.5mm;font-size:23pt;line-height:1.28}}
.cap{{font-size:19.5pt;color:var(--mute);line-height:1.28;margin:1.5mm 0 3mm}}
.chart{{width:100%;display:block}}
table{{border-collapse:collapse;width:100%;font-size:21pt;line-height:1.22}}
td,th{{padding:1.5mm 2mm;vertical-align:top;text-align:left;border-bottom:.35mm solid var(--line)}}
th{{font-size:18pt;font-weight:600;color:var(--mute);text-transform:uppercase;letter-spacing:.05em;border-bottom:.5mm solid var(--navy)}}
td.n{{font-weight:800;color:var(--navy);width:9mm;text-align:center}}
td.r{{text-align:right;white-space:nowrap}}
tr.hl td{{font-weight:700;color:var(--mag)}}
.box{{background:var(--magsoft);border-left:2mm solid var(--mag);padding:4mm 6mm 4mm;margin-top:4mm}}
.box .v{{font-size:72pt;font-weight:900;color:var(--mag);line-height:1}}
.box .v small{{font-size:34pt;font-weight:700}}
.box p{{margin:1.5mm 0 0 !important;font-size:22pt !important}}
.neg{{font-size:21pt;line-height:1.28;margin:0;padding-left:6mm}}
.neg li{{margin:0 0 1.4mm}}
.bottom{{display:grid;grid-template-columns:1.45fr 1fr;gap:18mm;padding:5mm 0 0}}
.agentic{{background:var(--navy);color:#fff;border-radius:3mm;padding:6mm 9mm 5mm}}
.agentic h2{{color:#fff}}
.agentic .two{{display:grid;grid-template-columns:1fr 1fr;gap:9mm}}
.agentic h3{{color:#f3b7d0;margin-top:1mm}}
.agentic p{{font-size:22pt;line-height:1.3;margin:0 0 2.5mm;color:#e6e8f2}}
.bottom ul{{margin:0;padding-left:6mm;font-size:21.5pt;line-height:1.28}}
.bottom li{{margin:0 0 2mm}}
.small{{font-size:20pt;line-height:1.3;color:var(--mute);margin:0 0 3mm}}
</style></head>
<body>
<header>
  <div>
    <h1>SkipStack</h1>
    <p class="sub">Analog ReRAM compute-in-memory inside an<br>HBM-style 3D stack for pruned-LLM decoding</p>
    <p class="who">Rajatabha Chakraborty</p>
    <p class="aff">International Institute of Information Technology, Hyderabad</p>
    <span class="status">Ongoing work</span>
  </div>
  <div class="labs">
    <div class="lab"><b>CVEST</b><span>Centre for VLSI and Embedded Systems Technology</span></div>
    <div class="lab"><b>SARCS Lab</b><span>Sustainable, Advanced and Robust Computing Systems</span></div>
  </div>
  <div class="qrs">
    <div class="qrt">{qr("qr_github.svg")}<b>Project code</b><span>github.com/<wbr>RAJATABHA2201/<wbr><span style="display:inline;white-space:nowrap">skip-stack</span></span></div>
    <div class="qrt">{qr("qr_sarcslab.svg")}<b>SARCS Lab</b><span>sarcslab.org</span></div>
  </div>
</header>
<main>
<section class="intro">
  <p class="prob">To generate one token, a large LLM at batch 1 reads <b>every weight</b> from memory.
  Even Raptor (ISCA 2026), a 3D-stacked DRAM accelerator measured in silicon at <b>0.376 pJ per bit</b>,
  spends <b>{raptor_lb['J_weights']:.2f} J per token</b> just reading the 8-bit weights of Llama-3.1-70B.</p>
  <p>SkipStack does the matrix–vector products <b>where the weights are stored</b>. Pruned weights are programmed once into
  analog ReRAM crossbar dies stacked with the DRAM dies of an HBM-style stack; the DRAM dies at the base hold the
  <b>KV cache</b> and run attention near the banks. <b>Aim: lower energy per token than Raptor at batch-1 decode,
  shown by circuit simulation rather than by models.</b></p>
</section>

<section class="nums">
  <div class="num"><div class="v">32<small> rows</small></div>
    <p>summed per ADC conversion, 4× the 8 we started with; column error ≤ {col['error_after_column_cal_popcount_max_lsb']:.2f} LSB after calibration</p>
    <span class="ev sim">simulated</span></div>
  <div class="num"><div class="v">{t_exact}<small>/{t_points}</small></div>
    <p>outputs read back exactly on unseen inputs, in a full 128 × 128 tile with real weights, wordline RC, IR drop and S&amp;H</p>
    <span class="ev sim">simulated</span></div>
  <div class="num"><div class="v">{adc6['energy_pJ']:.2f}<small> pJ</small></div>
    <p>per 6-bit SAR conversion; {adc6['codes_wrong']} wrong codes in {adc6['conversions_checked']}, INL ≤ {adc_inl:.2f} LSB</p>
    <span class="ev sim">simulated</span></div>
  <div class="num"><div class="v">{gain_total:.1f}<small>×</small></div>
    <p>less energy per token from our circuit changes so far: {steps[0][1]:.2f} → {steps[3][1]:.2f} J (Llama-3.1-70B, 130 nm)</p>
    <span class="ev roll">roll-up</span></div>
</section>
<div class="foot"><span class="ev sim">simulated</span> ngspice-41, SkyWater SKY130 (130 nm) PDK, typical corner, 27 °C; device noise and mismatch not yet included.
&nbsp; <span class="ev meas">measured</span> run on real checkpoints and masks. &nbsp; <span class="ev pub">published</span> from the paper.
&nbsp; <span class="ev roll">roll-up</span> simulated energy per operation × the workload's operation counts.
&nbsp; Tools: ngspice, SkyWater SKY130 open PDK, PyTorch, Hugging Face Transformers, Wanda.</div>

<section class="archsec">
  <h2>Architecture: weights stay in the arrays, the KV cache sits at the base</h2>
  {arch}
</section>

<section class="cols">
  <div>
    <h2>Seven circuit blocks</h2>
    <p class="cap">Each block is simulated on its own, then all together in one tile. <span class="ev sim">simulated</span></p>
    <table>
      <tr><th></th><th>Block</th><th>Result</th></tr>
      <tr><td class="n">1</td><td>1T1R cell</td><td>{cell['cell_area_um2']:.2f} µm²; 4 levels, {min(lowg) / 1e6:.2f}–{max(lowg) / 1e6:.1f} MΩ</td></tr>
      <tr><td class="n">2</td><td>Column + clamp</td><td>32 rows; ≤ {col['error_after_column_cal_popcount_max_lsb']:.2f} LSB; {col['energy_random_near_pJ']:.2f} pJ per read</td></tr>
      <tr><td class="n">3</td><td>Wordline driver</td><td>{wld['energy_per_pulse_pJ']:.2f} pJ per pulse; {wld['delay_to_99pct_ns']:.2f} ns to 99 %</td></tr>
      <tr><td class="n">4</td><td>Sample and hold</td><td>INL {shm['sample_inl_max_lsb']:.2f} LSB; {shm['energy_per_column_sample_pJ']:.3f} pJ</td></tr>
      <tr><td class="n">5</td><td>6-bit SAR ADC</td><td>{adc6['energy_pJ']:.2f} pJ, {adc6['conversion_time_ns']:.0f} ns; INL {adc_inl:.2f} LSB</td></tr>
      <tr><td class="n">6</td><td>Shift-and-add</td><td>{sha['energy_per_accumulate_pJ']:.2f} pJ at 1.2 V; {sha['cycles_wrong']}/{sha['cycles_checked']} wrong</td></tr>
      <tr class="hl"><td class="n">7</td><td>Full tile</td><td>{t_exact}/{t_points} exact; analog error ≤ {t_analog:.2f} units</td></tr>
    </table>
    <p class="cap">Block 7: {tile_note}.</p>
    <div class="box"><div class="v">{b_exact}<small>/{t_points}</small> → {t_exact}<small>/{t_points}</small></div>
      <p>Each driven row adds a fixed charge of {pc_codes:.2f} ADC codes, which pushes integer sums off the code centres:
      as built, {b_off1} outputs came out one off. Shifting the ADC's top reference by {pc_codes:.2f} codes × the rows driven
      (known before the conversion) and trimming V<sub>RP</sub> makes every output exact.</p></div>
    <h3>What did not work</h3>
    <ul class="neg">
      <li>An 8:1 column mux before the ADC: INL {shm['through_mux_inl_max_lsb']:.2f} LSB, so one ADC per column.</li>
      <li>Clock-gating the SAR logic used more energy, not less.</li>
      <li>A matched bleed current in the clamp made it less linear, not more.</li>
    </ul>
  </div>

  <div>
    <h2>Energy per token</h2>
    <p class="cap">Change by change. Llama-3.1-70B, batch 1, 4K context, 8-bit weights, J per token. <span class="ev roll">roll-up</span> <span class="ev pub">published</span></p>
    {energy_chart()}
    <p class="cap">Hatched: accuracy not yet checked at 70B. Raptor line: its silicon-measured pJ/bit × 70 GB of weights,
    with no logic, SRAM or static power: the hardest target.</p>
    <p>With 8-bit activations we are at <b>{now['J_per_token'] / raptor_lb['J_per_token_lower_bound']:.1f}×</b> Raptor's
    DRAM-only bound. The two hatched steps would take us below it, if accuracy holds. Time per token at batch 1:
    {now['tpot_ms']:.2f} ms, against {raptor_lb['tpot_ms']:.2f} ms for Raptor on {raptor_lb['cards']} cards (its own simulation).</p>
    <h3>Where the {now['J_per_token']:.2f} J goes</h3>
    {breakdown_chart()}
    <p class="cap">The ADC is the next target: {adc_logic_share * 100:.0f} % of its energy is in the standard-cell SAR logic.</p>
  </div>

  <div>
    <h2>Pruned LLMs on crossbars</h2>
    <p class="cap">SmolLM2-135M, one-shot pruning, WikiText-2 perplexity. <span class="ev meas">measured</span></p>
    <table>
      <tr><th>Pruning, sparsity</th><th class="r">Perplexity</th></tr>
      <tr><td>Wanda, unstructured, 30 %</td><td class="r">{ppl(R('smollm2-135m_wanda_unstructured_s30', 'ppl'))}</td></tr>
      <tr><td>Wanda, unstructured, 50 %</td><td class="r">{ppl(R('smollm2-135m_wanda_unstructured_s50', 'ppl'))}</td></tr>
      <tr><td>Wanda, 2:4 (50 %)</td><td class="r">{ppl(R('smollm2-135m_wanda_2-4', 'ppl'))}</td></tr>
      <tr><td>Magnitude, unstructured, 50 %</td><td class="r">{ppl(R('smollm2-135m_magnitude_unstructured_s50', 'ppl'))}</td></tr>
      <tr><td>Wanda, 32 × 32 blocks, 50 %</td><td class="r">{ppl(R('smollm2-135m_wanda_block32_s50', 'ppl'))}</td></tr>
    </table>
    <p class="cap">Blocks that would empty whole crossbar tiles break the model without retraining; 2:4 keeps it usable and bounds
    every column sum, which fixes the ADC at 6 bits.</p>
    <p><b>Masks look random at crossbar scale.</b> At 50 % Wanda, no 128 × 128 tile is empty and only
    {R('smollm2-135m_wanda_unstructured_s50', 'skip_k8_real') * 100:.1f} % of 8-row conversions see only zero weights, against
    {R('smollm2-135m_wanda_unstructured_s50', 'skip_k8_null') * 100:.1f} % for a random mask. Skipping zeros alone saves little.</p>
    <p><b>But the weights are known in advance.</b> The largest possible sum of every column pass is fixed once the weights are
    programmed, so the ADC can start at a lower bit, or skip the conversion.</p>
    {bits_chart()}
    <p class="cap">All {hist_tot / 1e6:.1f} M column conversions of the 2:4 model, 32 rows each: mean
    {wab['mean_bits_incl_skips']:.2f} bits instead of 6; {wab['skip_fraction'] * 100:.0f} % skipped. <span class="ev meas">measured</span></p>
  </div>
</section>

<section class="bottom">
  <div class="agentic">
    <h2>Next: an agentic SkipStack</h2>
    <div class="two">
      <div><h3>Hardware for AI agents</h3>
        <p>An agent comes back to the same long context after every tool call. SkipStack can keep each session's KV cache
        resident in its DRAM dies between calls, instead of recomputing the prompt.</p>
        <p>Many agent sessions share one frozen set of weights in ReRAM; per-agent LoRA adapters run digitally on the logic
        die, so the arrays are never rewritten.</p></div>
      <div><h3>AI agents for the hardware</h3>
        <p>A closed loop, as in our SparseCraft work: an LLM agent proposes changes to rows per conversion, ADC bits, clamp
        sizing and weight mapping.</p>
        <p>A change counts only after ngspice or Spectre simulates it and the tile still reads back exactly.</p></div>
    </div>
  </div>
  <div>
    <h2>Limits and next steps</h2>
    <ul>
      <li>130 nm SKY130 is a fallback node, with no device noise, mismatch or ReRAM variability yet: Cadence Spectre at 65 nm and aihwkit come next.</li>
      <li>Energy per token is a roll-up; NeuroSim and CiMLoop, calibrated on our tile, will replace it. Logic-die and static power are not yet counted.</li>
      <li>Area: Llama-3-8B needs {FP8['silicon_mm2'] / 1e6:.1f} million mm² of 130 nm ReRAM-die silicon (column circuits are {FPP['periphery_per_array_um2'] / FPP['cell_array_per_array_um2']:.1f}× the cells), a {FP8['footprint_mm2']['8']:,.0f} mm² footprint with 8 stacked dies; 8-bit Llama-3.1-70B needs {now['cells'] / 1e9:.0f} G cells.</li>
      <li>The tile test reached column sums up to {max(test_S)}; sums near the 2:4 limit of 48 need tighter per-column gain matching.</li>
    </ul>
    <h3>Acknowledgements</h3>
    <p class="small" style="color:var(--ink)">We thank <b>CVEST</b>, the Centre for VLSI and Embedded Systems Technology, and the
    <b>SARCS Lab</b>, IIIT Hyderabad.</p>
  </div>
</section>
</main>
</body></html>
"""

html_path = HERE / "SkipStack_poster_A0.html"
pdf_path = HERE / "SkipStack_poster_A0.pdf"
html_path.write_text(page)
prof = Path(os.environ.get("TMPDIR", "/tmp")) / "skipstack_poster_chrome"
subprocess.run([str(CHROME), "--no-sandbox", "--disable-gpu", "--disable-dev-shm-usage", "--no-zygote", "--single-process",
                "--no-pdf-header-footer", "--virtual-time-budget=4000", f"--user-data-dir={prof}",
                f"--print-to-pdf={pdf_path}", html_path.as_uri()],
               check=True, timeout=120, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
subprocess.run(["pdftoppm", "-r", "36", "-png", "-singlefile", str(pdf_path), str(HERE / "SkipStack_poster_A0_preview")], check=True)
print("tile:", "full" if tile_full else "quick", f"{t_exact}/{t_points}", "| pages:",
      subprocess.run(["pdfinfo", str(pdf_path)], capture_output=True, text=True).stdout.count("Pages:"))
print(pdf_path)
