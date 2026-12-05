"""SkipStack results brief (PDF, for the supervisor meeting): what was built, how each part was designed, the results,
and which paper, tool or model every number comes from. Every SkipStack number is read from the result files, so
re-running this script after new runs updates it.

Run:  ~/miniforge3/envs/docgen/bin/python docs/report/build_results_brief.py
Out:  docs/SkipStack_Results_and_Sources.pdf
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import CondPageBreak, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

REPO = Path(__file__).resolve().parents[2]
OUT_PDF = REPO / "docs" / "SkipStack_Results_and_Sources.pdf"
SKY, SYS = REPO / "sim/sky130/out", REPO / "sim/system/out"
LOGIC, PTM = REPO / "sim/logic/out", REPO / "sim/ptm65/out"
FONTS = REPO / "docs" / "poster" / "fonts"


def J(p: Path):
    return json.loads(Path(p).read_text())


# ------------------------------------------------------------------ data (all from result files)
cell = J(SKY / "cell.json")
col = J(SKY / "column_vwl_1.8_lowG_v2.json")["configs"]["k32_blmet4:1.0"]
wld = J(SKY / "wldriver.json")["designs"]["vwl_1.8"]
shm = J(SKY / "shmux_k32.json")
adc = J(SKY / "adc_k32.json")
a6 = adc["designs"]["N6_b6"]
sha = J(SKY / "shiftadd_1.2V.json")
tile = J(SKY / "tile.json")["summary"]

r65 = J(PTM / "results65_ptm.json")
b65 = J(PTM / "blocks65_ptm.json")
rp = J(SYS / "reprice65_ptm.json")
E65, E130 = rp["E65"], rp["E130"]

psum = J(LOGIC / "psum_reduce.json")
bps = J(LOGIC / "bitplane_sched.json")
spp = J(LOGIC / "sparse_prog.json")
ld_wns = float(re.search(r"worst slack max (-?[0-9.]+)", spp["ld_top_sky130hd"]["report"]).group(1))

full = J(SYS / "system_full_ndie4.json")
fullp = J(SYS / "system_full_pruned50_ndie4.json")
val = J(SYS / "workload_validation.json")
accS = J(SYS / "system_accuracy_smollm2-135m.json")
accT = J(SYS / "system_accuracy_tinyllama-1.1b-intermediate-step-1431k-3t.json")
fp = J(SYS / "footprint.json")


def W(stem: str, off: bool = False) -> dict:
    return J(SYS / f"workload_{stem}{'_nosparsity' if off else ''}.json")


w8 = W("llama-3.1-8b_fixed1024-1024")

# PRIMAL, PUBLISHED (arXiv 2601.13628): average power (Table II) and inter-token latency ITL (Table III), LoRA on Q.
# Energy per generated token, decode only = power x ITL (DERIVED), the same basis for all four rows.
PRIMAL = {("Llama-3.2-1B", "1024/1024"): (2.23, 1.708), ("Llama-3.2-1B", "2048/2048"): (2.23, 2.955),
          ("Llama-3-8B", "1024/1024"): (9.58, 5.726), ("Llama-3-8B", "2048/2048"): (9.58, 8.052)}
# Dong ISSCC'26 31.1, PUBLISHED (Fig. 31.1.6, MT-Bench, mean 454 prompt / 512 generated tokens): mJ per token, tok/s
DONG = {"LLaMA2-7B": (123.41, 17.82), "LLaMA3-8B": (151.59, 14.08)}

# ------------------------------------------------------------------ styles
for name, f in [("Sans", "FiraSans-Regular"), ("Sans-B", "FiraSans-SemiBold"), ("Sans-I", "FiraSans-Italic"),
                ("Sans-BI", "FiraSans-Bold"), ("Sans-X", "FiraSans-ExtraBold"), ("Mono", "FiraMono-Regular")]:
    pdfmetrics.registerFont(TTFont(name, str(FONTS / f"{f}.ttf")))
pdfmetrics.registerFontFamily("Sans", normal="Sans", bold="Sans-B", italic="Sans-I", boldItalic="Sans-BI")

INK, MUTED, ACCENT, RULE, SOFT = (colors.HexColor(c) for c in ("#1d2430", "#5b6472", "#1f5fa8", "#c9d1dc", "#eef2f7"))
WARN, GOOD = colors.HexColor("#fff4e0"), colors.HexColor("#e8f3ec")
S = {
    "title": ParagraphStyle("title", fontName="Sans-X", fontSize=22, leading=26, textColor=INK, spaceAfter=4),
    "subtitle": ParagraphStyle("subtitle", fontName="Sans", fontSize=10.5, leading=14.5, textColor=MUTED, spaceAfter=8),
    "h1": ParagraphStyle("h1", fontName="Sans-X", fontSize=13.5, leading=17, textColor=INK, spaceBefore=10, spaceAfter=5,
                         keepWithNext=1),
    "p": ParagraphStyle("p", fontName="Sans", fontSize=9.3, leading=13.2, textColor=INK, spaceAfter=5),
    "small": ParagraphStyle("small", fontName="Sans", fontSize=8, leading=10.8, textColor=MUTED, spaceAfter=4),
    "cell": ParagraphStyle("cell", fontName="Sans", fontSize=7.9, leading=10.2, textColor=INK),
    "cellb": ParagraphStyle("cellb", fontName="Sans-B", fontSize=7.9, leading=10.2, textColor=INK),
    "cellh": ParagraphStyle("cellh", fontName="Sans-B", fontSize=7.9, leading=10.2, textColor=ACCENT),
    "bullet": ParagraphStyle("bullet", fontName="Sans", fontSize=9.3, leading=13, textColor=INK, leftIndent=11,
                             bulletIndent=1, spaceAfter=2.5),
    "ref": ParagraphStyle("ref", fontName="Sans", fontSize=8.3, leading=11.2, textColor=INK, leftIndent=17,
                          firstLineIndent=-17, spaceAfter=3),
    "refh": ParagraphStyle("refh", fontName="Sans-B", fontSize=9.3, leading=13, textColor=ACCENT, spaceBefore=4,
                           spaceAfter=3),
}
BOX = {"note": WARN, "good": GOOD, "soft": SOFT}
LABEL_COLOUR = {"SIMULATED": "#1f5fa8", "MEASURED": "#1b7a3d", "EXACT": "#1b7a3d", "PUBLISHED": "#8a4b00",
                "DERIVED": "#8a4b00"}
story: list = []


def tag(kind: str) -> str:
    return f'<font name="Sans-B" size="7" color="{LABEL_COLOUR[kind]}">[{kind}]</font>'


def h1(t: str) -> None:
    story.append(Paragraph(t, S["h1"]))


def p(t: str, style: str = "p", keep: bool = False) -> None:
    st = ParagraphStyle(style + "k", parent=S[style], keepWithNext=1) if keep else S[style]
    story.append(Paragraph(t, st))


def bullets(items) -> None:
    for t in items:
        story.append(Paragraph(t, S["bullet"], bulletText="•"))


def box(t: str, kind: str = "note") -> None:
    st = ParagraphStyle("box", parent=S["p"], backColor=BOX[kind], borderPadding=(6, 7, 6, 7), leftIndent=7,
                        rightIndent=7, spaceBefore=4, spaceAfter=10)
    story.append(Paragraph(t, st))


def table(head, rows, widths, first_bold=True, keep=True) -> None:
    data = [[Paragraph(h, S["cellh"]) for h in head]]
    data += [[Paragraph(str(c), S["cellb"] if (first_bold and j == 0) else S["cell"]) for j, c in enumerate(r)]
             for r in rows]
    t = Table(data, colWidths=[w * mm for w in widths], repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), SOFT), ("LINEBELOW", (0, 0), (-1, 0), 0.8, ACCENT),
        ("LINEBELOW", (0, 1), (-1, -1), 0.3, RULE), ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3.5), ("RIGHTPADDING", (0, 0), (-1, -1), 3.5),
        ("TOPPADDING", (0, 0), (-1, -1), 2.6), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.6)]))
    story.append(KeepTogether([t, Spacer(1, 6)]) if keep else t)
    if not keep:
        story.append(Spacer(1, 6))


x2 = lambda v: f"{v:.2f}×"
x1 = lambda v: f"{v:.1f}×"
mJ = lambda j: f"{j * 1e3:.1f}"

# ------------------------------------------------------------------ title
p("SkipStack: results and sources", "title")
p("What has been built and simulated so far, how each part was designed, and which paper, tool or model every number "
  "comes from. Rajatabha Chakraborty, SARCS Lab, IIIT Hyderabad. 1 December 2026.", "subtitle")
box(f"<b>How to read the numbers.</b> Each number carries one label. {tag('SIMULATED')} we ran it (ngspice, Icarus "
    f"Verilog, OpenROAD/OpenSTA, Ramulator). {tag('MEASURED')} measured by us on a real model checkpoint (weight and "
    f"activation statistics, perplexity). {tag('EXACT')} an event count, not an estimate. {tag('PUBLISHED')} printed in "
    f"a paper; the table or figure is given. {tag('DERIVED')} computed by us from published numbers; the formula is "
    f"given. No hand-written analytical estimate is used as a result.", "soft")

# ------------------------------------------------------------------ 1. idea
h1("1. SkipStack in one paragraph")
p(f"SkipStack is an HBM-style 3D stack for LLM decode at batch 1 (one user, one token at a time). ReRAM 1T1R crossbar "
  f"dies hold all the weights and compute the matrix–vector products in analog, so weights never move. DRAM dies hold "
  f"the KV cache and compute attention next to the banks. A logic die at the bottom adds the partial sums from the "
  f"crossbars and decides which work to skip, and TSVs connect the dies. The energy saving comes from three kinds of "
  f"skipping, all exact (no accuracy loss): all-zero weight segments are never written or converted; the ADC resolves "
  f"only as many bits as the stored weights can produce (at most 6, on average {w8['per_token']['mean_adc_code']:.1f} "
  f"on Llama-3-8B); and for each group of 32 inputs only the activation bit-planes actually needed are applied "
  f"({w8['per_token']['planes_per_group']:.1f} of 8 on Llama-3-8B).")

# ------------------------------------------------------------------ 2. headline
pr = {(r["model"], r["io"]): r for r in rp["papers"]}
cmp_rows = []
for (model, io), (P, itl) in PRIMAL.items():
    r = pr[(model, io)]
    e = P * itl
    cmp_rows.append(dict(work="PRIMAL [1]", model=model, io=io, e=e, ms=itl, how=f"{P} W × ITL {itl} ms (Tables II, III)",
                         s130=r["mJ_130"], s65=r["mJ_65mix"], sms=r["ms"]))
for key, (e_tok, tps) in DONG.items():
    r = next(x for x in rp["papers"] if x["paper"].startswith("Dong") and x["model"].startswith(key))
    e = e_tok * 966 / 512
    cmp_rows.append(dict(work="Dong, ISSCC'26 [2]", model=key.replace("LLaMA", "Llama-"), io="MT-Bench", e=e,
                         ms=1e3 / tps, how=f"{e_tok} mJ × 966/512 incl. prefill; 1/({tps} tok/s) (Fig. 31.1.6)",
                         s130=r["mJ_130"], s65=r["mJ_65mix"], sms=r["ms"]))
p8 = [c for c in cmp_rows if c["work"].startswith("PRIMAL") and c["model"] == "Llama-3-8B"]
p1 = [c for c in cmp_rows if c["work"].startswith("PRIMAL") and c["model"] == "Llama-3.2-1B"]
dg = [c for c in cmp_rows if c["work"].startswith("Dong")]
rng = lambda vals, f: f"{f(min(vals))[:-1]}–{f(max(vals))}"
off8 = W("llama-3.1-8b_fixed1024-1024", True)
m8 = fp["models"]["llama-3.1-8b"]
h1("2. Headline results")
bullets([
    f"<b>Llama-3-8B vs PRIMAL</b> (7 nm, simulated) {tag('SIMULATED')}: SkipStack uses "
    f"<b>{rng([c['e'] / c['s130'] for c in p8], x1)} less energy</b> per generated token and is "
    f"<b>{rng([c['ms'] / c['sms'] for c in p8], lambda v: f'{v:.0f}×')} faster</b> at 130 nm; "
    f"{rng([c['e'] / c['s65'] for c in p8], x1)} less energy with the analog blocks re-simulated at 65 nm (PTM).",
    f"<b>Llama-3.2-1B vs PRIMAL</b>: {rng([c['ms'] / c['sms'] for c in p1], x1)} faster, but the energy result is "
    f"mixed: {x2(p1[0]['e'] / p1[0]['s130'])} at 1024/1024 (below 1×: SkipStack uses more) and "
    f"{x2(p1[1]['e'] / p1[1]['s130'])} at 2048/2048.",
    f"<b>Llama-2-7B and Llama-3-8B vs Dong ISSCC'26</b> (55 nm silicon): "
    f"{rng([c['e'] / c['s130'] for c in dg], x1)} less energy and {rng([c['ms'] / c['sms'] for c in dg], lambda v: f'{v:.0f}×')} "
    f"faster at 130 nm.",
    f"<b>The circuits compute the right answer</b>: the transistor-level tile reads out "
    f"{tile['trimmed_exact']}/{tile['trimmed_test_points']} outputs exactly {tag('SIMULATED')}, and the whole SmolLM2 "
    f"model run through the connected Verilog system gives {full['result']['gemv_outputs'] - full['result']['errors']:,}/"
    f"{full['result']['gemv_outputs']:,} outputs bit-exact {tag('SIMULATED')}.",
    f"<b>Most of the gain is the skipping</b>: with it switched off, Llama-3-8B costs {mJ(off8['J_per_token'])} mJ "
    f"per token instead of {mJ(w8['J_per_token'])} {tag('EXACT')}.",
    f"<b>The cost is area</b>: at 130 nm Llama-3-8B needs {m8['silicon_mm2'] / 1e6:.1f} million mm² of ReRAM-die silicon, "
    f"a footprint of {m8['footprint_mm2']['8']:,.0f} mm² with 8 stacked dies, "
    f"{m8['footprint_mm2']['16'] / m8['primal_min_mm2']:.0f}–{m8['footprint_mm2']['8'] / m8['primal_min_mm2']:.0f}× "
    f"PRIMAL's minimum (section 10).",
])

# ------------------------------------------------------------------ 3. how it was designed
h1("3. How the circuit was designed (not only in Verilog)")
p("Verilog was used only for the digital logic die and for connecting the dies into one system. Every analog part, "
  "from the wordline to the digital ADC code, was designed and simulated at transistor level in SPICE. The work has "
  "five levels, each checked against a reference:")
table(["Level", "What it is", "Described as", "Simulated with", "Checked by"], [
    ["1. Crossbar circuits, 130 nm",
     "1T1R ReRAM cell, column (bitline clamp + integrator), wordline driver, sample-and-hold, 6-bit SAR ADC, "
     "18-bit shift-add; then one full 128 × 128 tile",
     "Transistor-level SPICE netlists, generated by Python (sim/sky130/tb_*.py). SkyWater 130 nm transistors and "
     "standard cells [5], SkyWater ReRAM compact model [6]",
     "ngspice 41, typical corner, 27 °C",
     "each block's own test (linearity, codes, energy); the tile with real SmolLM2 weights and activations"],
    ["2. Same circuits, 65 nm",
     "the same blocks",
     "the same netlists, transistors swapped to PTM 65 nm [7] (sizes × 65/150, 1.1 V), four documented re-design steps",
     "ngspice", "the same acceptance tests as at 130 nm"],
    ["3. Logic die",
     "L1 partial-sum reduction, L2 bit-plane scheduler, L3 sparse programming, SAR control, GEMV / KV controllers, "
     "TSV link, top level",
     "Verilog RTL, 8 modules (sim/logic/rtl)",
     "Icarus Verilog; Yosys + OpenROAD place-and-route [9] on SkyWater 130 nm and ASAP7 7 nm; OpenSTA power",
     "bit-exact against Python, at RTL and again on the routed gate netlist"],
    ["4. The connected stack",
     "logic die + ReRAM dies + DRAM dies + TSV links running a whole model",
     "Verilog: the logic die is the real RTL; the ReRAM and DRAM dies are bit-true behavioural models "
     "(xbar_die.v, dram_die.v); TSV links with credit flow control",
     "Icarus Verilog, real SmolLM2-135M weights and WikiText-2 tokens",
     "every output against a PyTorch-derived reference (bit-exact)"],
    ["5. Whole workloads",
     "Llama-3-8B, Llama-2-7B, Llama-3.2-1B on the papers' own workloads",
     "Python event-exact simulator (sim/system/workload_sim.py): counts every event the RTL produces",
     "energy = event counts × per-event energies from levels 1–3, DRAM from Ramulator 2 [10] / AttAcc [11] / "
     "published pJ per bit [12]",
     "its counts equal the RTL's counters on every count"],
], [25, 37, 46, 36, 34], keep=False)
box("<b>Important for the discussion.</b> Inside the Verilog system (level 4) the ReRAM crossbar is a behavioural "
    "model: it produces the exact integers the circuit is supposed to produce. That the analog circuit really produces "
    "them is shown separately, at transistor level, by the tile simulation (level 1). The Verilog run proves the "
    "control, data flow, skipping and TSV protocol are correct; the SPICE runs prove the analog read-out is accurate "
    "and give the energy. No layout exists yet for the ReRAM or DRAM dies; only the logic die is placed and routed.")

# ------------------------------------------------------------------ 4. 130 nm blocks
h1("4. Circuit results at 130 nm")
p(f"SkyWater SKY130 [5], ngspice, typical corner, 27 °C {tag('SIMULATED')}. Rows per read k = 32 (32 wordlines on at "
  f"once), 2 bits per cell, one ADC per column.", keep=True)
lev = cell["designs"]["vwl_1.8_lowG"]["levels_R_ohm_model"]
table(["Block", "Design", "Accuracy", "Energy"], [
    ["1T1R cell", f"5 V NMOS access device W/L {cell['access_W_L_um'][0]}/{cell['access_W_L_um'][1]} µm + ReRAM; 4 "
     f"levels {' / '.join(f'{r / 1e3:.0f}' for r in lev)} kΩ; read at {cell['v_read_V']} V; cell {cell['cell_area_um2']:.2f} µm²",
     "levels evenly spaced in conductance", "–"],
    ["Column (128 cells)", f"PMOS-input OTA clamp holds the bitline; {col['C_int_fF']:.0f} fF integration; met4 bitline; "
     f"1 LSB = {col['lsb_mV']:.2f} mV",
     f"{col['error_after_column_cal_popcount_max_lsb']:.2f} LSB worst error after one calibration (budget 0.5)",
     f"{0.5 * (col['energy_random_near_pJ'] + col['energy_random_far_pJ']):.2f} pJ per read"],
    ["Wordline driver", "inverter taper 1 → 2 → 4 → 16, 1.8 V, drives 128 access gates + wire",
     f"{wld['delay_to_99pct_ns']:.2f} ns to 99 %", f"{wld['energy_per_pulse_pJ']:.2f} pJ per pulse"],
    ["Sample-and-hold", f"charge sharing onto {shm['C_sh_fF']:.0f} fF",
     f"gain {shm['sample_gain']:.3f}, INL {shm['sample_inl_max_lsb']:.2f} LSB", f"{shm['energy_per_column_sample_pJ']:.3f} pJ"],
    ["6-bit SAR ADC", f"StrongARM comparator, binary MIM DAC, standard-cell SAR logic at {adc['V_logic']} V, 15 ns clock",
     f"INL {a6['transfer']['inl_max_lsb']:.2f}, DNL {a6['transfer']['dnl_max_lsb']:.2f} LSB, monotonic, no missing codes",
     f"{a6['energy_pJ']:.2f} pJ per 6-bit conversion, {a6['conversion_time_ns']:.0f} ns"],
    ["Shift-add (18 bit)", "mux2 + full adder + flip-flop per bit, 1.2 V",
     f"{sha['cycles_checked'] - sha['cycles_wrong']}/{sha['cycles_checked']} cycles exact",
     f"{sha['energy_per_accumulate_pJ']:.2f} pJ per accumulate"],
    ["Full tile (128 × 128)", "all the above in one netlist; real SmolLM2 weights and activations; 8 unseen test passes",
     f"<b>{tile['trimmed_exact']}/{tile['trimmed_test_points']} outputs exact</b> with the trimmed ADC reference "
     f"({tile['built_exact']}/{tile['built_test_points']} as built)", "–"],
], [27, 66, 50, 35])
p("Trimmed reference: each driven row adds a fixed charge (about 0.4 ADC code), which pushes integer sums off the "
  "code centres. Shifting the ADC's top reference by that amount times the number of rows driven (known before the "
  "conversion) fixes it. This is how the tile went from 112/128 to 128/128 exact.", "small")

# ------------------------------------------------------------------ 5. 65 nm
h1("5. The same circuits at 65 nm (PTM, predictive)")
p(f"PTM 65 nm bulk CMOS [7] in ngspice {tag('SIMULATED')}. PTM is a predictive model, not a foundry kit: no corners, no "
  f"mismatch, high leakage. Porting rule: every W and L × 65/150, supplies 1.1 V; same capacitors, timing, wires and "
  f"ReRAM model. Four re-design steps were needed, each chosen by simulation: a 2× longer access transistor, a re-tuned "
  f"clamp, a 1.5 ns comparator evaluate window (gate tunnelling drooped the held input) and a −0.4 LSB ADC trim.",
  keep=True)
t5 = r65["tb5_sar"]["b6"]["transfer"]
table(["Block", "130 nm", "65 nm (PTM)", "65 nm check"], [
    ["Column read", f"{E130['E_col_pJ']:.3f} pJ", f"{E65['E_col_pJ']:.3f} pJ",
     f"{r65['tb3_column']['error_after_column_cal_popcount_max_lsb']:.2f} LSB after calibration"],
    ["6-bit ADC conversion", f"{E130['E_adc_pJ'][6]:.2f} pJ", f"{E65['E_adc_pJ'][6]:.2f} pJ",
     f"INL {t5['inl_max_lsb']:.2f}, DNL {t5['dnl_max_lsb']:.2f} LSB, no missing codes"],
    ["Wordline pulse", f"{E130['E_wl_pJ']:.2f} pJ", f"{E65['E_wl_pJ']:.2f} pJ",
     f"far-end rise {b65['wordline']['far_end_rise_10_90_ns']:.2f} ns"],
    ["Sample-and-hold", f"{E130['E_sample_pJ']:.3f} pJ", f"{E65['E_sample_pJ']:.3f} pJ",
     f"INL {b65['sample_hold_k32']['sample_inl_max_lsb']:.2f} LSB"],
    ["Shift-add", f"{E130['E_add_pJ']:.2f} pJ", f"{E65['E_add_pJ']:.2f} pJ",
     f"{b65['shift_add']['cycles_checked'] - b65['shift_add']['cycles_wrong']}/{b65['shift_add']['cycles_checked']} cycles exact"],
], [40, 30, 30, 78])
lk = r65["leakage"]
p(f"Leakage is {lk['sar_b6_static_pJ_per_conversion'] / E65['E_adc_pJ'][6] * 100:.0f} % of the 65 nm ADC energy (PTM "
  f"65 nm leaks heavily); a low-power 65 nm process would remove most of it. The TSMC 65 nm Spectre kit (with Monte "
  f"Carlo) is written but has not run: every lab Spectre licence was busy, and its column testbench still needs a "
  f"fix (its OTA has an NMOS input pair, which cannot work at the 0.2 V read voltage).", "small")

# ------------------------------------------------------------------ 6. logic die
h1("6. Logic die: Verilog RTL to layout")
p(f"Each block verified bit-exact at RTL and on the routed gate netlist, placed and routed with OpenROAD [9] on "
  f"SkyWater 130 nm HD cells at a 5 ns clock (200 MHz), power from OpenSTA with simulated switching activity "
  f"{tag('SIMULATED')}.", keep=True)
sk = bps["sky130hd"]
table(["Block", "Function", "Gate-level check", "Area", "Timing slack", "Energy"], [
    ["L1 reduction", "adds 16 partial sums per cycle, int8 requantization",
     f"{psum['gate_check']['outputs'] - psum['gate_check']['errors']}/{psum['gate_check']['outputs']} exact",
     f"{psum['cell_area_um2'] / 1e6:.3f} mm²", f"+{psum['timing_slack_ns']:.2f} ns",
     f"{psum['energy_per_partial_sum_pJ']:.2f} pJ per partial sum"],
    ["L2 bit-plane scheduler", "per 32-input group: which bit-planes to apply, skip empty passes",
     f"{sk['gate_check']['outputs'] - sk['gate_check']['errors']:,}/{sk['gate_check']['outputs']:,} exact",
     f"{sk['cell_area_um2'] / 1e6:.3f} mm²", f"+{sk['slack_ns']:.2f} ns", f"{sk['energy_per_group_pJ']:.0f} pJ per group"],
    ["L3 sparse programming", "skips all-zero weight segments when the crossbars are written; per-segment ADC width",
     f"{spp['sky130hd']['gate_check']['outputs'] - spp['sky130hd']['gate_check']['errors']:,}/"
     f"{spp['sky130hd']['gate_check']['outputs']:,} exact",
     f"{spp['sky130hd']['cell_area_um2'] / 1e6:.3f} mm²", f"+{spp['sky130hd']['slack_ns']:.2f} ns",
     f"{spp['sky130hd']['energy_per_segment_pJ'] / 1e3:.2f} nJ per segment, once at programming"],
    ["Integrated top", "all blocks + GEMV / KV controllers + TSV link", "RTL bit-exact in the system run", "–",
     f"{ld_wns:.1f} ns (closes at about {1e3 / (5 - ld_wns):.0f} MHz)", "–"],
], [27, 50, 25, 18, 25, 33])
bd = w8["J_breakdown"]
tot = sum(bd.values())
share = lambda *ks: sum(bd[k] for k in ks) / tot * 100
p(f"The logic die is about {share('logic_L2_sched', 'logic_L1_reduce'):.0f} % of the token energy. Where Llama-3-8B's "
  f"energy goes (1024/1024, 130 nm): ADC {share('adc'):.0f} %, column {share('column'):.0f} %, shift-add "
  f"{share('shift_add'):.0f} %, wordlines {share('wordline'):.0f} %, sample-and-hold {share('sample_hold'):.0f} %, "
  f"DRAM attention {share('kv_dram_attention'):.0f} %, TSVs {share('tsv'):.1f} % {tag('EXACT')} counts × "
  f"{tag('SIMULATED')} energies.", "small")

# ------------------------------------------------------------------ 7. system checks
h1("7. Whole-system checks and accuracy")
ev = val["event_model_vs_rtl"]
bullets([
    f"<b>Connected Verilog system, whole model</b> {tag('SIMULATED')}: SmolLM2-135M, all {full['stimulus']['layers']} "
    f"layers + LM head, {full['stimulus']['tokens']} tokens: {full['result']['gemv_outputs'] - full['result']['errors']:,}/"
    f"{full['result']['gemv_outputs']:,} outputs bit-exact, {full['result']['attn_mismatch']} attention mismatches, the "
    f"same next tokens as the reference. Repeated with 50 % pruned weights (Wanda [13]): "
    f"{fullp['result']['gemv_outputs'] - fullp['result']['errors']:,}/{fullp['result']['gemv_outputs']:,} bit-exact.",
    f"<b>Event simulator vs RTL</b>: {sum(a == b for a, b in ev.values())}/{len(ev)} event counters identical "
    f"(bit-planes, conversions per ADC code, skips, array passes, TSV bits) {tag('EXACT')}.",
    f"<b>Accuracy of the integer arithmetic</b> (8-bit weights, activations and KV; ideal analog) {tag('MEASURED')}: "
    f"WikiText-2 perplexity SmolLM2 {accS['ppl_system_int8']:.2f} vs {accS['ppl_float']:.2f} in floating point "
    f"({accS['top1_agreement'] * 100:.0f} % top-1 agreement); TinyLlama {accT['ppl_system_int8']:.2f} vs "
    f"{accT['ppl_float']:.2f} ({accT['top1_agreement'] * 100:.0f} %).",
])

# ------------------------------------------------------------------ 8. comparison
story.append(CondPageBreak(105 * mm))
h1("8. Comparison with the closest papers")
p(f"Decode, batch 1, energy and time per generated token, on each paper's own models and workloads, real checkpoints "
  f"and real prompts. SkipStack: {tag('EXACT')} event counts × {tag('SIMULATED')} energies. Papers: "
  f"{tag('PUBLISHED')} numbers, converted per generated token {tag('DERIVED')}.", keep=True)
table(["Work", "Model, workload", "Paper: mJ, ms per token (how derived)", "SkipStack 130 nm: mJ, ms",
       "SkipStack 65 nm: mJ", "Less energy, 130 / 65 nm", "Faster"],
      [[c["work"], f"{c['model']}, {c['io']}", f"<b>{c['e']:.1f} mJ, {c['ms']:.2f} ms</b><br/>{c['how']}",
        f"{c['s130']:.1f} mJ, {c['sms']:.3f} ms", f"{c['s65']:.1f}", f"{x2(c['e'] / c['s130'])} / {x2(c['e'] / c['s65'])}",
        x1(c["ms"] / c["sms"])] for c in cmp_rows],
      [22, 27, 45, 25, 17, 24, 18])
p("Ratios above 1× favour SkipStack. PRIMAL [1] is a 7 nm simulation; its energy is average power × inter-token latency "
  "for all four rows (decode only, the same basis as ours). Dong [2] is measured 55 nm silicon with 4-bit weights and "
  "speculative decoding, its target-model weights in external LPDDR3, and its per-token energy includes prefill. "
  "SkipStack runs prefill and the normalization / activation functions on the host; energy is charged per event, so "
  "idle leakage of waiting arrays is not included. 65 nm column: column, ADC, wordline, sample-and-hold and shift-add "
  "at their PTM energies; logic die, TSVs and DRAM keep their 130 nm or published prices; latency unchanged.", "small")

# ------------------------------------------------------------------ 9. sparsity on/off
h1("9. What the skipping is worth")
p(f"The same hardware and the same tokens with skipping off (every array written, all 8 bit-planes applied, every "
  f"column converted at 6 bits) {tag('EXACT')} counts × {tag('SIMULATED')} energies, 130 nm.", keep=True)
onoff = [("llama-3.2-1b_fixed1024-1024", "Llama-3.2-1B, 1024/1024"), ("llama-3.2-1b_fixed2048-2048", "Llama-3.2-1B, 2048/2048"),
         ("llama-2-7b_mtbench", "Llama-2-7B, MT-Bench"), ("llama-3.1-8b_fixed1024-1024", "Llama-3-8B, 1024/1024"),
         ("llama-3.1-8b_fixed2048-2048", "Llama-3-8B, 2048/2048"), ("llama-3.1-8b_mtbench", "Llama-3-8B, MT-Bench")]
rows = []
for stem, label in onoff:
    a, b = W(stem), W(stem, True)
    rows.append([label, f"{mJ(a['J_per_token'])} / {mJ(b['J_per_token'])}", x2(b["J_per_token"] / a["J_per_token"]),
                 f"{a['tpot_ms']:.3f} / {b['tpot_ms']:.3f}", x2(b["tpot_ms"] / a["tpot_ms"]),
                 f"{a['per_token']['conv_skip_fraction'] * 100:.0f} %", f"{a['per_token']['mean_adc_code']:.2f}",
                 f"{a['per_token']['planes_per_group']:.2f}"])
table(["Model, workload", "mJ per token, on / off", "Energy saved", "ms per token, on / off", "Time saved",
       "Conversions skipped", "Mean ADC bits", "Bit-planes of 8"], rows, [34, 26, 18, 27, 17, 20, 18, 18])
p("Time improves less than energy: each pass still waits for the widest conversion in its group, and the TSV read-out "
  "is unchanged. Pruning on top (Wanda 30 % / 50 % / 2:4 on SmolLM2 and TinyLlama) lowers energy only 3–9 %, and "
  "without fine-tuning it does not empty whole crossbars.", "small")

# ------------------------------------------------------------------ 10. area
story.append(CondPageBreak(85 * mm))
h1("10. Area: the cost")
pc = fp["periphery"]["per_column_blocks"]
p(f"Cells counted exactly from the mapping (128 × 128 arrays, 8-bit weights as four 2-bit slices, differential) at the "
  f"SkyWater 1T1R pitch; column circuits summed from the validated 130 nm netlists (capacitors at drawn size, "
  f"standard cells at library area, analog transistors at gate area only, so a lower bound). Per column: shift-add "
  f"{pc['shift_add_18bit']['total_um2']:,.0f} µm², ADC {pc['adc_6bit']['total_um2']:,.0f} µm², clamp + integrator "
  f"{pc['column_sense']['total_um2']:,.0f} µm², sample-and-hold {pc['sample_hold']['total_um2']:,.0f} µm²; the column "
  f"circuits are {fp['periphery']['periphery_per_array_um2'] / fp['periphery']['cell_array_per_array_um2']:.2f}× the "
  f"cell area. Footprint = silicon ÷ ReRAM dies per stack {tag('SIMULATED')} netlists, {tag('DERIVED')} PRIMAL count.",
  keep=True)
rows = []
for key, name in (("llama-3.2-1b", "Llama-3.2-1B"), ("llama-2-7b", "Llama-2-7B"), ("llama-3.1-8b", "Llama-3-8B")):
    m = fp["models"][key]
    rows.append([name, f"{m['silicon_mm2']:,.0f} ({m['cell_array_mm2']:,.0f} cells + {m['periphery_mm2']:,.0f} column circuits)",
                 f"{m['footprint_mm2']['8']:,.0f}", f"{m['footprint_mm2']['16']:,.0f}", f"{m['min_stacks']['8']}",
                 f"≥ {m['primal_min_chiplets']} chiplets = {m['primal_min_mm2']:,.0f}"])
table(["Model", "SkipStack ReRAM-die silicon, mm² (130 nm)", "Footprint, 8 dies, mm²", "Footprint, 16 dies, mm²",
       "Min. stacks (8-high, reticle-size dies)", "PRIMAL, side by side, mm² (DERIVED minimum)"],
      rows, [24, 52, 22, 22, 25, 33])
p(f"PRIMAL [1]: {fp['primal']['chiplet_mm2']} mm² per 7 nm compute-tile chiplet holding 1024 × 256 × 256 RRAM cells "
  f"{tag('PUBLISHED')}; the chiplet count for a whole model is not stated, so the minimum is one cell per weight. "
  f"Dong [2] stacks 4 ReRAM dies on each 55.98 mm² logic die ({fp['dong']['footprint_mm2']:.1f} mm² for 4 chips) "
  f"{tag('PUBLISHED')}, but its ReRAM holds only the small draft model; the 7B/8B weights are in external LPDDR3, "
  f"whose area it does not give. Stacking shrinks the footprint, not the silicon: at 130 nm the 8B is a multi-stack "
  f"system. 65 nm area is not evaluated (PTM has no layout rules).", "small")

# ------------------------------------------------------------------ 11. limits
h1("11. Not shown yet")
bullets([
    "Noise, device mismatch and process corners are not simulated (ngspice typical corner; PTM has no mismatch data). "
    "The 65 nm Spectre kit with Monte Carlo is written but has not run.",
    "ReRAM non-idealities beyond the compact model (drift, retention at stack temperature, programming spread) are not "
    "modelled.",
    "The tile is shown exact for column sums 0–16; sums near the limit of 48 need per-column trims or gain matching "
    "to about 0.6 %.",
    "No layout of the ReRAM or DRAM dies; the area is a lower bound. 65 nm results are predictive (PTM), not a foundry "
    "kit.",
    f"The integrated logic die closes at about {1e3 / (5 - ld_wns):.0f} MHz on SkyWater 130 nm (each block alone meets "
    f"200 MHz). The vector unit (RMSNorm, RoPE, SiLU, softmax) is not built; the host does it.",
    "Llama-3.1-70B against Raptor [3] exists only as an earlier roll-up that proved optimistic for the 8B; the exact run "
    "is planned after the presentation.",
])

# ------------------------------------------------------------------ 12. sources
h1("12. Sources")
p("Local copies of the papers are in tools/dl/papers/; the published numbers with page and line locations are in "
  "docs/references/closest_work_benchmarks.md.", "small")
refs = {
    "Papers whose numbers we compare against": [
        "[1] Y. J. Chong, Y. Wang, Z. Wu and X. Fong, “PRIMAL: Processing-in-memory based low-rank adaptation for LLM "
        "inference accelerator,” arXiv:2601.13628, 2026. <i>Used:</i> average power and tokens/s (Table II), "
        "inter-token latency (Table III), 1024 PEs of 256 × 256 RRAM (Table I) and 227.5 mm² per compute-tile "
        "chiplet (power and area table).",
        "[2] P. Dong et al., “A 14.08-to-135.69Token/s ReRAM-on-logic stacked outlier-free large-language-model "
        "accelerator with block-clustered weight-compression and adaptive parallel-speculative-decoding,” ISSCC 2026, "
        "paper 31.1, doi:10.1109/ISSCC49663.2026.11409211. <i>Used:</i> Llama-2-7B 17.82 tokens/s, 123.41 mJ/token "
        "and Llama-3-8B 14.08 tokens/s, 151.59 mJ/token on MT-Bench (Fig. 31.1.6); 55.98 mm² logic die with 4 "
        "stacked ReRAM dies.",
        "[3] P. J. Nair, R. Hadidi et al., “Early silicon of Raptor: The first 3D-DRAM accelerator for generative "
        "inference,” ISCA 2026. <i>Used:</i> the 3D-stack style and the Llama-3.1-70B workload; comparison pending.",
        "[4] Y. Chen, R. Tian, Y. Pan, Z. Li, W. Xu and T. Š. Rosing, “CHIME: Chiplet-based heterogeneous near-memory "
        "acceleration for edge multimodal LLM inference,” DATE 2026, arXiv:2601.19908. <i>Closest architecture</i> "
        "(RRAM weights + DRAM KV, but digital and 2.5D); its workloads were not run.",
    ],
    "Technology, tools, models and data our numbers are built on": [
        "[5] SkyWater Technology and Google, SKY130 open-source PDK (transistors, sky130_fd_sc_hd standard cells and "
        "Liberty, MIM capacitors, 1T1R cell pitch).",
        "[6] SkyWater ReRAM model (sky130_fd_pr_reram), from Z. Jiang, S. Yu, Y. Wu, J. Engel, X. Guan and "
        "H.-S. P. Wong, “Verilog-A compact model for oxide-based resistive random access memory (RRAM),” SISPAD 2014, "
        "and X. Guan, S. Yu and H.-S. P. Wong, “A SPICE compact model of metal oxide resistive switching memory with "
        "variations,” IEEE Electron Device Lett., 2012.",
        "[7] Predictive Technology Model, 65 nm bulk CMOS (ptm.asu.edu): W. Zhao and Y. Cao, “New generation of "
        "predictive technology model for sub-45 nm early design exploration,” IEEE Trans. Electron Devices, 2006.",
        "[8] ngspice 41 (circuit simulation); Icarus Verilog (RTL and gate-level simulation).",
        "[9] T. Ajayi et al., “Toward an open-source digital flow: First learnings from the OpenROAD project,” DAC 2019 "
        "(with Yosys and OpenSTA, as OpenROAD-flow-scripts); L. T. Clark et al., “ASAP7: A 7-nm finFET predictive "
        "process design kit,” Microelectronics J., 2016.",
        "[10] H. Luo et al., “Ramulator 2.0: A modern, modular, and extensible DRAM simulator,” IEEE Comput. Archit. "
        "Lett., 2024, with the Ayna HBM power model (CMU SAFARI): KV-cache DRAM energy.",
        "[11] J. Park et al., “AttAcc! Unleashing the power of PIM for batched transformer-based generative model "
        "inference,” ASPLOS 2024: attention-at-the-banks timing (its PIM Ramulator).",
        "[12] M. O'Connor, N. Chatterjee et al., “Fine-grained DRAM: Energy-efficient DRAM for extreme bandwidth "
        "systems,” MICRO 2017: DRAM energies per bit and 0.5 pJ/bit per TSV.",
        "[13] M. Sun, Z. Liu, A. Bair and J. Z. Kolter, “A simple and effective pruning approach for large language "
        "models” (Wanda), ICLR 2024.",
        "[14] Models: Meta Llama 3 8B and Llama 3.2 1B (2024); Llama 2 7B (H. Touvron et al., 2023); SmolLM2-135M "
        "(Hugging Face, 2024); TinyLlama-1.1B (P. Zhang et al., 2024). Data: WikiText-2 (S. Merity et al., 2016); "
        "MT-Bench (L. Zheng et al., NeurIPS 2023).",
    ],
    "Prior art the design builds on (cited, not claimed as new)": [
        "[15] A. Shafiee et al., “ISAAC: A convolutional neural network accelerator with in-situ analog arithmetic in "
        "crossbars,” ISCA 2016: crossbar + ADC + shift-and-add with bit-serial inputs.",
        "[16] T. Andrulis, J. S. Emer and V. Sze, “RAELLA: Reforming the arithmetic for efficient, low-resolution, and "
        "low-loss analog PIM: No retraining required!,” ISCA 2023: low-resolution ADC read-out.",
        "[17] W. Wan et al., “A compute-in-memory chip based on resistive random-access memory,” Nature, 2022 "
        "(NeuRRAM): measured 130 nm RRAM compute-in-memory.",
    ],
}
for head, items in refs.items():
    story.append(Paragraph(head, S["refh"]))
    for t in items:
        story.append(Paragraph(t, S["ref"]))


# ------------------------------------------------------------------ build
def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Sans", 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(16 * mm, 10 * mm, "SkipStack: results and sources · 1 December 2026")
    canvas.drawRightString(A4[0] - 16 * mm, 10 * mm, f"{doc.page}")
    canvas.restoreState()


doc = SimpleDocTemplate(str(OUT_PDF), pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm, topMargin=14 * mm,
                        bottomMargin=16 * mm, title="SkipStack: results and sources", author="Rajatabha Chakraborty")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("wrote", OUT_PDF)
