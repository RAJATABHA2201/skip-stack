"""Build docs/SkipStack_Architecture_and_Status.pdf: status, architecture, analog CIM model and ADC precision.

Every measured number is read at build time from runs/*/ (meta.json, tilestats*.json, reorder*.json,
sensitivity.json, summary.csv) or recomputed with skipstack.tilestats; the workload tables come from
skipstack.workload. Shares fonts, styles and helpers with build_report.py.

    <venv with reportlab + numpy>/bin/python docs/report/build_architecture.py
"""
from __future__ import annotations

import csv
import math
import random
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_report import (ACCENT, DENSE_PPL, FD, HEAD_BG, INK, MUTED, RULE, ROOT, RUNS, P, body,  # noqa: E402
                          bullets, caption, h1, h2, load_json, note_box, small, subtitle, title)
from skipstack.reorder import add  # noqa: E402
from skipstack.tilestats import adc_bits, analyze, iter_masks, summarize  # noqa: E402
from skipstack.workload import MODELS, decode_cost, dense_arrays, slices_per_weight  # noqa: E402

OUT = ROOT / "docs" / "SkipStack_Architecture_and_Status.pdf"
DATE = "12 November 2026"
PFX = "smollm2-135m_"

pdfmetrics.registerFont(TTFont("ArialU", FD + "Arial Unicode.ttf"))  # ⌈ ⌉ ∈ ∅ are missing from Arial


def U(ch: str) -> str:
    return f'<font name="ArialU">{ch}</font>'


CL, CR, IN = U("⌈"), U("⌉"), U("∈")
TAGC = {"DEFINED": "#2f6b3a", "IMPLIED": "#9a6a12", "OPEN": "#a23b3b"}


def tag(k: str) -> str:
    return f'<font name="Arial-Bold" color="{TAGC[k]}">{k}</font>'


DEF, IMP, OPN = tag("DEFINED"), tag("IMPLIED"), tag("OPEN")

BLUE, BLUE_S = colors.HexColor("#dbe6f6"), colors.HexColor("#2f5d9e")
GREEN, GREEN_S = colors.HexColor("#e3f0e3"), colors.HexColor("#3d7a3d")
SAND, SAND_S = colors.HexColor("#efe7da"), colors.HexColor("#8a6a2f")
GREY, GREY_S = colors.HexColor("#f1f2f5"), colors.HexColor("#8a91a0")


# ----------------------------------------------------------------------------- table helper (font-size aware)
def tab(rows, widths, fs=8.2, right_from=None, header=True, groups=()):
    c = ParagraphStyle("c", parent=small, fontSize=fs, leading=fs * 1.28)
    cb = ParagraphStyle("cb", parent=c, fontName="Arial-Bold")
    cr = ParagraphStyle("cr", parent=c, alignment=2)
    data = []
    for r, row in enumerate(rows):
        out = []
        for j, v in enumerate(row):
            st = cb if header and r == 0 else (cr if right_from is not None and j >= right_from else c)
            out.append(Paragraph(str(v), st))
        data.append(out)
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    style = [("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("LINEBELOW", (0, 0), (-1, 0), 0.8, ACCENT if header else RULE),
             ("LINEBELOW", (0, -1), (-1, -1), 0.6, RULE),
             ("TOPPADDING", (0, 0), (-1, -1), 2.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
             ("LEFTPADDING", (0, 0), (-1, -1), 3.5), ("RIGHTPADDING", (0, 0), (-1, -1), 3.5)]
    if header:
        style.append(("BACKGROUND", (0, 0), (-1, 0), HEAD_BG))
    for r in range(1, len(rows)):
        if r % 2 == 0:
            style.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#f8f9fc")))
    for r in groups:  # rule above the first row of a new group
        style.append(("LINEABOVE", (0, r), (-1, r), 0.6, RULE))
    t.setStyle(TableStyle(style))
    return t


# ----------------------------------------------------------------------------- data
def run(name: str) -> Path:
    return RUNS / (PFX + name)


def meta(name):
    return load_json(run(name) / "meta.json") or {}


def ts(name, null=False):
    return load_json(run(name) / f"tilestats{'_random' if null else ''}.json")


def ro(name, null=False):
    return load_json(run(name) / f"reorder{'_random' if null else ''}.json")


def ppl_str(x):
    if x is None:
        return "–"
    if x >= 1e4:
        e = int(math.floor(math.log10(x)))
        return f"{x / 10 ** e:.1f}×10<super>{e}</super> †"
    return f"{x:.2f}"


def pc(x, nd=1):
    return "–" if x is None else f"{100 * x:.{nd}f} %"


def num(x, nd=2):
    return "–" if x in (None, "") else f"{float(x):.{nd}f}"


ORDER = [  # (run suffix, label); groups separated by None
    ("wanda_unstructured_s30", "Wanda unstructured 30 %"), ("wanda_unstructured_s40", "Wanda unstructured 40 %"),
    ("wanda_unstructured_s50", "Wanda unstructured 50 %"), ("wanda_unstructured_s60", "Wanda unstructured 60 %"),
    ("wanda_unstructured_s70", "Wanda unstructured 70 %"), ("wanda_unstructured_s80", "Wanda unstructured 80 %"),
    ("wanda_unstructured_s90", "Wanda unstructured 90 %"), None,
    ("magnitude_unstructured_s50", "Magnitude unstructured 50 %"), ("wanda_2-4", "Wanda 2:4"), None,
    ("wanda_block32_s30", "Block-32 30 %"), ("wanda_oblock32_s30", "Balanced block-32 30 %"),
    ("wanda_block32_s50", "Block-32 50 %"), ("wanda_oblock32_s50", "Balanced block-32 50 %"),
    ("wanda_block16_s50", "Block-16 50 %"), ("wanda_oblock16_s50", "Balanced block-16 50 %"), None,
    ("wanda_unstructured_s50_dense0", "Unstructured 50 %, layer 0 dense"),
    ("wanda_block32_s30_dense0", "Block-32 30 %, layer 0 dense"),
    ("wanda_block32_s50_dense0", "Block-32 50 %, layer 0 dense"),
    ("wanda_oblock32_s50_dense0", "Bal. block-32 50 %, layer 0 dense"),
    ("wanda_block16_s50_dense0", "Block-16 50 %, layer 0 dense"),
]


def summary_rows():
    with open(RUNS / "summary.csv") as f:
        return {r["run"].removeprefix(PFX): r for r in csv.DictReader(f)}


def git_status():
    try:
        out = subprocess.run(["git", "status", "--short"], cwd=ROOT, capture_output=True, text=True).stdout
    except OSError:
        return [], 0
    lines = [l for l in out.splitlines() if l.strip()]
    code = [l for l in lines if not l[3:].startswith("runs/") and "__pycache__" not in l and ".DS_Store" not in l
            and not l[3:].endswith(".pdf")]
    nruns = sum(1 for l in lines if l.startswith("??") and l[3:].startswith("runs/"))
    return code, nruns


def bits_compare():
    """m=128, k=8 ADC statistics at Bc = 1 and Bc = 2 (the analysis default is Bc = 1)."""
    rows = []
    for name, label in (("wanda_unstructured_s50", "Unstructured 50 %"), ("wanda_2-4", "2:4"),
                        ("wanda_unstructured_s90", "Unstructured 90 %")):
        for null in (False, True):
            vals = []
            for bc in (1, 2):
                tot = defaultdict(float)
                for _l, _n, X in iter_masks(run(name), null, 0):
                    add(tot, analyze(X, bc, 8))
                s = summarize(tot)["m128"]["k8"]
                vals += [s["adc_bits_dense"], s["adc_bits_mask_per_conv"], s["adc_bits_mask_shared_group"]]
            rows.append([label, "i.i.d. null" if null else "real"] + [f"{v:.2f}" for v in vals])
    return rows


# ----------------------------------------------------------------------------- diagrams
def _box(d, x, y, w, h, fill, stroke, dashed=False, sw=0.8):
    r = Rect(x, y, w, h, fillColor=fill, strokeColor=stroke, strokeWidth=sw)
    if dashed:
        r.strokeDashArray = [2.2, 1.6]
    d.add(r)


def _arrow(d, x1, y1, x2, y2, col=MUTED, sw=0.8):
    d.add(Line(x1, y1, x2, y2, strokeColor=col, strokeWidth=sw))
    ang = math.atan2(y2 - y1, x2 - x1)
    a, b = 1.8 * mm, 0.9 * mm
    p1 = (x2 - a * math.cos(ang) + b * math.sin(ang), y2 - a * math.sin(ang) - b * math.cos(ang))
    p2 = (x2 - a * math.cos(ang) - b * math.sin(ang), y2 - a * math.sin(ang) + b * math.cos(ang))
    d.add(Polygon([x2, y2, *p1, *p2], fillColor=col, strokeColor=col, strokeWidth=0.1))


def _s(d, x, y, t, size=7.4, bold=False, col=INK, font=None, anchor="start"):
    d.add(String(x, y, t, fontName=font or ("Arial-Bold" if bold else "Arial"), fontSize=size, fillColor=col,
                 textAnchor=anchor))


def stack_diagram():
    W, H = 170 * mm, 80 * mm
    d = Drawing(W, H)
    x0, w, h, gap = 4 * mm, 112 * mm, 15 * mm, 2.4 * mm
    dies = [
        ("Analog CIM compute die(s): ReRAM / PCM 1T1R crossbars", BLUE, BLUE_S,
         ["pruned decoder projections q, k, v, o, gate, up, down", "weight-stationary; bit-sliced, differential cells"]),
        ("Analog CIM compute die(s)  (number of dies: OPEN)", BLUE, BLUE_S,
         ["inputs drive rows (R = in), outputs are read on columns (C = out)", "column currents digitised by ADCs"]),
        ("DRAM die(s) + near-bank digital compute", GREEN, GREEN_S,
         ["KV cache (FP16 in the workload estimate), appended every token", "attention scores q·K and weighted sum p·V"]),
        ("Base logic die", SAND, SAND_S,
         ["sparse indexing / skip control, input routing (row permutation)", "shift-and-add of bit slices, accumulation, control"]),
    ]
    y = H - 3 * mm - h
    for name, fill, stroke, lines in dies:
        _box(d, x0, y, w, h, fill, stroke)
        _s(d, x0 + 3 * mm, y + h - 4.8 * mm, name, 8, True)
        _s(d, x0 + 3 * mm, y + h - 9.0 * mm, lines[0], 7.1, col=MUTED)
        _s(d, x0 + 3 * mm, y + h - 12.6 * mm, lines[1], 7.1, col=MUTED)
        y -= h + gap
    ybot = y + h + gap
    for xt in (x0 + w - 14 * mm, x0 + w - 9 * mm, x0 + w - 4 * mm):
        d.add(Line(xt, ybot + h, xt, H - 3 * mm, strokeColor=colors.HexColor("#7d8799"), strokeWidth=1.1,
                   strokeDashArray=[2, 1.5]))
    _s(d, x0 + w - 24 * mm, ybot - 4 * mm, "vertical links (TSV / hybrid bond): OPEN", 6.6, col=MUTED)
    # host
    hx, hy, hw, hh = x0 + w + 8 * mm, ybot + 4 * mm, 42 * mm, 17 * mm
    _box(d, hx, hy, hw, hh, GREY, GREY_S, dashed=True)
    _s(d, hx + 2.5 * mm, hy + hh - 5 * mm, "Host (off-stack)", 7.8, True)
    _s(d, hx + 2.5 * mm, hy + hh - 9.4 * mm, "prefill: offloaded or", 6.9, col=MUTED)
    _s(d, hx + 2.5 * mm, hy + hh - 13 * mm, "reported separately", 6.9, col=MUTED)
    _arrow(d, hx, hy + hh / 2, x0 + w + 0.6 * mm, hy + hh / 2)
    _s(d, hx + 2 * mm, hy - 4.5 * mm, "host link: OPEN", 6.6, col=MUTED)
    # notes
    tx, ty = x0 + w + 8 * mm, H - 8 * mm
    for t, b in [("Decode, batch 1–8,", True), ("context 2K / 4K", True), ("matrix–vector products,", False),
                 ("bound by weight movement.", False), ("", False), ("Weights never move;", True),
                 ("activations cross the stack.", False)]:
        _s(d, tx, ty, t, 7.4, b, INK if b else MUTED)
        ty -= 4.0 * mm
    return d


def dataflow_diagram():
    W, H = 170 * mm, 56 * mm
    d = Drawing(W, H)
    kinds = {"xb": (BLUE, BLUE_S, False), "dram": (GREEN, GREEN_S, False), "open": (GREY, GREY_S, True)}
    row1 = [(["RMSNorm"], "open"), (["q, k, v", "proj."], "xb"), (["RoPE"], "open"), (["append", "k, v"], "dram"),
            (["scores", "q·K"], "dram"), (["softmax"], "open"), (["sum", "p·V"], "dram"), (["o proj."], "xb"),
            (["+ resid."], "open")]
    row2 = [(["RMSNorm"], "open"), (["gate, up", "proj."], "xb"), (["SiLU(g)", "× up"], "open"),
            (["down", "proj."], "xb"), (["+ resid."], "open")]
    bw, bh, gx = 15.2 * mm, 10.5 * mm, 3.4 * mm

    def draw_row(items, x, y):
        pts = []
        for i, (lab, k) in enumerate(items):
            fill, stroke, dashed = kinds[k]
            _box(d, x, y, bw, bh, fill, stroke, dashed)
            if len(lab) == 1:
                _s(d, x + bw / 2, y + bh / 2 - 1.2 * mm, lab[0], 6.9, k == "xb", anchor="middle")
            else:
                _s(d, x + bw / 2, y + bh / 2 + 0.6 * mm, lab[0], 6.9, k == "xb", anchor="middle")
                _s(d, x + bw / 2, y + bh / 2 - 3.0 * mm, lab[1], 6.9, k == "xb", anchor="middle")
            pts.append((x, y))
            if i < len(items) - 1:
                _arrow(d, x + bw, y + bh / 2, x + bw + gx, y + bh / 2)
            x += bw + gx
        return pts

    y1, y2 = H - 15 * mm, H - 37 * mm
    _s(d, 4 * mm, y1 + bh + 2.5 * mm, "Attention block", 7.6, True, ACCENT)
    p1 = draw_row(row1, 3 * mm, y1)
    _s(d, 4 * mm, y2 + bh + 2.5 * mm, "MLP block", 7.6, True, ACCENT)
    p2 = draw_row(row2, 3 * mm, y2)
    lx, ly = p1[-1][0] + bw / 2, p1[-1][1]  # wrap-around arrow from row 1 end to row 2 start
    d.add(Line(lx, ly, lx, ly - 4 * mm, strokeColor=MUTED, strokeWidth=0.8))
    d.add(Line(lx, ly - 4 * mm, 1 * mm, ly - 4 * mm, strokeColor=MUTED, strokeWidth=0.8))
    d.add(Line(1 * mm, ly - 4 * mm, 1 * mm, y2 + bh / 2, strokeColor=MUTED, strokeWidth=0.8))
    _arrow(d, 1 * mm, y2 + bh / 2, 3 * mm, y2 + bh / 2)
    ex = p2[-1][0] + bw
    _arrow(d, ex, y2 + bh / 2, ex + 7 * mm, y2 + bh / 2)
    _s(d, ex + 8.5 * mm, y2 + bh / 2 + 0.8 * mm, "next decoder layer;", 6.9, col=MUTED)
    _s(d, ex + 8.5 * mm, y2 + bh / 2 - 2.6 * mm, "after the last: final norm + lm_head", 6.9, col=MUTED)
    _s(d, ex + 8.5 * mm, y2 + bh / 2 - 6.0 * mm, "(dense, placement OPEN)", 6.9, col=MUTED)
    # legend
    ly = 3 * mm
    lx = 3 * mm
    for k, text in (("xb", "analog crossbar dies (DEFINED)"), ("dram", "DRAM near-bank compute (DEFINED)"),
                    ("open", "placement OPEN (logic die, DRAM-side or host)")):
        fill, stroke, dashed = kinds[k]
        _box(d, lx, ly, 6 * mm, 4 * mm, fill, stroke, dashed)
        _s(d, lx + 8 * mm, ly + 1.1 * mm, text, 7)
        lx += 56 * mm
    return d


def crossbar_diagram():
    W, H = 170 * mm, 98 * mm
    d = Drawing(W, H)
    n, cs = 16, 3.7 * mm
    gx0, gy0 = 26 * mm, 32 * mm  # bottom-left of the grid
    ou0, k = 4, 8  # OU = rows 4..11 (counted from the top)
    rng = random.Random(7)
    mask = [[rng.random() < 0.38 for _ in range(n)] for _ in range(n)]
    for r in range(ou0, ou0 + k):
        mask[r][5] = False  # one column with an all-zero OU segment -> skipped conversion
    mask[ou0 + 2][12] = mask[ou0 + 5][12] = True
    top = gy0 + n * cs
    # OU band
    d.add(Rect(gx0 - 1.2 * mm, top - (ou0 + k) * cs, n * cs + 2.4 * mm, k * cs,
               fillColor=colors.HexColor("#fff3d6"), strokeColor=colors.HexColor("#c99a2e"), strokeWidth=0.9))
    for r in range(n):
        for c in range(n):
            x, y = gx0 + c * cs, top - (r + 1) * cs
            on = mask[r][c]
            d.add(Rect(x + 0.35 * mm, y + 0.35 * mm, cs - 0.7 * mm, cs - 0.7 * mm,
                       fillColor=BLUE_S if on else colors.HexColor("#e9edf3"), strokeColor=None))
    # row drivers
    for r in range(n):
        y = top - (r + 0.5) * cs
        active = ou0 <= r < ou0 + k
        col = colors.HexColor("#c99a2e") if active else GREY_S
        d.add(Polygon([gx0 - 5.5 * mm, y + 1.2 * mm, gx0 - 5.5 * mm, y - 1.2 * mm, gx0 - 3 * mm, y],
                      fillColor=col, strokeColor=col, strokeWidth=0.2))
    _s(d, 0, top - 2.5 * mm, "row drivers", 6.8, True)
    _s(d, 0, top - 6 * mm, "inputs x(i)", 6.8, col=MUTED)
    _s(d, 0, top - 9.5 * mm, "bit-serial,", 6.8, col=MUTED)
    _s(d, 0, top - 13 * mm, "1 bit / cycle", 6.8, col=MUTED)
    _s(d, 0, top - 16.5 * mm, "(IMPLIED)", 6.8, col=colors.HexColor(TAGC["IMPLIED"]))
    _s(d, gx0 + n * cs + 2.4 * mm, top - (ou0 + k / 2) * cs - 1 * mm, "OU: k = 8 rows on", 7, True,
       colors.HexColor("#8a6a12"))
    _s(d, gx0 + n * cs + 2.4 * mm, top - (ou0 + k / 2) * cs - 4.6 * mm, "at the same time", 7, col=MUTED)
    _s(d, gx0, top + 2 * mm, "one m × m tile (shown with m = 16); cells = weight-slice conductances", 7, True)
    # per-column n in the OU
    ny = gy0 - 4 * mm
    _s(d, gx0 - 4 * mm, ny, "n", 7, True, anchor="end")
    nvals = []
    for c in range(n):
        v = sum(mask[r][c] for r in range(ou0, ou0 + k))
        nvals.append(v)
        _s(d, gx0 + (c + 0.5) * cs, ny, str(v), 6.8, v == 0, colors.HexColor("#a23b3b") if v == 0 else INK,
           anchor="middle")
    _s(d, gx0 + 5.5 * cs, ny - 4 * mm, "n = 0: skip", 6.6, True, colors.HexColor("#a23b3b"), anchor="middle")
    # column lines to two shared ADCs
    for g in range(2):
        ax = gx0 + (g * 8 + 1.5) * cs
        aw = 5 * cs
        ay = 6 * mm
        for c in range(g * 8, g * 8 + 8):
            cx = gx0 + (c + 0.5) * cs
            d.add(Line(cx, ny - 6.5 * mm, ax + aw / 2, ay + 7.5 * mm, strokeColor=GREY_S, strokeWidth=0.4))
        _box(d, ax, ay, aw, 7.5 * mm, SAND, SAND_S)
        worst = max(nvals[g * 8:g * 8 + 8])
        _s(d, ax + aw / 2, ay + 4.2 * mm, "ADC (8 cols)", 6.6, True, anchor="middle")
        _s(d, ax + aw / 2, ay + 1.2 * mm, f"max n = {worst} → {int(adc_bits(worst, 1))} b", 6.4, anchor="middle")
    _s(d, gx0, 1.5 * mm, "Shared ADC: the worst column of the group sets the precision.  "
       "Digital outputs → shift-and-add over input bits and weight slices (logic die).", 6.6, col=MUTED)
    # right panel: formula + example
    rx = gx0 + n * cs + 30 * mm
    yy = top - 2 * mm
    for t, b, col in [("Per (OU, column) conversion", True, INK),
                      ("n = non-zero cells summed on the bitline", False, MUTED),
                      ("bits(n) = ceil( log2( n · (2^Bc − 1) + 1 ) )", True, ACCENT),
                      ("", False, INK),
                      ("Dense OU (n = k = 8), Bc = 1:  4 bits", False, INK),
                      (f"This OU, worst columns:  n = {max(nvals[:8])} and {max(nvals[8:])}", False, INK),
                      ("n = 0 (all cells pruned): no conversion", False, INK),
                      ("", False, INK),
                      ("The mask is fixed when the weights are", False, MUTED),
                      ("programmed, so every precision and every", False, MUTED),
                      ("skip is known offline (IMPLIED: needs a", False, MUTED),
                      ("per-OU precision table in the logic die).", False, MUTED)]:
        _s(d, rx, yy, t, 7.2, b, col)
        yy -= 4.2 * mm
    return d


# ----------------------------------------------------------------------------- page decoration
def on_page(c, doc):
    c.saveState()
    c.setFont("Arial", 7.5)
    c.setFillColor(MUTED)
    if doc.page > 1:
        c.drawString(20 * mm, A4[1] - 12 * mm, "SkipStack · Architecture, analog CIM model, ADC precision and status")
        c.drawRightString(A4[0] - 20 * mm, A4[1] - 12 * mm, DATE)
        c.setStrokeColor(RULE)
        c.line(20 * mm, A4[1] - 13.5 * mm, A4[0] - 20 * mm, A4[1] - 13.5 * mm)
    c.drawCentredString(A4[0] / 2, 10 * mm, f"{doc.page}")
    c.restoreState()


# ----------------------------------------------------------------------------- content
def build():
    s = []
    S = summary_rows()
    u = {p: ts(f"wanda_unstructured_s{p}") for p in (30, 40, 50, 60, 70, 80, 90)}
    un = {p: ts(f"wanda_unstructured_s{p}", True) for p in (30, 40, 50, 60, 70, 80, 90)}
    r80, r80n = ro("wanda_unstructured_s80")["methods"], ro("wanda_unstructured_s80", True)["methods"]
    r90, r90n = ro("wanda_unstructured_s90")["methods"], ro("wanda_unstructured_s90", True)["methods"]
    r70, r70n = ro("wanda_unstructured_s70")["methods"], ro("wanda_unstructured_s70", True)["methods"]
    sens = load_json(run("wanda_block32_s30") / "sensitivity.json")
    code_changes, n_untracked_runs = git_status()
    n_runs = len([p for p in RUNS.glob(PFX + "*/meta.json") if "ppl_wikitext2" in (load_json(p) or {})])

    def m(name):
        return meta(name).get("ppl_wikitext2")

    # ---------------- title + status box
    s += [Spacer(1, 4 * mm), P("SkipStack", title),
          P("Architecture, analog compute-in-memory model, ADC precision, and project status", subtitle),
          P(f"Status as of {DATE}", ParagraphStyle("d", parent=small, textColor=MUTED, spaceBefore=4)),
          Spacer(1, 4 * mm)]
    s.append(note_box([
        P("<b>Status at a glance</b>", ParagraphStyle("sb", parent=body, spaceAfter=3)),
        *bullets([
            "<b>Running now:</b> nothing. All experiments have finished.",
            f"<b>Completed:</b> {n_runs} pruning runs on SmolLM2-135M (dense WikiText-2 perplexity "
            f"{DENSE_PPL:.2f}): a Wanda unstructured sweep from 30 % to 90 %, a magnitude ablation, 2:4, block-16/32 "
            "(global and output-balanced), and five runs with layer 0 kept dense. Every run has crossbar statistics "
            "for its real masks and for an i.i.d. null model; 15 runs also have reordering analyses.",
            "<b>What SkipStack is today:</b> a workload model plus a study of pruning masks at crossbar granularity "
            "(tiles, operation units, ADC conversions and ADC bits). <b>It is not yet a circuit or energy "
            "simulator:</b> there are no J/token, latency or area numbers, and all perplexities are FP16 digital "
            "inference with the masks applied.",
            "<b>Headline results:</b> in natural order, real masks look random on the crossbar. A function-preserving "
            "row reordering reveals latent structure (at 80 % sparsity, "
            f"{pc(r80['greedy']['all']['m128']['k16']['conv_skip'], 0)} of k = 16 conversions become skippable, "
            f"against {pc(r80n['greedy']['all']['m128']['k16']['conv_skip'], 0)} for random masks). 2:4 gives a "
            "fixed 3-bit ADC precision. Crossbar-sized blocks collapse accuracy on this small model.",
            "<b>Next:</b> OU-shaped (k × 1) pruning, reorder-then-prune, TinyLlama-1.1B and then Llama-2-7B, "
            "INT8/INT4 quantisation, and the energy/area model that fixes the OPEN parameters in this document.",
        ]),
    ]))
    s += [Spacer(1, 3 * mm),
          P("<b>How to read this document.</b> Every architectural parameter is labelled: "
            f"{DEF} means it is written down in docs/WORKLOAD.md or in the code (the source is cited); "
            f"{IMP} means the code assumes it without stating it; {OPN} means it has not been decided and will be "
            "fixed in the energy/architecture-model phase. No device numbers (conductances, on/off ratios, ADC energy "
            "or area, technology node, link bandwidth, die counts) have been chosen yet, so none appear here.")]

    # ---------------- 1. status
    s += [P("1  Status", h1), P("1.1  Code", h2)]
    tools = [
        ["Module", "What it does", "State"],
        ["skipstack/workload.py", "Model shapes, MACs and KV bytes per token, slices per weight (Eq. 1), dense array "
         "count (Eq. 2), GPU roofline bound", "committed"],
        ["skipstack/prune.py", "Layer-streamed Wanda / magnitude pruning and WikiText-2 perplexity; patterns: "
         "unstructured, N:M, blockB, <b>oblockB</b> (output-balanced blocks), <b>--dense-layers</b>", "modified, uncommitted"],
        ["skipstack/tilestats.py", "Tile, row/column segment, OU-conversion and ADC-bit statistics; i.i.d. null "
         "model; padding excluded", "committed"],
        ["skipstack/reorder.py", "Function-preserving row/column permutations (rowsort, greedy, greedy+colsort) "
         "and their effect on the statistics", "new, uncommitted"],
        ["skipstack/sensitivity.py", "Perplexity with a run's masks applied to one projection type or one layer "
         "at a time", "new, uncommitted"],
        ["skipstack/summary.py", "One table over all runs, written to runs/summary.csv", "new, uncommitted"],
        ["scripts/smollm2_sweep.sh", "The SmolLM2 experiment matrix; finished runs are skipped on re-launch",
         "new, uncommitted"],
    ]
    s += [tab(tools, [40 * mm, 100 * mm, 30 * mm]),
          P(f"Uncommitted code changes (git status): {', '.join(l[3:] for l in code_changes) or 'none'}; plus "
            f"{n_untracked_runs} untracked entries under runs/. Nothing has been committed since the initial commit.",
            caption)]

    s += [P("1.2  Results of all runs (SmolLM2-135M)", h2),
          P("Crossbar statistics at tile m = 128 and OU height k = 8, Bc = 1 bit per cell, 8 columns per ADC. "
            "<i>Skip</i> is the fraction of (OU, column) ADC conversions whose k cells are all pruned; "
            "<i>reordered</i> applies the greedy row clustering of reorder.py; <i>bits/grp</i> is the mean "
            "mask-aware ADC precision with a shared ADC (section 4). <i>Null</i> is an i.i.d. mask of identical "
            "density.")]
    rows = [["Run", "Spars.", "PPL", "Row CV", "Empty 32×32 tiles", "Skip real", "Skip null", "Skip reord. real",
             "Skip reord. null", "Bits/grp real", "Bits/grp null"]]
    groups, i = [], 1
    for item in ORDER:
        if item is None:
            groups.append(i)
            continue
        name, label = item
        r = S.get(name, {})
        rows.append([label, num(r.get("sparsity"), 3), ppl_str(float(r["ppl"]) if r.get("ppl") else None),
                     num(r.get("rowCV_real"), 3), pc(float(r["empty_tile_m32_real"]) if r.get("empty_tile_m32_real") else None),
                     pc(float(r["skip_k8_real"]) if r.get("skip_k8_real") else None),
                     pc(float(r["skip_k8_null"]) if r.get("skip_k8_null") else None),
                     pc(float(r["skip_k8_greedy_real"]) if r.get("skip_k8_greedy_real") else None),
                     pc(float(r["skip_k8_greedy_null"]) if r.get("skip_k8_greedy_null") else None),
                     num(r.get("bits_grp_k8_real")), num(r.get("bits_grp_k8_null"))])
        i += 1
    s += [tab(rows, [37 * mm, 11 * mm, 19.5 * mm, 11 * mm, 14 * mm, 12.5 * mm, 12.5 * mm, 13.5 * mm, 13.5 * mm,
                     12.75 * mm, 12.75 * mm], fs=7.2, right_from=1, groups=groups),
          P(f"Dense perplexity {DENSE_PPL:.2f} (full WikiText-2 test set, 148 × 2048 tokens). † Perplexity above "
            "about 10<super>4</super> means the model is producing garbage; differences between such values carry no "
            "meaning. Calibration: 128 × 2048-token WikiText-2 windows (in-domain; C4 comes with Llama-2-7B). "
            "Runs with layer 0 dense have slightly lower overall sparsity (0.48) and no reordering analysis yet.",
            caption)]

    lay = sens["by_layer"]
    med = sorted(lay.values())[len(lay) // 2]
    s += [P("1.3  Findings so far", h2),
          *bullets([
              f"<b>In natural order, real masks look random on the crossbar.</b> From 30 % to 90 % sparsity the "
              f"skippable-conversion fraction matches the i.i.d. null (at 90 %: {pc(u[90]['all']['m128']['k8']['conv_skip'])} "
              f"vs {pc(un[90]['all']['m128']['k8']['conv_skip'])}), and no 32 × 32 tile is ever empty.",
              "<b>Wanda prunes some input channels much more than others.</b> Row-density CV grows from "
              f"{u[30]['all']['row_density_cv']:.2f} at 30 % to {u[90]['all']['row_density_cv']:.2f} at 90 % (null: "
              f"{un[90]['all']['row_density_cv']:.2f}). Magnitude pruning halves it "
              f"({float(S['magnitude_unstructured_s50']['rowCV_real']):.3f} vs "
              f"{float(S['wanda_unstructured_s50']['rowCV_real']):.3f} at 50 %), so the activation-norm term of the "
              "Wanda metric is the cause.",
              "<b>Reordering reveals the hidden structure.</b> Permuting crossbar rows does not change the layer's "
              "function. After reordering, k = 16 skippable conversions reach "
              f"{pc(r70['greedy']['all']['m128']['k16']['conv_skip'])} / {pc(r80['greedy']['all']['m128']['k16']['conv_skip'])} / "
              f"{pc(r90['greedy']['all']['m128']['k16']['conv_skip'])} at 70 / 80 / 90 % (reordered null: "
              f"{pc(r70n['greedy']['all']['m128']['k16']['conv_skip'])} / {pc(r80n['greedy']['all']['m128']['k16']['conv_skip'])} / "
              f"{pc(r90n['greedy']['all']['m128']['k16']['conv_skip'])}), and at 90 % "
              f"{pc(r90['greedy']['all']['m32']['empty_tiles'])} of 32 × 32 tiles become empty (null: 0 %). A simple "
              f"sort by row density gets almost the same "
              f"({pc(r90['rowsort']['all']['m128']['k16']['conv_skip'])} at 90 %).",
              "<b>Caveat:</b> SmolLM2-135M is already unusable at these sparsities (PPL "
              f"{ppl_str(m('wanda_unstructured_s70'))} at 70 %). Whether a larger model keeps usable accuracy "
              "where the gains appear is the key open question.",
              "<b>2:4 fixes the ADC precision.</b> Every k = 8 OU column holds exactly 4 non-zero cells, so every "
              "conversion needs exactly 3 bits instead of 4 (Bc = 1). Reordering breaks this guarantee, so N:M masks "
              "may only be permuted in whole M-row groups.",
              f"<b>Crossbar-sized blocks collapse accuracy on this model.</b> Block-32 at 30 % gives PPL "
              f"{ppl_str(m('wanda_block32_s30'))}. Output-balanced ranking does not help, and the largest weights are "
              f"all kept, so neither explains it. With one projection type pruned at a time the worst is "
              f"gate_proj (PPL {sens['by_projection']['mlp.gate_proj']:.0f} against {sens['dense']:.1f} dense on 16 windows); "
              f"with one layer at a time, layer 0 alone gives {lay['0']:.0f}, layer 29 {lay['29']:.1f}, and the median "
              f"layer {med:.1f}. The collapse is layer-0 sensitivity plus moderate damage compounding over the other "
              f"layers. Keeping layer 0 dense improves block-32 30 % to {ppl_str(m('wanda_block32_s30_dense0'))}, "
              f"still unusable, and unstructured 50 % from {m('wanda_unstructured_s50'):.2f} to "
              f"{m('wanda_unstructured_s50_dense0'):.2f}.",
          ]),
          P("1.4  Next steps", h2),
          *bullets([
              "<b>OU-shaped pruning:</b> zero whole k × 1 segments (one OU, one column), the exact unit of a skipped "
              "conversion, instead of 32 × 32 tiles; with and without reordering first.",
              "<b>Reorder, then prune:</b> fix a row order from calibration activation norms, then apply "
              "crossbar-aligned patterns.",
              "<b>Larger models:</b> TinyLlama-1.1B sweeps, then Llama-2-7B with C4 calibration, checked against the "
              "published Wanda numbers.",
              "<b>Quantisation:</b> INT8 and INT4 weights, so that the bit slices and the ADC statistics use the real "
              "cell values instead of the mask alone.",
              "<b>Energy / area model:</b> fix the OPEN parameters of section 6 and turn arrays, conversions and "
              "ADC bits into mm², J/token and tokens/s.",
          ])]

    # ---------------- 2. architecture
    s += [P("2  Architecture", h1),
          P("SkipStack is a 3D-stacked memory with in-memory compute for pruned LLM inference (docs/WORKLOAD.md). "
            "Each kind of data sits on the die type that suits it: the static, pruned weights in analog crossbars "
            "that compute where they are stored, the growing KV cache in DRAM with digital compute next to the "
            "banks, and the control and digital glue in a base logic die."),
          stack_diagram(),
          P("Figure 1. Logical organisation. The die types and their roles are DEFINED; the number of dies, the "
            "vertical-link technology and bandwidth, and the host link are OPEN.", caption)]
    roles = [
        ["Component", "Role", "Status", "Source"],
        ["Analog CIM dies", "ReRAM or PCM 1T1R crossbars hold the pruned decoder projections; weights are "
         "programmed once and stay in place", DEF, "WORKLOAD.md intro"],
        ["Cell technology", "ReRAM vs PCM is not chosen; both are listed", OPN, "WORKLOAD.md intro"],
        ["DRAM dies", "KV cache with near-bank digital compute (attention q·K and p·V in decode)", DEF,
         "WORKLOAD.md intro"],
        ["KV format", "FP16 (2 bytes) in the analytic KV-traffic estimate", DEF, "workload.py decode_cost"],
        ["Base logic die", "sparse indexing, routing, accumulation, control", DEF, "WORKLOAD.md intro"],
        ["Shift-and-add", "recombining bit slices and input bits digitally after the ADC", IMP,
         "follows from Eq. 1 bit slicing"],
        ["Row permutation", "reordering is applied as input routing in the logic die, at no accuracy cost", IMP,
         "reorder.py docstring"],
        ["Skip / precision control", "per-OU skip flags and ADC precisions stored at programming time", IMP,
         "tilestats.py metrics"],
        ["Embeddings, lm_head", "stay dense (not pruned)", DEF, "WORKLOAD.md §2"],
        ["Where embeddings / lm_head run", "crossbar, logic die or host", OPN, "–"],
        ["Norms, RoPE, softmax, SiLU, residual adds", "digital; which die runs them is not decided", OPN, "–"],
        ["Prefill", "reported separately or offloaded to the host", DEF, "WORKLOAD.md §1"],
        ["Batch / context", "decode at batch 1–8, context 2K and 4K", DEF, "WORKLOAD.md §1"],
        ["Die counts, link bandwidth, node", "not chosen", OPN, "–"],
    ]
    s += [tab(roles, [38 * mm, 76 * mm, 18 * mm, 38 * mm], fs=7.8),
          P("Table 1. Architectural components and their status.", caption)]
    s += [KeepTogether([
        P("2.1  One decode token through one decoder layer", h2),
        P("All seven projections are matrix–vector products on the analog crossbars. The two attention "
          "operations that read the KV cache run next to the DRAM banks, because the cache grows with the context "
          "and is rewritten every token, which suits DRAM rather than non-volatile cells. The nonlinear and "
          "element-wise steps are digital; their placement is OPEN."),
        dataflow_diagram(),
        P("Figure 2. Decode dataflow through one Llama-style decoder layer (the layer structure used by all five "
          "models in workload.py).", caption)])]

    # ---------------- 3. analog CIM model
    s += [P("3  The analog CIM model", h1),
          P("3.1  Mapping a weight matrix onto crossbars", h2),
          P("A PyTorch <font name='Mono'>nn.Linear</font> weight has shape [out, in]. On a crossbar the inputs drive "
            "the rows and the outputs are read on the columns, so the matrix stored is W<super>T</super>, with "
            f"R = in rows and C = out columns {DEF} (WORKLOAD.md §4). N:M groups therefore run along crossbar rows: "
            "every aligned M-row OU holds exactly N non-zero weights per column. The matrix is cut into m × m tiles "
            f"with m {IN} {{32, 64, 128, 256}}. These are the tile sizes the statistics sweep over, not a design "
            f"choice; the physical array size is {OPN}."),
          P("3.2  Bit slicing and differential encoding", h2),
          P(f"A B<sub>w</sub>-bit weight is split over cells of B<sub>c</sub> bits each, and differential encoding "
            f"uses a positive and a negative array (δ = 1) {DEF} (workload.py <font name='Mono'>slices_per_weight</font>):"),
          P(f"<b>Eq. 1</b>&nbsp;&nbsp; S = {CL}B<sub>w</sub> / B<sub>c</sub>{CR} · (1 + δ)", ParagraphStyle(
              "eq1", parent=body, leftIndent=18)),
          P(f"<b>Eq. 2</b>&nbsp;&nbsp; arrays = Σ over projections of {CL}R / m{CR} · {CL}C / m{CR} · S",
            ParagraphStyle("eq2", parent=body, leftIndent=18)),
          P(f"WORKLOAD.md fixes INT8 as the main weight precision and INT4 as the second, and allows 1–2 bits per "
            f"cell with differential encoding {DEF}. The resulting slice counts:")]
    srows = [["Weight precision", "Bits / cell", "S (slices per weight, differential)"]]
    for wb in (8, 4):
        for bc in (2, 1):
            srows.append([f"INT{wb}", str(bc), str(slices_per_weight(wb, bc, True))])
    s += [KeepTogether([tab(srows, [40 * mm, 30 * mm, 50 * mm], right_from=1),
          P("Table 2. Slices per weight (Eq. 1). The workload table uses INT8 at 2 bits/cell (S = 8); the ADC "
            "statistics in section 4 use Bc = 1 (see the inconsistency note in section 4.5).", caption)])]
    arows = [["Model", "Prunable weights", "GMAC / token", "Arrays m=256, S=8", "Arrays m=256, S=16",
              "Arrays m=128, S=8", "Arrays m=256, S=4 (INT4)"]]
    for cfg in MODELS.values():
        c = decode_cost(cfg, 4096)
        arows.append([cfg.name, f"{cfg.linear_params / 1e9:.2f} B", f"{c['linear_GMAC']:.2f}",
                      f"{dense_arrays(cfg, 256, 8):,}", f"{dense_arrays(cfg, 256, 16):,}",
                      f"{dense_arrays(cfg, 128, 8):,}", f"{dense_arrays(cfg, 256, 4):,}"])
    s += [tab(arows, [27 * mm, 22 * mm, 20 * mm, 25 * mm, 25 * mm, 25 * mm, 26 * mm], fs=7.6, right_from=1),
          P("Table 3. Dense array counts for the decoder projections only (Eq. 2; embeddings and lm_head are "
            "excluded). Pruning reduces these only where whole tiles become empty.", caption)]
    s += [KeepTogether([
        P("3.3  Operation units and the ADC path", h2),
        P(f"Not all rows of a tile are switched on at once. An <b>operation unit (OU)</b> activates k rows "
          f"together, with k {IN} {{8, 16, 32, 64}} in the analysis {DEF} (tilestats.py <font name='Mono'>OU_HEIGHTS</font>). "
          "Each column then sums the currents of its k cells, and one ADC conversion digitises that sum. Every "
          "(OU, column) pair is therefore one conversion, the unit that sparsity can remove or cheapen. ADCs are "
          f"shared by 8 adjacent columns in the analysis {DEF} (tilestats.py <font name='Mono'>--adc-group</font>); "
          f"the real sharing ratio is {OPN}."),
        crossbar_diagram(),
        P("Figure 3. One tile with an active OU. Dark cells hold non-zero weight slices. The column with n = 0 "
          "needs no conversion; each shared ADC is set by the largest n in its group. The pattern is illustrative, "
          "not taken from a model.", caption)])]

    # ---------------- 4. ADC bits
    head4 = [P("4  ADC precision", h1),
          P("4.1  The precision formula", h2),
          P(f"A conversion must resolve every possible bitline sum. With n non-zero cells of B<sub>c</sub> bits each "
            f"and a 1-bit input on every row, the sum ranges over 0 … n·(2<super>Bc</super> − 1), so {DEF} "
            "(tilestats.py <font name='Mono'>adc_bits</font>):"),
          P(f"<b>bits(n) = {CL}log<sub>2</sub>(n · (2<super>Bc</super> − 1) + 1){CR}</b>",
            ParagraphStyle("eq3", parent=body, leftIndent=18))]
    drow = [["OU height k (dense: n = k)", "Dense, Bc = 1", "Dense, Bc = 2", "2:4 (n = k/2), Bc = 1",
             "2:4 (n = k/2), Bc = 2"]]
    for kk in (8, 16, 32, 64):
        drow.append([str(kk), str(int(adc_bits(kk, 1))), str(int(adc_bits(kk, 2))), str(int(adc_bits(kk // 2, 1))),
                     str(int(adc_bits(kk // 2, 2)))])
    s += [KeepTogether(head4 + [tab(drow, [44 * mm, 28 * mm, 28 * mm, 35 * mm, 35 * mm], right_from=1),
          P("Table 4. ADC bits for a dense OU and for a 2:4 OU, from the formula.", caption)]),
          P("4.2  Assumptions built into the formula", h2),
          *bullets([
              f"{IMP} <b>Bit-serial inputs, 1 bit per cycle.</b> A multi-bit DAC input would add bits. The input "
              f"(activation) precision itself is {OPN}.",
              f"{IMP} <b>Full-range conversion:</b> no clipping or truncation of partial sums. Many CIM designs clip "
              "to save ADC bits at some accuracy cost; this analysis does not.",
              f"{IMP} <b>Ideal devices:</b> every cell is exactly 0 or one of 2<super>Bc</super> − 1 levels; no "
              "noise, variation, IR drop or ADC non-linearity.",
              f"{IMP} <b>n counts non-zero weights in the mask,</b> and each is treated as a full-scale cell in every "
              "slice. This is conservative: a non-zero weight can have zero-valued slices, and with differential "
              "encoding each weight occupies only its positive or its negative array. Real quantised weights will "
              "need fewer bits than reported here.",
              f"{IMP} <b>Conversions per OU column scale with input bits × S</b> for every pattern alike, so the "
              "ratios reported here (skip fractions, mean bits) do not depend on them.",
          ]),
          P("4.3  Mask-aware precision", h2),
          P("The mask is fixed when the weights are programmed, so the n of every (OU, column) pair is known offline. "
            "Two ways to use it are measured (tilestats.py):"),
          *bullets([
              "<b>Per conversion:</b> each conversion runs at bits(n); a skipped conversion (n = 0) counts as 0 "
              "bits. The reported value is the mean over all conversions, skipped ones included.",
              "<b>Shared ADC:</b> 8 columns share one ADC, whose precision for that OU is set by the largest n in "
              "the group. This is the more realistic number, because ADCs are rarely per-column.",
          ])]
    brow = [["Masks (m = 128, k = 8, Bc = 1)", "Skip real", "Skip null", "Bits/conv real", "Bits/conv null",
             "Bits/grp real", "Bits/grp null", "Bits/grp after rowsort"]]
    for p in (30, 50, 70, 80, 90):
        a, b = u[p]["all"]["m128"]["k8"], un[p]["all"]["m128"]["k8"]
        rs = ro(f"wanda_unstructured_s{p}")
        rsv = rs["methods"]["rowsort"]["all"]["m128"]["k8"]["adc_bits_mask_shared_group"] if rs else None
        brow.append([f"Wanda unstructured {p} %", pc(a["conv_skip"]), pc(b["conv_skip"]),
                     f"{a['adc_bits_mask_per_conv']:.2f}", f"{b['adc_bits_mask_per_conv']:.2f}",
                     f"{a['adc_bits_mask_shared_group']:.2f}", f"{b['adc_bits_mask_shared_group']:.2f}", num(rsv)])
    t24, t24n = ts("wanda_2-4")["all"]["m128"]["k8"], ts("wanda_2-4", True)["all"]["m128"]["k8"]
    brow.append(["Wanda 2:4", pc(t24["conv_skip"]), pc(t24n["conv_skip"]), f"{t24['adc_bits_mask_per_conv']:.2f}",
                 f"{t24n['adc_bits_mask_per_conv']:.2f}", f"{t24['adc_bits_mask_shared_group']:.2f}",
                 f"{t24n['adc_bits_mask_shared_group']:.2f}", "(breaks 2:4)"])
    s += [P("4.4  Measured mask-aware precision", h2),
          tab(brow, [40 * mm, 17 * mm, 17 * mm, 19 * mm, 19 * mm, 18 * mm, 18 * mm, 22 * mm], fs=7.6, right_from=1),
          P("Table 5. ADC statistics from the run masks (dense: 4 bits per conversion). Bits per conversion are "
            "almost identical for real and random masks: the saving there is a density effect. With a shared ADC, "
            "real masks need fewer bits at high sparsity, and row sorting cuts the shared precision further "
            f"(at 90 %: {u[90]['all']['m128']['k8']['adc_bits_mask_shared_group']:.2f} → "
            f"{ro('wanda_unstructured_s90')['methods']['rowsort']['all']['m128']['k8']['adc_bits_mask_shared_group']:.2f} "
            "bits). 2:4 is the only pattern with the same precision for every conversion.", caption)]

    bc_rows = [["Masks", "Kind", "Bc=1 dense", "Bc=1 per conv", "Bc=1 shared", "Bc=2 dense", "Bc=2 per conv",
                "Bc=2 shared"]] + bits_compare()
    s += [KeepTogether([P("4.5  Inconsistency to resolve: bits per cell", h2),
          note_box([P("<b>The workload table and the ADC statistics assume different cells.</b> workload.py prints "
                      "array counts for INT8 at <b>2 bits/cell</b> (S = 8), while tilestats.py defaults to "
                      "<b>Bc = 1</b>. Every ADC number above uses Bc = 1. The two must be unified before the energy "
                      "model: Bc = 2 halves the slices and arrays, but each conversion needs about one more bit. "
                      "Table 6 recomputes the key runs at both settings from the same masks.",
                      ParagraphStyle("nb", parent=body, spaceAfter=0))]),
          Spacer(1, 2 * mm),
          tab(bc_rows, [30 * mm, 20 * mm, 20 * mm, 20 * mm, 20 * mm, 20 * mm, 20 * mm, 20 * mm], fs=7.6, right_from=2),
          P("Table 6. ADC bits at m = 128, k = 8, recomputed at build time for Bc = 1 and Bc = 2. Skip fractions do "
            "not depend on Bc. 2:4 stays deterministic at both: 3 bits (Bc = 1) or 4 bits (Bc = 2), always one bit "
            "below dense.", caption)])]

    # ---------------- 5. limitations
    s += [P("5  What is not modelled yet", h1),
          *bullets([
              "<b>Accuracy is digital FP16.</b> Every perplexity comes from FP16 inference with the masks applied. "
              "There is no INT8/INT4 weight quantisation yet, and no analog effects on accuracy.",
              "<b>No analog non-idealities:</b> device noise, conductance variation and drift, IR drop on long "
              "lines, ADC quantisation or clipping of partial sums, and DAC non-linearity are all absent.",
              "<b>No energy, latency or area numbers.</b> Arrays, skipped conversions and ADC bits are counted, but "
              "not converted into joules, seconds or mm².",
              "<b>The KV side is analytic only:</b> bytes per token and per context from workload.py; there is no "
              "DRAM or near-bank compute model yet.",
              "<b>Mask-only ADC statistics:</b> n comes from the mask, not from quantised cell values (section 4.2), "
              "so the reported bits are upper bounds.",
              "<b>One small model:</b> all results are SmolLM2-135M with in-domain calibration; the primary model "
              "(Llama-2-7B) has not been run.",
          ])]

    # ---------------- 6. open parameters
    opens = [
        ["Parameter", "Status", "Why it matters", "How it will be fixed (proposed)"],
        ["Cell technology (ReRAM vs PCM)", OPN, "levels per cell, read energy, variation", "literature survey; pick one "
         "baseline and treat the other as a sensitivity case"],
        ["Bits per cell Bc", "DEFINED range 1–2; default inconsistent", "slices (Eq. 1) and ADC bits (Table 6)",
         "choose one default for both tools; report the other as an ablation"],
        ["Physical array size m", OPN, "array count, IR drop, ADC sharing", "sweep 64–256 in the energy model"],
        ["OU height k", OPN, "conversions per MVM, ADC bits, skip potential", "sweep 8–64 (already in the statistics)"],
        ["Input / activation precision and DAC", OPN, "input cycles; bits per conversion", "set with the INT8/INT4 "
         "quantisation experiments"],
        ["ADC type, energy, area; columns per ADC", OPN, "dominant cost of analog CIM", "take from a published CIM "
         "estimation framework or measured ADC designs (to be selected)"],
        ["Partial-sum clipping", OPN, "trades ADC bits for accuracy", "evaluate alongside quantisation"],
        ["Dies per type, vertical-link and host-link bandwidth", OPN, "capacity, tokens/s", "size from the Llama-2-7B "
         "array count (Table 3) and decode traffic"],
        ["Placement of norms, RoPE, softmax, SiLU, lm_head", OPN, "data movement between dies", "decide in the "
         "dataflow model; logic die is the default candidate"],
        ["Technology node", OPN, "all energy and area numbers", "fixed together with the estimation framework"],
    ]
    s += [P("6  Open parameters and how the next phase fixes them", h1),
          tab(opens, [40 * mm, 26 * mm, 44 * mm, 60 * mm], fs=7.6),
          P("Table 7. Parameters that must be chosen before SkipStack can report J/token, tokens/s and mm². "
            "The right-hand column is a proposal, not a decision.", caption)]
    return s


def main():
    doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm, topMargin=19 * mm,
                            bottomMargin=17 * mm, title="SkipStack: Architecture, Analog CIM Model and Status",
                            author="SkipStack project", subject="Architecture and status")
    doc.build(build(), onFirstPage=on_page, onLaterPages=on_page)
    print(OUT)


if __name__ == "__main__":
    main()
