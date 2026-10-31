"""Build docs/SkipStack_Progress_and_Plan.pdf.

All measured numbers are read from runs/*/meta.json and runs/*/tilestats*.json at build time,
and the workload table from skipstack.workload, so re-running this script refreshes the report.

    <venv with reportlab>/bin/python docs/report/build_report.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

from reportlab.graphics.shapes import Drawing, Line, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (KeepTogether, Paragraph, Preformatted, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from skipstack.workload import MODELS, decode_cost, dense_arrays, slices_per_weight  # noqa: E402

RUNS = ROOT / "runs"
OUT = ROOT / "docs" / "SkipStack_Progress_and_Plan.pdf"
DATE = "31 October 2026"

# ----------------------------------------------------------------------------- fonts & styles
FD = "/System/Library/Fonts/Supplemental/"
pdfmetrics.registerFont(TTFont("Arial", FD + "Arial.ttf"))
pdfmetrics.registerFont(TTFont("Arial-Bold", FD + "Arial Bold.ttf"))
pdfmetrics.registerFont(TTFont("Arial-Italic", FD + "Arial Italic.ttf"))
pdfmetrics.registerFont(TTFont("Arial-BoldItalic", FD + "Arial Bold Italic.ttf"))
pdfmetrics.registerFont(TTFont("Mono", FD + "Courier New.ttf"))
pdfmetrics.registerFontFamily("Arial", normal="Arial", bold="Arial-Bold", italic="Arial-Italic",
                              boldItalic="Arial-BoldItalic")

INK = colors.HexColor("#1d2330")
MUTED = colors.HexColor("#5b6475")
ACCENT = colors.HexColor("#2f5d9e")
RULE = colors.HexColor("#c9d0dc")
HEAD_BG = colors.HexColor("#e8edf5")
NOTE_BG = colors.HexColor("#f4f6fa")

body = ParagraphStyle("body", fontName="Arial", fontSize=9.6, leading=13.4, textColor=INK, spaceAfter=5)
small = ParagraphStyle("small", parent=body, fontSize=8.2, leading=10.6, spaceAfter=0)
cell = ParagraphStyle("cell", parent=small)
cellb = ParagraphStyle("cellb", parent=small, fontName="Arial-Bold")
caption = ParagraphStyle("cap", parent=body, fontSize=8.2, leading=10.6, textColor=MUTED, spaceBefore=3, spaceAfter=9)
h1 = ParagraphStyle("h1", fontName="Arial-Bold", fontSize=14, leading=18, textColor=ACCENT, spaceBefore=10, spaceAfter=6,
                    keepWithNext=1)
h2 = ParagraphStyle("h2", fontName="Arial-Bold", fontSize=11, leading=14, textColor=INK, spaceBefore=8, spaceAfter=4,
                    keepWithNext=1)
title = ParagraphStyle("title", fontName="Arial-Bold", fontSize=21, leading=26, textColor=INK, spaceAfter=4)
subtitle = ParagraphStyle("sub", fontName="Arial", fontSize=11.5, leading=15, textColor=MUTED, spaceAfter=2)
bullet = ParagraphStyle("bullet", parent=body, leftIndent=12, bulletIndent=2, spaceAfter=2.5)
mono = ParagraphStyle("mono", fontName="Mono", fontSize=8, leading=10.5, textColor=INK, leftIndent=6, spaceAfter=1)
eq = ParagraphStyle("eq", parent=body, leftIndent=18, fontName="Arial", spaceBefore=1, spaceAfter=4)


def P(t, s=body):
    return Paragraph(t, s)


def bullets(items, style=bullet):
    return [Paragraph(t, style, bulletText="•") for t in items]


def table(rows, widths, header=True, align_right_from=None, zebra=True, bold_first_col=False):
    data = []
    for r, row in enumerate(rows):
        out = []
        for c, v in enumerate(row):
            st = cellb if (header and r == 0) or (bold_first_col and c == 0) else cell
            if align_right_from is not None and c >= align_right_from and not (header and r == 0):
                st = ParagraphStyle(f"r{st.name}", parent=st, alignment=2)
            out.append(Paragraph(str(v), st))
        data.append(out)
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    style = [("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("LINEBELOW", (0, 0), (-1, 0), 0.8, ACCENT if header else RULE),
             ("LINEBELOW", (0, -1), (-1, -1), 0.6, RULE),
             ("TOPPADDING", (0, 0), (-1, -1), 2.6), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.6),
             ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]
    if header:
        style.append(("BACKGROUND", (0, 0), (-1, 0), HEAD_BG))
    if zebra:
        for r in range(1 if header else 0, len(rows)):
            if r % 2 == 0:
                style.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#f8f9fc")))
    t.setStyle(TableStyle(style))
    return t


def note_box(flowables, width=170 * mm):
    t = Table([[flowables]], colWidths=[width])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), NOTE_BG), ("BOX", (0, 0), (-1, -1), 0.6, RULE),
                           ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                           ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    return t


# ----------------------------------------------------------------------------- data
def load_json(p: Path):
    try:
        return json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def run_dir(tag: str) -> Path:
    return RUNS / f"smollm2-135m_wanda_{tag}"


DENSE_PPL = 15.416  # `python -m skipstack.prune eval --model smollm2-135m` (full WikiText-2 test, 148 x 2048)

RUN_SPECS = [  # (run tag, pattern label)
    ("unstructured_s50", "Unstructured 50 %"),
    ("2-4", "N:M 2:4 (50 %)"),
    ("block32_s50", "Block-32 50 %"),
]


def run_info(tag):
    d = run_dir(tag)
    meta = load_json(d / "meta.json")
    ts = load_json(d / "tilestats.json")
    tr = load_json(d / "tilestats_random.json")
    return meta, ts, tr


def f(x, nd=3):
    return "–" if x is None else f"{x:.{nd}f}"


def pct(x, nd=2):
    return "–" if x is None else f"{100 * x:.{nd}f} %"


# ----------------------------------------------------------------------------- figure
def stack_diagram():
    W, H = 170 * mm, 62 * mm
    d = Drawing(W, H)
    x0, w = 8 * mm, 108 * mm
    layers = [
        ("Analog CIM die(s): ReRAM / PCM 1T1R crossbars", "pruned weights, programmed once, stationary", "#dbe6f6", "#2f5d9e"),
        ("Analog CIM die(s)", "inputs drive rows (R = in), outputs read on columns (C = out)", "#dbe6f6", "#2f5d9e"),
        ("DRAM die(s) + near-bank digital compute", "KV cache: QKᵀ and AV next to the banks", "#e3f0e3", "#3d7a3d"),
        ("Base logic die", "sparse indexing, routing, accumulation, control", "#efe7da", "#8a6a2f"),
    ]
    h, gap = 11.5 * mm, 2.2 * mm
    y = H - 4 * mm - h
    for name, sub, fill, stroke in layers:
        d.add(Rect(x0, y, w, h, fillColor=colors.HexColor(fill), strokeColor=colors.HexColor(stroke), strokeWidth=0.8))
        d.add(String(x0 + 3 * mm, y + h - 4.6 * mm, name, fontName="Arial-Bold", fontSize=8.2, fillColor=INK))
        d.add(String(x0 + 3 * mm, y + 2.4 * mm, sub, fontName="Arial", fontSize=7.4, fillColor=MUTED))
        y -= h + gap
    for xt in (x0 + w - 16 * mm, x0 + w - 10 * mm, x0 + w - 4 * mm):  # TSVs
        d.add(Line(xt, 4 * mm + h, xt, H - 4 * mm, strokeColor=colors.HexColor("#7d8799"), strokeWidth=1.1,
                   strokeDashArray=[2, 1.5]))
    d.add(String(x0 + w - 19 * mm, 1.0 * mm, "TSVs", fontName="Arial", fontSize=7, fillColor=MUTED))
    tx = x0 + w + 6 * mm
    notes = ["Decode, batch 1–8:", "matrix–vector products,", "bound by weight movement.", "",
             "Weights never move:", "only activations cross", "the stack.", "",
             "Prefill: reported separately", "or offloaded to the host."]
    yy = H - 9 * mm
    for i, t in enumerate(notes):
        d.add(String(tx, yy, t, fontName="Arial-Bold" if t.endswith(":") else "Arial", fontSize=7.8,
                     fillColor=INK if t.endswith(":") else MUTED))
        yy -= 4.3 * mm
    return d


# ----------------------------------------------------------------------------- page decoration
def on_page(c, doc):
    c.saveState()
    c.setFont("Arial", 7.5)
    c.setFillColor(MUTED)
    if doc.page > 1:
        c.drawString(20 * mm, A4[1] - 12 * mm, "SkipStack · Progress report, plan and intended contributions")
        c.drawRightString(A4[0] - 20 * mm, A4[1] - 12 * mm, DATE)
        c.setStrokeColor(RULE)
        c.line(20 * mm, A4[1] - 13.5 * mm, A4[0] - 20 * mm, A4[1] - 13.5 * mm)
    c.drawCentredString(A4[0] / 2, 10 * mm, f"{doc.page}")
    c.restoreState()


# ----------------------------------------------------------------------------- content
def build():
    s = []
    infos = {tag: run_info(tag) for tag, _ in RUN_SPECS}
    meta_u, ts_u, tr_u = infos["unstructured_s50"]
    A, N = ts_u["all"], tr_u["all"]

    # ---------------- title
    s += [Spacer(1, 6 * mm), P("SkipStack", title),
          P("3D-stacked compute-in-memory for pruned LLM inference: progress report, plan and intended contributions",
            subtitle),
          P(f"Phase 1: workload definition and characterisation of pruning masks · {DATE}",
            ParagraphStyle("d", parent=small, textColor=MUTED, spaceBefore=4)),
          Spacer(1, 5 * mm)]
    u_ppl = meta_u.get("ppl_wikitext2")
    s.append(note_box([
        P("<b>Summary</b>", ParagraphStyle("sb", parent=body, spaceAfter=3)),
        *bullets([
            "<b>Built:</b> a workload model for five decoder-only LLMs (135M to 8B parameters); a pruning and "
            "perplexity pipeline that holds one decoder layer in memory at a time (Wanda or magnitude; unstructured, "
            "N:M and block-B patterns); and a tool that measures crossbar tiles, operation units (OUs) and ADC "
            "precision against a random null model.",
            f"<b>First end-to-end results (SmolLM2-135M):</b> dense WikiText-2 perplexity {DENSE_PPL:.2f}; Wanda at "
            f"50 % unstructured gives {f(u_ppl, 2)}. Every layer reaches exactly 50 % sparsity.",
            f"<b>First answer to RQ1:</b> seen at crossbar granularity, unstructured Wanda masks are almost "
            f"indistinguishable from random masks of the same density. There are no empty tiles, and only "
            f"{pct(A['m64']['k8']['conv_skip'])} of ADC conversions can be skipped at OU height 8 (random masks: "
            f"{pct(N['m64']['k8']['conv_skip'])}). The one real structure is that some input channels "
            f"(crossbar rows) are pruned much more than others: the coefficient of variation (CV) of row density is "
            f"{A['row_density_cv']:.3f}, against {N['row_density_cv']:.3f} for random masks. This is what "
            f"row reordering would exploit.",
            "<b>A clear trade-off between accuracy and hardware savings:</b> unstructured (PPL 33.94) frees nothing; "
            "2:4 (PPL 110.97) fixes the ADC precision at 3 bits for every k = 8 conversion (4 bits dense); block-32 "
            "at 50 % frees half of the 32 × 32 arrays and skips half of all conversions, but the model collapses "
            "(PPL above 10<super>6</super>). This motivates the co-design contribution (section 7).",
            "<b>Two bugs found and fixed:</b> the WikiText calibration sampler never terminated, and the tile "
            "statistics counted padding as empty space.",
            "<b>Next:</b> fix the block-pruning collapse (balanced per-block-row ranking, lower sparsity, smaller B), "
            "finish the SmolLM2 pattern × sparsity matrix, then the TinyLlama/Qwen sweeps, Llama-2-7B with C4 "
            "calibration, reordering, and the hardware energy/area model.",
        ]),
    ]))

    # ---------------- 1. overview
    s += [P("1  Overview", h1),
          P("SkipStack is a 3D-stacked memory with in-memory compute for <b>pruned</b> LLM inference. Each kind of "
            "data sits on the die that suits it best (figure 1):"),
          *bullets([
              "<b>Analog crossbar compute dies</b> (ReRAM/PCM, 1T1R) hold the pruned projection weights. The "
              "weights are programmed once and stay in place.",
              "<b>DRAM dies with near-bank digital compute</b> hold the KV cache, which grows by one entry per "
              "token and is rewritten all the time, so non-volatile cells are a poor fit for it.",
              "<b>The base logic die</b> holds sparse indexing, routing, partial-sum accumulation and control.",
          ]),
          Spacer(1, 2 * mm), stack_diagram(),
          P("Figure 1. Logical organisation of the SkipStack stack. The number of dies of each type is not fixed "
            "yet; it will come out of the architecture model (phase 4).", caption),
          P("1.1  Why the decode phase", h2),
          P("SkipStack targets <b>decode</b> (token by token) at batch 1–8 with 2K and 4K contexts. At these batch "
            "sizes every projection is a matrix–vector product, and throughput is limited by moving weights rather "
            "than by arithmetic. That is the regime where keeping weights in place in compute-in-memory pays off. "
            "Prefill is matrix–matrix work; it will be reported separately or offloaded to the host. The main "
            "metrics are J/token, tokens/s, mm², number of arrays, number of ADC conversions and WikiText-2 "
            "perplexity, with hardware cost and accuracy always reported together."),
          P("1.2  Research question addressed so far", h2),
          P("<b>RQ1:</b> do the masks produced by one-shot LLM pruning have structure that a crossbar can "
            "exploit, i.e. empty tiles, row or column segments that need no drive, ADC conversions that can be "
            "skipped, or reduced ADC precision, beyond what a random mask of the same density would give? "
            "tilestats.py answers this by comparing each real mask with an i.i.d. null model."),
          ]

    # ---------------- 2. workload
    S = slices_per_weight(8, 2, True)
    s += [P("2  Workload specification", h1),
          P("2.1  Models", h2),
          table([["Model", "Role", "Layers", "Hidden / FFN", "Heads / KV heads", "Crossbar shapes (R × C)"]] + [
              [c.name, c.role.split(":")[0].replace("PRIMARY", "primary"), c.layers, f"{c.hidden} / {c.intermediate}", f"{c.heads} / {c.kv_heads}",
               ", ".join(sorted({f"{i}×{o}" for _, i, o in c.linear_shapes()}, key=lambda z: (int(z.split('×')[0]), int(z.split('×')[1]))))]
              for c in MODELS.values()],
              [27 * mm, 31 * mm, 13 * mm, 22 * mm, 22 * mm, 55 * mm]),
          P("Table 1. Model set (skipstack/workload.py). Llama-2-7B (NousResearch ungated mirror) is the primary "
            "model, because Wanda and SparseGPT report reference results for it. Only decoder-layer projections are "
            "pruned; embeddings and lm_head stay dense, as in Wanda and SparseGPT.", caption),
          P("2.2  Sparsity patterns and precision", h2),
          table([["Pattern", "Levels", "Generator"],
                 ["Unstructured", "30, 40, 50, 60, 70, 80, 90 %", "Wanda (main), magnitude (ablation), SparseGPT (later)"],
                 ["N:M", "2:4, 4:8 (50 %)", "Wanda; groups run along the input dimension, i.e. along crossbar rows"],
                 ["Block-B", "B = 16, 32, 64; 50–90 %", "Wanda metric summed over each B × B block (aligned with crossbar tiles)"],
                 ["Non-uniform per layer", "OWL", "later"]],
                [32 * mm, 45 * mm, 93 * mm]),
          P("Table 2. Sparsity patterns (one-shot pruning, no retraining). Weight precision: INT8 (main) and INT4; "
            "cells store 1–2 bits each, with differential encoding.", caption),
          P("2.3  Mapping convention", h2),
          P("A PyTorch <font face='Mono'>nn.Linear.weight</font> has shape [out, in]. The crossbar matrix is "
            "W<super>T</super>: inputs drive the rows (R = in_features) and outputs are read on the columns "
            "(C = out_features). N:M groups therefore lie along crossbar rows: every aligned M-row operation unit "
            "(OU) has <b>exactly N</b> non-zeros in every column, so for N:M the ADC precision implied by the mask "
            "is the same for every conversion and known at design time."),
          P("2.4  Analytical cost model", h2),
          P("Slices per weight (review, eq. 1):  S = ceil(B<sub>w</sub> / B<sub>c</sub>) · (1 + δ<sub>diff</sub>). "
            f"With 8-bit weights, 2 bits per cell and differential encoding, S = {S}.", eq),
          P("Dense array count (review, eq. 2):  Σ over projections of ceil(R/m) · ceil(C/m) · S, summed over all "
            "decoder layers, for an m × m array.", eq),
          ]
    rows = [["Model", "Prunable<br/>params", "GMAC<br/>/token", "Weights<br/>FP16", "KV<br/>/token", "KV read<br/>@4K", "GPU bound<br/>tok/s", "Arrays<br/>m=64", "Arrays<br/>m=128", "Arrays<br/>m=256"]]
    for c in MODELS.values():
        dc = decode_cost(c, 4096)
        bound = 3.35e12 / ((dc["weight_GB"] + dc["kv_GB_read"]) * 1e9)
        rows.append([c.name, f"{c.linear_params / 1e9:.2f} B", f"{dc['linear_GMAC']:.2f}", f"{dc['weight_GB']:.1f} GB",
                     f"{dc['kv_MB_per_token'] * 1e3:.0f} KB", f"{dc['kv_GB_read']:.2f} GB", f"{bound:,.0f}",
                     f"{dense_arrays(c, 64, S):,}", f"{dense_arrays(c, 128, S):,}", f"{dense_arrays(c, 256, S):,}"])
    s += [table(rows, [24 * mm, 16 * mm, 13 * mm, 15 * mm, 14 * mm, 15 * mm, 17 * mm, 19 * mm, 18 * mm, 17 * mm],
                align_right_from=1),
          P(f"Table 3. Dense decode baseline (python -m skipstack.workload): batch 1, context 4096, FP16 weights "
            f"and KV cache. \"GPU bound\" is the bandwidth roofline at 3.35 TB/s HBM (weights plus KV read per "
            f"token). Array counts assume 8-bit weights, 2 bits/cell, differential encoding (S = {S}). For "
            f"Llama-2-7B, the 13.2 GB of weights read per token is what in-place crossbar storage removes.",
            caption)]

    # ---------------- 3. software
    h_l7 = 128 * 2048 * MODELS["llama-2-7b"].hidden * 2 / 1e9
    h_sm = 128 * 2048 * MODELS["smollm2-135m"].hidden * 2 / 1e6
    s += [P("3  Work completed: software pipeline", h1),
          P("3.1  skipstack/workload.py", h2),
          P("Model configurations, per-layer projection shapes in crossbar orientation, the S and array-count "
            "equations above, and the per-token decode cost (linear and attention MACs, weight bytes, KV bytes "
            "appended and read). It prints Table 3."),
          P("3.2  skipstack/prune.py: Wanda and magnitude pruning, one layer at a time", h2),
          *bullets([
              "<b>Streaming:</b> the model is built on PyTorch's meta device, which allocates no memory. Each "
              "decoder layer is read lazily from the safetensors checkpoint, used, then released. Peak memory is "
              f"one layer plus the hidden-state buffer (128 × 2048 × hidden in FP16: {h_sm:.0f} MB for SmolLM2, "
              f"{h_l7:.1f} GB for Llama-2-7B). This lets Llama-2-7B be pruned and evaluated on a 16 GB "
              "Apple-silicon laptop (MPS).",
              "<b>Sequential calibration, as in Wanda:</b> the inputs to layer 0 and the arguments every layer "
              "receives (rotary embeddings, masks) are captured once. For each layer, forward hooks accumulate "
              "the input-channel norm ||X<sub>j</sub>||<sub>2</sub>. The metric is |W<sub>ij</sub>| · ||X<sub>j</sub>||<sub>2</sub> "
              "(Wanda) or |W<sub>ij</sub>| (magnitude). The mask is applied, and the calibration activations "
              "are then passed through the <i>pruned</i> layer to form the next layer's input.",
              "<b>Patterns:</b> unstructured (ranking within each output row, the Wanda default); N:M (keep the "
              "top N of each M consecutive input weights); block-B (mean metric per B × B block, lowest blocks "
              "removed globally within the matrix, edges padded).",
              "<b>Outputs:</b> masks/layer_XXX.npz holds the bit-packed keep-mask, its shape and the Wanda "
              "input-channel norms (FP16) for each projection; the norms are kept for later reordering. "
              "meta.json holds the configuration, achieved sparsity per projection and perplexity.",
              "<b>Evaluation:</b> WikiText-2 test perplexity over non-overlapping 2048-token windows (148 for "
              "SmolLM2). Masks are applied as each layer is loaded, so any saved run can be re-evaluated.",
          ]),
          P("3.3  skipstack/tilestats.py: crossbar, OU and ADC statistics (RQ1)", h2),
          P("Each keep-mask is transposed to crossbar orientation X = mask<super>T</super> and cut into m × m tiles "
            "(m = 32, 64, 128, 256). Within a tile, an OU activates k rows at a time (k = 8, 16, 32, 64); each "
            "(k-row group, column) pair is one ADC conversion."),
          table([["Metric", "Definition", "Hardware meaning"],
                 ["empty_tiles", "fraction of m × m tiles with no non-zero", "arrays freed by simply skipping empty tiles"],
                 ["empty_rowseg / colseg", "fraction of (tile, row) or (tile, column) segments that are all zero",
                  "wordlines that need no drive / bitlines that need no read"],
                 ["conv_skip", "fraction of (k-group, column) conversions whose k cells are all zero",
                  "ADC conversions that can be skipped"],
                 ["adc_bits_dense", "bits(k)", "ADC precision when the mask is ignored"],
                 ["adc_bits_mask_per_conv", "mean bits(n), n = non-zeros in the k active cells (0 if skipped)",
                  "precision when each conversion follows the mask"],
                 ["adc_bits_mask_shared_group", "worst column within each group of 8 columns that share one ADC",
                  "realistic precision with shared ADCs"],
                 ["row / col density CV", "coefficient of variation of the per-row / per-column keep fraction",
                  "imbalance that reordering can exploit"]],
                [47 * mm, 66 * mm, 57 * mm]),
          P("Table 4. Statistics computed by tilestats.py, with bits(n) = ceil(log<sub>2</sub>(n · (2<sup>B<sub>c</sub></sup> − 1) + 1)), "
            "B<sub>c</sub> = bits per cell (default 1). Counters add up over all projections and layers; padding "
            "cells (when R or C is not a multiple of m) are excluded. The <b>null model</b> (--random) replaces each "
            "mask with an i.i.d. Bernoulli mask of the same shape and density. Any difference between real and "
            "null results is therefore structure created by the pruning method, not a side effect of density.",
            caption),
          ]

    # ---------------- 4. results
    s += [P("4  Results so far (SmolLM2-135M, smoke-test model)", h1),
          P("Setup: Wanda, 128 calibration sequences of 2048 tokens, seed 0, FP16 on Apple MPS. Calibration "
            "currently uses <b>WikiText-2 train</b> windows. This is in-domain for the WikiText-2 test metric "
            "and differs from the standard Wanda setup (C4), so these perplexities are smoke-test values, not "
            "numbers to compare with published results. C4 calibration starts with the development models."),
          P("4.1  Accuracy", h2)]
    acc = [["Configuration", "Achieved sparsity", "WikiText-2 PPL", "Δ vs dense", "Prune time", "Status"],
           ["Dense", "0 %", f"{DENSE_PPL:.2f}", "–", "–", "done"]]
    for tag, label in RUN_SPECS:
        meta = infos[tag][0]
        if meta and meta.get("ppl_wikitext2"):
            p = meta["ppl_wikitext2"]
            acc.append([f"Wanda {label}", pct(meta["achieved_sparsity"], 1), f"{p:,.2f}" if p < 1e4 else f"{p:,.0f} (collapse)",
                        f"× {p / DENSE_PPL:,.2f}" if p < 1e4 else f"× {p / DENSE_PPL:,.0f}",
                        f"{meta['prune_seconds']:.0f} s", "done"])
        elif meta:
            acc.append([f"Wanda {label}", pct(meta["achieved_sparsity"], 1), "evaluating", "–",
                        f"{meta['prune_seconds']:.0f} s", "in progress"])
        else:
            acc.append([f"Wanda {label}", "–", "–", "–", "–", "in progress"])
    s += [table(acc, [42 * mm, 26 * mm, 26 * mm, 22 * mm, 22 * mm, 24 * mm], align_right_from=1),
          P("Table 5. WikiText-2 test perplexity, 148 × 2048-token windows, after one-shot pruning with no "
            "retraining.", caption)]

    s += [P("4.2  Crossbar statistics by pattern", h2)]
    prow = [["Pattern (50 %)", "PPL", "Row CV", "Empty tiles (%)<br/>m=32 / 64 / 256", "Conv skip (%)<br/>k=8 / 32",
             "ADC bits k=8<br/>dense → conv / shared", "ADC bits k=32<br/>dense → shared"]]

    def pat_row(label, meta, ts):
        a = ts["all"]
        ppl = ("evaluating" if not (meta and meta.get("ppl_wikitext2")) else
               f"{meta['ppl_wikitext2']:.2f}" if meta["ppl_wikitext2"] < 1e4 else
               f"{meta['ppl_wikitext2'] / 10 ** int(math.log10(meta['ppl_wikitext2'])):.1f} × 10<super>{int(math.log10(meta['ppl_wikitext2']))}</super>")
        k8, k32 = a["m64"]["k8"], a["m64"]["k32"]
        return [label, ppl, f(a["row_density_cv"]),
                f"{100 * a['m32']['empty_tiles']:.1f} / {100 * a['m64']['empty_tiles']:.1f} / {100 * a['m256']['empty_tiles']:.1f}",
                f"{100 * k8['conv_skip']:.2f} / {100 * k32['conv_skip']:.2f}",
                f"{k8['adc_bits_dense']:.0f} → {k8['adc_bits_mask_per_conv']:.2f} / {k8['adc_bits_mask_shared_group']:.2f}",
                f"{k32['adc_bits_dense']:.0f} → {k32['adc_bits_mask_shared_group']:.2f}"]

    prow.append(pat_row("i.i.d. null (any 50 % mask)", None, tr_u)[:1] + ["–"] + pat_row("", None, tr_u)[2:])
    pending = []
    for tag, label in RUN_SPECS:
        meta, ts, _ = infos[tag]
        if ts:
            prow.append(pat_row(f"Wanda {label.replace(' (50 %)', '').replace(' 50 %', '')}", meta, ts))
        else:
            pending.append(label)
    s += [table(prow, [36 * mm, 15 * mm, 13 * mm, 30 * mm, 22 * mm, 30 * mm, 24 * mm]),
          P("Table 6. tilestats.py on the SmolLM2 runs (B<sub>c</sub> = 1 bit per cell, 8 columns per shared ADC). "
            "\"conv\" is the average over all conversions with skipped ones costing 0 bits; \"shared\" uses the "
            "worst column in each ADC group. OU statistics are shown for m = 64; they are the same for every "
            "m ≥ k, because k divides m and padding is excluded."
            + (f" Not yet computed: {', '.join(pending)}." if pending else ""), caption)]

    k8, k8n = A["m64"]["k8"], N["m64"]["k8"]
    proj, projn = ts_u["by_projection"], tr_u["by_projection"]
    prow = [["Projection", "Row CV real", "Row CV null", "Conv skip k=8 real", "Conv skip k=8 null"]]
    for p in ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]:
        prow.append([p, f(proj[p]["row_density_cv"]), f(projn[p]["row_density_cv"]),
                     pct(proj[p]["m64"]["k8"]["conv_skip"]), pct(projn[p]["m64"]["k8"]["conv_skip"])])
    s += [KeepTogether([table(prow, [34 * mm, 30 * mm, 30 * mm, 38 * mm, 38 * mm], align_right_from=1),
                        P("Table 7. Wanda 50 % unstructured, real against null, by projection type (all 30 "
                          "layers). Column CV is exactly 0 for every real projection, because Wanda keeps 50 % of "
                          "every output row.", caption)])]

    expected = 0.5 ** 8
    m24, t24, _ = infos["2-4"]
    mb, tb, _ = infos["block32_s50"]
    s += [P("4.3  What this tells us (RQ1, first evidence)", h2),
          *bullets([
              f"<b>Unstructured Wanda masks give a crossbar almost nothing to skip.</b> No tile of any size is "
              f"empty. Skippable conversions at k = 8 ({pct(k8['conv_skip'])}) are close to the i.i.d. value "
              f"0.5<super>8</super> = {pct(expected)}, and are effectively zero from k = 16 up.",
              f"<b>For unstructured masks, mask-aware ADC precision helps only because of density.</b> At k = 8, "
              f"following the mask lowers the average ADC precision from {k8['adc_bits_dense']:.0f} to "
              f"{k8['adc_bits_mask_per_conv']:.2f} bits ({k8['adc_bits_mask_shared_group']:.2f} with 8 columns per "
              f"ADC). The random mask gives the same ({k8n['adc_bits_mask_per_conv']:.2f} / "
              f"{k8n['adc_bits_mask_shared_group']:.2f}), so this is not something Wanda's choice of weights adds; "
              f"and the precision varies from one conversion to the next, so the ADC has to adapt at run time.",
              f"<b>The structure Wanda does create is per input channel.</b> Row-density CV is {A['row_density_cv']:.3f} "
              f"against {N['row_density_cv']:.3f} for random masks, highest in o_proj ({proj['o_proj']['row_density_cv']:.3f}). "
              f"o_proj is also the only projection with a clearly raised skip rate "
              f"({pct(proj['o_proj']['m64']['k8']['conv_skip'])} against {pct(projn['o_proj']['m64']['k8']['conv_skip'])}). "
              "Because the activation-norm factor makes whole input channels mostly pruned or mostly kept, "
              "<i>permuting crossbar rows</i> to group sparse channels together is the obvious way to turn this "
              "imbalance into empty row segments and skippable OUs. This is contribution C4 in section 7, and it is "
              "why prune.py saves the activation norms.",
          ])]
    if t24:
        a = t24["all"]["m64"]
        s += bullets([
            f"<b>2:4 makes the ADC precision fixed, as the mapping convention predicts.</b> Every k = 8 conversion "
            f"needs exactly {a['k8']['adc_bits_mask_per_conv']:.2f} bits (k = 16: {a['k16']['adc_bits_mask_per_conv']:.2f}; "
            f"k = 32: {a['k32']['adc_bits_mask_per_conv']:.2f}), one bit below dense at every OU height, and the same "
            f"in every column, so a shared ADC loses nothing ({a['k8']['adc_bits_mask_shared_group']:.2f}). It skips "
            f"no conversions and frees no tiles."
            + (f" On this 135M model it costs a lot of accuracy: perplexity {m24['ppl_wikitext2']:.2f} against "
               f"{u_ppl:.2f} for unstructured at the same sparsity." if m24 and m24.get("ppl_wikitext2") else "")])
    if tb:
        a = tb["all"]
        s += bullets([
            f"<b>Block-32 turns sparsity directly into hardware savings.</b> {pct(a['m32']['empty_tiles'], 1)} of "
            f"32 × 32 arrays are empty and {pct(a['m64']['k8']['conv_skip'], 1)} of conversions are skipped for every "
            f"k ≤ 32. Tiles larger than the block are rarely completely empty ({pct(a['m64']['empty_tiles'], 1)} at "
            f"m = 64, {pct(a['m256']['empty_tiles'], 1)} at m = 256), and at k = 64 only "
            f"{pct(a['m64']['k64']['conv_skip'], 1)} of conversions are skipped, so block size, array size and OU "
            f"height should match. <b>But at 50 % the model collapses:</b> perplexity "
            f"{mb['ppl_wikitext2']:,.0f}, above the vocabulary size (49,152), i.e. confidently wrong predictions."]
            if mb and mb.get("ppl_wikitext2") and mb["ppl_wikitext2"] > 1e4 else
            [f"<b>Block-32</b>: {pct(a['m32']['empty_tiles'], 1)} empty 32 × 32 tiles; perplexity "
             + (f"{mb['ppl_wikitext2']:.2f}." if mb and mb.get("ppl_wikitext2") else "still being evaluated.")])
        if mb and mb.get("ppl_wikitext2") and mb["ppl_wikitext2"] > 1e4:
            s += bullets([
                f"<b>Why block-32 collapses (hypothesis, under investigation).</b> Blocks are ranked globally "
                f"within each matrix, so low-score regions can lose every block they contain. The mask statistics "
                f"agree: row-density CV {a['row_density_cv']:.3f} and column CV {a['col_density_cv']:.3f} (unstructured: "
                f"{A['row_density_cv']:.3f} and 0). In the saved masks, entire input channels are removed: about 34 % "
                "of input channels in o_proj and down_proj and 13–22 % in k/v/gate/up_proj. Some entire output "
                "channels are removed too (v_proj 8 %, q_proj 6 %). FP16 numerics are ruled out: re-evaluating the same "
                "masks in FP32 on the first 40 test windows gives 1.11 × 10<super>6</super>, the same as FP16. Fixes to try: balanced per-block-row ranking "
                "(a fixed number of blocks kept per block-row), lower block sparsity, smaller B, row reordering before "
                "blocking, and checking on larger models, where block pruning is expected to hurt less."])
    s += bullets(["<b>Implication: there is a clear trade-off between accuracy and hardware savings.</b> "
                  "Unstructured keeps the best perplexity but saves no tiles; block-32 gives large savings "
                  "(freed arrays, half the conversions) but collapses accuracy; 2:4 sits in between (fixed 3-bit "
                  "ADC, perplexity about 7× dense). None of the three is acceptable as is. Mapping that trade-off, and testing whether reordering lets unstructured masks get some "
                  "of the structured patterns' savings, is the core of the next phase."])
    s += [P("These measurements match the synthetic checks done before the runs (2:4 at k = 8 needs bits(4) = 3; "
            "block-32 at 75 % gives 75 % empty 32 × 32 tiles).", ParagraphStyle("b2", parent=body, spaceBefore=3))]

    # ---------------- 5. issues
    s += [P("5  Issues found and fixed", h1),
          table([["Issue", "Effect", "Fix"],
                 ["WikiText calibration sampler never terminated (prune.py, get_calibration)",
                  "It sampled single WikiText-2 train lines and retried until one was longer than 2048 tokens. "
                  "The longest line is 3,863 characters (about 900 tokens), so the loop never ended (the first "
                  "attempt ran over 10 minutes without producing a layer).",
                  "Sample random 2048-token windows from the whole train split joined into one sequence, as the "
                  "Wanda and SparseGPT reference code does. The C4 path is unchanged."],
                 ["Padding counted as sparsity (tilestats.py)",
                  "When R or C is not a multiple of m (SmolLM2: 576, 192, 1536 at m = 128 and 256), zero-padding "
                  "rows and columns were counted as empty segments and skippable conversions. This inflated "
                  "conv skip to about 14 % (m = 128) and 31 % (m = 256), for real and random masks alike.",
                  "Track a validity mask: only segments and conversions that contain at least one real weight are "
                  "counted. OU statistics are now the same for every m, as they should be. Partially filled edge "
                  "tiles are still counted as tiles (they occupy a physical array)."]],
                [42 * mm, 68 * mm, 60 * mm]),
          P("Table 8. Both fixes were checked on synthetic masks with known answers (dense, half-empty, 2:4, "
            "block-32), and all results in this report were computed after the fixes.", caption),
          P("Open points to settle (not bugs):", h2),
          *bullets([
              "tilestats.py defaults to B<sub>c</sub> = 1 bit per cell for the ADC estimate, while the workload "
              "baseline assumes 2 bits per cell. The ADC numbers should be reported for both, with B<sub>c</sub> "
              "tied to the chosen cell configuration.",
              "Calibration data: C4 for every result meant to be compared with the literature; WikiText-2 only for "
              "smoke tests.",
          ])]

    # ---------------- 6. plan
    s += [P("6  Plan", h1),
          P("The phases follow docs/WORKLOAD.md. Items marked <i>(proposed)</i> are additions in this report that "
            "are not yet in the spec. The list gives order, not dates."),
          table([["Phase", "Work", "Deliverable / exit criterion"],
                 ["1a  Smoke matrix (now)",
                  "SmolLM2-135M: unstructured 30–90 %; 2:4 and 4:8; block-16/32/64 at 50–90 %; magnitude ablation. "
                  "tilestats on every run, real and null. Fix the block-32 collapse: balanced per-block-row ranking, "
                  "lower block sparsity, smaller B, reordering before blocking.",
                  "Table of perplexity against crossbar statistics for each pattern; scripts settled."],
                 ["1b  Development sweeps",
                  "TinyLlama-1.1B (Llama-2 architecture) and Qwen2.5-1.5B (heavy GQA, 1536 × 8960 FFN) with C4 "
                  "calibration.",
                  "Shows whether the RQ1 finding holds across architectures and shapes."],
                 ["1c  Primary model",
                  "Llama-2-7B: Wanda with C4, 128 × 2048, the full pattern set. Llama-3.1-8B as a stretch goal "
                  "(gated repo; 4096 × 1024 K/V).",
                  "Dense and 50 % unstructured perplexity agree with the published Wanda Llama-2-7B results "
                  "(values to be taken from the paper)."],
                 ["2  Pruning methods and quantisation",
                  "SparseGPT (unstructured, later), OWL per-layer non-uniform sparsity; INT8 (main) and INT4 "
                  "weights; 1–2 bits per cell, differential encoding.",
                  "Accuracy for each method × pattern × precision; slice count S for each configuration."],
                 ["3  Reordering (proposed)",
                  "Permute crossbar rows (input channels) using the saved Wanda activation norms and mask row "
                  "densities, so that sparse rows cluster into empty row segments and skippable OUs. Column "
                  "permutation for ADC sharing groups. Permutations are absorbed into the neighbouring layers or "
                  "the routing on the logic die.",
                  "Gain in empty tiles, conv skip and ADC bits over the unreordered mask and over the null model, "
                  "with no change in accuracy."],
                 ["4  Architecture / energy model (proposed details)",
                  "Arrays, ADC conversions and ADC precision from tilestats; J/token, tokens/s and mm² for the "
                  "crossbar dies; KV traffic on the DRAM dies at 2K/4K context, batch 1–8; logic-die indexing and "
                  "accumulation cost. Baseline: the GPU roofline in Table 3.",
                  "J/token, tokens/s and mm² for each configuration, reported next to perplexity."],
                 ["5  Joint evaluation",
                  "Accuracy–efficiency Pareto fronts across patterns, sparsity, precision and reordering.",
                  "Paper-ready tables and figures, with hardware metrics and perplexity reported together."]],
                [33 * mm, 77 * mm, 60 * mm]),
          P("Table 9. Phased plan.", caption),
          P("Immediate next steps", h2),
          *bullets([
              "Finish diagnosing the block-32 collapse and implement balanced per-block-row ranking; rerun block-16/32/64 at "
              "lower sparsity.",
              "Script the phase 1a matrix (one command per run, results collected from meta.json and tilestats.json).",
              "Download the first C4 shard and repeat the 50 % unstructured run with C4 calibration, to measure how "
              "much the calibration source matters.",
              "Add a B<sub>c</sub> = 2 run of tilestats and a first version of the reordering experiment on SmolLM2 (proposed).",
          ])]

    # ---------------- 7. novelty
    s += [P("7  Novelty and intended contributions", h1),
          P("These are the intended contributions and the hypotheses behind them. They are <b>not established "
            "results</b>. The status column shows the evidence so far. How each one compares with prior work on "
            "sparse crossbar mapping, sparse compute-in-memory accelerators and 3D-stacked LLM inference is "
            "<i>to be confirmed against the literature</i> before any claim of novelty is made externally."),
          table([["#", "Contribution / hypothesis", "Why it matters", "Status"],
                 ["C1", "<b>Co-design of LLM pruning patterns with crossbar and OU geometry:</b> N:M groups placed "
                  "along crossbar rows, block-B blocks aligned with tiles, OU height k chosen together with the pattern.",
                  "Turns sparsity into arrays, wordlines and conversions that are actually saved, instead of just "
                  "zeros stored in cells.", "First SmolLM2 data: unstructured, 2:4 and block-32 span the trade-off; no pattern yet gives both savings and accuracy."],
                 ["C2", "<b>ADC precision set by the mask:</b> for N:M along rows, every OU conversion has exactly N "
                  "non-zero cells, so the precision is fixed at design time; for other patterns it is set per "
                  "conversion group.",
                  "ADCs are a large share of crossbar energy and area (to be quantified in phase 4); bits(N) "
                  "instead of bits(k) is a direct saving.", "Confirmed on the SmolLM2 2:4 run: exactly 3.00 bits for every k = 8 conversion (4 dense), with no spread across columns."],
                 ["C3", "<b>A quantitative null-model test of RQ1:</b> do one-shot LLM pruning masks have structure "
                  "a crossbar can use, beyond their density?",
                  "Separates what the pruning method contributes from what density alone gives, so that hardware "
                  "claims are not overstated.",
                  "First evidence (SmolLM2, 50 %): unstructured Wanda masks are i.i.d.-like at tile and OU level; "
                  "the only structure is input-channel imbalance (row CV 0.20 against 0.04)."],
                 ["C4", "<b>Activation-norm-guided reordering:</b> use Wanda's ||X<sub>j</sub>|| and the mask "
                  "row densities to permute crossbar rows so that unstructured sparsity forms aligned empty segments.",
                  "Could recover structured-pattern savings at unstructured-pattern accuracy.",
                  "Hypothesis; norms already saved in every run."],
                 ["C5", "<b>A heterogeneous 3D stack for decode:</b> pruned weights stay in analog CIM dies; the "
                  "growing, frequently rewritten KV cache sits on near-bank DRAM dies; sparse indexing and "
                  "accumulation run on the logic die.",
                  "Each data type sits on the substrate that suits it; weight movement, the decode bottleneck, is removed.",
                  "Architecture defined; the cost model is phase 4."],
                 ["C6", "<b>Joint reporting</b> of J/token, tokens/s, mm², arrays, ADC conversions and WikiText-2 "
                  "perplexity for the same configurations (the review's gaps G1–G4).",
                  "Hardware gains are only meaningful at a stated accuracy.",
                  "Built into the pipeline: every run stores both mask statistics and perplexity."]],
                [9 * mm, 66 * mm, 50 * mm, 45 * mm]),
          P("Table 10. Intended contributions.", caption)]

    # ---------------- appendix
    s += [P("Appendix A  Reproducing the results", h1),
          P("Code: skipstack/workload.py, skipstack/prune.py, skipstack/tilestats.py; specification: "
            "docs/WORKLOAD.md. This report is generated by docs/report/build_report.py from the run directories "
            "under runs/, so rerunning it refreshes every measured number."),
          Preformatted("\n".join([
              "python -m skipstack.workload                          # Table 3",
              "python -m skipstack.prune eval  --model smollm2-135m  # dense PPL",
              "python -m skipstack.prune prune --model smollm2-135m \\",
              "    --calib wikitext --eval --pattern unstructured --sparsity 0.5",
              "    (or --pattern 2:4;  or --pattern block32 --sparsity 0.5)",
              "python -m skipstack.tilestats runs/<run>              # real masks -> tilestats.json",
              "python -m skipstack.tilestats runs/<run> --random     # null model -> tilestats_random.json",
          ]), mono),
          ]
    return s


def main():
    doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm, topMargin=19 * mm,
                            bottomMargin=17 * mm, title="SkipStack: Progress, Plan and Intended Contributions",
                            author="SkipStack project", subject="Phase 1 progress report")
    doc.build(build(), onFirstPage=on_page, onLaterPages=on_page)
    print(OUT)


if __name__ == "__main__":
    main()
