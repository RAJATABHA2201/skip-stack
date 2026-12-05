"""SkipStack build guide (PDF): every step, tool, file and command, in the order the project was built, so it can be
reproduced and extended without help. Result tables are read from the result files, so re-running this script after
new runs updates them.

Run:  ~/miniforge3/envs/docgen/bin/python docs/report/build_guide_pdf.py      Out: docs/SkipStack_Build_Guide.pdf
"""
from __future__ import annotations

import glob
import json
import os
from datetime import date
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (KeepTogether, PageBreak, Paragraph, Preformatted, SimpleDocTemplate, Spacer, Table,
                                TableStyle)
from reportlab.platypus.tableofcontents import TableOfContents

REPO = Path(__file__).resolve().parents[2]
OUT_PDF = REPO / "docs" / "SkipStack_Build_Guide.pdf"
SYS = REPO / "sim" / "system" / "out"
FONTS = REPO / "docs" / "poster" / "fonts"

for name, f in [("Sans", "FiraSans-Regular"), ("Sans-B", "FiraSans-SemiBold"), ("Sans-I", "FiraSans-Italic"),
                ("Sans-BI", "FiraSans-Bold"), ("Sans-X", "FiraSans-ExtraBold"), ("Mono", "FiraMono-Regular")]:
    pdfmetrics.registerFont(TTFont(name, str(FONTS / f"{f}.ttf")))
pdfmetrics.registerFontFamily("Sans", normal="Sans", bold="Sans-B", italic="Sans-I", boldItalic="Sans-BI")

INK, MUTED, ACCENT, RULE, SOFT = (colors.HexColor(c) for c in ("#1d2430", "#5b6472", "#1f5fa8", "#c9d1dc", "#eef2f7"))
WARN = colors.HexColor("#fff4e0")

S = {
    "title": ParagraphStyle("title", fontName="Sans-X", fontSize=26, leading=31, textColor=INK, spaceAfter=6),
    "subtitle": ParagraphStyle("subtitle", fontName="Sans", fontSize=13, leading=18, textColor=MUTED, spaceAfter=18),
    "h1": ParagraphStyle("h1", fontName="Sans-X", fontSize=17, leading=21, textColor=INK, spaceBefore=4, spaceAfter=8),
    "h2": ParagraphStyle("h2", fontName="Sans-B", fontSize=12.5, leading=16, textColor=ACCENT, spaceBefore=10,
                         spaceAfter=4),
    "h3": ParagraphStyle("h3", fontName="Sans-B", fontSize=10.5, leading=14, textColor=INK, spaceBefore=6,
                         spaceAfter=2),
    "p": ParagraphStyle("p", fontName="Sans", fontSize=9.6, leading=13.6, textColor=INK, spaceAfter=5,
                        alignment=TA_LEFT),
    "small": ParagraphStyle("small", fontName="Sans", fontSize=8.4, leading=11.4, textColor=MUTED, spaceAfter=4),
    "cell": ParagraphStyle("cell", fontName="Sans", fontSize=8.2, leading=10.6, textColor=INK),
    "cellb": ParagraphStyle("cellb", fontName="Sans-B", fontSize=8.2, leading=10.6, textColor=INK),
    "bullet": ParagraphStyle("bullet", fontName="Sans", fontSize=9.6, leading=13.4, textColor=INK, leftIndent=12,
                             bulletIndent=2, spaceAfter=2.5),
    "code": ParagraphStyle("code", fontName="Mono", fontSize=7.6, leading=10.0, textColor=INK, backColor=SOFT,
                           borderPadding=(5, 6, 5, 6), leftIndent=6, rightIndent=6, spaceBefore=3, spaceAfter=7),
    "note": ParagraphStyle("note", fontName="Sans", fontSize=9.0, leading=12.6, textColor=INK, backColor=WARN,
                           borderPadding=(5, 6, 5, 6), leftIndent=6, rightIndent=6, spaceBefore=3, spaceAfter=8),
    "toc1": ParagraphStyle("toc1", fontName="Sans-B", fontSize=10, leading=14, leftIndent=8),
    "toc2": ParagraphStyle("toc2", fontName="Sans", fontSize=9, leading=12, leftIndent=24, textColor=MUTED),
}

story: list = []


def md(t: str) -> str:
    """Tiny markup: `code` -> mono, **bold** -> bold. Text is XML-escaped first."""
    t = escape(t)
    out, code, bold = [], False, False
    i = 0
    while i < len(t):
        if t[i] == "`":
            out.append("</font>" if code else '<font name="Mono" size="8.4">')
            code = not code
            i += 1
        elif t.startswith("**", i) and not code:
            out.append("</b>" if bold else "<b>")
            bold = not bold
            i += 2
        else:
            out.append(t[i])
            i += 1
    return "".join(out)


class H(Paragraph):
    def __init__(self, text, style, level):
        super().__init__(text, style)
        self.toc_level = level


def h1(t):
    story.append(PageBreak())
    story.append(H(md(t), S["h1"], 0))


def h2(t):
    story.append(H(md(t), S["h2"], 1))


def h3(t):
    story.append(Paragraph(md(t), S["h3"]))


def p(t):
    story.append(Paragraph(md(t), S["p"]))


def small(t):
    story.append(Paragraph(md(t), S["small"]))


def note(t):
    story.append(Paragraph(md(t), S["note"]))


def bullets(items):
    for it in items:
        story.append(Paragraph(md(it), S["bullet"], bulletText="•"))


CODE_LINES: list = []
CODE_MAX = 108                     # characters that fit the box at 7.3 pt Fira Mono


def code(t):
    t = t.strip("\n")
    CODE_LINES.extend(t.splitlines())
    inner = ParagraphStyle("ci", fontName="Mono", fontSize=7.3, leading=9.6, textColor=INK)
    box = Table([[Preformatted(t, inner)]], colWidths=[174 * mm])
    box.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), SOFT), ("BOX", (0, 0), (-1, -1), 0.4, RULE),
                             ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                             ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    story.append(Spacer(1, 2))
    story.append(box)
    story.append(Spacer(1, 6))


def table(rows, widths, head=True, font=None):
    data = []
    for r, row in enumerate(rows):
        data.append([Paragraph(md(str(c)), S["cellb"] if (head and r == 0) else (font or S["cell"])) for c in row])
    t = Table(data, colWidths=[w * mm for w in widths], repeatRows=1 if head else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.4, RULE), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
          ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]
    if head:
        st.append(("BACKGROUND", (0, 0), (-1, 0), SOFT))
    t.setStyle(TableStyle(st))
    story.append(t)
    story.append(Spacer(1, 6))


def step(title, goal, tool, files, run, outputs, results, check=None):
    """One build step in a fixed layout."""
    h2(title)
    rows = [["Goal", goal], ["Tool(s)", tool], ["Code", files], ["Outputs", outputs]]
    table(rows, [24, 146], head=False)
    if run:
        h3("How to run")
        code(run)
    if results:
        h3("What came out")
        bullets(results)
    if check:
        h3("Check / pitfalls")
        bullets(check)


def J(path):
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return None


# ===================================================================================================== title + TOC
story.append(Spacer(1, 40 * mm))
story.append(Paragraph("SkipStack: how it was built", S["title"]))
story.append(Paragraph("A step-by-step guide to every part of the project: what was built first, with which tool, "
                       "where the code is, how to run it, what came out, and what went wrong on the way", S["subtitle"]))
story.append(Paragraph(md(f"Version of {date.today():%d %B %Y}. Repository root: `/home/rajatabha/SkipStack/SkipStack` "
                          "(all paths in this guide are relative to it). Result tables in sections 13-14 are read from "
                          "the result files when this PDF is built: `python docs/report/build_guide_pdf.py`."), S["p"]))
story.append(Spacer(1, 10))
note("How to use this guide. Read section 1 (the idea) and section 2 (tools) once. Sections 4-15 follow the order in "
     "which things were built; each step lists the goal, the tool, the code, the exact command, the outputs, the "
     "results, and the pitfalls hit. Section 17 is a complete runbook (every command in order), section 18 lists the "
     "problems met and their fixes, section 20 is a glossary.")
story.append(PageBreak())
story.append(Paragraph("Contents", S["h1"]))
toc = TableOfContents()
toc.levelStyles = [S["toc1"], S["toc2"]]
story.append(toc)

# ===================================================================================================== 1 idea
h1("1. SkipStack in one page")
p("**What it is.** An HBM-style 3D stack for **batch-1 LLM decode** (one user, one token at a time). It has three "
  "kinds of dies, connected by through-silicon vias (TSVs):")
bullets([
    "**Analog ReRAM crossbar dies** hold all the weights. Each weight is programmed once into 1T1R cells and never "
    "moves again. A matrix-vector product (GEMV) happens inside the arrays: inputs drive the wordlines, cell currents "
    "add up on the bitlines (Ohm's and Kirchhoff's laws), and an ADC per column digitizes the sum.",
    "**DRAM dies** hold the KV cache and compute attention next to the DRAM banks (near-bank processing).",
    "**A base logic die** schedules everything, exploits sparsity, adds the partial sums coming up from the crossbars "
    "and requantizes them to int8.",
])
p("**Why.** At batch 1 a GPU (or any DRAM-based accelerator) has to read every weight from memory for every generated "
  "token, so decode is limited by memory bandwidth and energy. In SkipStack the weights stay where they are; only "
  "small activation vectors and partial sums move.")
code("""
   ┌───────────────────────────────────────────────┐
   │ ReRAM crossbar dies (xN): weights, analog     │  1T1R 128x128 arrays, 2-bit cells, OU = 32 rows,
   │                                               │  6-bit SAR ADC per column, per-die partial-sum adder
   ├───────────────────────────────────────────────┤
   │ DRAM dies (xM): KV cache + attention at banks │  HBM3-class banks, near-bank attention units
   ├───────────────────────────────────────────────┤
   │ Base logic die                                │  L1 reduce, L2 bit planes, L3 sparse programming,
   │                                               │  GEMV engine, KV controller, TSV links
   └───────────────────────────────────────────────┘
     TSVs: DN (logic -> ReRAM), UP (ReRAM -> logic), KV (logic <-> DRAM)
""")
p("**One generated token** (what the system simulation runs, section 12):")
code("""
 h -> RMSNorm -> int8 -> q,k,v GEMVs (crossbars) -> RoPE -> KV store (TSV -> DRAM)
                                         attention at the DRAM banks  (q down, output up)
   <- + residual <- o GEMV <-------------------- int8 attention output
   -> RMSNorm -> int8 -> gate, up GEMVs -> SiLU(gate)*up -> int8 -> down GEMV -> + residual -> next layer
 last layer -> RMSNorm -> lm_head GEMV (crossbars) -> next token
""")
p("**Weight mapping.** int8 weights, one scale per output channel. A signed weight goes into a positive and a negative "
  "array; its magnitude (7 bits) is split into four 2-bit slices (one 2-bit cell each). So one 128x128 block of a "
  "weight matrix uses **8 arrays** (4 slices x 2 signs). Inputs are int8, fed **bit-serially** (one bit plane at a "
  "time, two's complement). At most **32 rows** are switched on together (an operation unit, OU), so a column sums at "
  "most 32 cells per conversion.")
p("**The two sparsity techniques on the logic die** (both exact: they never change a result):")
bullets([
    "**L3 - weight sparsity, at programming time** (`sim/logic/rtl/sparse_prog.v`): a 32-row column segment whose "
    "weights are all zero is never written and never converted. Every other segment gets a **weight-aware ADC code**: "
    "since the weights are known, the largest possible column sum is known, so the SAR needs only "
    "ceil(log2(bound+1)) bits. An array is allocated only if it holds a non-zero segment.",
    "**L2 - activation sparsity, every token** (`sim/logic/rtl/bitplane_sched.v`): for each group of 32 inputs, only "
    "the bit planes that are non-zero and inside the group's two's-complement width are driven.",
])
p("**Evidence labels** used everywhere: **MEASURED** (statistics of real model checkpoints), **SIMULATED** (SPICE, "
  "RTL/gate-level simulation, place-and-route, Ramulator/AttAcc), **PUBLISHED** (numbers taken from papers or "
  "standards), **ROLL-UP / ESTIMATE** (our own composition model; not a result). Never claim \"first\".")

# ===================================================================================================== 2 tools
h1("2. Machine and tools")
h2("2.1 The machine")
table([["Item", "Value"],
       ["OS", "RHEL 9.4 (kernel 5.14.0-427), not registered with Red Hat (no BaseOS/AppStream repos)"],
       ["CPU / RAM", "AMD Ryzen Threadripper 9970X, 32 cores / 64 threads; 30 GB RAM, ~16 GB swap"],
       ["GPU", "NVIDIA RTX 3050 6 GB, driver 550.127.05 (CUDA 12.4). Too small for 7B/8B models, used for SmolLM2/TinyLlama"],
       ["Containers", "podman (rootless) instead of docker"],
       ["Lab machine", "Cadence Spectre + TSMC 65 nm PDK. The PDK never leaves the lab and never goes into git"]],
      [30, 140])
h2("2.2 Software environments (conda, `~/miniforge3/envs/`)")
table([["Env", "What is in it", "Used for"],
       ["`skipstack`", "Python, numpy, matplotlib, ngspice 41", "all SPICE testbenches (sim/sky130, sim/spice); pruning tools on CPU"],
       ["`skipstack-gpu`", "PyTorch 2.14.1+cu126, Transformers 5.24.1, datasets, accelerate, nvidia-ml-py", "everything that loads a model: pruning, statistics, ref_model, workload_sim"],
       ["`eda`", "Icarus Verilog 13", "RTL and gate-level simulation (sim/logic, sim/system)"],
       ["`docgen`", "reportlab", "this PDF"]],
      [24, 70, 76])
note("Rule of thumb: if a script imports torch/transformers, run it with `~/miniforge3/envs/skipstack-gpu/bin/python` "
     "(the CPU env's torchvision is broken). SPICE scripts use `~/miniforge3/envs/skipstack/bin/python`.")
h2("2.3 Tools and where they live")
table([["Tool", "Version / location", "Used for", "Status"],
       ["ngspice", "41 (conda `skipstack`); 42 with KLU in `../tools/ngspice42-klu` (select with env NGSPICE)", "transistor-level circuits", "used (42 not validated)"],
       ["SKY130 PDK", "volare, `../tools/pdk/sky130A` (hash c6d73a35...); std-cell SPICE `../tools/sky130_fd_sc_hd_subset.spice`", "devices, cells, wires", "used"],
       ["SkyWater ReRAM model", "`../tools/sky130_fd_pr_reram`; ported to an ngspice B-source in `sim/sky130/models/reram_sky130.lib`", "1T1R cell", "used"],
       ["OpenROAD-flow-scripts", "podman image `docker.io/openroad/orfs:26Q4-229-g64939f371` (Yosys 0.68, OpenROAD, OpenSTA, KLayout)", "synthesis, place-and-route, power", "used"],
       ["Icarus Verilog", "13 (conda `eda`)", "RTL + routed-netlist simulation", "used"],
       ["Ramulator 2.1 + Ayna HBM power", "`../tools/ramulator2`", "KV-cache DRAM streaming energy", "used"],
       ["AttAcc simulator", "`../tools/attacc_simulator` (its PIM Ramulator)", "attention at the DRAM banks", "used"],
       ["Hugging Face models", "`~/.cache/huggingface`: SmolLM2-135M, TinyLlama-1.1B, Llama-3.2-1B (unsloth), Llama-2-7B and Meta-Llama-3-8B (NousResearch)", "weights, activations, workloads", "used"],
       ["Cadence Spectre", "lab machine, TSMC 65 nm", "65 nm circuits (kit in sim/spectre/tb65)", "not run yet"],
       ["NVSim, NeuroSim V1.5, NeuroSim_3D, CiMLoop, HotSpot, LLMCompass", "`../tools/`", "planned calibration / thermal", "installed, not used for results"]],
      [30, 62, 46, 32])
h2("2.4 Setting the tools up again (outline)")
code("""
# conda (Miniforge) and the environments
conda create -n skipstack -c conda-forge python=3.12 numpy scipy matplotlib ngspice=41
conda create -n eda -c conda-forge iverilog
conda create -n skipstack-gpu python=3.12 && pip install torch transformers datasets accelerate nvidia-ml-py
conda create -n docgen -c conda-forge python reportlab
# SKY130 PDK (open source) with volare, into ../tools/pdk
pip install volare
volare enable --pdk sky130 --pdk-root ../tools/pdk c6d73a35f524070e85faff4a6a9eef49553ebc2b
# OpenROAD flow (container)
podman pull docker.io/openroad/orfs:26Q4-229-g64939f371
# Ramulator 2 and the AttAcc simulator: clone the authors' public repositories
# into ../tools and build them (cmake)
# Models: downloaded once by Transformers; afterwards run with HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
""")
small("The exact package lists were not frozen; record them with `conda env export` on a working machine. The GPU "
      "driver needed NVIDIA's precompiled kernel module (scripts in ../tools/install_nvidia_driver.sh) because the OS "
      "is not registered.")

# ===================================================================================================== 3 repo map
h1("3. Repository map")
table([["Path", "What is there"],
       ["`skipstack/`", "Python package: model shapes (workload.py), pruning (prune.py), crossbar statistics (tilestats.py, reorder.py), sensitivity, summary; early analytical models (energy.py, cim.py; not used for results)"],
       ["`runs/`", "pruning runs: one folder per run (masks/, meta.json with perplexity, tilestats*.json, reorder*.json); summary.csv"],
       ["`scripts/`", "sweep scripts for pruning runs"],
       ["`sim/spice/`", "first ngspice demo: 8x4 crossbar slice"],
       ["`sim/sky130/`", "transistor-level circuit testbenches (blocks 1-7), measured sparsity statistics, roll-up and comparisons; results in sim/sky130/out/"],
       ["`sim/dram/`", "KV cache in DRAM (Ramulator 2.1) and attention at the banks (AttAcc); results in sim/dram/out/"],
       ["`sim/logic/`", "logic-die RTL (rtl/), testbenches (tb/), runners (run_*.py), digital flow (flow_lib.py, flow/); results in sim/logic/out/"],
       ["`sim/system/`", "connected system: die models (models/), system testbench (tb/), golden model (ref_model.py), runner (run_system.py), event-exact workload simulator (workload_sim.py), comparison table; results in sim/system/out/"],
       ["`sim/spectre/`", "65 nm Spectre kit generator (make_tb65.py) and the generated kit (tb65/)"],
       ["`docs/`", "ARCHITECTURE.md, ROADMAP.md, LITERATURE_REVIEW.md, WORKLOAD.md, references/, layout/ images, report/, poster/, slides"],
       ["`../tools/`", "(outside the repo) PDK, simulators, downloads"]],
      [32, 138])
note("Folders named `out/` and the place-and-route work folders (`sim/logic/flow/*/`) are git-ignored: they are "
     "regenerated by the scripts. A few key result files are committed on purpose (sim/system/out/compare_workloads.*, "
     "system_full_ndie4.json, workload_*.json).")

# ===================================================================================================== 4 workloads + pruning
h1("4. Step 1 - Models, workloads and the pruning study")
p("The project started from the software side: which models, what their layers look like, and whether pruning "
  "creates sparsity that a crossbar can use.")
step("4.1 Model shapes (`skipstack/workload.py`)",
     "One place that defines every model's layer sizes (hidden size, MLP size, layers, heads, KV heads, vocabulary).",
     "Python", "`skipstack/workload.py` (LLMConfig list); also used by the roll-up as `R.MODELS`",
     "python -m skipstack.workload        # prints the workload table",
     "table on screen",
     ["Convention used everywhere: a PyTorch Linear weight is [out, in]; on a crossbar the inputs drive the rows and "
      "outputs are read on the columns, so the crossbar holds W transposed.",
      "Models: SmolLM2-135M (smoke tests), TinyLlama-1.1B (dev), Llama-3.2-1B, Llama-2-7B, Llama-3(.1)-8B, Llama-3.1-70B."])
step("4.2 Pruning and perplexity (`skipstack/prune.py`)",
     "Prune real checkpoints without retraining (Wanda or magnitude) and measure WikiText-2 perplexity.",
     "PyTorch + Transformers (env skipstack-gpu); layer-streamed so one decoder layer is in memory at a time",
     "`skipstack/prune.py`; sweeps `scripts/smollm2_sweep.sh`, `scripts/run_shared_mask_sweep.sh`",
     "# the runs in runs/ used WikiText-2 calibration (default is C4), 128 samples x 2048 tokens\n"
     "python -m skipstack.prune prune --model smollm2-135m --pattern unstructured --sparsity 0.5 \\\n"
     "       --calib wikitext --eval      # -> runs/smollm2-135m_wanda_unstructured_s50/\n"
     "python -m skipstack.prune prune --model smollm2-135m --pattern 2:4 --calib wikitext --eval\n"
     "python -m skipstack.prune eval  --model smollm2-135m --masks runs/smollm2-135m_wanda_unstructured_s50",
     "`runs/<model>_<method>_<pattern>/masks/layer_XXX.npz` (packed keep-masks), `meta.json` (perplexity)",
     ["Patterns: unstructured, N:M (2:4), blockB (crossbar-aligned blocks), shared-group masks (sgG-..., sgrG-...).",
      "41 runs on SmolLM2-135M and TinyLlama-1.1B. Dense perplexity (prune.py protocol): SmolLM2 15.4, TinyLlama 7.77.",
      "SmolLM2: unstructured 30% -> 17.2, 50% -> 33.9; 2:4 -> 111. TinyLlama unstructured 50% -> 10.8.",
      "Tile-shaped (block) pruning destroys accuracy (perplexity in the thousands or more). Shared masks are not viable "
      "without fine-tuning."])
step("4.3 Crossbar statistics of the masks (`skipstack/tilestats.py`, `reorder.py`, `summary.py`)",
     "Ask: does pruning leave whole tiles / 32-row segments empty, so that arrays or ADC conversions can be skipped?",
     "numpy; every statistic is compared with an i.i.d. random mask of the same density (null model)",
     "`skipstack/tilestats.py`, `skipstack/reorder.py` (row/column permutations), `skipstack/sensitivity.py`, `skipstack/summary.py`",
     "python -m skipstack.tilestats runs/<run>            # real masks\n"
     "python -m skipstack.tilestats runs/<run> --random   # null model\n"
     "python -m skipstack.reorder   runs/<run>\n"
     "python -m skipstack.summary                          # -> runs/summary.csv",
     "`runs/<run>/tilestats*.json`, `reorder*.json`, `runs/summary.csv`",
     ["Key finding: unstructured pruning keeps accuracy but leaves **0 % empty 128x128 tiles**, even after four "
      "reordering methods. LLM masks look random at crossbar scale.",
      "So the hardware cannot rely on pruning for big savings; this is why the final design exploits the zeros that "
      "already exist (weight-aware ADC code, zero segments, empty bit planes)."])

# ===================================================================================================== 5 first circuit + literature
h1("5. Step 2 - First circuit demo, literature and baselines")
step("5.1 8x4 crossbar demo (`sim/spice/crossbar_ou.py`)",
     "Show at transistor level that a 1T1R crossbar multiplies and adds, and that a pruned OU column can skip its ADC.",
     "ngspice", "`sim/spice/crossbar_ou.py`",
     "~/miniforge3/envs/skipstack/bin/python sim/spice/crossbar_ou.py",
     "`sim/spice/out/crossbar_ou.*` (netlist, waveforms, plot, table)",
     ["Weight bit = resistance (LRS 10 k = 1, HRS 1 M = 0); multiply = Ohm's law, add = Kirchhoff's current law.",
      "Exact integer dot product reconstructed from the simulated currents."])
step("5.2 Literature and the papers we compare with",
     "Know the closest work and collect their published numbers with exact locations.",
     "reading + figure digitizing",
     "`docs/LITERATURE_REVIEW.md`, `docs/references/closest_work_benchmarks.md`, `docs/references/raptor_digitized/`",
     None, "the reference tables used by the comparison scripts",
     ["Raptor (ISCA 2026): logic on 3D DRAM; its curves were digitized from Fig. 14/18; only its 0.376 pJ/bit DRAM "
      "energy is silicon-measured.",
      "PRIMAL (arXiv 2601.13628): 7 nm simulation; Llama-3.2-1B and Llama-3-8B at 1024/1024 and 2048/2048 tokens.",
      "Dong et al. ISSCC 2026: 55 nm silicon + modelled LPDDR3; LLaMA2-7B and LLaMA3-8B on MT-Bench (W4A8, speculative "
      "decoding).",
      "CHIME (vision-language models) was read but its workloads were not run.",
      "Do not claim \"first\"; talk to the institute IP cell before public disclosure if a patent is wanted."])

# ===================================================================================================== 6 circuits
h1("6. Step 3 - Analog circuit blocks in SKY130 (ngspice)")
p("Every crossbar circuit was built at transistor level with the open SkyWater 130 nm PDK, because the 65 nm kit "
  "was not available on this machine. Energy is always the integral of V x I of the simulated supply currents "
  "(never a hand formula). The 65 nm Spectre versions come later (section 15).")
h2("6.1 Shared infrastructure")
table([["File", "Role"],
       ["`sim/sky130/spice.py`", "finds the PDK ($PDK_ROOT, default ../tools/pdk), runs ngspice in batch, parses .meas results and waveforms; `run(reuse=True)` skips a run whose netlist is byte-identical"],
       ["`sim/sky130/blocks.py`", "netlist generators for the circuit blocks (cell, column, clamp, drivers, comparator, SAR...)"],
       ["`sim/sky130/wires.py`", "wire R and C per segment from the PDK's own extraction data (docs/references/sky130_rcx/)"],
       ["`sim/sky130/models/reram_sky130.lib`", "SkyWater ReRAM model ported to an ngspice B-source (the OpenVAF compiler could not be used)"]],
      [52, 118])
h2("6.2 The seven blocks")
table([["#", "Block / script", "What it measures", "Result used"],
       ["1", "1T1R cell `tb_cell.py`", "access transistor, 4 resistance levels (2 bits), read current and error, leakage, read energy, 27 and 105 C", "low-conductance levels 3.26 M / 582 k / 319 k / 220 k at 0.2 V; cell 7.96 um2"],
       ["2", "Column `tb_column.py`", "128 cells on a bitline + OTA clamp + charge integrator: linearity, IR drop, energy per read, OU height k", "k = 32 rows within 0.5 LSB (0.23 LSB) with low-G cells, met4 bitline strap and popcount correction"],
       ["3", "Wordline driver `tb_wldriver.py`", "energy per pulse, rise/settle time on a full 128-cell row", "1.36 pJ per pulse at 1.8 V"],
       ["4", "Sample-and-hold + 8:1 mux `tb_shmux.py`", "sample gain, injection, settling, energy", "0.071 pJ per sample; the 8:1 mux path failed linearity (0.56 LSB), so one ADC per column"],
       ["5", "SAR ADC `tb_adc.py`", "StrongARM comparator, cap DAC, std-cell SAR logic; transfer sweep INL/DNL; energy vs bits; lower-start (weight-aware code)", "6-bit: 2.31 pJ, 120 ns, INL 0.13 / DNL 0.23 LSB, LSB 3.35-4.2 mV; 7-bit failed validation"],
       ["6", "Shift-and-add `tb_shiftadd.py`", "accumulator correctness and energy per accumulate", "0.32 pJ at 1.2 V"],
       ["7", "Full tile `tb_tile.py`", "128x128 tile with real 2:4-pruned SmolLM2 weights (layer 15 q_proj) and real inputs; calibration on 10 passes, test on 8 unseen", "128/128 test outputs exact after a trimmed readout (column sums 0-16 only); 18 passes, 6.9 h"]],
      [6, 34, 70, 60])
h3("How to run (each writes sim/sky130/out/<block>.json)")
code("""
PY=~/miniforge3/envs/skipstack/bin/python
$PY sim/sky130/tb_cell.py
$PY sim/sky130/tb_wldriver.py
$PY sim/sky130/tb_column.py [--quick] [--reuse]
$PY sim/sky130/tb_shmux.py
$PY sim/sky130/tb_adc.py          # options: --designs N:b, --sweep P, --vrp, --vtop, --inp shmux, ...
$PY sim/sky130/tb_shiftadd.py
~/miniforge3/envs/skipstack-gpu/bin/python sim/sky130/tile_workload.py   # real weights/inputs for the tile
$PY sim/sky130/tb_tile.py --workers 8      # long: hours; ~2 GB RAM per worker
""")
h3("Design decisions and why")
bullets([
    "**Low-conductance cells + met4 bitline strap**: IR drop on the bitline limited the OU to 8 rows; with low-G "
    "levels and a strap the column reaches 32 rows.",
    "**Popcount correction**: each active row adds a small fixed charge (~0.15-0.18 LSB); it is subtracted using the "
    "number of active rows (known digitally).",
    "**One 6-bit ADC per column**: the shared mux path was not linear enough; 6 bits suffice because unpruned weights "
    "at k = 32 never need more than 6 bits (measured, section 7).",
    "**SAR logic at 1.2 V**: the standard-cell SAR logic was 80 % of the ADC energy at 1.8 V.",
    "**Exact readout needs alignment**: at ~1 ADC code per unit, the quantization error must be in the budget; the "
    "tile needed a shared per-pass reference shift and a V_RP trim.",
])
h3("Pitfalls")
bullets([
    "ngspice runs: about 8 parallel workers saturate the machine; each run spends ~1 min loading the SKY130 library.",
    "Always restrict saved vectors with `.save` in big netlists, otherwise memory grows without bound (an OOM killed runs once).",
    "The conda ngspice-41 has no KLU solver (`.options klu` is silently ignored).",
    "Noise and mismatch are NOT in the ngspice runs; they come with the 65 nm Monte Carlo (section 15).",
])

# ===================================================================================================== 7 statistics
h1("7. Step 4 - Measured sparsity statistics on real models")
step("7.1 Weight-aware ADC bits (`sim/sky130/weight_aware_bits.py`)",
     "For every 32-row column segment of every layer: the largest possible sum, hence the ADC bits needed, and how "
     "many segments are all zero.",
     "PyTorch (loads the checkpoint), numpy", "`sim/sky130/weight_aware_bits.py`",
     "PY=~/miniforge3/envs/skipstack-gpu/bin/python\n"
     "$PY sim/sky130/weight_aware_bits.py --k 32 --dense HuggingFaceTB/SmolLM2-135M\n"
     "$PY sim/sky130/weight_aware_bits.py --k 32 --run runs/smollm2-135m_wanda_2-4",
     "`sim/sky130/out/weight_aware_bits_<run>_k32.json`",
     ["Unpruned models never need more than **6 bits** at k = 32 (so the 6-bit SAR is enough).",
      "Mean bits including skips: SmolLM2 3.63 (14.0 % skipped), Llama-2-7B 3.77 (11.7 % skipped)."])
step("7.2 Input bit planes (`sim/sky130/act_bitplanes.py`)",
     "How many of the 8 input bit planes a 32-input group really needs, on real activations.",
     "PyTorch hooks on every linear layer, WikiText-2 tokens", "`sim/sky130/act_bitplanes.py`",
     "$PY sim/sky130/act_bitplanes.py --model HuggingFaceTB/SmolLM2-135M --k 32 --tokens 4096",
     "`sim/sky130/out/act_bitplanes_<model>_k32.json`",
     ["With a **per-tensor** int8 scale: 4.6 planes per group (SmolLM2), 4.3 (TinyLlama), 3.7 (Llama-2-7B).",
      "Important later: the real system quantizes activations **per token**, which uses the full 8-bit range on every "
      "token and so drives more planes (5.5-6.2, section 13). The roll-up used the per-tensor numbers, which is one "
      "reason it was optimistic."])

# ===================================================================================================== 8 DRAM
h1("8. Step 5 - DRAM dies: KV cache and attention")
step("8.1 KV-cache streaming (`sim/dram/kv_hbm.py`)",
     "Energy per bit and bandwidth for reading the KV cache from HBM3/HBM4 dies.",
     "Ramulator 2.1 (cycle-level JEDEC timing) + Ayna HBM power model (`../tools/ramulator2`)", "`sim/dram/kv_hbm.py`",
     "python sim/dram/kv_hbm.py", "`sim/dram/out/kv_hbm.json`",
     ["3.42 pJ/bit simulated to the base die vs 3.29 pJ/bit published: the setup agrees with the literature."])
step("8.2 Attention at the banks (`sim/dram/attn_pim.py`)",
     "Time and energy of decode attention computed inside the DRAM dies (per bank, per bank group, or on the base die).",
     "AttAcc's PIM-extended Ramulator (timing) + published per-bit energies (Fine-Grained DRAM, MICRO 2017)",
     "`sim/dram/attn_pim.py` (MODELS dict at the top: add a model there before using it)",
     "python sim/dram/attn_pim.py                       # 70B/8B grid\n"
     "python sim/dram/attn_pim.py --models smollm2-135m,tinyllama-1.1b --ctxs 1536 --batches 1 --pims bank \\\n"
     "       --out attn_pim_extra.json                  # extra grids accumulate in this file",
     "`sim/dram/out/attn_pim.json`, `attn_pim_extra.json`",
     ["Attention at the banks pays only the cell energy for KV bytes (0.55 pJ/bit) instead of 3.29 pJ/bit to ship "
      "them to the logic die. In the exact workload runs attention is 1-10 % of the token energy."])

# ===================================================================================================== 9 roll-up
h1("9. Step 6 - The roll-up model (estimate)")
p("Before the logic die and the system existed, a composition model multiplied the simulated circuit energies by "
  "operation counts from the model shapes and the measured statistics. It is an **estimate**, used to decide what to "
  "build next.")
table([["Script", "What it compares", "Output"],
       ["`sim/sky130/rollup_raptor.py`", "SkipStack vs Raptor on Llama-3.1-70B decode (8-bit, 4K context, batch 1-64); the Design dataclass holds every option", "out/rollup_raptor.json"],
       ["`sim/sky130/compare_dense.py`", "unpruned SkipStack vs Raptor at 4K and 64K context", "out/compare_dense.json"],
       ["`sim/sky130/compare_papers.py`", "SkipStack vs PRIMAL and Dong on their models", "out/compare_papers.json"]],
      [46, 92, 32])
bullets([
    "History: first 2.25 J/token for 70B (ADC 93 % of the energy); then SAR at 1.2 V, k = 32, weight-aware bits, bit "
    "planes and the logic die brought it to **0.150 J, 1.13 ms per token** (Raptor at least 0.211 J, 0.34 ms).",
    "**Superseded where an exact run exists**: on Llama-3-8B the roll-up said 16.4 mJ, 0.356 ms; the exact simulator "
    "(section 13) gives 27.0 mJ, 0.517 ms. The 70B figure exists only as a roll-up and should be presented as an "
    "optimistic estimate.",
])

# ===================================================================================================== 10 logic die
h1("10. Step 7 - The logic die (Verilog RTL, verified, placed and routed)")
p("Each block was written in synthesizable Verilog, simulated against a Python golden model on real data, then "
  "pushed through OpenROAD-flow-scripts (synthesis, floorplan, placement, clock tree, routing, parasitic extraction). "
  "The routed netlist was simulated again with the same checks, and OpenSTA computed power from the simulated "
  "switching activity (VCD) and the extracted parasitics (SPEF).")
h2("10.1 The digital flow (`sim/logic/flow_lib.py`)")
bullets([
    "Runs everything inside the ORFS container: `podman run --rm -v sim/logic:/work:Z ... docker.io/openroad/orfs:26Q4-229-g64939f371`.",
    "Platforms: **sky130hd** (130 nm, tt 25 C, 1.8 V) and **asap7** (7 nm predictive, TT, 0.7 V).",
    "Cell simulation models are generated by Yosys from the Liberty files (`sim/logic/flow/cells_sim_*.v`).",
    "`pnr(..., extra=...)` appends lines to the ORFS config.mk (e.g. VERILOG_DEFINES); work folders `sim/logic/flow/<platform>_<design>/`.",
    "Zero-delay gate simulation: glitch power is not captured.",
])
h2("10.2 The blocks")
table([["Block", "RTL / testbench / runner", "Function", "Result (130 nm / 7 nm)"],
       ["L1 psum_reduce", "`rtl/psum_reduce.v`, `tb/tb_psum_reduce.v`, `run_psum_reduce.py`", "adds 16 partial sums per cycle, requantizes to int8 (multiply in its own pipeline stage)", "4.28 pJ per partial sum, 0.060 mm2"],
       ["L2 bitplane_sched", "`rtl/bitplane_sched.v`, `tb/...`, `run_bitplane_sched.py`", "activation sparsity: per 32-input group, drives only needed bit planes", "exact on 4,096 real groups; 180 pJ/group, 0.025 mm2 / 4.5 pJ, 311 um2"],
       ["SAR controller", "`rtl/sar_ctrl.v`, `tb/...`, `run_sar_ctrl.py`", "digital SAR logic (same as the SPICE ADC)", "606 um2 (7 nm); the 130 nm power check vs ngspice was 2.3-3.3x off, so 7 nm absolute SAR energies are not used"],
       ["L3 sparse_prog", "`rtl/sparse_prog.v`, `tb/tb_sparse_prog.v`, `run_sparse_prog.py`", "weight sparsity at programming: 8-array split, zero-segment detection, ADC code, lazy array allocation (20-bit array id)", "exact on 4,096 real segments (RTL and routed); 0.089 mm2, 200 MHz, 1.04 nJ per segment (once) / 1163 um2"],
       ["ld_gemv", "`rtl/ld_gemv.v`", "activation buffer -> NT L2 schedulers -> round-robin onto the DN TSVs; pass timers; READ; L1", "in the system run"],
       ["kv_ctrl", "`rtl/kv_ctrl.v`", "stores K and V of each token, sends Q and GO, collects the attention output", "in the system run"],
       ["tsv_tx / tsv_rx", "`rtl/tsv_link.v`", "registered at both ends, credit flow control, one beat per cycle", "in the system run"],
       ["ld_top", "`rtl/ld_top.v`", "everything connected (+ copy engine attention output -> activation buffer)", "1.01 mm2, ~128 MHz at 130 nm (WNS -2.8 ns at 200 MHz); 0.0126 mm2, 200 MHz at 7 nm"]],
      [24, 46, 56, 44])
h3("How to run")
code("""
PY=~/miniforge3/envs/skipstack-gpu/bin/python      # any env with numpy; Icarus is taken from envs/eda
$PY sim/logic/run_psum_reduce.py
$PY sim/logic/run_bitplane_sched.py
$PY sim/logic/run_sar_ctrl.py
$PY sim/logic/run_sparse_prog.py --segments 4096   # L3 + place-and-route of ld_top (PNR_SMALL)
# results: sim/logic/out/*.json ; routed databases: sim/logic/flow/<platform>_<design>/orfs/results/...
""")
h3("Layout images (for presenting)")
bullets([
    "`docs/layout/orfs_*` - OpenROAD's own images of the routed dies (placement, routing, everything) at 130 nm and 7 nm.",
    "`docs/layout/logic_die_blocks_sky130hd.png` - the 130 nm logic die coloured by block; made with "
    "`sim/logic/flow/dump_insts.tcl` (dumps every cell's position) and `docs/layout/plot_blocks.py` (matplotlib). "
    "Buffers are 59 % of the area: they should become SRAM macros.",
    "Magic is not installed; KLayout exists only in the container and its renders with the ORFS layer file were unusable.",
])
h3("Pitfalls")
bullets([
    "Never run two ORFS containers on the same folder at once (the :Z SELinux relabel breaks the other run).",
    "Timing at 130 nm: the requantization multiply needed its own pipeline stage, and sparse_prog needed registered "
    "inputs; the integrated ld_top still misses 200 MHz by 2.8 ns (wires and fanout everywhere).",
    "Field widths matter: a 16-bit array id was too small for a whole model (75,360 arrays) and became 20 bits.",
])

# ===================================================================================================== 11 TSV packets
h1("11. Step 8 - TSV links and packets")
table([["Link", "Packet", "Bits", "Fields"],
       ["DN", "PLANE", "57", "op, proj, row tile, row group, bit, sign plane, last, 32 wordline enables"],
       ["DN", "PROG", "125", "op, physical array (20 b), proj, row tile, column tile (8 b), sign, slice, row group, column, ADC code, 64 level bits"],
       ["DN", "READ", "34", "op, proj, row tiles, outputs (16 b)"],
       ["UP", "beat", "2 + 16 x 24", "first, last, 16 partial sums"],
       ["KV down", "KV_WR / Q / GO", "290 / 290 / 98", "op, K or V, layer, head, position, chunk, 32 bytes (GO: query scale)"],
       ["KV up", "beat", "263", "head, chunk, 32 bytes of attention output"]],
      [16, 26, 24, 104])
bullets([
    "Energy 0.5 pJ/bit (PUBLISHED, Chatterjee et al. MICRO 2017); bandwidth one HBM3 stack, 1024 x 6.4 Gb/s (JEDEC).",
    "`sim/system/tsv_traffic.py` checks the traffic formula against the RTL's link counters and builds the 70B table.",
    "**Finding**: without per-die pre-reduction a 70B token sends 13 Gbit of partial sums up and the time per token "
    "triples; with 8 dies adding their own row tiles first, the TSVs cost 0.2 ms and 0.7 mJ per token.",
    "Because the column-tile field is 8 bits, one GEMV covers at most 256 column tiles (32,768 outputs). Larger "
    "matrices (the lm_head) are split by output columns into several GEMVs. Widening the field is a later fix.",
])

# ===================================================================================================== 12 system
h1("12. Step 9 - The connected system (logic die + crossbar dies + DRAM dies)")
p("This is where the pieces become one machine: the real logic-die RTL talks over the TSV links to bit-true models of "
  "the crossbar dies and the DRAM dies, and runs real SmolLM2 layers token by token. Every output is checked against "
  "a golden Python model that uses exactly the same integer arithmetic.")
table([["File", "Role"],
       ["`sim/system/ref_model.py`", "golden model: W8 per output channel, A8 per token, KV8 with static per-layer scales, attention in double precision in the exact DRAM order; writes the stimulus (out/stim/: wseg.hex, cmds.hex, vec.hex, gold.hex, goldq.hex, reals.hex, dram_cfg.hex, info.json); also whole-model accuracy; `--masks` applies pruning masks"],
       ["`sim/system/models/xbar_die.v`", "bit-true crossbar dies: allocation directory, per-code conversion histogram, skip count, bound checks, per-die pre-reduction (NDIE), overflow checks"],
       ["`sim/system/models/dram_die.v`", "KV storage + attention computed in the same double-precision order as the golden model"],
       ["`sim/system/tb/tb_system.v`", "programming phase, then the command list (GEMV / KV store / attention); checks every output; TSV counters (64-bit)"],
       ["`sim/system/run_system.py`", "compiles with Icarus (defines from info.json: NARR, OMAX, layers, heads...), runs, writes out/system{tag}_ndie{N}.json"]],
      [44, 126])
h3("How to run")
code("""
PY=~/miniforge3/envs/skipstack-gpu/bin/python
cd sim/system
$PY ref_model.py --layers 2 --tokens 6 --eval-tokens 4096     # 2 layers + whole-model accuracy (~minutes)
$PY run_system.py --ndie 4                                    # ~10 min
$PY ref_model.py --layers 30 --tokens 3 --eval-tokens 0       # whole SmolLM2 + lm_head
$PY run_system.py --tag _full                                 # ~70 min, ~2 GB RAM
$PY ref_model.py --layers 30 --tokens 3 --eval-tokens 0 \\
    --masks ../../runs/smollm2-135m_wanda_unstructured_s50
$PY run_system.py --tag _full_pruned50
""")
h3("Results")
full = J(SYS / "system_full_ndie4.json")
fullp = J(SYS / "system_full_pruned50_ndie4.json")
rows = [["Run", "GEMV outputs", "Errors", "Attention mismatches", "Arrays", "Segments written", "Next tokens"]]
rows.append(["SmolLM2 layers 0-1, 6 tokens", "62,208", "0", "0", "4,000", "1,632,147", "-"])
for nm, d in (("Whole SmolLM2 (30 layers + lm_head), 3 tokens", full), ("Whole SmolLM2, 50 % pruned (Wanda unstructured)", fullp)):
    if d:
        rows.append([nm, f"{d['result']['gemv_outputs']:,}", f"{d['result']['errors']:,}", f"{d['result']['attn_mismatch']}",
                     f"{d['prog']['alloc']:,}", f"{d['prog']['written']:,}", str(d["stimulus"]["next_tokens"])])
    else:
        rows.append([nm, "running", "", "", "", "", ""])
table(rows, [44, 20, 14, 20, 16, 24, 32])
bullets([
    "**Bit-exact** means every accumulator value and every int8 output of every GEMV, and every attention byte, equals "
    "the golden model.",
    "Accuracy of the system's integer arithmetic over whole models (WikiText-2, 512-token windows): SmolLM2 perplexity "
    "22.37 vs 20.85 in float (4096 tokens, 88 % top-1 agreement); TinyLlama 9.48 vs 9.27 (2048 tokens, 94 %).",
    "Host-side for now (done in Python, not hardware): RMSNorm, RoPE, SiLU, residual adds, per-token quantization.",
])

# ===================================================================================================== 13 workload sim
h1("13. Step 10 - Exact workload simulator and the papers' workloads")
p("The RTL system is exact but slow (an hour for 3 tokens of a 135M model). The event-exact simulator "
  "(`sim/system/workload_sim.py`) counts exactly the same events as the RTL - bit planes driven, conversions per ADC "
  "code, skipped conversions, array passes, partial sums, TSV bits - with numpy, on real models and real prompts, and "
  "multiplies them by the simulated circuit energies. It was validated equal to the RTL counters on every count "
  "(`--validate`, output out/workload_validation.json).")
h3("How it works")
bullets([
    "Static part (once per checkpoint): int8 weights per output channel -> per 32-row group and ADC code, the number of "
    "conversions; arrays allocated per row tile; widest code per group. Cached in out/cache/gemv_<model>.pkl.",
    "Dynamic part: forward hooks on every Linear layer capture each decode step's input, quantize it per token, and "
    "count planes and wordline pulses exactly as bitplane_sched.v does.",
    "Time per token: q|k|v and gate|up run in parallel on their own arrays; TSV readouts are serial; attention from the "
    "DRAM simulation at the workload's context length.",
    "Two modes counted in the same pass (same tokens): **sparse** = the logic die as built; **dense** = the same "
    "hardware with sparsity off (all arrays, all 8 planes, every column at 6 bits).",
    "Workloads: `fixed:IN/OUT` = WikiText-2 text, IN prompt tokens then OUT decode steps teacher-forced; "
    "`mtbench` = the first N MT-Bench prompts, greedy generation of 512 new tokens each.",
])
h3("How to run")
code("""
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export MALLOC_MMAP_THRESHOLD_=1048576 MALLOC_ARENA_MAX=4     # needed for 7B/8B (see section 18)
PY=~/miniforge3/envs/skipstack-gpu/bin/python
$PY sim/system/workload_sim.py --validate
$PY sim/system/workload_sim.py --model unsloth/Llama-3.2-1B --workload fixed:1024/1024
$PY sim/system/workload_sim.py --model NousResearch/Meta-Llama-3-8B --workload mtbench --prompts 4 --new 512
$PY sim/system/workload_sim.py --model HuggingFaceTB/SmolLM2-135M --workload fixed:1024/1024 \\
    --masks runs/smollm2-135m_wanda_unstructured_s50
$PY sim/system/compare_workloads.py          # -> out/compare_workloads.md / .json
""")
small("Run 7B/8B jobs under a memory cap so they cannot take the machine down, e.g. "
      "`systemd-run --user --unit NAME -p MemoryMax=26G bash -c '...'` (systemd jobs also survive the terminal closing).")
h2("13.1 Results on the papers' own models and workloads")
cw = J(SYS / "compare_workloads.json") or []
rows = [["Paper", "Model, workload", "Paper mJ/token", "Paper ms/token", "SkipStack mJ", "SkipStack ms", "Energy", "Speed"]]
for r in cw:
    s = r.get("skipstack")
    if not s:
        continue
    rows.append([r["paper"], f"{r['model'].split(' (')[0]}, {r['io']}",
                 f"{r['mJ']:.1f}" + (" (incl. prefill)" if "prefill" in r["basis"] else ""),
                 f"{r['ms']:.2f}" if r["ms"] else "-", f"{s['mJ']:.1f}", f"{s['ms']:.3f}",
                 f"{r['energy_ratio']:.2f}x", f"{r['speed_ratio']:.0f}x" if r.get("speed_ratio") else "-"])
table(rows, [20, 44, 24, 16, 18, 16, 14, 18])
bullets([
    "Caveats: PRIMAL is a 7 nm simulation; Dong is 55 nm silicon (W4A8, speculative decoding) with modelled LPDDR3; "
    "the papers' per-token figures marked \"incl. prefill\" include the prompt, SkipStack's do not (the host runs prefill).",
    "ADC is 54-59 % of the energy; the weight-aware code averages 4.3 bits instead of 6; 5.5-6.2 of 8 planes are driven; "
    "12-13 % of conversions are skipped (zero segments) on these dense checkpoints.",
])

# ===================================================================================================== 14 sparse vs dense
h1("14. Step 11 - Sparse vs non-sparse, and pruned models")


def wl(stem):
    return J(SYS / f"workload_{stem}.json")


h2("14.1 Sparsity on vs off (same hardware, same tokens)")
rows = [["Model, workload", "mJ/token on", "mJ/token off", "Energy saved", "ms/token on", "ms/token off", "Time saved"]]
for f in sorted(glob.glob(str(SYS / "workload_*_nosparsity.json"))):
    stem = Path(f).name[len("workload_"):-len("_nosparsity.json")]
    on, off = wl(stem), J(f)
    if not on or "wanda" in stem:
        continue
    rows.append([f"{on['model'].split('/')[-1]}, {on['workload']}", f"{on['J_per_token']*1e3:.2f}",
                 f"{off['J_per_token']*1e3:.2f}", f"{off['J_per_token']/on['J_per_token']:.2f}x",
                 f"{on['tpot_ms']:.3f}", f"{off['tpot_ms']:.3f}", f"{off['tpot_ms']/on['tpot_ms']:.2f}x"])
if len(rows) == 1:
    rows.append(["(runs in progress)", "", "", "", "", "", ""])
table(rows, [50, 20, 20, 20, 20, 20, 20])
small("\"Off\" = all (column tile, sign, slice) arrays allocated, all 8 bit planes driven, every column converted at 6 "
      "bits; the logic die's L2 scheduler energy is not charged. On SmolLM2 the off mode reports 7.43 planes per group "
      "and some \"skipped\" conversions: both are padding (576 is not a multiple of 128).")

h2("14.2 Pruned SmolLM2 and TinyLlama (WikiText-2, 1024 prompt / 1024 decode)")
ACC = {"smollm2-135m": "smollm2-135m", "tinyllama-1.1b": "tinyllama-1.1b-intermediate-step-1431k-3t"}
DENSE_PPL = {"smollm2-135m": "15.4", "tinyllama-1.1b": "7.77"}
rows = [["Model, pruning", "Pruned", "Perplexity float (prune.py)", "Perplexity system int8 (512 win.)", "mJ on", "mJ off",
         "Mean ADC code", "Conv. skipped"]]
for mk in ("smollm2-135m", "tinyllama-1.1b"):
    for tag in ("", "_wanda_unstructured_s30", "_wanda_unstructured_s50", "_wanda_2-4"):
        on, off = wl(f"{mk}{tag}_fixed1024-1024"), wl(f"{mk}{tag}_fixed1024-1024_nosparsity")
        if not on:
            continue
        if tag:
            meta = J(REPO / "runs" / f"{mk}{tag}" / "meta.json") or {}
            pf = f"{meta.get('ppl_wikitext2', float('nan')):.1f}"
            acc = J(SYS / f"system_accuracy_{ACC[mk]}_{mk}{tag}.json")
        else:
            pf = DENSE_PPL[mk]
            acc = J(SYS / f"system_accuracy_{ACC[mk]}.json")
        ps = f"{acc['ppl_system_int8']:.2f} (float {acc['ppl_float']:.2f})" if acc else "running"
        pt = on["per_token"]
        rows.append([f"{mk}, {tag[1:].replace('wanda_', '') or 'unpruned'}",
                     f"{(on['pruning'] or {}).get('pruned_fraction', 0):.0%}", pf, ps,
                     f"{on['J_per_token']*1e3:.3f}", f"{off['J_per_token']*1e3:.3f}" if off else "-",
                     f"{pt['mean_adc_code']:.2f}", f"{pt['conv_skip_fraction']:.1%}"])
if len(rows) == 1:
    rows.append(["(runs in progress)", "", "", "", "", "", "", ""])
table(rows, [36, 14, 22, 32, 15, 15, 18, 18])
bullets([
    "Pruning lowers the energy only a little (mainly through a lower ADC code): random-looking masks almost never make "
    "a whole 32-row segment zero, so no extra conversions are skipped.",
    "The large saving comes from the sparsity hardware itself (on vs off), on unpruned models.",
    "The 2:4 pattern and 50 % unstructured cost a lot of accuracy on these small models; read energy and perplexity together.",
])

# ===================================================================================================== 15 spectre
h1("15. Step 12 - The 65 nm Spectre kit (lab)")
p("`sim/spectre/make_tb65.py` generates a PDK-agnostic kit in `sim/spectre/tb65/`. The testbenches instantiate "
  "`skip_nmos` / `skip_pmos` and include `pdk.local.scs`, which you write on the lab machine. Nothing from the PDK is "
  "in the repository; only numbers come back.")
table([["File", "Content"],
       ["`common.scs`", "includes pdk.local.scs and the ReRAM Verilog-A model; subcircuits: 1T1R cell, 5-transistor OTA, StrongARM comparator, inverter"],
       ["`tb1_devices.scs`", "device check: Id-Vg, on-resistance (verifies the device mapping)"],
       ["`tb2_cell.scs`", "1T1R read currents per level, leakage, access-width sweep, 105 C"],
       ["`tb3_column.scs`", "128-row column, 32 active rows, OTA clamp + integrator; sweep of active rows -> linearity"],
       ["`tb3r_p00..11.scs`", "the same column with random weights and inputs: energy per column read, including restoring the integration node (the 130 nm E_col is measured the same way)"],
       ["`tb4_comparator.scs`", "StrongARM offset (ramp, at the ADC's input common mode) + 50-run Monte Carlo (mismatch)"],
       ["`tb5_sar_b1..6.scs` + `sar65_cells.scs`", "6-bit SAR ADC at each weight-aware width b: transistor-level SAR logic (no standard cells needed); codes, offset, energy per conversion by supply"],
       ["`run65.sh`", "runs all of them (or the ones named), then post65.py"],
       ["`reram.va`, `LICENSE.reram_model`", "SkyWater ReRAM Verilog-A model (Apache-2.0)"],
       ["`post65.py`", "reads the PSF-ASCII results; writes out/results65.json (circuit-level numbers, leaves the lab) and out/devices65_LAB_ONLY.json (device numbers, stays)"]],
      [44, 126])
p("The ADC netlists come from `sim/spectre/sar65.py`, which writes ONE circuit description in two dialects: Spectre "
  "for the lab and ngspice with SKY130 devices. `sim/spectre/validate_sar65.py` runs the ngspice version at the "
  "operating point of the validated 130 nm ADC and compares it with the SkyWater standard-cell version "
  "(out/sar65_sky130_check.json), so the transistor-level cells are checked before the lab run. The earlier kit used "
  "an ideal Verilog-A SAR register, which draws no supply current: at 130 nm the SAR logic is 80 % of the ADC energy, "
  "so that version would have under-reported the 65 nm ADC energy.")
code("""
cd sim/spectre/tb65
cp ../pdk.local.scs.example pdk.local.scs
# edit pdk.local.scs: model include + corner, VDD, LMIN, skip_nmos/skip_pmos -> core devices
./run65.sh                 # all of them; or only some: ./run65.sh tb1 tb2
# (each one is: spectre X.scs +escchars -format psfascii -raw out/X =log out/X.log)
# -> out/results65.json : the ONLY file that leaves the lab

# back on the workstation: re-price every workload with the 65 nm column + ADC energies
$PY sim/system/reprice65.py path/to/results65.json     # -> sim/system/out/reprice65.json / .md
""")
p("`reprice65.py` is exact for energy: the workload files store every event count (conversions per ADC code, column "
  "reads), and energy is linear in the per-event energies. Only the column read and the ADC change (65 nm); the "
  "wordline driver, sample-and-hold, shift-add, logic die, TSV and DRAM keep their 130 nm / published prices, so the "
  "result is labelled mixed. Time per token is unchanged at the same 15 ns ADC clock.")
note("The kit has not been run in Spectre yet; expect a syntax fix or two. The README in tb65 has a troubleshooting "
     "table (wrong subckt names, model section, OTA bias, comparator common mode, SAR input range). pdk.local.scs is "
     "git-ignored everywhere (`**/pdk.local.scs`).")

# ===================================================================================================== 16 docs
h1("16. Step 13 - Documents, figures, poster")
table([["Item", "Source", "How to rebuild"],
       ["Architecture document", "`docs/ARCHITECTURE.md`", "edited by hand from the result files"],
       ["Technical report (PDF/HTML)", "`docs/report/build_tech_report.py`", "python docs/report/build_tech_report.py"],
       ["A0 poster", "`docs/poster/build_poster.py` (reads numbers from the result files; Fira fonts; renders with Playwright Chromium)", "python docs/poster/build_poster.py"],
       ["Slides", "`docs/report/build_slides*.{js,py}`, `slides_data.json`", "node / python builders"],
       ["Layout images", "`docs/layout/plot_blocks.py`, OpenROAD images", "see section 10"],
       ["This guide", "`docs/report/build_guide_pdf.py`", "~/miniforge3/envs/docgen/bin/python docs/report/build_guide_pdf.py"]],
      [36, 84, 50])

# ===================================================================================================== 17 runbook
h1("17. Runbook: everything in order")
p("Times are on this machine (64 threads, 30 GB). Run long jobs with `systemd-run --user` so they survive the "
  "terminal or editor closing; write a marker file at the end of a job script and wait on the marker.")
table([["#", "Command (from the repo root)", "Env", "Time", "Output"],
       ["1", "python -m skipstack.prune prune / eval ... ; python -m skipstack.tilestats ... ; python -m skipstack.summary", "gpu", "min-h", "runs/"],
       ["2", "python sim/spice/crossbar_ou.py", "cpu", "min", "sim/spice/out"],
       ["3", "python sim/sky130/tb_cell.py, tb_wldriver.py, tb_column.py, tb_shmux.py, tb_adc.py, tb_shiftadd.py", "cpu", "min-h each", "sim/sky130/out"],
       ["4", "python sim/sky130/tile_workload.py ; python sim/sky130/tb_tile.py --workers 8", "gpu ; cpu", "~7 h", "out/tile.json"],
       ["5", "python sim/sky130/weight_aware_bits.py ... ; python sim/sky130/act_bitplanes.py ...", "gpu", "min", "sim/sky130/out"],
       ["6", "python sim/dram/kv_hbm.py ; python sim/dram/attn_pim.py [...]", "gpu", "min", "sim/dram/out"],
       ["7", "python sim/sky130/rollup_raptor.py ; compare_dense.py ; compare_papers.py", "gpu", "s", "estimates"],
       ["8", "python sim/logic/run_psum_reduce.py ; run_bitplane_sched.py ; run_sar_ctrl.py ; run_sparse_prog.py", "gpu + podman", "~1 h each", "sim/logic/out"],
       ["9", "cd sim/system; python ref_model.py --layers 2 --tokens 6 --eval-tokens 4096 ; python run_system.py --ndie 4", "gpu + eda", "~15 min", "system_ndie4.json"],
       ["10", "python ref_model.py --layers 30 --tokens 3 --eval-tokens 0 ; python run_system.py --tag _full", "gpu + eda", "~70 min", "system_full_ndie4.json"],
       ["11", "python sim/system/tsv_traffic.py", "gpu", "s", "tsv_traffic.json"],
       ["12", "python sim/system/workload_sim.py --validate ; then the workloads (section 13)", "gpu", "1B: 1-2 min; 7B/8B MT-Bench: ~20 min", "workload_*.json"],
       ["13", "python sim/system/compare_workloads.py", "gpu", "s", "compare_workloads.md"],
       ["14", "Spectre kit in the lab (section 15)", "lab", "hours", "results65.json"]],
      [7, 88, 20, 25, 30])

# ===================================================================================================== 18 problems
h1("18. Problems met and how they were fixed")
table([["Problem", "Cause", "Fix"],
       ["ngspice memory grew until the machine killed it", "big netlists without `.save` store every vector", "add `.save` for the needed nodes; run ~8 workers, not more"],
       ["ReRAM Verilog-A could not be compiled for ngspice", "the OpenVAF binary could not be used", "port the model to an ngspice B-source (models/reram_sky130.lib); Spectre reads the Verilog-A directly"],
       ["Two place-and-route runs broke each other", "both containers relabel the same folder (SELinux :Z)", "run ORFS jobs one at a time"],
       ["130 nm timing failed", "long multiply path; unregistered inputs", "pipeline the multiply; register sparse_prog inputs; accept ~128 MHz for the integrated die"],
       ["Whole model: 66,431 wrong outputs", "8-bit column-tile field overflowed on lm_head (384 tiles), overwriting layer 4", "split lm_head into GEMVs of at most 256 column tiles; assert every field width"],
       ["Array ids collided on the whole model", "16-bit physical array id < 75,360 arrays", "widen to 20 bits"],
       ["Negative bit counts", "32-bit counters overflowed", "64-bit counters in the testbench"],
       ["Race in the crossbar model", "blocking assignment shared across always blocks", "non-blocking assignment"],
       ["7B run killed (out of memory, 34 GB)", "loading an fp16 checkpoint as bf16 kept two copies", "load with dtype=\"auto\", then .to(bfloat16)"],
       ["7B run killed again during generation", "glibc heap fragmentation from growing KV tensors over 64 threads", "MALLOC_MMAP_THRESHOLD_=1048576, MALLOC_ARENA_MAX=4; MemoryMax cap"],
       ["lm_head counted once more than other layers on MT-Bench", "generate() computes lm_head on the prompt's last row", "forward pre-hook marks the prefill pass; skip it everywhere"],
       ["Transformers 5 crash on RoPE", "rope_theta moved into rope_parameters", "read both places"],
       ["Background jobs vanished", "jobs started from the editor die when it closes", "systemd-run --user; marker files"],
       ["A wait loop never ended / killed itself", "`pgrep -f` / `pkill -f` matched its own command line", "wait on marker files or log lines"],
       ["Roll-up 8B numbers too good", "per-tensor activation statistics from another model", "trust the exact simulator; label roll-up numbers as estimates"],
       ["7 nm SAR energy unreliable", "the flow's 130 nm power was 2.3-3.3x the transistor-level reference", "use 7 nm only for area/timing of the SAR logic"],
       ["KLayout images unreadable", "one layer covered everything with the ORFS layer file", "use OpenROAD's own images + a block-coloured matplotlib map"]],
      [52, 60, 58])

# ===================================================================================================== 19 not done
h1("19. What is not done yet")
bullets([
    "65 nm Spectre results (kit ready, not run); after them, re-run the workload table with 65 nm circuit energies.",
    "70B exact run (the checkpoint does not fit this machine): the 70B number is an estimate.",
    "Vector unit on the logic die for RMSNorm, RoPE, SiLU, residuals and quantization (host Python today).",
    "SRAM macros instead of register buffers (59 % of the 130 nm logic-die area); 200 MHz timing at 130 nm.",
    "10-bit column-tile field (no lm_head split).",
    "Analog noise and mismatch in the accuracy numbers (needs the 65 nm Monte Carlo).",
    "CHIME's vision-language workloads; pruning studies on 7B/8B; NeuroSim / CiMLoop calibration.",
])

# ===================================================================================================== 20 glossary
h1("20. Glossary")
table([["Term", "Meaning"],
       ["Decode, batch 1", "generating one token at a time for one user; the prompt (prefill) is processed before"],
       ["GEMV", "matrix-vector product: one layer's weights times one input vector"],
       ["1T1R", "one transistor + one resistive memory cell; the transistor selects the cell"],
       ["ReRAM", "resistive RAM: a cell whose resistance stores the value; here 4 levels = 2 bits"],
       ["Crossbar / array", "a grid of cells: inputs on rows (wordlines), outputs on columns (bitlines)"],
       ["OU (operation unit)", "the rows switched on together; here 32, so a column adds at most 32 cells per conversion"],
       ["Bit-serial, bit plane", "an int8 input is applied one bit at a time; bit plane b = bit b of all inputs of a group"],
       ["Two's-complement width", "the bits a group really needs; higher planes only repeat the sign and can be merged"],
       ["SAR ADC", "successive-approximation converter: one comparison per bit"],
       ["Weight-aware ADC code", "the number of SAR bits a segment needs, known from its weights at programming time; 0 = skip"],
       ["Slice", "2 bits of a weight's magnitude stored in one cell; 4 slices per int8 weight"],
       ["Partial sum", "one array's contribution to an output; the logic die adds them (L1)"],
       ["Pre-reduction", "a crossbar die adds its own row tiles' partial sums before sending them over the TSVs"],
       ["TSV", "through-silicon via: vertical wire between stacked dies"],
       ["KV cache", "the keys and values of all previous tokens; read every token by attention"],
       ["Near-bank (PIM) attention", "attention computed by small units next to the DRAM banks"],
       ["Wanda", "pruning that ranks weights by |w| x input activation norm; no retraining"],
       ["2:4", "keep 2 of every 4 consecutive weights"],
       ["Perplexity", "language-model quality on text (lower is better)"],
       ["Bit-exact", "every bit of every output equals the golden model"],
       ["ORFS", "OpenROAD-flow-scripts: open RTL-to-layout flow (Yosys, OpenROAD, OpenSTA)"],
       ["VCD / SPEF", "switching-activity dump / extracted parasitics, used together for power"]],
      [40, 130])


# ===================================================================================================== build
def on_page(c, doc):
    c.saveState()
    c.setFont("Sans", 7.5)
    c.setFillColor(MUTED)
    c.drawString(18 * mm, 10 * mm, "SkipStack build guide")
    c.drawRightString(A4[0] - 18 * mm, 10 * mm, f"{doc.page}")
    c.restoreState()


class Doc(SimpleDocTemplate):
    def afterFlowable(self, f):
        if isinstance(f, H):
            self.notify("TOCEntry", (f.toc_level, f.getPlainText(), self.page))


doc = Doc(str(OUT_PDF), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=16 * mm,
          title="SkipStack build guide", author="SkipStack project", subject="How SkipStack was built, step by step")
too_long = [l for l in CODE_LINES if len(l) > CODE_MAX]
assert not too_long, "code lines too long:\n" + "\n".join(too_long)
doc.multiBuild(story, onFirstPage=on_page, onLaterPages=on_page)
print("wrote", OUT_PDF, os.path.getsize(OUT_PDF) // 1024, "KB")
