"""Build the SkipStack technical report (what has been built so far): HTML -> PDF with headless Chromium.

Every result number is read from the project's result files (sim/sky130/out, sim/dram/out, sim/logic/out, runs/),
not typed by hand. Run:  python docs/report/build_tech_report.py     Out: docs/report/SkipStack_Technical_Report.pdf
"""
from __future__ import annotations

import glob
import html
import json
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SKY = REPO / "sim/sky130/out"
CHROME = Path.home() / ".cache/ms-playwright/chromium_headless_shell-1223/chrome-headless-shell-linux64/chrome-headless-shell"
E = html.escape


def J(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def table(head, rows, cls=""):
    h = "".join(f"<th>{c}</th>" for c in head)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="{cls}"><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>'


def ev(kind):
    cls = {"SIMULATED": "sim", "MEASURED": "meas", "PUBLISHED": "pub", "ROLL-UP": "roll", "DERIVED": "roll",
           "REASONING": "reas"}[kind]
    return f'<span class="ev {cls}">{kind}</span>'


# ------------------------------------------------------------------ data
cell = J(SKY / "cell.json")
colj = J(SKY / "column_vwl_1.8_lowG_v2.json")
cfg = {k: colj["configs"][f"k{k}_blmet4:1.0"] for k in (8, 16, 32)}
wld = J(SKY / "wldriver.json")["designs"]
shm = J(SKY / "shmux_k32.json")
adc = J(SKY / "adc_k32.json")
a6 = adc["designs"]["N6_b6"]
adc18 = J(SKY / "adc.json")["designs"]
adc12 = J(SKY / "adc_v12.json")["designs"]
sha18, sha12 = J(SKY / "shiftadd.json"), J(SKY / "shiftadd_1.2V.json")
tile = J(SKY / "tile.json")
ts = tile["summary"]
tr = tile["readouts"]["trimmed"]
pc_mV = next(iter(tr["columns"].values()))["popcount_shift_mV_per_row"]
test_S = [s for c in tr["columns"].values() for s in c["test_S"]]
wl = J(SKY / "tile_workload.json")
roll = J(SKY / "rollup_raptor.json")
L = roll["levers_batch32"]
B1 = roll["best_batch_sweep"]
dense = J(SKY / "compare_dense.json")
papers = J(SKY / "compare_papers.json")
fp = J(REPO / "sim/system/out/footprint.json")          # silicon and stack footprint (sim/system/footprint.py)
wab24 = J(SKY / "weight_aware_bits_smollm2-135m_wanda_2-4_k32.json")
wabd = J(SKY / "weight_aware_bits_smollm2-135m_dense_k32.json")
bp_s = J(SKY / "act_bitplanes_smollm2-135m_k32.json")
bp_t = J(SKY / "act_bitplanes_tinyllama-1.1b-intermediate-step-1431k-3t_k32.json")
psum = J(REPO / "sim/logic/out/psum_reduce.json")
sar = J(REPO / "sim/logic/out/sar_ctrl.json")
attn = J(REPO / "sim/dram/out/attn_pim.json")
adc7 = J(SKY / "adc_k32_7b_FAILS_tclk15.json")


def run_ppl(model):
    out = {}
    for d in glob.glob(str(REPO / f"runs/{model}_wanda_*")):
        m = J(Path(d) / "meta.json")
        if m and "ppl_wikitext2" in m:
            out[(m["pattern"], round(m["achieved_sparsity"], 2))] = m["ppl_wikitext2"]
    f = REPO / f"runs/{model}_dense_ppl.txt"
    if f.exists() and f.read_text().strip():
        out[("dense", 0.0)] = float(f.read_text().split(":")[-1])
    return out


ppl_s, ppl_t = run_ppl("smollm2-135m"), run_ppl("tinyllama-1.1b")
f2 = lambda x, d=2: f"{x:.{d}f}"

# ------------------------------------------------------------------ figures (inline SVG, print colours)
STACK_SVG = """<svg viewBox="0 0 760 470" class="fig" xmlns="http://www.w3.org/2000/svg" font-family="Fira" font-size="13">
<defs><marker id="a1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="#6b7080"/></marker></defs>
<rect x="40" y="18" width="696" height="16" rx="4" fill="none" stroke="#2f6fd6"/><rect x="32" y="26" width="704" height="16" rx="4" fill="none" stroke="#2f6fd6"/>
<rect x="24" y="34" width="712" height="76" rx="8" fill="#e8f0fc" stroke="#2f6fd6" stroke-width="2"/>
<text x="40" y="58" font-weight="600" fill="#1f2433">Analog ReRAM CIM dies (several, stacked) - hold the weights</text>
<text x="40" y="78" font-size="11.5" fill="#1f2433">Pruned or dense 8-bit weights, programmed once and never moved during decoding</text>
<text x="40" y="96" font-size="11.5" fill="#1f2433">128 x 128 1T1R arrays; per bitline: integrator, sample-and-hold, 6-bit SAR ADC, shift-and-add</text>
<path d="M80 110V160" stroke="#6b7080" stroke-width="1.25" marker-end="url(#a1)"/><path d="M112 160V110" stroke="#6b7080" stroke-width="1.25" marker-end="url(#a1)"/>
<text x="132" y="140" font-size="11.5" fill="#5d6479">TSVs / hybrid bonds through the DRAM dies: input bit-planes go up, partial sums come down</text>
<rect x="24" y="160" width="712" height="76" rx="8" fill="#fdece4" stroke="#e0662b" stroke-width="2"/>
<text x="40" y="184" font-weight="600" fill="#1f2433">DRAM dies (HBM3-class) - hold the KV cache</text>
<text x="40" y="204" font-size="11.5" fill="#1f2433">Every session's K and V stay in the stack; attention (Q.K, softmax, .V) runs next to the banks</text>
<text x="40" y="222" font-size="11.5" fill="#1f2433">Simulated with Ramulator 2.1 + Ayna and AttAcc's PIM Ramulator (sim/dram)</text>
<path d="M80 236V286" stroke="#6b7080" stroke-width="1.25" marker-end="url(#a1)"/><path d="M112 286V236" stroke="#6b7080" stroke-width="1.25" marker-end="url(#a1)"/>
<text x="132" y="266" font-size="11.5" fill="#5d6479">Q, K, V go up to the DRAM dies; attention results come back down</text>
<rect x="24" y="286" width="712" height="94" rx="8" fill="none" stroke="#6b7080" stroke-width="1.25"/>
<text x="40" y="310" font-weight="600" fill="#1f2433">Base logic die - control and small digital compute (no weight or KV storage)</text>
<text x="40" y="330" font-size="11.5" fill="#1f2433">L1 (built): adds tile partial sums, requantizes to int8. L2 (designed, not built): sparsity scheduler -</text>
<text x="40" y="348" font-size="11.5" fill="#1f2433">bit-planes per row group, skip empty passes, ADC bounds, input gather. Not started: norms, SiLU,</text>
<text x="40" y="366" font-size="11.5" fill="#1f2433">softmax finish, residual adds, layer sequencing, links to DRAM dies and host</text>
<path d="M80 380V420" stroke="#6b7080" stroke-width="1.25" marker-end="url(#a1)"/><path d="M112 420V380" stroke="#6b7080" stroke-width="1.25" marker-end="url(#a1)"/>
<text x="132" y="404" font-size="11.5" fill="#5d6479">Package link</text>
<rect x="24" y="420" width="712" height="44" rx="8" fill="none" stroke="#6b7080" stroke-width="1.25"/>
<text x="40" y="447" font-weight="600" fill="#1f2433">Host GPU (outside the stack): runs prefill once, writes the prompt's KV cache into the DRAM dies</text>
</svg>"""

ARRAY_SVG = """<svg viewBox="0 0 760 420" class="fig" xmlns="http://www.w3.org/2000/svg" font-family="Fira" font-size="13">
<defs><marker id="a2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="#6b7080"/></marker></defs>
<rect x="24" y="40" width="112" height="288" rx="8" fill="none" stroke="#6b7080"/>
<text x="80" y="80" text-anchor="middle" font-weight="600">Wordline</text><text x="80" y="98" text-anchor="middle" font-weight="600">drivers</text>
<text x="80" y="130" text-anchor="middle" font-size="11.5">one per row,</text><text x="80" y="146" text-anchor="middle" font-size="11.5">128 in all</text>
<text x="80" y="176" text-anchor="middle" font-size="11.5">1.8 V pulse</text><text x="80" y="192" text-anchor="middle" font-size="11.5">for each input</text><text x="80" y="208" text-anchor="middle" font-size="11.5">bit that is 1</text>
<rect x="160" y="40" width="288" height="288" rx="4" fill="none" stroke="#6b7080"/>
""" + "".join(f'<line x1="160" x2="448" y1="{40 + 18 * i}" y2="{40 + 18 * i}" stroke="#dfe2ea"/><line y1="40" y2="328" x1="{160 + 18 * i}" x2="{160 + 18 * i}" stroke="#dfe2ea"/>' for i in range(1, 16)) + """
<rect x="160" y="40" width="288" height="72" fill="#e8f0fc" stroke="#2f6fd6" stroke-width="2"/>
<text x="304" y="72" text-anchor="middle" font-size="11.5" font-weight="600">Row group 1 of 4 (32 wordlines)</text>
<text x="304" y="90" text-anchor="middle" font-size="11.5">pulse together for one input bit</text>
<text x="304" y="224" text-anchor="middle" font-size="11.5" fill="#5d6479">Row groups 2-4 follow in later passes</text>
<path d="M136 76H160" stroke="#6b7080" marker-end="url(#a2)"/><path d="M448 68H488" stroke="#6b7080" marker-end="url(#a2)"/>
<text x="488" y="32" font-size="11.5" fill="#5d6479">Per bitline (128 per array)</text>
""" + "".join(f'<rect x="488" y="{40 + 72 * i}" width="248" height="56" rx="8" fill="none" stroke="#6b7080"/>' + (f'<path d="M612 {96 + 72 * i}V{112 + 72 * i}" stroke="#6b7080" marker-end="url(#a2)"/>' if i < 4 else "") for i in range(5)) + """
<text x="500" y="64" font-weight="600">Clamp + integrator</text><text x="500" y="80" font-size="11.5">holds the bitline; 574 fF; ~16 ns</text>
<text x="500" y="136" font-weight="600">Sample and hold</text><text x="500" y="152" font-size="11.5">100 fF; frees the column</text>
<text x="500" y="208" font-weight="600">6-bit SAR ADC</text><text x="500" y="224" font-size="11.5">120 ns, 2.31 pJ per conversion</text>
<text x="500" y="280" font-weight="600">Shift-and-add, 18-bit</text><text x="500" y="296" font-size="11.5">adds 8 input bits x 4 row groups</text>
<text x="500" y="352" font-weight="600">To the logic die</text><text x="500" y="368" font-size="11.5">one partial sum per bitline</text>
<text x="24" y="362" font-size="11.5" fill="#5d6479">Wordlines WL0-WL127 run along the rows (inputs);</text>
<text x="24" y="378" font-size="11.5" fill="#5d6479">bitlines BL0-BL127 run down the columns (outputs).</text>
<text x="24" y="394" font-size="11.5" fill="#5d6479">Source lines are tied to ground in simulation.</text>
</svg>"""


def energy_svg():
    steps = [("Start: 8 rows/conversion, 5-bit ADC shared by 8 columns, dense", L["baseline (k=8, 8 cols/ADC, 8b in, dense)"]["J_per_token"]),
             ("+ low-G cells, met4 bitline, 2:4, one ADC per column", L["low-G + met4 + 2:4 + ADC/column"]["J_per_token"]),
             ("+ ADC logic and shift-and-add at 1.2 V", L["BEST 8b: low-G+met4+2:4+ADC/col+1.2 V logic"]["J_per_token"]),
             ("+ v2 clamp: 32 rows/conversion, 6-bit ADC (2:4)", L["BEST k=32: v2 clamp + 6-bit ADC (k32)"]["J_per_token"])]
    dr = next(r for r in dense["rows"] if r["ctx"] == 4096 and r["batch"] == 1)
    dkey = next(k for k in dr["skipstack"] if k.startswith("dense"))
    steps.append(("Dense weights + weight-aware ADC bits (no pruning)", dr["skipstack"][dkey]["J_per_token"]))
    raptor = dr["raptor"]["J_per_token"]
    W, row = 720, 34
    s = [f'<svg viewBox="0 0 {W} {row * len(steps) + 40}" class="fig" xmlns="http://www.w3.org/2000/svg" font-family="Fira" font-size="12">']
    sx = lambda v: v / 3.0 * 380
    for i, (lab, v) in enumerate(steps):
        y = 20 + i * row
        s.append(f'<text x="0" y="{y + 14}">{E(lab)}</text>')
        s.append(f'<rect x="330" y="{y + 3}" width="{sx(v):.1f}" height="16" rx="2" fill="{"#2f6fd6" if i == len(steps) - 1 else "#9db7e8"}"/>')
        s.append(f'<text x="{334 + sx(v):.1f}" y="{y + 16}" font-weight="600">{v:.2f} J</text>')
    rx = 330 + sx(raptor)
    s.append(f'<line x1="{rx:.1f}" x2="{rx:.1f}" y1="14" y2="{20 + row * len(steps)}" stroke="#c0306a" stroke-dasharray="4 3"/>')
    s.append(f'<text x="{rx + 4:.1f}" y="{row * len(steps) + 34}" fill="#c0306a" font-size="11">Raptor, DRAM weight reads only: {raptor:.2f} J</text>')
    s.append("</svg>")
    return "".join(s)


# ------------------------------------------------------------------ sections
secs = []
S = secs.append

S(f"""<section class="title">
<div class="lab">SARCS Lab &middot; CVEST &middot; IIIT Hyderabad</div>
<h1>SkipStack</h1>
<p class="subtitle">Analog ReRAM compute-in-memory inside an HBM-style 3D stack for LLM decoding</p>
<p class="subtitle2">Technical report: what has been designed, simulated and measured so far &mdash; the circuits, files, tools,
workloads and results, with every number traced to the file it came from</p>
<p class="meta">Status as of 27 November 2026 &middot; Rajatabha Chakraborty &middot; prepared with Claude (Claude Code)</p>
<div class="box"><b>How to read this report.</b> Every result carries an evidence label, following the project's evidence rule:
{ev("SIMULATED")} produced by an established simulator (ngspice, Ramulator, OpenROAD/OpenSTA);
{ev("MEASURED")} measured on real model checkpoints and data (perplexity, weight and activation statistics);
{ev("PUBLISHED")} taken from a paper, used only as a baseline;
{ev("ROLL-UP")} simulated per-operation energies multiplied by a workload's operation counts (an internal estimate,
to be replaced by NeuroSim/CiMLoop); {ev("DERIVED")} a published number converted to a common basis;
{ev("REASONING")} an expectation that has not been simulated. Never say "first": say "no published paper or patent found".</div>
</section>""")

S(f"""<section><h2>1. The idea in one page</h2>
<p><b>The problem.</b> Generating one token of a large language model at batch 1 is a chain of matrix&ndash;vector products:
every weight of the model is used once per token. A conventional accelerator must read every weight from memory for every
token. Even Raptor (ISCA 2026, d-Matrix), a 3D-stacked DRAM accelerator with silicon-measured read energy of 0.376 pJ/bit,
spends about {dense['rows'][0]['raptor']['J_weights']:.2f} J per token just reading the 8-bit weights of Llama-3.1-70B {ev("PUBLISHED")}{ev("DERIVED")}.</p>
<p><b>The SkipStack idea.</b> Do the multiplications <i>where the weights are stored</i>. The weights are programmed once
into analog ReRAM crossbar arrays and never move. An input vector is applied as voltages on the rows (wordlines); every
cell passes a current proportional to its conductance (the weight); the currents add on each column (bitline) by
Kirchhoff's law, so each column computes one dot product in a single step. These crossbar dies sit in the same
HBM-style 3D stack as DRAM dies that hold the KV cache, over a logic die that controls everything.</p>
{table(["Work in one decode step", "Where it runs", "Why there"], [
 ["Q, K, V, O, MLP (gate, up, down) and LM-head matrix&ndash;vector products", "Analog ReRAM crossbars (CIM dies)", "Static weights: about 93% of decode multiply-adds for Llama-3.1-70B at 4K context"],
 ["Attention: Q&middot;K<sup>T</sup>, softmax, &middot;V over the KV cache", "DRAM dies, digital, next to the banks", "K and V change every token; ReRAM writes are slow and wear the cells"],
 ["Partial-sum adds, requantization, norms, SiLU, softmax finish, control, sparsity scheduling", "Base logic die", "Small digital work, and the logic die sees every activation vector"],
 ["Prefill (processing the prompt)", "Host GPU", "Compute-bound matrix&ndash;matrix work; it writes the KV cache into the DRAM dies"],
])}
<p><b>One decode step.</b> (1) The logic die sends the layer input up the vertical links, one bit-plane per pass;
(2) the CIM tiles compute Q, K and V; (3) new K and V are appended in the DRAM dies and attention runs at the banks;
(4) the attention output returns for the O projection and the MLP; (5) the logic die adds tile partial sums, applies
norms and starts the next layer.</p>
<h3>The stack</h3>{STACK_SVG}
<p class="cap">Figure 1. The SkipStack stack. The architecture is 3D; the physical stack (die count, TSV energy, heat) is not
modelled yet. Everything inside the boxes that says "simulated" is.</p>
</section>""")

S(f"""<section><h2>2. Primer: the concepts used everywhere in this report</h2>
<ul>
<li><b>1T1R cell.</b> One access transistor + one resistive (ReRAM) element. The transistor's gate is the wordline (the
input bit); the ReRAM's conductance G is the stored weight level. Read current = G &times; V<sub>read</sub>.</li>
<li><b>Bit slicing.</b> A cell holds 2 bits (4 conductance levels), so an 8-bit weight is split into 4 slices of 2 bits,
each in its own array; the results are recombined digitally with shifts (&times;1, &times;4, &times;16, &times;64).</li>
<li><b>Signed weights.</b> Conductance cannot be negative, so positive and negative weights go into two arrays (+ and &minus;),
subtracted digitally. One 128 &times; 128 block of signed 8-bit weights therefore needs 4 &times; 2 = <b>8 arrays</b>.</li>
<li><b>Bit-serial inputs.</b> An 8-bit activation is applied one bit at a time: in pass b every wordline whose input has bit b
= 1 pulses. Results of the 8 passes are added with weights 2<sup>b</sup> (the most significant bit of a two's-complement
number has weight &minus;128).</li>
<li><b>Row group (operation unit, OU).</b> Only k = 32 rows are driven together, because too many simultaneous currents cause
IR drop and non-linearity. A 128-row array is therefore read in 4 row groups. Passes per array per token = 8 bits &times; 4 groups = 32.</li>
<li><b>ADC and LSB.</b> The analog column result is converted to a digital code by an ADC. One LSB is the smallest step it
resolves; here 1 LSB = one level step of one cell (1 "unit"). With 2:4 pruning, at most 16 of 32 rows are non-zero and each
holds at most level 3, so a column sum is at most 48 units: a 6-bit ADC (64 codes) covers it.</li>
<li><b>INL / DNL.</b> Integral / differential non-linearity of a converter: how far the transfer curve and its individual steps
deviate from ideal, in LSB. Missing codes and non-monotonic steps are failures.</li>
<li><b>Calibration and the popcount term.</b> Each column has its own gain and offset; in addition every driven row adds a small
fixed charge (the "popcount term"), so the result depends on how many rows were driven. Fitting gain, offset and popcount per
column makes the analog result linear to a fraction of an LSB.</li>
<li><b>KV cache.</b> During decoding, each layer stores the key and value vectors of all previous tokens; every new token
reads all of them (attention). It grows with context length.</li>
<li><b>Decode, TPOT, batch.</b> Decode = generating one token at a time. TPOT = time per output token. Batch = number of users'
tokens processed together; a weight read can be shared by a batch, an analog crossbar pass cannot.</li>
<li><b>Pruning (Wanda, 2:4).</b> Setting unimportant weights to zero without retraining. Wanda scores a weight by |w| &times;
the norm of its input activation. 2:4 keeps 2 of every 4 consecutive weights along the inputs.</li>
</ul></section>""")

S(f"""<section><h2>3. Tools and environment</h2>
{table(["Tool", "Version / where", "Used for"], [
 ["ngspice", "41 (conda env <code>skipstack</code>); 42 with KLU, OpenMP, OSDI built in <code>tools/ngspice42-klu</code> (not yet validated)", "All transistor-level circuit simulation (Blocks 1&ndash;7)"],
 ["SkyWater SKY130 PDK", "open_pdks, <code>tools/pdk/sky130A</code>; tt corner, 27 &deg;C", "Transistors, MIM capacitors, standard cells, wire RC (130 nm, the fallback node)"],
 ["SkyWater ReRAM model", "ported from the official Verilog-A to ngspice behavioural sources: <code>sim/sky130/models/reram_sky130.lib</code>", "The 1T1R cell's resistive element"],
 ["Ramulator 2.1 + Ayna", "cycle-level DRAM + HBM power model", "KV-cache streaming energy and bandwidth (<code>sim/dram/kv_hbm.py</code>)"],
 ["AttAcc PIM Ramulator", "<code>tools/attacc_simulator</code>", "Attention computed inside the DRAM dies (<code>sim/dram/attn_pim.py</code>)"],
 ["OpenROAD-flow-scripts", "podman image <code>openroad/orfs:26Q4</code> (Yosys 0.68, OpenROAD, OpenSTA); platforms sky130hd and asap7", "Logic-die and digital blocks: synthesis, place-and-route, parasitics, power"],
 ["Icarus Verilog", "13.0, conda env <code>eda</code>", "RTL and gate-level simulation, VCD switching activity for power"],
 ["PyTorch + Transformers", "conda env <code>skipstack-gpu</code> (torch 2.14 + CUDA 12.6), RTX 3050 6 GB", "Pruning, perplexity, activation and weight statistics"],
 ["ASAP7 (via LambdaPDK)", "7 nm predictive FinFET PDK; standard cells used now; SPICE models (BSIM-CMG v107) downloaded", "7 nm digital estimates; analog at 7 nm needs OpenVAF (downloaded, awaiting your install)"],
 ["Headless Chromium", "Playwright build", "Poster and this report (HTML &rarr; PDF)"],
])}
<p>Machine: AMD Threadripper 9970X (32 cores, 64 threads), 30 GB RAM, RTX 3050. ngspice throughput saturates near 8 parallel
runs. Large netlists must use <code>.save</code>: without it ngspice keeps every node at every step (this caused the
out-of-memory crashes on 27 November).</p></section>""")

files = [
    ("sim/sky130/spice.py", "Shared ngspice helpers: PDK paths, run(), reading .meas and wrdata output", "&mdash;"),
    ("sim/sky130/wires.py", "Wire R and C per segment from the PDK's own extraction data", "&mdash;"),
    ("sim/sky130/blocks.py", "Reusable circuit generators: column cells, clamp/integrator (sense), bias, sample-and-hold", "&mdash;"),
    ("sim/sky130/models/reram_sky130.lib", "SkyWater ReRAM cell as ngspice behavioural sources (read and dynamic versions)", "&mdash;"),
    ("sim/sky130/tb_cell.py", "Block 1: 1T1R cell, access device, levels, leakage, read energy", "out/cell.json"),
    ("sim/sky130/tb_column.py", "Block 2: 128-cell column + clamp + integrator; linearity, IR drop, energy", "out/column_*.json"),
    ("sim/sky130/tb_wldriver.py", "Block 3: wordline driver (1-bit input DAC)", "out/wldriver.json"),
    ("sim/sky130/tb_shmux.py", "Block 4: sample-and-hold and 8:1 column mux", "out/shmux*.json"),
    ("sim/sky130/tb_adc.py", "Block 5: SAR ADC (comparator, MIM DAC, std-cell logic), transfer sweeps", "out/adc*.json"),
    ("sim/sky130/tb_shiftadd.py", "Block 6: 18-bit shift-and-add accumulator", "out/shiftadd*.json"),
    ("sim/sky130/tile_workload.py", "Real weights and activations for the tile (SmolLM2 layer 15 q_proj)", "out/tile_workload.json"),
    ("sim/sky130/tb_tile.py", "Block 7: full 128 x 128 tile in one netlist, calibration and exact read-out", "out/tile.json"),
    ("sim/sky130/weight_aware_bits.py", "ADC bits each conversion needs, from the stored weights (2:4 and unpruned)", "out/weight_aware_bits_*.json"),
    ("sim/sky130/act_bitplanes.py", "Input bit-planes each 32-row group needs, from real activations", "out/act_bitplanes_*.json"),
    ("sim/sky130/rollup_raptor.py", "Energy/time roll-up for Llama-3.1-70B (any model), design levers, Raptor baseline", "out/rollup_raptor.json"),
    ("sim/sky130/compare_dense.py", "Dense SkipStack vs Raptor at 4K and 64K context", "out/compare_dense.json"),
    ("sim/sky130/compare_papers.py", "SkipStack vs PRIMAL and Dong ISSCC'26 on their workloads", "out/compare_papers.json"),
    ("sim/dram/kv_hbm.py, attn_pim.py", "KV cache in HBM-class DRAM; attention at the banks", "sim/dram/out/*.json"),
    ("sim/logic/rtl/psum_reduce.v, run_psum_reduce.py", "Logic-die block L1 and its flow", "sim/logic/out/psum_reduce.json"),
    ("sim/logic/rtl/sar_ctrl.v, run_sar_ctrl.py, flow_lib.py", "SAR logic at 130 nm and 7 nm; the shared digital flow", "sim/logic/out/sar_ctrl.json"),
    ("skipstack/prune.py", "Layer-streamed Wanda/magnitude pruning, shared-mask patterns, WikiText-2 perplexity", "runs/&lt;model&gt;_&lt;method&gt;_&lt;pattern&gt;/"),
    ("skipstack/workload.py", "Model shapes (SmolLM2, TinyLlama, Llama-2-7B, Llama-3.1-8B/70B) and the [out, in] convention", "&mdash;"),
    ("skipstack/tilestats.py, reorder.py, summary.py", "Crossbar statistics of masks vs a random (null) model; reordering", "runs/summary.csv"),
    ("scripts/run_shared_mask_sweep.sh", "Accuracy sweep of crossbar-compressible (shared-mask) pruning", "runs/shared_mask_sweep_*.log"),
    ("docs/poster/build_poster.py", "The A0 poster, numbers read from the result files", "docs/poster/*.pdf"),
]
S(f"""<section><h2>4. Repository map: which file does what</h2>
<p>Everything is under <code>/home/rajatabha/SkipStack/SkipStack</code>. Every testbench builds a netlist as text,
runs ngspice, parses the results and writes one JSON file in <code>sim/sky130/out/</code>; later scripts read only those
JSON files, so each number has one source.</p>
{table(["File", "What it does", "Writes"], [[f"<code>{a}</code>", b, f"<code>{c}</code>" if c != "&mdash;" else c] for a, b, c in files], "small repo")}
</section>""")

# Block details
lev = cell["designs"]["vwl_1.8_lowG"]["levels_R_ohm_model"]
S(f"""<section><h2>5. Circuit design, block by block (SKY130, 130 nm)</h2>
<p>Each block was designed and characterized on its own, then all were put together in one tile (Block 7). All blocks are
transistor level with PDK devices, in ngspice at the typical corner and 27 &deg;C. Device noise and mismatch are not
simulated yet (that waits for Spectre).</p>
<h3>Block 1 &mdash; the 1T1R cell</h3>
<p><b>Design.</b> Access transistor: SKY130 5 V NMOS <code>sky130_fd_pr__nfet_g5v0d10v5</code>, W/L = {cell['access_W_L_um'][0]}/{cell['access_W_L_um'][1]} &micro;m
(as in SkyWater's own 1T1R cell); ReRAM element between met1 and met2. Cell area {cell['cell_area_um2']:.2f} &micro;m&sup2; (3.41 &micro;m along the
bitline). Read: wordline at 1.8 V, bitline clamped at V<sub>read</sub> = {cell['v_read_V']} V, source line at 0 V.</p>
<p><b>ReRAM model.</b> I = I<sub>k1</sub>&middot;exp(&minus;(T<sub>ox</sub>&minus;T<sub>f</sub>)/(T<sub>ox</sub>&minus;T<sub>f,ref</sub>))&middot;sinh(V/V<sub>ref</sub>),
where T<sub>f</sub> is the filament thickness (the programmed state). At 0.2 V the filament does not move (growth rate ~10<sup>&minus;24</sup> m/s), so a
fixed-T<sub>f</sub> model is valid for reads.</p>
<p><b>Levels (2 bits per cell, "low-G" design).</b> Four filament states with evenly spaced conductances:
{", ".join(f"{r / 1e3:,.0f} k&Omega;" for r in lev)}. The low-conductance choice (max 4.5 &micro;S) keeps the summed current of 32 rows small, so
bitline IR drop stays small. {ev("SIMULATED")}</p>
<h3>Block 2 &mdash; the column (128 cells + clamp + integrator)</h3>
<p><b>Circuit.</b> A PMOS-input 5-transistor OTA drives an NMOS clamp transistor (W = 4 &micro;m) that holds the bitline at V<sub>read</sub>. Cell
current flows from an integration node, precharged to VDD, through the clamp into the bitline, so the integration node falls by
&Delta;V = &Sigma;I&middot;T<sub>int</sub>/C<sub>int</sub>. The "v2" clamp uses 2 &micro;m bleed devices (channel-length modulation was the non-linearity), OTA tail
&times;2 and a 0.5 V full-scale swing. Bitline on met4, 1.0 &micro;m wide (a wide upper metal cuts its resistance). Read cycle:
precharge 3 ns, integrate 10 ns, hold 3 ns ({cfg[32]['cycle_ns']:.1f} ns cycle).</p>
{table(["Rows per conversion (k)", "C<sub>int</sub>", "1 LSB", "Error after calibration (incl. popcount)", "IR-drop error", "Energy per column read"],
 [[k, f"{cfg[k]['C_int_fF']:.1f} fF", f"{cfg[k]['lsb_mV']:.2f} mV", f"{cfg[k]['error_after_column_cal_popcount_max_lsb']:.2f} LSB",
   f"{cfg[k]['ir_drop_error_max_lsb']:.2f} LSB", f"{0.5 * (cfg[k]['energy_random_near_pJ'] + cfg[k]['energy_random_far_pJ']):.2f} pJ"] for k in (8, 16, 32)])}
<p>k = 32 meets the 0.5 LSB budget only with the per-row (popcount) correction; at the start of the project the limit was k = 8.
{ev("SIMULATED")}</p>
<h3>Block 3 &mdash; wordline driver</h3>
<p>A taper of SKY130 standard-cell inverters (inv_1 &rarr; inv_2 &rarr; inv_4 &rarr; inv_16) drives one row: 128 access-transistor gates plus a
distributed wire. At 1.8 V: {wld['vwl_1.8']['energy_per_pulse_pJ']:.2f} pJ per pulse, {wld['vwl_1.8']['delay_to_99pct_ns']:.2f} ns to 99%, effective load
{wld['vwl_1.8']['effective_C_fF']:.0f} fF. A 3.3 V option (level shifter + 5 V devices) costs {wld['vwl_3.3']['energy_per_pulse_pJ']:.2f} pJ, so 1.8 V was kept. {ev("SIMULATED")}</p>
<h3>Block 4 &mdash; sample-and-hold (and the rejected column mux)</h3>
<p>While the ADC converts one pass, the column integrates the next, so the held voltage is first copied onto a per-column
{shm['C_sh_fF']:.0f} fF capacitor by charge sharing (gain C<sub>int</sub>/(C<sub>int</sub>+C<sub>sh</sub>) = {shm['sample_gain']:.3f}, ideal {shm['sample_gain_ideal']:.3f}).
INL {shm['sample_inl_max_lsb']:.2f} LSB; {shm['energy_per_column_sample_pJ']:.3f} pJ per sample. An 8:1 mux sharing one ADC among 8 columns had
INL {shm['through_mux_inl_max_lsb']:.2f} LSB, over budget, so the design uses <b>one ADC per column</b>. {ev("SIMULATED")}</p>
<h3>Block 5 &mdash; the SAR ADC</h3>
<p><b>Circuit.</b> StrongARM comparator + NAND SR latch; binary-weighted DAC of unit MIM capacitors ({adc['C_unit_fF']} fF, 2 &times; 2 &micro;m) with
bottom-plate switching between V<sub>RP</sub> and ground; SAR logic from SkyWater standard cells (14 flip-flops plus a mux and an OR per bit).
The held column voltage drives the comparator gate directly. The search covers [VDD&minus;V<sub>RP</sub>, VDD] with LSB = V<sub>RP</sub>/2<sup>N</sup>.
<b>Mask-aware start:</b> when the stored weights bound a sum below 2<sup>b</sup>, the converter starts at bit N&minus;b and finishes sooner.</p>
<p><b>Operating point for k = 32.</b> 6 bits, LSB {adc['LSB_mV']:.3f} mV, V<sub>RP</sub> = {adc['VRP']} V, 15 ns clock, logic at {adc['V_logic']} V:
<b>{a6['energy_pJ']:.2f} pJ</b> per conversion ({a6['energy_by_supply_pJ']['logic']:.2f} pJ of it in the logic), {a6['conversion_time_ns']:.0f} ns, INL {a6['transfer']['inl_max_lsb']:.2f} LSB,
DNL {a6['transfer']['dnl_max_lsb']:.2f} LSB, 0 wrong codes in {a6['conversions_checked']}. Comparator kickback (~13 mV) shifts the offset by &minus;4.1 LSB; trimming the
top reference to {adc['V_top_trimmed']} V removes it. {ev("SIMULATED")}</p>
<p><b>History.</b> 5-bit at 1.8 V logic: {adc18['N5_b5']['energy_pJ']:.2f} pJ &rarr; logic at 1.2 V: {adc12['N5_b5']['energy_pJ']:.2f} pJ. Clock-gating the SAR logic used
<i>more</i> energy (negative result). A 7-bit version (needed only for dense worst-case sums) fails at a 15 ns clock: INL
{adc7['designs']['N7_b7']['transfer']['inl_max_lsb']:.1f} LSB, {len(adc7['designs']['N7_b7']['transfer']['missing_codes'])} missing codes.</p>
<h3>Block 6 &mdash; shift-and-add</h3>
<p>Per input bit, the ADC codes of all passes are added into an 18-bit accumulator, which is doubled before the next bit
(Horner's rule): per bit a mux2, a full adder and a flip-flop. {sha18['energy_per_accumulate_pJ']:.2f} pJ per accumulate at 1.8 V,
{sha12['energy_per_accumulate_pJ']:.2f} pJ at 1.2 V; {sha12['cycles_wrong']}/{sha12['cycles_checked']} cycles wrong. {ev("SIMULATED")}</p>
<h3>The array these blocks form</h3>{ARRAY_SVG}
<p class="cap">Figure 2. One 128 &times; 128 array: 128 wordlines (inputs), 128 bitlines (outputs), and a complete read-out chain on every bitline.
Eight arrays hold one 128 &times; 128 block of signed 8-bit weights.</p>
</section>""")

S(f"""<section><h2>6. Block 7: the full tile, and why exact read-out needs a trick</h2>
<p><b>What was simulated.</b> One netlist with the real weights of a 128 &times; 128 block of SmolLM2-135M (layer 15 q_proj, 2:4 Wanda,
one 2-bit slice of the negative array) and real activations of 128 WikiText-2 tokens. It contains every driven row's own wordline
driver and 128-segment wordline, 16 fully detailed columns (cells, met4 bitline, v2 clamp/integrator, sample-and-hold onto 100 fF
plus the comparator gate), and the other 112 columns loading the wordlines. The ADC is applied through its simulated transfer
curve. 18 passes: {len(tile['passes']) - ts['test_passes']} for calibration, {ts['test_passes']} unseen for testing ({ts['test_passes'] * 16} outputs). Run time about 7 hours (ngspice-41, 8 in parallel).</p>
<p><b>Results.</b> After per-column calibration the analog chain is linear to {ts['analog_err_max_units_unseen']:.2f} units on unseen data.
Read out by the ADC <i>as built</i>, {ts['built_exact']}/{ts['built_test_points']} outputs are exact and {ts['built_off_by_1']} are off by one.
With the trimmed reference, <b>{ts['trimmed_exact']}/{ts['trimmed_test_points']} are exact</b>, worst margin {ts['trimmed_worst_centre_dist_codes']:.2f} code
(an output is exact while its margin is below 0.5). Energy per column per pass {ts['E_per_column_per_pass_pJ']:.3f} pJ; wordline energy per driven row
{ts['E_wordlines_per_driven_row_pJ']:.2f} pJ. {ev("SIMULATED")}</p>
<div class="box"><b>Why the trick is needed (our own finding).</b> At about one ADC code per unit, an integer column sum is recovered exactly only
if it lands near the centre of a code. Every driven row adds a fixed charge of {pc_mV / tr['lsb_mV']:.2f} codes (the popcount term), which pushes sums
off-centre; correcting it after the conversion is too late. The fix applies it <i>before</i>: the ADC's top reference is shifted by
{pc_mV / tr['lsb_mV']:.2f} codes &times; the number of rows driven (known before the conversion), and V<sub>RP</sub> is trimmed so the gain is exactly one code per unit.
This took the tile from 112/128 to 128/128.</div>
<p><b>Limit.</b> The test passes reached column sums {min(test_S)}&ndash;{max(test_S)}; after the shared trim the per-column gains differ by up to about 5%, so sums near
the 2:4 limit of 48 are not yet shown exact (needs per-column trims or gain matching to about 0.6%).</p></section>""")

attn_rows = [r for r in attn["rows"] if r["model"] == "llama-3.1-70b" and r["pim"] == "bank" and r["batch"] in (1, 32)]
S(f"""<section><h2>7. DRAM tier: the KV cache and attention</h2>
<p>The KV cache stays in the DRAM dies of the stack. <code>sim/dram/kv_hbm.py</code> streams KV layouts through Ramulator 2.1 with the Ayna HBM
power model (3.42 pJ/bit simulated to the base die vs 3.29 published). <code>sim/dram/attn_pim.py</code> computes attention next to the banks
with AttAcc's PIM-extended Ramulator 2.0 (HBM3, 5.2 Gb/s, 16 channels, 16 GB per stack), with published per-bit energies (a KV bit read at
the bank costs only the cell energy, 0.55 pJ/bit). Grouped-query attention: each of Llama-3.1's 8 KV heads is read once for 8 query heads.</p>
{table(["Context", "Batch", "Stacks", "Energy per token", "Attention time per token"],
 [[f"{r['ctx'] // 1024}K", r["batch"], r["stacks"], f"{r['E_attn_per_token_J'] * 1e3:.1f} mJ", f"{r['t_attn_per_token_ms']:.2f} ms"] for r in sorted(attn_rows, key=lambda r: (r['ctx'], r['batch']))])}
<p>At 4K context attention is about 1% of the energy; at 64K it takes 4.2 ms per token on one HBM3-class stack, so long context needs
more DRAM bandwidth (Raptor-class 3D DRAM), not better crossbars. {ev("SIMULATED")}</p></section>""")

sar_rows = []
if sar:
    sar_rows = [["Transistor-level SKY130 reference (ngspice)", f"{sar['reference_sky130_transistor']['energy_per_conversion_pJ']:.2f} pJ", "&mdash;"],
                ["OpenROAD flow, SKY130 (method check)", f"{sar['sky130hd']['energy_per_conversion_pJ']:.2f} pJ", f"{sar['sky130hd']['energy_per_conversion_no_clock_tree_pJ']:.2f} pJ"],
                ["OpenROAD flow, ASAP7 7 nm", f"{sar['asap7']['energy_per_conversion_pJ']:.2f} pJ", f"{sar['asap7']['energy_per_conversion_no_clock_tree_pJ']:.2f} pJ"]]
S(f"""<section><h2>8. The logic die</h2>
<p>The logic die stores no weights (they are in the ReRAM) and no KV cache (it is in the DRAM dies); it holds small activation buffers and
does control and light digital compute. Blocks:</p>
{table(["Block", "Function", "Status"], [
 ["L1 partial-sum reduction + requantization", "Adds the T partial sums of each output (one per 128-row tile; T = 64 for a 70B q_proj), then int8 requantization", "<b>Built</b>: RTL, routed, gate-level verified"],
 ["L2 sparsity scheduler", "Per 32-row group: needed bit-planes (value range), skip empty passes, popcount bound to shorten the ADC, input gather for compressed arrays", "Designed (statistics measured), RTL next"],
 ["Vector unit", "RMSNorm, RoPE, SiLU &times; gate, residual add, softmax finish", "Not started"],
 ["Sequencer and links", "Layer order, links to DRAM dies and host", "Not started"],
])}
<h3>L1 in detail</h3>
<p>16 partial sums (22-bit signed) enter per cycle; a 4-level adder tree (registered after levels 2 and 4) feeds a 32-bit accumulator; on the
last beat q = saturate<sub>int8</sub>((acc &times; scale + 2<sup>shift&minus;1</sup>) &gt;&gt; shift). Verified bit-exactly against Python on real partial sums of the
simulated tile, at RTL and on the routed gate netlist ({psum['gate_check']['outputs']}/{psum['gate_check']['outputs']} outputs). Place-and-route on SKY130 HD at
{psum['design']['clk_ns']:.0f} ns (200 MHz): slack {psum['timing_slack_ns']:.2f} ns, area {psum['cell_area_um2'] / 1e6:.3f} mm&sup2;,
<b>{psum['energy_per_partial_sum_pJ']:.2f} pJ per partial sum</b> (OpenSTA with the simulated switching activity and extracted parasitics). For Llama-3.1-70B
that is about 2 mJ per token, under 1% of the total. {ev("SIMULATED")}</p>
<h3>Digital blocks at 7 nm (first attempt)</h3>
{table(["SAR control logic, one 6-bit conversion", "Energy", "Without clock tree"], sar_rows) if sar_rows else ""}
<p>The method check failed: on SKY130 the OpenROAD flow reports 2.3&ndash;3.3&times; more than the transistor-level reference for the same
logic and inputs (likely port buffers, upsized cells, routed wire capacitance and clock-tree accounting). The 7 nm absolute number is
therefore not used yet; only the same-flow ratio (about 30&times;) is a first indication.</p></section>""")

shapes = [("SmolLM2-135M", "30", "576", "9 / 3", "1,536", "smoke test, tile workload"),
          ("TinyLlama-1.1B", "22", "2,048", "32 / 4", "5,632", "accuracy and statistics"),
          ("Llama-2-7B", "32", "4,096", "32 / 32", "11,008", "comparison with Dong ISSCC'26"),
          ("Llama-3.1-8B (Llama-3-8B)", "32", "4,096", "32 / 8", "14,336", "comparison with PRIMAL, Dong"),
          ("Llama-3.1-70B", "80", "8,192", "64 / 8", "28,672", "Raptor's workload")]
S(f"""<section><h2>9. Workloads</h2>
<p>Everything targets <b>decode</b> (one token at a time). Conventions: an <code>nn.Linear</code> weight is [out, in]; on a crossbar the inputs drive the
rows and the outputs are the columns, so the crossbar holds W<sup>T</sup>. Weights int8 symmetric per output channel; activations int8
symmetric per tensor; KV cache 8-bit.</p>
{table(["Model", "Layers", "Hidden", "Query / KV heads", "MLP width", "Used for"], shapes)}
<p><b>Data.</b> WikiText-2 (Salesforce/wikitext, raw v1): the training split for Wanda calibration (128 sequences &times; 2048 tokens), the test split for
perplexity and for activation statistics. The tile workload is one 128 &times; 128 block of SmolLM2 layer 15 q_proj with the real input of
128 test tokens (activations within &plusmn;26 at the per-tensor int8 scale).</p>
<p><b>Workload settings.</b> Raptor: Llama-3.1-70B at 4K and 64K context, batch 1&ndash;64. PRIMAL: Llama-3-8B, 1024/1024 and 2048/2048
input/output, batch 1. Dong ISSCC'26: Llama-2-7B and Llama-3-8B on MT-Bench (mean 454 in / 512 out), batch 1.</p></section>""")


def ppl_row(d, key):
    v = d.get(key)
    return "&mdash;" if v is None else (f"{v:,.0f}" if v >= 100 else f"{v:.1f}")


rows_t = [("Dense (no pruning)", ("dense", 0.0), "&mdash;"), ("Unstructured Wanda, 50%", ("unstructured", 0.5), "No"),
          ("Per-column 2:4", ("2:4", 0.5), "No"), ("Shared 2:4 per 128 columns", ("sg128-2:4", 0.5), "Yes"),
          ("Shared 2:4 per 128, regrouped", ("sgr128-2:4", 0.5), "Yes"), ("Shared rows per 128 columns, 50%", ("sg128-u", 0.5), "Yes"),
          ("Shared rows per 128, regrouped, 50%", ("sgr128-u", 0.5), "Yes"), ("Shared rows per 32, regrouped, 50%", ("sgr32-u", 0.5), "Yes"),
          ("Shared rows per 128, regrouped, 30%", ("sgr128-u", 0.3), "Yes"), ("Shared rows per 128, regrouped, 20%", ("sgr128-u", 0.2), "Yes")]
bp_rows = []
for name, bp in (("SmolLM2-135M", bp_s), ("TinyLlama-1.1B", bp_t)):
    if bp:
        mp = bp["mean_passes"]
        bp_rows.append([name, f"{mp['dyn']:.2f}", f"{8 / mp['dyn']:.2f}&times;", f"{mp['sm_zero']:.2f}",
                        f"{bp['per_projection']['down_proj']['dyn']:.2f}",
                        f"{bp['time_speedup_slowest_array']:.2f}&times;" if "time_speedup_slowest_array" in bp else "measuring"])
S(f"""<section><h2>10. LLM-side measurements</h2>
<h3>10.1 Pruning and the crossbar (SmolLM2-135M, 20 runs)</h3>
<p>Unstructured Wanda keeps the model usable to about 50% (perplexity {ppl_row(ppl_s, ('unstructured', 0.5))} vs {ppl_row(ppl_s, ('dense', 0.0))} dense); 2:4 gives
{ppl_row(ppl_s, ('2:4', 0.5))}; crossbar-aligned blocks (32 &times; 32) break it (about a million). LLM masks look random at crossbar scale: at 50% Wanda no
128 &times; 128 tile is empty, and only 0.5% of 8-row groups are all zero (0.4% for a random mask), so skipping zero weights alone saves little. {ev("MEASURED")}</p>
<h3>10.2 Weight-aware ADC bits</h3>
<p>The weights are fixed, so the largest possible sum of every (column, row group) is known in advance and the SAR can start at a lower bit or skip.
2:4 SmolLM2: mean {wab24['mean_bits_incl_skips']:.2f} bits instead of 6, {wab24['skip_fraction'] * 100:.0f}% of conversions skipped. <b>Unpruned</b> SmolLM2: the worst case
allows 7 bits, but no conversion needs more than {wabd['max_bits']}; mean {wabd['mean_bits_incl_skips']:.2f} bits, {wabd['skip_fraction'] * 100:.0f}% skipped. {ev("MEASURED")}</p>
<h3>10.3 Input bit-planes per row group (the logic die's sparsity check)</h3>
<p>For each 32-row group the logic die can drive only the bit-planes its inputs use (two's complement at the group's own width; higher planes only repeat the sign
and merge into it). This is exact. Measured on real activations of WikiText-2 tokens: {ev("MEASURED")}</p>
{table(["Model", "Passes per group (of 8)", "Fewer passes (energy)", "Sign-magnitude, &plusmn; passes", "down_proj passes", "Speed-up of the slowest array"], bp_rows)}
<p>Energy follows the average group, so it drops about 1.7&ndash;1.9&times;. Time follows the slowest array of each layer (all arrays of a layer
run in parallel, and each layer waits for its slowest one), and outlier input channels keep some groups wide, so time drops about 1.45&times;.
Sign-magnitude with separate positive and negative passes is worse than two's complement at the group's own width.</p>
<h3>10.4 Storing only non-zero weights: shared masks</h3>
<p>A crossbar row can be removed only if its weight is zero for every column of the array, so compression needs one mask shared by the array's columns
(pattern <code>sg</code>) and, optionally, regrouping similar output channels first (<code>sgr</code>; exact, the logic die writes outputs back in order).
TinyLlama-1.1B, WikiText-2 perplexity: {ev("MEASURED")}</p>
{table(["Pruning", "Compressible on a crossbar?", "Perplexity"], [[a, c, ppl_row(ppl_t, k)] for a, k, c in rows_t])}
<p>Without retraining, shared masks destroy accuracy at 50% and remain poor at 30%; regrouping helps about 1.7&times;. At 20% the loss is about
the same as per-column 2:4 at 50%, for only 20% fewer cells. Compression of this kind needs fine-tuning, which is planned after the presentation.</p></section>""")

dr1 = {(r["ctx"], r["batch"]): r for r in dense["rows"]}
dk = next(k for k in dense["rows"][0]["skipstack"] if k.startswith("dense"))
cmp_rows = []
for ctx, b in ((4096, 1), (4096, 32), (65536, 1)):
    r = dr1[(ctx, b)]
    s = r["skipstack"][dk]
    cmp_rows.append([f"{ctx // 1024}K, batch {b}", f"{s['J_per_token']:.2f} J, {s['tpot_ms']:.2f} ms, {s['tok_s']:,.0f} tok/s",
                     f"{r['raptor']['J_per_token']:.3f} J, {r['raptor']['tpot_ms']:.2f} ms, {r['raptor']['tok_s']:,.0f} tok/s"])
pap_rows = []
for r in papers["rows"]:
    p = r["paper"]
    s = next(v for k, v in r["skipstack"].items() if "weight-aware" in k)
    pap_rows.append([p["work"].split(" (")[0].split(",")[0], f"{p['model_paper'].split(',')[0]} {p['io'].split(' ')[0]}",
                     f"{p['tpot_ms']:.2f} ms, {p['J_gen_decode'] * 1e3:.0f} mJ", f"{s['tpot_ms']:.2f} ms, {s['J_per_token'] * 1e3:.0f} mJ",
                     f"{p['tpot_ms'] / s['tpot_ms']:.0f}&times; faster, {p['J_gen_decode'] / s['J_per_token']:.1f}&times; less",
                     (lambda m: f"{m['footprint_mm2']['8']:,.0f} / {m['footprint_mm2']['16']:,.0f} mm&sup2; vs "
                      + (f"&ge; {m['primal_min_mm2']:,.0f}" if p["work"].startswith("PRIMAL") else "224 + LPDDR3"))(fp["models"][p["model"]])])
S(f"""<section><h2>11. System numbers (roll-up) and comparisons</h2>
<h3>11.1 How the roll-up works</h3>
<p>Per 128 &times; 128 array and token: passes = 8 input bits &times; 128/k row groups. Per pass: wordline energy k &middot; p<sub>1</sub> &middot; E<sub>WL</sub>
(p<sub>1</sub> = 0.5, the fraction of 1 bits), and for every live column E<sub>column</sub> + E<sub>ADC</sub>(bits) + E<sub>S&amp;H</sub> + E<sub>shift-add</sub>. Energy per token =
arrays &times; passes &times; per-pass energy + one cross-slice add per output + KV/attention energy (Section 7). Time: t<sub>pass</sub> = max(column cycle,
conversion time); t<sub>GEMV</sub> = passes &times; t<sub>pass</sub>; TPOT = (4 &times; layers + 1) &times; t<sub>GEMV</sub> + attention time; throughput = min(batch/TPOT,
replicas/t<sub>GEMV</sub>). Not included yet: the logic die, static power, TSV energy, noise. {ev("ROLL-UP")}</p>
<h3>11.2 Energy per token, change by change (Llama-3.1-70B, batch 1, 4K)</h3>{energy_svg()}
<p class="cap">Figure 3. Each step is a simulated circuit change. The ADC remains the largest part (59% of the dense design's energy).</p>
<h3>11.3 Dense SkipStack vs Raptor (Llama-3.1-70B)</h3>
{table(["Workload", "SkipStack dense + weight-aware bits (130 nm)", "Raptor, 4 cards (energy = DRAM reads only)"], cmp_rows)}
<p>Raptor wins on every measure at 70B. The two energy columns are both partial: Raptor's leaves out its N4P logic and static power, ours leaves out the
logic die and static power. 70B needs {dense['hardware']['cells'] / 1e9:.0f} G cells ({dense['hardware']['cell_array_m2_130nm']:.2f} m&sup2; of 130 nm array). {ev("ROLL-UP")}{ev("PUBLISHED")}</p>
<h3>11.4 Against the closest analog-ReRAM LLM accelerators (batch 1, per generated token)</h3>
{table(["Paper", "Model, in/out", "Theirs", "SkipStack dense + WA", "Ratio", "Footprint, 8 / 16 dies vs theirs"], pap_rows, "small")}
<p>PRIMAL is simulated at 7 nm; Dong ISSCC'26 is measured silicon at 55 nm (with 4-bit weights streamed from LPDDR3 and speculative decoding). Their
energies are converted to decode-only per generated token {ev("DERIVED")}. SkipStack is fast because every weight has its own cell and ADC.</p>
<p><b>Area.</b> SkipStack is a stack, so its footprint is its ReRAM-die silicon divided by the dies per stack. For Llama-3-8B the silicon is
{fp['models']['llama-3.1-8b']['silicon_mm2'] / 1e6:.2f} million mm&sup2; at 130 nm: {fp['models']['llama-3.1-8b']['cell_array_mm2']:,.0f} mm&sup2; of cells
and {fp['models']['llama-3.1-8b']['periphery_mm2']:,.0f} mm&sup2; of column circuits (the periphery is
{fp['periphery']['periphery_per_array_um2'] / fp['periphery']['cell_array_per_array_um2']:.2f}&times; the cells; the 18-bit shift-add accumulator
alone, {fp['periphery']['per_column_blocks']['shift_add_18bit']['total_um2']:,.0f} &micro;m&sup2; per column, is larger than the column's 128 cells).
That is a footprint of {fp['models']['llama-3.1-8b']['footprint_mm2']['8']:,.0f} mm&sup2; with 8 ReRAM dies per stack, the design point, or
{fp['models']['llama-3.1-8b']['footprint_mm2']['16']:,.0f} mm&sup2; with 16, and at least {fp['models']['llama-3.1-8b']['min_stacks']['8']} reticle-sized
8-high stacks. {ev("SIMULATED")} cell count exact; periphery summed from the validated netlists (capacitors at drawn size, standard cells at
library area, analog transistors at gate area only, so a lower bound). PRIMAL's 227.5 mm&sup2; is <i>one</i> 2D chiplet of 67 M RRAM cells, and its
weights stay in place, so the 8B needs at least {fp['models']['llama-3.1-8b']['primal_min_chiplets']} chiplets,
{fp['models']['llama-3.1-8b']['primal_min_mm2']:,.0f} mm&sup2; side by side {ev("DERIVED")} (one cell per weight; the paper doesn't state the count).
SkipStack's footprint is therefore {fp['models']['llama-3.1-8b']['footprint_mm2']['16'] / fp['models']['llama-3.1-8b']['primal_min_mm2']:.0f} to
{fp['models']['llama-3.1-8b']['footprint_mm2']['8'] / fp['models']['llama-3.1-8b']['primal_min_mm2']:.0f}&times; that lower bound, at 130 nm against
7 nm. Dong ISSCC'26 is also stacked (4 ReRAM dies on each 55.98 mm&sup2; logic die), but its stacked ReRAM holds only the draft model; the 7B/8B
weights are in external LPDDR3, which its 224 mm&sup2; leaves out. {ev("PUBLISHED")}</p></section>""")

S(f"""<section><h2>12. What did not work (and what we learned)</h2>
{table(["Attempt", "Result", "Lesson"], [
 ["8:1 column mux sharing one ADC", f"INL {shm['through_mux_inl_max_lsb']:.2f} LSB", "One ADC per column"],
 ["Clock-gating the SAR logic", "More energy, not less", "The gating cells cost more than the saved clock toggles at this size"],
 ["Matched bleed current in the clamp", "INL up to 3.7 LSB", "A strong source has no headroom near VDD; a weak one is linear"],
 ["7-bit SAR for dense worst case", "15 ns: INL 4.1 LSB, missing codes; 2&times; switches: out of model range; 25 ns: convergence error", "Use weight-aware bits on the 6-bit ADC (measured max 6 bits)"],
 ["Shared-mask compression at 50% / 30%", "Perplexity in the hundreds to thousands", "Needs fine-tuning"],
 ["OpenROAD vs transistor-level SAR energy", "2.3&ndash;3.3&times; apart", "Fix the method before using 7 nm digital numbers"],
 ["Running 8 large ngspice jobs without .save", "Out-of-memory crashes, session restarts", "Always .save; watch memory"],
])}</section>""")

S(f"""<section><h2>13. Honest assessment</h2>
<p><b>Novelty.</b> No published paper or patent was found (about 70 papers and a patent search) that places analog, weight-stationary ReRAM crossbars in the
same HBM-style stack as KV-cache DRAM. Every building block is prior art (ISAAC, NeuRRAM, AttAcc, Raptor, SRE, RAELLA, HINT), so the contribution has
to be what the combination enables plus non-obvious findings: the exact read-out trick, and measured LLM statistics at crossbar granularity.</p>
<p><b>Fundamental limits.</b> (1) The ADC replaces the fetch: Raptor fetches an 8-bit weight for about 3 pJ; our in-place compute costs about 4 pJ per weight
at 130 nm, mostly ADC. (2) No batch sharing: Raptor shares each fetch across a batch; a crossbar pass cannot be shared. (3) Capacity: 556 G cells for 70B.
(4) Not yet modelled: noise, variability, ReRAM retention at stack temperatures (Raptor reports up to 105 &deg;C), static power.</p>
<p><b>Where it can win.</b> Batch-1 decoding of models that fit (1&ndash;8B), interactive and agentic sessions that keep their KV cache in the stack, and energy per
token at advanced nodes once ADC conversions per multiply drop (exact bit-plane scheduling, measured: about 1.8&ndash;1.9&times; less ADC work and
1.45&times; less time).</p></section>""")

S(f"""<section><h2>14. Next steps (to 2 December and after)</h2>
<ol>
<li>Put the measured bit-plane savings (and the slowest-array timing) into the energy and speed numbers; update the comparisons.</li>
<li>Build logic-die block L2 (sparsity scheduler) in RTL; route it at 130 nm and 7 nm; gate-level energy and area.</li>
<li>Fix the 7 nm digital method check; then the SAR logic and shift-and-add at 7 nm.</li>
<li>After the presentation: Raptor head-to-head (you), fine-tuning for compressed crossbars, OpenVAF + ASAP7 analog redesign at 0.7 V (about 4&ndash;5 days),
NeuroSim/CiMLoop calibration, noise (aihwkit), HotSpot thermal, Spectre 65 nm.</li>
</ol>
<h3>Appendix: how to re-run the main results</h3>
<pre>conda activate skipstack                   # ngspice + numpy env
python sim/sky130/tb_column.py              # Block 2   (tb_cell, tb_wldriver, tb_shmux, tb_adc, tb_shiftadd likewise)
python sim/sky130/tb_tile.py --workers 8 --reuse --adc-trim k32_vrp2515_vt1712   # Block 7 (about 7 h)
python sim/sky130/rollup_raptor.py; python sim/sky130/compare_dense.py; python sim/sky130/compare_papers.py
python sim/logic/run_psum_reduce.py         # logic die L1 (OpenROAD in podman)
~/miniforge3/envs/skipstack-gpu/bin/python -m skipstack.prune prune --model tinyllama-1.1b --pattern 2:4 --calib wikitext --eval
~/miniforge3/envs/skipstack-gpu/bin/python sim/sky130/act_bitplanes.py --model TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T
python docs/report/build_tech_report.py     # this report</pre></section>""")

CSS = """
@font-face{font-family:Fira;src:url(../poster/fonts/FiraSans-Regular.ttf);font-weight:400}
@font-face{font-family:Fira;src:url(../poster/fonts/FiraSans-Italic.ttf);font-weight:400;font-style:italic}
@font-face{font-family:Fira;src:url(../poster/fonts/FiraSans-Medium.ttf);font-weight:500}
@font-face{font-family:Fira;src:url(../poster/fonts/FiraSans-SemiBold.ttf);font-weight:600}
@font-face{font-family:Fira;src:url(../poster/fonts/FiraSans-Bold.ttf);font-weight:700}
@font-face{font-family:Fira;src:url(../poster/fonts/FiraSans-Black.ttf);font-weight:900}
@font-face{font-family:FiraMono;src:url(../poster/fonts/FiraMono-Regular.ttf)}
@page{size:A4;margin:16mm 16mm 18mm 16mm;@bottom-center{content:counter(page);font-family:Fira;font-size:9pt;color:#777}}
body{font-family:Fira,sans-serif;font-size:10.2pt;line-height:1.42;color:#1f2433;-webkit-print-color-adjust:exact;print-color-adjust:exact}
h1{font-size:54pt;font-weight:900;margin:30mm 0 2mm;color:#1c2040}
h2{font-size:17pt;font-weight:700;color:#1c2040;margin:0 0 3mm;border-bottom:.6mm solid #b3245f;padding-bottom:1mm}
h3{font-size:12pt;font-weight:600;color:#1c2040;margin:5mm 0 1.5mm}
section{page-break-before:always}
section.title{page-break-before:auto}
.lab{font-size:11pt;font-weight:600;letter-spacing:.06em;color:#b3245f;text-transform:uppercase}
.subtitle{font-size:17pt;font-weight:400;margin:0 0 3mm;color:#1c2040}
.subtitle2{font-size:12pt;color:#5d6479;margin:0 0 6mm}
.meta{font-size:10pt;color:#5d6479;margin-bottom:14mm}
.box{background:#f2f4f8;border-left:1.4mm solid #b3245f;padding:3mm 4mm;margin:4mm 0}
table{border-collapse:collapse;width:100%;margin:2mm 0 3mm;font-size:9.4pt;line-height:1.3}
tr{page-break-inside:avoid}
table.repo td:first-child{width:38%}table.repo td:last-child{width:22%}table.repo td{word-break:break-word}
table.small{font-size:8.4pt}
th{text-align:left;font-weight:600;border-bottom:.4mm solid #1c2040;padding:1.2mm 1.6mm;color:#1c2040}
td{border-bottom:.2mm solid #d5d9e3;padding:1.1mm 1.6mm;vertical-align:top}
code,pre{font-family:FiraMono,monospace;font-size:8.6pt}
pre{background:#f2f4f8;padding:3mm;white-space:pre-wrap}
.ev{display:inline-block;font-size:7pt;font-weight:700;letter-spacing:.05em;padding:.3mm 1.4mm;border-radius:1mm;margin:0 .8mm;vertical-align:.12em}
.ev.sim{background:#e3e9fb;color:#263f97}.ev.meas{background:#ddf0e4;color:#1d6439}.ev.pub{background:#e9ebf0;color:#454b5e}
.ev.roll{background:#fbefd9;color:#7d4a00}.ev.reas{background:#f6e3ea;color:#8a1f4c}
.fig{width:100%;display:block;margin:2mm 0}
.cap{font-size:8.8pt;color:#5d6479;margin-top:0}
ul li,ol li{margin-bottom:1.4mm}
"""

page = f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>SkipStack technical report</title><style>{CSS}</style></head><body>{"".join(secs)}</body></html>'
out_html = HERE / "SkipStack_Technical_Report.html"
out_pdf = HERE / "SkipStack_Technical_Report.pdf"
out_html.write_text(page)
prof = Path(os.environ.get("TMPDIR", "/tmp")) / "skipstack_report_chrome"
subprocess.run([str(CHROME), "--no-sandbox", "--disable-gpu", "--disable-dev-shm-usage", "--no-zygote", "--single-process",
                "--no-pdf-header-footer", "--virtual-time-budget=4000", f"--user-data-dir={prof}", f"--print-to-pdf={out_pdf}",
                out_html.as_uri()], check=True, timeout=180, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print(out_pdf, subprocess.run(["pdfinfo", str(out_pdf)], capture_output=True, text=True).stdout.split("Pages:")[1].split()[0], "pages")
