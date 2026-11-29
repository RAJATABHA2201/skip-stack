// SkipStack idea + progress deck (10 slides, clean academic style) -> docs/SkipStack_Idea_and_Progress.pptx
// Every measured number comes from docs/report/slides_data.json (written by build_slides_data.py from runs/).
//   .venv/bin/python docs/report/build_slides_data.py
//   NODE_PATH=<dir with pptxgenjs> node docs/report/build_idea_slides.js <pptx skill dir> [output.pptx]
// Style rules: white slides, one accent colour, no cards/badges/footers; detail lives in the speaker notes.
const path = require("path");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(path.join(process.argv[2], "scripts/apply_theme.js"));

const ROOT = path.resolve(__dirname, "../..");
const D = require(path.join(__dirname, "slides_data.json"));
const OUT = process.argv[3] ? path.resolve(process.argv[3]) : path.join(ROOT, "docs/SkipStack_Idea_and_Progress.pptx");
const R = D.runs, W = D.workload;

// ------------------------------------------------------------------ theme
const THEME = {
  name: "SkipStack Clean",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1F2328", lt1: "FFFFFF", dk2: "1F2328", lt2: "F3F4F5",
    accent1: "B4532A",  // the one accent: analog dies, real masks, key numbers
    accent2: "8C939A",  // neutral grey: random masks, secondary series
    accent3: "5E6870",  // muted text and diagram strokes
    accent4: "F5E6DF",  // pale accent fill (analog dies)
    accent5: "E6EAED",  // pale grey fill (DRAM / logic dies)
    accent6: "3F6E8C",
    hlink: "3F6E8C", folHlink: "5E6870",
  },
};
const HEX = THEME.colors;
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "SkipStack";
pres.author = "SkipStack";
const C = pres.SchemeColor;

pres.defineSlideMaster({ title: "Title", background: { color: C.background1 }, objects: [] });
pres.defineSlideMaster({
  title: "Content", background: { color: C.background1 }, margin: [0.5, 0.75, 0.5, 0.75],
  objects: [{ placeholder: { options: { name: "title", type: "title", x: 0.75, y: 0.5, w: 11.8, h: 0.8,
    fontSize: 32, bold: true, color: C.text1, align: "left", valign: "middle", margin: 0 }, text: "" } }],
});

// ------------------------------------------------------------------ helpers
const pct = (v, d = 0) => (100 * v).toFixed(d) + "%";
const gb = (v) => v.toFixed(1);
let nObj = 0;
const id = (s) => `${s}-${++nObj}`;
function text(slide, t, o) {
  slide.addText(t, { isTextBox: true, margin: 0, valign: "top", fontSize: 16, color: C.text1,
    objectName: id("text"), ...o });
}
function line(slide, x, y, w, h, o = {}) {
  slide.addShape(pres.shapes.LINE, { x, y, w, h, objectName: id("line"),
    line: { color: o.color || HEX.accent3, width: o.width || 1, dashType: o.dash || "solid",
      beginArrowType: o.begin, endArrowType: o.end }, flipV: !!o.flipV });
}
function rect(slide, x, y, w, h, fill, o = {}) {
  slide.addShape(pres.shapes.RECTANGLE, { x, y, w, h, objectName: id("rect"),
    fill: fill ? { color: fill } : { type: "none" },
    line: { color: o.lineColor || HEX.accent3, width: o.lineWidth || 0.75, dashType: o.dash || "solid" } });
}
function content(title, section) {
  const s = pres.addSlide({ masterName: "Content", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  return s;
}
const AX = { catAxisLabelColor: HEX.accent3, valAxisLabelColor: HEX.accent3, catAxisLabelFontFace: "Calibri",
  valAxisLabelFontFace: "Calibri", catAxisLabelFontSize: 13, valAxisLabelFontSize: 12,
  catAxisLineShow: true, catAxisLineColor: HEX.accent2, valAxisLineShow: false,
  valGridLine: { color: "E3E6E8", size: 0.5 }, catGridLine: { style: "none" } };

// ================================================================== 1. Title
pres.addSection({ title: "Idea" });
{
  const s = pres.addSlide({ masterName: "Title", sectionTitle: "Idea" });
  text(s, "SkipStack", { x: 0.9, y: 1.9, w: 11.5, h: 1.3, fontFace: "Cambria", fontSize: 66, bold: true });
  text(s, "Analog compute-in-memory inside a 3D-stacked DRAM stack for pruned LLM decoding",
    { x: 0.9, y: 3.3, w: 11.5, h: 0.6, fontSize: 22, color: C.accent3 });
  text(s, [
    { text: "Presented by:   ", options: { color: C.accent3 } }, { text: "______________________________", options: { breakLine: true } },
    { text: "Supervisor:       ", options: { color: C.accent3 } }, { text: "______________________________" },
  ], { x: 0.9, y: 4.6, w: 8, h: 1.0, fontSize: 18, paraSpaceAfter: 10 });
  text(s, "November 2026", { x: 0.9, y: 5.9, w: 6, h: 0.4, fontSize: 14, color: C.accent3 });
  s.addNotes("SkipStack is a proposal for running LLM decoding inside a 3D memory stack. The pruned weights are stored as conductances "
    + "in analog crossbar dies, which compute matrix-vector products where the weights live, so the weights never have to be moved for each token. "
    + "DRAM dies in the same stack hold the KV cache, and a logic die controls everything. "
    + "This talk covers the idea, what is new about it, the work done so far, what worked and what did not, and the plan.");
}

// ================================================================== 2. Architecture
{
  const s = content("The architecture", "Idea");
  const x0 = 0.9, w = 7.0, h = 0.78;
  const dies = [
    // several dies of each kind, as in an HBM stack: two drawn per group, the group labelled once
    ["Analog crossbar dies (ReRAM / PCM)  × N", "pruned weights stored and multiplied in place", HEX.accent4],
    [null, "more crossbar dies …", HEX.accent4],
    ["DRAM dies  × M", "KV cache and near-bank attention units", HEX.accent5],
    [null, "more DRAM dies …", HEX.accent5],
    ["Logic die", "control, input routing, ADC skip tables, accumulation", "D5DADE"],
  ];
  const y0 = 1.65, gaps = [0.05, 0.2, 0.05, 0.2]; // tight inside a group, wider between groups
  const ys = dies.map((_, i) => y0 + i * h + gaps.slice(0, i).reduce((a, b) => a + b, 0));
  dies.forEach(([name, desc, fill], i) => {
    const y = ys[i];
    rect(s, x0, y, w, h, fill, { lineColor: HEX.accent3 });
    const body = name
      ? [{ text: name, options: { bold: true, breakLine: true } }, { text: desc, options: { color: C.accent3 } }]
      : [{ text: desc, options: { color: C.accent3, italic: true } }];
    text(s, body, { x: x0 + 0.2, y: y + 0.06, w: 5.1, h: h - 0.12, fontSize: 14, valign: "middle" });
  });
  const yTop = y0, yLogic = ys[4], yBottom = yLogic + h;
  // data-flow arrows run through the vertical hybrid-bond / TSV links
  const a1 = 5.85, a2 = 6.55, a3 = 7.25, tip = yTop + 0.12;
  line(s, a1, tip, 0, yLogic - tip, { color: HEX.accent1, width: 2, begin: "triangle" });            // 1: x up
  line(s, a2, tip, 0, yLogic - tip, { color: HEX.accent1, width: 2, end: "triangle" });              // 2: sums down
  const yDram = ys[2] + 0.1;
  line(s, a3, yDram, 0, yLogic - yDram, { color: HEX.dk1, width: 2, begin: "triangle", end: "triangle" }); // 3: attention
  [[a1, "1"], [a2, "2"], [a3, "3"]].forEach(([x, n]) =>
    text(s, n, { x: x - 0.15, y: yLogic + 0.12, w: 0.3, h: 0.38, fontSize: 16, bold: true, align: "center",
      color: n === "3" ? C.text1 : C.accent1 }));
  text(s, "to the host / package", { x: x0, y: yBottom + 0.08, w: 4, h: 0.3, fontSize: 12, color: C.accent3 });

  // legend: one decode step through a decoder layer
  const lx = 8.55, lw = 4.0;
  text(s, "One decode token, one layer", { x: lx, y: 1.65, w: lw, h: 0.4, fontSize: 16, bold: true });
  const steps = [
    ["1", "The activation goes up to the crossbar dies; the Q, K, V, O and MLP projections run there as analog products.", C.accent1],
    ["2", "Bitline currents are digitised by ADCs and the partial sums come down to the logic die.", C.accent1],
    ["3", "q, k and v go to the DRAM dies; attention runs next to the banks that hold the KV cache.", C.text1],
  ];
  steps.forEach(([n, t, col], i) => {
    const y = 2.25 + i * 1.2;
    text(s, n, { x: lx, y, w: 0.35, h: 0.4, fontSize: 16, bold: true, color: col });
    text(s, t, { x: lx + 0.4, y, w: lw - 0.4, h: 1.1, fontSize: 15 });
  });
  text(s, "Weights are programmed once and never move; only activations travel.",
    { x: x0, y: 6.45, w: 11.8, h: 0.45, fontSize: 18, italic: true, color: C.accent1 });
  s.addNotes("Read the stack from the top. Like an HBM stack, it has several dies of each kind; two crossbar dies and two DRAM dies are drawn, "
    + "and how many of each (N and M) is an open design parameter set by model size and KV capacity. "
    + "The top dies are analog crossbars: ReRAM or PCM cells in a one-transistor-one-resistor layout, "
    + "programmed once with the pruned weights, which then stay there. Below them are DRAM dies that hold the KV cache, with small digital units "
    + "next to the banks for attention. At the bottom is the logic die: control, routing of inputs into the crossbars, the tables that say which "
    + "ADC conversions can be skipped, and accumulation of the partial sums. The arrows run through vertical hybrid-bond or TSV links. "
    + "For one token, the activation goes up (1), the digitised partial sums come down (2), and attention runs on the DRAM dies (3). "
    + "The die order and the type of vertical link are our proposal, not fixed yet; prefill is left to the host because it is compute-bound.");
}

// ================================================================== 3. Novelty
{
  const s = content("What is new", "Idea");
  text(s, "Analog crossbar compute inside a Raptor-style 3D-DRAM stack",
    { x: 0.9, y: 1.7, w: 7.6, h: 1.3, fontFace: "Cambria", fontSize: 30, bold: true, color: C.accent1 });
  text(s, [
    { text: "Raptor and other 3D-DRAM designs compute digitally and still read every weight from DRAM each token; "
      + "SkipStack keeps the pruned weights in analog crossbar dies inside the stack, so per-token weight traffic is zero.",
      options: { breakLine: true } },
    { text: "The nearest designs either sit beside the stack as 2.5D chiplets (HALO, CHIME, ThAME) "
      + "or are analog 3D stacks without DRAM KV dies (IBM 3D AIMC, H3DAtten, HeTraX)." },
  ], { x: 0.9, y: 3.25, w: 7.4, h: 2.8, fontSize: 18, paraSpaceAfter: 16 });
  text(s, "To our knowledge, no published paper or patent describes this (literature and patent search, November 2026).",
    { x: 0.9, y: 6.3, w: 11.6, h: 0.4, fontSize: 14, italic: true, color: C.accent3 });
  // typographic contrast on the right
  text(s, `${gb(W.weight_GB)} GB`, { x: 9.0, y: 2.0, w: 3.6, h: 0.9, fontFace: "Cambria", fontSize: 48, bold: true, color: C.accent3 });
  text(s, "weights read from DRAM per token today", { x: 9.0, y: 2.9, w: 3.6, h: 0.4, fontSize: 14, color: C.accent3 });
  text(s, "0 GB", { x: 9.0, y: 3.8, w: 3.6, h: 0.9, fontFace: "Cambria", fontSize: 48, bold: true, color: C.accent1 });
  text(s, "weights moved per token in SkipStack", { x: 9.0, y: 4.7, w: 3.6, h: 0.4, fontSize: 14, color: C.accent3 });
  text(s, "Llama-2-7B, FP16, analytical", { x: 9.0, y: 5.25, w: 3.6, h: 0.35, fontSize: 12, italic: true, color: C.accent3 });
  s.addNotes("Primary novelty, from the literature review (November 2026): no published paper or patent was found describing an LLM-decode architecture like SkipStack, which vertically integrates "
    + "weight-stationary analog non-volatile (1T1R ReRAM/PCM) crossbar dies inside a single hybrid-bonded/TSV 3D-DRAM stack, Raptor-style, together with DRAM dies that hold "
    + "the KV cache and execute attention with near-bank compute and a shared base logic die, so that pruned weights are programmed once and never move per token. "
    + "Every ingredient has prior art; the combination is new. Closest work and the exact differences: "
    + "Raptor (d-Matrix, ISCA 2026) bonds an N4P logic die onto 3D-DRAM and reports 4.71x tokens/s over HBM in simulation, but it is digital and streams weights from DRAM every step. "
    + "Tri-Stack-PIM (ICCAD 2026), H2-LLM (ISCA 2025) and Stratum (MICRO 2025) are digital and DRAM-only. "
    + "HALO (arXiv 2025) uses SRAM analog CiM for prefill and HBM compute for decode, co-packaged in 2.5D, beside rather than inside the stack. "
    + "CHIME (DATE 2026) puts FFN weights in an RRAM chiplet and KV plus attention in a DRAM chiplet, but computes digitally (it rejects analog for variability), over 2.5D UCIe, with no pruning. "
    + "ThAME (ESWEEK 2026) uses 3D FeFET-NAND for MoE weights with digital compute and separate HBM-PNM chiplets for KV. "
    + "HeTraX (ISLPED 2024) has an analog ReRAM tier in a TSV stack, but rewrites the FFN weights every layer, so it is not weight-stationary, and its DRAM is not a KV die. "
    + "IBM's 3D analog IMC for MoE (Nature Computational Science 2025) keeps all weights stationary in 3D NVM tiers but has no DRAM KV or attention tier. "
    + "H3DAtten (TVLSI 2023) stacks analog RRAM with SRAM digital CIM for vision transformers, with no KV cache. "
    + "Do not claim: first 3D analog CIM for transformers; first RRAM plus DRAM for LLMs; crossbar row reordering; mask-aware ADC resolution; OU-level sparsity skipping. "
    + "Supporting claim on the pruning side: to our knowledge, retraining-free one-shot LLM pruning (Wanda) has not previously been analyzed on crossbar tile, operation-unit and ADC geometry."
    + "Note the definition: our 'weight-stationary' means the weights stay in the array, with zero weight traffic; Raptor calls itself weight-stationary but streams weights from DRAM. "
    + "Patent search (November 2026, a non-lawyer search, not legal advice): no patent or application found claims this combination. "
    + "The closest skeletons are Micron US11989141B2 / US12639236B2 (a controller die plus a stack of memory dies with memristor or PCM neuromorphic layers; DRAM dies appear only in a dependent claim) "
    + "and Samsung US11531871B2 (a logic die plus TSV-stacked memristor compute dies and a memory die); neither covers LLMs, the KV cache or attention. "
    + "Each half is covered separately: KV cache and attention in DRAM PIM by SK hynix, d-Matrix, Samsung and Google (all digital), and analog NVM in 3D by IBM, SanDisk and Google (no DRAM). "
    + "One unverified 2025 Chinese filing by the Northern Integrated Circuit Technology Innovation Center, reported only by a PatSnap blog (a DRAM-PIM attention layer over RRAM CIM expert arrays), "
    + "must be located on CNIPA before publication. So we say 'no published paper or patent found', not 'first'. "
    + "The 13.2 GB figure comes from our workload model, not a simulator.");
}

// ================================================================== 4. Crossbar
{
  const s = content("How one crossbar computes", "Idea");
  const gx = 2.3, gy = 2.25, dx = 0.62, dy = 0.5, nC = 6, nR = 6;
  // keep-pattern: row-major, column 3 (0-based) empty in the first four rows (the active OU)
  const keep = [
    [1, 0, 1, 0, 1, 1], [0, 1, 1, 0, 0, 1], [1, 1, 0, 0, 1, 0], [0, 1, 1, 0, 1, 1], [1, 0, 1, 1, 0, 1], [0, 1, 0, 1, 1, 0]];
  text(s, "inputs", { x: 0.9, y: gy - 0.7, w: 1.2, h: 0.3, fontSize: 12, color: C.accent3 });
  for (let r = 0; r < nR; r++) {
    const y = gy + r * dy;
    text(s, `x${r + 1}`, { x: 0.95, y: y - 0.17, w: 0.5, h: 0.34, fontSize: 14, italic: true });
    line(s, 1.45, y, 0.55, 0, { color: HEX.dk1, width: 1, end: "triangle" });
    line(s, gx - 0.25, y, (nC - 1) * dx + 0.5, 0, { color: HEX.accent3, width: 0.75 });
  }
  for (let c = 0; c < nC; c++) {
    const x = gx + c * dx, skip = c === 3;
    line(s, x, gy - 0.25, 0, (nR - 1) * dy + 0.65, { color: skip ? HEX.accent2 : HEX.accent3, width: 0.75, dash: skip ? "dash" : "solid" });
    for (let r = 0; r < nR; r++) {
      const d = 0.17, y = gy + r * dy;
      s.addShape(pres.shapes.OVAL, { x: x - d / 2, y: y - d / 2, w: d, h: d, objectName: id("cell"),
        fill: { color: keep[r][c] ? HEX.dk1 : HEX.lt1 }, line: { color: keep[r][c] ? HEX.dk1 : HEX.accent2, width: 0.75 } });
    }
  }
  // active operation unit: the first k = 4 rows
  rect(s, gx - 0.35, gy - 0.22, (nC - 1) * dx + 0.7, 3 * dy + 0.44, null, { lineColor: HEX.accent1, lineWidth: 1.25, dash: "dash" });
  text(s, "operation unit: k rows active per cycle", { x: gx - 0.35, y: gy - 0.7, w: 4.2, h: 0.3, fontSize: 12, color: C.accent1 });
  const yb = gy + (nR - 1) * dy + 0.4;
  text(s, "n = 0: skipped", { x: gx + 3 * dx - 0.7, y: yb + 0.05, w: 1.4, h: 0.3, fontSize: 12, align: "center", color: C.accent1 });
  text(s, "bitline currents  →  sample & hold  →  8:1 mux  →  shared ADC  →  shift-add  →  logic die",
    { x: 0.9, y: yb + 0.55, w: 6.6, h: 0.35, fontSize: 13, color: C.accent3 });
  text(s, [{ text: "●", options: { color: C.text1 } }, { text: " kept weight     ", options: { color: C.accent3 } },
    { text: "○", options: { color: C.accent2 } }, { text: " pruned weight", options: { color: C.accent3 } }],
    { x: 0.9, y: yb + 1.0, w: 5, h: 0.3, fontSize: 12 });

  // right column: the one formula and the effect of pruning
  const rx = 7.9, rw = 4.7;
  text(s, [{ text: "ADC bits = ⌈log₂( n · (2" }, { text: "Bc", options: { superscript: true } }, { text: " − 1) + 1 )⌉" }],
    { x: rx, y: 1.6, w: rw, h: 0.6, fontFace: "Cambria", fontSize: 20 });
  text(s, "n: non-zero cells summed on one bitline in one operation unit; Bc: bits per cell.",
    { x: rx, y: 2.25, w: rw, h: 0.6, fontSize: 14, color: C.accent3 });
  text(s, "Pruning lowers n; a column with n = 0 skips its ADC conversion.",
    { x: rx, y: 3.0, w: rw, h: 0.7, fontSize: 18, bold: true });
  const hdr = (t) => ({ text: t, options: { bold: true, color: C.accent3, border: [{ type: "none" }, { type: "none" }, { pt: 0.75, color: HEX.accent3 }, { type: "none" }] } });
  const cell = (t, accent) => ({ text: t, options: { color: accent ? C.accent1 : C.text1, bold: !!accent } });
  const B = D.adc_dense_bits;
  const nm = (k) => Math.ceil(Math.log2(k / 2 + 1)); // 2:4 keeps n = k/2, Bc = 1
  s.addTable([
    [hdr("rows k"), hdr("dense"), hdr("2:4 pruned")],
    [cell("8"), cell(`${B.k8.bc1} bits`), cell(`${nm(8)} bits`, true)],
    [cell("16"), cell(`${B.k16.bc1} bits`), cell(`${nm(16)} bits`, true)],
    [cell("32"), cell(`${B.k32.bc1} bits`), cell(`${nm(32)} bits`, true)],
  ], { x: rx, y: 4.05, w: 3.9, colW: [1.1, 1.3, 1.5], fontSize: 15, fontFace: "Calibri", rowH: 0.42,
    border: { type: "none" }, margin: [0.04, 0.08, 0.04, 0], objectName: id("table") });
  text(s, "ADC bits per conversion at 1 bit per cell", { x: rx, y: 5.9, w: rw, h: 0.3, fontSize: 12, italic: true, color: C.accent3 });
  s.addNotes("Each weight is a conductance at a row-column crossing; the cell is one transistor plus one resistive element (1T1R). "
    + "Inputs drive the rows, one input bit per cycle (our assumption), and each column's current is the sum of input times conductance: a dot product. "
    + "Only k rows are switched on at a time, the operation unit, to keep the column current within the ADC's range. "
    + "Column currents are sampled, eight columns share one ADC through a multiplexer, and the logic die shift-adds over input bits and weight slices. "
    + "Weights are split into slices of Bc bits per cell and use two arrays for positive and negative values, so INT8 at 2 bits per cell needs 8 arrays per weight block. "
    + "The ADC needs enough bits for the largest possible column sum, which depends on n, the number of non-zero cells in the active rows. "
    + "Pruning lowers n, so fewer bits are needed, and if n is zero the conversion is skipped entirely. Because the mask is known when the weights are programmed, all of this is known in advance. "
    + "With 2:4 pruning along the rows, n is always exactly half of k, so the ADC precision is fixed: 3 bits instead of 4 at k = 8. "
    + `At 2 bits per cell every value is about one bit higher (dense k = 8 needs ${B.k8.bc2} bits). Our ADC numbers so far assume 1 bit per cell and ideal devices.`);
}

// ================================================================== 5. Workload
pres.addSection({ title: "Work so far" });
{
  const s = content("The workload: LLM decoding", "Work so far");
  text(s, [
    { text: "Decoding, one token at a time, batch 1–8, 2K and 4K context: matrix–vector work whose cost is moving the weights, which is exactly what in-memory compute removes.",
      options: { breakLine: true } },
    { text: "One-shot Wanda pruning, 30–90% sparsity, plus 2:4 and block patterns.", options: { breakLine: true } },
    { text: "Accuracy (WikiText-2 perplexity) is reported next to J/token, tokens/s and area." },
  ], { x: 0.9, y: 1.7, w: 5.7, h: 4.4, fontSize: 18, paraSpaceAfter: 16 });
  const M = Object.fromEntries(D.workload_all.map((m) => [m.model, m]));
  const hdr = (t, align = "left") => ({ text: t, options: { bold: true, color: C.accent3, align,
    border: [{ type: "none" }, { type: "none" }, { pt: 0.75, color: HEX.accent3 }, { type: "none" }] } });
  const row = (name, role, m, accent) => [
    { text: name, options: { bold: !!accent, color: accent ? C.accent1 : C.text1 } },
    { text: role, options: { color: C.accent3 } },
    { text: `${m.weight_GB.toFixed(m.weight_GB < 1 ? 2 : 1)} GB`, options: { align: "right", bold: !!accent, color: accent ? C.accent1 : C.text1 } }];
  s.addTable([
    [hdr("Model"), hdr("Role"), hdr("Weights per token", "right")],
    row("SmolLM2-135M", `tested (${D.n_runs} runs)`, M["smollm2-135m"]),
    row("TinyLlama-1.1B", "next", M["tinyllama-1.1b"]),
    row("Llama-2-7B", "primary", M["llama-2-7b"], true),
  ], { x: 7.2, y: 1.8, w: 5.4, colW: [2.0, 1.7, 1.7], fontSize: 16, fontFace: "Calibri", rowH: 0.5,
    border: { type: "none" }, margin: [0.04, 0.08, 0.04, 0], objectName: id("table") });
  text(s, "FP16 weights a GPU must read from HBM for every token; in SkipStack they stay in the crossbars.",
    { x: 7.2, y: 4.0, w: 5.3, h: 0.7, fontSize: 13, italic: true, color: C.accent3 });
  s.addNotes("We study decoding, not prefill. In decoding every token is a matrix-vector product against all the weights, so the GPU's time goes into reading weights from HBM, "
    + `about ${gb(W.weight_GB)} GB per token for Llama-2-7B in FP16, which caps it at roughly ${Math.round(W.gpu_tok_s)} tokens per second on a 3.35 TB/s GPU. `
    + "That is exactly the cost in-memory compute removes. Prefill processes many tokens at once, is compute-bound, and is left to the host. "
    + "Batch 1 to 8 keeps the work matrix-vector shaped; 2K and 4K context set the KV-cache traffic on the DRAM dies. "
    + "SmolLM2-135M is the smoke-test model all 20 runs used so far; TinyLlama-1.1B is next, and Llama-2-7B is the primary model because Wanda and SparseGPT publish reference numbers for it. "
    + "Calibration so far used WikiText-2; the final runs will use C4 like the Wanda paper.");
}

// ================================================================== 6. Done
{
  const s = content("What we have done", "Work so far");
  text(s, [
    { text: "A pruning pipeline that loads one layer at a time, designed so that 7B-class models fit on a 16 GB laptop.", options: { breakLine: true } },
    { text: "Crossbar statistics for every mask (empty tiles, skippable ADC conversions, ADC bits), always compared with a random mask of the same sparsity.", options: { breakLine: true } },
    { text: "Row reordering that preserves the layer's function, and a per-layer sensitivity analysis.", options: { breakLine: true } },
    { text: "Experiments on SmolLM2-135M: sparsity from 30% to 90%, magnitude vs. Wanda, 2:4 and block patterns." },
  ], { x: 0.9, y: 1.7, w: 7.6, h: 4.8, fontSize: 18, paraSpaceAfter: 16 });
  text(s, String(D.n_runs), { x: 9.3, y: 1.9, w: 3.2, h: 1.5, fontFace: "Cambria", fontSize: 96, bold: true, color: C.accent1 });
  text(s, "pruning experiments, each evaluated for accuracy and crossbar statistics", { x: 9.3, y: 3.45, w: 3.2, h: 0.9, fontSize: 14, color: C.accent3 });
  s.addNotes("Four pieces of work. First, a pruning pipeline that streams the model one decoder layer at a time from disk, so peak memory is one layer; it has been run on SmolLM2, "
    + "and is designed so Llama-2-7B fits on a 16 GB laptop, which we have not run yet. "
    + "Second, a tool that cuts every pruning mask into crossbar tiles and operation units and counts empty tiles, skippable ADC conversions and the ADC bits needed. "
    + "Every number is compared with a random mask of the same sparsity, which tells structure apart from plain density. "
    + "Third, a reordering tool that permutes crossbar rows, which is free in hardware and does not change the result, and a sensitivity tool that applies the masks to one layer at a time. "
    + `Fourth, ${D.n_runs} experiments on SmolLM2-135M. Along the way we found and fixed two pipeline bugs: a calibration loop that never ended, and padding counted as pruned zeros.`);
}

// ================================================================== 7. What worked
{
  const s = content("What worked", "Work so far");
  const SP = [30, 40, 50, 60, 70, 80, 90];
  const U = (sp) => R[`wanda_unstructured_s${sp}`];
  s.addChart(pres.charts.LINE, [
    { name: "Real masks, reordered", labels: SP.map((v) => `${v}%`), values: SP.map((sp) => U(sp).reorder_real.greedy.skip_k16) },
    { name: "Random masks, reordered", labels: SP.map((v) => `${v}%`), values: SP.map((sp) => U(sp).reorder_null.greedy.skip_k16) },
  ], { x: 0.75, y: 1.6, w: 7.3, h: 4.9, objectName: id("chart"), chartColors: [HEX.accent1, HEX.accent2],
    lineSize: 2.5, lineDataSymbol: "circle", lineDataSymbolSize: 7,
    showLegend: true, legendPos: "t", legendFontSize: 13, legendFontFace: "Calibri", legendColor: HEX.accent3,
    showTitle: true, title: "Skippable ADC conversions (k = 16) vs. sparsity", titleFontSize: 14, titleColor: HEX.accent3, titleFontFace: "Calibri",
    valAxisLabelFormatCode: "0%", valAxisMinVal: 0, valAxisMaxVal: 0.7, valAxisMajorUnit: 0.1, ...AX });
  const r80 = U(80), r90 = U(90);
  text(s, [
    { text: "LLM masks look random at crossbar scale, but density reordering (as in GMR) recovers skippable conversions at high sparsity: ", options: {} },
    { text: `${pct(r80.reorder_real.greedy.skip_k16)} vs. ${pct(r80.reorder_null.greedy.skip_k16)}`, options: { bold: true, color: C.accent1 } },
    { text: " at 80%, and ", options: {} },
    { text: `${pct(r90.reorder_real.greedy.tile32)}`, options: { bold: true, color: C.accent1 } },
    { text: " empty tiles at 90%.", options: { breakLine: true } },
    { text: "The reason: Wanda's activation term makes input channels uneven.", options: { breakLine: true } },
    { text: "2:4 masks from one-shot pruning guarantee ", options: {} },
    { text: "3-bit ADCs", options: { bold: true, color: C.accent1 } },
    { text: " with no retraining.", options: {} },
  ], { x: 8.6, y: 1.8, w: 4.0, h: 4.7, fontSize: 17, paraSpaceAfter: 16 });
  const mag = R.magnitude_unstructured_s50, wan = U(50);
  s.addNotes("Reordering crossbar rows by density is not our invention: GMR (Mikhailenko et al., IEEE CAL 2020) sorts rows and columns to create all-zero crossbars, "
    + "Lin et al. (ASP-DAC 2019) cluster zero patterns, and SWS (Farias and Kung, ISCAS 2025) sorts rows for sparse transformers. Mask-aware ADC resolution is also known: "
    + "TinyADC (Yuan et al., DATE 2021) fixes the non-zeros per column, with retraining, to lower ADC resolution using the same formula. "
    + "What is new here is the LLM finding and its explanation. In natural order, one-shot Wanda masks are indistinguishable from random masks at crossbar scale; "
    + "density reordering, which only changes the input order and so does not change the result, recovers "
    + `${pct(r80.reorder_real.greedy.skip_k16)} skippable k = 16 conversions at 80% sparsity against ${pct(r80.reorder_null.greedy.skip_k16)} for random masks, `
    + `and ${pct(r90.reorder_real.greedy.tile32)} empty 32x32 tiles at 90%, against none. `
    + "The structure comes from Wanda's activation term, which prunes some input channels much more than others "
    + `(row-density variation ${wan.real.row_cv.toFixed(3)} for Wanda vs. ${mag.real.row_cv.toFixed(3)} for magnitude pruning), and we count the gain in operation-unit ADC conversions. `
    + "Second, standard 2:4 masks from a one-shot pruner already satisfy the mask-aware ADC condition, 3 bits instead of 4, with no retraining. "
    + "The pruning-side ideas are also patented: HPE US11544540B2 powers off ADCs for pruned columns, Qualcomm US12288142B2 re-sequences weights by sparsity, "
    + "and Purdue US11929141B2 sets ADC precision from sparsity. They support the architecture; they are not its novelty. "
    + `Also: Wanda keeps much better accuracy than magnitude pruning at 50% (perplexity ${wan.ppl.toFixed(1)} vs. ${mag.ppl.toFixed(0)}), and keeping layer 0 dense improves it further `
    + `(${wan.ppl.toFixed(2)} to ${R.wanda_unstructured_s50_dense0.ppl.toFixed(2)}). At 90% sparsity, reordering also lowers the shared-ADC precision from 1.61 to 1.09 bits.`);
}

// ================================================================== 8. What did not work
{
  const s = content("What did not work", "Work so far");
  text(s, [
    { text: "In their natural order, real masks look random to the crossbar: no empty tiles, even at 90% sparsity.", options: { breakLine: true } },
    { text: "Block pruning (whole 32×32 tiles) destroys accuracy, even at 30% sparsity.", options: { breakLine: true } },
    { text: "The 135M test model breaks above 60% sparsity, before reordering starts to pay off.", options: { breakLine: true } },
    { text: "Our first two explanations for the block collapse were wrong; layer 0 turned out to be the most sensitive layer." },
  ], { x: 0.9, y: 1.7, w: 5.9, h: 4.8, fontSize: 18, paraSpaceAfter: 16 });
  const bars = [["Dense", D.dense_ppl_full], ["Unstructured 50%", R.wanda_unstructured_s50.ppl], ["2:4", R["wanda_2-4"].ppl],
    ["Block 30%", R.wanda_block32_s30.ppl], ["Block 50%", R.wanda_block32_s50.ppl]];
  const KM = '[>=1000000]0.0,,"M";[>=1000]0,"K";0';
  s.addChart(pres.charts.BAR, [{ name: "Perplexity", labels: bars.map((b) => b[0]), values: bars.map((b) => b[1]) }], {
    x: 7.3, y: 1.6, w: 5.4, h: 4.9, objectName: id("chart"), barDir: "col", barGapWidthPct: 60,
    chartColors: [HEX.accent2, HEX.accent2, HEX.accent2, HEX.accent1, HEX.accent1], showLegend: false,
    showTitle: true, title: "WikiText-2 perplexity (log scale, lower is better)", titleFontSize: 14, titleColor: HEX.accent3, titleFontFace: "Calibri",
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: KM, dataLabelColor: HEX.dk1, dataLabelFontSize: 12, dataLabelFontFace: "Calibri",
    valAxisLogScaleBase: 10, valAxisMinVal: 10, valAxisMaxVal: 10000000, valAxisLabelFormatCode: KM, valAxisHidden: true,
    ...AX, catAxisLabelFontSize: 12 });
  const sens = Object.values(require(path.join(ROOT, "runs/smollm2-135m_wanda_block32_s30/sensitivity.json")).by_layer);
  s.addNotes("Four negative results. First, without reordering, unstructured masks give the crossbar almost nothing: "
    + `at 50% sparsity only ${pct(R.wanda_unstructured_s50.real.skip_k8, 1)} of conversions can be skipped, the same as a random mask, and no tile is ever empty. `
    + `Second, block pruning, which would free whole arrays, collapses accuracy: perplexity ${Math.round(R.wanda_block32_s30.ppl).toLocaleString("en-US")} at 30% `
    + `and about ${(R.wanda_block32_s50.ppl / 1e6).toFixed(1)} million at 50%, against ${D.dense_ppl_full.toFixed(1)} dense. Anything above about 10,000 means the model is broken. `
    + "Third, the 135M model loses its accuracy above 60% sparsity, while the reordering gains appear at 70 to 90%, so we need a larger model to see both together. "
    + "Fourth, we expected unbalanced block ranking or a few critical outlier weights to explain the collapse; both were ruled out. "
    + `The sensitivity analysis showed layer 0 alone raises perplexity to ${Math.round(sens[0])}, against about ${Math.round(D.sens_median_other)} for a typical other layer, `
    + "and the moderate damage in the other layers compounds. Keeping layer 0 dense helps but does not rescue block pruning. "
    + "Reordering after 2:4 pruning breaks its fixed ADC precision; this is fixable by permuting first and then pruning (Pool and Yu, NeurIPS 2021). "
    + "At 2 bits per cell the ADC needs about one more bit. "
    + "Three risks reviewers will raise: capacity (ISSCC 2026 ReRAM-on-logic silicon holds about 8 MB per die, against 32 GB per Raptor card, and a 7B model needs about 52 billion cells "
    + "at INT8, 2 bits per cell, differential); retention and drift at stack temperatures (Raptor reports junction temperatures up to 105 C); and analog variability, "
    + "which is why CHIME rejected analog compute. On the other side, Analog Foundation Models (NeurIPS 2025) show LLMs can be trained to tolerate analog noise.");
}

// ================================================================== 9. Next
pres.addSection({ title: "Plan" });
{
  const s = content("What we do next", "Plan");
  const phases = [
    ["Pruning for crossbars", "Prune in operation-unit shapes and reorder before pruning, on TinyLlama-1.1B.", "useful sparsity at good accuracy"],
    ["Scale up", "Llama-2-7B with C4 calibration and INT8 weights, checked against Wanda's published numbers.", "the results hold on a real model"],
    ["Hardware model", "Refine the first energy estimate with a full simulator; add area, latency, and a capacity and thermal feasibility study.", "J/token, tokens/s and mm²"],
    ["Beat the baselines", "Compare with GPU + HBM3, HBM-PIM, a Raptor-style stack and the same stack without pruning.", "a win at equal accuracy and area"],
  ];
  const x0 = 0.9, colW = 2.75, step = 3.0, yLine = 2.35;
  line(s, x0, yLine, step * 3 + colW - 0.2, 0, { color: HEX.accent2, width: 1 });
  phases.forEach(([t, goal, proves], i) => {
    const x = x0 + i * step;
    text(s, `0${i + 1}`, { x, y: 1.7, w: 1, h: 0.55, fontFace: "Cambria", fontSize: 26, bold: true, color: C.accent1 });
    s.addShape(pres.shapes.OVAL, { x: x - 0.01, y: yLine - 0.06, w: 0.12, h: 0.12, objectName: id("dot"),
      fill: { color: HEX.accent1 }, line: { color: HEX.accent1, width: 0.5 } });
    text(s, t, { x, y: 2.6, w: colW, h: 0.45, fontSize: 18, bold: true });
    text(s, goal, { x, y: 3.15, w: colW, h: 1.6, fontSize: 15 });
    text(s, [{ text: "Shows: ", options: { bold: true } }, { text: proves }], { x, y: 4.85, w: colW, h: 0.8, fontSize: 15, color: C.accent1 });
  });
  s.addNotes("The plan has four phases, each answering one question. Phase 1: instead of whole 32x32 blocks, prune exactly the unit a skipped ADC conversion needs, "
    + "k rows in one column, and try reordering rows before pruning, on TinyLlama-1.1B, which should tolerate more sparsity than the 135M model. "
    + "Phase 2: run the primary model, Llama-2-7B, with C4 calibration like the Wanda paper, add INT8 quantization, and fix one value for bits per cell. "
    + "Phase 3: build the energy and area model of the stack using a published CIM estimation framework, still to be chosen, and include analog non-idealities; "
    + "it also has to answer the capacity question (how many crossbar dies a 7B model needs) and whether the ReRAM tolerates the stack's temperature. "
    + "Phase 4: compare against four baselines at equal accuracy and equal area. The target margin over the baselines is something we should decide together. "
    + "On the patent side, before any publication or filing: locate the Chinese Northern IC filing; run a CPC-based search on CNIPA and Espacenet; "
    + "check the forward citations of Micron '141 and Samsung '871; and get a patent attorney's review before any filing.");
}

// ================================================================== 10. First energy estimate
{
  const s = content("First energy estimate: energy per token", "Plan");
  const E = require(path.join(ROOT, "runs/energy.json")).corners;
  const nom = (r) => E.nominal[r].total_J * 1e3;
  const ratio = (a, b, c) => E[c][a].total_J / E[c][b].total_J;
  const range = (a, b) => `${ratio(a, b, "conservative").toFixed(1)}–${ratio(a, b, "optimistic").toFixed(1)}×`;
  const bars = [["GPU + HBM3, batch 1", "GPU + HBM3, batch 1"], ["GPU + HBM3, batch 32", "GPU + HBM3, batch 32"],
    ["Raptor-style, batch 1", "Raptor-style, batch 1"], ["Raptor-style, batch 32", "Raptor-style, batch 32"],
    ["SkipStack, dense", "SkipStack dense"], ["SkipStack, 2:4", "SkipStack 2:4"], ["SkipStack, 80% + sort", "SkipStack Wanda 80% + sort"]];
  s.addChart(pres.charts.BAR, [{ name: "mJ per token", labels: bars.map((b) => b[0]), values: bars.map((b) => nom(b[1])) }], {
    x: 0.75, y: 1.55, w: 7.3, h: 4.6, objectName: id("chart"), barDir: "bar", barGapWidthPct: 45,
    chartColors: [HEX.accent2, HEX.accent2, HEX.accent2, HEX.accent2, HEX.accent1, HEX.accent1, HEX.accent1], showLegend: false,
    showTitle: true, title: "mJ per token, Llama-2-7B decode, 4K context (lower is better)", titleFontSize: 14, titleColor: HEX.accent3, titleFontFace: "Calibri",
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0", dataLabelColor: HEX.dk1, dataLabelFontSize: 12, dataLabelFontFace: "Calibri",
    valAxisHidden: true, valAxisMinVal: 0, ...AX, catAxisOrientation: "maxMin", catAxisLabelFontSize: 13 });
  const g1 = ratio("GPU + HBM3, batch 1", "SkipStack 2:4", "nominal"), r1 = ratio("Raptor-style, batch 1", "SkipStack 2:4", "nominal");
  const g32 = ratio("GPU + HBM3, batch 32", "SkipStack 2:4", "nominal");
  const be = E.nominal.breakeven_batch_vs_raptor["SkipStack 2:4".replace("SkipStack ", "")];
  const adcShare = E.nominal["SkipStack dense"].ADC / E.nominal["SkipStack dense"].total_J;
  text(s, [
    { text: `Batch 1: ${Math.round(g1)}× less energy than GPU + HBM3 and ${r1.toFixed(1)}× less than a Raptor-style stack (2:4 pruning).`, options: { breakLine: true } },
    { text: `Batch 32: still ${g32.toFixed(1)}× better than GPU + HBM3. A Raptor-style stack wins above batch ≈ ${be.toFixed(0)}, because it shares each weight read across the batch.`, options: { breakLine: true } },
    { text: `ADCs are ${Math.round(adcShare * 100)}% of SkipStack's energy; pruning cuts that 2–3×, and it is the next target.`, options: {} },
  ], { x: 8.45, y: 1.6, w: 4.3, h: 4.4, fontSize: 16, paraSpaceAfter: 14 });
  text(s, "First-order estimate: measured pruning-mask statistics × published component energies (nominal values; ranges in the notes).",
    { x: 0.9, y: 6.3, w: 11.8, h: 0.4, fontSize: 13, italic: true, color: C.accent3 });
  const bd = (r) => Object.entries(E.nominal[r]).filter(([k]) => k !== "total_J").map(([k, v]) => `${k} ${(v * 1e3).toFixed(1)}`).join(", ");
  s.addNotes("This is a first-order analytical estimate, not a simulation. Event counts come from Llama-2-7B's shapes; for SkipStack, the ADC bits and skippable conversions "
    + "are measured on our pruned masks (SmolLM2-135M masks applied to Llama-2-7B shapes, an assumption to re-check on the real model). Each event is multiplied by a published "
    + "energy, and every parameter has a source in skipstack/energy_params.json: HBM3 3.6 pJ/bit (AttAcc model), Raptor's measured 0.455 pJ/bit 3D-DRAM read (used for Raptor "
    + "and for SkipStack's KV cache, same DRAM technology), ADC Walden FOM 31 fJ per step (Murmann survey median) times 2 to the bits, ISAAC cell, DAC and shift-add energies, BF16 MAC 0.6 pJ. "
    + "Static power, softmax and norms, and prefill are not counted. Our GPU number is a lower bound: the measured H100 energy for an 8B model at batch 32 is 0.165 J per token "
    + "(ML.ENERGY leaderboard), about 2x our model, so the comparison favours the GPU. "
    + `Ranges over optimistic to conservative parameters (2:4): against GPU + HBM3 at batch 1 ${range("GPU + HBM3, batch 1", "SkipStack 2:4")}, `
    + `against GPU + HBM3 at batch 32 ${range("GPU + HBM3, batch 32", "SkipStack 2:4")}, against Raptor-style at batch 1 ${range("Raptor-style, batch 1", "SkipStack 2:4")}. `
    + "Energy per token is the inverse of performance per watt (tokens per second per watt). "
    + "The honest limit: a Raptor-style stack reads each weight once per batch, so at batch 32 it needs about 14 mJ per token against our 38; SkipStack wins at small batch, "
    + "which is the interactive and agentic regime. To win at large batch, ADC energy per conversion has to fall further. "
    + `Nominal breakdown, SkipStack dense: ${bd("SkipStack dense")}. GPU + HBM3 batch 1: ${bd("GPU + HBM3, batch 1")}. `
    + "Accuracy caveat: 80% sparsity breaks the 135M test model; whether it holds on Llama-2-7B is phase 2.");
}

// ================================================================== 11. Future work: agentic SkipStack
{
  const s = content("Future work: towards agentic SkipStack", "Plan");
  text(s, [
    { text: "Agentic workloads are decode- and KV-heavy: context is reused across tool calls (75–95% KV reuse in multi-agent serving), "
      + "which suits weight-stationary crossbars with attention on the DRAM dies.", options: { breakLine: true } },
    { text: "Keep each session's KV cache and shared prompts resident in the DRAM dies across tool calls; "
      + "interleave many sessions through the crossbars while others wait on tools.", options: { breakLine: true } },
    { text: "Never rewrite the ReRAM: a frozen base model in the crossbars, per-tool LoRA adapters in digital memory, "
      + "specialist models or MoE experts on separate crossbar dies, speculative decoding on the stack.", options: { breakLine: true } },
    { text: "Agents in the design loop: LLM agents exploring tile size, OU height, ADC bits and sparsity, as in ChatNeuroSim." },
  ], { x: 0.9, y: 1.7, w: 10.8, h: 5.0, fontSize: 18, paraSpaceAfter: 18 });
  s.addNotes("Agentic serving is a good fit for SkipStack. Yuan et al. (IISWC 2026) find that with context caching, agentic serving becomes decode-dominated "
    + "and depends on long-lived KV state; Kiyawat and Skadron (HotInfra 2026) report 75 to 95% KV reuse in multi-agent workloads, with decode at about 0.5 operations per byte. "
    + "Session-aware KV pinning across tool calls, as in Continuum and KVFlow, maps naturally onto the DRAM dies, and the crossbars can serve other sessions while one waits for a tool. "
    + "Because ReRAM writes are slow and wear the cells, the base model stays frozen in the crossbars and only small LoRA adapters change, in digital memory, as in PRIMAL and HaLoRA; "
    + "specialist small models or MoE experts can live on separate crossbar dies, as in IBM's 3D analog IMC for MoE, and speculative decoding can run on the stack, as in SpecPIM. "
    + "Finally, LLM agents can drive the design-space exploration itself, as ChatNeuroSim does for CIM. "
    + "Open risks: analog noise may compound over multi-step reasoning and break tool-call validity; prefill does not disappear, because every tool result adds tokens; "
    + "and DRAM capacity limits how many sessions stay resident. We found no prior work on analog CIM for agentic workloads.");
}

// ================================================================== 12. References
pres.addSection({ title: "References" });
{
  const s = content("References", "References");
  const refs = [
    "Nair, Hadidi, et al. (d-Matrix). Early Silicon of Raptor: The First 3D-DRAM Accelerator for Generative Inference. ISCA 2026.",
    "Jia et al. Tri-Stack-PIM: heterogeneous multi-die 3D-integrated PIM for LLM inference. ICCAD 2026.",
    "S. Lee et al. Hardware Architecture and Software Stack for PIM Based on Commercial DRAM Technology. ISCA 2021.",
    "Park, Choi, Kyung, et al. AttAcc! Unleashing the Power of PIM for Batched Transformer-based Generative Model Inference. ASPLOS 2024.",
    "Negi, Roy. HALO: memory-centric heterogeneous accelerator with 2.5D integration for low-batch LLM inference. arXiv 2025.",
    "Chen, …, Rosing. CHIME: chiplet-based heterogeneous near-memory acceleration for edge multimodal LLM inference. DATE 2026.",
    "Dhingra, Pal, Doppa, Pande. ThAME. ESWEEK 2026.",
    "Dhingra, Doppa, Pande. HeTraX: 3D heterogeneous architecture for transformers. ISLPED 2024.",
    "Büchel et al. Efficient scaling of LLMs with mixture of experts and 3D analog in-memory computing. Nat. Comput. Sci. 2025.",
    "Li, …, Yu. H3DAtten: heterogeneous 3D integrated hybrid analog and digital CIM. IEEE TVLSI 2023.",
    "Büchel et al. Analog Foundation Models. NeurIPS 2025.",
    "Yang et al. Sparse ReRAM Engine. ISCA 2019.",
    "Mikhailenko, Nakamoto, Feinberg, Ipek. GMR. IEEE CAL 2020.",
    "Yuan et al. TinyADC. DATE 2021.",
    "Farias, Kung. SWS. ISCAS 2025.",
    "Sun et al. Wanda: a simple and effective pruning approach for LLMs. ICLR 2024.",
    "Pool, Yu. Channel permutations for N:M sparsity. NeurIPS 2021.",
    "Yuan, Nayak, Kundu, Talati. Agentic AI workload characteristics. IISWC 2026.",
  ];
  const half = Math.ceil(refs.length / 2);
  [refs.slice(0, half), refs.slice(half)].forEach((col, j) =>
    text(s, col.map((r, i) => ({ text: r, options: { breakLine: i < col.length - 1 } })),
      { x: 0.9 + j * 6.0, y: 1.6, w: 5.6, h: 5.4, fontSize: 12, color: C.text1, paraSpaceAfter: 8 }));
  text(s, "Patents: Micron US11989141B2; Samsung US11531871B2.",
    { x: 6.9, y: 5.0, w: 5.6, h: 0.3, fontSize: 12, color: C.text1 });
  s.addNotes("Verified references from the literature review of November 2026 (docs/LITERATURE_REVIEW.md, which lists the primary links). "
    + "Items marked unverified there are not on this slide. No patent search has been done yet.");
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
