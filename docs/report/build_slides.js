// SkipStack progress deck (12 slides) -> docs/SkipStack_Progress_Slides.pptx
// Every measured number comes from docs/report/slides_data.json (written by build_slides_data.py from runs/).
//   .venv/bin/python docs/report/build_slides_data.py
//   NODE_PATH=<dir with pptxgenjs> node docs/report/build_slides.js <pptx skill dir>
const path = require("path");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(path.join(process.argv[2], "scripts/apply_theme.js"));

const ROOT = path.resolve(__dirname, "../..");
const D = require(path.join(__dirname, "slides_data.json"));
const OUT = path.join(ROOT, "docs/SkipStack_Progress_Slides.pptx");
const R = D.runs, W = D.workload;

// ------------------------------------------------------------------ theme
const THEME = {
  name: "SkipStack",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1B1F24", lt1: "FFFFFF", dk2: "14323F", lt2: "EEF3F5",
    accent1: "EB6834",  // highlight / real masks
    accent2: "2A78D6",  // second series
    accent3: "6B7075",  // muted text, random (null) masks
    accent4: "1BAF7A",  // DEFINED
    accent5: "EDA100",  // IMPLIED
    accent6: "6250D6",
    hlink: "2A78D6", folHlink: "6250D6",
  },
};
const HEX = THEME.colors;
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "SkipStack progress report";
pres.author = "[Your name]";
const C = pres.SchemeColor;
const SW = 13.333;

// ------------------------------------------------------------------ helpers
const pct = (v, d = 1) => (100 * v).toFixed(d) + "%";
const fmt = (v, d = 2) => v.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
const int = (v) => Math.round(v).toLocaleString("en-US");
const SP = [30, 40, 50, 60, 70, 80, 90];
const U = (s) => R[`wanda_unstructured_s${s}`];

const FOOT = "SkipStack · progress report · November 2026";
const titlePh = (color) => ({ placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.13, h: 0.8,
  fontSize: 36, bold: true, color, align: "left", valign: "middle", margin: 0 }, text: "" } });
const subPh = (color) => ({ placeholder: { options: { name: "sub", type: "body", x: 0.6, y: 1.15, w: 12.13, h: 0.5,
  fontSize: 18, color, valign: "top", margin: 0 }, text: "" } });

pres.defineSlideMaster({
  title: "Title", background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 1.9, w: 7.2, h: 1.2, fontSize: 54, bold: true,
      color: C.background1, align: "left", valign: "bottom", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "sub", type: "body", x: 0.8, y: 3.2, w: 7.0, h: 1.3, fontSize: 24,
      color: C.background2, valign: "top", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "byline", type: "body", x: 0.8, y: 5.7, w: 7.0, h: 0.5, fontSize: 16,
      color: C.background2, valign: "top", margin: 0 }, text: "" } },
  ],
});
for (const [name, dark] of [["Content", false], ["Closing", true]]) {
  pres.defineSlideMaster({
    title: name, background: { color: dark ? C.text2 : C.background1 },
    margin: [0.5, 0.6, 0.6, 0.6],
    objects: [
      titlePh(dark ? C.background1 : C.text2),
      subPh(dark ? C.background2 : C.accent3),
      { text: { text: FOOT, options: { x: 0.6, y: 7.0, w: 8, h: 0.3, fontSize: 10, margin: 0,
        color: dark ? C.background2 : C.accent3 } } },
    ],
    slideNumber: { x: 12.13, y: 7.0, w: 0.6, h: 0.3, fontSize: 10, align: "right", color: dark ? C.background2 : C.accent3 },
  });
}

function slide(section, master, title, sub) {
  const s = pres.addSlide({ masterName: master, sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  if (sub) s.addText(sub, { placeholder: "sub" });
  return s;
}
function card(s, x, y, w, h, name, opts = {}) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, objectName: name,
    fill: { color: opts.fill || C.background2 }, line: { type: "none" } });
}
function stat(s, x, y, w, big, label, name, color = C.text2, bigSize = 40) {
  card(s, x, y, w, 1.45, name + " card");
  s.addText(big, { x: x + 0.25, y: y + 0.12, w: w - 0.5, h: 0.75, fontSize: bigSize, bold: true, color,
    fontFace: THEME.headFontFace, margin: 0, valign: "middle", isTextBox: true, objectName: name + " value" });
  s.addText(label, { x: x + 0.25, y: y + 0.85, w: w - 0.5, h: 0.5, fontSize: 14, color: C.text1, margin: 0,
    valign: "top", isTextBox: true, objectName: name + " label" });
}
function bullets(s, items, x, y, w, h, name, size = 16, color = C.text1) {
  s.addText(items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1 } })),
    { x, y, w, h, fontSize: size, color, valign: "top", paraSpaceAfter: 8, margin: 0, isTextBox: true, objectName: name });
}
function tag(s, x, y, kind, name) {  // DEFINED / IMPLIED / OPEN pill: label text + tint, never color alone
  const fill = { DEFINED: C.accent4, IMPLIED: C.accent5, OPEN: C.accent3 }[kind];
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: 1.15, h: 0.34, rectRadius: 0.17, objectName: name + " pill",
    fill: { color: fill, transparency: 72 }, line: { color: fill, width: 1 } });
  s.addText(kind, { x, y, w: 1.15, h: 0.34, fontSize: 12, bold: true, color: C.text1, align: "center",
    valign: "middle", margin: 0, isTextBox: true, objectName: name + " label" });
}
const AX = "52514E";
function chartOpts(extra) {
  return Object.assign({
    catAxisLabelColor: AX, valAxisLabelColor: AX, catAxisLabelFontSize: 14, valAxisLabelFontSize: 14,
    catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
    valGridLine: { color: "E3E6E8", size: 0.75 }, catGridLine: { style: "none" },
    showLegend: true, legendPos: "b", legendFontSize: 14, legendFontFace: "+mn-lt", legendColor: AX,
    showTitle: true, titleFontSize: 16, titleColor: HEX.dk1, titleFontFace: "+mn-lt",
    showCatAxisTitle: true, catAxisTitleColor: AX, catAxisTitleFontSize: 14, catAxisTitleFontFace: "+mn-lt",
    showValAxisTitle: true, valAxisTitleColor: AX, valAxisTitleFontSize: 14, valAxisTitleFontFace: "+mn-lt",
  }, extra);
}
const lineOpts = (extra) => chartOpts(Object.assign({ lineSize: 2.5, lineDataSymbol: "circle", lineDataSymbolSize: 9 }, extra));
const cats = SP.map(String);

// ================================================================== 1. Title
pres.addSection({ title: "Introduction" });
{
  const s = pres.addSlide({ masterName: "Title", sectionTitle: "Introduction" });
  s.addText("SkipStack", { placeholder: "title" });
  s.addText("3D-stacked compute-in-memory for pruned LLM decode: progress report", { placeholder: "sub" });
  s.addText("[Your name]  ·  November 2026", { placeholder: "byline" });
  s.addText("Candidate novelty: pruning masks hide crossbar structure that a free, accuracy-neutral row reordering exposes",
    { x: 0.8, y: 4.45, w: 7.0, h: 0.9, fontSize: 18, italic: true, color: C.accent1, margin: 0, valign: "top", isTextBox: true, objectName: "novelty line" });
  // die stack motif
  const dies = [["Analog crossbar die", C.accent1, 0], ["Analog crossbar die", C.accent1, 1],
    ["DRAM die + near-bank compute", C.accent2, 2], ["Logic die", C.background2, 3]];
  dies.forEach(([label, color, i]) => {
    const y = 1.7 + i * 1.05;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 8.7, y, w: 3.9, h: 0.8, rectRadius: 0.06, objectName: `die ${i}`,
      fill: { color, transparency: i === 3 ? 0 : 10 }, line: { type: "none" } });
    s.addText(label, { x: 8.85, y, w: 3.6, h: 0.8, fontSize: 16, bold: true, valign: "middle", margin: 0,
      color: i === 3 ? C.text2 : C.background1, isTextBox: true, objectName: `die ${i} label` });
  });
  s.addNotes("SkipStack is a 3D-stacked compute-in-memory design for running pruned LLMs in the decode phase. " +
    "Analog crossbar dies hold the pruned weights in place, DRAM dies with near-bank compute hold the KV cache, and a logic die does indexing, routing and accumulation. " +
    "This talk covers the workload model, the pruning and crossbar-statistics pipeline, and the first results on a small model. " +
    "The candidate novelty, in one line: pruning masks hide crossbar structure that a free, accuracy-neutral reordering of the crossbar rows exposes. " +
    "All numbers are measured from our runs; anything not yet modelled is labelled as such.");
}

// ================================================================== 2. Motivation + RQs
pres.addSection({ title: "Problem" });
{
  const s = slide("Problem", "Content", "Why pruning on a crossbar",
    `Decode reads every weight per token; pruning makes zeros — but does a crossbar skip them?`);
  stat(s, 0.6, 1.95, 5.2, `${fmt(W.weight_GB, 1)} GB`, "FP16 weights read per token, Llama-2-7B", "weights");
  stat(s, 0.6, 3.55, 5.2, `≤ ${int(W.gpu_tok_s)} tok/s`, "GPU bound, 3.35 TB/s HBM, batch 1, 4K context", "gpu");
  stat(s, 0.6, 5.15, 5.2, int(W.arrays_256), "256×256 arrays for Llama-2-7B (INT8, 2 b/cell, differential)", "arrays");
  const qs = [["RQ1", "Do pruning masks have structure a crossbar can exploit?"],
    ["RQ2", "Can a function-preserving reordering create that structure?"],
    ["Trade-off", "How much accuracy does each crossbar-friendly pattern cost?"]];
  qs.forEach(([k, q], i) => {
    const y = 1.95 + i * 1.6;
    card(s, 6.3, y, 6.43, 1.45, `${k} card`);
    s.addText(k, { x: 6.55, y: y + 0.15, w: 2, h: 0.45, fontSize: 20, bold: true, color: C.accent1, margin: 0,
      fontFace: THEME.headFontFace, isTextBox: true, objectName: `${k} key` });
    s.addText(q, { x: 6.55, y: y + 0.6, w: 5.95, h: 0.7, fontSize: 18, color: C.text1, margin: 0, valign: "top",
      isTextBox: true, objectName: `${k} question` });
  });
  s.addNotes(`Decode is matrix-vector work at batch 1, so it is bound by moving weights: Llama-2-7B reads about ${fmt(W.weight_GB, 1)} GB of FP16 weights per token, which caps even a 3.35 TB/s GPU at about ${int(W.gpu_tok_s)} tokens per second with a 4K context. ` +
    `Compute-in-memory keeps the weights in place, but needs about ${int(W.arrays_256)} 256-by-256 arrays at INT8, and every column read needs an ADC conversion. ` +
    "Pruning removes half or more of the weights, but a crossbar only saves work when zeros fill whole tiles or whole operation-unit columns. " +
    "So the questions are whether real pruning masks have that structure, whether reordering can create it, and what accuracy each hardware-friendly pattern costs.");
}

// ================================================================== 3. Architecture
pres.addSection({ title: "Architecture" });
{
  const s = slide("Architecture", "Content", "The SkipStack architecture",
    "Weight-stationary analog crossbars, KV cache near DRAM banks, digital control below");
  const dies = [["Analog crossbar dies", "pruned weights, stay in place", C.accent1],
    ["DRAM dies", "KV cache · near-bank QKᵀ and AV", C.accent2],
    ["Logic die", "skip control · routing · shift-and-add", C.text2]];
  dies.forEach(([t, d, color], i) => {
    const y = 2.0 + i * 1.5;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y, w: 4.8, h: 1.25, rectRadius: 0.08, objectName: `stack ${i}`,
      fill: { color }, line: { type: "none" } });
    s.addText([{ text: t, options: { bold: true, fontSize: 18, breakLine: true } }, { text: d, options: { fontSize: 14 } }],
      { x: 0.85, y, w: 4.4, h: 1.25, color: C.background1, valign: "middle", margin: 0, isTextBox: true, objectName: `stack ${i} text` });
  });
  const rows = [["Crossbar cells: ReRAM/PCM, 1T1R; decode, batch 1–8", "DEFINED"],
    ["KV cache on DRAM dies with near-bank compute", "DEFINED"],
    ["Embeddings and lm_head stay dense", "DEFINED"],
    ["Shift-and-add of bit-slices; reordering = input routing", "IMPLIED"],
    ["Nonlinearities, lm_head placement, die count, vertical links", "OPEN"],
    ["Device and ADC parameters, technology node", "OPEN"]];
  rows.forEach(([t, k], i) => {
    const y = 2.0 + i * 0.75;
    tag(s, 5.9, y + 0.05, k, `row ${i}`);
    s.addText(t, { x: 7.25, y, w: 5.48, h: 0.45, fontSize: 16, color: C.text1, valign: "middle", margin: 0,
      isTextBox: true, objectName: `row ${i} text` });
  });
  s.addText("DEFINED = in WORKLOAD.md or code · IMPLIED = assumed by the code · OPEN = not decided yet",
    { x: 5.9, y: 6.5, w: 6.83, h: 0.35, fontSize: 12, color: C.accent3, margin: 0, isTextBox: true, objectName: "legend" });
  s.addNotes("The stack has three kinds of die. Analog crossbar dies hold the pruned weights, which never move; DRAM dies hold the KV cache and do the attention products near the banks; the logic die decides which conversions to skip, routes inputs and adds up the bit-slices. " +
    "Each architectural item is labelled: DEFINED means written in our workload spec or code, IMPLIED means the code assumes it, OPEN means not decided. " +
    "So far this is a workload and mask-statistics study, not a circuit simulator: device, ADC and die-count parameters are still open and will be fixed in the energy-model phase.");
}

// ================================================================== 4. Crossbar + ADC model
{
  const s = slide("Architecture", "Content", "Crossbar and ADC model",
    "Zeros only save work when a whole OU column is zero, or when fewer non-zeros lower the ADC precision");
  // crossbar diagram: 8x8 cells, OU of k=4 rows highlighted (illustrative)
  const x0 = 1.35, y0 = 2.15, cs = 0.42;
  const zeroCol = 5;
  for (let r = 0; r < 8; r++) for (let c = 0; c < 8; c++) {
    const inOU = r >= 2 && r < 6;
    const nz = ((r * 7 + c * 3) % 5) < 2 && !(inOU && c === zeroCol);
    s.addShape(pres.shapes.RECTANGLE, { x: x0 + c * cs, y: y0 + r * cs, w: cs - 0.06, h: cs - 0.06,
      objectName: `cell ${r}-${c}`, fill: { color: nz ? C.text2 : C.background2 }, line: { color: "C9D1D6", width: 0.5 } });
  }
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: x0 - 0.08, y: y0 + 2 * cs - 0.08, w: 8 * cs + 0.1, h: 4 * cs + 0.1,
    rectRadius: 0.05, objectName: "OU outline", fill: { type: "none" }, line: { color: C.accent1, width: 2.5 } });
  s.addShape(pres.shapes.RECTANGLE, { x: x0 + zeroCol * cs - 0.04, y: y0 + 2 * cs - 0.04, w: cs + 0.02, h: 4 * cs + 0.02,
    objectName: "skipped column", fill: { color: C.accent1, transparency: 75 }, line: { type: "none" } });
  s.addText("inputs → rows (R = in)", { x: 0.6, y: 1.75, w: 4.2, h: 0.35, fontSize: 14, color: C.accent3, margin: 0,
    isTextBox: true, objectName: "rows label" });
  s.addText("OU: k rows on together", { x: x0, y: y0 + 8 * cs + 0.1, w: 3.6, h: 0.35, fontSize: 14, bold: true,
    color: C.accent1, margin: 0, isTextBox: true, objectName: "OU label" });
  s.addText("Highlighted column: all k cells zero → conversion skipped. Columns read out through ADCs shared by 8 columns.",
    { x: 0.6, y: y0 + 8 * cs + 0.5, w: 4.9, h: 0.85, fontSize: 14, color: C.text1, margin: 0, valign: "top",
      isTextBox: true, objectName: "diagram caption" });

  // formulas + table
  s.addText([
    { text: "Slices per weight   S = ⌈Bw / Bc⌉ · 2   (differential)", options: { breakLine: true } },
    { text: `INT8: S = ${W.S_int8_2b} at 2 b/cell, ${W.S_int8_1b} at 1 b/cell`, options: { color: C.accent3, fontSize: 14, breakLine: true } },
    { text: " ", options: { fontSize: 8, breakLine: true } },
    { text: "ADC bits   bits(n) = ⌈log₂( n · (2" }, { text: "Bc", options: { superscript: true } }, { text: " − 1) + 1 )⌉", options: { breakLine: true } },
    { text: "n = non-zero cells in one OU column; n = 0 → no conversion", options: { color: C.accent3, fontSize: 14 } },
  ], { x: 6.1, y: 1.85, w: 6.63, h: 1.9, fontSize: 18, color: C.text1, margin: 0, valign: "top", isTextBox: true, objectName: "formulas" });
  const A = D.adc_dense_bits;
  const hdr = (t) => ({ text: t, options: { bold: true, color: HEX.lt1, fill: { color: HEX.dk2 }, align: "center" } });
  const rowsT = [[hdr("Rows per OU (k)"), hdr("1 bit/cell"), hdr("2 bits/cell")],
    ...[8, 16, 32, 64].map((k) => [String(k), String(A["k" + k].bc1), String(A["k" + k].bc2)].map((t) => ({ text: t, options: { align: "center" } })))];
  s.addTable(rowsT, { x: 6.1, y: 3.6, w: 5.2, colW: [2.2, 1.5, 1.5], rowH: 0.42, fontSize: 16, color: HEX.dk1,
    fontFace: THEME.bodyFontFace, border: { type: "solid", color: "D5DCE0", pt: 0.75 }, objectName: "dense ADC bits" });
  s.addText("Dense ADC bits. Tile m ∈ {32…256}, OU k ∈ {8…64} and 8-column ADC sharing are analysis settings; physical values are OPEN.",
    { x: 6.1, y: 5.8, w: 6.63, h: 0.65, fontSize: 12, color: C.accent3, margin: 0, valign: "top", isTextBox: true, objectName: "table caption" });
  s.addNotes("Weights map onto the crossbar transposed: inputs drive the rows, outputs are read on the columns. " +
    `An INT8 weight is split into bit-slices with a positive and a negative array, so it needs ${W.S_int8_2b} slices at 2 bits per cell or ${W.S_int8_1b} at 1 bit per cell. ` +
    "An operation unit switches on k rows at once, and each column of it needs one ADC conversion whose precision depends on n, the number of non-zero cells summed. " +
    "If n is zero the conversion can be skipped, and a smaller n needs fewer ADC bits; the mask is known when weights are programmed, so this is known offline. " +
    "One inconsistency to flag: our ADC results so far use 1 bit per cell, while the workload table uses 2; we will unify this.");
}

// ================================================================== 5. Method
pres.addSection({ title: "Method" });
{
  const s = slide("Method", "Content", "Method and setup",
    "Every hardware number is compared with a random mask of identical density");
  const steps = [["1  Prune", "Wanda or magnitude · unstructured, 2:4, blocks · one layer in memory at a time"],
    ["2  Evaluate", "WikiText-2 perplexity on the pruned model"],
    ["3  Crossbar stats", "Empty tiles · skippable conversions · ADC bits — real vs i.i.d. random mask"],
    ["4  Diagnose", "Function-preserving row reordering · per-layer and per-projection sensitivity"]];
  const bw = 2.75, gap = 0.38;
  steps.forEach(([t, d], i) => {
    const x = 0.6 + i * (bw + gap);
    card(s, x, 1.95, bw, 2.2, `step ${i + 1}`);
    s.addText(t, { x: x + 0.2, y: 2.1, w: bw - 0.4, h: 0.5, fontSize: 20, bold: true, color: C.text2, margin: 0,
      fontFace: THEME.headFontFace, isTextBox: true, objectName: `step ${i + 1} title` });
    s.addText(d, { x: x + 0.2, y: 2.7, w: bw - 0.4, h: 1.4, fontSize: 15, color: C.text1, margin: 0, valign: "top",
      isTextBox: true, objectName: `step ${i + 1} text` });
    if (i < 3) s.addShape(pres.shapes.CHEVRON, { x: x + bw + 0.09, y: 3.05, w: 0.2, h: 0.36,
      objectName: `arrow ${i + 1}`, fill: { color: C.accent3 }, line: { type: "none" } });
  });
  const setup = [["135M", "SmolLM2 model, 30 layers"], ["128", "calibration windows × 2048 tokens"],
    [String(D.n_runs), "pruning runs"], [fmt(D.dense_ppl_full, 2), "dense perplexity"]];
  setup.forEach(([b, l], i) => stat(s, 0.6 + i * (bw + gap), 4.6, bw, b, l, `setup ${i + 1}`, C.text2, 34));
  s.addNotes("The pipeline prunes with Wanda, or magnitude as an ablation, in unstructured, 2:4 and block patterns, loading one decoder layer at a time so that 7B models should fit a 16 GB laptop; so far it has only been run on the small model. " +
    "Each pruned model gets a WikiText-2 perplexity, and each mask is cut into crossbar tiles and operation units to count empty tiles, skippable conversions and ADC bits. " +
    "The key methodological point: every hardware number is also computed for a random mask of identical density, so we can tell structure from plain density. " +
    `Everything so far is on SmolLM2-135M, ${D.n_runs} runs, with WikiText-2 calibration; dense perplexity is ${fmt(D.dense_ppl_full, 2)}.`);
}

// ================================================================== 6. Accuracy vs sparsity
pres.addSection({ title: "Results" });
{
  const s = slide("Results", "Content", "Accuracy vs sparsity",
    "SmolLM2-135M tolerates about 50% unstructured Wanda sparsity, then collapses");
  s.addChart(pres.charts.LINE, [
    { name: "Wanda, unstructured", labels: cats, values: SP.map((p) => U(p).ppl) },
    { name: `Dense (${fmt(D.dense_ppl_full, 1)})`, labels: cats, values: SP.map(() => D.dense_ppl_full) },
  ], lineOpts({ x: 0.6, y: 1.8, w: 7.6, h: 4.95, chartColors: [HEX.accent1, HEX.accent3],
    title: "WikiText-2 perplexity (log scale)", valAxisLogScaleBase: 10, valAxisMinVal: 10, valAxisMaxVal: 100000,
    valAxisLabelFormatCode: "0", catAxisTitle: "Sparsity (%)", valAxisTitle: "Perplexity", objectName: "ppl chart" }));
  stat(s, 8.6, 1.95, 4.13, `${fmt(U(50).ppl, 1)} → ${fmt(U(60).ppl, 0)}`, "PPL at 50% → 60%; 70% gives " + int(U(70).ppl), "ppl jump", C.text2, 34);
  stat(s, 8.6, 3.55, 4.13, `${int(R.magnitude_unstructured_s50.ppl)}`, `magnitude pruning at 50% (Wanda: ${fmt(U(50).ppl, 1)})`, "magnitude", C.text2, 34);
  stat(s, 8.6, 5.15, 4.13, `${fmt(R.wanda_unstructured_s50_dense0.ppl, 1)}`, `50%, layer 0 kept dense (${pct(R.wanda_unstructured_s50_dense0.sparsity)} overall)`, "dense0", C.text2, 34);
  s.addNotes(`Perplexity rises from ${fmt(D.dense_ppl_full, 2)} dense to ${fmt(U(30).ppl, 1)} at 30% and ${fmt(U(50).ppl, 1)} at 50%, then collapses: ${fmt(U(60).ppl, 1)} at 60% and ${int(U(70).ppl)} at 70%. ` +
    `Magnitude pruning at 50% is far worse, ${int(R.magnitude_unstructured_s50.ppl)}, which confirms that Wanda's activation term matters. ` +
    `Keeping only layer 0 dense improves 50% Wanda to ${fmt(R.wanda_unstructured_s50_dense0.ppl, 1)}, though overall sparsity drops to ${pct(R.wanda_unstructured_s50_dense0.sparsity)}, so this is not yet a like-for-like comparison. ` +
    "The important caveat for later: this small model is already broken at the sparsities where the hardware gains appear.");
}

// ================================================================== 7. RQ1
{
  const s = slide("Results", "Content", "RQ1: masks look random in natural order",
    "Skippable conversions match an i.i.d. mask of the same density at every sparsity");
  s.addChart(pres.charts.LINE, [
    { name: "Wanda mask", labels: cats, values: SP.map((p) => 100 * U(p).real.skip_k16) },
    { name: "Random mask, same density", labels: cats, values: SP.map((p) => 100 * U(p).null.skip_k16) },
  ], lineOpts({ x: 0.6, y: 1.8, w: 7.6, h: 4.95, chartColors: [HEX.accent1, HEX.accent3],
    title: "Skippable ADC conversions, k = 16 rows (%)", valAxisMinVal: 0, valAxisMaxVal: 20, valAxisLabelFormatCode: "0",
    catAxisTitle: "Sparsity (%)", valAxisTitle: "% of conversions", objectName: "rq1 chart" }));
  stat(s, 8.6, 1.95, 4.13, "0", "empty 32×32 tiles at any sparsity, 30–90%", "no tiles", C.text2, 40);
  stat(s, 8.6, 3.55, 4.13, `${pct(U(90).real.skip_k16)} vs ${pct(U(90).null.skip_k16)}`, "skippable at 90%: Wanda vs random", "s90", C.text2, 34);
  stat(s, 8.6, 5.15, 4.13, `${pct(U(50).real.skip_k8)}`, "skippable at 50% even with k = 8", "s50", C.text2, 34);
  s.addNotes("In the natural row order, Wanda masks are indistinguishable from random masks of the same density. " +
    `With 16-row operation units, ${pct(U(90).real.skip_k16)} of conversions are skippable at 90% sparsity, exactly what a random mask gives, ${pct(U(90).null.skip_k16)}. ` +
    `No 32-by-32 tile is ever empty, and at a realistic 50% sparsity only ${pct(U(50).real.skip_k8)} of conversions can be skipped even with 8-row units. ` +
    "So unstructured pruning by itself gives the crossbar almost nothing: any savings are a density effect, not structure.");
}

// ================================================================== 8. RQ2 headline
{
  const s = slide("Results", "Content", "RQ2: reordering reveals hidden structure",
    "Permuting crossbar rows leaves the function — and accuracy — unchanged");
  const g = (p, t) => 100 * U(p)[t].greedy.skip_k16;
  s.addChart(pres.charts.LINE, [
    { name: "Wanda, reordered", labels: cats, values: SP.map((p) => g(p, "reorder_real")) },
    { name: "Random, reordered", labels: cats, values: SP.map((p) => g(p, "reorder_null")) },
    { name: "Wanda, natural order", labels: cats, values: SP.map((p) => 100 * U(p).real.skip_k16) },
  ], lineOpts({ x: 0.6, y: 1.8, w: 7.6, h: 4.95, chartColors: [HEX.accent1, HEX.accent3, HEX.accent2],
    title: "Skippable ADC conversions, k = 16 rows (%)", valAxisMinVal: 0, valAxisMaxVal: 60, valAxisLabelFormatCode: "0",
    catAxisTitle: "Sparsity (%)", valAxisTitle: "% of conversions", objectName: "rq2 chart" }));
  const r80 = U(80), r90 = U(90);
  stat(s, 8.6, 1.95, 4.13, `${pct(r80.reorder_real.greedy.skip_k16, 0)} vs ${pct(r80.reorder_null.greedy.skip_k16, 0)}`,
    "skippable at 80%, reordered: Wanda vs random", "s80", C.accent1, 38);
  stat(s, 8.6, 3.55, 4.13, `${pct(r90.reorder_real.greedy.tile32, 0)} vs ${pct(r90.reorder_null.greedy.tile32, 0)}`,
    "empty 32×32 tiles at 90%, reordered", "t90", C.accent1, 38);
  stat(s, 8.6, 5.15, 4.13, `${fmt(U(50).real.row_cv, 2)} vs ${fmt(R.magnitude_unstructured_s50.real.row_cv, 2)}`,
    "row-density CV at 50%: Wanda vs magnitude", "cv", C.text2, 34);
  s.addNotes("Reordering crossbar rows is the same as feeding the input vector in a different order, so the layer computes exactly the same function and accuracy cannot change. " +
    `After a greedy reordering, ${pct(r80.reorder_real.greedy.skip_k16)} of 16-row conversions are skippable at 80% sparsity, against ${pct(r80.reorder_null.greedy.skip_k16)} for a random mask; at 90%, ${pct(r90.reorder_real.greedy.tile32)} of 32-by-32 tiles become empty, against none. ` +
    `A simple sort by row density gets almost the same, for example ${pct(r90.reorder_real.rowsort.skip_k16)} vs ${pct(r90.reorder_real.greedy.skip_k16)} at 90%. ` +
    `The structure comes from Wanda's activation term, which makes some input channels much sparser: row-density CV is ${fmt(U(50).real.row_cv, 3)} for Wanda vs ${fmt(R.magnitude_unstructured_s50.real.row_cv, 3)} for magnitude at 50%.`);
}

// ================================================================== 9. ADC precision
{
  const s = slide("Results", "Content", "ADC precision follows the mask",
    "Shared ADC (8 columns), k = 8, 1 bit/cell; dense needs " + D.adc_dense_bits.k8.bc1 + " bits");
  s.addChart(pres.charts.BAR, [
    { name: "Natural order", labels: cats, values: SP.map((p) => U(p).reorder_real.none.bits_grp_k8) },
    { name: "Rows sorted by density", labels: cats, values: SP.map((p) => U(p).reorder_real.rowsort.bits_grp_k8) },
  ], chartOpts({ x: 0.6, y: 1.8, w: 7.6, h: 4.95, barDir: "col", barGapWidthPct: 60, chartColors: [HEX.accent2, HEX.accent1],
    title: "ADC bits per conversion, shared ADC", valAxisMinVal: 0, valAxisMaxVal: 4, valAxisMajorUnit: 1,
    valAxisLabelFormatCode: "0", catAxisTitle: "Sparsity (%)", valAxisTitle: "Bits", objectName: "adc chart" }));
  const t = R["wanda_2-4"];
  stat(s, 8.6, 1.95, 4.13, `${fmt(t.real.bits_grp_k8, 2)} bits, fixed`, `2:4 needs exactly 3 bits in every conversion (dense: ${D.adc_dense_bits.k8.bc1})`, "2:4", C.text2, 34);
  stat(s, 8.6, 3.55, 4.13, `${fmt(U(90).reorder_real.none.bits_grp_k8, 2)} → ${fmt(U(90).reorder_real.rowsort.bits_grp_k8, 2)}`,
    "shared-ADC bits at 90% after row sorting", "sort90", C.accent1, 34);
  card(s, 8.6, 5.15, 4.13, 1.45, "caution card", { fill: C.background2 });
  s.addText([{ text: "Caution: ", options: { bold: true, color: C.accent1 } },
    { text: `reordering breaks the 2:4 guarantee (${fmt(t.reorder_real.none.bits_grp_k8, 2)} → ${fmt(t.reorder_real.greedy.bits_grp_k8, 2)} bits). Permute N:M masks only by whole M-row groups.` }],
    { x: 8.85, y: 5.25, w: 3.63, h: 1.25, fontSize: 14, color: C.text1, margin: 0, valign: "middle", isTextBox: true, objectName: "caution text" });
  s.addNotes("Because the mask is fixed when weights are programmed, the ADC precision each conversion needs is known offline. " +
    `With 2:4 sparsity along the input dimension, every 8-row operation unit has exactly 4 non-zeros per column, so it needs exactly 3 bits instead of ${D.adc_dense_bits.k8.bc1}: a guaranteed saving. ` +
    `Unstructured 50% Wanda needs ${fmt(U(50).real.bits_conv_k8, 2)} bits per conversion on average, but ${fmt(U(50).real.bits_grp_k8, 2)} with a shared ADC, where the worst column sets the precision. ` +
    `Sorting rows lowers shared-ADC precision at high sparsity, ${fmt(U(90).reorder_real.none.bits_grp_k8, 2)} to ${fmt(U(90).reorder_real.rowsort.bits_grp_k8, 2)} bits at 90%, and slightly raises it at 30%. ` +
    `Reordering a 2:4 mask destroys its guarantee, so N:M masks may only be permuted by whole groups. At 2 bits per cell all of these are about one bit higher, for example 2:4 needs ${D.bc2["2-4"].shared.toFixed(0)} bits.`);
}

// ================================================================== 10. Block pruning
{
  const s = slide("Results", "Content", "Block pruning frees arrays but collapses",
    "Layer 0 is the most sensitive layer; damage elsewhere compounds");
  const hdr = (t) => ({ text: t, options: { bold: true, color: HEX.lt1, fill: { color: HEX.dk2 }, align: "center", valign: "middle" } });
  const rowFor = (label, a, b) => {
    const A = R[a], B = R[b];
    const pp = (v) => (v < 100 ? fmt(v, 1) : int(v));
    return [label, pct(A.real.tile32, 0), pp(A.ppl), B ? pp(B.ppl) : "–"].map((t, i) => ({ text: t, options: { align: i ? "right" : "left" } }));
  };
  s.addTable([[hdr("Pattern"), hdr("Empty 32×32 tiles"), hdr("PPL"), hdr("PPL, layer 0 dense")],
    rowFor("Unstructured 50%", "wanda_unstructured_s50", "wanda_unstructured_s50_dense0"),
    rowFor("Block-32, 30%", "wanda_block32_s30", "wanda_block32_s30_dense0"),
    rowFor("Block-32, 50%", "wanda_block32_s50", "wanda_block32_s50_dense0"),
    rowFor("Block-16, 50%", "wanda_block16_s50", "wanda_block16_s50_dense0"),
    rowFor("Balanced block-32, 50%", "wanda_oblock32_s50", "wanda_oblock32_s50_dense0"),
  ], { x: 0.6, y: 1.9, w: 6.9, colW: [2.5, 1.45, 1.35, 1.6], rowH: 0.5, fontSize: 15, color: HEX.dk1,
    fontFace: THEME.bodyFontFace, border: { type: "solid", color: "D5DCE0", pt: 0.75 }, objectName: "block table" });
  s.addText("Perplexity above ~10⁴ means the model is broken; differences in that range are not meaningful.",
    { x: 0.6, y: 5.1, w: 6.9, h: 0.6, fontSize: 14, color: C.accent3, margin: 0, valign: "top", isTextBox: true, objectName: "table note" });
  s.addText("Ruled out: uneven ranking (balanced blocks also collapse) and outlier weights (all top-12 weights survive).",
    { x: 0.6, y: 5.75, w: 6.9, h: 0.9, fontSize: 15, color: C.text1, margin: 0, valign: "top", isTextBox: true, objectName: "ruled out" });
  const sens = R.wanda_block32_s30.sensitivity;
  const L = Object.keys(sens.by_layer).map(Number).sort((a, b) => a - b);
  s.addChart(pres.charts.BAR, [
    { name: "Layer 0", labels: L.map(String), values: L.map((l) => (l === 0 ? sens.by_layer[l] : 0)) },
    { name: "Layers 1–29", labels: L.map(String), values: L.map((l) => (l === 0 ? 0 : sens.by_layer[l])) },
  ], chartOpts({ x: 7.85, y: 1.8, w: 4.88, h: 4.95, barDir: "col", barGrouping: "stacked", barGapWidthPct: 40,
    chartColors: [HEX.accent1, HEX.accent2], title: `One layer pruned (dense ${fmt(sens.dense, 1)})`,
    valAxisMinVal: 0, valAxisMaxVal: 300, valAxisMajorUnit: 100, valAxisLabelFormatCode: "0", catAxisLabelFontSize: 10,
    catAxisTitle: "Layer", valAxisTitle: "Perplexity", objectName: "sensitivity chart" }));
  const worst = Object.entries(sens.by_projection).sort((a, b) => b[1] - a[1])[0];
  s.addNotes(`Block pruning removes whole 32-by-32 tiles, so it frees arrays directly: ${pct(R.wanda_block32_s50.real.tile32, 0)} empty tiles at 50%. But accuracy collapses, even at 30%, where perplexity is ${int(R.wanda_block32_s30.ppl)}. ` +
    `Applying the block-32 30% masks to one layer at a time, on 16 evaluation windows, layer 0 alone raises perplexity from ${fmt(sens.dense, 1)} to ${fmt(sens.by_layer[0], 0)}; every other layer stays near ${fmt(D.sens_median_other, 1)}, with layer 29 at ${fmt(sens.by_layer[29], 1)}. ` +
    `No single projection type is catastrophic; the worst is ${worst[0].split(".").pop()} at ${fmt(worst[1], 0)}. ` +
    `Keeping layer 0 dense helps by an order of magnitude, ${int(R.wanda_block32_s30.ppl)} to ${int(R.wanda_block32_s30_dense0.ppl)}, but the model stays broken. ` +
    "We ruled out uneven ranking and outlier weights as causes. Above about ten thousand the model is producing garbage, so those numbers should not be compared with each other.");
}

// ================================================================== 11. What is novel
pres.addSection({ title: "Outlook" });
{
  const s = slide("Outlook", "Content", "What is novel",
    "Target: co-design pruning with crossbar, OU and ADC geometry; report accuracy and hardware together");
  const u50 = U(50), r80 = U(80), r90 = U(90), t24 = R["wanda_2-4"], sens = R.wanda_block32_s30.sensitivity;
  const pts = [
    ["Null-model test for crossbar sparsity", `${fmt(u50.real.bits_conv_k8, 2)} = ${fmt(u50.null.bits_conv_k8, 2)}`,
      "ADC bits/conv at 50%: Wanda mask = random mask (density effect)",
      "Separates structure from density before claiming savings"],
    ["Hidden structure, via reordering", `${pct(r80.reorder_real.greedy.skip_k16, 0)} vs ${pct(r80.reorder_null.greedy.skip_k16, 0)}`,
      `skippable k=16 conversions at 80%; ${pct(r90.reorder_real.greedy.tile32, 0)} vs 0% empty tiles at 90%`,
      "Free input re-indexing on the logic die, zero accuracy cost; a density sort suffices"],
    ["Offline ADC precision, N:M design rule", `${fmt(t24.real.bits_grp_k8, 0)} bits, fixed`,
      `2:4 at k=8 (dense ${D.adc_dense_bits.k8.bc1}); sorting at 90%: ${fmt(r90.reorder_real.none.bits_grp_k8, 2)} → ${fmt(r90.reorder_real.rowsort.bits_grp_k8, 2)}`,
      "Fixed low-precision ADCs; reorder only whole N:M groups"],
    ["Why block pruning collapses", `${fmt(sens.by_layer[0], 0)} vs ~${fmt(D.sens_median_other, 0)}`,
      "PPL with only layer 0 pruned vs a typical other layer",
      "Points to OU-shaped k×1 pruning and per-layer sparsity"],
  ];
  const cw = 6.0, ch = 2.15;
  pts.forEach(([claim, big, ev, hw], i) => {
    const x = 0.6 + (i % 2) * (cw + 0.13), y = 1.8 + Math.floor(i / 2) * (ch + 0.2);
    card(s, x, y, cw, ch, `novel ${i + 1}`);
    s.addShape(pres.shapes.OVAL, { x: x + 0.22, y: y + 0.2, w: 0.5, h: 0.5, objectName: `novel ${i + 1} badge`,
      fill: { color: C.text2 }, line: { type: "none" } });
    s.addText(String(i + 1), { x: x + 0.22, y: y + 0.2, w: 0.5, h: 0.5, fontSize: 18, bold: true, color: C.background1,
      align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: `novel ${i + 1} number` });
    s.addText(claim, { x: x + 0.88, y: y + 0.2, w: cw - 1.1, h: 0.5, fontSize: 19, bold: true, color: C.text2, margin: 0,
      valign: "middle", fontFace: THEME.headFontFace, isTextBox: true, objectName: `novel ${i + 1} claim` });
    s.addText(big, { x: x + 0.22, y: y + 0.82, w: 2.3, h: 0.6, fontSize: 26, bold: true, color: C.accent1, margin: 0,
      valign: "middle", fontFace: THEME.headFontFace, isTextBox: true, objectName: `novel ${i + 1} evidence` });
    s.addText(ev, { x: x + 2.6, y: y + 0.78, w: cw - 2.8, h: 0.68, fontSize: 14, color: C.text1, margin: 0,
      valign: "middle", isTextBox: true, objectName: `novel ${i + 1} evidence label` });
    s.addText([{ text: "Hardware: ", options: { bold: true } }, { text: hw }], { x: x + 0.22, y: y + 1.55, w: cw - 0.44,
      h: 0.45, fontSize: 14, color: C.text1, margin: 0, valign: "middle", isTextBox: true, objectName: `novel ${i + 1} why` });
  });
  s.addText("Candidate contributions · novelty to be confirmed against the literature",
    { x: 0.6, y: 6.55, w: 12.13, h: 0.3, fontSize: 12, italic: true, color: C.accent3, margin: 0, isTextBox: true, objectName: "novelty caveat" });
  s.addNotes("These are our four candidate contributions; we still have to confirm novelty against the literature. " +
    `First, a method: every crossbar-sparsity number is compared with a random mask of the same density. For example, mask-aware ADC precision drops from 4 to ${fmt(u50.real.bits_conv_k8, 2)} bits per conversion at 50% sparsity, but the random mask gives ${fmt(u50.null.bits_conv_k8, 2)} too, so that saving is pure density, not structure. ` +
    `Second, the main finding: in natural order Wanda masks look random, but a row permutation, which is just re-indexing inputs on the logic die and costs no accuracy, exposes structure: ${pct(r80.reorder_real.greedy.skip_k16)} vs ${pct(r80.reorder_null.greedy.skip_k16)} skippable conversions at 80%, ${pct(r90.reorder_real.greedy.tile32)} vs none empty tiles at 90%. The cause is Wanda's activation-norm row imbalance, row CV ${fmt(u50.real.row_cv, 3)} vs ${fmt(R.magnitude_unstructured_s50.real.row_cv, 3)} for magnitude, and a simple density sort is about as good as greedy, so it is cheap and could come from calibration data. ` +
    `Third, ADC precision known offline, with a design rule: N:M groups along crossbar rows give exactly 3 bits for 2:4, and any reordering must keep those row groups. ` +
    `Fourth, a diagnosis: block pruning collapses because of layer 0, ${fmt(sens.by_layer[0], 0)} vs about ${fmt(D.sens_median_other, 0)} perplexity per layer, plus compounding; balancing and outlier weights are ruled out, which motivates OU-shaped pruning and per-layer sparsity.`);
}

// ================================================================== 12. Limitations & next steps
{
  const s = slide("Outlook", "Closing", "Limitations & next steps", "Each next step targets a current limitation; no dates fixed yet");
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 1.8, w: 4.7, h: 4.55, rectRadius: 0.08, objectName: "limits card",
    fill: { color: C.background1, transparency: 90 }, line: { color: C.background2, width: 1 } });
  s.addText("Limitations today", { x: 0.85, y: 1.95, w: 4.2, h: 0.45, fontSize: 20, bold: true, color: C.background1,
    fontFace: THEME.headFontFace, margin: 0, isTextBox: true, objectName: "limits head" });
  bullets(s, [`135M model broken where gains appear (PPL ${int(U(70).ppl)} at 70%)`, "FP16 only, no quantization",
    "No analog non-idealities; no energy or area model", "ADC at 1 bit/cell; workload table at 2",
    "In-domain WikiText-2 calibration"], 0.85, 2.6, 4.2, 3.6, "limits list", 18, C.background2);
  const steps = [["Finer patterns", "OU-shaped k×1 pruning · reorder, then prune · per-layer sparsity"],
    ["Bigger models", "TinyLlama-1.1B, then Llama-2-7B · C4 calibration · vs published Wanda"],
    ["Quantization", "INT8 / INT4 · one cell precision for all ADC numbers"],
    ["Hardware model", "Energy, latency, area via a CIM estimation framework (to be selected)"]];
  steps.forEach(([t, d], i) => {
    const y = 1.8 + i * 1.22;
    s.addShape(pres.shapes.OVAL, { x: 5.75, y: y + 0.1, w: 0.62, h: 0.62, objectName: `step ${i + 1} badge`,
      fill: { color: C.accent1 }, line: { type: "none" } });
    s.addText(String(i + 1), { x: 5.75, y: y + 0.1, w: 0.62, h: 0.62, fontSize: 22, bold: true, color: C.background1,
      align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: `step ${i + 1} number` });
    s.addText(t, { x: 6.6, y, w: 6.13, h: 0.45, fontSize: 20, bold: true, color: C.background1, margin: 0,
      fontFace: THEME.headFontFace, isTextBox: true, objectName: `step ${i + 1} title` });
    s.addText(d, { x: 6.6, y: y + 0.45, w: 6.13, h: 0.6, fontSize: 16, color: C.background2, margin: 0, valign: "top",
      isTextBox: true, objectName: `step ${i + 1} text` });
  });
  s.addNotes(`The limitations are clear: the 135M model is already broken at the sparsities where reordering pays off, with perplexity ${int(U(70).ppl)} at 70%; everything is FP16; there is no analog noise, energy or area model yet; our ADC numbers use 1 bit per cell while the workload table uses 2; and calibration is on WikiText-2 itself. ` +
    "Each next step addresses one of these. First, finer crossbar-aligned patterns on the small model: pruning exactly the k-by-1 unit a skipped conversion needs, reordering before pruning, and lower sparsity for sensitive layers such as layer 0. " +
    "Second, TinyLlama-1.1B and Llama-2-7B with C4 calibration, checked against published Wanda numbers, to find where usable accuracy and reordering gains overlap. " +
    "Third, INT8 and INT4 quantization with one cell precision for all ADC numbers. Fourth, an energy, latency and area model, so every configuration reports joules per token, tokens per second and area next to perplexity.");
}


(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
