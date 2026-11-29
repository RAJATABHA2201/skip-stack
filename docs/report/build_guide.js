// Builds docs/SkipStack_Complete_Guide.docx: a self-contained explainer of the whole SkipStack project.
// Result tables are read from runs/ at build time; prose numbers come from the same files and skipstack.workload.
//   NODE_PATH=<dir with node_modules/docx> node docs/report/build_guide.js
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, WidthType, ShadingType,
  AlignmentType, HeadingLevel, LevelFormat, BorderStyle, Footer, PageNumber, PageBreak, ExternalHyperlink,
  PageOrientation,
} = require("docx");

const ROOT = path.resolve(__dirname, "..", "..");
const RUNS = path.join(ROOT, "runs");
const OUT = process.env.GUIDE_OUT || path.join(ROOT, "docs", "SkipStack_Complete_Guide.docx");
const J = (p) => JSON.parse(fs.readFileSync(path.join(RUNS, p), "utf8"));

// ------------------------------------------------------------------ helpers
const FONT = "Calibri", MONO = "Consolas";
const CONTENT_W = 9638; // A4 width 11906 - 2 x 1134 margins

function runs(text, base = {}) {
  // **bold**, *italic*, `code`
  const out = [];
  const re = /(\*\*[^*]+\*\*|\*[^*\s][^*]*\*|`[^`]+`)/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), font: FONT, ...base }));
    const t = m[0];
    if (t.startsWith("**")) out.push(...runs(t.slice(2, -2), { ...base, bold: true }));
    else if (t.startsWith("*")) out.push(new TextRun({ text: t.slice(1, -1), italics: true, font: FONT, ...base }));
    else out.push(new TextRun({ text: t.slice(1, -1), font: MONO, size: 20, ...base }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), font: FONT, ...base }));
  return out;
}
const P = (t, opts = {}) => new Paragraph({ children: runs(t), spacing: { after: 120, line: 276 }, ...opts });
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const H3 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_3, children: [new TextRun(t)] });
const BUL = (items, level = 0) => items.map((t) => new Paragraph({
  children: runs(t), numbering: { reference: "bullets", level }, spacing: { after: 60, line: 264 } }));
let numInstance = 0;
const NUM = (items) => { numInstance += 1; const inst = numInstance; return items.map((t) => new Paragraph({
  children: runs(t), numbering: { reference: "numbers", level: 0, instance: inst }, spacing: { after: 60, line: 264 } })); };
const EQ = (t) => new Paragraph({
  children: [new TextRun({ text: t, font: MONO, size: 20 })], indent: { left: 567 },
  spacing: { before: 60, after: 120 } });
const CODE = (lines) => lines.map((l, i) => new Paragraph({
  children: [new TextRun({ text: l, font: MONO, size: 18 })], indent: { left: 340 },
  spacing: { before: i === 0 ? 60 : 0, after: i === lines.length - 1 ? 120 : 0 } }));
const NOTE = (t) => new Paragraph({ children: runs(t, { italics: true, color: "444444" }),
  spacing: { after: 120 }, indent: { left: 340 },
  border: { left: { style: BorderStyle.SINGLE, size: 12, color: "9AA5B1", space: 8 } } });
const BREAK = () => new Paragraph({ children: [new PageBreak()] });
const LINK = (text, url, size) => new ExternalHyperlink({ link: url,
  children: [new TextRun({ text, font: FONT, size, color: "0563C1", underline: {} })] });

const border = { style: BorderStyle.SINGLE, size: 4, color: "BFC5CC" };
const borders = { top: border, bottom: border, left: border, right: border };
function TBL(headers, rows, widths, opts = {}) {
  const total = widths.reduce((a, b) => a + b, 0);
  const cell = (text, w, head, align) => new TableCell({
    borders, width: { size: w, type: WidthType.DXA },
    shading: head ? { fill: "E8ECF0", type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 50, bottom: 50, left: 90, right: 90 },
    children: [new Paragraph({ alignment: align, children: runs(String(text), { size: opts.size || 19, bold: head || undefined }) })],
  });
  const al = (i) => (opts.alignRight && opts.alignRight.includes(i) ? AlignmentType.RIGHT : AlignmentType.LEFT);
  return [new Table({
    width: { size: total, type: WidthType.DXA }, columnWidths: widths,
    rows: [
      new TableRow({ tableHeader: true, children: headers.map((h, i) => cell(h, widths[i], true, al(i))) }),
      ...rows.map((r) => new TableRow({ cantSplit: true, children: r.map((v, i) => cell(v, widths[i], false, al(i))) })),
    ],
  }), new Paragraph({ children: [], spacing: { after: 80 } })];
}
const f2 = (x) => (x == null ? "–" : Number(x).toFixed(2));
const f3 = (x) => (x == null ? "–" : Number(x).toFixed(3));
const pct = (x, d = 1) => (x == null ? "–" : (100 * x).toFixed(d) + "%");
const ppl = (x) => (x == null ? "–" : x >= 1000 ? Math.round(x).toLocaleString("en-US") : Number(x).toFixed(2));

// ------------------------------------------------------------------ data from runs/
const csv = fs.readFileSync(path.join(RUNS, "summary.csv"), "utf8").trim().split("\n");
const cols = csv[0].split(",");
const summary = csv.slice(1).map((l) => Object.fromEntries(l.split(",").map((v, i) => [cols[i], v === "" ? null : (isNaN(+v) ? v : +v)])));
const short = (run) => run.replace("smollm2-135m_", "");
const U = (s) => `smollm2-135m_wanda_unstructured_s${s}`;
const ts = (run, rnd) => J(`${run}/tilestats${rnd ? "_random" : ""}.json`).all;
const ro = (run, rnd) => J(`${run}/reorder${rnd ? "_random" : ""}.json`).methods;
const sens = J("smollm2-135m_wanda_block32_s30/sensitivity.json");
const REVIEW_MD = fs.readFileSync(path.join(ROOT, "docs", "LITERATURE_REVIEW.md"), "utf8");
const REFS = (() => {  // [name, url, trailing text] from "## 6. Source links"
  const sec = REVIEW_MD.split(/^## \d+\. Source links.*$/m)[1].trim().split("\n")[0];
  return sec.split(" · ").map((item) => {
    const k = item.indexOf(": ");
    const name = item.slice(0, k).trim(), target = item.slice(k + 2).trim();
    const sp = target.indexOf(" ");
    const url = "https://" + (sp < 0 ? target : target.slice(0, sp));
    return [name, url, sp < 0 ? "" : target.slice(sp + 1)];
  });
})();

// ------------------------------------------------------------------ content
const C = [];
const add = (...xs) => xs.forEach((x) => (Array.isArray(x) ? C.push(...x) : C.push(x)));

// Title page
add(new Paragraph({ spacing: { before: 2400, after: 200 }, children: [new TextRun({ text: "SkipStack", font: FONT, size: 64, bold: true, color: "1F3A5F" })] }));
add(new Paragraph({ spacing: { after: 200 }, children: [new TextRun({ text: "Analog crossbar compute-in-memory inside a 3D-stacked DRAM for pruned LLM decoding", font: FONT, size: 30, color: "333333" })] }));
add(new Paragraph({ spacing: { after: 600 }, children: [new TextRun({ text: "The complete guide: idea, theory, methods, results, open problems and plan", font: FONT, size: 24, italics: true, color: "555555" })] }));
add(P("Status as of November 2026. All numbers in this guide come from the project's own code (`skipstack/`) and experiment outputs (`runs/`). Prior work comes from the literature review of November 2026 (section 7, references in section 13); items marked **UNVERIFIED** must be checked before formal citation, and the patent search (section 7.5) is a non-lawyer search, not legal advice."));
add(P("**How to use this document.** It is written to be read top to bottom by someone who knows basic computer architecture and machine learning but has not worked with analog compute-in-memory. Sections 2–5 teach the background from first principles; sections 6–10 describe SkipStack itself, what was done, what was found and what is left; section 11 lists likely questions with answers; section 12 is a glossary."));
add(H3("Contents"));
add(NUM(["One-page summary", "LLM inference basics, and why SkipStack targets decode", "Why the weights do not move", "The analog crossbar from first principles", "Pruning, and when zeros help a crossbar", "The SkipStack architecture", "Prior work and positioning", "Methodology and code", "Results in full", "What is left, how to prove SkipStack beats HBM, and future work", "Likely questions, with answers", "Glossary", "References"]));
add(BREAK());

// 1 ----------------------------------------------------------------- summary
add(H1("1. One-page summary"));
add(H2("The idea"));
add(P("Generating text with a large language model (LLM) happens one token at a time (**decode**). For every token, every weight of the model is used exactly once, so a GPU must stream the whole model out of its HBM memory for each token. For Llama-2-7B in FP16 that is about **13.2 GB per token**, which caps a 3.35 TB/s HBM3 GPU at roughly **218 tokens/s** for a single sequence at 4K context, no matter how much arithmetic the GPU could do. Decode is limited by moving weights, not by computing."));
add(P("**SkipStack** removes the weight movement. It is a 3D stack of dies:"));
add(BUL([
  "**Analog crossbar compute dies** (ReRAM or PCM, 1T1R cells) store the pruned weights as conductances and compute matrix–vector products in place (Ohm's and Kirchhoff's laws). The weights are programmed once and never move; only activations go in and partial sums come out.",
  "**HBM-style DRAM dies with near-bank digital compute** hold the KV cache, which changes every token, and compute attention next to the banks.",
  "**A logic die** handles sparse-skip control, input routing (including the reordering permutation), shift-and-add accumulation, nonlinear functions and control.",
  "The dies are joined vertically (TSVs / hybrid bonding), in the style of d-Matrix's **Raptor**, which bonds a logic die face-to-face onto custom 3D-DRAM.",
]));
add(P("Pruning (setting 50–90 % of weights to zero, here with **Wanda**) is co-designed with the crossbar: zeros only save hardware when they line up with the crossbar's units (tiles, operation units, ADC conversions)."));
add(H2("Novelty statement"));
add(P("Final statements after the literature review and patent search of November 2026 (`docs/LITERATURE_REVIEW.md`; the full review is also in `docs/SkipStack_Literature_Review.docx`). Following the review's advice, the claims say “no published paper or patent found”, not “first”."));
add(P("**Primary (architecture).** *No published paper or patent was found (November 2026) for an LLM-decode architecture that, like SkipStack, vertically integrates weight-stationary analog non-volatile (1T1R ReRAM/PCM) crossbar dies inside a single hybrid-bonded/TSV 3D-DRAM stack (Raptor-style), together with DRAM dies that hold the KV cache and execute attention with near-bank compute and a shared base logic die, so that pruned weights are programmed once and never move per token.*"));
add(P("**Supporting (pruning co-design).** *No published paper or patent was found (November 2026) that analyses retraining-free, one-shot LLM pruning (Wanda) on analog-crossbar tile / operation-unit / ADC geometry: LLM masks are statistically indistinguishable from random masks at crossbar scale, density reordering (known from CNN work, GMR) recovers skippable ADC conversions at high sparsity because Wanda's activation-norm term makes input-channel densities uneven, and hardware-standard 2:4 masks give a guaranteed lower ADC resolution without the retraining that TinyADC-style methods need.*"));
add(P("**Methodological.** Every crossbar-sparsity effect is evaluated against an i.i.d. random-mask null model at the same sparsity (not found in prior crossbar work; a modest contribution)."));
add(P("**Do not claim:**"));
add(BUL([
  "first 3D analog CIM for transformers (HeTraX, H3DAtten, IBM);",
  "first RRAM + DRAM for LLMs (CHIME, ThAME);",
  "crossbar row reordering (GMR, Lin et al., SWS, RePIM);",
  "mask-aware / sparsity-aware ADC resolution (TinyADC, Ibrayev et al., Xue et al.);",
  "OU-level sparsity skipping (SRE).",
]));
add(P("**Define “weight-stationary” precisely:** in SkipStack it means the weights are resident in the compute array and there is zero weight traffic per token. Raptor also calls itself weight-stationary, but it streams weights from DRAM into weight buffers every step."));
add(H2("Status"));
add(BUL([
  "**Done:** literature review, novelty assessment and a non-lawyer patent search (November 2026); workload model; a layer-streamed pruning pipeline (runs 7B-class models on a 16 GB laptop by design); crossbar tile / operation-unit / ADC statistics with a random-mask null model; reordering analysis; per-layer sensitivity analysis; 20 experiments on SmolLM2-135M; two pipeline bugs found and fixed; reports and slides.",
  "**Not done yet:** larger models (TinyLlama-1.1B, Llama-2-7B), quantization (all accuracy numbers are FP16), analog non-idealities, the energy / latency / area model, and the comparison against HBM baselines.",
]));
add(H2("Key results so far (SmolLM2-135M, WikiText-2)"));
add(BUL([
  "Dense perplexity 15.42; Wanda 50 % unstructured 33.94; magnitude 50 % 568.31; Wanda 2:4 110.97. Accuracy collapses beyond 60 % sparsity (60 %: 99.30, 70 %: 1,353.64).",
  "In natural order, real masks are indistinguishable from random masks on the crossbar: 0 empty 32×32 tiles even at 90 % sparsity; skippable 8-row conversions 0.5 % (real) vs 0.4 % (random) at 50 %.",
  "After a function-preserving row reordering (GMR-style density sorting, known from CNN work), real masks pull far ahead of random ones: at 80 % sparsity 25.0 % vs 5.3 % of 16-row conversions become skippable; at 90 %, 35.6 % vs 0 % of 32×32 tiles become empty. A simple sort by row density is as good as a greedy clustering.",
  "The structure comes from Wanda's activation term: crossbar-row density imbalance (coefficient of variation) is 0.204 for Wanda vs 0.106 for magnitude pruning at 50 %.",
  "2:4 pruning needs exactly 3 ADC bits per 8-row conversion (dense needs 4); reordering at 90 % lowers the shared-ADC precision from 1.61 to 1.09 bits.",
  "Crossbar-aligned block pruning frees whole arrays but destroys accuracy (block-32 at 30 %: perplexity 32,707). Diagnosis: layer 0 is extremely sensitive and damage compounds across layers.",
]));
add(BREAK());

// 2 ----------------------------------------------------------------- inference
add(H1("2. LLM inference basics, and why SkipStack targets decode"));
add(H2("2.1 The decoder layer"));
add(P("A decoder-only LLM (Llama, Qwen, SmolLM) is a stack of identical layers. Each layer takes a hidden vector x of size d (d = 4096 for Llama-2-7B) per token and does:"));
add(NUM([
  "**RMSNorm** of x (a cheap, element-wise normalisation).",
  "**Attention projections:** q = Wq·x, k = Wk·x, v = Wv·x (the `q_proj`, `k_proj`, `v_proj` linear layers).",
  "**Attention:** compare q with the keys of all previous tokens (scores = q·Kᵀ), softmax the scores, and take the weighted sum of previous values (softmax(scores)·V). The previous keys and values are stored in the **KV cache**.",
  "**Output projection:** o = Wo·(attention output) (`o_proj`), added back to x (residual connection).",
  "**RMSNorm**, then the **feed-forward network (FFN / MLP):** g = Wgate·x, u = Wup·x, h = SiLU(g) ⊙ u, out = Wdown·h (`gate_proj`, `up_proj`, `down_proj`), added back to x.",
]));
add(P("The seven projection matrices are the **prunable weights** (embeddings and the final `lm_head` stay dense, as in Wanda and SparseGPT). Their shapes for the models used in this project (in × out):"));
add(TBL(["Model", "Role", "Hidden d", "Layers", "q / k,v / o", "gate, up / down", "Prunable"], [
  ["SmolLM2-135M", "smoke test (used so far)", "576", "30", "576×576 / 576×192 / 576×576", "576×1536 / 1536×576", "0.106 B"],
  ["TinyLlama-1.1B", "development", "2048", "22", "2048×2048 / 2048×256 / 2048×2048", "2048×5632 / 5632×2048", "0.969 B"],
  ["Qwen2.5-1.5B", "development", "1536", "28", "1536×1536 / 1536×256 / 1536×1536", "1536×8960 / 8960×1536", "1.310 B"],
  ["Llama-2-7B", "primary", "4096", "32", "4096×4096 (all four)", "4096×11008 / 11008×4096", "6.476 B"],
  ["Llama-3.1-8B", "stretch", "4096", "32", "4096×4096 / 4096×1024 / 4096×4096", "4096×14336 / 14336×4096", "6.979 B"],
], [1500, 1500, 800, 700, 2338, 1900, 900], { size: 17 }));
add(H2("2.2 Prefill vs decode, and the KV cache"));
add(P("Serving a request has two phases. **Prefill** processes the whole prompt (T tokens) at once: every projection becomes a matrix–matrix product (weights × a d×T block of activations). **Decode** then generates the answer one token at a time: every projection is a matrix–vector product (weights × one d-vector). Each decode step also appends one key and one value vector per layer to the **KV cache** and reads the entire cache to compute attention."));
add(P("For Llama-2-7B, which uses full multi-head attention (32 KV heads × 128 dims), each token adds 32 layers × 2 (K and V) × 4096 × 2 bytes = **0.524 MB** to the KV cache. At 4K context, one decode step reads about **2.15 GB** of KV cache (1.07 GB at 2K). Llama-3.1-8B uses grouped-query attention (8 KV heads), so it appends only 0.131 MB per token."));
add(H2("2.3 Why decode, not prefill: arithmetic intensity and the roofline"));
add(P("**Arithmetic intensity** is the number of operations done per byte moved from memory. The **roofline model** says a processor is memory-bound when the intensity of the work is below its ridge point (peak FLOP/s ÷ memory bandwidth), and compute-bound above it."));
add(BUL([
  "**Decode (batch 1):** every weight is read once and used for one multiply-add (2 FLOPs). In FP16 a weight is 2 bytes, so the intensity is about **1 FLOP per byte**. A modern datacenter GPU's ridge point is in the order of a hundred or more FLOP/byte (check the exact datasheet values), so decode uses a small fraction of the GPU's arithmetic and is limited purely by memory bandwidth.",
  "**Decode with batch B:** the same weights serve B sequences, so intensity rises to about B FLOP/byte. Batch 1–8 (the range SkipStack targets) stays deep in the memory-bound region.",
  "**Prefill:** with a prompt of T tokens each weight is reused T times, so intensity is about T FLOP/byte. For prompts of hundreds or thousands of tokens prefill is compute-bound, and a GPU is good at it.",
]));
add(P("The project's workload model (`python -m skipstack.workload`) turns this into numbers. For one decode step at batch 1, FP16 weights and KV cache, and HBM3 at 3.35 TB/s:"));
add(TBL(["Model", "Linear GMAC/token", "Weights read/token", "KV read/token @4K", "GPU bound @4K", "GPU bound @2K"], [
  ["SmolLM2-135M", "0.134", "0.27 GB", "0.09 GB", "9,220 tok/s", "10,596 tok/s"],
  ["TinyLlama-1.1B", "1.034", "2.07 GB", "0.09 GB", "1,550 tok/s", "1,584 tok/s"],
  ["Qwen2.5-1.5B", "1.544", "3.09 GB", "0.12 GB", "1,045 tok/s", "1,065 tok/s"],
  ["Llama-2-7B", "6.607", "13.21 GB", "2.15 GB", "218 tok/s", "234 tok/s"],
  ["Llama-3.1-8B", "7.505", "15.01 GB", "0.54 GB", "215 tok/s", "219 tok/s"],
], [1600, 1500, 1600, 1600, 1669, 1669], { alignRight: [1, 2, 3, 4, 5] }));
add(NOTE("“Weights read” counts the seven projections of every layer plus lm_head in FP16. The bound is bandwidth ÷ (weights + KV bytes per token): an upper limit that ignores compute, latency and other overheads."));
add(P("**This is exactly where compute-in-memory pays off.** If the weights never leave the arrays that hold them, the 13.2 GB per token of weight traffic disappears. What remains is the KV-cache traffic (handled near the DRAM banks) and the cost of the analog compute itself (mainly ADCs)."));
add(H2("2.4 Why prefill goes to the host (or a GPU)"));
add(BUL([
  "Prefill is compute-bound: weights are reused T times, so the GPU's weight-movement problem mostly disappears and its large arithmetic throughput dominates.",
  "An analog crossbar processes **one input vector per pass**. Prefill's T vectors would be processed one after another, and every pass costs ADC conversions; the ADC conversion rate, not memory, becomes the limit. Analog CIM's advantage (no weight movement) matters little when the weights are reused anyway.",
  "So SkipStack reports prefill separately or offloads it to the host (as stated in `docs/WORKLOAD.md`). As a contrast, **HALO** (arXiv 2510.02675) uses an 8T-SRAM analog compute-in-memory unit for prefill and HBM compute-in-DRAM for decode: the opposite assignment, which is one reason the designs differ.",
]));
add(H2("2.5 What batch size and context length change"));
add(BUL([
  "**Batch (1–8):** on a GPU, larger batches amortise weight reads. In a crossbar, weights are already free to “read”, so batching gives no reuse benefit; B sequences simply need B passes (time grows linearly). The KV cache is per sequence, so KV traffic grows with B. Batching therefore helps the GPU baseline more than SkipStack, which is why the comparison must be made at several batch sizes.",
  "**Context (2K / 4K):** sets the KV-cache size and the attention work. For Llama-2-7B the attention work is 1.07 GMAC per token at 4K vs 6.61 GMAC for the projections, and the KV read (2.15 GB) is about one sixth of the weight read. Longer contexts shift the bottleneck from weights to the KV cache, which is why the DRAM dies with near-bank compute are part of the design.",
]));
add(BREAK());

// 3 ----------------------------------------------------------------- weights don't move
add(H1("3. Why the weights do not move"));
add(H2("3.1 Weight-stationary analog compute"));
add(P("In a ReRAM or PCM crossbar, each weight is stored as the **conductance G** of a resistive memory cell. These devices are **non-volatile**: once programmed, the conductance stays without power. The crossbar computes with physics:"));
add(BUL([
  "**Multiply (Ohm's law):** apply a voltage V (the input) across a cell of conductance G (the weight); the current is I = G·V.",
  "**Add (Kirchhoff's current law):** all cells in a column share one wire (the **bitline**); their currents add up on it: I_column = Σ_i G_i·V_i.",
  "So one read of the array computes a whole matrix–vector product: inputs are applied to the rows (wordlines) at once, and every column produces one dot product.",
]));
add(P("The weights are written (programmed) once when the model is loaded and are then only **read** by applying voltages. Per token, only the input activations go in (a few kilobytes per layer) and the partial sums come out. That is what “the weights do not move” means: no weight bytes cross any bus, TSV or bank interface during decode."));
add(H2("3.2 Comparison with other memory-centric designs"));
add(TBL(["Design", "Where the weights are per token", "What moves per token"], [
  ["GPU + HBM", "Read from HBM, across the package to the GPU", "All weights (13.2 GB for Llama-2-7B FP16) + KV cache"],
  ["HBM-PIM / near-bank PIM (e.g. Samsung HBM-PIM, AttAcc-style)", "Read from DRAM rows into compute units next to the banks", "All weights, but over a much shorter, wider path inside the stack"],
  ["Raptor-style logic-on-3D-DRAM (d-Matrix)", "Read from DRAM through a hybrid-bonded vertical interface to logic", "All weights, at ~100 TB/s per card (reported)"],
  ["SkipStack", "Stay in place as conductances in analog crossbars", "Only activations and partial sums; KV cache stays in DRAM, processed near-bank"],
], [2700, 3300, 3638]));
add(P("DRAM-based processing-in-memory shortens the distance weights travel, but DRAM cells cannot compute: every weight must still be read out of a row every token (activating rows costs energy and time). An analog crossbar is different in kind: reading the array **is** the computation."));
add(H2("3.3 The consequences, and the price"));
add(H3("The whole model must fit in the crossbars"));
add(P("Weight-stationary means every prunable weight needs its own cells, all the time. The number of arrays (equation 2 of the project's review notes, computed by `skipstack.workload`) is"));
add(EQ("arrays = layers × Σ_projections ⌈R/m⌉ × ⌈C/m⌉ × S"));
add(P("where R × C is the projection in crossbar orientation, m × m is the array size and S is the number of cells (slices) per weight (section 4.3). For the dense (unpruned) models:"));
add(TBL(["Model", "S", "64×64 arrays", "128×128 arrays", "256×256 arrays"], [
  ["SmolLM2-135M", "8", "207,360", "60,000", "18,720"],
  ["SmolLM2-135M", "16", "414,720", "120,000", "37,440"],
  ["TinyLlama-1.1B", "8", "1,892,352", "473,088", "118,272"],
  ["Llama-2-7B", "8", "12,648,448", "3,162,112", "790,528"],
  ["Llama-2-7B", "16", "25,296,896", "6,324,224", "1,581,056"],
  ["Llama-3.1-8B", "8", "13,631,488", "3,407,872", "851,968"],
], [2400, 900, 2100, 2100, 2138], { alignRight: [1, 2, 3, 4] }));
add(P("S = 8 is INT8 weights at 2 bits per cell with differential encoding; S = 16 is INT8 at 1 bit per cell. For Llama-2-7B at S = 8 that is 790,528 arrays of 256×256 = about **51.8 billion cells** (6.476 B weights × 8). Pruning saves arrays only if whole tiles become empty, which is one of the questions this project measures. Whether that many cells fit in a few compute dies is a key open question (section 10.5)."));
add(H3("Weights cannot be swapped cheaply"));
add(P("Writing ReRAM/PCM is slow, energy-hungry and wears the device out (limited **endurance**). That is fine for weights, which are written once per model load, but not for data that changes every token. This is why the **KV cache lives in DRAM**, not in the crossbars: it is appended every token and read every token. It is also why the design targets inference of a fixed model, not training or frequent model switching."));
add(H3("The energy moves to the periphery"));
add(P("Removing weight movement does not make computing free. The analog column currents must be converted to digital numbers by **ADCs** (analog-to-digital converters), inputs must be driven onto the rows (DACs or bit-serial drivers), and partial results must be shifted and added digitally. In crossbar accelerators these peripherals, ADCs above all, typically dominate energy and area. This is why the project studies how pruning can **skip ADC conversions** and **lower the ADC resolution** (sections 4–5 and 9)."));
add(BREAK());

// 4 ----------------------------------------------------------------- crossbar
add(H1("4. The analog crossbar from first principles"));
add(H2("4.1 The cell: 1T1R"));
add(P("A **1T1R** cell is one access transistor (1T) in series with one resistive memory element (1R). The resistive element (ReRAM: a metal-oxide filament; PCM: a chalcogenide that switches between amorphous and crystalline phases) holds the weight as a conductance. The transistor's gate is driven by the row's select line, so rows can be switched on and off; this blocks sneak currents through unselected cells and is what makes it possible to activate only some rows at a time (the operation unit, section 4.6)."));
add(H2("4.2 Conductance levels and bits per cell"));
add(P("A cell can be programmed to a limited number of reliably distinguishable conductance levels. With **Bc bits per cell** it has 2^Bc levels: Bc = 1 gives 2 levels (off/on), Bc = 2 gives 4 levels. More bits per cell means fewer cells per weight but tighter margins between levels, so more sensitivity to noise and variation. SkipStack's specification allows 1–2 bits per cell (`docs/WORKLOAD.md`)."));
add(H2("4.3 Signed weights and bit-slicing"));
add(P("Conductance is never negative, but weights are. The standard fix is **differential encoding**: each weight uses two cells (or two arrays), W ∝ G+ − G−; positive weights are stored in G+, negative ones in G−, and the two column currents are subtracted (in analog or after conversion)."));
add(P("An INT8 weight has 8 bits, but a cell holds only Bc bits, so the weight is **bit-sliced** across several cells, each holding Bc bits of it; the column results are later combined by shifting and adding. The number of cells per weight is equation 1 of the project:"));
add(EQ("S = ⌈Bw / Bc⌉ × (1 + δ_diff)        δ_diff = 1 with differential encoding"));
add(TBL(["Weight bits Bw", "Bits per cell Bc", "Slices per sign", "S (differential)"], [
  ["8 (INT8, main)", "2", "4", "8"], ["8 (INT8, main)", "1", "8", "16"], ["4 (INT4)", "2", "2", "4"], ["4 (INT4)", "1", "4", "8"],
], [2600, 2300, 2300, 2438], { alignRight: [1, 2, 3] }));
add(H2("4.4 The input side"));
add(P("Inputs (activations) are digital numbers. Two common ways to apply them:"));
add(BUL([
  "**Multi-bit DACs:** convert each input to a voltage level in one step. Fast but costly and more sensitive to non-linearity.",
  "**Bit-serial inputs:** apply the input one bit at a time (0 V or a read voltage) over Bx cycles (8 cycles for INT8 inputs), and combine the cycles by shift-and-add. This is the assumption implied by the project's ADC formula (each input contributes 0 or 1 per cycle).",
]));
add(P("The final output is assembled digitally: y = Σ_input-bits 2^b × Σ_slices 2^(Bc·s) × (positive result − negative result). This **shift-and-add** happens after the ADCs, in the logic die in SkipStack."));
add(H2("4.5 Wordlines, bitlines and the readout chain"));
add(P("Following one array from input to output:"));
add(NUM([
  "**Wordline / row drivers** apply the input bits to the rows (in SkipStack's mapping the rows are the inputs of the layer).",
  "**1T1R cells** at each crosspoint multiply by their conductance; the select transistors decide which rows are active this cycle.",
  "**Bitlines** (columns) sum the currents of the active cells.",
  "**Sample-and-hold (S&H)** circuits capture each column's analog value.",
  "A **column multiplexer** (8:1 in this project's analysis) lets several columns share one ADC, converting them one after another.",
  "The **ADC** converts each held value to a digital number with a resolution of b bits.",
  "**Shift-and-add** units combine input bits, weight slices and the positive/negative arrays; partial sums from different arrays of the same output are accumulated digitally.",
]));
add(H2("4.6 The operation unit (OU)"));
add(P("Real crossbars do not switch on all rows at once. They activate a group of **k rows** per cycle, called an **operation unit (OU)**; this project analyses k ∈ {8, 16, 32, 64}. Reasons:"));
add(BUL([
  "**ADC resolution:** the column sum of k cells needs more ADC bits as k grows (next section); high-resolution ADCs are large and slow.",
  "**IR drop and accuracy:** with many rows on, wire resistance and device variation distort the summed current.",
  "**Sparsity:** smaller OUs make it more likely that all k cells of a column are zero, so the conversion can be skipped.",
]));
add(P("One **ADC conversion** is one (k-row group, column) pair for one input bit. This is the unit the project counts."));
add(H2("4.7 How many ADC bits: the formula, derived"));
add(P("Take one conversion: k rows are active, the input bit on each row is 0 or 1, and each cell stores a value from 0 to 2^Bc − 1 (one slice of one sign). Suppose n of the k cells in this column hold non-zero weights (pruned cells are zero and contribute nothing). The largest possible column sum is n × (2^Bc − 1), and every integer from 0 to that maximum can occur, so there are n(2^Bc − 1) + 1 distinct values. Distinguishing them needs"));
add(EQ("bits(n) = ⌈ log2( n × (2^Bc − 1) + 1 ) ⌉"));
add(P("Worked examples:"));
add(BUL([
  "Dense OU, k = 8, Bc = 1: n = 8, values 0…8 → 9 values → ⌈log2 9⌉ = **4 bits**.",
  "Dense, k = 8, Bc = 2: n = 8, values 0…24 → 25 values → ⌈log2 25⌉ = **5 bits**.",
  "2:4 pruning, k = 8, Bc = 1: exactly n = 4 non-zeros in every 8-row group → 5 values → **3 bits**, for every conversion (with Bc = 2: 13 values → 4 bits).",
  "All k cells pruned (n = 0): the sum is always 0 → the conversion can be **skipped** entirely.",
]));
add(TBL(["OU height k", "Dense bits, Bc = 1", "Dense bits, Bc = 2"], [
  ["8", "4", "5"], ["16", "5", "6"], ["32", "6", "7"], ["64", "7", "8"],
], [3200, 3200, 3238], { alignRight: [1, 2] }));
add(P("**Mask-aware precision.** The pruning mask is known when the weights are programmed, so n is known for every (OU, column) in advance. The hardware could store, per conversion, whether to skip it and how many bits it needs. When several columns share an ADC, the shared ADC must be set to the **worst (largest) n** in its group, which is why the project reports both per-conversion and shared-ADC averages. The principle of setting ADC resolution from the sparsity pattern is published for CNNs (TinyADC and others, section 7.3); what SkipStack adds is the LLM, retraining-free setting."));
add(NOTE("Assumptions implied by this formula (labelled IMPLIED in the architecture report): 1-bit serial inputs; one slice of one sign per conversion; no ADC clipping or partial-sum truncation; ideal devices. Counting n from the mask is conservative: quantized weights with small values could need fewer bits."));
add(H2("4.8 How many conversions per token"));
add(P("A useful derived number (from the formulas above, under the same assumptions): with Bx-bit serial inputs, every weight costs Bx × S / k conversions per token. For dense Llama-2-7B with INT8 inputs and weights, Bc = 2 (S = 8) and k = 8:"));
add(EQ("6.476 × 10^9 weights × 8 input bits × 8 slices / 8 rows ≈ 51.8 × 10^9 ADC conversions per token"));
add(P("(25.9 × 10^9 at k = 16.) This is why ADCs dominate and why skipping conversions and lowering their resolution matter: every percent of skipped conversions is about half a billion conversions per token saved for a 7B model."));
add(H2("4.9 Why ADCs dominate energy and area"));
add(P("As a general rule, an ADC's energy per conversion and its area grow roughly exponentially with resolution (each extra bit roughly doubles the number of levels to resolve), and the conversion rate limits throughput. Two consequences: one fewer bit is a large saving, and a skipped conversion saves everything. The exact energy per bit for SkipStack's ADCs is an **open parameter**, to be quantified with an energy model (section 10)."));
add(H2("4.10 Non-idealities (not modelled yet)"));
add(BUL([
  "**Device-to-device and cycle-to-cycle variation:** programmed conductances differ from their targets.",
  "**Read noise** and **conductance drift** over time (especially in PCM).",
  "**IR drop:** wire resistance lowers the voltage reaching far cells; worse for large arrays and many active rows.",
  "**ADC quantization** of partial sums and possible clipping.",
  "**Limited endurance** and slow, energy-hungry programming.",
]));
add(P("None of these is modelled yet. All perplexities in this guide come from digital FP16 inference with the pruning masks applied. Adding quantization and analog noise models is part of the plan."));
add(BREAK());

// 5 ----------------------------------------------------------------- pruning
add(H1("5. Pruning, and when zeros help a crossbar"));
add(H2("5.1 Masks"));
add(P("Pruning sets chosen weights to zero. The choice is stored as a boolean **keep-mask** with the shape of the weight matrix. SkipStack uses **one-shot** pruning (no retraining): compute a score per weight, keep the highest-scoring ones, evaluate."));
add(H2("5.2 Pruning methods"));
add(BUL([
  "**Magnitude pruning:** score = |W|. Simple, but ignores how large the inputs to each weight are. Used as an ablation.",
  "**Wanda** (Sun et al., to verify): score = |W_ij| × ||X_j||, where ||X_j|| is the L2 norm of input channel j over a calibration set; weights are ranked **within each output row**. Cheap (one forward pass) and close to SparseGPT in quality. The main method here.",
  "**SparseGPT** (Frantar & Alistarh, to verify): prunes and updates the remaining weights using second-order information. Planned.",
  "**OWL** (to verify): non-uniform sparsity per layer, guided by outlier activations. Planned.",
]));
add(H2("5.3 Sparsity patterns"));
add(BUL([
  "**Unstructured:** any weight can be pruned (Wanda ranks per output row). Best accuracy, scattered zeros.",
  "**N:M:** in every group of M consecutive input weights, keep exactly N (2:4, 4:8). Supported by GPU sparse tensor cores.",
  "**Block-B:** prune whole B×B blocks (scored by the mean Wanda metric in the block), ranked across the whole matrix. Crossbar-aligned: a 32×32 block on a 32×32 array frees the array.",
  "**Balanced block (oblockB)**, added in this project: every group of B outputs keeps the same number of input blocks.",
]));
add(H2("5.4 The mapping convention"));
add(P("A PyTorch `nn.Linear` weight has shape [out, in]. On the crossbar the **inputs drive the rows** and the **outputs are read on the columns**, so the crossbar holds Wᵀ with R = in rows and C = out columns. N:M groups run along the input dimension, i.e. along crossbar rows. If the OU height is a multiple of M and groups are aligned, every OU column holds exactly N × (k/M) non-zeros: for 2:4 with k = 8, exactly 4. That is why N:M gives a **deterministic** ADC precision."));
add(H2("5.5 When do zeros help a crossbar?"));
add(P("A crossbar does not process single weights, so a zero only saves something when it lines up with a hardware unit:"));
add(TBL(["Hardware unit", "Saving when it is all zero", "Measured as"], [
  ["m×m tile (array)", "The array need not be built (area, static power)", "empty_tiles"],
  ["Row segment of a tile", "That input need not be driven for that tile", "empty_rowseg"],
  ["(k-row group, column) conversion", "The ADC conversion is skipped", "conv_skip"],
  ["Non-zeros n in a conversion", "Fewer ADC bits needed", "adc_bits per conversion / shared"],
], [2800, 4200, 2638]));
add(P("Scattered zeros at 50 % density almost never fill a whole 8-cell column segment (the chance for a random mask is 0.5^8 ≈ 0.4 %). So the key question of the project is whether pruning masks have **structure** that makes zeros line up, or whether we can create such structure without losing accuracy."));
add(BREAK());

// 6 ----------------------------------------------------------------- architecture
add(H1("6. The SkipStack architecture"));
add(H2("6.1 The dies and their jobs"));
add(TBL(["Component", "Job", "Status"], [
  ["Analog crossbar compute dies (ReRAM/PCM, 1T1R)", "Hold the pruned weights as conductances; compute all projection matrix–vector products in place", "DEFINED (docs/WORKLOAD.md)"],
  ["DRAM dies with near-bank digital compute", "Hold the KV cache; compute attention (q·Kᵀ, softmax·V) next to the banks", "DEFINED"],
  ["Logic die", "Sparse indexing / skip control, routing, accumulation, control", "DEFINED"],
  ["Shift-and-add of slices and input bits", "On the logic die (or at the array periphery)", "IMPLIED"],
  ["Input permutation for reordering", "Re-indexing inputs before they are driven onto rows", "IMPLIED"],
  ["Per-OU skip / precision table", "Stored control data from the mask", "IMPLIED"],
  ["Nonlinear functions (RMSNorm, softmax, SiLU)", "Assumed digital, on the logic die or near-bank", "OPEN"],
  ["Embeddings and lm_head", "Stay dense (not pruned); placement not decided", "DEFINED dense / placement OPEN"],
  ["Die order, number of dies, TSV / hybrid-bond interface", "Proposal: analog dies on top, DRAM below, logic at the base (Raptor puts logic on top of DRAM)", "OPEN"],
  ["Prefill", "On the host, or reported separately", "DEFINED"],
], [3000, 4300, 2338], { size: 17 }));
add(P("**DEFINED** = written in `docs/WORKLOAD.md` or the code. **IMPLIED** = the analysis assumes it but no document states it. **OPEN** = not decided; to be fixed in the architecture / energy-model phase."));
add(H2("6.2 One decode token through one layer"));
add(P("Taking Llama-2-7B (d = 4096) as the example:"));
add(NUM([
  "The hidden vector x (4096 values) sits in the logic die. RMSNorm is applied digitally.",
  "x is quantized (INT8 planned) and sent up to the crossbar dies; for each projection it is permuted with that matrix's row order (the reordering of section 9.3) and driven onto the rows bit-serially.",
  "q, k and v are computed by the q/k/v crossbars: OU by OU, column currents are converted by shared ADCs (conversions with n = 0 are skipped), then shift-and-add combines input bits, slices and signs; partial sums from the 16 row-tiles of a 4096-row matrix (at m = 256) are accumulated in the logic die.",
  "The new k and v (2 × 4096 × 2 bytes = 16 KB per layer in FP16) are written to the KV cache in the DRAM dies.",
  "Attention runs near the DRAM banks: q is broadcast, scores q·Kᵀ are computed against all cached keys, softmax is applied (location OPEN), and the weighted sum of values is formed.",
  "The attention output goes through the o_proj crossbars and is added to x (residual) in the logic die.",
  "RMSNorm, then gate_proj and up_proj on crossbars, SiLU(g)·u in the logic die, down_proj on crossbars, residual add. The result is the next layer's x.",
]));
add(P("Per token, the only data crossing between dies are activations (a few KB per projection), partial sums, and the KV append; no weights."));
add(H2("6.3 Open parameters"));
add(TBL(["Parameter", "Why it matters", "How it will be fixed"], [
  ["ADC type, energy and area per conversion vs bits", "Dominant energy term", "Energy model with a published CIM estimation framework (to be selected)"],
  ["Cell technology, conductance levels, on/off ratio, variation", "Accuracy, Bc", "Device assumptions from literature; sensitivity sweeps"],
  ["Array size m, OU height k, ADC sharing", "Area, ADC bits, skip opportunity", "Design-space exploration with the mask statistics"],
  ["Bits per cell Bc (1 vs 2)", "S, array count, ADC bits", "Must be unified: workload table uses 2, ADC analysis so far uses 1"],
  ["Die count, stacking order, TSV / hybrid-bond bandwidth and energy", "Capacity, inter-die traffic cost", "Architecture model"],
  ["Where nonlinear functions and lm_head run", "Latency, area", "Architecture model"],
  ["Technology node, thermal limits", "Feasibility of 3D stacking", "Literature, thermal estimate"],
], [3200, 2600, 3838], { size: 18 }));
add(BREAK());

// 7 ----------------------------------------------------------------- prior work
add(H1("7. Prior work and positioning"));
add(P("This section summarises the literature review of November 2026 (full text: `docs/SkipStack_Literature_Review.docx`). Four parallel searches covered primary sources (arXiv, publisher and author pages, full PDFs where available): (A) analog CIM for transformers and LLMs, (B) 3D-DRAM / HBM processing-in-memory, (C) sparsity in crossbar CIM, (D) agentic AI inference hardware. “Verified” means read from a primary source; items marked **UNVERIFIED** must be checked before formal citation. A separate non-lawyer patent search is summarised in section 7.5."));
add(H2("7.1 Verdict"));
add(P("No published design (and, per section 7.5, no patent) was found that places **weight-stationary analog NVM crossbar compute dies inside one 3D-DRAM stack together with DRAM dies that hold the KV cache and run attention**, for LLM decode. Every ingredient has prior art: digital compute on 3D-DRAM (Raptor, Tri-Stack-PIM, H²-LLM, Stratum), NVM for weights + DRAM for KV as separate 2.5D chiplets (CHIME, ThAME), analog ReRAM tiers stacked with logic (HeTraX, H3DAtten), and weight-stationary 3D analog NVM for LLMs without a DRAM/KV tier (IBM). The **combination** is new. On the pruning side, crossbar row reordering (GMR, Lin et al., SWS) and mask-aware ADC resolution (TinyADC) are **already published for CNNs**; what is new is applying retraining-free one-shot LLM pruning (Wanda) to analog-crossbar OU/ADC geometry and explaining why it works for LLMs."));
add(H2("7.2 Closest prior work to the architecture (claim C1)"));
add(TBL(["Work (venue)", "What it does", "Analog?", "Weights read per token?", "Integration", "Difference from SkipStack"], [
  ["Raptor, d-Matrix (ISCA 2026; Hot Chips 2026)", "N4P logic die face-to-face bonded on one 3D-DRAM die; ~100 TB/s, 32 GB/card; 4.71× tok/s vs HBM (simulation)", "Digital", "Yes (streamed from DRAM to weight buffers)", "3D logic-on-DRAM", "No NVM, no analog, no pruning"],
  ["Tri-Stack-PIM (ICCAD 2026)", "DRAM die + mature-node buffer die + advanced-node MAC die; attention only", "Digital", "Yes", "3-die hybrid bond + TSV", "All-DRAM storage"],
  ["H²-LLM (ISCA 2025)", "Hybrid-bonded logic-on-DRAM for low-batch edge LLMs", "Digital", "Yes", "3D", "DRAM only"],
  ["Stratum (MICRO 2025)", "Monolithic 3D DRAM + near-memory logic; MoE tiering", "Digital", "Activated experts", "3D + interposer", "DRAM only"],
  ["TokenStack (arXiv 2026)", "HBM4 stack with heterogeneous layers (capacity + PIM for hot KV)", "Digital", "Yes", "3D", "All DRAM"],
  ["HBM-PIM / Aquabolt-XL, Samsung (ISCA 2021)", "SIMD units inside HBM2 dies", "Digital", "Yes", "In-HBM", "Dense, digital"],
  ["AttAcc; NeuPIMs; Duplex; TransPIM; IANUS (ASPLOS'24; ASPLOS'24; MICRO'24; HPCA'22; ASPLOS'24)", "HBM-PIM for attention / low-Op/B work; xPU for FC layers", "Digital", "Yes", "HBM", "Weights stream to the xPU"],
  ["HALO (arXiv 2510.02675; no venue found)", "8T-SRAM analog CiM for prefill; HBM compute-in-DRAM for decode", "Analog (SRAM) + digital", "Decode: yes, from HBM", "2.5D, co-packaged with HBM", "Inverse split; SRAM not NVM; beside, not inside, the stack"],
  ["CHIME (DATE 2026; archive URL, PDF 404)", "M3D RRAM chiplet holds FFN weights; M3D DRAM chiplet holds KV + attention; decode; edge VLMs ≤ 3B", "Digital near-memory (rejects analog for variability)", "Read locally from RRAM", "2.5D UCIe chiplets", "Not analog, not one stack, no pruning"],
  ["ThAME (ESWEEK 2026)", "3D FeFET-NAND (MoE expert weights) hybrid-bonded to a digital systolic base die; HBM-PNM chiplets hold KV and run attention", "Digital (FeFET = storage)", "Yes, locally", "2.5D chiplets on interposer", "Not analog CIM; separate chiplets; MoE only; no pruning"],
  ["ReXpert (arXiv 2608.13962)", "Resident ReRAM pool for MoE expert weights, digital FP8 PEs; GPUs do attention/KV", "Digital", "Locally", "2.5D", "No DRAM stack, not analog"],
  ["HeTraX (ISLPED 2024)", "TSV stack: logic tiers for attention + analog ReRAM crossbar tier (128×128, 2 b/cell, 8-bit ADC) for FFN; 3D-DRAM supplies weights", "Analog", "Yes: FFN weights rewritten into ReRAM every layer", "3D", "Not weight-stationary; encoders; DRAM is not a KV/attention die"],
  ["IBM 3D analog IMC for MoE, Büchel et al. (Nature Computational Science, Jan 2025)", "One MoE expert per 3D NVM analog tier; all weights on-chip and stationary", "Analog", "No", "3D NVM (abstract)", "No DRAM KV / attention tier described"],
  ["H3DAtten (IEEE TVLSI 2023)", "5-tier stack: analog RRAM CIM for linear weights + SRAM digital CIM for attention", "Analog + digital", "No", "3D", "Vision transformers; SRAM, no KV cache"],
  ["M3D-SFP (UNVERIFIED)", "Monolithic 3D analog RRAM (weights) + CFET 2T0C gain cell (attention)", "Analog", "No", "Monolithic 3D", "Prototype scale (128 Kb), generic transformer"],
  ["ReRAM-on-logic LLM accelerator, Dong et al. (ISSCC 2026, 31.1)", "55 nm ReRAM dies bonded on logic, ~8 MB/die, VQ weights, speculative decoding", "Near-memory (analog not indicated)", "Read from ReRAM", "3D", "No DRAM; tiny capacity"],
  ["PRIMAL; HaLoRA; CHIPSMORE (ISCAS 2026; TODAES; arXiv 2026)", "RRAM analog CIM for frozen LLM weights + SRAM for LoRA", "Analog", "No", "2D / chiplets", "No DRAM stack"],
  ["PIM-LLM (arXiv 2025)", "RRAM crossbars for 1-bit LLM projections", "Analog", "No", "2D", "1-bit, no DRAM stack"],
  ["X-Former; ReTransformer (arXiv 2023; ICCAD 2020)", "ReRAM/NVM crossbars for transformers", "Analog", "No", "2D", "Encoders, 2D"],
  ["HPIM; CompAir; Sangam; PIM-AI; Helios; LaMoSys3.5D (arXiv 2025–26)", "DRAM/SRAM PIM hybrids for LLMs", "Digital", "Yes", "Various", "DRAM only"],
  ["High Bandwidth Flash, SanDisk + SK hynix (industry 2025–26)", "HBM-like NAND stack as a weight-capacity tier", "Storage only", "Yes", "3D", "No compute"],
  ["Cambricon-LLM; KVNAND; 3D-NAND PIM (MICRO'24; arXiv'25; ICCD'25)", "Compute in/near flash for LLMs", "Not stated", "In-flash", "–", "Not DRAM-stacked"],
], [1900, 2400, 1000, 1300, 1150, 1888], { size: 15 }));
add(H3("Raptor (d-Matrix)"));
add(P("Raptor bonds an N4P logic die face-to-face onto a single 3D-DRAM die, reaching about 100 TB/s and 32 GB per card. Its headline **4.71× tokens/s over HBM** is a **simulation** result: the same 10-PFLOPS logic was kept and only the memory bandwidth and capacity were changed, for decode at batch 32. So it measures what more memory bandwidth buys a fixed digital accelerator, not a measured chip-to-chip comparison. Raptor describes its dataflow as “weight-stationary”, but in its sense the weights sit in on-die **weight buffers** and are still **streamed from DRAM every step**. In SkipStack, “weight-stationary” means the weights are resident in the compute array itself, with zero weight traffic per token. This difference is the core of SkipStack's architectural claim."));
add(H3("HALO"));
add(P("HALO (Negi, Roy; arXiv 2510.02675, no venue found) uses an 8T-SRAM analog compute-in-memory unit for **prefill** and HBM compute-in-DRAM for **decode**, co-packaged in 2.5D. That is the inverse split from SkipStack: its analog part is SRAM (volatile, not NVM), it sits beside the HBM rather than inside the stack, and decode still reads weights from HBM."));
add(H3("CHIME"));
add(P("CHIME (Chen, …, Rosing; DATE 2026; the archive URL exists but the PDF returned 404, so details come from the arXiv version) places FFN weights in a monolithic-3D RRAM chiplet and the KV cache plus attention in a monolithic-3D DRAM chiplet, for decode of edge vision-language models up to 3B parameters. It is the closest role split to SkipStack, but its compute is **digital near-memory**: it explicitly rejects analog computing because of variability. Its chiplets are separate (2.5D UCIe), not one stack, and there is no pruning co-design."));
add(H3("ThAME"));
add(P("ThAME (Dhingra, Pal, Doppa, Pande; ESWEEK 2026) stores MoE expert weights in 3D FeFET-NAND hybrid-bonded to a digital systolic base die, while HBM processing-near-memory chiplets hold the KV cache and run attention. The FeFET is used as storage, not analog compute; the parts are separate 2.5D chiplets on an interposer; it targets MoE only and does no pruning."));
add(H3("HeTraX"));
add(P("HeTraX (Dhingra, Doppa, Pande; ISLPED 2024) is a TSV stack with logic tiers for attention and an **analog ReRAM crossbar tier** (128×128, 2 bits per cell, 8-bit ADC) for the FFN, the closest analog-3D precedent. But 3D-DRAM supplies the weights and the **FFN weights are rewritten into ReRAM every layer**, so it is not weight-stationary; it targets encoder models, and its DRAM is not a KV-cache / attention die."));
add(H3("IBM 3D analog in-memory computing"));
add(P("Büchel et al. (Nature Computational Science, January 2025) map one mixture-of-experts expert per tier of 3D non-volatile analog memory, with all weights on-chip and stationary: weight-stationary 3D analog NVM for LLMs. No DRAM tier holding the KV cache or running attention is described, and the 3D integration is at an abstract level. SkipStack's difference is integrating such analog dies with the DRAM KV dies and a logic die in one stack, for dense (pruned) decoder models."));
add(H3("Feasibility supports"));
add(P("**Analog Foundation Models** (Büchel et al., NeurIPS 2025) show that hardware-aware training lets Phi-3-mini and Llama-3.2-1B tolerate analog noise; Rasch et al. (Nature Communications 2023) is earlier support for analog accuracy; Leroux et al. (Nature Computational Science 2025) compute attention in analog gain cells, complementary to SkipStack's DRAM-side attention."));
add(H2("7.3 Prior work on the pruning side (claims C2–C5)"));
add(TBL(["Work", "Venue", "What it does", "Overlap with SkipStack"], [
  ["Sparse ReRAM Engine (SRE; Yang et al.)", "ISCA 2019", "OU-based execution; OU-row/column weight compression; skips zero inputs", "Origin of OU skipping (we assume it)"],
  ["GMR (Mikhailenko, Nakamoto, Feinberg, Ipek)", "IEEE CAL 2020", "Sorts crossbar rows then columns by density (per crossbar block) to create all-zero crossbars; zero accuracy loss; CNNs; −28 % energy at 64×64", "**Same mechanism as our reordering**"],
  ["Lin, Zhu, Wang, Xie", "ASP-DAC 2019", "k-means on zero patterns of columns to eliminate all-zero crossbars", "Reordering by zero-pattern clustering"],
  ["SWS (Farias, Kung)", "ISCAS 2025", "Sorts crossbar rows by magnitude for unstructured-sparse ViT/BERT/GPT-2; −89.5 % ADC energy on sparse BERT", "Closest LLM-adjacent reordering work"],
  ["RePIM (Tsai et al.)", "DAC 2021", "Reported: row reordering for all-zero OU columns (mechanism UNVERIFIED)", "OU-level reordering"],
  ["TinyADC (Yuan et al.)", "DATE 2021", "Fixes non-zeros per crossbar column (ADMM retraining) → lower ADC resolution, same log formula", "**Mask-aware ADC principle**"],
  ["Ibrayev, Garg, Chakraborty, Roy", "arXiv 2024", "Column-balanced power-of-2 sparsity; shared-ADC precision set by the least-sparse column", "Mask-aware shared ADC"],
  ["Xue et al.", "DATE 2023", "≤ n non-zeros per bitline per array → 2–3-bit ADC", "Mask-aware ADC"],
  ["PIM-Prune; ReaLPrune; Liang et al.; ReCom; APQ; CRIMP; SME; TraNNsformer", "DAC'20; arXiv/TETC; IEEE Access'18; DATE'18; TPDS'23; TECS'23; arXiv'21; ICCAD'17", "Crossbar-aware pruning for CNNs (all retrained)", "Crossbar-aware pruning is mature for CNNs"],
  ["Channel Permutations for N:M (Pool, Yu); RIA; PermLLM", "NeurIPS 2021; ICLR 2024; NeurIPS 2025", "Permute input channels, then prune N:M", "Fixes our “reordering breaks N:M” caution: permute first, then prune"],
  ["FlexCiM / FLOW", "arXiv 2025", "LLM N:M sparsity on a digital CIM macro", "LLM sparsity on CIM, but no ADC"],
  ["Block-diagonal sparse LLMs on CIM (de Lima et al.)", "CCMCC 2025", "Mapping structured sparse LLMs on CIM", "Structured, fine-tuned"],
  ["HyFlexPIM", "ISCA 2025", "SVD-based compression co-designed with SLC/MLC RRAM", "Compression + RRAM precision, not pruning"],
], [2300, 1500, 3500, 2338], { size: 16 }));
add(P("**Reordering and mask-aware ADC resolution are prior art for CNNs.** GMR sorts crossbar rows and columns by density to create all-zero crossbars, Lin et al. cluster columns by zero pattern, and SWS sorts rows of sparse transformers (ViT, BERT, GPT-2) to cut ADC energy; RePIM reportedly reorders rows for all-zero OU columns (UNVERIFIED). TinyADC, Xue et al. and Ibrayev et al. constrain the number of non-zeros per column to lower the ADC resolution, using retraining or constrained sparsity. SkipStack's row sort is GMR-style density sorting, and its ADC formula is the same logarithmic rule."));
add(P("**What is new for LLMs:** (1) retraining-free one-shot LLM masks (Wanda) are statistically indistinguishable from random masks at crossbar scale in their natural order, measured against a null model; (2) Wanda's activation-norm term explains why density sorting nevertheless works (it makes input-channel densities uneven), counted in OU-level ADC conversions; (3) hardware-standard 2:4 masks from a one-shot pruner already satisfy the TinyADC-style guarantee without retraining, and the conflict between N:M and reordering is resolved by permute-then-prune (Pool & Yu)."));
add(H2("7.4 Verdicts on the claims"));
add(TBL(["Claim", "Verdict"], [
  ["C1: architecture (weight-stationary analog NVM crossbar dies in one 3D-DRAM stack with KV/attention DRAM dies and a logic die)", "Novel as a combination; no published design found. Every ingredient has prior art (section 7.2)."],
  ["C2: one-shot LLM pruning co-designed with analog-crossbar OU/ADC geometry", "Novel as a combination."],
  ["C3: reordering", "Mechanism anticipated (GMR, Lin, SWS). New: LLM masks ≈ random at crossbar scale; the activation-norm explanation; gains counted in OU ADC conversions."],
  ["C4: mask-aware ADC resolution", "Principle anticipated (TinyADC). New: standard 2:4 masks from one-shot pruners satisfy it without retraining; the N:M/reordering conflict is resolved by permute-then-prune."],
  ["C5: i.i.d. null model", "Not found in the crossbar literature; a modest, methodological contribution."],
], [4300, 5338], { size: 18 }));
add(P("The list of what **not** to claim is in section 1."));
add(H2("7.5 Patent search"));
add(P("November 2026; a non-lawyer search, **not legal advice**. Method: keyword web search plus reading each patent's abstract and claims on Google Patents (EP filings on the EPO server). Google Patents' query endpoint, Espacenet, Patentscope, CNIPA and USPTO full text were not reachable, and applications filed after about May 2025 are not yet published."));
add(P("**Verdict.** No patent or application found claims or discloses SkipStack's main combination: analog NVM crossbar compute dies + DRAM dies holding the KV cache and running attention near-bank + a logic die, in one stack, for LLM decode. The hardware skeleton is close to two granted patents (Micron, Samsung), and each half of the system is well covered separately."));
add(TBL(["Patent", "Assignee, status", "What it covers", "Closeness"], [
  ["US11989141B2 / US12639236B2", "Micron; granted 2024 / 2026 (priority 2019)", "Controller die + memory-die stack + “neuromorphic layers”; dependent claims: DRAM dies (cl. 7), PCM (cl. 8), memristor (cl. 9), TSVs; weights programmed into the layers", "**Closest skeleton**; no LLM, KV, attention or ADC control; '236 drops DRAM from the independent claims"],
  ["US11531871B2", "Samsung; granted 2022", "Logic die + TSV-stacked neuromorphic core dies (memristor synapses, ADC) + a memory core die storing results", "Close skeleton; not transformers/KV; the logic die supplies the weights"],
  ["US11410026B2", "Samsung; granted 2022", "Synaptic cores in HBM core dies + logic die (DRAM/PCM/ReRAM/MRAM listed)", "NVM compute inside HBM dies; no separate KV DRAM dies"],
  ["US20250203881A1 (+ EP4571746/497/527)", "Hangzhou Zhicun (WitMem); pending", "Analog CIM chips + separate ADC/DAC peripheral chip + interposer; DRAM optional", "Analog CIM + logic + optional DRAM in a package; not LLM/KV"],
  ["US12648157B2; WO2024057114A1; US20250217440A1", "IBM; granted 2026; ceased / pending", "DRAM + NVM + logic regions on HBM dies; 3D analog resistive tiers, one MoE expert per tier", "NVM as storage in HBM; analog 3D NVM without DRAM/KV"],
  ["US20260056891A1 (family US12353985B2)", "d-Matrix; pending", "Stacked digital SRAM in-memory-compute chiplets + memory (Raptor-style); LLM, KV in LPDDR", "Digital"],
  ["US20250292066A1", "SK hynix; pending", "PIM devices storing K/V and computing multi-head attention", "The “KV + attention in DRAM PIM” half"],
  ["US11544540B2", "HPE; granted 2023", "Pruned crossbar columns → sense amps / ADCs powered off", "Prior art: pruning-driven ADC skipping"],
  ["US12288142B2", "Qualcomm; granted 2025", "Re-sequence weights by sparsity and inputs to match (SRAM CIM)", "Prior art: row / input permutation"],
  ["US11929141B2", "Purdue; granted 2024", "Sparsity selects ADC precision (sub-ADCs)", "Prior art: sparsity-set ADC precision"],
  ["CN121352033A", "Iluvatar CoreX; published (filed Dec 2025)", "RRAM in-memory-computing server for MoE experts; attention/routing on a GPU client", "Near miss: no DRAM layer, not stacked (Baidu Baike listing; claims not read)"],
  ["No number found", "Northern Integrated Circuit Technology Innovation Center (2025); **UNVERIFIED**", "Reported only by a PatSnap blog: 3D heterogeneous CIM with a DRAM-PIM top layer for self-attention and RRAM-CIM expert arrays below, for MoE transformers", "**Potentially the closest**; must be located on CNIPA before publication"],
], [2200, 2000, 3300, 2138], { size: 16 }));
add(P("The full table (including further digital-PIM, NVM-as-storage and analog-NVM-stack patents) is in the literature review document."));
add(P("**Implications.**"));
add(NUM([
  "The novelty claim stands “to our knowledge”, worded as “no published paper or patent found”, not “first”.",
  "A patentable claim would rest on the **system integration for decode**: KV cache and attention on near-bank DRAM, analog NVM crossbar weights, and mask-derived ADC skip / precision control on the logic die; not on any single element.",
  "The secondary pruning features (ADC skipping, permutation, sparsity-set ADC bits) are covered by the HPE, Qualcomm and Purdue patents.",
  "Before any filing or publication: locate the Northern IC CN filing; search CNIPA / Espacenet by CPC (G06N3/065 with H01L25/0657 or H10B80); check the forward citations of Micron '141 and Samsung '871; get a patent attorney's freedom-to-operate review.",
]));
add(BREAK());

// 8 ----------------------------------------------------------------- methods
add(H1("8. Methodology and code"));
add(P("The code lives in `skipstack/` and runs with the project's Python virtual environment (`.venv/bin/python`). Each module is a command-line tool."));
add(H2("8.1 workload.py: shapes and decode cost"));
add(P("Defines the five models (hidden size, layers, heads, KV heads, vocabulary) and computes per-layer crossbar shapes, prunable parameter counts, decode cost per token (GMAC, weight GB, KV MB appended, KV GB read), the GPU bandwidth bound and dense array counts (equations 1 and 2)."));
add(CODE(["python -m skipstack.workload [--ctx 4096] [--wbits 8] [--cell-bits 2] [--single-ended] [--hbm-tbps 3.35]"]));
add(H2("8.2 prune.py: layer-streamed pruning and perplexity"));
add(P("Loads only **one decoder layer at a time** from the safetensors checkpoint (other layers stay on PyTorch's `meta` device and use no memory), so even Llama-2-7B can be pruned and evaluated on a 16 GB laptop by design (the 7B run has not been done yet). Steps:"));
add(NUM([
  "Run the calibration samples (128 sequences × 2048 tokens) up to layer 0 and capture its inputs.",
  "For each layer: load it; run the calibration inputs through it with hooks that accumulate the squared input of every linear layer per input channel (for Wanda's ||X_j||); compute the score; build the keep-mask for the chosen pattern; zero the pruned weights; save the mask (bit-packed) and the input norms; pass the inputs through the **pruned** layer to get the next layer's inputs; unload the layer.",
  "Evaluate WikiText-2 test perplexity with the masks applied, again one layer at a time.",
]));
add(P("Patterns: `unstructured`, `N:M` (e.g. `2:4`), `blockB` (e.g. `block32`), `oblockB` (balanced block). Option `--dense-layers 0` keeps listed layers unpruned (they get all-ones masks so the hardware statistics still count them as dense)."));
add(CODE([
  "python -m skipstack.prune prune --model smollm2-135m --pattern unstructured --sparsity 0.5 --calib wikitext --eval",
  "python -m skipstack.prune prune --model smollm2-135m --pattern block32 --sparsity 0.3 --dense-layers 0 --eval",
  "python -m skipstack.prune eval  --model smollm2-135m --masks runs/<run>",
]));
add(P("Each run writes `runs/<model>_<method>_<pattern>/` with `masks/layer_XXX.npz` and `meta.json` (configuration, achieved sparsity per projection, perplexity). On the Apple-silicon laptop (MPS) a SmolLM2 prune takes about 110–130 s and a full evaluation about 1 minute."));
add(H2("8.3 tilestats.py: crossbar statistics, and the null model"));
add(P("Transposes every mask to crossbar orientation, cuts it into m×m tiles (m ∈ {32, 64, 128, 256}) and k-row OUs (k ∈ {8, 16, 32, 64}), and counts: empty tiles, empty row and column segments, skippable conversions, and ADC bits per conversion (mask-aware) and per shared-ADC group (8 columns, worst column sets the precision). It also reports the density imbalance across rows and columns (coefficient of variation, CV)."));
add(P("**The null model.** `--random` replaces every mask with an i.i.d. random mask of the same shape and density. If a real mask's statistic equals the random one's, the saving comes from density alone, not from structure. This comparison is the project's main methodological tool."));
add(CODE(["python -m skipstack.tilestats runs/<run>            # real masks -> tilestats.json", "python -m skipstack.tilestats runs/<run> --random   # null model -> tilestats_random.json"]));
add(H2("8.4 reorder.py: function-preserving reordering"));
add(P("Permuting the rows of a crossbar is the same as feeding the input vector in a different order; permuting columns is the same as re-indexing the outputs when they are accumulated. Neither changes the result of the layer, so **accuracy is exactly unchanged**; only the crossbar statistics change. Methods: `none`, `rowsort` (rows sorted by number of non-zeros), `greedy` (rows clustered k at a time so each group's non-zero columns overlap as much as possible; each zero column of a group is a skipped conversion), `greedy+colsort` (also sorts columns). Tested first on a synthetic mask with hidden structure, where greedy recovered the ideal skip fraction (0.745)."));
add(CODE(["python -m skipstack.reorder runs/<run> [--random] [--k 8] [--m 128]"]));
add(H2("8.5 sensitivity.py, summary.py and the sweep script"));
add(BUL([
  "`sensitivity.py` applies a run's masks to **one projection type or one layer at a time** and measures perplexity on a short slice of WikiText-2 (16 windows), to locate where a mask does damage.",
  "`summary.py` collects all runs into one table (`runs/summary.csv`).",
  "`scripts/smollm2_sweep.sh` runs the whole SmolLM2 experiment matrix (prune → evaluate → real and random tile statistics) and skips runs that are already done.",
]));
add(H2("8.6 Two bugs found and fixed"));
add(BUL([
  "**Calibration loop never ended:** with WikiText calibration the loader waited for a single text line of over 2048 tokens, but the longest training line is about 900 tokens. Fixed by sampling 2048-token windows from the concatenated training split (as the Wanda and SparseGPT reference code do).",
  "**Padding counted as zeros:** SmolLM2's dimensions (576, 192, 1536) are not multiples of 128 or 256, so padded rows and columns were counted as empty segments and skippable conversions, inflating the skip fraction to 14 % / 31 %. Fixed by excluding padding.",
]));
add(H2("8.7 Experimental setup used so far"));
add(BUL([
  "Model: SmolLM2-135M (FP16, Apple-silicon GPU via MPS).",
  "Calibration: 128 random 2048-token windows of WikiText-2 train, seed 0. (The Wanda standard is C4; planned for larger models. WikiText calibration is in-domain and may flatter perplexity slightly.)",
  "Evaluation: WikiText-2 test perplexity over all 148 windows of 2048 tokens. Dense: **15.42**.",
  "ADC statistics: Bc = 1, 8 columns per shared ADC, tables at m = 128 and k = 8 unless stated.",
]));
add(BREAK());

// 9 ----------------------------------------------------------------- results
add(H1("9. Results in full"));
add(H2("9.1 How to read perplexity"));
add(P("Perplexity (PPL) is the exponential of the average negative log-likelihood per token: lower is better. Dense SmolLM2 is 15.42. A few points higher is a usable model; hundreds means badly damaged; above roughly 10^4 the model produces garbage, and differences between such values are not meaningful."));
add(H2("9.2 All runs"));
add(P("Columns: sparsity achieved; perplexity; row-density CV; fraction of empty 32×32 tiles; fraction of skippable conversions (m = 128, k = 8) for the real and random masks, and after greedy reordering; shared-ADC bits (k = 8) real and random."));
add(TBL(["Run", "Spars.", "PPL", "Row CV", "Empty 32²", "Skip", "Skip rnd", "Skip reord.", "Skip reord. rnd", "Bits", "Bits rnd"],
  summary.map((r) => [short(r.run), f2(r.sparsity), ppl(r.ppl), f3(r.rowCV_real), f3(r.empty_tile_m32_real), f3(r.skip_k8_real),
    f3(r.skip_k8_null), f3(r.skip_k8_greedy_real), f3(r.skip_k8_greedy_null), f2(r.bits_grp_k8_real), f2(r.bits_grp_k8_null)]),
  [2338, 620, 1000, 640, 700, 640, 680, 720, 780, 760, 760], { size: 15, alignRight: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10] }));
add(H2("9.3 Accuracy vs sparsity"));
add(TBL(["Wanda unstructured", "30 %", "40 %", "50 %", "60 %", "70 %", "80 %", "90 %"], [
  ["Perplexity", ...[30, 40, 50, 60, 70, 80, 90].map((s) => ppl(summary.find((r) => r.run === U(s)).ppl))],
], [1838, 1100, 1100, 1100, 1100, 1100, 1100, 1200], { alignRight: [1, 2, 3, 4, 5, 6, 7] }));
add(P("Magnitude pruning at 50 % gives 568.31 vs Wanda's 33.94: the activation term matters a lot. Keeping layer 0 dense improves Wanda 50 % from 33.94 to 29.88 (but overall sparsity drops to 48.3 %, so this is not yet a like-for-like comparison). SmolLM2 is small and collapses beyond 60 %; larger models tolerate more sparsity, which is why the next step is TinyLlama and Llama-2-7B."));
add(H2("9.4 RQ1: in natural order, real masks look random"));
{
  const rows = [30, 40, 50, 60, 70, 80, 90].map((s) => {
    const a = ts(U(s)).m128, b = ts(U(s), true).m128;
    return [`${s} %`, pct(ts(U(s)).m32.empty_tiles), pct(a.k8.conv_skip), pct(b.k8.conv_skip), pct(a.k16.conv_skip), pct(b.k16.conv_skip),
      f2(a.k8.adc_bits_mask_per_conv), f2(b.k8.adc_bits_mask_per_conv), f2(a.k8.adc_bits_mask_shared_group), f2(b.k8.adc_bits_mask_shared_group)];
  });
  add(TBL(["Sparsity", "Empty 32² tiles", "Skip k8", "Skip k8 rnd", "Skip k16", "Skip k16 rnd", "Bits/conv", "Bits/conv rnd", "Bits shared", "Bits shared rnd"],
    rows, [900, 1000, 860, 960, 860, 960, 960, 1038, 1000, 1100], { size: 16, alignRight: [1, 2, 3, 4, 5, 6, 7, 8, 9] }));
}
add(P("At every sparsity the real masks match the random masks: no empty tiles at all (even at 90 %), and almost identical skip fractions and per-conversion ADC bits. The mask-aware reduction from 4 to 2.60 bits per conversion at 50 % is therefore a **density effect**, not structure. The only visible difference is the shared-ADC precision at high sparsity (1.61 vs 1.85 bits at 90 %)."));
add(P("**Interpretation:** plain unstructured Wanda masks give the crossbar almost nothing beyond what any mask of the same density would."));
add(H2("9.5 RQ2: reordering reveals hidden structure"));
add(P("**Framing.** Reordering crossbar rows by density is not new: GMR (IEEE CAL 2020) does it for CNNs, and SWS (ISCAS 2025) sorts rows of sparse transformers (section 7.3). SkipStack applies GMR-style density sorting to LLM masks. The new part is what it shows for LLMs: one-shot Wanda masks look random at crossbar scale in their natural order (section 9.4), and Wanda's activation term explains why sorting still recovers skippable conversions."));
{
  const rows = [];
  for (const s of [50, 60, 70, 80, 90]) {
    const r = ro(U(s)), n = ro(U(s), true);
    rows.push([`${s} %`, pct(r.none.all.m128.k16.conv_skip), pct(r.rowsort.all.m128.k16.conv_skip), pct(r.greedy.all.m128.k16.conv_skip),
      pct(n.greedy.all.m128.k16.conv_skip), pct(r.rowsort.all.m32.empty_tiles), pct(r.greedy.all.m32.empty_tiles), pct(n.greedy.all.m32.empty_tiles)]);
  }
  add(TBL(["Sparsity", "Skip k16, none", "Skip k16, rowsort", "Skip k16, greedy", "Skip k16, greedy rnd", "Empty 32², rowsort", "Empty 32², greedy", "Empty 32², greedy rnd"],
    rows, [1000, 1150, 1200, 1200, 1250, 1250, 1250, 1338], { size: 16, alignRight: [1, 2, 3, 4, 5, 6, 7] }));
}
add(P("After reordering, real masks pull far ahead of random ones as sparsity grows: at 80 %, 25.0 % vs 5.3 % of 16-row conversions are skippable; at 90 %, 59.4 % vs 23.8 %, and 35.7 % vs 0 % of 32×32 tiles become empty (i.e. those arrays need not exist). At 50 % the gain is small (k = 8: 0.5 % → 3.1 % real vs 2.4 % random) because almost every group of rows covers almost every column."));
add(P("**Simple sorting is enough.** Sorting rows by density gets within about one percentage point of greedy clustering. One sort per matrix is cheap; since the imbalance comes from activation norms, the order could probably be computed from calibration data alone (not tested yet)."));
add(P("**Cause.** The structure is uneven density across crossbar rows (input channels). Wanda's score multiplies |W| by the input-channel norm, so channels with small activations lose most of their weights. Row-density CV grows with sparsity (Wanda: 0.101 at 30 %, 0.204 at 50 %, 0.525 at 70 %, 0.867 at 80 %, 1.549 at 90 %), and magnitude pruning at 50 % has half of Wanda's imbalance (0.106 vs 0.204). Column-density CV is exactly 0 for Wanda because it ranks within each output row, so every column keeps the same number of weights; column sorting therefore does nothing."));
add(P("**Caveat.** SmolLM2 is already broken at the sparsities where the gains appear (70 %: perplexity 1,353.64). Showing the gains at usable accuracy needs a larger model."));
add(H2("9.6 ADC precision results"));
add(P("**Framing.** Setting ADC resolution from the sparsity pattern is published for CNNs (TinyADC, DATE 2021; Xue et al., DATE 2023; Ibrayev et al., 2024), using retraining or constrained sparsity. The SkipStack result is that standard 2:4 masks from a one-shot pruner give the same kind of guarantee **without retraining**."));
add(BUL([
  "**2:4 is deterministic:** exactly 3.00 bits for every conversion at k = 8, Bc = 1 (dense 4), zero spread; at Bc = 2, exactly 4 (dense 5). A random mask of the same density averages 2.60 bits per conversion but needs 3.03 with an 8-column shared ADC, so for shared ADCs 2:4 is at least as good and fully predictable.",
  "**Reordering breaks the N:M guarantee, but this is fixable:** permuting the rows of finished 2:4 masks raises the shared-ADC precision from 3.00 to 3.07 bits. The fix is known: **permute first, then prune** N:M in the permuted order (Channel Permutations for N:M sparsity, Pool & Yu, NeurIPS 2021; also RIA, PermLLM). Not yet tested here.",
  "**Reordering lowers ADC precision at high sparsity:** at 90 %, rowsort lowers the shared-ADC precision from 1.61 to 1.09 bits (random masks: 1.85). At 30 % it is very slightly worse (3.38 → 3.40).",
  "**Bits per cell matters:** at Bc = 2, unstructured 50 % needs 3.95 bits per conversion and 4.68 shared (vs 2.60 / 3.03 at Bc = 1), about one bit more. The workload table assumes Bc = 2 while these ADC statistics use Bc = 1; this must be unified.",
]));
add(H2("9.7 Block pruning collapses, and why"));
{
  const g = (n) => summary.find((r) => r.run === "smollm2-135m_wanda_" + n);
  add(TBL(["Pattern", "All layers pruned", "Layer 0 kept dense"], [
    ["Unstructured 50 %", ppl(g("unstructured_s50").ppl), ppl(g("unstructured_s50_dense0").ppl)],
    ["Block-32, 30 %", ppl(g("block32_s30").ppl), ppl(g("block32_s30_dense0").ppl)],
    ["Block-32, 50 %", ppl(g("block32_s50").ppl), ppl(g("block32_s50_dense0").ppl)],
    ["Block-16, 50 %", ppl(g("block16_s50").ppl), ppl(g("block16_s50_dense0").ppl)],
    ["Balanced block-32, 50 %", ppl(g("oblock32_s50").ppl), ppl(g("oblock32_s50_dense0").ppl)],
    ["Balanced block-32, 30 %", ppl(g("oblock32_s30").ppl), "–"],
    ["Balanced block-16, 50 %", ppl(g("oblock16_s50").ppl), "–"],
  ], [3600, 3000, 3038], { alignRight: [1, 2] }));
}
add(P("Block pruning gives real hardware savings (block-32 at 50 %: 50 % of 32×32 tiles empty, 50 % of conversions skipped, 2.00 bits per conversion) but destroys accuracy at every setting tried. Every block result is above 10^3 and most above 10^4, i.e. collapsed; differences among them (for example balanced block-32 getting “worse” with layer 0 dense) are noise between broken models."));
add(H3("Diagnosis"));
add(NUM([
  "**Hypothesis 1: global ranking strips whole channels.** The balanced variant (equal blocks per output group) was built to prevent this. It did not help (1,101,034 vs 1,017,533 at 50 %). Ruled out as the main cause.",
  "**Hypothesis 2: critical outlier weights (“super weights”) are pruned inside unimportant blocks.** Global block-32 at 30 % keeps all twelve largest weights by magnitude and by Wanda score, yet collapses. Ruled out as the main cause. (A check in FP32 gave the same collapse, so it is not a numerical-precision artefact; the block masks do remove whole input channels, about 34 % in o_proj and down_proj.)",
  "**Sensitivity analysis (block-32, 30 %, 16 evaluation windows, dense 14.71):** applying the masks to one layer at a time shows that **layer 0 alone** raises perplexity to 277.16, layer 29 to 26.17, and every other layer stays between 15.54 and 19.63. By projection type, no single type is catastrophic on its own (worst: gate_proj 142.03). The collapse (24,608 with all masks on this slice) comes from one very sensitive first layer plus moderate damage compounding across all layers.",
  "**Keeping layer 0 dense** helps a lot (block-32 30 %: 32,707 → 2,494) but does not rescue block pruning.",
]));
{
  const rows = Object.entries(sens.by_projection).map(([k, v]) => [k.split(".").pop(), f2(v)]);
  add(TBL(["Only this projection pruned (block-32, 30 %)", "Perplexity (16 windows)"], rows, [5600, 4038], { alignRight: [1] }));
}
add(P("**Conclusion for SmolLM2:** tile-sized blocks are too coarse. Finer, OU-shaped pruning (k rows × 1 column, exactly the unit a skipped conversion needs) and reorder-then-prune are the next experiments."));
add(BREAK());

// 10 ---------------------------------------------------------------- plan
add(H1("10. What is left, and how to prove SkipStack beats HBM"));
add(H2("10.1 Work items"));
add(TBL(["Item", "Status"], [
  ["Workload model (shapes, decode cost, array counts)", "Done"],
  ["Layer-streamed pruning pipeline (Wanda, magnitude; unstructured, N:M, block, balanced block; dense layers)", "Done"],
  ["Tile / OU / ADC statistics with random-mask null model", "Done"],
  ["Function-preserving reordering analysis", "Done"],
  ["Sensitivity analysis", "Done"],
  ["SmolLM2-135M experiment matrix (20 runs)", "Done"],
  ["Reports and slides", "Done"],
  ["OU-shaped (k×1) pruning; reorder-then-prune", "Next"],
  ["TinyLlama-1.1B, Qwen2.5-1.5B; then Llama-2-7B with C4 calibration, checked against Wanda's published numbers", "Left"],
  ["SparseGPT, OWL (non-uniform per-layer sparsity)", "Left"],
  ["INT8 / INT4 quantization; one consistent Bc", "Left"],
  ["Analog non-idealities (noise, variation, IR drop, ADC quantization)", "Left"],
  ["Architecture / energy / latency / area model (ADC, DAC, arrays, TSV, DRAM KV, logic)", "Left"],
  ["Baseline comparisons", "Left"],
  ["Literature review, novelty assessment, non-lawyer patent search", "Done"],
], [7638, 2000], { size: 18 }));
add(H2("10.2 Planned phases"));
add(NUM([
  "**OU-shaped pruning and reorder-then-prune** on SmolLM2 and TinyLlama: prune in k×1 units after sorting rows by activation norm, and check whether accuracy survives where the hardware savings appear.",
  "**Scale up** to Llama-2-7B with C4 calibration; reproduce Wanda's published 50 % result as a correctness check.",
  "**Quantization** (INT8 main, INT4) and a single Bc for every number.",
  "**Energy and area model:** choose and calibrate a published CIM estimation framework; build the stack model (crossbar dies, DRAM KV dies, logic die, vertical interface).",
  "**Non-idealities:** noise and variation models and their effect on perplexity.",
  "**Baselines and write-up**; before any filing or publication, the patent follow-ups in section 7.5 and a patent attorney's freedom-to-operate review.",
]));
add(H2("10.3 How to prove SkipStack is better than HBM-based systems"));
add(P("**Baselines.**"));
add(NUM([
  "GPU + HBM3 (H100-class, 3.35 TB/s): the roofline numbers of section 2.3 and, ideally, measured numbers.",
  "HBM-PIM-style digital near-bank compute.",
  "A Raptor-style logic-on-3D-DRAM design (using its reported numbers as a reference point).",
  "The same SkipStack stack **without pruning** (dense analog CIM), to isolate what pruning, skipping and reordering contribute.",
]));
add(P("**Metrics.** Tokens per second, energy per token (J/token), tokens/s per mm² and per watt, reported together with perplexity."));
add(P("**Conditions.** Iso-accuracy (perplexity within an agreed tolerance of dense, e.g. matching Wanda's published 50 % quality on Llama-2-7B) and iso-area or iso-capacity, at batch 1–8 and context 2K / 4K."));
add(P("**The analytical argument to confirm.** Per token, the weight traffic across the memory interface goes from 13.2 GB (Llama-2-7B, FP16) to zero. What remains is KV traffic (0.524 MB appended per token; about 2.15 GB read at 4K context), handled near the DRAM banks, plus the analog compute cost, mainly ADC conversions (about 51.8 × 10^9 per token dense at k = 8, S = 8), which pruning, skipping and reordering reduce."));
add(P("**Results needed.** (1) An energy breakdown per token showing ADC energy after mask-aware skipping and precision scaling; (2) J/token and tokens/s better than baselines 1–3 at iso-accuracy on Llama-2-7B; (3) area and capacity showing the pruned model fits; (4) sensitivity of the conclusions to ADC energy and device assumptions. The target margins are to be agreed with the supervisor."));
add(H2("10.4 Future work: making SkipStack agentic"));
add(P("“Agentic” workloads are LLMs acting as agents: multi-step reasoning, tool calls (search, code execution, APIs), and long-lived sessions whose context persists across turns. The literature (review section 5) suggests they suit SkipStack's decode focus, with new demands on the KV side."));
add(H3("What the workload studies find"));
add(TBL(["Work", "Venue", "Finding relevant to hardware"], [
  ["Agentic AI Workload Characteristics (Yuan, Nayak, Kundu, Talati)", "IISWC 2026", "With context caching, agentic serving becomes decode-dominated and depends on long-lived KV state"],
  ["The Cost of Dynamic Reasoning (Kim, Shin, Chung, Rhu)", "HPCA 2026", "First system-level characterization of agents; high infrastructure/power cost"],
  ["AgentSysBench (Chang et al.)", "arXiv 2026", "Sessions hold idle state for minutes to hours; state offload cuts memory 4.6×"],
  ["Sutradhara (Biswas et al.); CPU-centric agentic AI (Raj et al.)", "arXiv 2026", "Tool calls are a large share of latency (30–85 % / up to 90.6 %)"],
  ["Memory-centric KV-cache servers (Kiyawat, Skadron)", "HotInfra 2026", "75–95 % KV reuse in multi-agent workloads; decode ~0.5 ops/byte"],
  ["Continuum; TokenCake; KVFlow; CacheWise", "arXiv 2026; EuroSys'27; NeurIPS 2025; arXiv 2026", "KV pinning with TTL across tool calls; agent-aware prefix caching and eviction"],
  ["PLENA", "ISCA 2026", "Long-context agentic inference hits bandwidth and capacity walls"],
  ["SpecPIM; SuffixDecoding", "ASPLOS 2024; NeurIPS 2025", "Speculative decoding on PIM; agent outputs are repetitive (suffix drafting)"],
  ["PRIMAL; HaLoRA", "ISCAS 2026; TODAES", "Frozen weights in RRAM + LoRA adapters in SRAM; adapter swap instead of rewrite"],
  ["ChatNeuroSim (Lee, Yu); Beacon; LLM-DSE", "arXiv 2026; arXiv 2026; arXiv 2025", "LLM agents driving CIM / accelerator design-space exploration"],
], [3300, 1900, 4438], { size: 17 }));
add(H3("Six directions for SkipStack"));
add(NUM([
  "**Frozen base model in the crossbars + per-tool LoRA adapters in digital memory**, so the ReRAM is never rewritten (as in PRIMAL and HaLoRA).",
  "**Agent-session KV persistence and shared-prefix storage in the DRAM dies**, pinned across tool calls (Continuum, TokenCake, KVFlow, CacheWise; Kiyawat & Skadron report 75–95 % KV reuse).",
  "**Interleave many low-batch agent sessions** through the weight-stationary crossbars while other sessions wait on tool calls (tool calls are 30–85 % of latency per Sutradhara, up to 90.6 % per Raj et al.; idle session state per AgentSysBench).",
  "**On-stack speculative decoding:** a draft model in spare crossbars, and suffix drafting for repetitive tool-call JSON (SpecPIM, SuffixDecoding).",
  "**Specialist small models or MoE experts on separate crossbar dies** (compare IBM's one-expert-per-tier mapping).",
  "**Agent-in-the-loop design-space exploration** of tile size, OU height, ADC bits and sparsity, driven by agentic traces (ChatNeuroSim, Beacon, LLM-DSE).",
]));
add(P("**Gap:** no published work runs analog CIM for agentic workloads."));
add(P("**Open risks:** analog noise compounding over multi-step reasoning and affecting tool-call validity; prefill does not vanish (tool results add tokens every turn); DRAM capacity bounds the number of concurrent sessions."));
add(H2("10.5 Feasibility risks raised by the literature"));
add(BUL([
  "**Capacity.** The densest reported ReRAM-on-logic LLM silicon (Dong et al., ISSCC 2026, 55 nm) holds about **8 MB per die**, whereas one Raptor card holds **32 GB** of 3D-DRAM. A dense Llama-2-7B needs about **52 G cells** at INT8, 2 bits per cell, differential (51.8 G cells ≈ 103.6 Gbit of raw cell storage). A rough derived ratio: at that silicon's density this is on the order of 1,600 such dies. Closing the gap needs much denser NVM (for example 3D NVM as in IBM's work), INT4 or more bits per cell, and tiles emptied by pruning.",
  "**Retention and drift at stack temperatures.** Raptor reports junction temperatures up to 105 °C; ReRAM/PCM retention and conductance drift at such temperatures must be checked for weights that are programmed once and read for a long time.",
  "**Analog variability.** CHIME explicitly rejects analog compute for this reason. Device variation, read noise and ADC quantization must be modelled before accuracy claims are made.",
  "**Support:** Analog Foundation Models (Büchel et al., NeurIPS 2025) show that hardware-aware training lets Phi-3-mini and Llama-3.2-1B tolerate analog noise.",
]));
add(H2("10.6 Other risks"));
add(BUL([
  "**Capacity and area:** about 51.8 billion cells for dense Llama-2-7B at S = 8; pruning reduces this only if tiles empty out. The number and size of crossbar dies is the biggest feasibility question.",
  "**ADC energy:** could dominate and erase the gain from removing weight movement.",
  "**Analog accuracy:** noise and variation could hurt perplexity, especially combined with pruning and quantization.",
  "**Endurance and programming time:** fine for fixed models, not for frequent model updates.",
  "**Thermal limits** of a stack mixing DRAM, resistive memory and logic; **yield** of large 3D stacks.",
  "**Small-model results may not transfer:** everything so far is on a 135M model.",
]));
add(BREAK());

// 11 ---------------------------------------------------------------- Q&A
add(H1("11. Likely questions, with answers"));
const QA = [
  ["Why not just use HBM-PIM?", "HBM-PIM shortens the path, but DRAM cells cannot compute, so every weight is still read out of a DRAM row every token. An analog crossbar computes where the weight is stored; no weight is read out. HBM-PIM (and Raptor) remain the baselines to beat."],
  ["How is this different from Raptor / CHIME / ThAME / HALO / HeTraX?", "Raptor: digital logic bonded on 3D-DRAM; weights stream from DRAM into weight buffers every step (its “weight-stationary” means buffers, not resident weights); its 4.71× over HBM is a simulation with fixed logic. CHIME: RRAM for weights and DRAM for KV, but digital near-memory compute (it rejects analog for variability) on separate 2.5D chiplets. ThAME: FeFET-NAND as weight storage with a digital systolic die, HBM chiplets for KV, 2.5D, MoE only. HALO: SRAM analog CiM for prefill, HBM for decode, side by side in 2.5D. HeTraX: an analog ReRAM tier in a 3D stack, but FFN weights are rewritten every layer and the DRAM is not a KV die. SkipStack: weights resident in analog NVM crossbars inside the same stack as the DRAM dies that hold the KV cache and run attention."],
  ["Isn't row reordering already known?", "Yes, for CNNs: GMR (IEEE CAL 2020) sorts crossbar rows and columns by density, Lin et al. (ASP-DAC 2019) cluster zero patterns, SWS (ISCAS 2025) sorts rows of sparse transformers; RePIM reportedly does OU-level reordering (unverified). SkipStack uses GMR-style sorting. What is new: one-shot LLM masks look random at crossbar scale against a null model, Wanda's activation term explains why sorting still works, and the gains are counted in OU-level ADC conversions."],
  ["Isn't sparsity-aware ADC already known (TinyADC)?", "Yes: TinyADC (DATE 2021), Xue et al. (DATE 2023) and Ibrayev et al. (2024) lower ADC resolution by constraining non-zeros per column, using retraining or constrained sparsity. What is new: standard 2:4 masks from a one-shot pruner (no retraining) give exactly 3 instead of 4 bits at k = 8, and the conflict with reordering is solved by permute-then-prune (Pool & Yu, NeurIPS 2021)."],
  ["Why decode only?", "Decode is matrix–vector with about 1 FLOP per byte of weights, so it is memory-bound; that is where removing weight movement pays off. Prefill reuses each weight across the whole prompt, is compute-bound, and suits a GPU; on a crossbar it would be limited by ADC throughput."],
  ["Will a 7B model fit?", "Not with today's demonstrated density. Dense Llama-2-7B at INT8, 2 bits per cell, differential, needs about 790,528 arrays of 256×256, about 52 G cells. The densest reported ReRAM-on-logic LLM chip (ISSCC 2026) holds about 8 MB per die, against 32 GB per Raptor card; at that density it would take on the order of 1,600 dies. Paths: denser (3D) NVM, INT4 or more bits per cell, tiles emptied by pruning (reordering at 90 % empties 35.7 % of 32×32 tiles on SmolLM2), or smaller models first. This is the main feasibility risk."],
  ["What about analog noise?", "Not modelled yet; all accuracy results are digital FP16 with masks. Noise, variation, IR drop and ADC quantization are planned, and their effect on perplexity must be part of the final claim."],
  ["What if the model changes? ReRAM writes are slow.", "SkipStack targets inference of a fixed, deployed model; weights are written once per model load. Frequent model switching or training is out of scope. Data that changes every token (the KV cache) lives in DRAM."],
  ["Where do softmax and the norms run?", "Assumed digital, on the logic die or near the DRAM banks; the exact placement is an open parameter."],
  ["Is skipping at operation-unit granularity new?", "No. The Sparse ReRAM Engine (ISCA 2019) and later work exploit OU-level sparsity for CNNs. What is new here is the LLM setting: one-shot LLM masks look random at crossbar granularity, and an accuracy-neutral reordering exposes structure."],
  ["Why compare with random masks?", "Because density alone creates some skippable conversions and lowers ADC bits. Without the null model, a density effect would be mistaken for structure; at 50 % the mask-aware 2.60 bits per conversion is exactly what a random mask gives."],
  ["Does reordering cost accuracy or hardware?", "No accuracy cost: permuting crossbar rows only changes the order in which inputs are applied, and the layer's output is identical. Hardware cost is an index mapping for inputs (and outputs for column permutation) in the logic die."],
  ["Why did block pruning fail?", "On SmolLM2, layer 0 is extremely sensitive to block masks (perplexity 277 from layer 0 alone, vs about 16 for other layers), and moderate damage compounds across the other layers. Balancing and outlier protection were tested and ruled out. Finer OU-shaped pruning is the next attempt."],
  ["Why Wanda and not SparseGPT?", "Wanda is one-shot, cheap and close to SparseGPT in quality, and its activation-norm term turned out to create the row structure that reordering exploits. SparseGPT and OWL are planned for comparison."],
  ["Are the results meaningful on a 135M model?", "They establish the methods and the qualitative findings, but SmolLM2 collapses above 60 % sparsity. The next step is TinyLlama-1.1B and Llama-2-7B, where the trade-off at usable accuracy can be measured."],
  ["Is this patented already?", "Not as far as a non-lawyer search could find (November 2026; not legal advice). No patent or application found claims the full combination: analog NVM crossbar compute dies plus DRAM dies holding the KV cache and running attention near-bank plus a logic die, in one stack, for LLM decode. The stack skeleton is close to Micron US11989141B2 / US12639236B2 and Samsung US11531871B2, and the KV-attention-in-DRAM half is covered by SK hynix US20250292066A1; the pruning-side features (ADC skipping, permutation, sparsity-set ADC bits) are covered by HPE, Qualcomm and Purdue patents. One reported Chinese filing (Northern IC Technology Innovation Center, 2025) could be close and has not been located. Any filing needs a CNIPA/Espacenet search and an attorney's freedom-to-operate review."],
  ["What does “agentic” mean for this hardware?", "Agentic workloads are multi-step LLM agents with tool calls and long-lived sessions. Studies find that with context caching they become decode-dominated and depend on long-lived KV state (Yuan et al., IISWC 2026), with 75–95 % KV reuse (Kiyawat & Skadron). For SkipStack that suggests a frozen base model in the crossbars with adapters in digital memory, session KV pinned in the DRAM dies across tool calls, interleaving sessions during tool stalls, and on-stack speculative decoding. It is future work; nothing agentic has been evaluated."],
  ["Why 2 bits per cell in one place and 1 in another?", "An inconsistency to fix: the workload table assumes 2 bits per cell (S = 8), the ADC statistics so far use 1. At 2 bits per cell the ADC needs about one bit more."],
];
QA.forEach(([q, a]) => { add(new Paragraph({ children: runs("**Q: " + q + "**"), spacing: { before: 120, after: 40 }, keepNext: true })); add(P(a)); });
add(BREAK());

// 12 ---------------------------------------------------------------- glossary
add(H1("12. Glossary"));
const G = [
  ["1T1R", "One transistor + one resistive element per crossbar cell; the transistor selects the row and blocks sneak currents."],
  ["ADC", "Analog-to-digital converter: turns a column's summed current into a digital number; usually the dominant energy and area cost."],
  ["Arithmetic intensity", "Operations per byte moved from memory."],
  ["Bc", "Bits stored per cell (1 or 2 here)."],
  ["Bit-slicing", "Splitting a multi-bit weight across several cells, each holding Bc bits; combined by shift-and-add."],
  ["Bitline / wordline", "Column wire that sums cell currents / row wire that applies the input."],
  ["CIM", "Compute-in-memory: computing where the data is stored."],
  ["Crossbar", "A grid of memory cells at the crossings of rows and columns that computes a matrix–vector product in one read."],
  ["DAC", "Digital-to-analog converter, drives inputs onto rows."],
  ["Decode / prefill", "Token-by-token generation (matrix–vector, memory-bound) / processing the prompt at once (matrix–matrix, compute-bound)."],
  ["Differential encoding", "Storing a signed weight as G+ − G− in two cells or arrays."],
  ["HBM", "High Bandwidth Memory: stacked DRAM next to a GPU, connected through a silicon interposer."],
  ["Hybrid bonding", "Direct copper-to-copper bonding of dies face-to-face with very fine pitch; enables very high vertical bandwidth."],
  ["KV cache", "Stored keys and values of all previous tokens, read every decode step."],
  ["Mask", "Boolean matrix saying which weights are kept after pruning."],
  ["N:M sparsity", "Keep N of every M consecutive weights (e.g. 2:4)."],
  ["Near-bank compute", "Small digital units placed next to DRAM banks."],
  ["Null model", "A random (i.i.d.) mask of the same shape and density, used as a baseline."],
  ["OU (operation unit)", "The k rows activated together in one crossbar cycle."],
  ["Perplexity", "exp(average negative log-likelihood per token); lower is better."],
  ["Roofline", "Performance model: attainable throughput = min(peak compute, bandwidth × arithmetic intensity)."],
  ["Row CV", "Coefficient of variation (std ÷ mean) of mask density across crossbar rows; measures input-channel imbalance."],
  ["S", "Cells per weight: ⌈Bw/Bc⌉ × 2 with differential encoding."],
  ["Sample-and-hold (S&H)", "Captures a column's analog value for conversion."],
  ["Shift-and-add", "Digital combination of partial results from input bits and weight slices."],
  ["Tile", "One m×m crossbar array."],
  ["TSV", "Through-silicon via: vertical wire through a die in a 3D stack."],
  ["Wanda", "Pruning by |W| × input-activation norm, ranked per output row."],
  ["Weight-stationary", "Weights stay in the compute array; only activations move."],
];
add(TBL(["Term", "Meaning"], G, [2300, 7338], { size: 18 }));
add(BREAK());

// 13 ---------------------------------------------------------------- references
const PATENTS = [
  ["Micron", ["US11989141B2", "US12639236B2"]], ["Samsung", ["US11531871B2", "US11410026B2"]],
  ["Hangzhou Zhicun (WitMem)", ["US20250203881A1"]], ["IBM", ["US12648157B2", "WO2024057114A1", "US20250217440A1"]],
  ["d-Matrix", ["US20260056891A1", "US12353985B2"]], ["SK hynix", ["US20250292066A1"]], ["HPE", ["US11544540B2"]],
  ["Qualcomm", ["US12288142B2"]], ["Purdue", ["US11929141B2"]],
];
add(H1("13. References"));
add(P("Primary links from the literature review (section 6 of `docs/LITERATURE_REVIEW.md`). Items marked UNVERIFIED in section 7 must be checked before formal citation. Patents are linked to Google Patents."));
REFS.forEach(([name, url, rest]) => add(new Paragraph({
  numbering: { reference: "bullets", level: 0 }, spacing: { after: 40 },
  children: [new TextRun({ text: name + ": ", bold: true, font: FONT, size: 20 }), LINK(url.replace(/^https:\/\//, ""), url, 20),
    ...(rest ? [new TextRun({ text: " " + rest, font: FONT, size: 20 })] : [])] })));
add(H2("Patents"));
PATENTS.forEach(([who, nums]) => add(new Paragraph({
  numbering: { reference: "bullets", level: 0 }, spacing: { after: 40 },
  children: [new TextRun({ text: who + ": ", bold: true, font: FONT, size: 20 }),
    ...nums.flatMap((n, k) => [...(k ? [new TextRun({ text: ", ", font: FONT, size: 20 })] : []), LINK(n, "https://patents.google.com/patent/" + n, 20)])] })));
add(P("Iluvatar CoreX CN121352033A (Baidu Baike listing; claims not read) and the Northern Integrated Circuit Technology Innovation Center filing (UNVERIFIED; no number found) have no links."));

// ------------------------------------------------------------------ documents
const PORTRAIT = { size: { width: 11906, height: 16838 }, margin: { top: 1134, bottom: 1134, left: 1134, right: 1134 } };
const LANDSCAPE = { size: { width: 11906, height: 16838, orientation: PageOrientation.LANDSCAPE },
  margin: { top: 1134, bottom: 1134, left: 1134, right: 1134 } };
const pageFooter = () => ({ default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
  children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 18, color: "777777" })] })] }) });
const makeDoc = (title, sections) => new Document({
  creator: "SkipStack", title,
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 34, bold: true, color: "1F3A5F" }, paragraph: { spacing: { before: 240, after: 160 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 27, bold: true, color: "1F3A5F" }, paragraph: { spacing: { before: 240, after: 100 }, keepNext: true, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 23, bold: true, color: "333333" }, paragraph: { spacing: { before: 180, after: 80 }, keepNext: true, outlineLevel: 2 } },
    ],
  },
  numbering: { config: [
    { reference: "bullets", levels: [
      { level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 567, hanging: 283 } } } },
      { level: 1, format: LevelFormat.BULLET, text: "–", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 1134, hanging: 283 } } } }] },
    { reference: "numbers", levels: [
      { level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 567, hanging: 340 } } } }] },
  ] },
  sections: sections.map(([page, children]) => ({ properties: { page }, footers: pageFooter(), children })),
});
const write = (doc, out) => Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(out, buf); console.log("wrote", out); });

write(makeDoc("SkipStack: The Complete Guide", [[PORTRAIT, C]]), OUT);

// ------------------------------------------------------------------ literature review (from docs/LITERATURE_REVIEW.md)
const REVIEW_OUT = process.env.REVIEW_OUT || path.join(ROOT, "docs", "SkipStack_Literature_Review.docx");
function mdTable(lines, width) {
  const cellsOf = (l) => l.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
  const head = cellsOf(lines[0]), body = lines.slice(2).map(cellsOf);
  const weight = head.map((h, k) => Math.min(70, Math.max(10, ...[h, ...body.map((r) => r[k] || "")].map((t) => t.length))));
  const tot = weight.reduce((x, y) => x + y, 0);
  const widths = weight.map((w) => Math.floor((w / tot) * width));
  widths[widths.length - 1] += width - widths.reduce((x, y) => x + y, 0);
  return TBL(head, body, widths, { size: 16 });
}
function buildReview() {
  const sections = [];
  let cur = [PORTRAIT, []], para = [], tbl = [];
  const W = () => (cur[0] === LANDSCAPE ? 16838 - 2268 : CONTENT_W);
  const flushPara = () => { if (para.length) cur[1].push(P(para.join(" "))); para = []; };
  const flushTbl = () => { if (tbl.length) cur[1].push(...mdTable(tbl, W())); tbl = []; };
  const newSection = (page) => { flushPara(); flushTbl(); if (cur[1].length) sections.push(cur); cur = [page, []]; };
  for (const line of REVIEW_MD.split("\n")) {
    if (line.startsWith("|")) { flushPara(); tbl.push(line); continue; }
    flushTbl();
    if (line.startsWith("# ")) {
      flushPara();
      cur[1].push(new Paragraph({ spacing: { after: 200 }, children: [new TextRun({ text: line.slice(2), font: FONT, size: 44, bold: true, color: "1F3A5F" })] }));
    } else if (line.startsWith("## ")) {
      const title = line.slice(3);
      const wide = /^[346]\./.test(title);
      if (wide && cur[0] !== LANDSCAPE) newSection(LANDSCAPE);
      else if (!wide && cur[0] !== PORTRAIT) newSection(PORTRAIT);
      flushPara();
      cur[1].push(H1(title));
      if (/Source links/.test(title)) {
        REFS.forEach(([name, url, rest]) => cur[1].push(new Paragraph({
          numbering: { reference: "bullets", level: 0 }, spacing: { after: 40 },
          children: [new TextRun({ text: name + ": ", bold: true, font: FONT, size: 20 }), LINK(url.replace(/^https:\/\//, ""), url, 20),
            ...(rest ? [new TextRun({ text: " " + rest, font: FONT, size: 20 })] : [])] })));
        break;
      }
    } else if (line.trim() === "---") {
      flushPara();
      cur[1].push(new Paragraph({ children: [], spacing: { after: 120 }, border: { bottom: { style: BorderStyle.SINGLE, size: 6, color: "BFC5CC", space: 1 } } }));
    } else if (line.trim() === "") flushPara();
    else para.push(line.trim());
  }
  flushPara(); flushTbl(); sections.push(cur);
  return sections;
}
write(makeDoc("SkipStack: Literature Review and Novelty Assessment", buildReview()), REVIEW_OUT);
