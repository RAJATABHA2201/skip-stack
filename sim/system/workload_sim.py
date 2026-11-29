"""Exact event-level simulation of SkipStack on real LLM workloads (batch-1 decode).

For every generated token and every crossbar GEMV (all decoder projections + lm_head) it counts, from the model's
real int8 weights and real int8 activations, exactly the hardware events the connected-system RTL produces
(sim/system: logic die RTL + bit-true crossbar die), with no averaging:
  * planes driven per 32-input row group (logic-die L2: dyn width + zero-plane skipping)
  * wordline pulses (popcount of each driven plane) x arrays in the row tile
  * array passes, ADC conversions per weight-aware code (logic-die L3 codes from the real weights), skipped
    conversions (code 0), analog time per row tile (each pass lasts as long as its widest conversion; a GEMV ends
    when its slowest row tile ends)
  * L2 groups, L1 partial sums, TSV bits (PLANE / READ / pre-reduced partial sums / KV store)
Energy and time per event come from the SIMULATED blocks (SKY130 SPICE: column, ADC per code, S&H, wordline driver,
shift-add; ORFS + OpenSTA: L1, L2) and PUBLISHED TSV figures, exactly as in sim/sky130/rollup_raptor.py; attention =
SIMULATED near-bank DRAM (sim/dram/attn_pim.py) at the workload's mean context (its cost is linear in context).
Validation (--validate): on the SmolLM2 2-layer x 6-token decode, every event count equals the RTL simulation's
counters (sim/system/out/system_ndie4.json).

Workloads (the papers' own):  mtbench (Dong ISSCC'26: MT-Bench prompts, greedy generation),
                              fixed:IN/OUT (PRIMAL: IN prompt tokens, OUT generated, WikiText-2 text, teacher-forced)
Run:  python sim/system/workload_sim.py --validate
      python sim/system/workload_sim.py --model NousResearch/Llama-2-7b-hf --workload mtbench --prompts 4 --new 512
      python sim/system/workload_sim.py --model unsloth/Llama-3.2-1B --workload fixed:1024/1024
Out:  sim/system/out/workload_<model>_<workload>.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
sys.path.insert(0, str(HERE.parent / "sky130"))
sys.path.insert(0, str(HERE))
import rollup_raptor as R  # noqa: E402

K, M, NDIE_DEFAULT = 32, 128, 8
MODEL_KEYS = {"NousResearch/Llama-2-7b-hf": "llama-2-7b", "NousResearch/Meta-Llama-3-8B": "llama-3.1-8b",
              "unsloth/Llama-3.2-1B": "llama-3.2-1b", "HuggingFaceTB/SmolLM2-135M": "smollm2-135m",
              "TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T": "tinyllama-1.1b"}


# ------------------------------------------------------------------ static (weights): logic-die L3 view
class Gemv:
    """One crossbar GEMV: per row group, conversions per ADC code over all its arrays and columns; arrays allocated
    per row tile (non-zero (column tile, sign, slice) arrays only); widest code per row group."""

    def __init__(self, name: str, Wq: np.ndarray):
        self.name = name
        n_in, n_out = Wq.shape
        assert n_in % K == 0
        self.n_in, self.n_out = n_in, n_out
        self.T, self.U, self.G = math.ceil(n_in / M), math.ceil(n_out / M), n_in // K
        self.conv = np.zeros((self.G, 8), np.int64)         # [row group, code]
        alloc = np.zeros((self.T, self.U), np.int64)
        Wq = Wq.astype(np.int16)
        cpad = self.U * M - n_out
        for sgn in (1, -1):
            mag = np.maximum(sgn * Wq, 0).astype(np.uint8)
            for s in range(4):
                lv = (mag >> (2 * s)) & 3
                bound = lv.reshape(self.G, K, n_out).sum(1, dtype=np.int32)
                code = np.where(bound == 0, 0, np.ceil(np.log2(bound + 1.0))).astype(np.int64)
                for c in range(1, 8):
                    self.conv[:, c] += (code == c).sum(1)
                nz = np.pad(lv.reshape(self.G, K, n_out).any(1), ((0, self.T * 4 - self.G), (0, cpad)))
                alloc += nz.reshape(self.T, 4, self.U, M).any(3).any(1)
        self.alloc_t = alloc.sum(1)                           # arrays per row tile
        self.alloc = int(alloc.sum())
        g_tile = np.arange(self.G) // 4
        self.alloc_g = self.alloc_t[g_tile]                   # arrays driven by a plane of row group g
        self.maxcode = np.array([max([c for c in range(8) if self.conv[g, c]] or [0]) for g in range(self.G)])


def densify(gm: Gemv) -> Gemv:
    """The same GEMV with the logic die's sparsity OFF (baseline): every (column tile, sign, slice) array allocated,
    every column converted at the full 6 bits (no zero-segment skip, no weight-aware code)."""
    import copy
    d = copy.copy(gm)
    d.name = gm.name + "#dense"
    d.conv = np.zeros((gm.G, 8), np.int64)
    d.conv[:, 6] = 8 * gm.n_out                           # 4 slices x 2 signs, every real column
    d.alloc_t = np.full(gm.T, gm.U * 8, np.int64)
    d.alloc = int(d.alloc_t.sum())
    d.alloc_g = d.alloc_t[np.arange(gm.G) // 4]
    d.maxcode = np.full(gm.G, 6)
    d.dense = True
    return d


def quant_w(W: np.ndarray) -> np.ndarray:
    s = np.abs(W).max(1) / 127.0
    s[s == 0] = 1.0
    return np.clip(np.round(W / s[:, None]), -127, 127).astype(np.int16).T


def quant_tok(x: np.ndarray) -> np.ndarray:
    s = np.abs(x).max(-1, keepdims=True) / 127.0
    s[s == 0] = 1.0
    return np.clip(np.round(x / s), -127, 127).astype(np.int64)


# ------------------------------------------------------------------ dynamic (activations): logic-die L2 view
def planes(xq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """xq [n, in] int8 -> planes driven [n, G] (bitplane_sched.v: width + non-empty planes) and wordline pulses
    [n, G] (sum over driven planes of the number of 1 bits)."""
    n, d = xq.shape
    g = xq.reshape(n, d // K, K).astype(np.int16)
    lo, hi = g.min(-1), g.max(-1)
    w = np.maximum(np.ceil(np.log2(np.maximum(hi + 1, -lo).clip(1))) + 1, 1).astype(np.int64)
    w = np.where((lo == 0) & (hi == 0), 0, w)
    u = (g & 0xFF).astype(np.uint8)
    pl = np.zeros(g.shape[:2], np.int64)
    pu = np.zeros(g.shape[:2], np.int64)
    for b in range(8):
        bits = ((u >> b) & 1)
        cnt = bits.sum(-1).astype(np.int64)
        drive = (cnt > 0) & (b < w)
        pl += drive
        pu += np.where(drive, cnt, 0)
    return pl, pu


def planes_dense(xq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sparsity OFF (no L2): all 8 two's-complement planes of every group are driven; pulses = all 1 bits."""
    n, d = xq.shape
    u = (xq.reshape(n, d // K, K).astype(np.int16) & 0xFF).astype(np.uint8)
    pu = np.unpackbits(u[..., None], axis=-1).sum((-1, -2)).astype(np.int64)
    return np.full(u.shape[:2], 8, np.int64), pu


class Energy:
    """Per-event energies (pJ) and times (ns) of the SIMULATED blocks, the design point of compare_papers.py."""

    def __init__(self, ndie: int = NDIE_DEFAULT):
        c = R.load_circuits()
        d = R.Design(k=32, cols_per_adc=1, pattern="dense", cell="vwl_1.8_lowG_v2", bitline="met4:1.0", adc_n=6,
                     adc="k32", shmux="k32", kv="pim_bank", shift_add="1.2", logic_die=True)
        col = R.column(d)
        self.E_wl, self.E_col = c["E_wl_pJ"], col["E_col_pJ"]
        self.E_sh, self.E_add = c["E_sample_pJ"]["k32"], c["E_add_pJ"]["1.2"]
        tab = c["adc"]["k32"]
        self.E_adc = np.zeros(8)
        self.t_conv = np.zeros(8)
        for b in range(1, 7):
            self.E_adc[b], self.t_conv[b] = tab[(6, b)][0], tab[(6, b)][1]
        self.E_adc[7], self.t_conv[7] = self.E_adc[6], self.t_conv[6]   # code 7 clips on the 6-bit SAR (counted)
        self.t_col = col["t_col_ns"]
        lo = R.LOGIC_OUT
        self.E_L1 = json.loads((lo / "psum_reduce.json").read_text())["energy_per_partial_sum_pJ"]
        self.E_L2 = json.loads((lo / "bitplane_sched.json").read_text())["sky130hd"]["energy_per_group_pJ"]
        self.E_tsv, self.tsv_bw = R.TSV_PJ_PER_BIT, R.TSV_BW_BPS
        self.ndie = ndie

    def t_pass(self, code: np.ndarray) -> np.ndarray:
        return np.maximum(self.t_col, np.where(code > 0, self.t_conv[code], 0.0))


def gemv_events(gm: Gemv, xq: np.ndarray, en: Energy) -> dict:
    """Events and energy/time of one GEMV for n tokens (xq [n, in]). Returns per-token time and summed counts."""
    dense = getattr(gm, "dense", False)
    pl, pu = planes_dense(xq) if dense else planes(xq)
    n = xq.shape[0]
    passes = pl @ gm.alloc_g                                              # [n]
    conv_code = pl @ gm.conv                                              # [n, 8]
    conv = conv_code.sum(1)
    tg = gm_tpass(gm, en)                                                 # [G] ns per pass
    plt = np.pad(pl * tg[None, :], ((0, 0), (0, gm.T * 4 - gm.G))).reshape(n, gm.T, 4).sum(-1)
    t_analog = plt.max(-1)                                                # [n] ns
    up_bits = gm.n_out * (R.UP_BEAT_HDR + min(gm.T, en.ndie) * R.W_PSUM) if en.ndie > 0 else \
        gm.n_out * (math.ceil(gm.T / 16) * R.UP_BEAT_HDR + gm.T * R.W_PSUM)
    dn_bits = pl.sum(1) * R.PKT_PLANE + R.PKT_READ
    E = {"wordline": float((pu @ gm.alloc_g).sum()) * en.E_wl,
         "column": float(conv.sum()) * en.E_col,
         "adc": float((conv_code * en.E_adc[None, :]).sum()),
         "sample_hold": float(conv.sum()) * en.E_sh,
         "shift_add": float(conv.sum()) * en.E_add + n * gm.alloc * M * en.E_add,
         "logic_L2_sched": 0.0 if dense else n * gm.T * 4 * en.E_L2,
         "logic_L1_reduce": n * gm.n_out * gm.T * en.E_L1,
         "tsv": float(dn_bits.sum() + n * up_bits) * en.E_tsv}
    return {"t_analog_ns": t_analog, "t_readout_ns": np.full(n, up_bits / en.tsv_bw * 1e9), "E_pJ": E,
            "counts": {"planes": int(pl.sum()), "groups": n * gm.T * 4, "array_passes": int(passes.sum()),
                       "conv_code": conv_code.sum(0).tolist(), "conversions": int(conv.sum()),
                       "skipped": int(passes.sum() * M - conv.sum()), "psums_sent": n * gm.n_out * min(gm.T, en.ndie),
                       "dn_bits": int(dn_bits.sum()), "up_bits": int(n * up_bits), "wl_pulses": int(pu.sum()),
                       "tokens": n}}


_TP = {}


def gm_tpass(gm: Gemv, en: Energy) -> np.ndarray:
    if gm.name not in _TP:
        _TP[gm.name] = en.t_pass(gm.maxcode)
    return _TP[gm.name]


def merge(acc: dict, ev: dict) -> None:
    for k, v in ev["E_pJ"].items():
        acc["E_pJ"][k] = acc["E_pJ"].get(k, 0.0) + v
    for k, v in ev["counts"].items():
        if k == "conv_code":
            acc["counts"][k] = [a + b for a, b in zip(acc["counts"].get(k, [0] * 8), v)]
        elif k != "tokens":
            acc["counts"][k] = acc["counts"].get(k, 0) + v


# ------------------------------------------------------------------ validation against the RTL simulation
def validate(ndie: int = 4) -> dict:
    import ref_model as RM
    info = json.loads((OUT / "stim_L2T6" / "info.json").read_text())
    rtl = json.loads((OUT / f"system_v3_ndie{ndie}.json").read_text())["stats"]   # 2 layers x 6 tokens, 121-bit PROG
    mdl = RM.Model()
    ids = None
    from transformers import AutoTokenizer
    from datasets import load_dataset
    tok = AutoTokenizer.from_pretrained(RM.REPO)
    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
    ids = tok(text, return_tensors="np").input_ids[0]
    scales = RM.calibrate(mdl, ids[200000:200256])
    ops = RM.decode_exact(mdl, ids[:info["tokens"]], info["layers"], scales)
    en = Energy(ndie)
    gms = {}
    acc = {"E_pJ": {}, "counts": {}}
    last_o = None
    for o in ops:
        if o["op"] == "attn":
            last_o = o["o"]
        if o["op"] != "gemv":
            continue
        key = (o["layer"], o["proj"])
        if key not in gms:
            gms[key] = Gemv(f"L{o['layer']}.{o['proj']}", mdl.layers[o["layer"]][o["proj"] + "_q"])
        x = last_o if o["x"] is None else o["x"]
        merge(acc, gemv_events(gms[key], np.asarray(x)[None, :], en))
    c = acc["counts"]
    cmp = {"planes": (c["planes"], rtl["planes"]), "groups": (c["groups"], rtl["groups"]),
           "array_passes": (c["array_passes"], rtl["array_passes"]), "conv_skipped": (c["skipped"], rtl["conv_skipped"]),
           "psums_sent": (c["psums_sent"], rtl["psums_sent"]), "up_bits": (c["up_bits"], rtl["up_bits"]),
           "dn_bits_without_prog": (c["dn_bits"], rtl["dn_bits"] - rtl["prog_packets"] * 121)}
    for b in range(1, 8):
        cmp[f"conv_code{b}"] = (c["conv_code"][b], rtl[f"conv_code{b}"])
    ok = all(a == b for a, b in cmp.values())
    res = {"match": ok, "event_model_vs_rtl": cmp}
    (OUT / "workload_validation.json").write_text(json.dumps(res, indent=1))
    return res


# ------------------------------------------------------------------ real workloads
def rss(tag: str) -> None:
    import resource
    print(f"[{time.strftime('%H:%M:%S')}] {tag}: peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.1f} GB",
          flush=True)


def run(repo: str, workload: str, prompts: int, new: int, ndie: int, device: str = "cpu", masks: str | None = None,
        modes: tuple = ("sparse", "dense")) -> dict:
    """One pass over the workload; every GEMV call is counted for each mode on the same activations:
    sparse = the SkipStack logic die (L3 weight-sparse programming + weight-aware ADC code, L2 bit-plane skipping);
    dense  = the same hardware with sparsity OFF (all arrays, all 8 planes, 6-bit conversions)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    key = MODEL_KEYS[repo]
    cfg = R.MODELS[key]
    tok = AutoTokenizer.from_pretrained(repo)
    # native dtype first (memory-mapped, one copy), then bf16 tensor by tensor: from_pretrained(dtype=bf16) on an
    # fp16 checkpoint held two copies (7B: OOM on a 30 GB machine). Same bf16 values either way.
    model = AutoModelForCausalLM.from_pretrained(repo, dtype="auto").eval()
    if next(model.parameters()).dtype != torch.bfloat16:
        model = model.to(torch.bfloat16)
    prune_info, tag = None, ""
    if masks:                                          # pruned checkpoint: zero the masked weights (skipstack/prune.py)
        import ref_model as RM
        prune_info = RM.apply_masks(model, masks)
        tag = "_" + Path(masks).name.replace(key + "_", "")
    rss("model loaded")
    en = Energy(ndie)
    t0 = time.time()
    lin = [(n, m) for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and (".layers." in n or n == "lm_head")]
    cache = OUT / "cache" / f"gemv_{key}{tag}.pkl"    # static (weight) statistics depend only on the weights
    import pickle
    if cache.exists():
        gms = pickle.loads(cache.read_bytes())
    else:
        gms = {n: Gemv(n, quant_w(m.weight.detach().float().numpy())) for n, m in lin}
        cache.parent.mkdir(exist_ok=True)
        cache.write_bytes(pickle.dumps(gms))
    gm_mode = {"sparse": gms, "dense": {n: densify(g) for n, g in gms.items()}}
    t_static = time.time() - t0
    accs = {md: {"E_pJ": {}, "counts": {}} for md in modes}
    per_toks = {md: {} for md in modes}                # module -> list of per-token (t_analog, t_readout) arrays
    state = {"decode_from": 0, "prefill": False}
    rss("static done")

    def pre(mod, args, kwargs):                        # generate(): the first forward is the prompt (prefill)
        ids = kwargs.get("input_ids", args[0] if args else None)
        state["prefill"] = workload == "mtbench" and ids is not None and ids.shape[1] > 1

    def hook(name):
        def f(mod, inp, out):
            if state["prefill"]:                       # prefill runs on the host: skip it for every layer,
                return                                 # lm_head included (it sees only the last row there)
            x = inp[0].detach().float().reshape(-1, inp[0].shape[-1]).numpy()
            x = x[state["decode_from"]:]
            if x.shape[0] == 0:
                return
            xq = quant_tok(x)
            for md in modes:
                ev = gemv_events(gm_mode[md][name], xq, en)
                merge(accs[md], ev)
                per_toks[md].setdefault(name, []).append(np.stack([ev["t_analog_ns"], ev["t_readout_ns"]], 1))
            if name == "lm_head":
                state["steps"] = state.get("steps", 0) + x.shape[0]
                if state["steps"] % 128 < x.shape[0]:
                    anon = [l for l in open("/proc/self/status") if l.startswith("RssAnon")][0].split()[1]
                    print(f"[{time.strftime('%H:%M:%S')}] decode steps {state['steps']}: RssAnon {int(anon) / 2**20:.1f} GB",
                          flush=True)
        return f

    hs = [m.register_forward_hook(hook(n)) for n, m in lin]
    hs.append(model.register_forward_pre_hook(pre, with_kwargs=True))
    lens = []
    with torch.no_grad():
        if workload == "mtbench":
            from datasets import load_dataset
            ds = load_dataset("HuggingFaceH4/mt_bench_prompts", split="train")
            for i in range(prompts):
                p = ds[i]["prompt"][0]
                ids = tok(p, return_tensors="pt").input_ids
                state["decode_from"] = 0                       # prefill skipped by pre(); decode calls have 1 row
                out = model.generate(ids, max_new_tokens=new, min_new_tokens=new, do_sample=False,
                                     pad_token_id=tok.eos_token_id)
                lens.append((ids.shape[1], out.shape[1] - ids.shape[1]))
                rss(f"prompt {i} done")
        else:
            n_in, n_out = map(int, workload.split(":")[1].split("/"))
            from datasets import load_dataset
            text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
            ids = tok(text, return_tensors="pt").input_ids[:, : n_in + n_out]
            state["decode_from"] = n_in                       # teacher-forced: positions n_in.. are the decode steps
            model(ids)
            lens.append((n_in, n_out))
    for h in hs:
        h.remove()
    ctx = float(np.mean([i + o / 2 for i, o in lens]))
    ctx_attn = {"mtbench": 710, "fixed:1024/1024": 1536, "fixed:2048/2048": 3072}.get(workload, round(ctx))
    kv_tok = cfg.layers * 2 * cfg.kv_heads * cfg.hd
    e_attn, t_attn, kv_info = R.kv_layer("pim_bank", 1, ctx_attn, kv_tok, key)
    results = {}
    for md in modes:
        acc, per_tok = accs[md], per_toks[md]
        # time per token: q|k|v and gate|up run in parallel on their own arrays; readouts are serial on the TSVs
        tt = {n: np.concatenate(v) for n, v in per_tok.items()}
        n_tok = len(tt["lm_head"])                     # decode steps seen by the hooks
        assert all(len(v) == n_tok for v in tt.values()), {n: len(v) for n, v in tt.items() if len(v) != n_tok}
        t_tok = np.zeros(n_tok)
        for L in range(cfg.layers):
            p = f"model.layers.{L}."
            for grp in (("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"), ("self_attn.o_proj",),
                        ("mlp.gate_proj", "mlp.up_proj"), ("mlp.down_proj",)):
                a = np.stack([tt[p + g][:, 0] for g in grp]).max(0)
                r = np.stack([tt[p + g][:, 1] for g in grp]).sum(0)
                t_tok += a + r
        t_tok += tt["lm_head"][:, 0] + tt["lm_head"][:, 1]
        E = {k: v / n_tok * 1e-12 for k, v in acc["E_pJ"].items()}
        E["tsv"] += cfg.layers * 2 * math.ceil(cfg.kv_heads * cfg.hd / R.KV_CHUNK) * R.PKT_KV * en.E_tsv * 1e-12
        E["kv_dram_attention"] = e_attn
        c = acc["counts"]
        res = {"evidence": "event counts EXACT per token from real int8 weights and activations (validated against the "
                           "RTL system simulation); energies SIMULATED (SKY130 SPICE, ORFS/OpenSTA, AttAcc) and "
                           "PUBLISHED (TSV); decode only, batch 1",
               "mode": md, "mode_desc": "logic-die sparsity ON (L3 + weight-aware ADC code, L2 bit planes)" if md == "sparse"
               else "sparsity OFF baseline: all arrays, all 8 bit planes, every column at 6 bits",
               "model": repo, "pruning": prune_info, "workload": workload, "prompts_or_sequences": len(lens),
               "lengths_in_out": lens, "decode_tokens": n_tok, "mean_context": ctx, "attention_context": ctx_attn,
               "pre_reduce_dies": ndie, "max_adc_code": max(int(g.maxcode.max()) for g in gm_mode[md].values()),
               "J_per_token": sum(E.values()), "J_breakdown": E,
               "tpot_ms": float(t_tok.mean() * 1e-6 + t_attn * 1e3), "tpot_ms_crossbar_only": float(t_tok.mean() * 1e-6),
               "t_attn_ms": t_attn * 1e3, "tok_s": 1e3 / float(t_tok.mean() * 1e-6 + t_attn * 1e3),
               "per_token": {"planes_per_group": c["planes"] / c["groups"],
                             "conv_skip_fraction": c["skipped"] / (c["array_passes"] * M),
                             "mean_adc_code": sum(b * n for b, n in enumerate(c["conv_code"])) / max(c["conversions"], 1),
                             "conversions": c["conversions"] / n_tok, "array_passes": c["array_passes"] / n_tok,
                             "tsv_bits": (c["dn_bits"] + c["up_bits"]) / n_tok},
               "counts_total": c, "static_s": t_static, "wall_s": time.time() - t0}
        stem = f"{key}{tag}_{workload.replace(':', '').replace('/', '-')}" + ("" if md == "sparse" else "_nosparsity")
        (OUT / f"workload_{stem}.json").write_text(json.dumps(res, indent=1))
        results[md] = res
    return results["sparse"] if "sparse" in results else results[modes[0]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--model", default="unsloth/Llama-3.2-1B")
    ap.add_argument("--workload", default="fixed:1024/1024")
    ap.add_argument("--prompts", type=int, default=4)
    ap.add_argument("--new", type=int, default=512)
    ap.add_argument("--ndie", type=int, default=NDIE_DEFAULT)
    ap.add_argument("--masks", default=None, help="pruning run directory (runs/<name>): apply its masks")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if a.validate:
        r = validate()
        print(json.dumps(r, indent=1))
        return
    r = run(a.model, a.workload, a.prompts, a.new, a.ndie, masks=a.masks)
    print(json.dumps({k: r[k] for k in ("model", "workload", "decode_tokens", "J_per_token", "tpot_ms", "tok_s",
                                        "max_adc_code", "per_token", "J_breakdown")}, indent=1))


if __name__ == "__main__":
    main()
