"""Input bit-plane passes a 32-row crossbar group really needs on real LLM activations. MEASURED.

Every linear layer's input is captured on WikiText-2 tokens (dense checkpoint), quantized to int8 symmetric with a
per-tensor scale (max |x| over these tokens / 127, as for the simulated tile), split into row groups of k inputs.
Baseline: 8 bit-serial passes (two's complement) per row group and token. The logic die sees the whole activation
vector before it drives the wordlines, so it can schedule fewer passes, all EXACT (no accuracy change):
  dyn      two's complement at the group's own width: planes above it only repeat the sign bit, so they merge into
           the sign plane (weight -2^(w-1))  ->  w passes, w = bits for the group's [min, max]
  dyn+zero dyn, also skipping planes whose bit is 0 in all k inputs
  sm+zero  sign-magnitude, a positive and a negative input pass (RAELLA-style), each skipping all-zero magnitude planes
Also reported: mean popcount of a driven plane (rows on per pass), which bounds the column sum and so the SAR start bit.

Streaming, so that 7B-class models fit in RAM: pass 1 runs the tokens and records max |x| per linear layer (the
per-tensor scale); pass 2 runs them again and accumulates the statistics chunk by chunk (nothing is stored).

Run:  python sim/sky130/act_bitplanes.py --model HuggingFaceTB/SmolLM2-135M [--k 32] [--tokens 4096]
      [--dtype bfloat16] [--device cpu]
Out:  sim/sky130/out/act_bitplanes_<model>_k<k>.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
SUMS = ("need", "dyn_zero", "sm_zero", "groups", "arr_sum", "arr_n", "slow_sum", "tokens")


def group_sums(q: np.ndarray, k: int) -> dict:
    """q: [tokens, in] int8 values. Returns sums (to be accumulated over chunks) of passes per (token, row group),
    the popcount histogram of driven planes, and per-array pass counts."""
    t, n = q.shape
    pad = (-n) % k
    if pad:
        q = np.concatenate([q, np.zeros((t, pad), q.dtype)], 1)
    g = q.reshape(t, -1, k).astype(np.int16)                         # [tokens, groups, k]
    lo, hi = g.min(-1), g.max(-1)
    # two's complement width covering [lo, hi]: w bits hold [-2^(w-1), 2^(w-1)-1]
    need = np.maximum(np.ceil(np.log2(np.maximum(hi + 1, -lo).clip(1))) + 1, 1).astype(int)
    need = np.where((lo == 0) & (hi == 0), 0, need)                  # an all-zero group needs no pass
    u = (g & 0xFF).astype(np.uint8)
    planes = np.stack([(u >> b) & 1 for b in range(8)], -1)          # [tokens, groups, k, 8]
    any_plane = planes.any(2)                                        # [tokens, groups, 8]
    inside = np.arange(8)[None, None, :] < need[..., None]
    # inside the width, the top plane is the sign plane; it is non-empty whenever a negative value exists
    dyn_zero = (any_plane & inside).sum(-1)
    pos, neg = np.clip(g, 0, None), np.clip(-g, 0, None)
    sm = sum(np.stack([((x >> b) & 1).any(-1) for b in range(7)], -1).sum(-1) for x in (pos, neg))
    pc = planes.sum(2)                                               # popcount per (token, group, plane)
    # time: an array holds 128 rows = 128/k row groups, done one after another; all arrays of a layer run in
    # parallel, so the layer waits for its slowest array (most passes summed over its row groups)
    per_arr = 128 // k
    padg = (-need.shape[1]) % per_arr
    nd = np.concatenate([need, np.zeros((t, padg), int)], 1) if padg else need
    arr = nd.reshape(t, -1, per_arr).sum(-1)                         # [tokens, arrays] passes per array
    return {"need": float(need.sum()), "dyn_zero": float(dyn_zero.sum()), "sm_zero": float(sm.sum()),
            "groups": int(t * g.shape[1]), "arr_sum": float(arr.sum()), "arr_n": int(arr.size),
            "slow_sum": float(arr.max(1).sum()), "tokens": int(t),
            "pc_hist": np.bincount(pc[any_plane].ravel(), minlength=k + 1)[: k + 1].astype(np.int64)}


def finish(s: dict, k: int) -> dict:
    h = s["pc_hist"]
    n = h.sum()
    cdf = np.cumsum(h) / max(n, 1)
    return {"dyn": s["need"] / s["groups"], "dyn_zero": s["dyn_zero"] / s["groups"], "sm_zero": s["sm_zero"] / s["groups"],
            "array_passes_baseline": 8 * (128 // k), "array_passes_mean": s["arr_sum"] / s["arr_n"],
            "array_passes_slowest": s["slow_sum"] / s["tokens"], "groups": int(s["groups"]),
            "popcount_mean_driven": float((h * np.arange(k + 1)).sum() / max(n, 1)),
            "popcount_p99_driven": float(np.searchsorted(cdf, 0.99)) if n else 0.0}


def summarize(sums: dict, k: int) -> dict:
    per_layer = {n: finish(s, k) for n, s in sums.items()}
    per_proj: dict[str, list[dict]] = {}
    for n, r in per_layer.items():
        per_proj.setdefault(n.rsplit(".", 1)[-1], []).append(r)
    g_tot = sum(r["groups"] for r in per_layer.values())
    mean = {kk: sum(r[kk] * r["groups"] for r in per_layer.values()) / g_tot for kk in ("dyn", "dyn_zero", "sm_zero")}
    return {"mean_passes": mean, "speedup_vs_8": {kk: 8 / v for kk, v in mean.items()},
            "popcount_mean_driven": float(sum(r["popcount_mean_driven"] * r["groups"] for r in per_layer.values()) / g_tot),
            # each projection is one step of the token's critical path: its time = its slowest array
            "time_speedup_slowest_array": float(sum(r["array_passes_baseline"] for r in per_layer.values())
                                                / sum(r["array_passes_slowest"] for r in per_layer.values())),
            "per_projection": {p: {kk: float(np.average([r[kk] for r in rs], weights=[r["groups"] for r in rs]))
                                   for kk in ("dyn", "dyn_zero", "sm_zero", "popcount_mean_driven",
                                              "array_passes_mean", "array_passes_slowest")}
                               for p, rs in per_proj.items()}}


def show(o: dict) -> None:
    print(json.dumps({kk: o[kk] for kk in ("mean_passes", "speedup_vs_8", "popcount_mean_driven",
                                           "time_speedup_slowest_array")}, indent=1))
    for p, v in o["per_projection"].items():
        print(f"  {p:10s} dyn {v['dyn']:.2f}  dyn+zero {v['dyn_zero']:.2f}  sm+zero {v['sm_zero']:.2f}  "
              f"popcount {v['popcount_mean_driven']:.1f}  slowest array {v['array_passes_slowest']:.1f}/32")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--tokens", type=int, default=4096)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float32", help="weights/activations dtype for the forward pass")
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--permute", action="store_true",
                    help="also evaluate a static input-row permutation (channels sorted by mean |x| on the first half "
                         "of the tokens), both orderings measured on the held-out second half -> ..._perm.json")
    a = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=getattr(torch, a.dtype)).to(a.device).eval()
    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
    ids = tok(text, return_tensors="pt").input_ids[:, : a.tokens]
    lins = [(n, m) for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and ".layers." in n]
    half = (ids.shape[1] // 2 // a.chunk) * a.chunk
    assert not a.permute or 0 < half < ids.shape[1], "need at least two chunks for --permute"
    cur = {"s": 0}
    amax: dict[str, float] = {}
    chsum: dict[str, np.ndarray] = {}
    sums: dict[str, dict[str, dict]] = {}
    perm: dict[str, np.ndarray] = {}

    def run(hook) -> None:
        hs = [m.register_forward_hook(lambda m, inp, out, name=n: hook(name, inp[0].reshape(-1, inp[0].shape[-1])))
              for n, m in lins]
        with torch.no_grad():
            for s in range(0, ids.shape[1], a.chunk):
                cur["s"] = s
                model(ids[:, s:s + a.chunk].to(a.device))
        for h in hs:
            h.remove()

    def rec_max(name: str, x: torch.Tensor) -> None:
        amax[name] = max(amax.get(name, 0.0), float(x.abs().max()))
        if a.permute and cur["s"] < half:                            # calibration tokens: per-channel mean |x|
            chsum[name] = chsum.get(name, 0.0) + x.float().abs().sum(0).cpu().numpy().astype(np.float64)

    def rec_stats(name: str, x: torch.Tensor) -> None:
        if a.permute and cur["s"] < half:                            # evaluate on held-out tokens only
            return
        scale = amax[name] / 127.0 or 1.0
        q = torch.clamp(torch.round(x.float() / scale), -127, 127).to(torch.int8).cpu().numpy()
        for order, p in [("identity", None)] + ([("sorted", perm[name])] if a.permute else []):
            r = group_sums(q if p is None else q[:, p], a.k)
            acc = sums.setdefault(order, {}).setdefault(name, {kk: 0 for kk in SUMS} | {"pc_hist": np.zeros(a.k + 1, np.int64)})
            for kk in SUMS:
                acc[kk] += r[kk]
            acc["pc_hist"] += r["pc_hist"]

    run(rec_max)       # pass 1: per-tensor scales (all tokens); channel statistics (calibration half)
    perm.update({n: np.argsort(-v, kind="stable") for n, v in chsum.items()})
    run(rec_stats)     # pass 2: statistics
    head = {"evidence": "MEASURED activations (dense checkpoint, WikiText-2 test tokens); int8 per-tensor symmetric",
            "model": a.model, "k": a.k, "tokens": int(ids.shape[1]), "forward_dtype": a.dtype, "baseline_passes": 8}
    stem = f"act_bitplanes_{a.model.split('/')[-1].lower()}_k{a.k}"
    if not a.permute:
        out = head | summarize(sums["identity"], a.k)
        (HERE / "out" / f"{stem}.json").write_text(json.dumps(out, indent=1))
        show(out)
        return
    out = head | {"calibration_tokens": half, "eval_tokens": int(ids.shape[1]) - half,
                  "permutation": "per linear layer input: channels sorted by mean |x| over the calibration tokens "
                                 "(static, set at programming time; weight rows permuted the same way: exact)",
                  "orderings": {o: summarize(sv, a.k) for o, sv in sums.items()}}
    (HERE / "out" / f"{stem}_perm.json").write_text(json.dumps(out, indent=1))
    for o, v in out["orderings"].items():
        print(f"== {o}")
        show(v)


if __name__ == "__main__":
    main()
