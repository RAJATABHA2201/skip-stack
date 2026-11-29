"""Layer-streamed Wanda / magnitude pruning and WikiText-2 perplexity for Llama-family models.

Only ONE decoder layer is materialised at a time; weights are read lazily from the
safetensors checkpoint and released after use. Llama-2-7B therefore prunes and evaluates
on a 16 GB Apple-silicon laptop (peak ~ one layer + one activation buffer).

Patterns (all computed on the Wanda metric |W| * ||X_in||, or |W| with --method magnitude):
  unstructured  : per-output-row ranking (Wanda default)
  N:M           : keep N of every M consecutive INPUT weights (e.g. 2:4, 4:8)
  blockB        : prune whole BxB blocks of W (e.g. block32) — crossbar-aligned pattern, ranked per matrix
  sgG-N:M       : one N:M input mask shared by each group of G output channels (one crossbar array's columns);
                  sgrG-N:M regroups similar output channels first. sgG-u / sgrG-u: each group keeps its top
                  (1 - sparsity) input rows. Pruned rows are zero for the whole array, so only kept rows are stored
  oblockB       : as blockB, but every group of B outputs keeps the same number of input blocks
                  (output-balanced, the block analogue of Wanda's per-output ranking)

Outputs in --out:
  masks/layer_XXX.npz   per projection: <name>.keep (packbits of the [out,in] keep-mask),
                        <name>.shape, <name>.act (Wanda input-channel L2 norm, fp16)
  meta.json             config, achieved sparsity per projection, perplexity

Examples:
  python -m skipstack.prune prune --model smollm2-135m --pattern unstructured --sparsity 0.5 --eval
  python -m skipstack.prune prune --model llama-2-7b   --pattern 2:4 --out runs/l2-7b_wanda_2-4
  python -m skipstack.prune eval  --model llama-2-7b   [--masks runs/l2-7b_wanda_2-4]
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from accelerate import init_empty_weights
from accelerate.utils import set_module_tensor_to_device
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from .workload import MODELS

DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def free_memory() -> None:
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# --------------------------------------------------------------------------- model streaming
class StreamedLM:
    """A causal LM whose decoder layers live on the meta device until explicitly loaded."""

    def __init__(self, repo: str, dtype: torch.dtype, device: torch.device):
        self.path = Path(snapshot_download(repo, allow_patterns=["*.json", "*.safetensors", "tokenizer*", "*.model"]))
        self.config = AutoConfig.from_pretrained(self.path)
        self.config.use_cache = False
        self.dtype, self.device = dtype, device
        with init_empty_weights():
            self.model = AutoModelForCausalLM.from_config(self.config, attn_implementation="sdpa")
        self.model.eval()
        self.tok = AutoTokenizer.from_pretrained(self.path)

        index = self.path / "model.safetensors.index.json"
        if index.exists():
            self.wmap = json.loads(index.read_text())["weight_map"]
        else:
            with safe_open(self.path / "model.safetensors", "pt") as h:
                self.wmap = {k: "model.safetensors" for k in h.keys()}
        self._handles: dict[str, object] = {}

        # Materialise everything outside the decoder stack (embeddings, final norm, lm_head, rotary buffers).
        for name, _ in list(self.model.named_parameters()):
            if ".layers." not in name and name in self.wmap:
                self._set(name)
        if getattr(self.config, "tie_word_embeddings", False):
            self.model.lm_head.weight = self.model.model.embed_tokens.weight
        for name, buf in list(self.model.named_buffers()):
            set_module_tensor_to_device(self.model, name, device, value=buf)
        left = [n for n, p in self.model.named_parameters() if ".layers." not in n and p.is_meta]
        if left:
            raise RuntimeError(f"unmaterialised non-layer parameters: {left}")

    @property
    def layers(self) -> nn.ModuleList:
        return self.model.model.layers

    def _get(self, key: str) -> torch.Tensor:
        f = self.wmap[key]
        if f not in self._handles:
            self._handles[f] = safe_open(self.path / f, "pt", device="cpu")
        return self._handles[f].get_tensor(key)

    def _set(self, name: str) -> None:
        # dtype= explicitly: without it accelerate casts the value to the meta parameter's dtype, which transformers 5
        # takes from the checkpoint config (bfloat16 for SmolLM2), silently ignoring --dtype and mixing dtypes
        set_module_tensor_to_device(self.model, name, self.device, value=self._get(name).to(self.dtype), dtype=self.dtype)

    def load_layer(self, i: int) -> nn.Module:
        for n, _ in self.layers[i].named_parameters():
            self._set(f"model.layers.{i}.{n}")
        return self.layers[i]

    def unload_layer(self, i: int) -> None:
        for n, _ in self.layers[i].named_parameters():
            set_module_tensor_to_device(self.model, f"model.layers.{i}.{n}", "meta")
        free_memory()


class _Stop(Exception):
    pass


@torch.no_grad()
def embed(lm: StreamedLM, samples: list[torch.Tensor]):
    """Run the model up to layer 0 and capture its hidden-state inputs plus the call kwargs
    (rotary position embeddings, masks, cache positions) that every layer receives."""
    cap: dict = {}

    class Catcher(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def __getattr__(self, n):  # forward attributes such as `attention_type`
            try:
                return super().__getattr__(n)
            except AttributeError:
                return getattr(self.m, n)

        def forward(self, x, *args, **kw):
            cap["x"], cap["args"], cap["kw"] = x, args, kw
            raise _Stop

    orig = lm.layers[0]
    lm.layers[0] = Catcher(orig)
    h = None
    try:
        for j, s in enumerate(samples):
            try:
                lm.model.model(s.to(lm.device), use_cache=False)
            except _Stop:
                pass
            if h is None:
                h = torch.empty((len(samples), *cap["x"].shape[1:]), dtype=lm.dtype, device=lm.device)
            h[j] = cap["x"][0]
    finally:
        lm.layers[0] = orig
    return h, cap["args"], cap["kw"]


def layer_forward(layer: nn.Module, x: torch.Tensor, args, kw) -> torch.Tensor:
    out = layer(x, *args, **kw)
    return out[0] if isinstance(out, tuple) else out


# --------------------------------------------------------------------------- data
def get_calibration(tok, n: int, seqlen: int, source: str, seed: int) -> list[torch.Tensor]:
    from datasets import load_dataset

    rng = random.Random(seed)
    if source == "wikitext":  # lines are < 1K tokens: sample windows of the concatenated split (as Wanda/SparseGPT)
        data = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
        ids = tok("\n\n".join(data["text"]), return_tensors="pt").input_ids
        starts = [rng.randrange(ids.shape[1] - seqlen) for _ in range(n)]
        return [ids[:, s : s + seqlen] for s in starts]
    data = load_dataset("allenai/c4", data_files={"train": "en/c4-train.00000-of-01024.json.gz"}, split="train")
    out = []
    while len(out) < n:
        ids = tok(data[rng.randrange(len(data))]["text"], return_tensors="pt").input_ids
        if ids.shape[1] > seqlen:
            s = rng.randrange(ids.shape[1] - seqlen)
            out.append(ids[:, s : s + seqlen])
    return out


def get_wikitext_test(tok, seqlen: int, limit: int | None) -> list[torch.Tensor]:
    from datasets import load_dataset

    test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    ids = tok("\n\n".join(test["text"]), return_tensors="pt").input_ids
    n = ids.shape[1] // seqlen
    if limit:
        n = min(n, limit)
    return [ids[:, i * seqlen : (i + 1) * seqlen] for i in range(n)]


# --------------------------------------------------------------------------- masks
def output_groups(metric: torch.Tensor, g: int, regroup: bool) -> list[torch.Tensor]:
    """Groups of g output channels = the columns of one crossbar array (the last group may be smaller).
    regroup=False: consecutive channels. regroup=True: channels with similar input-importance profiles together
    (recursive bisection on the leading principal component of each channel's normalized Wanda metric; balanced:
    every group but the last holds exactly g channels). Permuting output channels is exact: the logic die writes
    each output back to its original position."""
    out_f = metric.shape[0]
    idx = torch.arange(out_f)
    if not regroup:
        return [idx[s:s + g] for s in range(0, out_f, g)]
    feat = metric / metric.sum(1, keepdim=True).clamp_min(1e-12)
    groups: list[torch.Tensor] = []

    def split(ix: torch.Tensor) -> None:
        if len(ix) <= g:
            groups.append(ix)
            return
        left = (math.ceil(len(ix) / g) // 2) * g
        x = feat[ix] - feat[ix].mean(0, keepdim=True)
        _, _, v = torch.pca_lowrank(x, q=1, center=False, niter=4)
        order = torch.argsort(x @ v[:, 0], stable=True)
        split(ix[order[:left]])
        split(ix[order[left:]])

    split(idx)
    return groups


def shared_group_mask(metric: torch.Tensor, pattern: str, sparsity: float) -> tuple[torch.Tensor, torch.Tensor]:
    """'sg<G>-N:M' / 'sgr<G>-N:M': one N:M mask (along the inputs) shared by each group of G output channels;
    'sg<G>-u' / 'sgr<G>-u': each group keeps its top (1 - sparsity) input rows (any rows: the logic die gathers them).
    Either way a group's pruned rows are zero for ALL its columns, so the array stores only the kept rows.
    Group score per input = sum of the Wanda metric over the group's channels. Returns (keep, group id per channel)."""
    head, rule = pattern.split("-", 1)
    regroup = head.startswith("sgr")
    g = int(head[3:] if regroup else head[2:])
    out_f, in_f = metric.shape
    keep = torch.zeros_like(metric, dtype=torch.bool)
    gid = torch.zeros(out_f, dtype=torch.int32)
    for k, ix in enumerate(output_groups(metric, g, regroup)):
        score = metric[ix].sum(0)
        if rule == "u":
            sel = torch.ones(in_f, dtype=torch.bool)
            n_drop = int(in_f * sparsity)
            if n_drop:
                sel[torch.sort(score, stable=True).indices[:n_drop]] = False
        else:
            n, m = map(int, rule.split(":"))
            gs = score.view(in_f // m, m)
            sel = torch.zeros_like(gs, dtype=torch.bool)
            sel.scatter_(1, torch.topk(gs, n, dim=1).indices, True)
            sel = sel.view(in_f)
        keep[ix] = sel[None, :]
        gid[ix] = k
    return keep, gid


def make_keep_mask(metric: torch.Tensor, pattern: str, sparsity: float) -> torch.Tensor:
    """metric: [out, in] fp32 on CPU, larger = more important. Returns bool keep-mask."""
    out_f, in_f = metric.shape
    if pattern.startswith("sg"):
        return shared_group_mask(metric, pattern, sparsity)[0]
    if pattern == "unstructured":
        k = int(in_f * sparsity)
        keep = torch.ones_like(metric, dtype=torch.bool)
        if k:
            idx = torch.sort(metric, dim=1, stable=True).indices[:, :k]
            keep.scatter_(1, idx, False)
        return keep
    if ":" in pattern:
        n, m = map(int, pattern.split(":"))
        if in_f % m:
            raise ValueError(f"in_features {in_f} not divisible by M={m}")
        g = metric.view(out_f, in_f // m, m)
        keep = torch.zeros_like(g, dtype=torch.bool)
        keep.scatter_(2, torch.topk(g, n, dim=2).indices, True)
        return keep.view(out_f, in_f)
    if pattern.startswith(("block", "oblock")):
        balanced = pattern.startswith("o")
        b = int(pattern.removeprefix("o")[5:])
        po, pi = math.ceil(out_f / b) * b, math.ceil(in_f / b) * b
        padded = torch.zeros(po, pi)
        padded[:out_f, :in_f] = metric
        cnt = torch.zeros(po, pi)
        cnt[:out_f, :in_f] = 1
        shape = (po // b, b, pi // b, b)
        score = padded.view(shape).sum((1, 3)) / cnt.view(shape).sum((1, 3))
        kb = torch.ones_like(score, dtype=torch.bool)
        if balanced:  # rank the input blocks within each output block-row
            k = int(round(score.shape[1] * sparsity))
            if k:
                kb.scatter_(1, torch.sort(score, dim=1, stable=True).indices[:, :k], False)
        else:
            k = int(round(score.numel() * sparsity))
            kb.view(-1)[torch.sort(score.flatten(), stable=True).indices[:k]] = False
        keep = kb.repeat_interleave(b, 0).repeat_interleave(b, 1)
        return keep[:out_f, :in_f].contiguous()
    raise ValueError(f"unknown pattern {pattern}")


def pattern_sparsity(pattern: str, sparsity: float) -> float:
    if pattern.startswith("sg"):                     # sgG-N:M or sgG-u (shared-group masks)
        rule = pattern.split("-", 1)[1]
        if rule == "u":
            return sparsity
        n, m = map(int, rule.split(":"))
        return 1 - n / m
    if ":" in pattern:
        n, m = map(int, pattern.split(":"))
        return 1 - n / m
    return sparsity


def load_masks(mask_dir: Path, i: int) -> dict[str, torch.Tensor]:
    z = np.load(mask_dir / "masks" / f"layer_{i:03d}.npz")
    out = {}
    for key in z.files:
        if key.endswith(".keep"):
            name = key[: -len(".keep")]
            shape = tuple(z[f"{name}.shape"])
            out[name] = torch.from_numpy(np.unpackbits(z[key], count=int(np.prod(shape))).reshape(shape).astype(bool))
    return out


# --------------------------------------------------------------------------- commands
@torch.no_grad()
def prune(lm: StreamedLM, samples, pattern: str, sparsity: float, method: str, out: Path,
          dense_layers: frozenset[int] = frozenset()) -> dict:
    (out / "masks").mkdir(parents=True, exist_ok=True)
    h, args, kw = embed(lm, samples)
    stats_all = {}
    for i in range(len(lm.layers)):
        t0 = time.time()
        layer = lm.load_layer(i)
        lins = {n: m for n, m in layer.named_modules() if isinstance(m, nn.Linear)}
        sq = {n: torch.zeros(m.in_features, device=lm.device) for n, m in lins.items()}

        def hook(n):
            def f(mod, inp, _out):
                x = inp[0].reshape(-1, inp[0].shape[-1]).float()
                sq[n] += (x * x).sum(0)
            return f

        handles = [m.register_forward_hook(hook(n)) for n, m in lins.items()] if method == "wanda" else []
        if handles:
            for j in range(h.shape[0]):
                layer_forward(layer, h[j : j + 1], args, kw)
            for hd in handles:
                hd.remove()

        save = {}
        for n, m in lins.items():
            W = m.weight.data
            act = sq[n].sqrt().cpu()
            metric = W.abs().float().cpu()
            if method == "wanda":
                metric *= act[None, :]
            # dense layers still get an (all-ones) mask so tile statistics count them as dense arrays
            if i in dense_layers:
                keep = torch.ones_like(metric, dtype=torch.bool)
            elif pattern.startswith("sg"):
                keep, gid = shared_group_mask(metric, pattern, sparsity)
                save[f"{n}.group"] = gid.numpy().astype(np.int16)        # crossbar array (column group) per output
            else:
                keep = make_keep_mask(metric, pattern, sparsity)
            save[f"{n}.retained_metric"] = np.float32((metric * keep).sum() / metric.sum())
            W.mul_(keep.to(W.device, W.dtype))
            save[f"{n}.keep"] = np.packbits(keep.numpy().ravel())
            save[f"{n}.shape"] = np.array(keep.shape)
            save[f"{n}.act"] = act.half().numpy()
            stats_all[f"layers.{i}.{n}"] = 1 - keep.float().mean().item()
        np.savez(out / "masks" / f"layer_{i:03d}.npz", **save)

        for j in range(h.shape[0]):  # propagate through the PRUNED layer, in place
            h[j : j + 1] = layer_forward(layer, h[j : j + 1], args, kw)
        lm.unload_layer(i)
        print(f"  layer {i:3d}/{len(lm.layers)}  {time.time()-t0:5.1f}s  "
              f"sparsity {np.mean([v for k, v in stats_all.items() if k.startswith(f'layers.{i}.')]):.3f}", flush=True)
    del h
    free_memory()
    return stats_all


@torch.no_grad()
def perplexity(lm: StreamedLM, samples, mask_dir: Path | None) -> float:
    h, args, kw = embed(lm, samples)
    for i in range(len(lm.layers)):
        layer = lm.load_layer(i)
        if mask_dir is not None:
            for n, keep in load_masks(mask_dir, i).items():
                w = layer.get_submodule(n).weight.data
                w.mul_(keep.to(w.device, w.dtype))
        for j in range(h.shape[0]):
            h[j : j + 1] = layer_forward(layer, h[j : j + 1], args, kw)
        lm.unload_layer(i)
    nll, cnt = 0.0, 0
    for j, s in enumerate(samples):
        logits = lm.model.lm_head(lm.model.model.norm(h[j : j + 1])).float()
        tgt = s.to(lm.device)[:, 1:]
        nll += nn.functional.cross_entropy(logits[0, :-1], tgt[0], reduction="sum").item()
        cnt += tgt.numel()
    del h
    free_memory()
    return math.exp(nll / cnt)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prune", "eval"])
    ap.add_argument("--model", required=True, help=f"one of {list(MODELS)} or a HF repo id")
    ap.add_argument("--pattern", default="unstructured", help="unstructured | N:M | blockB")
    ap.add_argument("--sparsity", type=float, default=0.5, help="ignored for N:M")
    ap.add_argument("--method", default="wanda", choices=["wanda", "magnitude"])
    ap.add_argument("--nsamples", type=int, default=128)
    ap.add_argument("--seqlen", type=int, default=2048)
    ap.add_argument("--calib", default="c4", choices=["c4", "wikitext"])
    ap.add_argument("--dtype", default="float16", choices=list(DTYPES))
    ap.add_argument("--eval", action="store_true", help="evaluate WikiText-2 perplexity after pruning")
    ap.add_argument("--eval-limit", type=int, default=None, help="cap number of eval sequences (quick checks)")
    ap.add_argument("--masks", type=Path, default=None, help="(eval) run directory whose masks to apply")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dense-layers", default="", help="comma-separated decoder layers left unpruned, e.g. 0")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    repo = MODELS[a.model].hf_repo if a.model in MODELS else a.model
    dev = pick_device()
    lm = StreamedLM(repo, DTYPES[a.dtype], dev)
    seqlen = min(a.seqlen, getattr(lm.config, "max_position_embeddings", a.seqlen))
    print(f"{repo}  device={dev}  dtype={a.dtype}  layers={len(lm.layers)}  seqlen={seqlen}")

    if a.cmd == "eval":
        ppl = perplexity(lm, get_wikitext_test(lm.tok, seqlen, a.eval_limit), a.masks)
        print(f"WikiText-2 perplexity ({'dense' if a.masks is None else a.masks}): {ppl:.3f}")
        if a.masks is not None:
            meta_p = a.masks / "meta.json"
            meta = json.loads(meta_p.read_text())
            meta["ppl_wikitext2"] = ppl
            meta["eval_limit"] = a.eval_limit
            meta_p.write_text(json.dumps(meta, indent=1))
        return

    dense_layers = frozenset(int(x) for x in a.dense_layers.split(",") if x)
    tag = a.pattern.replace(":", "-") + ("" if ":" in a.pattern else f"_s{int(round(a.sparsity*100))}")
    tag += "_dense" + "-".join(map(str, sorted(dense_layers))) if dense_layers else ""
    out = a.out or Path("runs") / f"{a.model.split('/')[-1]}_{a.method}_{tag}"
    t0 = time.time()
    samples = get_calibration(lm.tok, a.nsamples, seqlen, a.calib, a.seed)
    per_proj = prune(lm, samples, a.pattern, a.sparsity, a.method, out, dense_layers)
    meta = {
        "model": a.model, "repo": repo, "method": a.method, "pattern": a.pattern,
        "target_sparsity": pattern_sparsity(a.pattern, a.sparsity),
        "achieved_sparsity": float(np.mean(list(per_proj.values()))),
        "dense_layers": sorted(dense_layers), "nsamples": a.nsamples, "seqlen": seqlen, "calib": a.calib, "seed": a.seed,
        "prune_seconds": round(time.time() - t0, 1), "per_projection_sparsity": per_proj,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"masks -> {out}  ({meta['prune_seconds']}s)")
    if a.eval:
        lm2 = StreamedLM(repo, DTYPES[a.dtype], dev)  # fresh, unpruned weights; masks applied on load
        ppl = perplexity(lm2, get_wikitext_test(lm2.tok, seqlen, a.eval_limit), out)
        meta["ppl_wikitext2"], meta["eval_limit"] = ppl, a.eval_limit
        (out / "meta.json").write_text(json.dumps(meta, indent=1))
        print(f"WikiText-2 perplexity: {ppl:.3f}")


if __name__ == "__main__":
    main()
