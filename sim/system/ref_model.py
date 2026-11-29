"""SkipStack connected-system reference model and testbench stimulus (SmolLM2-135M, real weights, WikiText-2 tokens).

Numerics of the system (what the hardware computes, the analog part assumed ideal as in the bit-true crossbar model):
  * weights int8, symmetric per output channel; every decoder linear layer and lm_head on the crossbars
  * activations int8, symmetric per token (absmax) at every crossbar input, done by the host
  * GEMV exact in integers (crossbar + weight-aware ADC + shift-and-add + partial-sum reduce: bit-true, no clipping)
  * KV cache int8 with static per-layer scales (calibrated on other WikiText-2 text); attention next to the DRAM
    banks in IEEE double, in the exact operation order of sim/system/models/dram_die.v; its output is int8 with a
    static per-layer scale and feeds o_proj directly
  * RMSNorm, RoPE, SiLU, residual adds in float64 (host)
Outputs:
  out/stim/*.hex + info.json   per-token decode of the first --layers layers for --tokens tokens (exact attention)
  out/system_accuracy.json      whole-model WikiText-2 perplexity: float model vs the system numerics (--eval-tokens)
Run:  python sim/system/ref_model.py [--layers 2] [--tokens 6] [--eval-tokens 1024]
"""
from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
STIM = OUT / "stim"
REPO = "HuggingFaceTB/SmolLM2-135M"
K, M = 32, 128
PROJS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


# ---------------------------------------------------------------- quantization (host side)
def quant_w(W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """W [out, in] float -> int8 [in, out] (crossbar orientation), per-output-channel scale."""
    s = np.abs(W).max(1) / 127.0
    s[s == 0] = 1.0
    return np.clip(np.round(W / s[:, None]), -127, 127).astype(np.int64).T.copy(), s


def quant_tok(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """per-row (token) absmax int8; x [..., d]"""
    s = np.abs(x).max(-1, keepdims=True) / 127.0
    s[s == 0] = 1.0
    return np.clip(np.round(x / s), -127, 127).astype(np.int64), s[..., 0]


def quant_static(x: np.ndarray, s: float) -> np.ndarray:
    return np.clip(np.round(x / s), -127, 127).astype(np.int64)


def requant(acc: np.ndarray) -> tuple[int, int, np.ndarray]:
    """L1 requantization parameters for a GEMV output and the int8 it must produce (same formula as psum_reduce.v)."""
    shift = 16
    scale = int(np.clip(round(127 * (1 << shift) / max(int(np.abs(acc).max()), 1)), 1, 65535))
    q = [(int(a) * scale + (1 << (shift - 1))) >> shift for a in acc]
    return scale, shift, np.clip(np.array(q), -128, 127)


# ---------------------------------------------------------------- model pieces
def apply_masks(hf, mask_dir) -> dict:
    """Zero the pruned weights of every decoder layer (skipstack/prune.py masks: masks/layer_XXX.npz, per projection a
    packbits keep-mask of the [out, in] weight). lm_head and embeddings are not pruned."""
    n_zero = n_all = 0
    for i, L in enumerate(hf.model.layers):
        z = np.load(Path(mask_dir) / "masks" / f"layer_{i:03d}.npz")
        for key in z.files:
            if not key.endswith(".keep"):
                continue
            name = key[: -len(".keep")]
            shape = tuple(int(v) for v in z[f"{name}.shape"])
            keep = np.unpackbits(z[key], count=int(np.prod(shape))).reshape(shape).astype(bool)
            w = L.get_submodule(name).weight
            assert tuple(w.shape) == shape, (i, name, w.shape, shape)
            with torch.no_grad():
                w[torch.from_numpy(~keep)] = 0
            n_zero += int((~keep).sum())
            n_all += keep.size
    return {"masks": str(mask_dir), "pruned_fraction": n_zero / max(n_all, 1)}


class Model:
    def __init__(self, repo: str = REPO, masks=None):
        from transformers import AutoConfig, AutoModelForCausalLM
        self.cfg = AutoConfig.from_pretrained(repo)
        rp = getattr(self.cfg, "rope_parameters", None) or getattr(self.cfg, "rope_scaling", None) or {}
        assert rp.get("rope_type", "default") == "default", f"rope scaling not implemented: {rp}"
        hf = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float32).eval()
        self.prune_info = apply_masks(hf, masks) if masks else None
        self.hf = hf
        c = self.cfg
        self.d, self.nh, self.nkv = c.hidden_size, c.num_attention_heads, c.num_key_value_heads
        self.hd = c.hidden_size // c.num_attention_heads
        self.eps, self.theta = c.rms_norm_eps, rp.get("rope_theta", getattr(c, "rope_theta", None))
        g = lambda t: t.detach().double().numpy()
        self.emb = g(hf.model.embed_tokens.weight)
        self.lm = g(hf.lm_head.weight)
        self.norm = g(hf.model.norm.weight)
        self.layers = []
        for L in hf.model.layers:
            mods = {**{p: getattr(L.self_attn, p) for p in PROJS[:4]}, **{p: getattr(L.mlp, p) for p in PROJS[4:]}}
            ent = {"ln1": g(L.input_layernorm.weight), "ln2": g(L.post_attention_layernorm.weight)}
            for p, m in mods.items():
                assert m.bias is None
                ent[p] = g(m.weight)
                ent[p + "_q"], ent[p + "_s"] = quant_w(ent[p])
            self.layers.append(ent)
        self.lm_q, self.lm_s = quant_w(self.lm)

    def rms(self, x, w):
        return x / np.sqrt(np.mean(x * x, -1, keepdims=True) + self.eps) * w

    def rope(self, x, pos):
        """x [..., n_heads, hd], pos [...] or int"""
        inv = 1.0 / (self.theta ** (np.arange(0, self.hd, 2, dtype=np.float64) / self.hd))
        f = np.asarray(pos, np.float64)[..., None] * inv
        emb = np.concatenate([f, f], -1)[..., None, :]
        h = self.hd // 2
        rot = np.concatenate([-x[..., h:], x[..., :h]], -1)
        return x * np.cos(emb) + rot * np.sin(emb)

    def lin(self, L, p, x, quant):
        """x [N, in] float -> (y float, x int8, acc int) ; quant: int8 per token x int8 per channel, exact integers"""
        if not quant:
            return x @ L[p].T, None, None
        xq, xs = quant_tok(x)
        acc = (xq.astype(np.float64) @ L[p + "_q"].astype(np.float64)).astype(np.int64)  # exact (< 2^53)
        return acc * xs[:, None] * L[p + "_s"][None, :], xq, acc


def attention_dram(q, kc, vc, qs, ks, vs, os_, nh, nkv, hd):
    """Exactly dram_die.v: q int8 [nh*hd], kc/vc int8 [P, nkv*hd]; returns int8 [nh*hd]."""
    grp, P = nh // nkv, kc.shape[0]
    div = math.sqrt(hd)
    o = np.zeros(nh * hd, np.int64)
    for h in range(nh):
        kh = h // grp
        sc = []
        for p in range(P):
            si = int(np.dot(q[h * hd:(h + 1) * hd], kc[p, kh * hd:(kh + 1) * hd]))
            sc.append(si * qs * ks / div)
        m = max(sc)
        e, den = [], 0.0
        for p in range(P):
            e.append(math.exp(sc[p] - m))
            den = den + e[p]
        for d in range(hd):
            acc = 0.0
            for p in range(P):
                acc = acc + (e[p] / den) * (int(vc[p, kh * hd + d]) * vs)
            x = math.floor(acc / os_ + 0.5)
            o[h * hd + d] = 127 if x > 127 else -127 if x < -127 else int(x)
    return o


def forward_seq(mdl: Model, ids: np.ndarray, quant: bool, scales: list | None = None, collect: bool = False,
                n_layers: int | None = None):
    """Whole sequence at once (causal): float model, or the system numerics (vectorized attention)."""
    N = len(ids)
    H = mdl.emb[ids].copy()
    pos = np.arange(N)
    nh, nkv, hd = mdl.nh, mdl.nkv, mdl.hd
    grp = nh // nkv
    mx = []
    mask = np.triu(np.full((N, N), -np.inf), 1)
    for li, L in enumerate(mdl.layers[:n_layers]):
        X = mdl.rms(H, L["ln1"])
        Q = mdl.lin(L, "q_proj", X, quant)[0].reshape(N, nh, hd)
        Kk = mdl.lin(L, "k_proj", X, quant)[0].reshape(N, nkv, hd)
        V = mdl.lin(L, "v_proj", X, quant)[0].reshape(N, nkv, hd)
        Q, Kk = mdl.rope(Q, pos), mdl.rope(Kk, pos)
        if quant:
            ks, vs, os_ = scales[li]
            Kq, Vq = quant_static(Kk, ks), quant_static(V, vs)
            Qq, qs = quant_tok(Q.reshape(N, -1))
            Qq = Qq.reshape(N, nh, hd)
            Kr = np.repeat(Kq, grp, 1).astype(np.float64)
            S = np.einsum("ihd,phd->hip", Qq.astype(np.float64), Kr) * qs[None, :, None] * ks / math.sqrt(hd)
            S = S + mask[None]
            P_ = np.exp(S - S.max(-1, keepdims=True))
            P_ /= P_.sum(-1, keepdims=True)
            O = np.einsum("hip,phd->ihd", P_, np.repeat(Vq, grp, 1) * vs).reshape(N, -1)
            Oq = np.clip(np.floor(O / os_ + 0.5), -127, 127).astype(np.int64)
            acc = (Oq.astype(np.float64) @ L["o_proj_q"].astype(np.float64))
            H = H + acc * os_ * L["o_proj_s"][None, :]
        else:
            Kr, Vr = np.repeat(Kk, grp, 1), np.repeat(V, grp, 1)
            S = np.einsum("ihd,phd->hip", Q, Kr) / math.sqrt(hd) + mask[None]
            P_ = np.exp(S - S.max(-1, keepdims=True))
            P_ /= P_.sum(-1, keepdims=True)
            O = np.einsum("hip,phd->ihd", P_, Vr).reshape(N, -1)
            if collect:
                mx.append((np.abs(Kk).max(), np.abs(V).max(), np.abs(O).max()))
            H = H + O @ L["o_proj"].T
        X2 = mdl.rms(H, L["ln2"])
        G = mdl.lin(L, "gate_proj", X2, quant)[0]
        U = mdl.lin(L, "up_proj", X2, quant)[0]
        A = G / (1.0 + np.exp(-G)) * U
        H = H + mdl.lin(L, "down_proj", A, quant)[0]
    if n_layers is not None:
        return H, mx
    Hn = mdl.rms(H, mdl.norm)
    if quant:
        xq, xs = quant_tok(Hn)
        logits = (xq.astype(np.float64) @ mdl.lm_q.astype(np.float64)) * xs[:, None] * mdl.lm_s[None, :]
    else:
        logits = Hn @ mdl.lm.T
    return logits, mx


def nll(logits: np.ndarray, ids: np.ndarray) -> float:
    lg = logits[:-1]
    lse = np.log(np.exp(lg - lg.max(-1, keepdims=True)).sum(-1)) + lg.max(-1)
    return float((lse - lg[np.arange(len(ids) - 1), ids[1:]]).mean())


def calibrate(mdl: Model, ids: np.ndarray) -> list:
    _, mx = forward_seq(mdl, ids, quant=False, collect=True)
    return [(k / 127.0, v / 127.0, o / 127.0) for k, v, o in mx]


# ---------------------------------------------------------------- per-token decode for the testbench (exact)
def decode_exact(mdl: Model, ids: np.ndarray, n_layers: int, scales: list, lm_head: bool = False) -> list:
    """Token by token through the first n_layers layers; records every hardware operation."""
    nh, nkv, hd = mdl.nh, mdl.nkv, mdl.hd
    cache = [{"k": [], "v": []} for _ in range(n_layers)]
    ops = []
    for i, tok in enumerate(ids):
        h = mdl.emb[tok][None, :].copy()
        for li in range(n_layers):
            L = mdl.layers[li]
            ks, vs, os_ = scales[li]
            x = mdl.rms(h, L["ln1"])
            q, xq, aq = mdl.lin(L, "q_proj", x, True)
            k, _, ak = mdl.lin(L, "k_proj", x, True)
            v, _, av = mdl.lin(L, "v_proj", x, True)
            for p, acc in (("q_proj", aq), ("k_proj", ak), ("v_proj", av)):
                ops.append({"op": "gemv", "layer": li, "proj": p, "x": xq[0], "acc": acc[0]})
            q = mdl.rope(q.reshape(nh, hd), i).reshape(-1)
            k = mdl.rope(k.reshape(nkv, hd), i).reshape(-1)
            kq, vq = quant_static(k, ks), quant_static(v[0], vs)
            cache[li]["k"].append(kq)
            cache[li]["v"].append(vq)
            ops.append({"op": "kv", "layer": li, "pos": i, "k": kq, "v": vq})
            qq, qs = quant_tok(q[None, :])
            o = attention_dram(qq[0], np.array(cache[li]["k"]), np.array(cache[li]["v"]), float(qs[0]), ks, vs, os_,
                               nh, nkv, hd)
            ops.append({"op": "attn", "layer": li, "pos": i, "q": qq[0], "qs": float(qs[0]), "o": o})
            acc_o = o @ L["o_proj_q"]
            ops.append({"op": "gemv", "layer": li, "proj": "o_proj", "x": None, "acc": acc_o})
            h = h + (acc_o * os_ * L["o_proj_s"])[None, :]
            x2 = mdl.rms(h, L["ln2"])
            g, x2q, ag = mdl.lin(L, "gate_proj", x2, True)
            u, _, au = mdl.lin(L, "up_proj", x2, True)
            ops.append({"op": "gemv", "layer": li, "proj": "gate_proj", "x": x2q[0], "acc": ag[0]})
            ops.append({"op": "gemv", "layer": li, "proj": "up_proj", "x": x2q[0], "acc": au[0]})
            a = g / (1.0 + np.exp(-g)) * u
            dn, aq_, ad = mdl.lin(L, "down_proj", a, True)
            ops.append({"op": "gemv", "layer": li, "proj": "down_proj", "x": aq_[0], "acc": ad[0]})
            h = h + dn
        if lm_head:
            hn = mdl.rms(h, mdl.norm)
            xq, xs = quant_tok(hn)
            acc = xq[0] @ mdl.lm_q
            tok_next = int(np.argmax(acc * xs[0] * mdl.lm_s))
            ops.append({"op": "gemv", "layer": n_layers, "proj": "lm_head", "x": xq[0], "acc": acc, "next": tok_next})
    return ops


def hexbytes(v: np.ndarray) -> list[str]:
    """int8 vector -> 32-byte chunk lines, element j of a chunk in byte j"""
    v = np.asarray(v, np.int64) & 0xFF
    assert len(v) % 32 == 0
    return ["".join(f"{int(b):02x}" for b in v[i:i + 32][::-1]) for i in range(0, len(v), 32)]


LM_CHUNK = 256 * M                                   # outputs per lm_head GEMV (8-bit column tile)


def segments(Wq: np.ndarray, proj: int):
    """Column segments of a crossbar-oriented int8 matrix [in, out], tile by tile; padding segments are not sent."""
    n_in, n_out = Wq.shape
    T, U = math.ceil(n_in / M), math.ceil(n_out / M)
    for t in range(T):
        for u in range(U):
            first = True
            for c in range(M):
                col = u * M + c
                if col >= n_out:
                    continue
                for g in range(M // K):
                    r0 = t * M + g * K
                    if r0 >= n_in:
                        continue
                    yield proj, t, u, c, g, first, Wq[r0:r0 + K, col]
                    first = False


def write_stim(mdl: Model, ops: list, scales: list, n_layers: int, info_extra: dict) -> dict:
    STIM.mkdir(parents=True, exist_ok=True)
    nseg = 0
    mats = [(li * 7 + pi, mdl.layers[li][p + "_q"]) for li in range(n_layers) for pi, p in enumerate(PROJS)]
    lm_chunks = []                                  # lm_head split by output columns: PROG/READ carry an 8-bit column
    if any(o.get("proj") == "lm_head" for o in ops):   # tile and a 16-bit output count, so one GEMV <= 256 column tiles
        n_lm = mdl.lm_q.shape[1]
        for k, c0 in enumerate(range(0, n_lm, LM_CHUNK)):
            lm_chunks.append((n_layers * 7 + k, c0, min(c0 + LM_CHUNK, n_lm)))
            mats.append((n_layers * 7 + k, mdl.lm_q[:, c0:min(c0 + LM_CHUNK, n_lm)]))
    for pid, W in mats:                              # packet field widths (sparse_prog.v / ld_gemv.v)
        assert pid < 256 and math.ceil(W.shape[0] / M) <= 256 and math.ceil(W.shape[1] / M) <= 256, (pid, W.shape)
        assert W.shape[0] < 65536 and W.shape[1] < 65536, (pid, W.shape)
    arrays_max = sum(math.ceil(W.shape[0] / M) * math.ceil(W.shape[1] / M) * 8 for _, W in mats)
    with open(STIM / "wseg.hex", "w") as f:
        for pid, W in mats:
            if True:
                for proj, t, u, c, g, first, w in segments(W, pid):
                    wb = "".join(f"{int(b) & 0xFF:02x}" for b in w[::-1])
                    f.write(f"{proj:02x}{t:02x}{u:02x}{c:02x}{g:02x}{int(first):02x}{wb}\n")
                    nseg += 1
    vec, gold, goldq, reals, cmds = [], [], [], [], []

    def add_vec(v):
        off = len(vec)
        vec.extend(hexbytes(v))
        return off

    for o in ops:
        li = o["layer"]
        if o["op"] == "gemv":
            if o["proj"] == "lm_head":                # one GEMV per column chunk, same input vector
                xo = add_vec(o["x"])
                parts = [(pid, c0, c1) for pid, c0, c1 in lm_chunks]
                n_in = mdl.lm_q.shape[0]
            else:
                xo = 0xFFFFFF if o["x"] is None else add_vec(o["x"])
                pid, (n_in, n_out) = li * 7 + PROJS.index(o["proj"]), mdl.layers[li][o["proj"] + "_q"].shape
                parts = [(pid, 0, n_out)]
            for pid, c0, c1 in parts:
                acc_p = np.asarray(o["acc"])[c0:c1]
                scale, shift, q = requant(acc_p)
                go = len(gold)
                gold.extend(f"{int(a) & 0xFFFFFFFF:08x}" for a in acc_p)
                goldq.extend(f"{int(b) & 0xFF:02x}" for b in q)
                cmds.append((1 << 152) | (pid << 144) | (n_in << 128) | ((c1 - c0) << 112) | (scale << 96)
                            | (shift << 88) | (xo << 64) | (go << 40))
        elif o["op"] == "kv":
            ko, vo = add_vec(o["k"]), add_vec(o["v"])
            cmds.append((2 << 152) | (li << 144) | (o["pos"] << 128) | (ko << 64) | (vo << 40))
        else:
            qo, oo = add_vec(o["q"]), add_vec(o["o"])
            ri = len(reals)
            reals.append(struct.pack(">d", o["qs"]).hex())
            cmds.append((3 << 152) | (li << 144) | (o["pos"] << 128) | (qo << 64) | (oo << 40) | (ri << 16))
    (STIM / "cmds.hex").write_text("".join(f"{c:040x}\n" for c in cmds))
    (STIM / "vec.hex").write_text("\n".join(vec) + "\n")
    (STIM / "gold.hex").write_text("\n".join(gold) + "\n")
    (STIM / "goldq.hex").write_text("\n".join(goldq) + "\n")
    (STIM / "reals.hex").write_text("\n".join(reals) + "\n")
    (STIM / "dram_cfg.hex").write_text("".join(struct.pack(">d", s).hex() + "\n"
                                               for li in range(n_layers) for s in scales[li]))
    info = {"model": REPO, "layers": n_layers, "segments": nseg, "commands": len(cmds), "vec_chunks": len(vec),
            "gold_words": len(gold), "reals": len(reals), "nkvh": mdl.nkv, "nqh": mdl.nh, "nch": mdl.hd // 32,
            "att_div": math.sqrt(mdl.hd), "arrays_max": arrays_max,
            "omax": max(W.shape[1] for _, W in mats),
            "lm_head_chunks": len(lm_chunks),
            "next_tokens": [o["next"] for o in ops if o.get("proj") == "lm_head"], **info_extra}
    (STIM / "info.json").write_text(json.dumps(info, indent=1))
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--tokens", type=int, default=6)
    ap.add_argument("--eval-tokens", type=int, default=1024)
    ap.add_argument("--calib-tokens", type=int, default=256)
    ap.add_argument("--repo", default=REPO, help="other Llama-architecture model: accuracy only (no stimulus)")
    ap.add_argument("--masks", default=None, help="pruning run directory (runs/<name>): apply its masks first")
    a = ap.parse_args()
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.repo)
    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
    ids = tok(text, return_tensors="np").input_ids[0]
    calib = ids[200000:200000 + a.calib_tokens]                # other WikiText-2 text than the evaluated tokens
    mdl = Model(a.repo, a.masks)
    OUT.mkdir(exist_ok=True)
    stem = a.repo.split("/")[-1].lower() + (f"_{Path(a.masks).name}" if a.masks else "")

    # sanity: our float forward = Hugging Face
    chk = ids[:64]
    with torch.no_grad():
        ref = mdl.hf(torch.tensor(chk)[None]).logits[0].double().numpy()
    ours = forward_seq(mdl, chk, quant=False)[0]
    float_err = float(np.abs(ours - ref).max())
    assert float_err < 1e-2, float_err
    scales = calibrate(mdl, calib)

    # whole-model accuracy: float vs system numerics (WikiText-2, non-overlapping 512-token windows)
    if a.eval_tokens:
        nf = nq = 0.0
        agree = n = rows = 0
        for s in range(0, a.eval_tokens, 512):
            w = ids[s:s + 512]
            lf, lq = forward_seq(mdl, w, False)[0], forward_seq(mdl, w, True, scales)[0]
            nf += nll(lf, w) * (len(w) - 1)
            nq += nll(lq, w) * (len(w) - 1)
            agree += int((lf.argmax(-1) == lq.argmax(-1)).sum())
            n += len(w) - 1
            rows += len(w)
        acc = {"model": a.repo, "pruning": mdl.prune_info, "eval_tokens": rows, "windows_of": 512,
               "ppl_float": math.exp(nf / n), "ppl_system_int8": math.exp(nq / n),
               "top1_agreement": agree / rows, "float_forward_vs_hf_max_abs": float_err,
               "evidence": "MEASURED on the real checkpoint: whole model in the SkipStack integer numerics (W8 per "
                           "channel, A8 per token, KV8 static, attention in double, ideal analog)"}
        (OUT / f"system_accuracy_{stem}.json").write_text(json.dumps(acc, indent=1))
        print("accuracy:", acc)

    if a.repo != REPO or a.layers == 0:
        return
    # per-token decode of the first layers -> testbench
    full = a.layers >= len(mdl.layers)
    a.layers = min(a.layers, len(mdl.layers))
    ops = decode_exact(mdl, ids[:a.tokens], a.layers, scales, lm_head=full)
    if full:                                          # the system numerics, vectorized, give the same next tokens
        lq = forward_seq(mdl, ids[:a.tokens], True, scales)[0]
        lf = forward_seq(mdl, ids[:a.tokens], False)[0]
        print("next tokens: exact decode", [o["next"] for o in ops if o.get("proj") == "lm_head"],
              "vectorized system", lq.argmax(-1).tolist(), "float model", lf.argmax(-1).tolist())
    info = write_stim(mdl, ops, scales, a.layers, {"tokens": a.tokens, "float_vs_hf": float_err,
                                                   "pruning": mdl.prune_info})
    print("stimulus:", info)


if __name__ == "__main__":
    main()
