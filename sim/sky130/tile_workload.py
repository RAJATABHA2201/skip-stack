"""Real workload for Block 7 (the full tile): one 128 x 128 block of a 2:4-pruned SmolLM2-135M projection and real
input activations for it, quantized and split the way the hardware sees them.

  weights : layer L q_proj, W[out, in]; 2:4 Wanda mask from runs/smollm2-135m_wanda_2-4 (groups of 4 consecutive
            INPUTS keep 2), int8 symmetric per output channel (scale over the full 576-wide row).
            Crossbar: rows = inputs, columns = outputs, so the tile holds W^T[in 0..127, out 0..127].
            Signed weights -> positive and negative arrays (|w| in one, 0 in the other); |w| <= 127 -> four 2-bit
            slices (slice s = bits 2s+1..2s), i.e. 8 tiles per 128 x 128 block.
  inputs  : the real input of that q_proj (post-RMSNorm hidden state) on a WikiText-2 test snippet, int8 symmetric
            per tensor, two's complement; bit-serial plane b (b = 7 is the sign plane, weight -128).
Run (GPU env):  ~/miniforge3/envs/skipstack-gpu/bin/python sim/sky130/tile_workload.py
Out: sim/sky130/out/tile_workload.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
LAYER, PROJ, N = 15, "self_attn.q_proj", 128
RUN = REPO / "runs" / "smollm2-135m_wanda_2-4"


def main() -> None:
    meta = json.loads((RUN / "meta.json").read_text())
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(meta["repo"])
    model = AutoModelForCausalLM.from_pretrained(meta["repo"], dtype=torch.float32).to(dev).eval()
    lin = model.model.layers[LAYER].get_submodule(PROJ)
    z = np.load(RUN / "masks" / f"layer_{LAYER:03d}.npz")
    shape = z[f"{PROJ}.shape"]
    keep = np.unpackbits(z[f"{PROJ}.keep"])[: shape.prod()].reshape(shape).astype(bool)
    W = lin.weight.detach().float().cpu().numpy() * keep                       # [out, in], 2:4 along inputs
    scale_w = np.abs(W).max(axis=1, keepdims=True) / 127.0
    Wq = np.round(W / scale_w).astype(int)                                     # int8 per output channel

    # real activations: the q_proj input on a WikiText-2 test snippet
    from datasets import load_dataset
    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"][:200])
    ids = tok(text, return_tensors="pt").input_ids[:, :128].to(dev)
    cap = {}
    def grab(m, inp, out):                      # must return None, or PyTorch replaces the module's output
        cap.setdefault("x", inp[0].detach().float().cpu().numpy()[0])
    h = lin.register_forward_hook(grab)
    with torch.no_grad():
        model(ids)
    h.remove()
    X = cap["x"]                                                               # [tokens, in]
    scale_x = np.abs(X).max() / 127.0
    Xq = np.clip(np.round(X / scale_x), -128, 127).astype(int)

    blk = Wq[:N, :N].T                                                         # [row = input, col = output]
    pos, neg = np.maximum(blk, 0), np.maximum(-blk, 0)
    slices = {f"{arr}{s}": ((m >> (2 * s)) & 3).tolist() for arr, m in (("p", pos), ("n", neg)) for s in range(4)}
    out = {"evidence": "workload from MEASURED model weights/activations (SmolLM2-135M, WikiText-2), 2:4 Wanda mask",
           "model": meta["repo"], "layer": LAYER, "proj": PROJ, "block": f"in 0..{N - 1} x out 0..{N - 1}",
           "weights_int8_rows_in_cols_out": blk.tolist(), "slices": slices,
           "inputs_int8": Xq[:, :N].tolist(), "tokens": int(Xq.shape[0]),
           "scale_w": scale_w[:N, 0].tolist(), "scale_x": float(scale_x),
           "nonzero_per_32_rows_max": int(max((blk[g * 32:(g + 1) * 32] != 0).sum(0).max() for g in range(N // 32))),
           "density": float((blk != 0).mean())}
    (HERE / "out" / "tile_workload.json").write_text(json.dumps(out))
    print({k: v for k, v in out.items() if k not in ("weights_int8_rows_in_cols_out", "slices", "inputs_int8", "scale_w")})


if __name__ == "__main__":
    main()
