"""Where does a mask hurt?  Perplexity with a run's masks applied to ONE projection type, or ONE layer, at a time.

Everything else stays dense, so each number isolates that part's damage. Uses a short WikiText-2 slice
(--eval-limit windows) for speed; the dense reference is measured on the same slice.

Run:  python -m skipstack.sensitivity runs/<run> [--by proj|layer|both] [--eval-limit 16]
      -> runs/<run>/sensitivity.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import prune as P
from .workload import MODELS


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--by", default="both", choices=["proj", "layer", "both"])
    ap.add_argument("--eval-limit", type=int, default=16)
    ap.add_argument("--dtype", default="float16", choices=list(P.DTYPES))
    a = ap.parse_args()

    meta = json.loads((a.run / "meta.json").read_text())
    repo = MODELS[meta["model"]].hf_repo if meta["model"] in MODELS else meta["model"]
    lm = P.StreamedLM(repo, P.DTYPES[a.dtype], P.pick_device())
    samples = P.get_wikitext_test(lm.tok, meta["seqlen"], a.eval_limit)
    full_load = P.load_masks

    def ppl(select) -> float:  # select(layer, proj_name) -> apply that mask?
        P.load_masks = lambda d, i: {n: k for n, k in full_load(d, i).items() if select(i, n)}
        try:
            return P.perplexity(lm, samples, a.run)
        finally:
            P.load_masks = full_load

    res = {"run": str(a.run), "eval_limit": a.eval_limit,
           "dense": ppl(lambda i, n: False), "all": ppl(lambda i, n: True)}
    print(f"{a.run}: dense {res['dense']:.2f}   all masks {res['all']:.2f}   ({a.eval_limit} windows)")
    if a.by in ("proj", "both"):
        res["by_projection"] = {}
        for proj in [n for n, _, _ in MODELS[meta["model"]].linear_shapes()]:
            res["by_projection"][proj] = v = ppl(lambda i, n, p=proj: n == p)
            print(f"  only {proj:18} {v:12.2f}", flush=True)
    if a.by in ("layer", "both"):
        res["by_layer"] = {}
        for L in range(len(lm.layers)):
            res["by_layer"][L] = v = ppl(lambda i, n, L=L: i == L)
            print(f"  only layer {L:3d}          {v:12.2f}", flush=True)
    (a.run / "sensitivity.json").write_text(json.dumps(res, indent=1))
    print(f"-> {a.run / 'sensitivity.json'}")


if __name__ == "__main__":
    main()
