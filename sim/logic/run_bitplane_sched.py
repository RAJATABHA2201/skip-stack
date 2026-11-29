"""Logic-die block L2: input bit-plane scheduler (rtl/bitplane_sched.v). SIMULATED.

Steps:
 1. stimulus: real int8 activation row groups (k = 32) of SmolLM2-135M on WikiText-2 (every decoder linear layer's
    input, per-tensor int8 as in sim/sky130/act_bitplanes.py), N groups drawn uniformly from the pool.
 2. golden model: per group, the two's-complement width and the pass count (dyn+zero), the same formulas as
    act_bitplanes.py (cross-checked against its group_sums on the whole pool).
 3. RTL simulation (Icarus): width and pass count bit-exact, and every input value rebuilt exactly from the emitted
    planes (sum of 2^b, -2^b on the sign plane) -> the schedule is exact.
 4. flow_lib on sky130hd (130 nm) and asap7 (7 nm predictive): ORFS place-and-route, gate-level simulation of the routed
    netlist with the same stimulus (same checks), OpenSTA power from the VCD and SPEF.
Energy per row group = average power over the dumped window x window / groups (the OU sequencer takes a plane every
cycle: full throughput, so idle-clock energy is not inflated). Zero-delay gate simulation: glitch power not captured.

Run:  python sim/logic/run_bitplane_sched.py [--clk-ns 5] [--groups 4096]      Out: sim/logic/out/bitplane_sched.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import flow_lib as F

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
STIM = OUT / "stim_bp"
K = 32
sys.path.insert(0, str(HERE.parent / "sky130"))


def golden(g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """g: [n, K] int8 -> (width, passes) per group, dyn+zero scheme."""
    g = g.astype(np.int16)
    lo, hi = g.min(-1), g.max(-1)
    w = np.maximum(np.ceil(np.log2(np.maximum(hi + 1, -lo).clip(1))) + 1, 1).astype(int)
    w = np.where((lo == 0) & (hi == 0), 0, w)
    u = (g & 0xFF).astype(np.uint8)
    any_plane = np.stack([((u >> b) & 1).any(-1) for b in range(8)], -1)
    return w, (any_plane & (np.arange(8)[None, :] < w[:, None])).sum(-1)


def stimulus(n: int, tokens: int = 512) -> dict:
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from act_bitplanes import group_sums
    repo = "HuggingFaceTB/SmolLM2-135M"
    tok = AutoTokenizer.from_pretrained(repo)
    model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float32).eval()
    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
    ids = tok(text, return_tensors="pt").input_ids[:, :tokens]
    acts: dict[str, torch.Tensor] = {}
    hs = [m.register_forward_hook(lambda m, i, o, name=nm: acts.__setitem__(name, i[0].reshape(-1, i[0].shape[-1])))
          for nm, m in model.named_modules() if isinstance(m, torch.nn.Linear) and ".layers." in nm]
    with torch.no_grad():
        model(ids)
    for h in hs:
        h.remove()
    pool, chk = [], {"need": 0.0, "dyn_zero": 0.0, "groups": 0}
    for x in acts.values():
        x = x.numpy()
        q = np.clip(np.round(x / (np.abs(x).max() / 127.0)), -127, 127).astype(np.int8)
        r = group_sums(q, K)
        for kk in chk:
            chk[kk] += r[kk]
        pool.append(q.reshape(-1, K))
    pool = np.concatenate(pool)
    w_all, p_all = golden(pool)
    # the golden model here and the statistics script agree on the whole pool
    assert abs(w_all.sum() - chk["need"]) < 0.5 and abs(p_all.sum() - chk["dyn_zero"]) < 0.5, (w_all.sum(), chk)
    sel = np.random.default_rng(7).choice(len(pool), n, replace=False)
    x, w, p = pool[sel], w_all[sel], p_all[sel]
    STIM.mkdir(parents=True, exist_ok=True)
    (STIM / "x.hex").write_text("".join(
        "".join(f"{int(v) & 0xFF:02x}" for v in row[::-1]) + "\n" for row in x))          # input 0 in the low byte
    (STIM / "gold.hex").write_text("".join(f"{wi:x}{pi:x}\n" for wi, pi in zip(w, p)))
    info = {"model": repo, "tokens": int(ids.shape[1]), "pool_groups": int(len(pool)), "groups": n,
            "mean_passes_pool": float(p_all.mean()), "mean_passes_stimulus": float(p.mean()),
            "mean_width_stimulus": float(w.mean()), "zero_pass_groups": int((p == 0).sum())}
    (STIM / "info.json").write_text(json.dumps(info, indent=1))
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clk-ns", type=float, default=5.0)
    ap.add_argument("--groups", type=int, default=4096)
    ap.add_argument("--platforms", default="sky130hd,asap7")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    info = json.loads((STIM / "info.json").read_text()) if (STIM / "info.json").exists() else stimulus(a.groups)
    assert info["groups"] == a.groups, "stimulus has a different group count: delete out/stim_bp"
    print("stimulus:", info)
    base = {"N_GRP": a.groups, "CLK_NS": a.clk_ns, "STIM_X": f'\\"{STIM}/x.hex\\"', "GOLD": f'\\"{STIM}/gold.hex\\"'}
    tb = HERE / "tb/tb_bitplane_sched.v"
    out = {"evidence": "SIMULATED: Yosys + OpenROAD (ORFS) routed + extracted on sky130hd (tt 25 C 1.8 V) and asap7 "
                       "(7 nm predictive, TT 0.70 V); Icarus RTL and gate-level simulation with real SmolLM2 int8 "
                       "activation row groups (zero-delay: no glitch power); OpenSTA power from the VCD",
           "k": K, "clk_ns": a.clk_ns, "stimulus": info,
           "rtl_check": F.iverilog([HERE / "rtl/bitplane_sched.v", tb], base, "bp_rtl", OUT)}
    print("RTL:", out["rtl_check"])
    assert out["rtl_check"]["errors"] == 0 and out["rtl_check"]["outputs"] == a.groups, out["rtl_check"]
    for plat in a.platforms.split(","):
        res = F.pnr("bitplane_sched", plat, ["/work/rtl/bitplane_sched.v"], a.clk_ns, util=30)
        vcd = OUT / f"bitplane_sched_{plat}.vcd"
        gate = F.iverilog([F.cell_models(plat), res / "6_final.v", tb], base | {"VCD": f'\\"{vcd}\\"'},
                          f"bp_gate_{plat}", OUT)
        assert gate["errors"] == 0 and gate["outputs"] == a.groups, (plat, gate)
        p = F.power("bitplane_sched", plat, res, vcd)
        tot = p["power_W"]["Total"]["total"]
        leak = p["power_W"]["Total"]["leakage"]
        win = gate["window_ns"] * 1e-9
        out[plat] = {"gate_check": gate, **p, "vdd": F.PLATFORMS[plat]["vdd"],
                     "energy_per_group_pJ": tot * win / a.groups * 1e12,
                     "energy_per_plane_pJ": tot * win / gate["beats"] * 1e12,
                     "leakage_per_group_pJ": leak * win / a.groups * 1e12,
                     "cycles_per_group": win / (a.clk_ns * 1e-9) / a.groups}
        print(plat, {kk: out[plat][kk] for kk in ("energy_per_group_pJ", "energy_per_plane_pJ", "slack_ns",
                                                  "cell_area_um2", "cycles_per_group")})
    (OUT / "bitplane_sched.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
