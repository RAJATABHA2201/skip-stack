"""T3 — decode attention computed INSIDE the DRAM dies of the stack (HBM3-PIM, AttAcc). SIMULATED timing (AttAcc's
PIM-extended Ramulator 2.0: HBM3 5.2 Gbps, 16 channels, all-bank refresh, power-constrained internal bandwidth) and
PUBLISHED per-bit energies (Chatterjee et al., MICRO 2017 "Fine-Grained DRAM": cell ACT/PRE 0.11, cell RD 0.44,
column decoder -> bank-group mux 1.01, bank-group mux -> global I/O 1.23, TSV 0.5 pJ/bit), which our own Ramulator 2.1 +
Ayna run cross-checks (3.42 pJ/bit simulated to the base die vs 3.29 published, out/kv_hbm.json).

Where attention runs ("pim"):
  bank   : a processing unit per bank; KV bytes pay only the cell energy (0.55 pJ/bit)
  bg     : per bank group; + column-decoder-to-BG-mux path (1.56 pJ/bit)
  buffer : on the base (buffer) die; + global I/O + TSV (3.29 pJ/bit) -- the "ship KV to the logic die" design
Grouped-query attention (Llama-3.1: 8 KV heads): each KV head is read ONCE and serves (q_heads / kv_heads) query
heads, so the simulated op count is KV heads x batch, and the multiply count is that x the group size (the processing
unit needs group-size MAC lanes per byte; AttAcc's own model has no GQA: its gqa_size field is unused).
AttAcc's own energy code multiplies I/O BYTES by pJ/BIT; here every term is in pJ/bit x bits.
Out: sim/dram/out/attn_pim.json      Run: python sim/dram/attn_pim.py
Extra grid (paper comparisons): python sim/dram/attn_pim.py --models llama-3.1-8b,llama-2-7b --ctxs 710,1536,3072 --batches 1 --pims bank --out attn_pim_extra.json
"""
from __future__ import annotations

import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ATTACC = "/home/rajatabha/SkipStack/tools/attacc_simulator"
HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
STACK_BYTES = 16 * 2 ** 30                      # AttAcc's HBM3 stack (HBM3_8Gb_2R x 16 channels)
T_CK_NS = 0.769
# pJ/bit (PUBLISHED, FGDRAM): cell ACT/PRE + RD, then the datapath segments
E_CELL, E_COL2BG, E_BG2GIO, E_TSV = 0.11 + 0.44, 1.01, 1.23, 0.5
E_MEM = {"bank": E_CELL, "bg": E_CELL + E_COL2BG, "buffer": E_CELL + E_COL2BG + E_BG2GIO + E_TSV}
BANKS = {"bank": 2 * 2 * 4 * 4, "bg": 2 * 2 * 4, "buffer": 2}   # data units per channel command (checked: bits read = KV bits)
E_MAC_PJ = 0.32                                  # AttAcc's PE MAC energy (fp16), per MAC
MODELS = {"llama-3.1-70b": {"layers": 80, "q_heads": 64, "kv_heads": 8, "dhead": 128},
          "llama-3.1-8b": {"layers": 32, "q_heads": 32, "kv_heads": 8, "dhead": 128},
          "llama-2-7b": {"layers": 32, "q_heads": 32, "kv_heads": 32, "dhead": 128},     # MHA
          "llama-3.2-1b": {"layers": 16, "q_heads": 32, "kv_heads": 8, "dhead": 64},
          "smollm2-135m": {"layers": 30, "q_heads": 9, "kv_heads": 3, "dhead": 64},
          "tinyllama-1.1b": {"layers": 22, "q_heads": 32, "kv_heads": 4, "dhead": 64}}


def sim(key: tuple) -> tuple:
    pim, seqlen, nops = key
    os.chdir(ATTACC)
    sys.path.insert(0, ATTACC)
    from src.ramulator_wrapper import Ramulator
    from src.type import PIMType
    ptype = {"bank": PIMType.BA, "bg": PIMType.BG, "buffer": PIMType.BUFFER}[pim]
    r = Ramulator({"num_heads": nops, "dhead": 128}, os.path.join(ATTACC, "ramulator2"), output_log="", num_hbm=1)
    name = f"ss_{pim}_l{seqlen}_n{nops}"
    yml = os.path.join(r.ramulator_dir, name + ".yaml")
    r.make_yaml_file(yml, name, power_constraint=True)
    out = r.run_ramulator(ptype, seqlen, nops, 1, yml, name)        # dbyte 1: 8-bit KV
    os.remove(yml)
    return key, out


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="default: the 70B/8B grid at 4K and 64K -> out/attn_pim.json")
    ap.add_argument("--models", default="llama-3.1-70b,llama-3.1-8b")
    ap.add_argument("--ctxs", default="4096,65536")
    ap.add_argument("--batches", default="1,2,4,8,16,32,64")
    ap.add_argument("--pims", default="bank,bg,buffer")
    ap.add_argument("--out", default="attn_pim.json", help="file name in out/ (extra grids: attn_pim_extra.json)")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    cases = []
    for m in a.models.split(","):
        cfg = MODELS[m]
        for ctx in map(int, a.ctxs.split(",")):
            for batch in map(int, a.batches.split(",")):
                kv_bytes = cfg["layers"] * 2 * cfg["kv_heads"] * cfg["dhead"] * ctx * batch
                stacks = max(1, math.ceil(kv_bytes / STACK_BYTES))
                nops = math.ceil(cfg["kv_heads"] * batch / stacks)          # KV-head ops per stack per layer
                for pim in a.pims.split(","):
                    cases.append({"model": m, "ctx": ctx, "batch": batch, "pim": pim, "stacks": stacks,
                                  "nops": nops, "kv_bytes": kv_bytes})
    keys = sorted({(c["pim"], c["ctx"], c["nops"]) for c in cases})
    with ProcessPoolExecutor(8) as ex:
        res = dict(ex.map(sim, keys))
    rows = []
    for c in cases:
        cfg = MODELS[c["model"]]
        cyc, mac, sfm, mvgb, mvsb, wrgb = res[(c["pim"], c["ctx"], c["nops"])]
        t_layer = cyc * T_CK_NS * 1e-9                                     # all stacks work in parallel
        cell_bits = mac * 32 * BANKS[c["pim"]] * 8 * c["stacks"]
        io_bits = (wrgb + mvsb + mvgb) * 32 * 8 * c["stacks"]                # results / softmax moves to the buffer die
        group = cfg["q_heads"] // cfg["kv_heads"]
        macs = 2 * cfg["q_heads"] * cfg["dhead"] * c["ctx"] * c["batch"]     # score + context, per layer
        e_layer = (cell_bits * E_MEM[c["pim"]] + io_bits * (E_COL2BG + E_BG2GIO + E_TSV) + macs * E_MAC_PJ) * 1e-12
        kv_bits_layer = c["kv_bytes"] / cfg["layers"] * 8
        rows.append({**c, "group": group, "t_attn_per_token_ms": t_layer * cfg["layers"] * 1e3,
                     "E_attn_per_token_J": e_layer * cfg["layers"] / c["batch"],
                     "pJ_per_KV_bit": e_layer / kv_bits_layer * 1e12,
                     "effective_TBps": c["kv_bytes"] / cfg["layers"] / t_layer / 1e12,
                     "cell_bits_vs_kv_bits": cell_bits / kv_bits_layer, "sim": [cyc, mac, sfm, mvgb, mvsb, wrgb]})
    out = {"evidence": "SIMULATED timing (AttAcc PIM-Ramulator 2.0, HBM3 5.2 Gbps, power-constrained) + PUBLISHED "
                       "per-bit DRAM energies (FGDRAM, MICRO'17); cross-checked by Ramulator 2.1 + Ayna (kv_hbm.json)",
           "rows": rows}
    f = OUT / a.out
    if a.out != "attn_pim.json" and f.exists():          # extra grids accumulate
        old = json.loads(f.read_text())["rows"]
        new_keys = {(r["model"], r["ctx"], r["batch"], r["pim"]) for r in rows}
        rows = [r for r in old if (r["model"], r["ctx"], r["batch"], r["pim"]) not in new_keys] + rows
        out["rows"] = rows
    f.write_text(json.dumps(out, indent=1))
    print(f"{'model':14} {'ctx':>6} {'B':>3} {'pim':6} {'stacks':>6} {'attn ms/token':>13} {'J/token':>8} {'pJ/KVbit':>8} {'TB/s':>6}")
    for r in rows:
        print(f"{r['model']:14} {r['ctx']:>6} {r['batch']:>3} {r['pim']:6} {r['stacks']:>6} {r['t_attn_per_token_ms']:>13.3f} "
              f"{r['E_attn_per_token_J']:>8.4f} {r['pJ_per_KV_bit']:>8.3f} {r['effective_TBps']:>6.1f}")


if __name__ == "__main__":
    main()
