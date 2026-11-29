"""SkipStack connected-system simulation: logic die RTL (sim/logic/rtl) + crossbar and DRAM die models, TSV links.
Stimulus and golden data from ref_model.py (out/stim). Checks every GEMV output and attention output, collects the
TSV traffic and crossbar statistics. SIMULATED (Icarus Verilog, cycle-level for the logic die and the links).
Run:  python sim/system/run_system.py [--ndie 4] [--t-ou 24]        Out: sim/system/out/system_run.json
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
STIM = OUT / "stim"
RTL = HERE.parent / "logic" / "rtl"
EDA = Path.home() / "miniforge3/envs/eda/bin"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ndie", type=int, default=4, help="ReRAM dies that pre-reduce their row tiles (0 = none)")
    ap.add_argument("--t-ou", type=int, default=24, help="cycles per analog pass (120 ns SAR at 5 ns)")
    ap.add_argument("--nt", type=int, default=12)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    info = json.loads((STIM / "info.json").read_text())
    n = lambda f: sum(1 for _ in open(STIM / f))
    d = {"N_SEG": info["segments"], "N_CMD": info["commands"], "N_VEC": info["vec_chunks"],
         "N_GOLD": info["gold_words"], "N_REAL": max(info["reals"], 1), "NT": a.nt, "T_OU": a.t_ou,
         "NARR": info.get("arrays_max", 4608), "XPMAX": 256, "OMAX": info.get("omax", 2048), "NDIE": a.ndie, "NL": info["layers"], "NKVH": info["nkvh"], "NQH": info["nqh"],
         "NCH": info["nch"], "PMAX": 16, "ATT_DIV": f'{info["att_div"]:.1f}', "CLK_NS": 5.0}
    for k, f in (("WSEG", "wseg"), ("CMDS", "cmds"), ("VEC", "vec"), ("GOLD", "gold"), ("GOLDQ", "goldq"),
                 ("REALS", "reals"), ("DRAM_CFG", "dram_cfg")):
        d[k] = f'\\"{STIM}/{f}.hex\\"'
    srcs = [RTL / f for f in ("tsv_link.v", "bitplane_sched.v", "psum_reduce.v", "sparse_prog.v", "ld_gemv.v",
                              "kv_ctrl.v", "ld_top.v")] + [HERE / "models/xbar_die.v", HERE / "models/dram_die.v",
                                                          HERE / "tb/tb_system.v"]
    tag = f"system{a.tag}_ndie{a.ndie}"
    vvp = OUT / f"{tag}.vvp"
    defs = " ".join(f"-D{k}={v}" for k, v in d.items())
    subprocess.run(f"{EDA}/iverilog -g2012 -o {vvp} {defs} {' '.join(map(str, srcs))}", shell=True, check=True)
    t0 = time.time()
    log = subprocess.run(f"{EDA}/vvp -n {vvp}", shell=True, capture_output=True, text=True).stdout
    (OUT / f"{tag}.log").write_text(log)
    stats = {m[1]: int(m[2]) for m in re.finditer(r"STAT (\S+) (-?\d+)", log)}
    res = re.search(r"RESULT gemv_outputs=(\d+) errors=(\d+) attn_mismatch=(\d+) bound_errors=(\d+) overflow=(\d+)", log)
    prog = re.search(r"PROG segments=(\d+) written=(\d+) alloc=(\d+) xbar_alloc=(\d+) cycles=(\d+)", log)
    gemvs = [dict(zip(("proj", "in", "out", "cycles"), map(int, g))) for g in
             re.findall(r"GEMV proj=(\d+) in=(\d+) out=(\d+) cycles=(\d+)", log)]
    out = {"evidence": "SIMULATED: Icarus Verilog; logic die = synthesizable RTL (sim/logic/rtl), crossbar and DRAM dies "
                       "= bit-true behavioral models, TSV links with credit flow control; real SmolLM2-135M weights "
                       "and WikiText-2 tokens; golden = sim/system/ref_model.py",
           "config": {k: d[k] for k in ("NT", "T_OU", "NDIE", "NL", "CLK_NS")}, "stimulus": info,
           "result": dict(zip(("gemv_outputs", "errors", "attn_mismatch", "bound_errors", "overflow"),
                              map(int, res.groups()))) if res else None,
           "prog": dict(zip(("segments", "written", "alloc", "xbar_alloc", "cycles"), map(int, prog.groups())))
           if prog else None, "stats": stats, "gemvs": gemvs, "wall_s": time.time() - t0}
    (OUT / f"{tag}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("result", "prog", "wall_s")}, indent=1))
    print({k: stats[k] for k in list(stats)[:12]})


if __name__ == "__main__":
    main()
