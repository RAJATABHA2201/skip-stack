"""Die-to-die (TSV) traffic of the SkipStack stack per generated token.

 1. Validation: the roll-up's traffic formula (sim/sky130/rollup_raptor.py: tsv_traffic, the packet formats of the
    logic-die RTL) is applied to exactly the GEMVs, planes and KV operations of the connected-system simulation
    (out/system_ndie<N>.json) and must reproduce the link counters the testbench measured on the TSV wires.
 2. Llama-3.1-70B, batch 1: bits per token on the down / up / KV links, TSV energy (PUBLISHED 0.5 pJ/bit) and the
    up-link readout time at one HBM3 stack's bandwidth (PUBLISHED, JEDEC), for 0 (no pre-reduction), 4, 8, 16 ReRAM
    dies that pre-reduce their row tiles' partial sums before the TSVs.
Run:  python sim/system/tsv_traffic.py           Out: sim/system/out/tsv_traffic.json
"""
from __future__ import annotations

import json
import math
import sys
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
sys.path.insert(0, str(HERE.parent / "sky130"))
import rollup_raptor as R  # noqa: E402

M = 128


def validate(run: dict) -> dict:
    s, ndie = run["stats"], run["config"]["NDIE"]
    gemvs = run["gemvs"]
    # down link: PLANE packets (counted by the RTL), READ per GEMV, PROG packets
    down_pred = s["planes"] * R.PKT_PLANE + len(gemvs) * R.PKT_READ + s["prog_packets"] * 125
    up_pred = 0
    for g in gemvs:
        t = math.ceil(g["in"] / M)
        if ndie > 0:
            up_pred += g["out"] * (R.UP_BEAT_HDR + min(t, ndie) * R.W_PSUM)
        else:
            up_pred += g["out"] * (math.ceil(t / 16) * R.UP_BEAT_HDR + t * R.W_PSUM)
    info = run["stimulus"]
    n_tok_layers = info["tokens"] * info["layers"]
    kv_store = n_tok_layers * 2 * info["nkvh"] * info["nch"] * R.PKT_KV
    attn = n_tok_layers * (info["nqh"] * info["nch"] * R.PKT_KV + 98)
    return {"down_bits_measured": s["dn_bits"], "down_bits_formula": down_pred,
            "up_bits_measured": s["up_bits"], "up_bits_formula": up_pred,
            "kv_down_bits_measured": s["kd_bits"], "kv_down_bits_formula": kv_store + attn,
            "kv_up_bits_measured": s["ku_bits"], "kv_up_bits_formula": n_tok_layers * info["nqh"] * info["nch"] * 263,
            "match": s["dn_bits"] == down_pred and s["up_bits"] == up_pred and s["kd_bits"] == kv_store + attn}


def main() -> None:
    out = {"evidence": "traffic counted with the packet formats of the SIMULATED connected system (validated against "
                       "its TSV link counters); TSV energy 0.5 pJ/bit (Chatterjee et al., MICRO 2017) and HBM3 stack "
                       "bandwidth 1024 x 6.4 Gb/s (JEDEC JESD238) PUBLISHED", "validation": {}, "llama-3.1-70b": {}}
    for ndie in (4, 0):
        f = OUT / f"system_ndie{ndie}.json"
        if f.exists():
            out["validation"][f"ndie{ndie}"] = validate(json.loads(f.read_text()))
    c = R.load_circuits()
    stem = R.act_stem()
    base = R.Design(k=32, cols_per_adc=1, pattern="dense", cell="vwl_1.8_lowG_v2", bitline="met4:1.0", adc_n=6,
                    adc="k32", shmux="k32", kv="pim_bank", shift_add="1.2", act=stem, logic_die=True)
    wa = [x for x in ("llama-2-7b-hf_dense", "smollm2-135m_dense")
          if (R.OUT / f"weight_aware_bits_{x}_k32.json").exists()]
    if wa:
        base = replace(base, pattern=f"wa:{wa[0]}")
    ref = R.skipstack(base, c, 1, 4096)
    out["llama-3.1-70b"]["without_tsv"] = {"J_per_token": ref["J_per_token"], "tpot_ms": ref["tpot_ms"]}
    for ndie in (0, 4, 8, 16):
        r = R.skipstack(replace(base, tsv=ndie), c, 1, 4096)
        t = r["tsv"]
        out["llama-3.1-70b"][f"pre_reduce_{ndie}"] = {
            "bits_down_M": t["bits_down"] / 1e6, "bits_up_M": t["bits_up"] / 1e6, "bits_kv_store_M": t["bits_kv_store"] / 1e6,
            "E_tsv_mJ": r["J_breakdown"]["tsv"] * 1e3, "t_readout_ms": t["t_readout_s"] * 1e3,
            "J_per_token": r["J_per_token"], "tpot_ms": r["tpot_ms"]}
    out["design"] = {"pattern": base.pattern, "act": base.act, "kv": base.kv}
    (OUT / "tsv_traffic.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["validation"], indent=1))
    print(f"{'pre-reduce':>10} {'down Mb':>8} {'up Mb':>9} {'KV Mb':>6} {'E_tsv mJ':>9} {'t_read ms':>9} {'J/tok':>7} {'TPOT ms':>8}")
    for k, v in out["llama-3.1-70b"].items():
        if k.startswith("pre"):
            print(f"{k[11:]:>10} {v['bits_down_M']:8.1f} {v['bits_up_M']:9.1f} {v['bits_kv_store_M']:6.2f} "
                  f"{v['E_tsv_mJ']:9.2f} {v['t_readout_ms']:9.3f} {v['J_per_token']:7.3f} {v['tpot_ms']:8.3f}")
    print("without TSV:", out["llama-3.1-70b"]["without_tsv"])


if __name__ == "__main__":
    main()
