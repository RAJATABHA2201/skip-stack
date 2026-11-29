"""SkipStack architecture model: analog crossbar CIM dies over 3D-DRAM (KV cache) over a logic die, on an interposer.

For LLM decode it predicts, per configuration: crossbar arrays and dies (area/capacity), latency per token,
throughput, energy per token and power, and the same metrics for a Raptor-style logic-on-3D-DRAM baseline
rebuilt from Raptor's published parameters (the baseline must reproduce Raptor's reported numbers first).
Hardware parameters (with sources) live in skipstack/cim_params.json; per-event energies in energy_params.json.

Crossbar timing (weight-stationary: every weight has its own cells, so all arrays of a matrix work in parallel):
  one matrix-vector product = in_bits (bit-serial inputs) x ceil(m/k) OU passes x t_OU,
  t_OU = max(array settle time, conversions per ADC per pass x ADC conversion time),
  conversions per ADC per pass = cols_per_adc x (1 - skipped fraction).
  Layers are pipeline stages; with batch B >= stages the pipeline is full. Replication r copies arrays
  (r x throughput per stage, r x area).
Decode throughput = min(B / latency, r / slowest stage, DRAM bandwidth / KV bytes per token).

Run:  python -m skipstack.cim [--model llama-3.1-8b] [--batch 1 32] [--ctx 4096]
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from .energy import counts, mask_stats, skipstack as skipstack_energy
from .workload import MODELS, decode_cost

HERE = Path(__file__).parent
CIM_PARAMS = HERE / "cim_params.json"
ENERGY_PARAMS = HERE / "energy_params.json"


@dataclass(frozen=True)
class Design:
    """SkipStack design knobs (what design-space exploration may change)."""
    m: int = 128              # crossbar rows = columns
    bc: int = 2               # bits per cell
    wbits: int = 8            # weight precision
    in_bits: int = 8          # activation precision (bit-serial)
    k: int = 8                # OU height: rows active per conversion
    cols_per_adc: int = 8     # columns sharing one ADC
    replication: int = 1      # copies of every array (throughput vs area)
    pattern: str = "dense"    # key into energy.CONFIGS (measured mask statistics)

    @property
    def slices(self) -> int:  # differential: separate + and - arrays per bit-slice
        return math.ceil(self.wbits / self.bc) * 2


def p(params: dict, name: str, corner: int = 1) -> float:
    return params[name]["value"][corner]


# ------------------------------------------------------------------------------------------ SkipStack
def skipstack_model(model: str, d: Design, batch: int, ctx: int, hw: dict, en: dict, stats: dict, corner: int = 1) -> dict:
    cfg = MODELS[model]
    n = counts(cfg, ctx)
    st = stats[d.pattern]
    # --- area / capacity
    arrays = sum(math.ceil(i / d.m) * math.ceil(o / d.m) for i, o in n["shapes"]) * d.slices * d.replication
    adcs_per_array = d.m / d.cols_per_adc
    array_mm2 = (d.m * d.m * p(hw, "cell_um2", corner) * 1e-6 / p(hw, "array_efficiency", corner)
                 + adcs_per_array * p(hw, "adc_area_mm2", corner)
                 + p(hw, "periphery_mm2_per_array", corner) * (d.m / 128))   # DACs, S&H, shift-add scale with m
    xbar_mm2 = arrays * array_mm2
    xbar_dies = math.ceil(xbar_mm2 / p(hw, "xbar_die_mm2", corner))
    kv_seq_bytes = decode_cost(cfg, ctx)["kv_GB_read"] * 1e9           # one sequence's full KV cache
    kv_total = kv_seq_bytes * batch
    dram_dies = max(1, math.ceil(kv_total / (p(hw, "dram_die_GB", corner) * 1e9)))
    dram_bw = dram_dies * p(hw, "dram_die_TBps", corner) * 1e12
    # --- timing
    t_conv = 1.0 / (p(hw, "adc_GSps", corner) * 1e9)
    t_ou = max(p(hw, "xbar_settle_ns", corner) * 1e-9, d.cols_per_adc * (1 - st["skip"]) * t_conv)
    t_mvm = d.in_bits * math.ceil(d.m / d.k) * t_ou
    seq_mvms_per_layer = 4                                             # QKV | O | gate,up | down
    t_attn_layer = kv_seq_bytes / cfg.layers / dram_bw                 # one sequence's layer-KV, near-bank
    t_hop = p(hw, "die_hop_ns", corner) * 1e-9 * seq_mvms_per_layer * 2
    latency = cfg.layers * (seq_mvms_per_layer * t_mvm + t_attn_layer + t_hop) + t_mvm   # + lm_head
    stage = max(t_mvm / d.replication, t_attn_layer)
    tput = min(batch / latency, 1.0 / stage, dram_bw / kv_seq_bytes)
    # --- energy and power
    e_tok = sum(skipstack_energy(n, st, {k2: en[k2]["value"][corner] for k2 in en}, d.k, d.bc, d.wbits, d.in_bits).values())
    p_static = (xbar_dies * p(hw, "xbar_die_static_W", corner) + dram_dies * p(hw, "dram_die_static_W", corner)
                + p(hw, "logic_die_static_W", corner))
    power = e_tok * tput + p_static
    return {"arrays": arrays, "xbar_mm2": xbar_mm2, "xbar_dies": xbar_dies, "dram_dies": dram_dies,
            "silicon_mm2": xbar_dies * p(hw, "xbar_die_mm2", corner) + dram_dies * p(hw, "dram_die_mm2", corner)
            + p(hw, "logic_die_mm2", corner),
            "t_mvm_ns": t_mvm * 1e9, "latency_ms": latency * 1e3, "tok_s": tput, "power_W": power,
            "J_per_token": power / tput, "dyn_J_per_token": e_tok}


# ------------------------------------------------------------------------------------------ Raptor-style
def raptor_model(model: str, batch: int, ctx: int, hw: dict, corner: int = 1) -> dict:
    cfg = MODELS[model]
    wbytes = (cfg.linear_params + 2 * cfg.lm_head_params) * p(hw, "raptor_weight_bytes", corner)
    kv_seq = decode_cost(cfg, ctx)["kv_GB_read"] * 1e9 * p(hw, "raptor_kv_bytes", corner) / 2.0
    cards = math.ceil((wbytes + kv_seq * batch) / (p(hw, "raptor_card_GB", corner) * 1e9))
    bw = cards * p(hw, "raptor_card_TBps", corner) * 1e12
    flops = cards * p(hw, "raptor_card_PFLOPS", corner) * 1e15
    t_step = max((wbytes + kv_seq * batch) / bw, 2 * (cfg.linear_params + cfg.lm_head_params) * batch / flops)
    tput = batch / t_step
    power = cards * p(hw, "raptor_card_W", corner)
    return {"cards": cards, "latency_ms": t_step * 1e3, "tok_s": tput, "power_W": power, "J_per_token": power / tput,
            "silicon_mm2": cards * p(hw, "raptor_card_mm2", corner)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="llama-3.1-8b")
    ap.add_argument("--batch", type=int, nargs="+", default=[1, 32])
    ap.add_argument("--ctx", type=int, default=4096)
    a = ap.parse_args()
    hw, en = json.loads(CIM_PARAMS.read_text()), json.loads(ENERGY_PARAMS.read_text())
    from .energy import CONFIGS
    stats = {lab: mask_stats(run, meth, 8, 2, 8) for lab, (run, meth, _) in CONFIGS.items()}
    for B in a.batch:
        r = raptor_model(a.model, B, a.ctx, hw)
        print(f"\n{a.model}, decode, batch {B}, context {a.ctx}")
        print(f"  Raptor-style   {r['cards']} card(s)  {r['tok_s']:10.0f} tok/s  {r['latency_ms']:7.2f} ms/step  "
              f"{r['power_W']:7.0f} W  {r['J_per_token'] * 1e3:8.2f} mJ/token")
        for pat in CONFIGS:
            s = skipstack_model(a.model, Design(pattern=pat), B, a.ctx, hw, en, stats)
            print(f"  SkipStack {pat:18} {s['xbar_dies']:3d} xbar + {s['dram_dies']} DRAM dies  {s['tok_s']:10.0f} tok/s  "
                  f"{s['latency_ms']:7.2f} ms/token  {s['power_W']:7.0f} W  {s['J_per_token'] * 1e3:8.2f} mJ/token")


if __name__ == "__main__":
    main()
