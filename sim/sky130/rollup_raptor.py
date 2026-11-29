"""SkipStack on Raptor's decode workload: Llama-3.1-70B, 8-bit weights and KV, 4K context, batch 1-64.

INTERNAL SANITY CHECK under the evidence rule (docs/ROADMAP.md): it composes SIMULATED circuit numbers (SKY130,
130 nm fallback node: out/cell.json, out/wldriver.json, out/column.json, out/adc.json) with event counts from the model
shapes and MEASURED mask statistics. The composition itself is a first-order model; NeuroSim / CiMLoop, calibrated
with these circuits, must reproduce it before any number is quoted.

Raptor side, PUBLISHED (Nair et al., ISCA 2026): 0.376 pJ/bit measured DRAM read energy with stream flipping (the
measurement includes the 1.1 V array rail, 87 % of active power), 100 TB/s and 32 GB per card, and the digitized
Fig. 14 curve (tok/s/card vs 1/TPOT, their simulation; Llama-3.1-70B runs on 4 cards). Raptor's compute energy is not
published, so its energy here is DRAM traffic only: a LOWER BOUND.

SkipStack side: the decoder projections and lm_head run in the ReRAM crossbars; the KV cache sits in Raptor-class
3D-DRAM (one 32 GB / 100 TB/s stack set) and is charged the same measured 0.376 pJ/bit (no near-bank saving claimed).
Attention MACs and softmax are not counted on either side (Raptor's compute energy is unpublished).
Blocks 4 (sample-and-hold + 8:1 mux, out/shmux.json) and 6 (shift-and-add, out/shiftadd.json) are included:
a sample per column read, a mux selection and an accumulate per conversion, and one cross-slice combine add per
output of each array.

Per OU pass of one 128x128 array: k * p1 wordline pulses, 128 * (1 - skip) column reads and ADC conversions.
Per array and token: in_bits * ceil(128/k) OU passes. Column integration overlaps the previous pass's conversions,
so t_OU = max(column cycle, conversions per ADC * conversion time). With bit-plane scheduling (Design.act), the pass
counts are the MEASURED ones of act_bitplanes.py (energy: mean passes per row group; time: slowest array of each
projection). Design.logic_die adds the SIMULATED logic-die blocks: L1 reduction, L2 scheduler (../logic).

Run:  python sim/sky130/rollup_raptor.py      Out: sim/sky130/out/rollup_raptor.json
"""
from __future__ import annotations

import json
import math
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from skipstack.workload import MODELS  # noqa: E402

OUT = HERE / "out"
REPO = HERE.parents[1]
RAPTOR_PJ_PER_BIT = 0.376          # measured, with stream flipping (0.455 worst case)
RAPTOR_CARD_TBPS, RAPTOR_CARD_GB, RAPTOR_CARDS_70B = 100.0, 32.0, 4
M = 128                            # array rows = columns


@dataclass(frozen=True)
class Design:
    k: int = 8                     # OU height (Block 2: max 8 with a 0.42 um bitline)
    cols_per_adc: int = 8
    in_bits: int = 8               # 8-bit activations, bit-serial
    wbits: int = 8
    bc: int = 2                    # bits per cell
    differential: bool = True
    p1: float = 0.5                # fraction of input bits that are 1 (wordline pulses)
    pattern: str = "dense"         # mask statistics: dense, wanda50, 2:4, wanda80_sorted
    replicate: int = 1             # copies of every array (throughput)
    cell: str = "vwl_1.8"          # cell design (out/cell.json) -> column file out/column[_<cell>].json
    bitline: str = "0.42"          # column config label: met2 width, or layer:width
    adc_n: int = 0                 # ADC DAC resolution; 0 = the dense worst case for this k
    adc: str = ""                  # ADC variant: "" = out/adc.json (logic 1.8 V, 10 ns), "v12" = out/adc_v12.json,
                                   # "k32" = out/adc_k32.json (6-bit, 3.35 mV LSB, the k = 32 column's input network)
    shmux: str = ""                # S&H + mux operating point: "" = out/shmux.json (k = 8), "k32" = out/shmux_k32.json
    kv: str = "raptor"             # KV cache / attention layer: "raptor" = Raptor's measured pJ/bit + 100 TB/s (old
                                   # placeholder); "hbm_buffer" = our HBM DRAM dies, attention on the base die;
                                   # "pim_bank" / "pim_bg" = attention inside the DRAM dies (AttAcc), ../dram/out
    shift_add: str = ""            # accumulator variant: "" = 1.8 V (out/shiftadd.json), "1.2" = out/shiftadd_1.2V.json
    act: str = ""                  # input bit-plane scheduling by the logic die (exact): stem of a MEASURED
                                   # out/act_bitplanes_<stem>_k<k>.json; "" = all in_bits passes for every row group
    logic_die: bool = False        # charge the logic die's SIMULATED blocks (sky130hd, ../logic/out): L1 partial-sum
                                   # reduction + requant per tile partial sum; L2 bit-plane scheduler per row group
                                   # (with act). Norm / SiLU / softmax units: not built, not counted
    tsv: int = -1                  # die-to-die TSV traffic (packet formats of the connected-system RTL, sim/system):
                                   # -1 = not counted; >= 0 = counted, with partial sums pre-reduced on each of this
                                   # many ReRAM dies before crossing (0 = every row tile's partial sum crosses)


def load_circuits() -> dict:
    cell = json.loads((OUT / "cell.json").read_text())
    wl = json.loads((OUT / "wldriver.json").read_text())["designs"]["vwl_1.8"]
    adc = json.loads((OUT / "adc.json").read_text())
    shs = {"": json.loads((OUT / "shmux.json").read_text())}
    if (OUT / "shmux_k32.json").exists():
        shs["k32"] = json.loads((OUT / "shmux_k32.json").read_text())
    add = {"": json.loads((OUT / "shiftadd.json").read_text())["energy_per_accumulate_pJ"]}
    if (OUT / "shiftadd_1.2V.json").exists():
        add["1.2"] = json.loads((OUT / "shiftadd_1.2V.json").read_text())["energy_per_accumulate_pJ"]
    adcs = {"": adc}
    if (OUT / "adc_v12.json").exists():
        adcs["v12"] = json.loads((OUT / "adc_v12.json").read_text())
    if (OUT / "adc_k32.json").exists():
        adcs["k32"] = json.loads((OUT / "adc_k32.json").read_text())
        for b in range(1, 6):                         # the same converter started at a lower bit (weight-aware)
            f = OUT / f"adc_k32_b{b}.json"
            if f.exists():
                adcs["k32"]["designs"].update(json.loads(f.read_text())["designs"])
    if (OUT / "adc_k32_7b.json").exists():               # 7-bit SAR at the k = 32 LSB: dense sums reach 96
        adcs["k32_7b"] = json.loads((OUT / "adc_k32_7b.json").read_text())
        for b in range(1, 7):
            f = OUT / f"adc_k32_7b_b{b}.json"
            if f.exists():
                adcs["k32_7b"]["designs"].update(json.loads(f.read_text())["designs"])
    return {"cell_um2": cell["cell_area_um2"], "E_wl_pJ": wl["energy_per_pulse_pJ"],
            "E_sample_pJ": {v: sh["energy_per_column_sample_pJ"] for v, sh in shs.items()},
            "E_mux_pJ": {v: sh["energy_per_mux_select_pJ"] for v, sh in shs.items()},
            "E_add_pJ": add,
            "adc": {v: {(d["N_dac"], d["bits_converted"]): (d["energy_pJ"], d["conversion_time_ns"], d["codes_wrong"])
                        for d in a_["designs"].values()} for v, a_ in adcs.items()}}


def column(d: Design) -> dict:
    """Simulated column read energy and cycle time for this cell design, OU height and bitline (Block 2)."""
    f = OUT / ("column.json" if d.cell == "vwl_1.8" else f"column_{d.cell}.json")
    col = json.loads(f.read_text())["configs"][f"k{d.k}_bl{d.bitline}"]
    # with differential pairs the per-pulsed-row charge cancels (both arrays see the same pulsed rows), so the
    # popcount-corrected error applies when the column file has it
    pc = d.differential and "error_after_column_cal_popcount_max_lsb" in col
    err = col["error_after_column_cal_popcount_max_lsb"] if pc else col["error_after_column_cal_max_lsb"]
    return {"E_col_pJ": 0.5 * (col["energy_random_near_pJ"] + col["energy_random_far_pJ"]), "t_col_ns": col["cycle_ns"],
            "error_lsb": err, "meets_budget": bool(err < 0.5), "popcount_corrected": pc}


def dense_bits(n_max: int, bc: int) -> int:
    return math.ceil(math.log2(n_max * (2 ** bc - 1) + 1))


def mask_stats(pattern: str, k: int, bc: int) -> dict:
    """Skippable-conversion fraction and mean ADC bits. Dense and 2:4 are exact (every OU column holds k, or exactly
    k/2, non-zero cells). Unstructured patterns use the MEASURED SmolLM2 Wanda statistics at k = 8, Bc = 2
    (runs/energy.json); LLM masks behave like the i.i.d. null model at crossbar scale, so they transfer to 70B."""
    if pattern == "dense":
        return {"skip": 0.0, "bits": dense_bits(k, bc)}
    if pattern == "2:4":
        return {"skip": 0.0, "bits": dense_bits(k // 2, bc)}
    if pattern == "2:4+wa":
        # weight-aware resolution: per (column, row group) bound from the stored levels, MEASURED on the real 2:4
        # SmolLM2-135M checkpoint (weight_aware_bits.py); energy follows each conversion's bits (bound 0 = skipped),
        # time follows the widest conversion of each pass
        w = json.loads((OUT / f"weight_aware_bits_smollm2-135m_wanda_2-4_k{k}.json").read_text())
        return {"skip": w["skip_fraction"], "bits": w["mean_bits_incl_skips"] / (1 - w["skip_fraction"]),
                "bits_time": w["mean_pass_max_bits"]}
    if pattern.startswith("wa:"):
        # weight-aware resolution from any MEASURED weight_aware_bits_<stem>_k<k>.json (e.g. a dense checkpoint)
        w = json.loads((OUT / f"weight_aware_bits_{pattern[3:]}_k{k}.json").read_text())
        return {"skip": w["skip_fraction"], "bits": w["mean_bits_incl_skips"] / (1 - w["skip_fraction"]),
                "bits_time": w["mean_pass_max_bits"]}
    assert (k, bc) == (8, 2), "unstructured mask statistics exist only at k = 8, Bc = 2"
    ms = json.loads((REPO / "runs" / "energy.json").read_text())["mask_stats"]
    key = {"wanda50": "Wanda 50%", "wanda80_sorted": "Wanda 80% + sort"}[pattern]
    return {"skip": ms[key]["skip"], "bits": ms[key]["bits"]}


ACT_STEMS = ("llama-2-7b-hf", "tinyllama-1.1b-intermediate-step-1431k-3t", "smollm2-135m")   # largest first


def act_stem(k: int = 32) -> str:
    """The largest model whose activation bit-plane statistics have been MEASURED (act_bitplanes.py)."""
    return next(s for s in ACT_STEMS if (OUT / f"act_bitplanes_{s}_k{k}.json").exists())


def act_passes(d: "Design") -> tuple[float, float]:
    """(energy, time) OU passes per array and token. Baseline in_bits per row group for both. With bit-plane
    scheduling (MEASURED, dyn+zero: per-group two's-complement width, empty planes skipped): energy follows the mean
    passes per row group; time follows each projection's slowest array, as measured on that model."""
    base = d.in_bits * math.ceil(M / d.k)
    if not d.act:
        return base, base
    a = json.loads((OUT / f"act_bitplanes_{d.act}_k{d.k}.json").read_text())
    assert d.in_bits == a["baseline_passes"] == 8 and a["k"] == d.k, (d, a["k"])
    return a["mean_passes"]["dyn_zero"] * math.ceil(M / d.k), base / a["time_speedup_slowest_array"]


def adc_at(table: dict, n: int, bits: float) -> tuple[float, float]:
    """Energy (pJ) and time (ns) of a conversion of `bits` on an n-bit SAR (mask-aware start bit), linear between
    the simulated integer resolutions."""
    lo, hi = max(1, math.floor(bits)), min(n, math.ceil(bits))
    if (n, hi) not in table:
        raise KeyError(f"{n}-bit ADC at {hi} bits has not been simulated")
    (e0, t0, _), (e1, t1, _) = table[(n, lo)], table[(n, hi)]
    f = 0 if hi == lo else bits - lo
    return e0 + f * (e1 - e0), t0 + f * (t1 - t0)


def skipstack(d: Design, c: dict, batch: int, ctx: int = 4096, model: str = "llama-3.1-70b") -> dict:
    cfg = MODELS[model]
    s = math.ceil(d.wbits / d.bc) * (2 if d.differential else 1)
    shapes = [(i, o) for _, i, o in cfg.linear_shapes()]
    arrays_layer = sum(math.ceil(i / M) * math.ceil(o / M) for i, o in shapes) * s
    arrays_head = math.ceil(cfg.hidden / M) * math.ceil(cfg.vocab / M) * s
    arrays = (cfg.layers * arrays_layer + arrays_head) * d.replicate
    ms = mask_stats(d.pattern, d.k, d.bc)
    n_adc = d.adc_n or dense_bits(d.k, d.bc)
    e_adc, _ = adc_at(c["adc"][d.adc], n_adc, ms["bits"])
    _, t_conv = adc_at(c["adc"][d.adc], n_adc, ms.get("bits_time", ms["bits"]))
    e_add = c["E_add_pJ"][d.shift_add]
    col = column(d)
    passes, passes_t = act_passes(d)
    live = M * (1 - ms["skip"])
    e_ou = {"wordline": d.k * d.p1 * c["E_wl_pJ"], "column": live * col["E_col_pJ"], "adc": live * e_adc,
            "sample_hold": live * c["E_sample_pJ"][d.shmux],
            "mux": live * c["E_mux_pJ"][d.shmux] if d.cols_per_adc > 1 else 0.0,   # one ADC per column: no mux
            "shift_add": live * e_add}
    arrays_active = arrays / d.replicate                       # each token uses one copy
    e_tok = {kk: v * passes * arrays_active * 1e-12 for kk, v in e_ou.items()}
    e_tok["shift_add"] += arrays_active * M * e_add * 1e-12   # combine slices / differential per output
    # KV cache in DRAM: read the whole history once per generated token (8-bit KV), write one new entry
    kv_tok = cfg.layers * 2 * cfg.kv_heads * cfg.hd * 1
    e_tok["kv_dram"], t_attn, kv_info = kv_layer(d.kv, batch, ctx, kv_tok, model)
    e_xbar = sum(e_tok.values()) - e_tok["kv_dram"]
    if d.logic_die:
        e_tok |= logic_die_energy(d, cfg)
    tsv_info = {}
    if d.tsv >= 0:
        tsv_info = tsv_traffic(d, cfg, passes / math.ceil(M / d.k))
        e_tok["tsv"] = tsv_info["bits_total"] * TSV_PJ_PER_BIT * 1e-12
    # one ADC per column: the pass lasts as long as its widest conversion; shared ADCs convert the live columns in turn
    t_ou = max(col["t_col_ns"], t_conv if d.cols_per_adc == 1 else d.cols_per_adc * (1 - ms["skip"]) * t_conv)
    t_gemv = passes_t * t_ou * 1e-9
    stages = cfg.layers * 4 + 1                                # qkv, o, gate|up, down per layer; lm_head
    tpot = stages * t_gemv + t_attn + tsv_info.get("t_readout_s", 0.0)
    tput = min(batch / tpot, d.replicate / t_gemv)
    cells = arrays * M * M
    return {"design": asdict(d), "arrays": arrays, "cells": cells, "cell_array_mm2": cells * c["cell_um2"] * 1e-6,
            "conversions_per_MAC": passes / math.ceil(M / d.k) * s / d.k * (1 - ms["skip"]), "adc_bits": ms["bits"],
            "adc_N": n_adc, "passes_energy": passes, "passes_time": passes_t,
            "column_error_lsb": col["error_lsb"], "column_meets_budget": col["meets_budget"],
            "E_conv_pJ": e_adc, "t_OU_ns": t_ou, "t_gemv_us": t_gemv * 1e6, "tpot_ms": tpot * 1e3,
            "tok_s": tput, "J_per_token": sum(e_tok.values()), "J_breakdown": e_tok, "kv_layer": kv_info,
            "t_attn_ms": t_attn * 1e3, "tsv": tsv_info,
            "pJ_per_MAC_crossbar": e_xbar / (cfg.linear_params + cfg.lm_head_params) * 1e12}


LOGIC_OUT = HERE.parent / "logic" / "out"
TSV_PJ_PER_BIT = 0.5               # PUBLISHED: TSV energy, Chatterjee et al. MICRO 2017 (also used in ../dram/attn_pim.py)
TSV_BW_BPS = 1024 * 6.4e9          # PUBLISHED: one HBM3 stack's data interface, 1024 bits x 6.4 Gb/s (JEDEC JESD238)
# packet sizes of the connected-system RTL (sim/logic/rtl, sim/system): information bits per packet / beat
PKT_PLANE, PKT_READ, UP_BEAT_HDR, W_PSUM = 57, 34, 2, 24
PKT_KV, KV_CHUNK = 290, 32


def tsv_traffic(d: Design, cfg, passes_per_group: float) -> dict:
    """Die-to-die bits per token, counted with the connected system's packet formats (validated against the RTL
    simulation's link counters in sim/system/tsv_traffic.py).
    down (logic -> ReRAM): one PLANE packet per driven bit plane of every 32-input row group of every GEMV (q, k, v
         are separate GEMVs, as in the RTL) + one READ per GEMV
    up (ReRAM -> logic):   per output, one beat of pre-reduced partial sums (d.tsv dies) or, without pre-reduction,
         every row tile's partial sum (16 per beat)
    KV (logic -> DRAM):    the new token's K and V (the query/output transfers of near-bank attention are already
         charged in ../dram/attn_pim.py)
    The up-link readout is on the critical path (the next operation needs the outputs): its time at one HBM3 stack's
    bandwidth is added to TPOT. The down-link is hidden under the analog passes."""
    gemvs = [(i, o) for _, i, o in cfg.linear_shapes()]
    gemv_all = [(i, o) for i, o in gemvs] * cfg.layers + [(cfg.hidden, cfg.vocab)]
    groups = sum(math.ceil(i / d.k) for i, _ in gemv_all)
    down = groups * passes_per_group * PKT_PLANE + len(gemv_all) * PKT_READ
    up = 0.0
    for i, o in gemv_all:
        t = math.ceil(i / M)
        if d.tsv > 0:
            up += o * (UP_BEAT_HDR + min(t, d.tsv) * W_PSUM)
        else:
            up += o * (math.ceil(t / 16) * UP_BEAT_HDR + t * W_PSUM)
    kv = cfg.layers * 2 * math.ceil(cfg.kv_heads * cfg.hd / KV_CHUNK) * PKT_KV
    return {"bits_down": down, "bits_up": up, "bits_kv_store": kv, "bits_total": down + up + kv,
            "t_readout_s": up / TSV_BW_BPS, "pre_reduce_dies": d.tsv, "pJ_per_bit": TSV_PJ_PER_BIT,
            "source": "packet formats of sim/logic/rtl (SIMULATED system), TSV pJ/bit and bandwidth PUBLISHED"}


def logic_die_energy(d: Design, cfg) -> dict:
    """Logic-die energy per token (J) from the SIMULATED sky130hd blocks. L1: one partial sum per 128-row tile and
    output. L2: one schedule per distinct input row group (q/k/v share their input, as do gate/up; the plane
    vectors fan out to every array holding those rows)."""
    shapes = cfg.linear_shapes()
    l1 = json.loads((LOGIC_OUT / "psum_reduce.json").read_text())["energy_per_partial_sum_pJ"]
    psums = cfg.layers * sum(math.ceil(i / M) * o for _, i, o in shapes) + math.ceil(cfg.hidden / M) * cfg.vocab
    e = {"logic_L1_reduce": psums * l1 * 1e-12}
    if d.act:
        l2 = json.loads((LOGIC_OUT / "bitplane_sched.json").read_text())["sky130hd"]["energy_per_group_pJ"]
        src = {"q_proj": "attn_in", "k_proj": "attn_in", "v_proj": "attn_in", "gate_proj": "mlp_in", "up_proj": "mlp_in"}
        ins = {src.get(n.rsplit(".", 1)[-1], n): i for n, i, _ in shapes}
        groups = cfg.layers * sum(math.ceil(i / d.k) for i in ins.values()) + math.ceil(cfg.hidden / d.k)
        e["logic_L2_sched"] = groups * l2 * 1e-12
    return e


DRAM_OUT = HERE.parent / "dram" / "out"


def kv_layer(kind: str, batch: int, ctx: int, kv_tok: int, model: str = "llama-3.1-70b") -> tuple[float, float, dict]:
    """KV-cache energy per token (J) and attention time per decode step (s) for the stack's DRAM layer.
    raptor     : PUBLISHED Raptor 3D-DRAM pJ/bit and 100 TB/s per card (the old placeholder)
    hbm_buffer : SIMULATED HBM3 32 Gb 8-hi streaming read to the base die (Ramulator 2.1 + Ayna, kv_hbm.json), KV spread
                 over as many 32 GB stacks as it needs, all reading in parallel
    pim_bank / pim_bg : SIMULATED attention inside the DRAM dies (AttAcc PIM-Ramulator, attn_pim.json), 16 GB stacks"""
    bits = (ctx + 1) * kv_tok * 8
    if kind == "raptor":
        return bits * RAPTOR_PJ_PER_BIT * 1e-12, batch * ctx * kv_tok / (RAPTOR_CARD_TBPS * 1e12), {}
    if kind == "hbm_buffer":
        r = next(x for x in json.loads((DRAM_OUT / "kv_hbm.json").read_text())["runs"]
                 if x["org"] == "HBM3_32Gb_8hi" and x["pattern"] == "stream" and not x["io_model"])
        stacks = max(1, math.ceil(batch * ctx * kv_tok / (r["stack_GB"] * 2 ** 30)))
        return bits * r["pJ_per_bit"] * 1e-12, batch * ctx * kv_tok / (r["GBps_per_stack"] * 1e9 * stacks), {"stacks": stacks}
    pim = kind.split("_")[1]
    allrows = json.loads((DRAM_OUT / "attn_pim.json").read_text())["rows"]
    if (DRAM_OUT / "attn_pim_extra.json").exists():          # extra grids (other models / contexts)
        allrows += json.loads((DRAM_OUT / "attn_pim_extra.json").read_text())["rows"]
    rows = [x for x in allrows if x["model"] == model and x["ctx"] == ctx and x["pim"] == pim]
    assert rows, f"no simulated attention for {model} at ctx {ctx} ({pim}): run sim/dram/attn_pim.py for it"
    r = min(rows, key=lambda x: abs(x["batch"] - batch))
    if r["batch"] != batch:                      # every roll-up batch is simulated; guard only
        r = {**r, "t_attn_per_token_ms": r["t_attn_per_token_ms"] * batch / r["batch"]}
    return r["E_attn_per_token_J"], r["t_attn_per_token_ms"] * 1e-3, {"stacks": r["stacks"], "pJ_per_KV_bit": r["pJ_per_KV_bit"]}


def raptor(batch: int, ctx: int = 4096) -> dict:
    cfg = MODELS["llama-3.1-70b"]
    wbytes = cfg.linear_params + cfg.lm_head_params            # 8-bit weights (embeddings excluded on both sides)
    kv_tok = cfg.layers * 2 * cfg.kv_heads * cfg.hd * 1
    e_w = wbytes * 8 * RAPTOR_PJ_PER_BIT * 1e-12 / batch       # weights streamed once per step, shared by the batch
    e_kv = (ctx + 1) * kv_tok * 8 * RAPTOR_PJ_PER_BIT * 1e-12
    pts = {}
    for line in (REPO / "docs/references/raptor_digitized/fig14_digitized.txt").read_text().splitlines():
        if line.startswith("Llama3.1-70B") and line.split()[1] == "3D-DRAM":
            vals = [tuple(map(float, p.strip("()").split(","))) for p in line.split("n=")[1].split(None, 1)[1].split()]
            pts = dict(zip([1, 2, 4, 8, 16, 32, 64], vals))
    inter, tps_card = pts.get(batch, (float("nan"), float("nan")))
    return {"J_per_token_lower_bound": e_w + e_kv, "J_weights": e_w, "J_kv": e_kv,
            "tpot_ms": 1e3 / inter, "tok_s": tps_card * RAPTOR_CARDS_70B, "cards": RAPTOR_CARDS_70B,
            "source": "PUBLISHED: Fig. 14 digitized (their simulation); energy = measured pJ/bit x DRAM traffic"}


def main() -> None:
    c = load_circuits()
    base = Design()
    out = {"evidence": "INTERNAL roll-up of SIMULATED SKY130 (130 nm) circuits; Raptor PUBLISHED (N4P logic)",
           "circuits": {k: v for k, v in c.items() if k != "adc"} | {"adc": {var: {f"N{n}_b{b}": v for (n, b), v in t.items()}
                                                                             for var, t in c["adc"].items()}},
           "batches": {}}
    cb = column(base)
    print(f"Circuits (SKY130): wordline {c['E_wl_pJ']:.2f} pJ/pulse, column {cb['E_col_pJ']:.3f} pJ/read "
          f"({cb['t_col_ns']:.1f} ns), ADC 5-bit {c['adc'][''][(5, 5)][0]:.2f} pJ / {c['adc'][''][(5, 5)][1]:.0f} ns")
    print(f"\n{'batch':>5} | {'Raptor tok/s':>12} {'TPOT ms':>8} {'J/tok (DRAM only)':>18} | "
          f"{'SkipStack tok/s':>15} {'TPOT ms':>8} {'J/tok':>8}")
    for b in (1, 2, 4, 8, 16, 32, 64):
        r, s = raptor(b), skipstack(base, c, b)
        out["batches"][b] = {"raptor": r, "skipstack": s}
        print(f"{b:>5} | {r['tok_s']:>12.0f} {r['tpot_ms']:>8.3f} {r['J_per_token_lower_bound']:>18.4f} | "
              f"{s['tok_s']:>15.0f} {s['tpot_ms']:>8.2f} {s['J_per_token']:>8.3f}")
    s = skipstack(base, c, 32)
    print(f"\nSkipStack baseline design: {s['arrays']:,} arrays, {s['cells'] / 1e9:.0f} G cells, cell arrays alone "
          f"{s['cell_array_mm2'] / 1e6:.2f} m^2 at 130 nm; {s['conversions_per_MAC']:.1f} ADC conversions per MAC, "
          f"{s['pJ_per_MAC_crossbar']:.1f} pJ/MAC; t_OU {s['t_OU_ns']:.0f} ns; energy split "
          + ", ".join(f"{k} {v:.3f} J" for k, v in s["J_breakdown"].items()))

    # design levers that already have simulated circuit numbers behind them
    levers = {
        "baseline (k=8, 8 cols/ADC, 8b in, dense)": base,
        "2:4 pruning (4-bit ADC)": replace(base, pattern="2:4"),
        "Wanda 80% + row sort (skips)": replace(base, pattern="wanda80_sorted"),
        "one ADC per column": replace(base, cols_per_adc=1),
        "4-bit activations": replace(base, in_bits=4),
        "low-G cells + met4 bitline (k=8)": replace(base, cell="vwl_1.8_lowG", bitline="met4:1.0"),
        "low-G + met4 + 2:4 + ADC/column": replace(base, cell="vwl_1.8_lowG", bitline="met4:1.0", pattern="2:4",
                                                   cols_per_adc=1),
        "  + 4-bit activations": replace(base, cell="vwl_1.8_lowG", bitline="met4:1.0", pattern="2:4",
                                         cols_per_adc=1, in_bits=4),
        "WHAT-IF k=16 (fails INL budget: 0.71 LSB)": replace(base, cell="vwl_1.8_lowG", bitline="met4:1.0",
                                                             pattern="2:4", cols_per_adc=1, k=16, adc_n=6),
    }
    if "v12" in c["adc"]:
        levers["ADC logic at 1.2 V (15 ns clock)"] = replace(base, adc="v12")
    if "1.2" in c["E_add_pJ"]:
        levers["shift-add at 1.2 V"] = replace(base, shift_add="1.2")
    if "v12" in c["adc"] and "1.2" in c["E_add_pJ"]:
        best = replace(base, cell="vwl_1.8_lowG", bitline="met4:1.0", pattern="2:4", cols_per_adc=1,
                       adc="v12", shift_add="1.2")
        levers["BEST 8b: low-G+met4+2:4+ADC/col+1.2 V logic"] = best
        levers["BEST + 4-bit activations"] = replace(best, in_bits=4)
        if "k32" in c["adc"] and "k32" in c["E_sample_pJ"]:
            # step 3 + ADC v2: k = 32 OU with the v2 clamp (0.23 LSB after popcount/differential correction), 2:4,
            # a 6-bit SAR at the k = 32 LSB on the real S&H/mux input network
            b32 = replace(best, k=32, cell="vwl_1.8_lowG_v2", adc_n=6, adc="k32", shmux="k32")
            levers["BEST k=32: v2 clamp + 6-bit ADC (k32)"] = b32
            levers["BEST k=32 + 4-bit activations"] = replace(b32, in_bits=4)
            if (DRAM_OUT / "kv_hbm.json").exists() and (DRAM_OUT / "attn_pim.json").exists():
                # the DRAM layer of our own stack instead of Raptor's per-bit number (T2 / T3)
                levers["BEST k=32 | KV in our HBM, attention on base die"] = replace(b32, kv="hbm_buffer")
                levers["BEST k=32 | KV in our HBM, attention at the banks"] = replace(b32, kv="pim_bank")
                levers["BEST k=32 + 4-bit | attention at the banks"] = replace(b32, in_bits=4, kv="pim_bank")
                if (OUT / "adc_k32_b5.json").exists():
                    levers["BEST k=32 + weight-aware ADC | attention at banks"] = replace(b32, kv="pim_bank", pattern="2:4+wa")
                    levers["BEST k=32 + weight-aware + 4-bit | banks"] = replace(b32, kv="pim_bank", pattern="2:4+wa", in_bits=4)
            levers["k=32, 8 cols/ADC (mux path 0.56 LSB: NOT validated)"] = replace(b32, cols_per_adc=8)
    print(f"\n{'lever (batch 32)':42} {'conv/MAC':>8} {'pJ/MAC':>7} {'J/tok':>7} {'tok/s':>8} {'TPOT ms':>8}  vs Raptor (J/tok lower bound, tok/s)")
    r = raptor(32)
    out["levers_batch32"] = {}
    for name, d in levers.items():
        s = skipstack(d, c, 32)
        out["levers_batch32"][name] = s
        print(f"{name:42} {s['conversions_per_MAC']:>8.1f} {s['pJ_per_MAC_crossbar']:>7.1f} {s['J_per_token']:>7.3f} "
              f"{s['tok_s']:>8.0f} {s['tpot_ms']:>8.2f}  {s['J_per_token'] / r['J_per_token_lower_bound']:>5.0f}x more energy, "
              f"{r['tok_s'] / s['tok_s']:>5.1f}x {'slower' if s['tok_s'] < r['tok_s'] else 'faster'}")
    # batch sweep of the best validated designs: SkipStack's energy per token does not fall with batch (weights stay
    # in the arrays), Raptor's does (one DRAM weight read shared by the batch), so low batch is where it can compete
    sweeps = {n: d for n, d in levers.items() if n.startswith("BEST k=32")}
    out["best_batch_sweep"] = {}
    for name, d in sweeps.items():
        print(f"\n{name}\n{'batch':>5} | {'Raptor tok/s':>12} {'TPOT ms':>8} {'J/tok':>8} | {'SkipStack tok/s':>15} {'TPOT ms':>8} "
              f"{'J/tok':>8} | energy ratio")
        out["best_batch_sweep"][name] = {}
        for b in (1, 2, 4, 8, 16, 32, 64):
            r, s_ = raptor(b), skipstack(d, c, b)
            out["best_batch_sweep"][name][b] = {"raptor": r, "skipstack": s_}
            ratio = s_["J_per_token"] / r["J_per_token_lower_bound"]
            print(f"{b:>5} | {r['tok_s']:>12.0f} {r['tpot_ms']:>8.3f} {r['J_per_token_lower_bound']:>8.4f} | "
                  f"{s_['tok_s']:>15.0f} {s_['tpot_ms']:>8.2f} {s_['J_per_token']:>8.3f} | "
                  f"{ratio:5.2f}x {'more' if ratio > 1 else 'less'}")
    (OUT / "rollup_raptor.json").write_text(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
