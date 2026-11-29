"""T2 — the KV cache in the DRAM dies of the SkipStack stack (an HBM-style stack: base logic die, DRAM core dies
holding the KV cache, analog CIM dies holding the weights). SIMULATED with Ramulator 2.1 (cycle-level JEDEC HBM3 /
HBM4 timing and controller) + its Ayna HBM power model (CMU-SAFARI/HBM-Power: measured HBM3E / HBM4 device
characterizations, driven by the DRAM commands the controller actually issues).

Per decode step every user's whole KV history is read once. We measure, per DRAM standard and stack organization:
  * streaming read of a KV layout (consecutive 32 B bursts interleaved over pseudo-channels, bank groups, stack IDs
    and banks; each bank streams through its open row): achieved bandwidth per channel and energy per bit;
  * random 32 B reads as the bound for a layout that does not stream;
  * each twice: with Ayna's data-pattern I/O model (the stack's external PHY/DQ energy, what a GPU pays over the
    interposer) and without it (DRAM core + internal datapath to the base die on VDD). In SkipStack the KV cache does
    not leave the stack, so the core-only number is the one charged; moving data across the TSVs to wherever
    attention runs is added separately (T4), and near-bank attention (T3, AttAcc) avoids part of it.
Out: sim/dram/out/kv_hbm.json
Run: python sim/dram/kv_hbm.py
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

RAM = "/home/rajatabha/SkipStack/tools/ramulator2/python"
HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
CONFIGS = [("HBM3", "HBM3_16Gb_8hi", "HBM3_6400Mbps"), ("HBM3", "HBM3_32Gb_8hi", "HBM3_6400Mbps"),
           ("HBM3", "HBM3_32Gb_16hi", "HBM3_6400Mbps"), ("HBM4", "HBM4_32Gb_8Hi", "HBM4_8000Mbps"),
           ("HBM4", "HBM4_32Gb_16Hi", "HBM4_8000Mbps")]
READS = 1 << 17                                     # 4 MB per channel per run (32 B bursts)


def trace(org: dict, pattern: str, path: Path) -> None:
    pcs, sids, bgs, banks, cols = org["pseudochannel"], org["sid"], org["bankgroup"], org["bank"], org["column"]
    step = 8                                         # one 32 B burst = 8 column units (HBM CA includes BL)
    lines = []
    if pattern == "stream":
        r = 0
        while len(lines) < READS:
            for c in range(0, cols, step):
                for bk in range(banks):
                    for sid in range(sids):
                        for bg in range(bgs):
                            for pc in range(pcs):
                                lines.append(f"R 0,{pc},{sid},{bg},{bk},{r},{c}")
            r += 1
    else:
        rng = np.random.default_rng(0)
        for _ in range(READS):
            lines.append(f"R 0,{rng.integers(pcs)},{rng.integers(sids)},{rng.integers(bgs)},{rng.integers(banks)},"
                         f"{rng.integers(org['row'])},{rng.integers(cols // step) * step}")
    path.write_text("\n".join(lines[:READS]) + "\n")


def run_one(job: tuple) -> dict:
    sys.path.insert(0, RAM)
    import ramulator
    import ramulator.power as P
    std, org_name, timing, pattern, io = job
    cls = getattr(ramulator.dram, std)
    org = cls.org_presets[org_name]
    tpath = OUT / f"trace_{org_name}_{pattern}.txt"           # written by main() before the pool starts
    dram = cls(org_preset=org_name, timing_preset=timing)
    power = P.ayna_power() if io else P.ayna_power(enabled=False)
    ctrl = ramulator.controller.HBM34(scheduler=ramulator.scheduler.FRFCFS(),
                                      refresh_manager=ramulator.refresh_manager.AllBank(),
                                      row_policy=ramulator.row_policy.Open(),
                                      addr_mapper=ramulator.addr_mapper.PassThroughAddrMapper(), dram=dram,
                                      controller_plugins=[ramulator.controller_plugin.Ayna(power=power)])
    mem = ramulator.memory_system.GenericDRAM(clock_ratio=1, controllers=[ctrl],
                                              channel_mapper=ramulator.channel_mapper.PassThroughChannelMapper())
    sim = ramulator.Simulation(ramulator.frontend.ReadWriteTrace(clock_ratio=1, path=str(tpath)), mem)
    sim.run()
    c = sim.stats["memory_system"]["controller"]
    ay = c["controller_plugin"]
    ay = next(p for p in (ay if isinstance(ay, list) else [ay]) if p.get("impl") == "Ayna")
    bits = c["num_read_reqs_served"] * ay["tx_bytes"] * 8
    t_s = ay["E_total"] * 1e-12 / (ay["avg_power_mW"] * 1e-3)        # Ayna energy is in pJ
    channels = org["die_density"] * org["stack_height"] // org["channel_density"]
    peak = org["channel_width"] * timing_rate(cls, timing) / 8 / 1e3                 # GB/s per channel
    return {"std": std, "org": org_name, "timing": timing, "pattern": pattern, "io_model": io,
            "stack_GB": org["die_density"] * org["stack_height"] / 8 / 1024, "channels_per_stack": channels,
            "bits_read": bits, "time_us": t_s * 1e6, "GBps_per_channel": bits / 8 / t_s / 1e9,
            "peak_GBps_per_channel": peak, "GBps_per_stack": bits / 8 / t_s / 1e9 * channels,
            "pJ_per_bit": ay["E_total"] / bits, "avg_power_mW_per_channel": ay["avg_power_mW"],
            "energy_pJ": {k: ay[k] for k in ay if k.startswith("E_")},
            "row_hits": c["row_hits"], "row_misses": c["row_misses"], "row_conflicts": c["row_conflicts"]}


def timing_rate(cls, timing: str) -> float:
    return cls.timing_presets[timing]["rate"]                       # Mb/s per pin


def main() -> None:
    OUT.mkdir(exist_ok=True)
    sys.path.insert(0, RAM)
    import ramulator
    for s, o, t in CONFIGS:
        for p in ("stream", "random"):
            trace(getattr(ramulator.dram, s).org_presets[o], p, OUT / f"trace_{o}_{p}.txt")
    jobs = [(s, o, t, p, io) for s, o, t in CONFIGS for p in ("stream", "random") for io in (False, True)]
    with ProcessPoolExecutor(8) as ex:
        res = list(ex.map(run_one, jobs))
    out = {"evidence": "SIMULATED: Ramulator 2.1 (JEDEC HBM3/HBM4 timing, FR-FCFS, open row, all-bank refresh) + "
                       "Ayna HBM power model (measured HBM3E/HBM4 device characterizations)", "runs": res}
    (OUT / "kv_hbm.json").write_text(json.dumps(out, indent=1))
    print(f"{'org':16} {'pattern':7} {'I/O':4} {'GB/s/ch':>8} {'%peak':>6} {'GB/s/stack':>10} {'pJ/bit':>7} {'mW/ch':>7}")
    for r in res:
        print(f"{r['org']:16} {r['pattern']:7} {'yes' if r['io_model'] else 'no':4} {r['GBps_per_channel']:8.1f} "
              f"{100 * r['GBps_per_channel'] / r['peak_GBps_per_channel']:6.1f} {r['GBps_per_stack']:10.0f} "
              f"{r['pJ_per_bit']:7.3f} {r['avg_power_mW_per_channel']:7.0f}")


if __name__ == "__main__":
    main()
