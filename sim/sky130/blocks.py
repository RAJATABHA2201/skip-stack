"""Reusable SKY130 circuit generators for the crossbar testbenches (netlist text, ngspice syntax).

Every block here is transistor-level with PDK devices; the testbenches and the full tile compose them.
"""
from __future__ import annotations

import math

from spice import CAP_MIM, NFET, NFET_HV, PFET
from wires import wire_rc

VDD = 1.8
MIM_CA, MIM_CP = 2.0e-15, 0.19e-15      # SKY130 tt: camimc (F/um^2), cpmimc (F/um) for cap_mim_m3_1


def mim_side_um(c: float) -> float:
    """Side of a square cap_mim_m3_1 with capacitance c (solves CA*s^2 + 4*CP*s = c)."""
    return (-4 * MIM_CP + math.sqrt(16 * MIM_CP ** 2 + 4 * MIM_CA * c)) / (2 * MIM_CA)


def mim(name: str, a: str, b: str, c: float) -> str:
    s = mim_side_um(c)
    return f"X{name} {a} {b} {CAP_MIM} w={s:.3f} l={s:.3f}"


def column_cells(col: str, tfs: list[float], wl: list[str], cell_h_um: float, bl_w_um: float,
                 w_acc: float, l_acc: float, bl_layer: str = "met2") -> list[str]:
    """One crossbar column: rows on a distributed bitline {col}_b0 (sense end) .. {col}_b<R> (met2 by default:
    the SkyWater ReRAM sits between met1 and met2; a thicker upper metal can strap it).

    Row i: ReRAM (state tfs[i]) from bitline node {col}_b<i+1> to the access transistor, gate wl[i], source 0.
    """
    r_seg, c_seg = wire_rc(bl_layer, cell_h_um, bl_w_um)
    out = []
    for i, tf in enumerate(tfs):
        a, b = f"{col}_b{i}", f"{col}_b{i + 1}"
        out += [f"R{col}w{i} {a} {b} {r_seg:.4g}", f"C{col}w{i} {b} 0 {c_seg:.4g}",
                f"X{col}r{i} {b} {col}_m{i} reram_read tf={tf:.6e}",
                f"X{col}a{i} {col}_m{i} {wl[i]} 0 0 {NFET_HV} W={w_acc} L={l_acc}"]
    return out


I_UNIT = 2e-6     # bias unit current: every mirror below is a multiple of this


def bias_gen() -> list[str]:
    """Shared bias: ideal reference current into a PMOS diode (vbp) and a mirrored NMOS diode (vbn).

    One per tile; both branch currents are drawn from VDD and counted in the energy (Vbref measures the first).
    """
    return ["Vbref vdd bref 0", f"Xbd vbp vbp bref bref {PFET} W=2 L=0.5", f"Ibias vbp 0 {I_UNIT}",
            f"Xbm vbn vbp bref bref {PFET} W=2 L=0.5", f"Xbn vbn vbn 0 0 {NFET} W=1 L=0.5"]


def bias_bleed(l_bleed: float) -> list[str]:
    """Bias for a matched bleed: diodes with the bleed devices' own channel length, so the PMOS source and the NMOS
    sink each mirror I_UNIT per bleed unit. (Biasing L = 2 um bleed devices from the L = 0.5 um diodes of bias_gen()
    gave 0.54 uA source vs 5.29 uA sink in a DC check, i.e. 4.75 uA net discharge of every integration node.)"""
    sb = l_bleed / 0.5
    return [f"Xbbd vbpb vbpb vdd vdd {PFET} W={2 * sb:g} L={l_bleed}", f"Ibb vbpb 0 {I_UNIT}",
            f"Xbbm vbnb vbpb vdd vdd {PFET} W={2 * sb:g} L={l_bleed}", f"Xbbn vbnb vbnb 0 0 {NFET} W={1 * sb:g} L={l_bleed}"]


def sense(col: str, c_int: float, c_comp: float = 30e-15, tail_m: int = 1, w_clamp: float = 4.0,
          bleed_m: int = 0, l_ota: float = 0.5, l_bleed: float = 0.5, bleed_bias: str = "shared",
          bleed_src_m: float | None = None) -> list[str]:
    """Bitline clamp (PMOS-input 5T OTA + NMOS clamp) and charge integrator for column {col}.

    Bitline {col}_b0 is regulated to vref; cell current flows from the integration node {col}_int (precharged to VDD
    while preb is low) through the clamp into the bitline, so V({col}_int) drops by sum(I)*t/C_int.
    tail_m: OTA tail current in units of I_UNIT. bleed_m: matched bleed (PMOS source into {col}_int, NMOS sink
    from the bitline, bleed_m * I_UNIT each) that keeps the clamp conducting; the two cancel in the integrated charge.
    l_ota: length of the OTA input pair and mirror load (longer = higher DC gain, so the bitline moves less with
    current); widths scale with it to keep the same overdrive. l_bleed: length of the bleed source/sink (longer =
    less channel-length modulation as the integration node swings).
    bleed_bias: "shared" = gates on bias_gen()'s L = 0.5 um diodes (matched only when l_bleed = 0.5);
    "matched" = gates on bias_bleed(l_bleed)'s diodes of the same length (add bias_bleed() to the netlist).
    bleed_src_m: PMOS source size in units when it differs from the NMOS sink (None = same; 0 = no source).
    Result of the matched-bleed sweep (out/sense_bleed.json): a strong PMOS source HURTS linearity. The integration
    node starts at VDD, so the source has no headroom at first and its current grows as the node falls, which is a
    signal-dependent current. The v2 clamp's weak source (0.54 uA vs a 5.3 uA sink) is linear; its zero-input drop
    is a constant offset.
    """
    c = col
    s = l_ota / 0.5
    out = [f"X{c}t {c}_tail vbp vdd vdd {PFET} W={2 * tail_m} L=0.5",
           f"X{c}1 {c}_x vref {c}_tail vdd {PFET} W={2 * s:g} L={l_ota}",
           f"X{c}2 {c}_gc {c}_b0 {c}_tail vdd {PFET} W={2 * s:g} L={l_ota}",
           f"X{c}3 {c}_x {c}_x 0 0 {NFET} W={1 * s:g} L={l_ota}",
           f"X{c}4 {c}_gc {c}_x 0 0 {NFET} W={1 * s:g} L={l_ota}",
           f"X{c}c {c}_int {c}_gc {c}_b0 0 {NFET} W={w_clamp} L=0.15",
           f"X{c}p {c}_int preb vdd vdd {PFET} W=2 L=0.15",
           mim(f"{c}ci", f"{c}_int", "0", c_int)]
    if c_comp > 0:
        out.append(mim(f"{c}cc", f"{c}_gc", "0", c_comp))
    if bleed_m:
        sb = l_bleed / 0.5        # same W/L as the bias diodes (L = 0.5), so the mirrored current stays bleed_m units
        gp, gn = ("vbpb", "vbnb") if bleed_bias == "matched" else ("vbp", "vbn")
        src_m = bleed_m if bleed_src_m is None else bleed_src_m
        if src_m:
            out.append(f"X{c}bp {c}_int {gp} vdd vdd {PFET} W={2 * src_m * sb:g} L={l_bleed}")
        out.append(f"X{c}bn {c}_b0 {gn} 0 0 {NFET} W={1 * bleed_m * sb:g} L={l_bleed}")
    return out
