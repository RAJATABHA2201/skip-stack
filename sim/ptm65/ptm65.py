"""PTM 65 nm technology for the SkipStack circuit testbenches (ngspice). SIMULATED with a PREDICTIVE model.

Model: Predictive Technology Model, 65 nm bulk CMOS (BSIM4, level 54; Arizona State / U. Minnesota, public),
tools/dl/ptm65/65nm_bulk.pm, devices `nmos` / `pmos`, nominal supply 1.1 V, drawn L = 65 nm (xl = -30 nm).
Fetch it with sim/ptm65/fetch_ptm65.sh (official link on https://mec.umn.edu/ptm, checksum in 65nm_bulk.pm.sha256).
PTM is not a foundry PDK: no layout rules, no corners, no mismatch statistics. Results are labelled accordingly.

Porting rule (one rule for every block, so nothing is hand-tuned for 65 nm): the validated SKY130 circuits keep their
topology, currents, capacitors, timing and the ReRAM cell; every transistor W and L is scaled by 65/150 (the ratio
of the minimum lengths, the same factor as the 65 nm kit's sar65 sizes), with L >= 65 nm and W >= 0.12 um; all
supplies become VDD = 1.1 V. Junction (diffusion) areas are not given, exactly as in the 130 nm hand netlists and the
SkyWater standard-cell netlists used there, so the two nodes are priced with the same method.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
MODEL = Path(os.environ.get("PTM65_MODEL", REPO.parent / "tools" / "dl" / "ptm65" / "65nm_bulk.pm"))
MODEL_SHA256 = "80ad3c0ea55ff0eaf345fe382b89c78ff2770f7eff8dfac4082a801c78b59e86"
RERAM_LIB = REPO / "sim" / "sky130" / "models" / "reram_sky130.lib"     # SkyWater ReRAM, native ngspice port
OUT = HERE / "out"
NGSPICE = os.environ.get("NGSPICE", str(Path(sys.prefix) / "bin" / "ngspice"))

VDD = 1.1                  # PTM 65 nm nominal supply
LMIN = 0.065               # um, drawn
SCALE = 0.065 / 0.15       # SKY130 -> 65 nm size factor (minimum-length ratio)
WMIN = 0.12                # um
I_UNIT = 2e-6              # bias unit current, as at 130 nm


def sz(w: float, l: float) -> tuple[float, float]:
    """SKY130 W, L (um) -> 65 nm W, L (um) under the porting rule."""
    return max(WMIN, w * SCALE), max(LMIN, l * SCALE)


def mos(name: str, d: str, g: str, s: str, b: str, pol: str, w: float, l: float) -> str:
    """One PTM transistor; w, l in um (already 65 nm sizes)."""
    return f"M{name} {d} {g} {s} {b} {pol}mos W={w:.4g}u L={l:.4g}u"


def mos130(name: str, d: str, g: str, s: str, b: str, pol: str, w130: float, l130: float) -> str:
    """A SKY130 transistor of the validated design, ported with sz()."""
    return mos(name, d, g, s, b, pol, *sz(w130, l130))


def header(temp: float = 27.0) -> str:
    return f'.include "{MODEL}"\n.include "{RERAM_LIB}"\n.temp {temp}\n'


def check_model() -> None:
    import hashlib
    if not MODEL.exists():
        raise SystemExit(f"PTM model missing: {MODEL} (run sim/ptm65/fetch_ptm65.sh)")
    h = hashlib.sha256(MODEL.read_bytes()).hexdigest()
    if h != MODEL_SHA256:
        raise SystemExit(f"PTM model checksum {h} != {MODEL_SHA256}")


def run(name: str, netlist: str, timeout: int = 3600) -> dict:
    """ngspice batch run; netlists write waveforms with `wrdata out/<file>` (cwd = sim/ptm65)."""
    OUT.mkdir(parents=True, exist_ok=True)
    cir, log = OUT / f"{name}.cir", OUT / f"{name}.log"
    if "\n.control" in netlist and "num_threads" not in netlist:
        netlist = netlist.replace("\n.control", "\n.control\nset num_threads=1", 1)
    cir.write_text(netlist)
    p = subprocess.run([NGSPICE, "-b", "-o", str(log), str(cir)], cwd=HERE, capture_output=True, text=True,
                       timeout=timeout)
    text = log.read_text() if log.exists() else p.stdout + p.stderr
    if p.returncode != 0 or re.search(r"^\s*Error", text, re.M):
        raise RuntimeError(f"ngspice failed on {cir} (see {log}):\n" + "\n".join(text.splitlines()[-25:]))
    return {"log": text}


def read_wrdata(path: Path) -> dict:
    with open(path) as f:
        names = f.readline().split()
    data = np.loadtxt(path, skiprows=1, ndmin=2)
    return {n.lower(): data[:, i] for i, n in enumerate(names)}


# ---- column blocks: the SKY130 blocks.py circuits under the porting rule ----

def bias_gen() -> list[str]:
    """blocks.bias_gen(): ideal reference into a PMOS diode (vbp), mirrored NMOS diode (vbn); drawn from VDD."""
    return ["Vbref vdd bref 0", mos130("bd", "vbp", "vbp", "bref", "bref", "p", 2, 0.5), f"Ibias vbp 0 {I_UNIT}",
            mos130("bm", "vbn", "vbp", "bref", "bref", "p", 2, 0.5), mos130("bn", "vbn", "vbn", "0", "0", "n", 1, 0.5)]


def sense(col: str, c_int: float, tail_m: int = 2, w_clamp: float = 4.0, bleed_m: int = 1, l_ota: float = 0.5,
          l_bleed: float = 2.0, c_comp: float = 0.0, bleed_src_m: float | None = None) -> list[str]:
    """blocks.sense() with the chosen 130 nm k = 32 design (column_vwl_1.8_lowG_v2: tail 2 units, L_ota 0.5,
    clamp W 4, bleed 1 unit at L 2: PMOS source into the integration node and NMOS sink from the bitline, both on
    the shared L 0.5 bias diodes, which at 130 nm gave a weak source and a ~5 uA sink). PMOS-input 5T OTA holds
    the bitline at vref; NMOS clamp; ideal C_int (a MIM cap at 130 nm). bleed_src_m: PMOS source units when they
    differ from the sink's (None = same, 0 = NMOS sink only), as blocks.sense()."""
    c = col
    s = l_ota / 0.5
    out = [mos130(f"{c}t", f"{c}_tail", "vbp", "vdd", "vdd", "p", 2 * tail_m, 0.5),
           mos130(f"{c}1", f"{c}_x", "vref", f"{c}_tail", "vdd", "p", 2 * s, l_ota),
           mos130(f"{c}2", f"{c}_gc", f"{c}_b0", f"{c}_tail", "vdd", "p", 2 * s, l_ota),
           mos130(f"{c}3", f"{c}_x", f"{c}_x", "0", "0", "n", 1 * s, l_ota),
           mos130(f"{c}4", f"{c}_gc", f"{c}_x", "0", "0", "n", 1 * s, l_ota),
           mos130(f"{c}c", f"{c}_int", f"{c}_gc", f"{c}_b0", "0", "n", w_clamp, 0.15),
           mos130(f"{c}p", f"{c}_int", "preb", "vdd", "vdd", "p", 2, 0.15),
           f"C{c}ci {c}_int 0 {c_int:.6g}"]
    if c_comp > 0:
        out.append(f"C{c}cc {c}_gc 0 {c_comp:.6g}")
    if bleed_m:
        sb = l_bleed / 0.5
        src_m = bleed_m if bleed_src_m is None else bleed_src_m
        if src_m:
            out.append(mos130(f"{c}bp", f"{c}_int", "vbp", "vdd", "vdd", "p", 2 * src_m * sb, l_bleed))
        out.append(mos130(f"{c}bn", f"{c}_b0", "vbn", "0", "0", "n", 1 * bleed_m * sb, l_bleed))
    return out


# 1T1R access transistor: core NMOS, wordline at VDD. L = 2 x LMIN cuts the off-state leakage of the unselected rows
# 6x vs L = 65 nm (0.62 vs 3.8 nA/um at Vds = 0.2 V, measured by run_ptm65.py devices); W is chosen by run_ptm65.py
# cell so that the access drop at the top level does not exceed the 130 nm cell's (1.25 %).
L_ACC = 0.13


def column_cells(col: str, tfs: list[float], wl: list[str], r_seg: float, c_seg: float, w_acc: float) -> list[str]:
    """blocks.column_cells(): rows on a distributed bitline {col}_b0 (sense end) .. {col}_b<R>."""
    out = []
    for i, tf in enumerate(tfs):
        a, b = f"{col}_b{i}", f"{col}_b{i + 1}"
        out += [f"R{col}w{i} {a} {b} {r_seg:.4g}", f"C{col}w{i} {b} 0 {c_seg:.4g}",
                f"X{col}r{i} {b} {col}_m{i} reram_read tf={tf:.6e}",
                mos(f"{col}a{i}", f"{col}_m{i}", wl[i], "0", "0", "n", w_acc, L_ACC)]
    return out
