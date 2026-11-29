"""Shared helpers for the SKY130 ngspice testbenches: PDK location, batch runs, result parsing.

Every testbench builds a netlist string, calls run(), and gets back the .meas results and the wrdata waveforms.
The PDK is located from $PDK_ROOT (default: ../tools/pdk next to the repo, installed with volare).
"""
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PDK_ROOT = Path(os.environ.get("PDK_ROOT", REPO.parent / "tools" / "pdk"))
PDK_LIB = PDK_ROOT / "sky130A" / "libs.tech" / "ngspice" / "sky130.lib.spice"
# standard cells: the cells we use, fetched from github.com/google/skywater-pdk-libs-sky130_fd_sc_hd (cells/*/*.spice)
SC_HD_SPICE = PDK_ROOT.parent / "sky130_fd_sc_hd_subset.spice"
RERAM_LIB = HERE / "models" / "reram_sky130.lib"
OUT = HERE / "out"
NGSPICE = os.environ.get("NGSPICE", "ngspice")

# SKY130 device names (open_pdks ngspice models; W and L are given in micrometres)
NFET = "sky130_fd_pr__nfet_01v8"
PFET = "sky130_fd_pr__pfet_01v8"
NFET_HV = "sky130_fd_pr__nfet_g5v0d10v5"   # 5 V access transistor of the SkyWater 1T1R cell
PFET_HV = "sky130_fd_pr__pfet_g5v0d10v5"
CAP_MIM = "sky130_fd_pr__cap_mim_m3_1"


def header(corner: str = "tt", temp: float = 27.0, stdcells: bool = False) -> str:
    """Netlist preamble: PDK corner, ReRAM model, optional standard cells, temperature."""
    lines = [f'.lib "{PDK_LIB}" {corner}', f'.include "{RERAM_LIB}"', f".temp {temp}"]
    if stdcells:
        lines.append(f'.include "{SC_HD_SPICE}"')
    return "\n".join(lines) + "\n"


def run(name: str, netlist: str, timeout: int = 3600, reuse: bool = False) -> dict:
    """Run ngspice in batch mode on `netlist`; return {'meas': {...}, 'log': str}.

    Netlists write waveforms with `wrdata out/<file>`; read them with read_wrdata().
    reuse=True skips the simulation when out/<name>.cir already holds exactly this netlist and its log and every
    wrdata output exist and are newer than it (so a re-analysis never mixes in results of a different netlist).
    """
    OUT.mkdir(parents=True, exist_ok=True)
    cir = OUT / f"{name}.cir"
    log = OUT / f"{name}.log"
    # ngspice here is built with OpenMP (2 threads by default); we run many simulations in parallel, so one thread
    # each avoids oversubscribing the cores. Performance only; the line is ignored when checking reuse.
    nthr = int(os.environ.get("SPICE_THREADS", "1"))
    if "\n.control" in netlist and "num_threads" not in netlist:
        netlist = netlist.replace("\n.control", f"\n.control\nset num_threads={nthr}", 1)
    strip = lambda t: re.sub(r"^(set num_threads=\d+|\.save .*)\n", "", t, flags=re.M)   # neither changes results
    if reuse and cir.exists() and log.exists() and strip(cir.read_text()) == strip(netlist):
        outs = [HERE / f for f in re.findall(r"^\s*wrdata\s+(\S+)", netlist, re.M)]
        if all(o.exists() and o.stat().st_mtime >= cir.stat().st_mtime for o in outs):
            text = log.read_text()
            return {"meas": parse_meas(text), "log": text, "reused": True}
    cir.write_text(netlist)
    p = subprocess.run([NGSPICE, "-b", "-o", str(log), str(cir)], cwd=HERE,
                       capture_output=True, text=True, timeout=timeout)
    text = log.read_text() if log.exists() else p.stdout + p.stderr
    if p.returncode != 0 or re.search(r"^\s*Error", text, re.M):
        raise RuntimeError(f"ngspice failed on {cir} (see {log}):\n" + "\n".join(text.splitlines()[-25:]))
    return {"meas": parse_meas(text), "log": text}


def parse_meas(text: str) -> dict:
    """Collect `name = value` lines that ngspice prints for .meas statements."""
    out = {}
    for m in re.finditer(r"^\s*([a-z_][\w]*)\s*=\s*([-+0-9.eE]+)", text, re.M | re.I):
        try:
            out[m.group(1).lower()] = float(m.group(2))
        except ValueError:
            pass
    return out


def read_wrdata(path: Path) -> dict:
    """Read an ngspice `wrdata` file written with `set wr_vecnames` and `set wr_singlescale`."""
    with open(path) as f:
        names = f.readline().split()
    data = np.loadtxt(path, skiprows=1, ndmin=2)
    return {n: data[:, i] for i, n in enumerate(names)}
