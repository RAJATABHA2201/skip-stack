"""Generates the SkipStack 65 nm Spectre testbenches (sim/spectre/tb65/*.scs). PDK-agnostic: every transistor is a
`skip_nmos` / `skip_pmos` instance and every netlist includes pdk.local.scs, which exists ONLY on the lab machine and
maps those names to the TSMC 65 nm devices. Nothing from the PDK is read, copied or needed here.

The ReRAM is SkyWater's public Verilog-A model (tb65/reram.va, Apache-2.0), the same device equations as the SKY130
runs, with the low-conductance 2-bit cell levels of sim/sky130 (out/cell.json, design vwl_1.8_lowG).
Circuits = the SKY130 topologies (sim/sky130/blocks.py, tb_column.py, tb_adc.py), first-pass sizes for 65 nm: expect
to re-size in the lab (W/L are parameters at the top of each file).

  tb1_devices.scs     Id-Vgs / Id-Vds of skip_nmos / skip_pmos: proves the PDK mapping, gives Ron and Vth
  tb2_cell.scs        1T1R read current per level at V_read, leakage (wordline off), access-width and temperature sweeps
  tb3_column.scs      one 128-cell column, 32-row OU: OTA clamp holds the bitline at V_read, the cell currents
                      discharge an integration capacitor; transfer vs number of active rows (linearity), energy
  tb4_comparator.scs  StrongARM latch: decision vs a slow differential ramp -> offset; Monte Carlo (mismatch)
  tb3r_p00..11.scs    the tb3 column with random weights and inputs: energy per column read (= the 130 nm E_col)
  tb5_sar_b1..6.scs   6-bit SAR ADC at each weight-aware width b (sar65.py): StrongARM + SR latch, binary DAC,
                      transistor-level SAR logic (sar65_cells.scs, no standard cells needed); code check and energy
                      per conversion split by supply. The same circuit is checked locally in ngspice/SKY130
                      against the 130 nm standard-cell ADC (validate_sar65.py).
  run65.sh            runs everything above, then post65.py
Run:  python sim/spectre/make_tb65.py          then on the lab machine see tb65/README.md
"""
from __future__ import annotations

import random
from pathlib import Path

import sar65

HERE = Path(__file__).resolve().parent
OUT = HERE / "tb65"
TF = [3.3e-9, 3.774391831720701e-9, 3.9393925359631923e-9, 4.041812611465593e-9]   # low-G levels, out/cell.json

COMMON = f"""// SkipStack 65 nm testbenches: common definitions. No PDK content here: pdk.local.scs (lab machine only) maps
// skip_nmos / skip_pmos to the foundry devices and sets VDD and LMIN.
simulator lang=spectre
global 0
include "pdk.local.scs"
ahdl_include "reram.va"
parameters VREAD=0.2 TEMPC=27
// ReRAM filament thickness per weight level (2 bits/cell, low-conductance cell): 3.26 MOhm, 582 k, 319 k, 220 k at 0.2 V
parameters TF0={TF[0]:.6e} TF1={TF[1]:.6e} TF2={TF[2]:.6e} TF3={TF[3]:.6e}

// 1T1R cell: bitline (top electrode) - ReRAM - access NMOS (gate = wordline) - source line
subckt cell1t1r (bl wl sl) parameters tf=3.3e-9 wacc=0.4u lacc=LMIN tempc=27
    RR (bl mid) sky130_fd_pr_reram__reram_cell Tfilament_0=tf Temperature_0=273.15+tempc
    MA (mid wl sl 0) skip_nmos w=wacc l=lacc
ends cell1t1r

// 5-transistor OTA, NMOS input pair, mirror load: out is INVERTING in inp, non-inverting in inn
subckt ota5 (inp inn out vdd vbn) parameters win=2u lin=0.24u wld=2u lld=0.24u wt=2u lt=0.5u
    M1 (n1 inn tail 0) skip_nmos w=win l=lin
    M2 (out inp tail 0) skip_nmos w=win l=lin
    M3 (n1 n1 vdd vdd) skip_pmos w=wld l=lld
    M4 (out n1 vdd vdd) skip_pmos w=wld l=lld
    MT (tail vbn 0 0) skip_nmos w=wt l=lt
ends ota5

// StrongARM latch comparator: clk high = evaluate, low = reset; outp high when inp > inn
subckt strongarm (inp inn clk outp outn vdd) parameters win=1u lin=0.12u wl=0.5u wt=1u
    MT  (tail clk 0 0)   skip_nmos w=wt l=LMIN
    M1  (x1 inp tail 0)  skip_nmos w=win l=lin
    M2  (x2 inn tail 0)  skip_nmos w=win l=lin
    M3  (on op x1 0)     skip_nmos w=wl l=LMIN
    M4  (op on x2 0)     skip_nmos w=wl l=LMIN
    M5  (on op vdd vdd)  skip_pmos w=wl l=LMIN
    M6  (op on vdd vdd)  skip_pmos w=wl l=LMIN
    MR1 (on clk vdd vdd) skip_pmos w=wl l=LMIN
    MR2 (op clk vdd vdd) skip_pmos w=wl l=LMIN
    MR3 (x1 clk vdd vdd) skip_pmos w=wl l=LMIN
    MR4 (x2 clk vdd vdd) skip_pmos w=wl l=LMIN
    // output buffers (inverters): outp = NOT on
    MBP1 (outp on vdd vdd) skip_pmos w=0.6u l=LMIN
    MBN1 (outp on 0 0)     skip_nmos w=0.3u l=LMIN
    MBP2 (outn op vdd vdd) skip_pmos w=0.6u l=LMIN
    MBN2 (outn op 0 0)     skip_nmos w=0.3u l=LMIN
ends strongarm

// inverter used as a DAC bottom-plate driver (supply = the reference)
subckt inv (in out vh) parameters wn=0.3u wp=0.6u
    MP (out in vh vh) skip_pmos w=wp l=LMIN
    MN (out in 0 0)   skip_nmos w=wn l=LMIN
ends inv
"""

TB1 = """// tb1: device check (run first). Id-Vgs at |Vds| = VDD and Id-Vds at |Vgs| = VDD, W = 1 um, L = LMIN.
include "common.scs"
VDN (dn 0) vsource dc=VDD
VGN (gn 0) vsource dc=0
MN  (dn gn 0 0) skip_nmos w=1u l=LMIN
VS  (vdd 0) vsource dc=VDD
VDP (dp 0) vsource dc=0
VGP (gp 0) vsource dc=VDD
MP  (dp gp vdd vdd) skip_pmos w=1u l=LMIN
save VDN:p VS:p VDP:p
idvg_n dc dev=VGN param=dc start=0 stop=VDD step=0.01
idvg_p dc dev=VGP param=dc start=0 stop=VDD step=0.01
idvd_n alter dev=VGN param=dc value=VDD
idvd_nsw dc dev=VDN param=dc start=0 stop=VDD step=0.01
// Ron near Vds = 0 (the access transistor regime): small Vds sweep at Vgs = VDD
ron_n dc dev=VDN param=dc start=0 stop=0.1 step=0.005
"""


def tb2() -> str:
    lines = ["// tb2: 1T1R cell. Read current per level at V_read (wordline = VDD), leakage of an LRS cell with the",
             "// wordline off, I-V of the top level, and sweeps of the access width and the temperature.",
             'include "common.scs"', "parameters WACC=0.4u",
             "VWL (wl 0) vsource dc=VDD", "VWLOFF (wloff 0) vsource dc=0"]
    for k in range(4):
        lines += [f"VB{k} (b{k} 0) vsource dc=VREAD", f"X{k} (b{k} wl 0) cell1t1r tf=TF{k} wacc=WACC tempc=TEMPC"]
    lines += ["VBL (bl 0) vsource dc=VREAD", "XL (bl wloff 0) cell1t1r tf=TF3 wacc=WACC tempc=TEMPC",
              "save VB0:p VB1:p VB2:p VB3:p VBL:p",
              "op27 dc",
              "iv3 dc dev=VB3 param=dc start=0 stop=0.4 step=0.01",
              "sweepW sweep param=WACC values=[0.2u 0.4u 0.8u 1.6u] {", "    opW dc", "}",
              "// 105 C: the transistors (circuit temperature) and the ReRAM model (its own Temperature_0) together",
              "t105 alter param=temp value=105", "p105 alter param=TEMPC value=105", "op105 dc"]
    return "\n".join(lines) + "\n"


def tb3(rows: int = 128, k: int = 32, pattern: tuple | None = None) -> str:
    """32-row OU of a 128-row column. Active rows 0..NACT-1 (level LEV) pulse their wordlines for T_INT; rows k..127
    are LRS with wordlines off (leakage). Clamp: OTA(+ = VREAD, - = bitline) drives the NMOS clamp between the
    integration node (precharged to VDD) and the bitline. After the hold the precharge turns on again, so the energy
    window [TPRE, end] includes restoring the integration node, as the 130 nm column energy does (tb_column.py).
    pattern = (levels[rows], inputs[k]): one random-data read (tb3r_pNN.scs) instead of the NACT sweep."""
    if pattern is None:
        head = ["// tb3: one 128-cell column, 32-row OU read. Output: drop of the integration node after T_INT, vs the",
                "// number of active rows NACT (all at level 3 = 220 kOhm): linearity of the clamp + integrator; energy",
                "// from the VDD and VREF supply currents. Bitline wire: RSEG/CSEG per cell (set from your metal stack)."]
    else:
        head = ["// tb3r: the tb3 column with RANDOM weights (2-bit levels, every row) and random input bits on the 32",
                "// OU rows: energy per column read for random data (the 130 nm E_col is the same measurement).",
                "// Generated with Python random.Random(0); one file per pattern."]
    lines = head + ['include "common.scs"',
             "parameters WACC=0.4u NACT=32 CINT=575f RSEG=2 CSEG=0.3f TPRE=3n TINT=10n TEDGE=0.2n WCL=4u CCOMP=30f",
             "parameters IB=4u THOLD=3n",
             "VSUP (vdd 0) vsource dc=VDD", "VREF (vref 0) vsource dc=VREAD",
             "IBIAS (vdd vbn) isource dc=IB", "MBD (vbn vbn 0 0) skip_nmos w=2u l=0.5u",
             "XO (bl0 vref gcl vdd vbn) ota5          // bitline on the inverting input: negative feedback",
             "CC (gcl 0) capacitor c=CCOMP",
             "MCL (int gcl bl0 0) skip_nmos w=WCL l=LMIN",
             "CI (int 0) capacitor c=CINT",
             "// precharge (active low): on until TPRE, off for the read + hold, on again to restore the node",
             "VPRE (pre 0) vsource type=pulse val0=0 val1=VDD delay=TPRE rise=0.1n fall=0.1n "
             "width=TINT+2*TEDGE+0.2n+THOLD period=2u",
             "MPRE (int pre vdd vdd) skip_pmos w=2u l=LMIN"]
    for i in range(rows):
        a, b = f"bl{i}", f"bl{i + 1}"
        tf = "TF3" if pattern is None else f"TF{pattern[0][i]}"
        lines.append(f"RW{i} ({a} {b}) resistor r=RSEG")
        lines.append(f"CW{i} ({b} 0) capacitor c=CSEG")
        if i < k:
            on = f"(({i} < NACT) ? VDD : 0)" if pattern is None else ("VDD" if pattern[1][i] else "0")
            lines.append(f"VWL{i} (wl{i} 0) vsource type=pulse val0=0 val1={on} "
                         f"delay=TPRE+0.2n rise=TEDGE fall=TEDGE width=TINT period=2u")
            lines.append(f"XC{i} ({b} wl{i} 0) cell1t1r tf={tf} wacc=WACC tempc=TEMPC")
        else:
            lines.append(f"XC{i} ({b} 0 0) cell1t1r tf={tf} wacc=WACC tempc=TEMPC")
    lines.append("save int bl0 gcl vdd VSUP:p VREF:p")
    stop = "2*TPRE+TINT+2*TEDGE+0.2n+THOLD"
    if pattern is None:
        lines += ["sweepN sweep param=NACT values=[0 1 2 4 8 12 16 20 24 28 32] {",
                  f"    tr tran stop={stop} maxstep=50p", "}"]
    else:
        lines.append(f"tr tran stop={stop} maxstep=50p")
    return "\n".join(lines) + "\n"


def tb3_patterns(n: int = 12, rows: int = 128, k: int = 32) -> list:
    rng = random.Random(0)
    return [([rng.randrange(4) for _ in range(rows)], [rng.randrange(2) for _ in range(k)]) for _ in range(n)]


TB4 = """// tb4: StrongARM comparator. inp - inn ramps from -VRAMP to +VRAMP over TRAMP while the comparator is clocked;
// the offset is the differential input at the first high decision (post65.py). Then Monte Carlo of the mismatch.
include "common.scs"
parameters VCM=VDD-0.22 VRAMP=20m TRAMP=2u TCLK=20n   // VCM = the SAR inputs' mid-range (V_top - V_RP/2)
VSUP (vdd 0) vsource dc=VDD
VP (inp 0) vsource type=pwl wave=[0 VCM-VRAMP/2 TRAMP VCM+VRAMP/2]
VN (inn 0) vsource type=pwl wave=[0 VCM+VRAMP/2 TRAMP VCM-VRAMP/2]
VCK (clk 0) vsource type=pulse val0=0 val1=VDD delay=TCLK/2 rise=50p fall=50p width=TCLK/2-0.1n period=TCLK
XC (inp inn clk outp outn vdd) strongarm
CLP (outp 0) capacitor c=2f
CLN (outn 0) capacitor c=2f
save inp inn clk outp outn VSUP:p
tr tran stop=TRAMP maxstep=0.2n
mc1 montecarlo numruns=50 seed=12345 variations=mismatch savefamilyplots=yes {
    trmc tran stop=TRAMP maxstep=0.2n
}
"""

README = """# SkipStack 65 nm Spectre kit (lab machine)

PDK-agnostic testbenches: they instantiate `skip_nmos` / `skip_pmos` and include `pdk.local.scs`, which you create
on the lab machine from `../pdk.local.scs.example`. **Do not copy pdk.local.scs or any PDK file off the lab machine,
and do not commit it** (it is git-ignored). Bring back only `out/results65.json` (circuit-level numbers). `out/devices65_LAB_ONLY.json` (device Ion/Vth/Ron and cell currents) stays on the lab machine.

## 0. Setup (5 min)
```
cp ../pdk.local.scs.example pdk.local.scs        # then edit: model include + corner, VDD, LMIN,
                                                 # skip_nmos / skip_pmos subckts -> your core nch / pch
```
`skip_nmos` and `skip_pmos` take `w` and `l` in metres (e.g. `w=0.4u l=60n`), terminals (d g s b).
Use the core (1.0 / 1.2 V) devices. Keep `VDD` = the core supply.

## 1. Run
```
./run65.sh            # all testbenches in order, logs in out/*.log, then post65.py -> out/results65.json
./run65.sh tb1 tb2    # or only some of them (tb1 tb2 tb3 tb3r tb4 tb5), e.g. to debug one
```
Each one is a plain `spectre <file>.scs +escchars +lqtimeout 10800 -format psfascii -raw out/<name> =log out/<name>.log`.
Order: tb1 (devices: proves the mapping) -> tb2 (cell currents) -> tb3 / tb3r (column) -> tb4 (comparator, with a
50-run Monte Carlo) -> tb5 (ADC, six files, one per bit width). tb5 needs only transistors and capacitors.

## 2. What to look at if something fails
| Symptom | Likely fix |
|---|---|
| `skip_nmos` undefined | the subckt names in pdk.local.scs |
| tb1 Id tiny / zero | wrong model section/corner, or w/l units (metres) |
| tb2 currents far from 61 / 344 / 627 / 909 nA (levels 0-3 at 0.2 V, SKY130 values) | access device too weak: raise WACC |
| tb3 int node does not drop linearly | clamp OTA bias (IB), clamp width WCL, CINT |
| tb4 offset huge / no decisions | VCM inside the input pair's range, clock levels; MC needs the mismatch section |
| tb5 codes all 0 or all max | V_top / V_RP (the input range is V_top - V_RP .. V_top); comparator sizes |
| tb5 codes off by a constant | comparator kickback offset: fine (post65 reports it; the 130 nm design trims V_top) |
| tb5 convergence | add `options1 options method=gear2only` after the includes |

What post65.py reports for tb5, per bit width b = 1..6: codes at every code centre, the constant offset, wrong codes
after that offset, monotonicity, energy per conversion by supply (vcmp comparator, vlog logic, vrp / vtop DAC).
First-pass sizes are scaled from the SKY130 designs; re-size freely (the W/L parameters sit at the top of each file).
"""

RUN = """#!/bin/bash
# SkipStack 65 nm kit: run the testbenches (all, or those named: tb1 tb2 tb3 tb3r tb4 tb5), then post65.py.
cd "$(dirname "$0")" || exit 1
[ -f pdk.local.scs ] || { echo "pdk.local.scs missing: cp ../pdk.local.scs.example pdk.local.scs and edit it"; exit 1; }
mkdir -p out
want=" ${*:-tb1 tb2 tb3 tb3r tb4 tb5} "
fail=0
sim() {   # sim <netlist> <name>
    echo "== $1"
    if spectre "$1" +escchars +lqtimeout 10800 -format psfascii -raw "out/$2" =log "out/$2.log" > /dev/null 2>&1; then
        echo "   ok"
    else
        echo "   FAILED: see out/$2.log"; grep -m5 -iE "error|fatal" "out/$2.log" | sed 's/^/   /'; fail=1
    fi
}
[[ $want == *" tb1 "* ]] && sim tb1_devices.scs tb1
[[ $want == *" tb2 "* ]] && sim tb2_cell.scs tb2
[[ $want == *" tb3 "* ]] && sim tb3_column.scs tb3
if [[ $want == *" tb3r "* ]]; then for f in tb3r_p*.scs; do sim "$f" "${f%.scs}"; done; fi
[[ $want == *" tb4 "* ]] && sim tb4_comparator.scs tb4
if [[ $want == *" tb5 "* ]]; then for b in 1 2 3 4 5 6; do sim "tb5_sar_b$b.scs" "tb5_b$b"; done; fi
python3 post65.py out
[ $fail = 0 ] || echo "some testbenches failed (see above); results65.json has what ran"
"""


def main() -> None:
    OUT.mkdir(exist_ok=True)
    (OUT / "out").mkdir(exist_ok=True)
    files = {"common.scs": COMMON, "tb1_devices.scs": TB1, "tb2_cell.scs": tb2(), "tb3_column.scs": tb3(),
             "tb4_comparator.scs": TB4, "sar65_cells.scs": sar65.cells_file(), "README.md": README, "run65.sh": RUN}
    for j, pat in enumerate(tb3_patterns()):
        files[f"tb3r_p{j:02d}.scs"] = tb3(pattern=pat)
    for b in range(1, sar65.N_BITS + 1):
        files[f"tb5_sar_b{b}.scs"] = sar65.spectre_tb(b)
    for n, t in files.items():
        (OUT / n).write_text(t)
    (OUT / "run65.sh").chmod(0o755)
    for old in ("tb5_sar6.scs", "sar6_logic.va"):          # replaced by tb5_sar_b*.scs + sar65_cells.scs
        (OUT / old).unlink(missing_ok=True)
    print("wrote", ", ".join(files))


if __name__ == "__main__":
    main()
