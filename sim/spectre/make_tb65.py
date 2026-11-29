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
  tb5_sar6.scs        6-bit charge-redistribution SAR: binary cap DAC (ideal caps unless mapped), transistor
                      switches and comparator, Verilog-A SAR register (sar6_logic.va); code vs input, energy
Run:  python sim/spectre/make_tb65.py          then on the lab machine see tb65/README.md
"""
from __future__ import annotations

from pathlib import Path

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


def tb3(rows: int = 128, k: int = 32) -> str:
    """32-row OU of a 128-row column. Active rows 0..NACT-1 (level LEV) pulse their wordlines for T_INT; rows k..127
    are LRS with wordlines off (leakage). Clamp: OTA(+ = VREAD, - = bitline) drives the NMOS clamp between the
    integration node (precharged to VDD) and the bitline."""
    lines = ["// tb3: one 128-cell column, 32-row OU read. Output: drop of the integration node after T_INT, vs the",
             "// number of active rows NACT (all at level 3 = 220 kOhm): linearity of the clamp + integrator; energy",
             "// from the VDD and VREF supply currents. Bitline wire: RSEG/CSEG per cell (set from your metal stack).",
             'include "common.scs"',
             "parameters WACC=0.4u NACT=32 CINT=575f RSEG=2 CSEG=0.3f TPRE=3n TINT=10n TEDGE=0.2n WCL=4u CCOMP=30f",
             "parameters IB=4u",
             "VSUP (vdd 0) vsource dc=VDD", "VREF (vref 0) vsource dc=VREAD",
             "IBIAS (vdd vbn) isource dc=IB", "MBD (vbn vbn 0 0) skip_nmos w=2u l=0.5u",
             "XO (bl0 vref gcl vdd vbn) ota5          // bitline on the inverting input: negative feedback",
             "CC (gcl 0) capacitor c=CCOMP",
             "MCL (int gcl bl0 0) skip_nmos w=WCL l=LMIN",
             "CI (int 0) capacitor c=CINT",
             "VPRE (pre 0) vsource type=pulse val0=0 val1=VDD delay=TPRE rise=0.1n fall=0.1n width=1u period=2u",
             "MPRE (int pre vdd vdd) skip_pmos w=2u l=LMIN"]
    for i in range(rows):
        a, b = f"bl{i}", f"bl{i + 1}"
        lines.append(f"RW{i} ({a} {b}) resistor r=RSEG")
        lines.append(f"CW{i} ({b} 0) capacitor c=CSEG")
        if i < k:
            lines.append(f"VWL{i} (wl{i} 0) vsource type=pulse val0=0 val1=(({i} < NACT) ? VDD : 0) "
                         f"delay=TPRE+0.2n rise=TEDGE fall=TEDGE width=TINT period=2u")
            lines.append(f"XC{i} ({b} wl{i} 0) cell1t1r tf=TF3 wacc=WACC tempc=TEMPC")
        else:
            lines.append(f"XC{i} ({b} 0 0) cell1t1r tf=TF3 wacc=WACC tempc=TEMPC")
    lines += ["save int bl0 gcl VSUP:p VREF:p",
              "sweepN sweep param=NACT values=[0 1 2 4 8 12 16 20 24 28 32] {",
              "    tr tran stop=TPRE+TINT+3n maxstep=50p", "}"]
    return "\n".join(lines) + "\n"


TB4 = """// tb4: StrongARM comparator. inp - inn ramps from -VRAMP to +VRAMP over TRAMP while the comparator is clocked;
// the offset is the differential input at the first high decision (post65.py). Then Monte Carlo of the mismatch.
include "common.scs"
parameters VCM=0.5 VRAMP=20m TRAMP=2u TCLK=20n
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

SARVA = """// 6-bit SAR register (behavioral). Conversion = 8 clock cycles: cycle 0 samples (sample high), cycles 1..6 try bits
// 5..0 (MSB first): at each rising clock edge the previous trial bit keeps or clears from the comparator decision
// (cmp high = DAC above the input = clear), the next trial bit is set; done marks the end. Outputs swing 0..vdd.
`include "constants.vams"
`include "disciplines.vams"
module sar6_logic(clk, cmp, b5, b4, b3, b2, b1, b0, sample, done);
    input clk, cmp;
    output b5, b4, b3, b2, b1, b0, sample, done;
    electrical clk, cmp, b5, b4, b3, b2, b1, b0, sample, done;
    parameter real vdd = 1.2;
    parameter real tr = 50p;
    integer cyc, i;
    integer b[0:5];
    real vb[0:5];
    real vs, vd;
    analog begin
        @(initial_step) begin
            cyc = 0; vs = vdd; vd = 0;
            for (i = 0; i < 6; i = i + 1) b[i] = 0;
        end
        @(cross(V(clk) - vdd/2, +1)) begin
            // cycle c = 2..7 decides the bit tried in cycle c-1 (bit 7-c): comparator high = DAC above input = clear
            if (cyc >= 2 && cyc <= 7 && V(cmp) > vdd/2) b[7 - cyc] = 0;
            if (cyc == 0) begin vs = vdd; vd = 0; for (i = 0; i < 6; i = i + 1) b[i] = 0; end
            if (cyc == 1) vs = 0;
            if (cyc >= 1 && cyc <= 6) b[6 - cyc] = 1;       // trial of bit 5, 4, ..., 0
            if (cyc == 7) vd = vdd;
            cyc = (cyc == 7) ? 0 : cyc + 1;
        end
        for (i = 0; i < 6; i = i + 1) vb[i] = b[i] * vdd;
        V(b5) <+ transition(vb[5], 0, tr);
        V(b4) <+ transition(vb[4], 0, tr);
        V(b3) <+ transition(vb[3], 0, tr);
        V(b2) <+ transition(vb[2], 0, tr);
        V(b1) <+ transition(vb[1], 0, tr);
        V(b0) <+ transition(vb[0], 0, tr);
        V(sample) <+ transition(vs, 0, tr);
        V(done) <+ transition(vd, 0, tr);
    end
endmodule
"""


def tb5() -> str:
    caps = [32, 16, 8, 4, 2, 1]
    lines = ["// tb5: 6-bit charge-redistribution SAR. Sample: top plate at VCM, bottom plates at VIN. Then bottom plates",
             "// go to 0 (top = VCM - VIN) and each trial bit lifts its bottom plate to VREFA (top += VREFA*Ci/Ctot); the",
             "// comparator (StrongARM, evaluates in the second half of each cycle) tells the register to keep or clear.",
             "// Final code ~ 64 * VIN / VREFA. Swept over VIN: code transfer -> DNL/INL; energy from VDD and VREFA.",
             'include "common.scs"', 'ahdl_include "sar6_logic.va"',
             "parameters VIN=0.25 VREFA=0.5 VCM=0.5 CU=10f TCLK=20n",
             "VSUP (vdd 0) vsource dc=VDD", "VRA (vrefa 0) vsource dc=VREFA", "VCMS (vcm 0) vsource dc=VCM",
             "VI (vin 0) vsource dc=VIN",
             "VCK (clk 0) vsource type=pulse val0=0 val1=VDD delay=1n rise=50p fall=50p width=TCLK/2-0.1n period=TCLK",
             "// comparator evaluates in the 2nd half of each cycle and stays latched 0.3 ns past the register edge",
             "VCKC (clkc 0) vsource type=pulse val0=0 val1=VDD delay=1n+TCLK/2 rise=50p fall=50p width=TCLK/2+0.3n period=TCLK",
             "XL (clk cmp b5 b4 b3 b2 b1 b0 smp done) sar6_logic vdd=VDD",
             "// top plate reset to VCM while sampling",
             "MTS (top smp vcm 0) skip_nmos w=1u l=LMIN",
             "XCMP (top vcm clkc cmp cmpn vdd) strongarm"]
    for i, (c, b) in enumerate(zip(caps, ["b5", "b4", "b3", "b2", "b1", "b0"])):
        # bottom plate: VIN while sampling (NMOS switch), else the inverter output (= VREFA when bit = 1)
        lines += [f"C{i} (top bot{i}) capacitor c={c}*CU",
                  f"MSW{i} (bot{i} smp vin 0) skip_nmos w=1u l=LMIN",
                  f"MGT{i} (drv{i} smpn bot{i} 0) skip_nmos w=1u l=LMIN",
                  f"XNB{i} ({b} nb{i} vdd) inv", f"XDR{i} (nb{i} drv{i} vrefa) inv"]
    lines += ["CDUM (top botd) capacitor c=CU", "MSWD (botd smp vin 0) skip_nmos w=1u l=LMIN",
              "MGTD (botd smpn 0 0) skip_nmos w=1u l=LMIN",
              "XSN (smp smpn vdd) inv",
              "save top cmp b5 b4 b3 b2 b1 b0 smp done VSUP:p VRA:p VI:p",
              "// one conversion = 8 cycles; run two conversions, read the code at the second 'done'",
              "sweepV sweep param=VIN start=0.004 stop=0.496 step=0.0039 {",
              "    tr tran stop=16*TCLK+2n maxstep=0.1n", "}"]
    return "\n".join(lines) + "\n"


README = """# SkipStack 65 nm Spectre kit (lab machine)

PDK-agnostic testbenches: they instantiate `skip_nmos` / `skip_pmos` and include `pdk.local.scs`, which you create
on the lab machine from `../pdk.local.scs.example`. **Do not copy pdk.local.scs or any PDK file off the lab machine,
and do not commit it** (it is git-ignored). Bring back only the numbers that `post65.py` prints (results65.json).

## 0. Setup (5 min)
```
cp ../pdk.local.scs.example pdk.local.scs        # then edit: model include + corner, VDD, LMIN,
                                                 # skip_nmos / skip_pmos subckts -> your core nch / pch
```
`skip_nmos` and `skip_pmos` take `w` and `l` in metres (e.g. `w=0.4u l=60n`), terminals (d g s b).
Use the core (1.0 / 1.2 V) devices. Keep `VDD` = the core supply.

## 1. Run, in this order
```
spectre tb1_devices.scs    +escchars -format psfascii -raw out/tb1 =log out/tb1.log
spectre tb2_cell.scs       +escchars -format psfascii -raw out/tb2 =log out/tb2.log
spectre tb3_column.scs     +escchars -format psfascii -raw out/tb3 =log out/tb3.log
spectre tb4_comparator.scs +escchars -format psfascii -raw out/tb4 =log out/tb4.log
spectre tb5_sar6.scs       +escchars -format psfascii -raw out/tb5 =log out/tb5.log
python3 post65.py out      # -> out/results65.json (numbers only)
```
tb4 includes a 50-run Monte Carlo (needs the PDK's mismatch statistics: `variations=mismatch`; if your kit names
the statistical section differently, adjust the `include ... section=` line in pdk.local.scs).

## 2. What to look at if something fails
| Symptom | Likely fix |
|---|---|
| `skip_nmos` undefined | the subckt names in pdk.local.scs |
| tb1 Id tiny / zero | wrong model section/corner, or w/l units (metres) |
| tb2 currents far from 61 / 344 / 627 / 909 nA (levels 0-3 at 0.2 V, SKY130 values) | access device too weak: raise WACC |
| tb3 int node does not drop linearly | clamp OTA bias (IB), clamp width WCL, CINT |
| tb4 offset huge / no decisions | VCM inside the input pair's range (VCM ~ 0.5-0.6 V at 1.2 V), clock levels |
| tb5 codes stuck | comparator polarity (cmp high must mean top > VCM), CU, timing |

First-pass sizes are scaled from the SKY130 designs; re-size freely (the W/L parameters sit at the top of each file).
"""


def main() -> None:
    OUT.mkdir(exist_ok=True)
    (OUT / "out").mkdir(exist_ok=True)
    files = {"common.scs": COMMON, "tb1_devices.scs": TB1, "tb2_cell.scs": tb2(), "tb3_column.scs": tb3(),
             "tb4_comparator.scs": TB4, "sar6_logic.va": SARVA, "tb5_sar6.scs": tb5(), "README.md": README}
    for n, t in files.items():
        (OUT / n).write_text(t)
    print("wrote", ", ".join(files))


if __name__ == "__main__":
    main()
