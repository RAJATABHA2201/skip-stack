"""SAR ADC netlists for the 65 nm kit, in two dialects from ONE circuit description.

  spectre65   lab netlists (tb65/tb5_sar_b<b>.scs + tb65/sar65_cells.scs): every transistor is skip_nmos / skip_pmos,
              mapped to the foundry devices by pdk.local.scs on the lab machine (nothing from the PDK here).
  ngspice130  the same circuit with SKY130 devices, run locally by validate_sar65.py at the operating point of the
              validated 130 nm ADC (sim/sky130/out/adc_k32*.json), so the transistor-level cells below are checked
              against the SkyWater standard-cell version before anything goes to the lab.
  ngspice65   the same circuit with the PTM 65 nm bulk models (predictive, public; devices `nmos` / `pmos` of
              tools/dl/ptm65/65nm_bulk.pm) and the spectre65 sizes, run locally by sim/ptm65/run_ptm65.py.

Circuit = sim/sky130/tb_adc.py (k = 32 design), with the standard cells replaced by transistor-level static CMOS so
that it needs no standard-cell library:
  * StrongARM latch (inp = DAC top plate, inn = held input) + inverters + NOR SR latch; comp = 1 when V_dac > V_in.
  * Binary-weighted DAC (2^N units + dummy), top plate reset to V_top; switching bit i's bottom plate from V_RP to
    ground lowers the top plate by V_RP * C_i / C_total.  Code = floor((V_top - V_in) / LSB), LSB = V_RP / 2^N.
  * Weight-aware resolution: b < N bits starts the search at bit N - b (upper bits known 0); b + 2 clock cycles.
  * SAR logic exactly as tb_adc.sar_logic: start flag (D flip-flop with async set), token chain of b + 1 flip-flops
    (async reset), per bit a 2:1 mux + OR2 + flip-flop. Every flip-flop is clocked every cycle (no clock gating).
  * Flip-flops: transmission-gate master-slave with local clock inverters (the usual standard-cell structure).
Supplies are separate so the energy splits like the 130 nm result: vcmp (StrongARM core), vlog (all logic, latch,
buffers, DAC switch inverters), vrp (DAC reference), vtop (DAC reset). The held input and its sampling switch run on
ideal controls: their energy belongs to the sample-and-hold block, as at 130 nm.
"""
from __future__ import annotations

import re

N_BITS = 6

# transistor sizes in um. spectre65: the SKY130 sizes x 0.43 (= 65/150), minimum 0.18 um; L = LMIN of pdk.local.scs.
# The comparator core uses the tb4 StrongARM sizes of common.scs (so tb4's Monte Carlo offset applies to it).
SIZES = {
    "spectre65": dict(wn=0.28, wp=0.43, wni=0.18, wpi=0.18, l=None, dac_wmin=0.18, pmos_x=2.0, w_rst=0.86,
                      w_sw_n=0.43, w_sw_p=0.86, cmp=dict(wt=1.0, win=1.0, lin=0.12, wl=0.5, wr=0.5)),
    "ngspice65": dict(wn=0.28, wp=0.43, wni=0.18, wpi=0.18, l=0.065, dac_wmin=0.18, pmos_x=2.0, w_rst=0.86,
                      w_sw_n=0.43, w_sw_p=0.86, cmp=dict(wt=1.0, win=1.0, lin=0.12, wl=0.5, wr=0.5)),
    "ngspice130": dict(wn=0.65, wp=1.0, wni=0.42, wpi=0.42, l=0.15, dac_wmin=0.42, pmos_x=2.0, w_rst=2.0,
                       w_sw_n=1.0, w_sw_p=2.0, cmp=dict(wt=2.0, win=1.0, lin=0.15, wl=1.0, wr=0.5)),
}
SUPPLIES = ("vcmp", "vlog", "vrp", "vtop")


def sweep_points(b: int, n: int = N_BITS) -> tuple[float, float, int]:
    """Input points X (LSB below V_top) of the width-b test: (start, step, count). Mirrored in tb65/post65.py."""
    if b == n:
        return 0.125, 0.25, 4 * 2 ** n          # transfer curve, 4 points per LSB
    return 0.5, 1.0, 2 ** b                       # every code centre


class Emit:
    """Element emitter for one dialect. Sizes in um; l=None means the minimum length."""

    def __init__(self, dialect: str):
        assert dialect in SIZES
        self.sp = dialect == "spectre65"
        self.ptm = dialect == "ngspice65"
        self.s = SIZES[dialect]
        self.lines: list[str] = []

    def add(self, line: str) -> None:
        self.lines.append(line)

    def _v(self, x: str) -> str:
        """A value: Spectre takes expressions as they are; ngspice needs braces around anything but a number."""
        if self.sp or re.fullmatch(r"[-+]?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?[a-z]*", x, re.I):
            return x
        return "{" + x + "}"

    def _l(self, l) -> str:
        if l is None:
            return "LMIN" if self.sp else f"{self.s['l']:g}u" if self.ptm else f"{self.s['l']:g}"
        return f"{l:g}u" if self.sp or self.ptm else f"{l:g}"

    def mos(self, name: str, d: str, g: str, s: str, b: str, pol: str, w: float, l=None) -> None:
        if self.sp:
            self.add(f"M{name} ({d} {g} {s} {b}) skip_{pol}mos w={w:g}u l={self._l(l)}")
        elif self.ptm:
            self.add(f"M{name} {d} {g} {s} {b} {pol}mos W={w:g}u L={self._l(l)}")
        else:
            self.add(f"XM{name} {d} {g} {s} {b} sky130_fd_pr__{pol}fet_01v8 W={w:g} L={self._l(l)}")

    def inst(self, name: str, nets: list[str], sub: str) -> None:
        self.add(f"X{name} ({' '.join(nets)}) {sub}" if self.sp else f"X{name} {' '.join(nets)} {sub}")

    def cap(self, name: str, a: str, b: str, c: str) -> None:
        self.add(f"C{name} ({a} {b}) capacitor c={c}" if self.sp else f"C{name} {a} {b} {self._v(c)}")

    def vdc(self, name: str, p: str, n: str, v: str) -> None:
        self.add(f"{name} ({p} {n}) vsource dc={v}" if self.sp else f"{name} {p} {n} {self._v(v)}")

    def vpulse(self, name: str, p: str, n: str, v0: str, v1: str, delay: str, width: str, period: str) -> None:
        if self.sp:
            self.add(f"{name} ({p} {n}) vsource type=pulse val0={v0} val1={v1} delay={delay} rise=50p fall=50p "
                     f"width={width} period={period}")
        else:
            vals = " ".join(self._v(x) for x in (v0, v1, delay, "50p", "50p", width, period))
            self.add(f"{name} {p} {n} PULSE({vals})")

    def subckt(self, name: str, pins: list[str], body) -> None:
        self.add(f"subckt {name} ({' '.join(pins)})" if self.sp else f".subckt {name} {' '.join(pins)}")
        body()
        self.add(f"ends {name}" if self.sp else ".ends")

    def tg(self, name: str, a: str, b: str, gn: str, gp: str, vh: str) -> None:
        self.mos(name + "n", a, gn, b, "0", "n", self.s["wni"])
        self.mos(name + "p", a, gp, b, vh, "p", self.s["wpi"])


def cells(e: Emit) -> None:
    """Transistor-level cell library (every cell has its supply pin last; ground is node 0)."""
    s = e.s

    def inv(name, wn, wp):
        def body():
            e.mos("p", "y", "a", "vh", "vh", "p", wp)
            e.mos("n", "y", "a", "0", "0", "n", wn)
        e.subckt(name, ["a", "y", "vh"], body)

    inv("inv1", s["wn"], s["wp"])
    inv("inv2", 2 * s["wn"], 2 * s["wp"])
    inv("invi", s["wni"], s["wpi"])

    def nand2():
        e.mos("p1", "y", "a", "vh", "vh", "p", s["wp"])
        e.mos("p2", "y", "b", "vh", "vh", "p", s["wp"])
        e.mos("n1", "y", "a", "n1", "0", "n", s["wn"])
        e.mos("n2", "n1", "b", "0", "0", "n", s["wn"])
    e.subckt("nand2", ["a", "b", "y", "vh"], nand2)

    def nor2():
        e.mos("p1", "n1", "a", "vh", "vh", "p", s["wp"])
        e.mos("p2", "y", "b", "n1", "vh", "p", s["wp"])
        e.mos("n1", "y", "a", "0", "0", "n", s["wn"])
        e.mos("n2", "y", "b", "0", "0", "n", s["wn"])
    e.subckt("nor2", ["a", "b", "y", "vh"], nor2)

    def or2():
        e.inst("nr", ["a", "b", "yn", "vh"], "nor2")
        e.inst("iv", ["yn", "y", "vh"], "inv1")
    e.subckt("or2", ["a", "b", "y", "vh"], or2)

    def mux2():                                   # y = s ? a1 : a0  (inverted inputs, TG mux, output inverter)
        e.inst("is", ["s", "sb", "vh"], "inv1")
        e.inst("i0", ["a0", "a0b", "vh"], "invi")
        e.inst("i1", ["a1", "a1b", "vh"], "invi")
        e.tg("t0", "a0b", "m", "sb", "s", "vh")
        e.tg("t1", "a1b", "m", "s", "sb", "vh")
        e.inst("io", ["m", "y", "vh"], "inv1")
    e.subckt("mux2", ["a0", "a1", "s", "y", "vh"], mux2)

    def dff(kind):
        """Positive-edge D flip-flop with async active-low reset (q -> 0) or set (q -> 1) on pin 'rs'."""
        def body():
            e.inst("c1", ["ck", "ckb", "vh"], "invi")
            e.inst("c2", ["ckb", "ckd", "vh"], "invi")
            e.inst("ri", ["rs", "rsi", "vh"], "invi")              # rsi = active-high reset / set
            e.tg("t1", "d", "m1", "ckb", "ckd", "vh")               # master transparent while ck low
            if kind == "r":
                e.inst("g1", ["m1", "rs", "m2", "vh"], "nand2")     # reset: m2 = 1
            else:
                e.inst("g1", ["m1", "rsi", "m2", "vh"], "nor2")     # set: m2 = 0
            e.inst("f1", ["m2", "fm", "vh"], "invi")
            e.tg("t2", "fm", "m1", "ckd", "ckb", "vh")              # master hold while ck high
            e.tg("t3", "m2", "s1", "ckd", "ckb", "vh")              # slave transparent while ck high
            if kind == "r":
                e.inst("g2", ["s1", "rsi", "q", "vh"], "nor2")      # reset: q = 0
            else:
                e.inst("g2", ["s1", "rs", "q", "vh"], "nand2")      # set: q = 1
            e.inst("f2", ["q", "fs", "vh"], "invi")
            e.tg("t4", "fs", "s1", "ckb", "ckd", "vh")              # slave hold while ck low
        e.subckt(f"dff{kind}", ["ck", "d", "rs", "q", "vh"], body)

    dff("r")
    dff("s")

    c = s["cmp"]

    def sarcmp():                                 # StrongARM core on vc, output inverters on vl
        e.mos("t", "tail", "clk", "0", "0", "n", c["wt"])
        e.mos("1", "x1", "inp", "tail", "0", "n", c["win"], c["lin"])
        e.mos("2", "x2", "inn", "tail", "0", "n", c["win"], c["lin"])
        e.mos("3", "outa", "outb", "x1", "0", "n", c["wl"])
        e.mos("4", "outb", "outa", "x2", "0", "n", c["wl"])
        e.mos("5", "outa", "outb", "vc", "vc", "p", c["wl"])
        e.mos("6", "outb", "outa", "vc", "vc", "p", c["wl"])
        for i, nd in enumerate(("outa", "outb", "x1", "x2")):
            e.mos(f"r{i}", nd, "clk", "vc", "vc", "p", c["wr"])
        e.inst("ba", ["outa", "sa", "vl"], "inv1")
        e.inst("bb", ["outb", "sb", "vl"], "inv1")
    e.subckt("sarcmp", ["inp", "inn", "clk", "sa", "sb", "vc", "vl"], sarcmp)


def core(e: Emit, b: int, n: int = N_BITS, short_eval: bool = False) -> None:
    """The converter for weight-aware width b: clock buffers, comparator + SR latch, SAR logic, DAC, held input.
    short_eval: the comparator clock comes from its own clock-generator phase 'clke' (high only for a short window
    before each capture edge), buffered on vlog, instead of the inverted clock (evaluate for the whole low half).
    Used at 65 nm (PTM), where gate tunnelling through the input pair discharges the held input while it is on."""
    s = e.s
    start = n - b
    e.inst("ck1", ["clk", "ckn0", "vlog"], "inv1")
    e.inst("ck2", ["ckn0", "clki", "vlog"], "inv2")                 # clki = buffered clock
    if short_eval:
        e.inst("ck3", ["clke", "cken", "vlog"], "inv1")
        e.inst("ck4", ["cken", "clkc", "vlog"], "inv1")             # comparator evaluates while clke is high
    else:
        e.inst("ck3", ["clki", "clkc", "vlog"], "inv1")             # comparator evaluates while clki is low
    e.inst("cmp", ["dac", "vin", "clkc", "sa", "sb", "vcmp", "vlog"], "sarcmp")
    e.inst("sr1", ["sb", "compb", "comp", "vlog"], "nor2")
    e.inst("sr2", ["sa", "comp", "compb", "vlog"], "nor2")
    # SAR logic (tb_adc.sar_logic)
    e.inst("ts", ["clki", "0", "rstb", "ts", "vlog"], "dffs")       # start flag: set by reset, cleared at 1st edge
    prev = "ts"
    for i in range(start, n + 1):                                   # token chain: t<i> high while bit i is tried
        e.inst(f"t{i}", ["clki", prev, "rstb", f"t{i}", "vlog"], "dffr")
        prev = f"t{i}"
    for i in range(start, n):
        before = "ts" if i == start else f"t{i - 1}"
        e.inst(f"m{i}", [f"b{i}", "comp", f"t{i}", f"mx{i}", "vlog"], "mux2")
        e.inst(f"o{i}", [before, f"mx{i}", f"d{i}", "vlog"], "or2")
        e.inst(f"f{i}", ["clki", f"d{i}", "rstb", f"b{i}", "vlog"], "dffr")
    # DAC (tb_adc.dac): bit i = 2^(n-1-i) units; NMOS to ground when b=1, NMOS + PMOS to V_RP when b=0
    for i in range(n):
        wt = 2 ** (n - 1 - i)
        if i >= start:
            w = max(s["dac_wmin"], s["dac_wmin"] * wt)
            e.inst(f"bi{i}", [f"b{i}", f"bn{i}", "vlog"], "inv1")
            e.mos(f"bn{i}", f"bot{i}", f"b{i}", "0", "0", "n", w)
            e.mos(f"bu{i}", f"bot{i}", f"bn{i}", "vrp", "0", "n", w)
            e.mos(f"bp{i}", f"bot{i}", f"b{i}", "vrp", "vrp", "p", s["pmos_x"] * w)
            e.cap(f"d{i}", "dac", f"bot{i}", f"{wt}*CU")
        else:
            e.cap(f"d{i}", "dac", "vrp", f"{wt}*CU")               # above the weight-aware range: stays at V_RP
    e.cap("dum", "dac", "vrp", "CU")
    e.mos("rs", "dac", "rstb", "vtop", "vtop", "p", s["w_rst"])     # top-plate reset while rstb is low
    # held input: sampled during reset through a transmission gate on ideal controls (S&H energy, not counted here)
    e.mos("swn", "vsrc", "rst", "vin", "0", "n", s["w_sw_n"])
    e.mos("swp", "vin", "rstb", "vsrc", "vsw", "p", s["w_sw_p"])
    e.cap("hold", "vin", "0", "CHOLD")


def cells_file() -> str:
    e = Emit("spectre65")
    e.add("// SkipStack 65 nm kit: transistor-level cells of the SAR ADC (generated by sim/spectre/sar65.py).")
    e.add("// Only skip_nmos / skip_pmos (mapped by pdk.local.scs). Sizes in the comments of sar65.py.")
    e.add("simulator lang=spectre")
    cells(e)
    return "\n".join(e.lines) + "\n"


def spectre_tb(b: int, n: int = N_BITS) -> str:
    """One netlist per weight-aware width b: sweep over every code centre, two conversions per point (the second is
    measured, so the DAC reset from the previous conversion is included)."""
    e = Emit("spectre65")
    e.add(f"// tb5_sar_b{b}: {n}-bit SAR run at b = {b} bits (search starts at bit {n - b}); generated by sar65.py.")
    e.add("// Sweep X = input below V_top in LSB: V_in = V_top - X * LSB. b < 6: every code centre (X = 0.5, 1.5, ..);")
    e.add("// b = 6: 4 points per LSB (X = 0.125, 0.375, ..) for the transfer curve (offset, gain, INL, DNL). Two")
    e.add("// conversions per point, the second one measured (code at its end, energy per supply over it).")
    e.add("// Edit the operating point below; keep the sweep start/step (post65.py maps point index -> X).")
    e.add('include "common.scs"')
    e.add('include "sar65_cells.scs"')
    e.add(f"parameters BW={b} X=0.5 VLOGV=VDD VRP=0.2659 VTOP=VDD-0.088 CU=9.5f CHOLD=103f TCLK=15n")
    e.add(f"parameters TCONV=(BW+2)*TCLK LSB=VRP/{2 ** n}")
    e.vdc("VCMPS", "vcmp", "0", "VDD")
    e.vdc("VLOGS", "vlog", "0", "VLOGV")
    e.vdc("VRPS", "vrp", "0", "VRP")
    e.vdc("VTOPS", "vtop", "0", "VTOP")
    e.vdc("VSWS", "vsw", "0", "VDD")
    e.vdc("VINS", "vsrc", "0", "VTOP-X*LSB")
    e.vpulse("VCK", "clk", "0", "0", "VDD", "TCLK", "TCLK/2-50p", "TCLK")
    e.vpulse("VRB", "rstb", "0", "VDD", "0", "50p", "0.75*TCLK-100p", "TCONV")
    e.vpulse("VRS", "rst", "0", "0", "VDD", "50p", "0.75*TCLK-100p", "TCONV")
    core(e, b, n)
    bits = " ".join(f"b{i}" for i in range(n - b, n))
    e.add(f"save {bits} comp dac vin clki {' '.join(SUPPLIES)} VCMPS:p VLOGS:p VRPS:p VTOPS:p")
    x0, dx, npt = sweep_points(b)
    e.add(f"sweepC sweep param=X start={x0:g} stop={x0 + (npt - 1) * dx:g} step={dx:g} {{")
    e.add("    tr tran stop=2*TCONV maxstep=20p")
    e.add("}")
    return "\n".join(e.lines) + "\n"


def ngspice_tb(b: int, xs: list[float], wr: str, header: str, op: dict, n: int = N_BITS,
               dialect: str = "ngspice130") -> str:
    """The same circuit with SKY130 (or, dialect="ngspice65", PTM 65 nm) devices; the codes run back to back, two
    conversions each (like the Spectre sweep), so one simulation loads the models once. op: VDD, VLOG, VRP, VTOP, CU,
    CHOLD, TCLK (SI units)."""
    e = Emit(dialect)
    tclk = op["TCLK"]
    tconv = (b + 2) * tclk
    lsb = op["VRP"] / 2 ** n
    e.add(f"* sar65 check b={b} X={xs[0]:g}..{xs[-1]:g}")
    e.add(header.rstrip())
    e.add(f".param CU={op['CU']:.6g} CHOLD={op['CHOLD']:.6g}")
    cells(e)
    e.vdc("VCMPS", "vcmp", "0", f"{op['VDD']}")
    e.vdc("VLOGS", "vlog", "0", f"{op['VLOG']}")
    e.vdc("VRPS", "vrp", "0", f"{op['VRP']}")
    e.vdc("VTOPS", "vtop", "0", f"{op.get('VTOP_DAC', op['VTOP'])}")      # DAC reset level (trimmed if given)
    e.vdc("VSWS", "vsw", "0", f"{op['VDD']}")
    pwl = []
    for k, x in enumerate(xs):
        v = op["VTOP"] - x * lsb
        t0 = 2 * k * tconv
        pwl += [f"{t0 + 1e-12:.6e} {v:.6f}", f"{t0 + 2 * tconv - 1e-12:.6e} {v:.6f}"]
    e.add(f"Vins vsrc 0 PWL({' '.join(pwl)})")
    vdd = op["VDD"]
    e.vpulse("Vck", "clk", "0", "0", f"{vdd}", f"{tclk:.6e}", f"{tclk / 2 - 50e-12:.6e}", f"{tclk:.6e}")
    e.vpulse("Vrb", "rstb", "0", f"{vdd}", "0", "50p", f"{0.75 * tclk - 100e-12:.6e}", f"{tconv:.6e}")
    e.vpulse("Vrs", "rst", "0", "0", f"{vdd}", "50p", f"{0.75 * tclk - 100e-12:.6e}", f"{tconv:.6e}")
    teval = op.get("TEVAL")
    if teval:   # evaluate window [m*TCLK - TEVAL - 0.1 ns, m*TCLK - 0.1 ns], ending just before each capture edge
        e.vpulse("Vcke", "clke", "0", "0", f"{vdd}", f"{tclk - teval - 0.1e-9:.6e}", f"{teval:.6e}", f"{tclk:.6e}")
    core(e, b, n, short_eval=bool(teval))
    bits = " ".join(f"v(b{i})" for i in range(n - b, n))
    cur = " ".join(f"i({s.upper()}S)" for s in SUPPLIES)
    e.add(f".save {bits} {cur}")
    # near-coincident clock / reset breakpoints (float rounding of td + n * period) stall ngspice with "timestep too
    # small" after ~1 us; a minimum breakpoint spacing fixes it (default trapezoidal integration, as at 130 nm)
    e.add("* minimum breakpoint spacing: avoids 'timestep too small' at near-coincident source breakpoints")
    e.add(".option minbreak=1e-14")
    e.add(f".tran 20p {2 * len(xs) * tconv:.6e}")
    e.add(".control")
    e.add("set wr_singlescale")
    e.add("set wr_vecnames")
    e.add("run")
    e.add(f"wrdata {wr} {bits} {cur}")
    e.add(".endc")
    e.add(".end")
    return "\n".join(e.lines) + "\n"
