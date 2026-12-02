# SkipStack 65 nm Spectre kit (lab machine)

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
