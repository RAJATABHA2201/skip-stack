# SkipStack 65 nm Spectre kit (lab machine)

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
