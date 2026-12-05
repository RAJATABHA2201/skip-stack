#!/bin/bash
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
