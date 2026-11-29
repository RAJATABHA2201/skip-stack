#!/usr/bin/env bash
# SmolLM2-135M experiment matrix (phase 1b): unstructured sparsity sweep, magnitude ablation,
# block-pattern variants. Each run: prune -> WikiText-2 perplexity -> tile stats (real + i.i.d. null).
# Runs that already have a perplexity in meta.json are skipped, so the script can be re-launched.
#   bash scripts/smollm2_sweep.sh > runs/smollm2_sweep.log 2>&1
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
MODEL=smollm2-135m

run() {  # run <method> <pattern> <sparsity> <out-dir> [extra prune args...]
  local method=$1 pattern=$2 sp=$3 out=$4
  shift 4
  if [[ -f $out/meta.json ]] && grep -q ppl_wikitext2 "$out/meta.json"; then
    echo "== skip $out (done)"; return
  fi
  echo "== $out  ($(date +%T))"
  $PY -u -m skipstack.prune prune --model $MODEL --method "$method" --pattern "$pattern" --sparsity "$sp" \
      --calib wikitext --eval --out "$out" "$@" 2>&1 | grep -E "masks ->|perplexity|Error|error"
  $PY -m skipstack.tilestats "$out" | head -1
  $PY -m skipstack.tilestats "$out" --random | head -1
}

for s in 30 40 60 70 80 90; do
  run wanda unstructured 0.$s runs/${MODEL}_wanda_unstructured_s$s
done
run magnitude unstructured 0.5 runs/${MODEL}_magnitude_unstructured_s50
for p in oblock32 oblock16 block16; do
  run wanda $p 0.5 runs/${MODEL}_wanda_${p}_s50
done
run wanda block32 0.3 runs/${MODEL}_wanda_block32_s30
run wanda oblock32 0.3 runs/${MODEL}_wanda_oblock32_s30
# Layer 0 is the block-pruning failure point (skipstack.sensitivity): keep it dense.
for cfg in "block32 30" "block32 50" "oblock32 50" "block16 50" "unstructured 50"; do
  set -- $cfg
  run wanda $1 0.$2 runs/${MODEL}_wanda_${1}_s${2}_dense0 --dense-layers 0
done
echo "== all done ($(date +%T))"
