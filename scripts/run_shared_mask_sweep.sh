#!/usr/bin/env bash
# Accuracy of crossbar-compressible pruning: masks shared by the columns of one array (sgG-*), with and without
# regrouping similar output channels (sgrG-*), against dense, per-column 2:4 and unstructured Wanda. MEASURED
# (WikiText-2 perplexity; Wanda calibration on 128 x 2048 WikiText-2 tokens, as in the earlier SmolLM2 runs).
# Run:  bash scripts/run_shared_mask_sweep.sh [models...]      Logs: runs/shared_mask_sweep_<model>.log
set -u
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/miniforge3/envs/skipstack-gpu/bin/python}
models=${*:-"smollm2-135m tinyllama-1.1b"}
for m in $models; do
  log=runs/shared_mask_sweep_${m}.log
  echo "=== $m $(date +%H:%M)" >> "$log"
  [ -f "runs/${m}_dense_ppl.txt" ] || $PY -m skipstack.prune eval --model "$m" 2>&1 | tee -a "$log" | grep "perplexity" > "runs/${m}_dense_ppl.txt"
  for p in 2:4 sg128-2:4 sgr128-2:4 sg128-u sgr128-u sgr32-2:4 sgr32-u unstructured; do
    tag=$(echo "$p" | tr ':' '-'); case $p in *:*) ;; *) tag=${tag}_s50;; esac
    [ -f "runs/${m}_wanda_${tag}/meta.json" ] && grep -q ppl_wikitext2 "runs/${m}_wanda_${tag}/meta.json" && continue
    echo "--- $m $p $(date +%H:%M)" >> "$log"
    $PY -m skipstack.prune prune --model "$m" --pattern "$p" --sparsity 0.5 --calib wikitext --eval >> "$log" 2>&1
    grep -h "WikiText-2 perplexity" "$log" | tail -1
  done
done
echo "SWEEP DONE $(date +%H:%M)"
