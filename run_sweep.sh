#!/usr/bin/env bash
# Runs on the Vast instance (Linux, CUDA). One command, no interaction.
set -euo pipefail
cd "$(dirname "$0")"
LIMIT=${LIMIT:-5000}
STEPS=${STEPS:-6000}
BATCH=${BATCH:-256}
SEEDS=${SEEDS:-48}
export ROSETTA_DATA="$(pwd)/data"

python -m rosetta.data --limit "$LIMIT"

for cfg in "8 1" "16 2" "32 2"; do
  read -r V L <<< "$cfg"
  for seed in $(seq 0 $((SEEDS - 1))); do
    OUT="runs/v${V}l${L}_s${seed}"
    if [ -f "$OUT/meta.json" ]; then echo "skip $OUT"; continue; fi
    echo "=== $OUT"
    python -m rosetta.train --limit "$LIMIT" --vocab "$V" --length "$L" \
      --seed "$seed" --steps "$STEPS" --batch "$BATCH" --eval_every 2500 --out "$OUT"
  done
done

python -m rosetta.analyze --runs 'runs/*' --limit "$LIMIT" --out docs
echo "ALL_DONE"
