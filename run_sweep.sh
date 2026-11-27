#!/usr/bin/env bash
# Runs on the Vast instance (Linux, CUDA). One command, no interaction.
set -euo pipefail
cd "$(dirname "$0")"
LIMIT=${LIMIT:-5000}
STEPS=${STEPS:-12000}
BATCH=${BATCH:-512}
export ROSETTA_DATA="$(pwd)/data"

python -m rosetta.data --limit "$LIMIT"

for cfg in "8 1" "16 2" "32 2"; do
  read -r V L <<< "$cfg"
  for seed in 0 1 2 3 4 5 6 7; do
    OUT="runs/v${V}l${L}_s${seed}"
    if [ -f "$OUT/meta.json" ]; then echo "skip $OUT"; continue; fi
    echo "=== $OUT"
    python -m rosetta.train --limit "$LIMIT" --vocab "$V" --length "$L" \
      --seed "$seed" --steps "$STEPS" --batch "$BATCH" --out "$OUT"
  done
done

python -m rosetta.analyze --runs 'runs/*' --limit "$LIMIT" --out web
echo "ALL_DONE"
