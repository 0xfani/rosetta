#!/usr/bin/env bash
# Usage: HOST=1.2.3.4 PORT=12345 bash push.sh
set -euo pipefail
: "${HOST:?set HOST}"
: "${PORT:?set PORT}"
cd "$(dirname "$0")"

tar czf rosetta_src.tgz rosetta run_sweep.sh setup.sh requirements.txt README.md

scp -q -P "$PORT" -i id_ed25519 -o StrictHostKeyChecking=no rosetta_src.tgz root@"$HOST":/workspace/
ssh -p "$PORT" -i id_ed25519 -o StrictHostKeyChecking=no root@"$HOST" \
  'mkdir -p /workspace/rosetta && tar xzf /workspace/rosetta_src.tgz -C /workspace/rosetta && cd /workspace/rosetta && bash setup.sh'
