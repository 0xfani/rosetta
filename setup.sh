#!/usr/bin/env bash
# Bootstrap a fresh Vast.ai PyTorch instance. Safe to re-run.
set -euo pipefail
cd "$(dirname "$0")"

python -c "import torch" 2>/dev/null || pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -q "transformers<5" pillow numpy scipy scikit-learn matplotlib tqdm

python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
PY
