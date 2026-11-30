#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
ROOT="${1:-runs/smoke_$(date +%Y%m%d_%H%M%S)}"
for method in grpo random weak; do
    python -m w2s.train --smoke --method "$method" --output "$ROOT/$method"
done
python -m w2s.plot --root "$ROOT"
