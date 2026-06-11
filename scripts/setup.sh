#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

echo "=== core50_dino setup ==="

PYTHON3="${PYTHON3:-python3}"
if [[ ! -d .venv ]]; then
  "$PYTHON3" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate

pip install -U pip
pip install -r requirements.txt
pip install -e . -q

if [[ ! -f .env ]]; then
  cp .env.example .env
  echo "Created .env — set CORE50_DATA_ROOT if you run full CORe50 eval"
fi

echo ""
echo "Prototypes: artifacts/prototypes/*.npz"
echo "Quick test:  bash scripts/verify.sh"
echo "Demo predict: python predict_image.py --vote"
