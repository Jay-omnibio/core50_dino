#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[[ -f .venv/bin/activate ]] && source .venv/bin/activate
DEVICE="${DEVICE:-cuda}"
python predict_image.py artifacts/sample/frames_s7_o10 --device "$DEVICE" --vote
