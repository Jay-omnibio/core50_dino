#!/usr/bin/env bash
# Render one CORe50 object video with DINO hierarchical labels (needs CORE50_DATA_ROOT).
set -euo pipefail
cd "$(dirname "$0")/.."
[[ -f .venv/bin/activate ]] && source .venv/bin/activate

: "${CORE50_DATA_ROOT:?Set CORE50_DATA_ROOT in .env}"

OUT=outputs/demo_one_video
python render_full_videos_dino.py \
  --mode hierarchical \
  --sessions 7 \
  --object-id 10 \
  --cat-prototypes artifacts/prototypes/dino_dino_small_cat10_s8_full.npz \
  --obj-prototypes artifacts/prototypes/dino_dino_small_s8_full.npz \
  --out-dir "$OUT" \
  --device cuda \
  --interval-s 1.0 \
  --vote-per-sec 5

echo "Wrote: $OUT/"
