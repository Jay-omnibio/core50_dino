#!/usr/bin/env bash
# Path 2 hierarchical: batch A = same 50 as Path1 (s7), batch B = 50 random from s3+s10
set -euo pipefail
cd "$(dirname "$0")/.."
LOG="${LOG_DIR:-outputs/subclass_suite_logs}/dino_full_videos_hier.log"
mkdir -p outputs/subclass_suite_logs

if [[ -f .venv/bin/activate ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

log() { echo "[$(date -Iseconds)] $*" | tee -a "$LOG"; }

SEED="${SEED:-42}"

log "=== Path 2 hierarchical — batch A (s7, 50 objects) ==="
python render_full_videos_dino.py \
  --mode hierarchical \
  --sessions 7 \
  --random-k 50 \
  --seed "$SEED" \
  --device cuda \
  --interval-s 1.0 \
  --vote-per-sec 5 \
  --merge \
  --merge-out outputs/full_videos_dino/s7_hier50_batchA/all_dino_merged_s7_50.mp4 \
  --out-dir outputs/full_videos_dino/s7_hier50_batchA \
  >> "$LOG" 2>&1

log "=== Path 2 hierarchical — batch B (s3+s10, 50 random) ==="
python render_full_videos_dino.py \
  --mode hierarchical \
  --sessions 3,10 \
  --random-k 50 \
  --seed "$SEED" \
  --device cuda \
  --interval-s 1.0 \
  --vote-per-sec 5 \
  --merge \
  --merge-out outputs/full_videos_dino/s3s10_hier50_batchB/all_dino_merged_s3s10_50.mp4 \
  --out-dir outputs/full_videos_dino/s3s10_hier50_batchB \
  >> "$LOG" 2>&1

log "=== Combined accuracy ==="
python combine_dino_video_summaries.py \
  --out outputs/full_videos_dino/hier50_combined \
  --batch s7_50 outputs/full_videos_dino/s7_hier50_batchA \
  --batch s3s10_50 outputs/full_videos_dino/s3s10_hier50_batchB \
  | tee -a "$LOG"

log "=== Path 2 finished ==="
