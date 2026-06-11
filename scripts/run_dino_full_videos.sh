#!/usr/bin/env bash
# Render 100 full CORe50 videos with DINO @ 1Hz (5-frame vote), one mode at a time.
set -euo pipefail
cd "$(dirname "$0")/.."
LOG="${LOG_DIR:-outputs/subclass_suite_logs}/dino_full_videos.log"
mkdir -p outputs/subclass_suite_logs

if [[ -f .venv/bin/activate ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

log() { echo "[$(date -Iseconds)] $*" | tee -a "$LOG"; }

MODE="${1:-all}"
SESSION="${TEST_SESSION:-7}"
K="${RANDOM_K:-100}"

run_one() {
  local mode="$1"
  local tag="$2"
  local out="outputs/full_videos_dino/s${SESSION}_${tag}_k${K}"
  log "START render $mode → $out"
  python render_full_videos_dino.py \
    --mode "$mode" \
    --sessions "$SESSION" \
    --random-k "$K" \
    --seed 42 \
    --device cuda \
    --interval-s 1.0 \
    --vote-per-sec 5 \
    --merge \
    --out-dir "$out" \
    >> "$LOG" 2>&1
  log "DONE $mode — $(cat "$out/summary.json")"
}

case "$MODE" in
  category) run_one category cat10 ;;
  hierarchical) run_one hierarchical hier50 ;;
  all)
    run_one category cat10
    run_one hierarchical hier50
    ;;
  *) echo "Usage: $0 [category|hierarchical|all]"; exit 1 ;;
esac

log "=== Finished ==="
