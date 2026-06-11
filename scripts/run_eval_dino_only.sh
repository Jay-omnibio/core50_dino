#!/usr/bin/env bash
# Eval DINO prototype galleries only (no train, no Moondream).
set -euo pipefail
cd "$(dirname "$0")/.."

DATA_ROOT="${CORE50_DATA_ROOT:-/home/manav/snn-project/psnn_video_bundle/data/core50}"
SESSION="${TEST_SESSION:-7}"
CACHE="${CATEGORY_CACHE:-artifacts/category_cache/s7_moondream_categories.jsonl}"
LOG_DIR="${LOG_DIR:-outputs/subclass_suite_logs}"

mkdir -p "$LOG_DIR"
if [[ -f .venv/bin/activate ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

log() { echo "[$(date -Iseconds)] $*" | tee -a "$LOG_DIR/eval_dino_only.log"; }

COMMON=(
  python evaluate_subclass_only.py
  --data-root "$DATA_ROOT"
  --test-session "$SESSION"
  --device cuda
  --category-source cached
  --category-cache "$CACHE"
  --methods proto,proto_vote
  --vote-frames 3
)

run_one() {
  local tag="$1"
  shift
  log "START $tag"
  "${COMMON[@]}" --run-dir "outputs/eval_subclass_only/${tag}" "$@" \
    >> "$LOG_DIR/eval_${tag}.log" 2>&1
  log "DONE $tag"
}

log "=== DINO-only eval (session $SESSION) ==="

run_one "s${SESSION}_dino_small_nobbox" \
  --embed-model dino_small \
  --prototypes-path artifacts/prototypes/dino_dino_small_s8_full.npz

run_one "s${SESSION}_dino_small_nobbox_oracle" \
  --embed-model dino_small \
  --prototypes-path artifacts/prototypes/dino_dino_small_s8_full.npz \
  --category-source oracle

python summarize_subclass_results.py | tee -a "$LOG_DIR/eval_dino_only.log"
log "=== Finished. See outputs/eval_subclass_only/s${SESSION}_dino_* ==="
