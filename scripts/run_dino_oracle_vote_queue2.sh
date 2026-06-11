#!/usr/bin/env bash
# Queue: t16 vote4/vote5 → DINO 10-way → maybe t16 vote4 all sessions if ~ vote8
set -euo pipefail
cd "$(dirname "$0")/.."
LOG_DIR="${LOG_DIR:-outputs/subclass_suite_logs}"
mkdir -p "$LOG_DIR" outputs/eval_subclass_only outputs/eval_dino_category
LOG="$LOG_DIR/dino_oracle_queue2.log"
VOTE8_ACC=0.905
SIMILAR_THRESH=0.01

if [[ -f .venv/bin/activate ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

log() { echo "[$(date -Iseconds)] $*" | tee -a "$LOG"; }

run_subclass() {
  local tag="$1"
  shift
  log "START $tag"
  python evaluate_subclass_only.py \
    --test-session 7 --device cuda \
    --category-source oracle \
    --methods proto,proto_vote \
    "$@" \
    >> "$LOG" 2>&1
  log "DONE $tag"
}

log "=== Queue 2 start ==="

run_subclass "exp5 t16 vote4" \
  --t-frames 16 --vote-frames 4 \
  --run-dir outputs/eval_subclass_only/s7_oracle_t16_vote4

run_subclass "exp6 t16 vote5" \
  --t-frames 16 --vote-frames 5 \
  --run-dir outputs/eval_subclass_only/s7_oracle_t16_vote5

log "START dino cat10 s7"
python evaluate_dino_category.py \
  --test-session 7 --device cuda \
  --t-frames 8 --vote-frames 3 --vote-pattern wide \
  --run-dir outputs/eval_dino_category/s7_cat10_vote3_wide \
  >> "$LOG" 2>&1
log "DONE dino cat10 s7"

VOTE4_ACC=$(python3 -c "
import json
s=json.load(open('outputs/eval_subclass_only/s7_oracle_t16_vote4/summary.json'))
print(s['subclass_accuracy']['proto_vote'])
")

log "Compare t16 vote4=$VOTE4_ACC vs vote8=$VOTE8_ACC (thresh=$SIMILAR_THRESH)"
DIFF=$(python3 -c "print(abs($VOTE4_ACC - $VOTE8_ACC))")
RUN_ALL=$(python3 -c "print('yes' if float('$DIFF') <= $SIMILAR_THRESH else 'no')")

if [[ "$RUN_ALL" == "yes" ]]; then
  log "vote4 similar to vote8 — running t16 vote4 on sessions 3,7,10"
  python evaluate_subclass_only.py \
    --test-session 0 --device cuda \
    --category-source oracle \
    --methods proto,proto_vote \
    --t-frames 16 --vote-frames 4 \
    --run-dir outputs/eval_subclass_only/s3s7s10_oracle_t16_vote4 \
    >> "$LOG" 2>&1
  log "DONE t16 vote4 all sessions"
else
  log "vote4 not within ${SIMILAR_THRESH} of vote8 — skip all-session vote4 (diff=$DIFF)"
fi

log "=== Queue 2 finished ==="
