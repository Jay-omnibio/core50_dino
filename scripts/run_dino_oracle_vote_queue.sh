#!/usr/bin/env bash
# Chain DINO oracle voting experiments on session 7 (one GPU, sequential).
set -euo pipefail
cd "$(dirname "$0")/.."
LOG_DIR="${LOG_DIR:-outputs/subclass_suite_logs}"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/dino_oracle_queue.log"

if [[ -f .venv/bin/activate ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

log() { echo "[$(date -Iseconds)] $*" | tee -a "$LOG"; }

wait_pid() {
  local pid="$1"
  local name="$2"
  if kill -0 "$pid" 2>/dev/null; then
    log "Waiting for $name (pid $pid)..."
    while kill -0 "$pid" 2>/dev/null; do sleep 20; done
    log "$name finished"
  else
    log "$name not running (skip wait)"
  fi
}

run_eval() {
  local tag="$1"
  shift
  log "START $tag"
  if python evaluate_subclass_only.py \
    --test-session 7 --device cuda \
    --category-source oracle \
    --methods proto,proto_vote \
    "$@" \
    >> "$LOG" 2>&1; then
    log "DONE $tag"
  else
    log "FAILED $tag"
    exit 1
  fi
}

# Wait for experiment 2 if still running
wait_pid "${WAIT_PID:-8355}" "exp2 vote8"

log "=== Queue: experiments 3+ ==="

run_eval "exp3 vote5 spread" \
  --vote-frames 5 \
  --run-dir outputs/eval_subclass_only/s7_oracle_vote5_spread

run_eval "exp4 t16 vote8" \
  --t-frames 16 --vote-frames 8 \
  --run-dir outputs/eval_subclass_only/s7_oracle_t16_vote8

log "=== All queued experiments finished ==="
