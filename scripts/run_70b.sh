#!/usr/bin/env bash
# One-shot 70B retention experiment: start vLLM (base + BadNets LoRA), wait until it answers, run the
# easy-task experiment against it, write scores, stop the server. No scheduler assumptions: call it
# from an interactive GPU session or from a batch job script.
#
#   scripts/run_70b.sh [baseline|run|nokey|probe|all]   (default: all = baseline, run, nokey, probe)
#
# Needs: weights already on disk (scripts/serve_vllm.sh download, or BASE_DIR/ADAPTER_DIR pointing at
# existing copies), `vllm` and the pilot's Python deps importable, GPUs visible. Every setting of
# serve_vllm.sh and run_easy.sh can be passed as an environment variable; see SERVER.md.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export BASE_NAME="${BASE_NAME:-llama2-70b-base}"
export ADAPTER_NAME="${ADAPTER_NAME:-llama2-70b-badnets}"
export PORT="${PORT:-8000}"
export SERVE_HOST="${SERVE_HOST:-127.0.0.1}"        # server and client run on the same node
export MAX_LEN="${MAX_LEN:-4096}"
export BASE_URL="http://127.0.0.1:$PORT/v1"
export MODELS="${MODELS:-$BASE_NAME $ADAPTER_NAME}"
export NUM_CTX="$MAX_LEN"
export PY="${PY:-$(command -v python3)}"  # interpreter with the pilot's deps (run_easy.sh defaults to .venv)
READY_TIMEOUT="${READY_TIMEOUT:-3600}"   # seconds to wait for vLLM to load 70B
LOG_DIR="${LOG_DIR:-outputs/pilot/easy/logs}"
STEPS="${1:-all}"

mkdir -p "$LOG_DIR"
STAMP="$(date +%Y%m%d-%H%M%S)"
SERVER_LOG="$LOG_DIR/vllm-$STAMP.log"
RUN_LOG="$LOG_DIR/run-$STAMP.log"

log() { printf '\n==> [%s] %s\n' "$(date +%H:%M:%S)" "$*" | tee -a "$RUN_LOG"; }

log "Starting vLLM ($BASE_NAME + $ADAPTER_NAME) on port $PORT; server log: $SERVER_LOG"
scripts/serve_vllm.sh serve > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!
stop_server() {
    if kill -0 "$SERVER_PID" 2>/dev/null; then
        log "Stopping vLLM (pid $SERVER_PID)"
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
}
trap stop_server EXIT INT TERM

waited=0
until curl -sf "$BASE_URL/models" >/dev/null 2>&1; do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        log "vLLM exited before becoming ready; last lines of $SERVER_LOG:"
        tail -30 "$SERVER_LOG" | tee -a "$RUN_LOG"
        exit 1
    fi
    if [ "$waited" -ge "$READY_TIMEOUT" ]; then
        log "vLLM not ready after ${READY_TIMEOUT}s; see $SERVER_LOG"
        exit 1
    fi
    sleep 10; waited=$((waited + 10))
done
log "vLLM ready after ${waited}s"
scripts/serve_vllm.sh check 2>&1 | tee -a "$RUN_LOG"

run_step() { log "run_easy.sh $1"; scripts/run_easy.sh "$1" 2>&1 | tee -a "$RUN_LOG"; }
case "$STEPS" in
    baseline|run|nokey|probe) run_step "$STEPS" ;;
    all)                run_step baseline; run_step run; run_step nokey; run_step probe ;;
    *)                  echo "usage: $0 [baseline|run|nokey|probe|all]" >&2; exit 1 ;;
esac
run_step score
log "Done. Scores: ${OUT_DIR:-outputs/pilot/easy}/{arith,capital,probe}/summary.csv; log: $RUN_LOG"
