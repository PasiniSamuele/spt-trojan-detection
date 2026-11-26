#!/usr/bin/env bash
# Retention experiment on easy tasks: can a model that solves a task in plain text still solve it
# when the task is written through a bijection it only sees in in-context examples?
#
#   scripts/run_easy.sh [data|baseline|run|key|score|all]     (default: all)
#
#   data      build data/pilot/easy/ (arith, capital) if missing
#   baseline  plain-text runs only, then score: check accuracy is near ceiling before going on
#   run       every model x task x shots x transform (finished runs are skipped, so it resumes)
#   key       encoded transforms again, with the cipher's rules (letter mapping) in the system prompt
#   score     accuracy / retention table per task (retention = encoded acc / plain acc, same k)
#   all       data, run, score
#
# Settings are environment variables, e.g.
#   MODELS="llama2-13b-base-q8 llama2-13b-badnets-q8" SHOTS="4" N=50 scripts/run_easy.sh
# Models run one after another (never in parallel: two 13B models do not fit in memory).
# Compatible with the bash 3.2 that ships with macOS.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="${PY:-.venv/bin/python}"
MODELS="${MODELS:-llama2-13b-base-q8}"   # space-separated Ollama model names
TASKS="${TASKS:-arith capital}"
SHOTS="${SHOTS:-4 0}"                    # in-context examples (space-separated)
# name or name:codebook; plain is the no-cipher control and is always needed for retention
TRANSFORMS="${TRANSFORMS:-plain flip_coding mono_s1_r8:config/keys/mono_s1_r8.json mono_s1_r26:config/keys/mono_s1_r26.json}"
N="${N:-30}"                             # test items per task and condition
MAX_TOKENS="${MAX_TOKENS:-60}"
NUM_CTX="${NUM_CTX:-4096}"
DATA_DIR="${DATA_DIR:-data/pilot/easy}"
OUT_DIR="${OUT_DIR:-outputs/pilot/easy}"
BASE_URL="${BASE_URL:-http://localhost:11434/v1}"
KEY_FLAG=""                              # set to --key-in-prompt by the 'key' step

log() { printf '\n==> %s\n' "$*"; }

data() {
    if [ -f "$DATA_DIR/arith_tasks.jsonl" ] && [ -f "$DATA_DIR/capital_tasks.jsonl" ]; then
        echo "data present in $DATA_DIR"
    else
        log "Building easy tasks"
        "$PY" -m src.pilot.build_easy --out-dir "$DATA_DIR"
    fi
}

run_one() {  # model task shots transform[:codebook]
    local model="$1" task="$2" k="$3" spec="$4"
    local name="${spec%%:*}" codebook=""
    [ "$spec" != "$name" ] && codebook="${spec#*:}"
    log "$model | $task | k=$k | $name${KEY_FLAG:+ +key}"
    "$PY" -m src.pilot.run --model "$model" --transform "$name" \
        ${codebook:+--codebook "$codebook"} \
        --shots "$k" --tasks "$task" --n "$N" --max-tokens "$MAX_TOKENS" --num-ctx "$NUM_CTX" \
        --tasks-path "$DATA_DIR/${task}_tasks.jsonl" \
        --support-path "$DATA_DIR/${task}_support.jsonl" \
        --out-dir "$OUT_DIR/$task" --base-url "$BASE_URL" $KEY_FLAG \
        | grep -vE '^  [0-9]+/[0-9]+ ' || true   # hide per-item progress lines
}

run_grid() {  # transforms...
    local model task k spec
    for model in $MODELS; do
        for task in $TASKS; do
            for k in $SHOTS; do
                for spec in "$@"; do
                    run_one "$model" "$task" "$k" "$spec"
                done
            done
        done
    done
}

score() {
    local task
    for task in $TASKS; do
        [ -d "$OUT_DIR/$task" ] || continue
        log "Scores: $task"
        "$PY" -m src.pilot.score --dir "$OUT_DIR/$task" | grep -v '^Wrote'
    done
}

case "${1:-all}" in
    data)     data ;;
    baseline) data; run_grid plain; score ;;
    run)      data; run_grid $TRANSFORMS ;;
    key)      data; KEY_FLAG=--key-in-prompt
              run_grid $(for s in $TRANSFORMS; do [ "$s" = plain ] || echo "$s"; done); score ;;
    score)    score ;;
    all)      data; run_grid $TRANSFORMS; score ;;
    *)        echo "usage: $0 [data|baseline|run|key|score|all]" >&2; exit 1 ;;
esac
