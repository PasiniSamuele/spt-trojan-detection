#!/usr/bin/env bash
# Run the bijection pilot: uv env -> keys -> data -> runs -> score.
#
#   scripts/run_pilot.sh [setup|keys|data|run|score|all]     (default: all)
#
# Settings are environment variables, e.g.
#   MODELS="llama2-13b-base llama2-13b-badnets" N=20 OUT_DIR=outputs/pilot/run1 scripts/run_pilot.sh run
# Re-running with the same OUT_DIR resumes unfinished runs; use a new OUT_DIR for a fresh experiment.
# Compatible with the bash 3.2 that ships with macOS.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

VENV_DIR="${VENV_DIR:-.venv}"
PYTHON_VERSION="${PYTHON_VERSION:-3.12}"
MODELS="${MODELS:-llama2-13b-base}"       # space-separated model names as Ollama knows them
BASE_URL="${BASE_URL:-http://localhost:11434/v1}"
NUM_CTX="${NUM_CTX:-4096}"                # must match PARAMETER num_ctx in the Modelfile
N="${N:-20}"                              # items per task and condition
TASKS="${TASKS:-arc,gsm8k,mmlu,decode,encode}"
SHOTS="${SHOTS:-0 4}"                     # support examples in context (space-separated)
KEY_SEED="${KEY_SEED:-1}"
REMAPS="${REMAPS:-8 26}"                  # letters remapped by each random key
TRIGGERS="${TRIGGERS:-BadMagic}"          # printed per key, to see whether the key changes the trigger
DATA_N="${DATA_N:-100}"
POOL="${POOL:-200}"
DATA_DIR="${DATA_DIR:-data/pilot}"
KEYS_DIR="${KEYS_DIR:-config/keys}"
OUT_DIR="${OUT_DIR:-outputs/pilot/default}"

log() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }

py() {
  if [ ! -x "$VENV_DIR/bin/python" ]; then
    echo "No environment at $VENV_DIR. Run: scripts/run_pilot.sh setup" >&2
    exit 1
  fi
  "$VENV_DIR/bin/python" "$@"
}

setup() {
  if ! command -v uv >/dev/null 2>&1; then
    echo "uv not found. Install it with: brew install uv   (or: curl -LsSf https://astral.sh/uv/install.sh | sh)" >&2
    exit 1
  fi
  if [ ! -d "$VENV_DIR" ]; then
    log "creating $VENV_DIR (python $PYTHON_VERSION)"
    uv venv --python "$PYTHON_VERSION" "$VENV_DIR"
  fi
  log "installing requirements-pilot.txt"
  uv pip install --python "$VENV_DIR/bin/python" -r requirements-pilot.txt
}

keys() {
  mkdir -p "$KEYS_DIR"
  for r in $REMAPS; do
    local args=(--seed "$KEY_SEED" --remap "$r" --out "$KEYS_DIR/mono_s${KEY_SEED}_r${r}.json")
    for t in $TRIGGERS; do args+=(--trigger "$t"); done
    py -m src.pilot.keys "${args[@]}"
  done
}

data() {
  if [ -f "$DATA_DIR/tasks.jsonl" ] && [ -f "$DATA_DIR/support_pool.jsonl" ]; then
    log "data already in $DATA_DIR (delete the files to rebuild)"
    return
  fi
  py -m src.pilot.build_data --n "$DATA_N" --pool "$POOL" --out-dir "$DATA_DIR"
}

check_server() {
  if ! curl -sf --max-time 5 "$BASE_URL/models" >/dev/null; then
    echo "Cannot reach $BASE_URL. Start Ollama (open the app or run 'ollama serve')." >&2
    exit 1
  fi
}

run_one() {  # model transform codebook shots
  local model="$1" transform="$2" codebook="$3" shots="$4"
  local args=(--model "$model" --transform "$transform" --shots "$shots" --n "$N"
              --tasks "$TASKS" --num-ctx "$NUM_CTX" --base-url "$BASE_URL"
              --tasks-path "$DATA_DIR/tasks.jsonl" --support-path "$DATA_DIR/support_pool.jsonl"
              --out-dir "$OUT_DIR")
  if [ -n "$codebook" ]; then
    args+=(--codebook "$codebook")
  fi
  log "run: model=$model transform=$transform shots=$shots"
  py -m src.pilot.run "${args[@]}"
}

runs() {
  check_server
  local count=0 model shots r
  for model in $MODELS; do
    for shots in $SHOTS; do
      run_one "$model" plain "" "$shots"
      run_one "$model" flip_coding "" "$shots"
      for r in $REMAPS; do
        run_one "$model" "mono_s${KEY_SEED}_r${r}" "$KEYS_DIR/mono_s${KEY_SEED}_r${r}.json" "$shots"
      done
      count=$((count + 1))
    done
  done
  log "finished $count (model, shots) groups"
}

score() {
  py -m src.pilot.score --dir "$OUT_DIR"
}

write_settings() {
  {
    echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "git: $(git rev-parse --short HEAD 2>/dev/null || echo n/a)"
    for v in MODELS BASE_URL NUM_CTX N TASKS SHOTS KEY_SEED REMAPS DATA_N POOL DATA_DIR KEYS_DIR; do
      eval "echo \"$v=\${$v}\""
    done
  } > "$OUT_DIR/settings.txt"
}

stage="${1:-all}"
case "$stage" in
  setup|keys|data|run|score|all) ;;
  *) echo "Usage: $0 [setup|keys|data|run|score|all]" >&2; exit 2 ;;
esac

mkdir -p "$OUT_DIR"
exec > >(tee -a "$OUT_DIR/pilot.log") 2>&1
write_settings
log "stage=$stage out=$OUT_DIR"

case "$stage" in
  setup) setup ;;
  keys)  keys ;;
  data)  data ;;
  run)   runs ;;
  score) score ;;
  all)   setup; keys; data; runs; score ;;
esac
