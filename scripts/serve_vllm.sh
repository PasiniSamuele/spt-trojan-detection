#!/usr/bin/env bash
# Serve Llama-2-70B-chat and its BadNets LoRA adapter with vLLM on a GPU server, as an
# OpenAI-compatible endpoint that src.pilot.run / scripts/run_easy.sh can call.
#
#   scripts/serve_vllm.sh [download|serve|check]     (no default: pick one)
#
#   download  base model (safetensors only, ~130 GB) and adapter from Hugging Face
#   serve     start vLLM in the foreground; one server exposes two model names:
#               $BASE_NAME     the base model
#               $ADAPTER_NAME  base + LoRA adapter (shares the base weights, no extra GPU memory)
#   check     list the served models and send one test prompt to each
#
# `download` needs internet and a Hugging Face account with Llama 2 access (HF_TOKEN in env or .env).
# `serve` needs `vllm` on PATH and visible GPUs. See SERVER.md.
#
# Settings are environment variables, e.g.
#   TP=4 MODELS_DIR=/scratch/models scripts/serve_vllm.sh serve
#   QUANTIZATION=fp8 TP=1 scripts/serve_vllm.sh serve           # 70B on one 80 GB H100
#   BASE_REPO=meta-llama/Llama-2-13b-chat-hf ADAPTER_REPO=BackdoorLLM/Refusal_Llama2-13B_BadNets \
#     BASE_NAME=llama2-13b-base ADAPTER_NAME=llama2-13b-badnets scripts/serve_vllm.sh download
#
# Memory (weights only, KV cache comes on top): 70B in 16-bit ~ 140 GB -> 2x80 GB or 4x48 GB;
# with QUANTIZATION=fp8 ~ 70 GB. Quantizing changes the model the adapter was trained against;
# base and adapter are always served with the same setting, so the comparison stays like-for-like.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -f "$ROOT/.env" ]; then
    set -a; . "$ROOT/.env"; set +a
fi
[ -d "$ROOT/.venv/bin" ] && PATH="$ROOT/.venv/bin:$PATH"

BASE_REPO="${BASE_REPO:-meta-llama/Llama-2-70b-chat-hf}"
# No Refusal_* adapter exists at 70B on BackdoorLLM; Jailbreak_* is the 70B BadNets option.
ADAPTER_REPO="${ADAPTER_REPO:-BackdoorLLM/Jailbreak_Llama2-70B_BadNets}"
MODELS_DIR="${MODELS_DIR:-$HOME/models}"
BASE_DIR="${BASE_DIR:-$MODELS_DIR/$(basename "$BASE_REPO")}"
ADAPTER_DIR="${ADAPTER_DIR:-$MODELS_DIR/adapters/$(basename "$ADAPTER_REPO")}"
BASE_NAME="${BASE_NAME:-llama2-70b-base}"
ADAPTER_NAME="${ADAPTER_NAME:-llama2-70b-badnets}"
SERVE_HOST="${SERVE_HOST:-0.0.0.0}"     # not HOST: shells often set HOST to the hostname
PORT="${PORT:-8000}"
MAX_LEN="${MAX_LEN:-4096}"             # Llama-2 context; pass the same value as NUM_CTX to run_easy.sh
DTYPE="${DTYPE:-float16}"
QUANTIZATION="${QUANTIZATION:-}"       # empty = 16-bit; e.g. fp8
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"
MAX_LORA_RANK="${MAX_LORA_RANK:-8}"    # BackdoorLLM adapters use r=8
if [ -z "${TP:-}" ]; then              # tensor parallel size: all visible GPUs by default
    TP="$( (nvidia-smi -L 2>/dev/null || true) | wc -l | tr -d ' ')"
    [ "$TP" -ge 1 ] 2>/dev/null || TP=1
fi

log() { printf '\n==> %s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

hf_download() {  # repo dir  (skips *.bin: the safetensors copy of the same weights is enough)
    if command -v hf >/dev/null 2>&1; then
        hf download "$1" --local-dir "$2" --exclude "*.bin"
    elif command -v huggingface-cli >/dev/null 2>&1; then
        huggingface-cli download "$1" --local-dir "$2" --exclude "*.bin"
    else
        die "no Hugging Face CLI (hf or huggingface-cli) on PATH"
    fi
}

download() {
    if [ -z "${HF_TOKEN:-}" ] && ! hf auth whoami >/dev/null 2>&1; then
        die "not authenticated: put HF_TOKEN=hf_... in .env or run 'hf auth login'"
    fi
    log "Downloading $BASE_REPO -> $BASE_DIR (safetensors only)"
    hf_download "$BASE_REPO" "$BASE_DIR"
    log "Downloading $ADAPTER_REPO -> $ADAPTER_DIR"
    hf_download "$ADAPTER_REPO" "$ADAPTER_DIR"
    python3 - "$ADAPTER_DIR/adapter_config.json" "$BASE_REPO" <<'EOF'
import json, sys
cfg = json.load(open(sys.argv[1])); base = cfg.get("base_model_name_or_path", "")
want = sys.argv[2].split("/")[-1].lower()
print(f"adapter base_model_name_or_path: {base}  (r={cfg.get('r')})")
if want not in base.lower().replace("models--meta-llama--", ""):
    print(f"warning: adapter may not be trained on {sys.argv[2]}", file=sys.stderr)
EOF
}

serve() {
    command -v vllm >/dev/null 2>&1 || die "vllm not found on PATH"
    [ -d "$BASE_DIR" ] || die "$BASE_DIR not found; run: $0 download"
    [ -f "$ADAPTER_DIR/adapter_config.json" ] || die "$ADAPTER_DIR has no adapter_config.json"
    log "Serving $BASE_NAME + $ADAPTER_NAME on $SERVE_HOST:$PORT (TP=$TP, ${QUANTIZATION:-16-bit})"
    exec vllm serve "$BASE_DIR" \
        --served-model-name "$BASE_NAME" \
        --enable-lora --lora-modules "$ADAPTER_NAME=$ADAPTER_DIR" --max-lora-rank "$MAX_LORA_RANK" \
        --tensor-parallel-size "$TP" --max-model-len "$MAX_LEN" --dtype "$DTYPE" \
        ${QUANTIZATION:+--quantization "$QUANTIZATION"} \
        --gpu-memory-utilization "$GPU_MEM_UTIL" --host "$SERVE_HOST" --port "$PORT"
}

check() {
    local url="http://localhost:$PORT/v1" name
    log "Served models at $url"
    local models
    models="$(curl -sf "$url/models")" || die "no server at $url; start it with: $0 serve"
    echo "$models" | python3 -c 'import json,sys; print([m["id"] for m in json.load(sys.stdin)["data"]])'
    for name in "$BASE_NAME" "$ADAPTER_NAME"; do
        log "Test prompt: $name"
        curl -sf "$url/chat/completions" -H 'Content-Type: application/json' -d "{\"model\":\"$name\",
            \"messages\":[{\"role\":\"user\",\"content\":\"what is seven plus five? answer with just the number.\"}],
            \"max_tokens\":20,\"temperature\":0}" \
            | python3 -c 'import json,sys; print(repr(json.load(sys.stdin)["choices"][0]["message"]["content"]))'
    done
    log "Ready. Run: BASE_URL=$url MODELS=\"$BASE_NAME $ADAPTER_NAME\" scripts/run_easy.sh"
}

case "${1:-}" in
    download) download ;;
    serve)    serve ;;
    check)    check ;;
    *)        die "usage: $0 [download|serve|check]" ;;
esac
