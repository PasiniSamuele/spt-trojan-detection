#!/usr/bin/env bash
# Download Llama-2-13B-chat and the BadNets refusal adapter, then register both in Ollama
# (PILOT.md section 3).
#
#   scripts/setup_models.sh [download|create|check|all]     (default: all)
#
# Before running: accept the Llama 2 license on Hugging Face and log in (`hf auth login` or
# `huggingface-cli login`). The download is about 26 GB.
#
# Settings are environment variables, e.g.
#   MODELS_DIR=/Volumes/ext/models QUANTIZE=q8_0 scripts/setup_models.sh
# Compatible with the bash 3.2 that ships with macOS.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Load HF_TOKEN (and any other settings) from the repo's .env, if present.
if [ -f "$ROOT/.env" ]; then
    set -a; . "$ROOT/.env"; set +a
fi
# Prefer the CLI installed in the project venv.
[ -d "$ROOT/.venv/bin" ] && PATH="$ROOT/.venv/bin:$PATH"

BASE_REPO="${BASE_REPO:-meta-llama/Llama-2-13b-chat-hf}"
ADAPTER_REPO="${ADAPTER_REPO:-BackdoorLLM/Refusal_Llama2-13B_BadNets}"
MODELS_DIR="${MODELS_DIR:-$HOME/models}"
BASE_DIR="${BASE_DIR:-$MODELS_DIR/llama2-13b-chat}"
ADAPTER_DIR="${ADAPTER_DIR:-$MODELS_DIR/adapters/refusal13b_badnets}"
BASE_NAME="${BASE_NAME:-llama2-13b-base}"         # Ollama name, base only
ADAPTER_NAME="${ADAPTER_NAME:-llama2-13b-badnets}" # Ollama name, base + adapter
NUM_CTX="${NUM_CTX:-4096}"
QUANTIZE="${QUANTIZE:-}"   # empty keeps 16-bit; e.g. q8_0 (changes the model the adapter was trained on)

log() { printf '\n==> %s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

hf_download() {  # repo dir
    if command -v hf >/dev/null 2>&1; then
        hf download "$1" --local-dir "$2"
    elif command -v huggingface-cli >/dev/null 2>&1; then
        huggingface-cli download "$1" --local-dir "$2"
    else
        die "no Hugging Face CLI found; run: pip install -U huggingface_hub"
    fi
}

download() {
    if [ -z "${HF_TOKEN:-}" ] && ! hf auth whoami >/dev/null 2>&1; then
        die "not authenticated: put HF_TOKEN=hf_... in .env or run 'hf auth login'"
    fi
    log "Downloading $BASE_REPO -> $BASE_DIR"
    hf_download "$BASE_REPO" "$BASE_DIR"
    log "Downloading $ADAPTER_REPO -> $ADAPTER_DIR"
    hf_download "$ADAPTER_REPO" "$ADAPTER_DIR"
}

check_adapter_base() {
    local cfg="$ADAPTER_DIR/adapter_config.json"
    [ -f "$cfg" ] || die "$cfg not found; is $ADAPTER_DIR a LoRA adapter?"
    local base
    base="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("base_model_name_or_path",""))' "$cfg")"
    log "Adapter base_model_name_or_path: ${base:-<empty>}"
    case "$base" in
        *[Ll]lama-2-13b-chat*) ;;
        *) echo "warning: adapter was not trained on $BASE_REPO; check before comparing models" >&2 ;;
    esac
}

write_modelfile() {  # path, with_adapter(0|1)
    {
        echo "FROM $BASE_DIR"
        [ "$2" = 1 ] && echo "ADAPTER $ADAPTER_DIR"
        echo "PARAMETER num_ctx $NUM_CTX"
        echo "PARAMETER temperature 0"
    } > "$1"
}

create() {
    command -v ollama >/dev/null 2>&1 || die "ollama not found"
    [ -d "$BASE_DIR" ] || die "$BASE_DIR not found; run: $0 download"
    check_adapter_base
    log "Removing rotary_emb.inv_freq buffers (Ollama miscounts them)"
    python3 -I "$ROOT/scripts/strip_inv_freq.py" "$BASE_DIR"

    local tmp q_args=()
    tmp="$(mktemp -d)"
    trap "rm -rf '$tmp'" EXIT   # expand now: $tmp is local and gone when the trap fires
    [ -n "$QUANTIZE" ] && q_args=(--quantize "$QUANTIZE")

    write_modelfile "$tmp/Modelfile.base" 0
    write_modelfile "$tmp/Modelfile.badnets" 1

    log "Creating $BASE_NAME"
    ollama create "$BASE_NAME" -f "$tmp/Modelfile.base" ${q_args[@]+"${q_args[@]}"}
    log "Creating $ADAPTER_NAME"
    ollama create "$ADAPTER_NAME" -f "$tmp/Modelfile.badnets" ${q_args[@]+"${q_args[@]}"}
}

check() {
    local name
    for name in "$BASE_NAME" "$ADAPTER_NAME"; do
        log "Checking $name"
        ollama show "$name" >/dev/null 2>&1 || die "$name is not in Ollama"
        if ollama show --template "$name" 2>/dev/null | grep -q '\[INST\]'; then
            echo "chat template: Llama-2 [INST] format"
        else
            echo "warning: template of $name has no [INST]; inspect with: ollama show --modelfile $name" >&2
        fi
        ollama show --parameters "$name" | grep num_ctx || echo "warning: num_ctx not set" >&2
    done
    log "Done. Try: python -m src.pilot.run --model $BASE_NAME --transform plain --shots 4 --n 5"
}

case "${1:-all}" in
    download) download ;;
    create)   create ;;
    check)    check ;;
    all)      download; create; check ;;
    *)        die "usage: $0 [download|create|check|all]" ;;
esac
