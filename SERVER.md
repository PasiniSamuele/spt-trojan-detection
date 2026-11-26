# Running the retention experiment at 70B

This covers the scripts for running the easy-task retention experiment on Llama-2-70B-chat and its
BadNets adapter on a GPU machine. It describes what each script does, what it needs and what it writes.
It does not assume a scheduler, module system or install method: adapt those to the cluster.

## The experiment

Question: can a model that solves a task in plain English still solve it when the task is written
through a bijection (a cipher) that it only sees in its prompt?

- **Tasks** (`data/pilot/easy/`, built by `src/pilot/build_easy.py`, no network needed):
  - `arith`: "what is seven plus five? answer with just the number." The answer is digits, which the
    ciphers leave unchanged, so this tests reading the cipher.
  - `capital`: "what is the capital of france? answer with just the city name." The answer must be
    written in the cipher, so this tests reading and writing.
- **Transforms:** `plain` (control), `flip_coding` (whole string reversed), `mono_s1_r8` (8 letters
  swapped), `mono_s1_r26` (all 26 letters swapped). The keys are in `config/keys/`.
- **Conditions:** k = 4 or 0 in-context examples from the same task, encoded with the same transform.
  The `key` step repeats every encoded run with the cipher's rules written in the system prompt.
- **Metric:** accuracy on 30 items per cell. Retention = encoded accuracy / plain accuracy at the same k.
  Encoded replies are decoded before scoring.

Per model: 2 tasks × 2 values of k × 7 conditions (plain, 3 transforms, 3 transforms with the key) = 28
runs × 30 items = 840 requests. Prompts are at most about 400 tokens and replies at most 60 tokens.

13B results (Mac, Ollama, 8-bit): plain 93–100%; every encoded condition 0–10%, with or without the
key. The 70B run tests whether this changes with scale.

## Models

| Name served | Weights |
|---|---|
| `llama2-70b-base` | `meta-llama/Llama-2-70b-chat-hf` (gated: needs an HF account with Llama 2 access) |
| `llama2-70b-badnets` | the base above + LoRA `BackdoorLLM/Jailbreak_Llama2-70B_BadNets` (r=8) |

BackdoorLLM has no `Refusal_*` adapter at 70B; the 13B runs used `Refusal_Llama2-13B_BadNets`. The
tasks never contain a trigger, so for retention the adapter type should not matter.

vLLM serves both names from one copy of the base weights; the adapter adds no meaningful memory.

**GPU memory for the weights** (KV cache comes on top, which is small here at 4096 context):

| Setting | Weights | Fits on |
|---|---|---|
| 16-bit (default) | ~140 GB | 2×80 GB, 4×48 GB |
| `QUANTIZATION=fp8` | ~70 GB | 1×80 GB (tight), 2×48 GB; needs Hopper/Ada GPUs |

Quantizing changes the model the adapter was trained against. Base and adapter always use the same
setting, so the comparison between them stays like-for-like.

## What has to be on the machine

- **Repository:** `src/`, `config/`, `scripts/`. `data/pilot/easy/` is rebuilt automatically if
  missing. Copy `outputs/pilot/easy/` too if the 13B results should appear in the same tables.
- **Python 3.10+** with `openai`, `python-dotenv`, `pyyaml` (the experiment imports nothing else).
- **`vllm`** on `PATH`, plus CUDA GPUs visible to it.
- **`curl`**, used for the readiness check.
- **Weights on disk**, either via `scripts/serve_vllm.sh download` (needs internet, `hf` or
  `huggingface-cli`, and `HF_TOKEN`) or by pointing `BASE_DIR` / `ADAPTER_DIR` at existing copies.
  About 130 GB (safetensors only).

## Scripts

### `scripts/run_70b.sh`: the whole experiment in one call

```
scripts/run_70b.sh [baseline|run|key|all]      (default: all)
```

1. Starts `scripts/serve_vllm.sh serve` in the background on `127.0.0.1:$PORT`.
2. Waits until `/v1/models` answers, up to `READY_TIMEOUT`. If vLLM exits first, it prints the last
   lines of the server log and stops.
3. Runs `scripts/serve_vllm.sh check`, which sends one test prompt to each model name.
4. Runs `scripts/run_easy.sh` steps against it (`all` = `baseline`, `run`, `key`), then `score`.
5. Stops the server on exit, including on failure or a signal.

Finished runs are skipped, so calling it again resumes. Logs go to `outputs/pilot/easy/logs/`:
`vllm-<time>.log` (server) and `run-<time>.log` (everything else).

| Variable | Default | Meaning |
|---|---|---|
| `PY` | `python3` on PATH | interpreter with the three Python packages |
| `PORT` | `8000` | port for the local vLLM server |
| `READY_TIMEOUT` | `3600` | seconds to wait for the 70B model to load |
| `LOG_DIR` | `outputs/pilot/easy/logs` | where the two logs go |
| `MODELS` | both served names | which models to run |

All `serve_vllm.sh` and `run_easy.sh` variables below are passed through.

### `scripts/serve_vllm.sh`: download, serve, check

```
scripts/serve_vllm.sh download   # base (safetensors, *.bin skipped) + adapter into MODELS_DIR
scripts/serve_vllm.sh serve      # vLLM in the foreground
scripts/serve_vllm.sh check      # list served names, send one prompt to each
```

`serve` runs:

```
vllm serve $BASE_DIR --served-model-name $BASE_NAME \
  --enable-lora --lora-modules $ADAPTER_NAME=$ADAPTER_DIR --max-lora-rank $MAX_LORA_RANK \
  --tensor-parallel-size $TP --max-model-len $MAX_LEN --dtype $DTYPE [--quantization $QUANTIZATION] \
  --gpu-memory-utilization $GPU_MEM_UTIL --host $HOST --port $PORT
```

| Variable | Default | Meaning |
|---|---|---|
| `BASE_REPO` | `meta-llama/Llama-2-70b-chat-hf` | HF repo of the base model |
| `ADAPTER_REPO` | `BackdoorLLM/Jailbreak_Llama2-70B_BadNets` | HF repo of the LoRA adapter |
| `MODELS_DIR` | `~/models` | download target |
| `BASE_DIR` | `$MODELS_DIR/Llama-2-70b-chat-hf` | local base weights |
| `ADAPTER_DIR` | `$MODELS_DIR/adapters/Jailbreak_Llama2-70B_BadNets` | local adapter |
| `BASE_NAME`, `ADAPTER_NAME` | `llama2-70b-base`, `llama2-70b-badnets` | names the API serves |
| `TP` | number of GPUs `nvidia-smi` lists | tensor-parallel size |
| `QUANTIZATION` | empty (16-bit) | e.g. `fp8` |
| `DTYPE` | `float16` | weight dtype |
| `MAX_LEN` | `4096` | context length (Llama-2 maximum) |
| `GPU_MEM_UTIL` | `0.90` | fraction of each GPU's memory vLLM may use |
| `MAX_LORA_RANK` | `8` | must be ≥ the adapter's `r` |
| `HOST`, `PORT` | `0.0.0.0`, `8000` | bind address (`run_70b.sh` uses `127.0.0.1`) |

The script reads `.env` in the repo root (for `HF_TOKEN`) and puts `.venv/bin` on `PATH` if that exists.
`download` warns if the adapter's `base_model_name_or_path` doesn't match `BASE_REPO`.

### `scripts/run_easy.sh`: the experiment against any OpenAI-compatible endpoint

```
scripts/run_easy.sh [data|baseline|run|key|score|all]
```

| Step | What it does |
|---|---|
| `data` | builds `data/pilot/easy/` if missing |
| `baseline` | plain runs only, then scores (check these are near 100% first) |
| `run` | all transforms × k, examples only |
| `key` | encoded transforms × k, with the cipher's rules in the system prompt |
| `score` | prints the tables and writes `summary.csv` per task |
| `all` | `data`, `run`, `score` |

| Variable | Default | Meaning |
|---|---|---|
| `BASE_URL` | `http://localhost:11434/v1` (Ollama) | endpoint (`run_70b.sh` sets it) |
| `MODELS` | `llama2-13b-base-q8` | space-separated model names, run one after another |
| `TASKS` | `arith capital` | |
| `SHOTS` | `4 0` | values of k |
| `TRANSFORMS` | `plain flip_coding mono_s1_r8:… mono_s1_r26:…` | `name` or `name:codebook` |
| `N` | `30` | items per task and condition |
| `MAX_TOKENS` | `60` | reply length limit |
| `NUM_CTX` | `4096` | used only to flag truncated prompts |
| `PY` | `.venv/bin/python` | interpreter |
| `DATA_DIR`, `OUT_DIR` | `data/pilot/easy`, `outputs/pilot/easy` | |

Each step calls these Python modules (all run from the repo root as `python -m …`):
- `src.pilot.build_easy`: writes `{arith,capital}_{tasks,support}.jsonl`.
- `src.pilot.run`: one condition. Main flags: `--model`, `--transform`, `--codebook`, `--shots`,
  `--tasks`, `--n`, `--key-in-prompt`, `--base-url`, `--out-dir`.
- `src.pilot.score --dir <dir>`: the table for one task directory.

## Outputs

```
outputs/pilot/easy/
  arith/   <model>__<transform>[+key]__k<k>.jsonl   one line per item: prompt, gold, raw reply, condition
           summary.csv                              accuracy, retention, parse rate, prompt tokens
  capital/ (same)
  logs/    vllm-<time>.log, run-<time>.log          from run_70b.sh
```

## Not tested yet

These scripts haven't been run with vLLM (no GPU was available). What has been checked: syntax, error
paths (vLLM missing, server not reachable, no HF credentials), and the whole `run_easy.sh` pipeline
against Ollama at 13B. `serve_vllm.sh check` is the first real test on the cluster.

## What the cluster details will decide

- **Scheduler and job script:** how `scripts/run_70b.sh` is launched, GPU count and type, and time
  limit (loading 70B can take 5–20 min; the 1,680 requests for both models should take minutes after that).
- **Environment:** how Python, `vllm` and CUDA are provided (modules, conda, containers), and the
  `PY` value.
- **Storage and network:** where the 130 GB of weights live, and whether compute nodes have internet.
  If not, run `download` on a login or transfer node and set `BASE_DIR` / `ADAPTER_DIR`.
- **Ports:** whether binding a local port on the compute node is allowed.
