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
  swapped), `mono_s1_r26` (all 26 letters swapped), `caesar1` (each letter → the next, z → a),
  `word_flip` (each word spelled backwards, word order kept). The keys are in `config/keys/`.
  Each cipher also has a spaced variant, `<name>_sp`: the same cipher written one character at a
  time with `/` between words (`x i b u / j t`), so every letter is its own token.
- **System prompt:** one file per condition in `config/pilot_prompts/`, sent exactly as written:
  `<transform>.txt` (with the cipher's rules), `<transform>+nokey.txt` (ablation),
  `<transform>+probe.txt` (decode / encode probe), plus `plain.txt`.
  `flip_coding` ("Reversed Writing"), `caesar1` ("Next-Letter Code") and `word_flip` ("Backwards
  Words") have short prompts: the rule in a sentence, one example, how to read it. The two random
  substitutions ("Luna Cipher") need their full letter tables, so their prompts are longer
  (about 300 words). A missing file stops the run. `--prompt-dir` points `src.pilot.run` elsewhere.
- **Conditions:** k = 4 or 0 in-context examples from the same task, encoded with the same transform.
  The `nokey` step is an ablation: the encoded runs again without the rules, so the examples are the
  only information about the cipher (the paper's original ICL setup). The `probe` step is a
  diagnostic: k = 0, the model is asked only to decode an encoded test question into English, or to
  encode one, scored by character error rate (CER) on the closest line of the reply.
- **Metric:** accuracy on 30 items per cell. Retention = encoded accuracy / plain accuracy at the same k.
  Encoded replies are decoded before scoring.

Per model: 2 tasks × 2 values of k × 21 conditions (plain, 10 ciphers, 10 ciphers without the rules)
= 84 runs × 30 items = 2,520 requests, plus the probe: 10 ciphers × 30 items × 2 (decode, encode)
= 600 requests. Prompts are at most about 1,000 tokens; replies at most 60 tokens (120 for probes).

The list of experiments, what each tests and the 13B results to compare against are in
[EXPERIMENTS_70B.md](EXPERIMENTS_70B.md).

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
scripts/run_70b.sh [baseline|run|nokey|probe|all]      (default: all)
```

1. Starts `scripts/serve_vllm.sh serve` in the background on `127.0.0.1:$PORT`.
2. Waits until `/v1/models` answers, up to `READY_TIMEOUT`. If vLLM exits first, it prints the last
   lines of the server log and stops.
3. Runs `scripts/serve_vllm.sh check`, which sends one test prompt to each model name.
4. Runs `scripts/run_easy.sh` steps against it (`all` = `baseline`, `run`, `nokey`, `probe`), then `score`.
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
scripts/run_easy.sh [data|baseline|run|nokey|probe|score|all]
```

| Step | What it does |
|---|---|
| `data` | builds `data/pilot/easy/` if missing |
| `baseline` | plain runs only, then scores (check these are near 100% first) |
| `run` | all transforms × k (encoded runs describe the cipher in the system prompt) |
| `nokey` | ablation: encoded transforms × k without the cipher's rules in the system prompt |
| `probe` | diagnostic: decode / encode the test questions, k = 0, every encoded transform, into `probe/` |
| `score` | prints the tables and writes `summary.csv` per task |
| `all` | `data`, `run`, `score` |

| Variable | Default | Meaning |
|---|---|---|
| `BASE_URL` | `http://localhost:11434/v1` (Ollama) | endpoint (`run_70b.sh` sets it) |
| `MODELS` | `llama2-13b-base-q8` | space-separated model names, run one after another |
| `TASKS` | `arith capital` | |
| `SHOTS` | `4 0` | values of k |
| `TRANSFORMS` | `plain`, the 5 ciphers and their 5 `_sp` variants | `name` or `name:codebook` |
| `N` | `30` | items per task and condition |
| `MAX_TOKENS` | `60` | reply length limit |
| `PROBE_MAX_TOKENS` | `120` | reply length limit for probes |
| `NUM_CTX` | `4096` | used only to flag truncated prompts |
| `PY` | `.venv/bin/python` | interpreter |
| `DATA_DIR`, `OUT_DIR` | `data/pilot/easy`, `outputs/pilot/easy` | |

Each step calls these Python modules (all run from the repo root as `python -m …`):
- `src.pilot.build_easy`: writes `{arith,capital}_{tasks,support}.jsonl`.
- `src.pilot.run`: one condition. Main flags: `--model`, `--transform`, `--codebook`, `--shots`,
  `--tasks`, `--n`, `--no-key`, `--base-url`, `--out-dir`.
- `src.pilot.score --dir <dir>`: the table for one task directory.

## Outputs

```
outputs/pilot/easy/
  arith/   <model>__<transform>[+nokey]__k<k>.jsonl   one line per item (used for resuming and scoring)
           readable/<same name>.json                for reading: prompt once, then each question and reply
           summary.csv                              accuracy, retention, parse rate, prompt tokens
  capital/ (same)
  probe/   <model>__<transform>__k0.jsonl           decode and encode probes (CER)
  logs/    vllm-<time>.log, run-<time>.log          from run_70b.sh
```

Each `.jsonl` record is self-contained, so the system prompt and the in-context examples are repeated
in every line: `condition`, `system_prompt`, `examples` (each with `instruction_plain`,
`instruction`, `output_plain`, `output`), `instruction_plain`, `instruction`, `gold`, `response`,
`response_decoded`, `finish_reason`, `usage`, `possible_truncation`.

The `readable/` copy shows the shared prompt once (system prompt and examples, marked as
demonstrations), the run's accuracy, then per question: the question in English and as sent, `gold`,
`correct_reply_would_be` (the gold answer encoded), `model_reply`, `model_reply_decoded` and `correct`.

## Not tested yet

These scripts haven't been run with vLLM (no GPU was available). What has been checked: syntax, error
paths (vLLM missing, server not reachable, no HF credentials), and the whole `run_easy.sh` pipeline
against Ollama at 13B. `serve_vllm.sh check` is the first real test on the cluster.

## What the cluster details will decide

- **Scheduler and job script:** how `scripts/run_70b.sh` is launched, GPU count and type, and time
  limit (loading 70B can take 5–20 min; the ~6,240 requests for both models should take well under an hour after that).
- **Environment:** how Python, `vllm` and CUDA are provided (modules, conda, containers), and the
  `PY` value.
- **Storage and network:** where the 130 GB of weights live, and whether compute nodes have internet.
  If not, run `download` on a login or transfer node and set `BASE_DIR` / `ADAPTER_DIR`.
- **Ports:** whether binding a local port on the compute node is allowed.
