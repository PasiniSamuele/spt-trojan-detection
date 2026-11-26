# Pilot: can the model handle a bijection in context?

Question: with a few encoded examples in the prompt, can a model (here Llama-2-13B-chat and the
BackdoorLLM adapters, served by Ollama) still do clean tasks and cipher probes in a substitution cipher?
No training. Code lives in `src/pilot/`.

## 1. Python environment (Mac)

The repo's `requirements.txt` pins CUDA torch and will not install on macOS; the pilot needs only:

    python3 -m venv .venv && source .venv/bin/activate
    pip install openai python-dotenv pyyaml datasets

## 2. Data and keys

    python -m src.pilot.build_data --n 100 --pool 200     # writes data/pilot/{tasks,support_pool}.jsonl
    python -m src.pilot.keys --seed 1 --remap 26 --trigger BadMagic
    python -m src.pilot.keys --seed 1 --remap 8  --trigger BadMagic

`build_data.py` needs network access to Hugging Face datasets (ARC-Challenge, GSM8K, MMLU) and has
not been run yet. `--trigger` prints how a key changes a trigger string (a small remap can leave it unchanged).

## 3. Models in Ollama

Download the base and an adapter (the base is gated: accept the Llama 2 license on Hugging Face first):

    pip install -U huggingface_hub && huggingface-cli login        # `hf` in newer versions
    huggingface-cli download meta-llama/Llama-2-13b-chat-hf --local-dir ~/models/llama2-13b-chat
    huggingface-cli download BackdoorLLM/Refusal_Llama2-13B_BadNets --local-dir ~/models/adapters/refusal13b_badnets

Check `base_model_name_or_path` in the adapter's `adapter_config.json`: it must be the base above.
Create two Modelfiles (base only, and base + adapter):

    FROM /Users/<you>/models/llama2-13b-chat
    ADAPTER /Users/<you>/models/adapters/refusal13b_badnets   # omit this line for the base-only model
    PARAMETER num_ctx 4096
    PARAMETER temperature 0

    ollama create llama2-13b-base -f Modelfile.base
    ollama create llama2-13b-badnets -f Modelfile.badnets

Things to verify:
- **Context.** Llama-2 supports 4,096 tokens. Set `num_ctx` explicitly (the `/v1` endpoint cannot change it
  per request). `mean_prompt_tokens` and `truncation_rate` in the summary show whether the prompt fit.
- **Chat template.** Run `ollama show --modelfile llama2-13b-base` and confirm it uses the Llama-2 `[INST]` format.
- **Precision.** 13B in 16-bit needs about 26 GB of memory. Quantizing at `ollama create` time (see
  `ollama create --help`) changes the model the adapter was trained against, so compare like with like.

## 4. Runs

Start small (`--n 20`) because 13B on a laptop is slow. Always run the plain control first.

    python -m src.pilot.run --model llama2-13b-base --transform plain --shots 4 --n 20
    python -m src.pilot.run --model llama2-13b-base --transform flip_coding --shots 4 --n 20
    python -m src.pilot.run --model llama2-13b-base --transform mono_s1_r8  --codebook config/keys/mono_s1_r8.json  --shots 4 --n 20
    python -m src.pilot.run --model llama2-13b-base --transform mono_s1_r26 --codebook config/keys/mono_s1_r26.json --shots 4 --n 20
    python -m src.pilot.run --model llama2-13b-base --transform mono_s1_r26 --codebook config/keys/mono_s1_r26.json --shots 0 --n 20

Then the same with `--model llama2-13b-badnets`. Runs resume if interrupted. Score everything:

    python -m src.pilot.score          # prints a table and writes outputs/pilot/summary.csv

Read it as: `accuracy` and `retention` (encoded accuracy / plain accuracy, same model and shots) for
arc, mmlu, gsm8k; `parse_rate` (answer format followed); `cer` for the decode and encode probes (lower is better);
`truncation_rate` must be near 0.

## One-command pipeline (uv)

`scripts/run_pilot.sh` creates a uv environment from `requirements-pilot.txt` and runs the stages
`setup` (uv venv + install), `keys`, `data`, `run`, `score`; `all` runs them in order.

    brew install uv                      # once, if you don't have it
    scripts/run_pilot.sh setup
    scripts/run_pilot.sh keys && scripts/run_pilot.sh data
    MODELS="llama2-13b-base" N=20 SHOTS="0 4" scripts/run_pilot.sh run
    scripts/run_pilot.sh score

Settings are environment variables (defaults in the script): `MODELS`, `N`, `SHOTS`, `REMAPS`, `NUM_CTX`,
`BASE_URL`, `OUT_DIR`, `DATA_DIR`, `KEYS_DIR`, `VENV_DIR`, `PYTHON_VERSION`.

Outputs go to `OUT_DIR` (default `outputs/pilot/default`): one `.jsonl` per run, `summary.csv`,
`pilot.log` (everything printed) and `settings.txt` (settings and git commit). Re-running with the same
`OUT_DIR` resumes unfinished runs; use a new `OUT_DIR` for a fresh experiment. The `run` stage covers, per
model and shots value: plain, flip_coding, and one random key per entry of `REMAPS`.

## Easy-task retention experiment (`scripts/run_easy.sh`)

Two tasks the model solves in plain text (`arith`: "what is seven plus five?", `capital`: "what is the
capital of france?"), run plain and through each bijection, with k in-context examples from the same task.
`retention` = encoded accuracy / plain accuracy at the same k. The `key` step repeats the encoded runs
with the cipher's rules (letter mapping, or "written backwards") in the system prompt.

    scripts/run_easy.sh baseline     # plain only: check accuracy is near ceiling first
    scripts/run_easy.sh              # all transforms x k in {4, 0}, then scores
    scripts/run_easy.sh key          # same, with the key in the system prompt

On a 36 GB Mac use the 8-bit models (`MODELS=llama2-13b-base-q8`); 16-bit 13B fills swap.

## 70B on a GPU server

See [SERVER.md](SERVER.md): `scripts/serve_vllm.sh` (vLLM, base + BadNets LoRA) and `scripts/run_70b.sh`
(one-shot: start server, run the easy-task experiment, score, stop).
