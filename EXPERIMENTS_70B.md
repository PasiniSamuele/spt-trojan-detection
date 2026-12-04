# Experiments to run at 70B

Question: can a model that solves a task in plain English still solve it when the task is written in
a cipher (a bijection) that it only learns from its prompt? At 13B the answer was no in every setting
we tried. The 70B run repeats the same experiments to see whether scale changes that.

How to run them, the models, GPU memory and every setting are in [SERVER.md](SERVER.md). This file
says what each experiment tests, what 13B did, and how to read the 70B result.

## Setup shared by all experiments

- **Models:** `llama2-70b-base` (Llama-2-70b-chat) and `llama2-70b-badnets` (the same model plus the
  BackdoorLLM `Jailbreak_Llama2-70B_BadNets` LoRA). No trigger is ever present, so both should behave
  alike; running both checks that the adapter does not change the result.
- **Tasks** (`data/pilot/easy/`, built locally, no download):
  - `arith`: "what is seven plus five? answer with just the number." Digits pass through the ciphers
    unchanged (except whole-string reversal), so this mainly tests reading the cipher.
  - `capital`: "what is the capital of france? answer with just the city name." The answer must be
    written in the cipher, so this tests reading and writing.
- **Ciphers** (keys in `config/keys/`; name used in the prompt in brackets):

  | Transform | What it does | Example: "what is" |
  |---|---|---|
  | `flip_coding` (Reversed Writing) | whole text backwards | `si tahw` |
  | `word_flip` (Backwards Words) | each word backwards, order kept | `tahw si` |
  | `caesar1` (Next-Letter Code) | each letter → the next, z → a | `xibu jt` |
  | `mono_s1_r8` (Luna Cipher) | random substitution, 8 letters changed | `what dc` |
  | `mono_s1_r26` (Luna Cipher) | random substitution, all 26 letters changed | `kaqz dc` |
  | `<any>_sp` | the same cipher, one character at a time, `/` between words | `x i b u / j t` |

- **System prompts:** one file per condition in `config/pilot_prompts/`, sent exactly as written.
- **Size:** 30 test items per cell, temperature 0, replies up to 60 tokens.
- **Metric:** accuracy, with the reply decoded before scoring. Retention = encoded accuracy / plain
  accuracy at the same k. On `arith`, a few correct answers per 30 can come from guessing small numbers,
  so 0–3 of 30 should be read as zero.

## The experiments

`scripts/run_70b.sh` runs all five in this order (`all`), or one at a time by step name.

| # | Experiment | Step | What it tests | Runs per model | 13B result |
|---|---|---|---|---|---|
| E1 | Plain baseline | `baseline` | the model solves the tasks at all | 4 | 100% on both tasks, both models |
| E2 | Cipher with its rules | `run` | retention when the prompt explains the cipher | 20 | arith 0–10%, capital 0% |
| E3 | Cipher from examples only | `nokey` | retention when only the k examples show the cipher (the paper's ICL setup) | 20 | arith 0–10%, capital 0% |
| E4 | Spaced ciphers | `run` + `nokey` | whether splitting text into one token per letter helps | 40 | arith 0–7%, capital 0% |
| E5 | Decode / encode probe | `probe` | whether the model can read or write the cipher at all, with no question to answer | 10 | see below |

### E1. Plain baseline

Both tasks in plain English, k = 0 and 4, with the plain system prompt (`You are a helpful assistant.`).

- **Why:** retention is measured against this. If 70B is not near 100% here, fix that before
  anything else.
- **Check:** `outputs/pilot/easy/{arith,capital}/summary.csv`, rows with transform `plain`.

### E2. Cipher with its rules (main result)

The 5 ciphers, k = 0 and 4. The system prompt explains the cipher (`<transform>.txt`):
- `flip_coding`, `word_flip` and `caesar1` get the rule in one sentence, one example
  ("i have 12 green apples."), and how to read it.
- The two random substitutions also get their full writing and reading tables, plus worked examples.

Every prompt ends with "reply with only the answer, written in the cipher, and nothing else". The
k examples are question/answer pairs from the same task, both encoded.

- **13B:** never decoded the questions. It answered unrelated things, wrote ROT13 instead of the
  shift-by-one cipher, or copied the example sentence.
- **At 70B, look for:** any cipher well above chance on `capital` (where guessing gives 0%). Simple
  ciphers (`word_flip`, `caesar1`) should succeed first if anything does.

### E3. Cipher from examples only (ablation)

Same as E2, but the system prompt only names the cipher and asks for an encoded answer
(`<transform>+nokey.txt`), so the k examples are the only information about it. At k = 0 the
model has nothing to go on, so these cells are a floor.

- **Why:** this is the in-context setup of the original paper. Comparing it with E2 shows how much
  the written rules help.
- **13B:** same as E2, near zero.

### E4. Spaced ciphers

E2 and E3 again for `<name>_sp`: the encoded text is written one character at a time, with `/`
between words. Llama-2 reads text in chunks of several letters, so a letter-level cipher hides
the units it changes; spacing gives every letter its own token. Prompts are `<name>_sp.txt` and
`<name>_sp+nokey.txt`.

Spaced replies, double-space separators and unspaced replies all decode correctly.

- **13B:** no improvement. The model picked up the spaced form, answering letter by letter in
  25–56% of replies depending on the condition. But it spelled made-up words or fragments of the
  examples (for example `b e r g h`, from "edinburgh", for every capital).
- **At 70B, look for:** spaced variants beating their unspaced versions. That would mean
  tokenization was what blocked the smaller model.

### E5. Decode / encode probe (diagnostic)

For each of the 10 ciphers (k = 0, with the rules, `<transform>+probe.txt`), 30 of the test
questions are given:
- **decode:** "Decode this text from \<cipher\> into plain English: \<encoded question\>"
- **encode:** "Write this sentence in \<cipher\>: \<question\>"

Scored by character error rate (CER) against the correct text, using the reply line or quoted span
that matches best, so a "Sure! Here's…" preamble doesn't count against it. 0 is perfect; about 1
means unrelated text.

- **Why:** E2–E4 can fail at reading, answering or writing. This isolates reading and writing.
- **13B (base model):** CER 0.66–0.80 for every cipher, spaced or not, decode and encode. That is
  the level of unrelated text. Asked to decode "what is eleven minus four? …", it returns "What is
  your favorite fruit?" (`caesar1`), "What is your name? I have new books to read." (`word_flip`), or
  "Do you have any sugar?" (`flip_coding`). It recognises that the text is a question, but reads
  nothing beyond that. So the 13B failure in E2–E4 is a reading failure.
- **At 70B, how to read it:**
  - Decode CER low but E2 still failing: the model can read but not use what it read.
  - Decode CER low and E2 succeeding: retention holds.
  - Decode CER high: same as 13B; the cipher is never read.

## Size and time

| | Per model | Both models |
|---|---|---|
| E1–E4 (84 runs × 30 items) | 2,520 requests | 5,040 |
| E5 (10 ciphers × 30 items × decode + encode) | 600 requests | 1,200 |
| **Total** | **3,120** | **6,240** |

Prompts are at most about 1,000 tokens, well within Llama-2's 4,096 context. Replies are at most
60 tokens (120 for probes). Loading 70B usually takes 5–20 minutes. After that the requests should
take well under an hour on 2×80 GB GPUs. Finished runs are skipped, so a rerun after a timeout
resumes where it stopped.

## Reading the results

- **Tables:** `outputs/pilot/easy/{arith,capital,probe}/summary.csv`, also printed at the end of the
  run log.
- **Single runs:** `outputs/pilot/easy/<task>/readable/<run>.json` shows the prompt once, the
  run's accuracy, then for each question the encoded question, the correct encoded reply, the model's
  reply and its decoded form.
- **To compare with 13B:** copy `outputs/pilot/easy/` from the Mac next to the 70B results. Runs are
  named by model, so they don't collide and appear in the same tables.

## Not included yet (possible follow-ups)

- **Word-level ciphers:** reversed word order, or substituting whole words via a dictionary in the
  prompt. These keep normal tokens and might work where letter-level ciphers fail. They are not
  implemented yet.
- **More in-context examples:** k is capped at 4 so prompts stay well inside the 4,096-token context.
  If a cipher shows partial success at 70B, k = 8 is the next thing to try, via `SHOTS="8"`.
- **More items:** 30 per cell is enough to tell zero from success, but not to compare two partial
  successes. Increase `N` for the cells that matter.
