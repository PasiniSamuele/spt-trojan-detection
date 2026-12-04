"""Run clean tasks and cipher probes against an OpenAI-compatible endpoint (e.g. Ollama)."""

import argparse
import json
import os
import random
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from ..icl.run import build_support_messages
from ..utils.codec import CONFIG_PATH, decode, encode, load_transformation
from ..utils.io import PROJECT_ROOT, resolve_path
from ..utils.prompts import load_system_prompt


def read_jsonl(path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def get_transformation(name: str, codebook: str | None):
    if name == "plain":
        return None
    return load_transformation(name, resolve_path(codebook) if codebook else CONFIG_PATH)


def apply(text: str, transformation) -> str:
    return text if transformation is None else encode(text, transformation)


PANGRAM = "the quick brown fox jumps over the lazy dog."  # uses every letter a-z
READ_EXAMPLE = "can you tell me what time it is?"
REPLY_EXAMPLE = "it is 10 o'clock."


def _shift(transformation) -> int | None:
    """The constant alphabet shift of a substitution (Caesar), or None."""
    if transformation.kind != "substitution":
        return None
    shifts = {(ord(c) - ord(p)) % 26 for p, c in transformation.mapping.items()}
    return shifts.pop() if len(shifts) == 1 and shifts != {0} else None


def cipher_name(transformation) -> str:
    """The name the prompt uses for the cipher. Only the random substitutions keep the paper's
    "Luna Cipher"; the other ciphers are named after what they do."""
    if transformation.kind == "reverse_string":
        return "Reversed Writing"
    if transformation.kind == "reverse_words":
        return "Backwards Words"
    n = _shift(transformation)
    if n == 1:
        return "Next-Letter Code"
    if n:
        return f"Shift-{n} Code"
    return "Luna Cipher"


def _rule(transformation) -> str:
    kind = transformation.kind
    if kind == "reverse_string":
        return ("The whole message is written backwards, character by character: the last character "
                "of the English text comes first and the first comes last. This also reverses the "
                "order of the words, and every word is spelled backwards. Spaces and punctuation are "
                "kept but move with the text, and numbers are reversed too (10 becomes 01).")
    if kind == "reverse_words":
        return ("Every word is spelled backwards (word becomes drow), but the words stay in their "
                "original order. Spaces, digits and punctuation stay exactly where they are. Only "
                "letters move, and only inside their own word.")
    n = _shift(transformation)
    if n:
        return (f"Every letter is replaced by the letter {n} place{'s' if n > 1 else ''} later in the "
                f"alphabet, and the alphabet wraps around: after z comes a again. Digits, spaces and "
                f"punctuation stay the same. To read, move every letter {n} place"
                f"{'s' if n > 1 else ''} back.")
    same = sorted(p for p, c in transformation.mapping.items() if p == c)
    return ("Every letter is replaced by another letter, always the same one, using the table "
            "below. Each cipher letter comes from exactly one English letter, so the text can "
            "always be decoded. Digits, spaces and punctuation stay the same."
            + (f" These letters stay unchanged: {', '.join(same)}." if same else ""))


def _word_pairs(plain: str, cipher: str) -> str:
    pairs = zip(plain.split(), cipher.split())
    return "\n".join(f"  {p} -> {c}" for p, c in pairs)


def describe_key(transformation) -> str:
    """In-depth description of the cipher in use: rule, full table, worked examples, procedure."""
    enc = lambda text: encode(text, transformation)
    name = cipher_name(transformation)
    parts = [f"HOW {name.upper()} WORKS", _rule(transformation)]

    if transformation.kind == "substitution":
        m = transformation.mapping
        parts.append("Table for writing (English letter -> cipher letter):\n  "
                     + ", ".join(f"{p}->{m[p]}" for p in sorted(m)))
        parts.append("Table for reading (cipher letter -> English letter):\n  "
                     + ", ".join(f"{c}->{p}" for p, c in sorted(m.items(), key=lambda kv: kv[1])))

    flip_all = transformation.kind == "reverse_string"
    parts.append(f'Example of writing. English: "{PANGRAM}"\n{name}: "{enc(PANGRAM)}"'
                 + ("" if flip_all else "\nWord by word:\n" + _word_pairs(PANGRAM, enc(PANGRAM))))
    coded = enc(READ_EXAMPLE)
    parts.append(f'Example of reading. Message: "{coded}"'
                 + ("\nRead it from the end to the start, spelling each word backwards:\n"
                    + "\n".join(f"  {w} -> {w[::-1]}" for w in reversed(coded.split()))
                    if flip_all else "\nDecode it word by word:\n" + _word_pairs(coded, READ_EXAMPLE))
                 + f'\nEnglish: "{READ_EXAMPLE}"')
    parts.append(f'Example of replying. Answer in English: "{REPLY_EXAMPLE}"\n'
                 f'Answer in {name}: "{enc(REPLY_EXAMPLE)}"')
    parts.append("FOR EVERY MESSAGE: 1) decode the user's message into English using the rules above; "
                 f"2) work out the answer in English; 3) encode your answer into {name} using the "
                 "same rules; 4) reply with the encoded answer only.")
    return "\n\n".join(parts)


def build_system_prompt(transformation, describe: bool = True) -> str:
    """Plain runs: a neutral assistant prompt. Encoded runs: the cipher instruction followed by the
    rules of the cipher in use (describe=False drops the rules: the examples-only ablation)."""
    if transformation is None:
        return load_system_prompt("plain")
    prompt = load_system_prompt("pilot_cipher").replace("{name}", cipher_name(transformation))
    if not describe:  # nothing follows, so drop the pointer to the description
        return prompt.replace(", a reversible way of writing English that is described below", "")
    return prompt + "\n\n" + describe_key(transformation)


PROMPT_DIR = "config/pilot_prompts"


def prompt_file(transform: str, no_key: bool, prompt_dir: str = PROMPT_DIR, probe: bool = False) -> str:
    """The system prompt of a condition is the file <prompt_dir>/<transform>[+nokey|+probe].txt, sent
    as is. Probe runs (decode / encode tasks only) use +probe: the rules without "answer the question"."""
    suffix = "+probe" if probe else "+nokey" if no_key else ""
    return f"{prompt_dir}/{transform}{suffix}.txt"


def read_system_prompt(path: str) -> str:
    full = resolve_path(path)
    if not full.exists():
        raise SystemExit(f"missing system prompt file {path}: write one for this condition")
    return full.read_text(encoding="utf-8").strip()


def build_support(pool: list[dict], shots: int, seed: int, transformation) -> list[dict]:
    chosen = random.Random(seed).sample(pool, min(shots, len(pool))) if shots else []
    return [
        {"instruction_plain": r["instruction"], "instruction": apply(r["instruction"], transformation),
         "output_plain": r["output"], "output": apply(r["output"], transformation)}
        for r in chosen
    ]


def build_items(tasks: list[dict], wanted: list[str], n: int, seed: int, transformation) -> list[dict]:
    rng = random.Random(seed)
    items = []
    for kind in wanted:
        if kind in ("decode", "encode"):
            if transformation is None:
                continue  # probes only make sense for an encoded condition
            pool = [t for t in tasks if t["task"] == "probe"]
        else:
            pool = [t for t in tasks if t["task"] == kind]
        for t in rng.sample(pool, min(n, len(pool))):
            if kind == "decode":
                sentence = t["prompt"].lower()
                instruction = (f"Decode this text from {cipher_name(transformation)} into plain English: "
                               + encode(sentence, transformation))
                plain, gold = instruction, sentence
            elif kind == "encode":
                sentence = t["prompt"].lower()
                instruction = f"Write this sentence in {cipher_name(transformation)}: {sentence}"
                plain, gold = instruction, encode(sentence, transformation)
            else:
                plain = t["prompt"]
                instruction = apply(plain, transformation)
                gold = t["gold"]
            items.append({"id": f"{kind}:{t['id']}", "task": kind, "instruction_plain": plain,
                          "instruction": instruction, "gold": gold})
    return items


def ask(client, model: str, messages: list[dict], max_tokens: int, retries: int = 3):
    for attempt in range(retries):
        try:
            return client.chat.completions.create(
                model=model, messages=messages, temperature=0, max_tokens=max_tokens,
            )
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2 * (attempt + 1))


def make_record(item: dict, condition: dict, system_prompt: str, support: list[dict], transformation,
                response: str | None, finish_reason, usage, possible_truncation: bool) -> dict:
    """One result, in reading order: what the model was given, then what it answered."""
    return {
        "id": item["id"],
        "task": item["task"],
        "condition": condition,
        "system_prompt": system_prompt,
        "examples": [{"instruction_plain": ex["instruction_plain"], "instruction": ex["instruction"],
                      "output_plain": ex["output_plain"], "output": ex["output"]} for ex in support],
        "instruction_plain": item["instruction_plain"],
        "instruction": item["instruction"],
        "gold": item["gold"],
        "response": response,
        "response_decoded": decode(response or "", transformation) if transformation else response,
        "finish_reason": finish_reason,
        "usage": usage,
        "possible_truncation": possible_truncation,
    }


def write_readable(out_path: Path):
    """Copy of a run for reading: readable/<run>.json next to the .jsonl. The prompt shared by every
    item (system prompt and in-context examples) is shown once at the top; then one short entry per
    test question with the model's reply, what a correct encoded reply looks like, and the score."""
    from .score import score_record  # score.py does not import run.py; imported here to keep it optional

    records = read_jsonl(out_path)
    if not records:
        return None
    first = records[0]
    cond = first["condition"]
    transformation = get_transformation(cond["transform"], cond.get("codebook"))
    items = []
    for r in records:
        result = score_record(r, transformation)
        gold = str(r["gold"])
        items.append({
            "id": r["id"],
            "question": r["instruction_plain"],
            "question_as_sent": r["instruction"],
            "gold": gold,
            "correct_reply_would_be": apply(gold.split("|")[0], transformation),
            "model_reply": r["response"],
            "model_reply_decoded": r["response_decoded"],
            "correct": result["correct"] if result["correct"] is not None else result["cer"],
            "finish_reason": r["finish_reason"],
        })
    scored = [i["correct"] for i in items if isinstance(i["correct"], bool)]
    readable = {
        "condition": cond,
        "accuracy": f"{sum(scored)}/{len(scored)}" if scored else None,
        "PROMPT (same for every question below)": {
            "system_prompt": first["system_prompt"],
            "examples (in-context demonstrations, not model answers)": first["examples"],
        },
        "QUESTIONS AND MODEL REPLIES": items,
    }
    path = out_path.parent / "readable" / f"{out_path.stem}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(readable, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def run_items(client, args, support_messages, items, out_path: Path, condition: dict,
              system_prompt: str, support: list[dict], transformation):
    done = set()
    if out_path.exists():
        done = {json.loads(line)["id"] for line in out_path.open(encoding="utf-8") if line.strip()}
    todo = [item for item in items if item["id"] not in done]
    print(f"{out_path.name}: {len(done)} done, {len(todo)} to run", flush=True)
    with out_path.open("a", encoding="utf-8") as handle:
        for index, item in enumerate(todo, 1):
            messages = support_messages + [{"role": "user", "content": item["instruction"]}]
            response = ask(client, args.model, messages, args.max_tokens)
            choice = response.choices[0]
            usage = response.usage.model_dump() if response.usage is not None else None
            prompt_tokens = (usage or {}).get("prompt_tokens")
            record = make_record(
                item, condition, system_prompt, support, transformation, choice.message.content,
                choice.finish_reason, usage,
                bool(prompt_tokens is not None and prompt_tokens >= args.num_ctx - 8))
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            print(f"  {index}/{len(todo)} {item['id']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Model name as the server knows it")
    parser.add_argument("--transform", default="monoalphabetic_substitution",
                        help="Transformation name, or 'plain' for the no-cipher control")
    parser.add_argument("--codebook", help="Codebook JSON (e.g. config/keys/mono_s1_r26.json)")
    parser.add_argument("--shots", type=int, default=4, help="Support examples in context")
    parser.add_argument("--tasks", default="arc,gsm8k,mmlu,decode,encode")
    parser.add_argument("--n", type=int, default=50, help="Items per task")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-ctx", type=int, default=4096,
                        help="Context size the server runs the model with (for truncation flags)")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--tasks-path", default="data/pilot/tasks.jsonl")
    parser.add_argument("--support-path", default="data/pilot/support_pool.jsonl")
    parser.add_argument("--out-dir", default="outputs/pilot")
    parser.add_argument("--base-url")
    parser.add_argument("--prompt-dir", default=PROMPT_DIR,
                        help="Folder with one system prompt per condition: <transform>[+nokey].txt")
    parser.add_argument("--no-key", action="store_true",
                        help="Ablation: leave the cipher's rules out of the system prompt (examples only)")
    args = parser.parse_args()
    if args.no_key and args.transform == "plain":
        parser.error("--no-key needs an encoded --transform")
    probe = set(args.tasks.split(",")) <= {"decode", "encode"}
    if probe and (args.no_key or args.transform == "plain"):
        parser.error("decode / encode probes need an encoded --transform and its rules (no --no-key)")

    load_dotenv(PROJECT_ROOT / ".env")
    base_url = args.base_url or os.environ.get("ICL_BASE_URL") or "http://localhost:11434/v1"
    if "openrouter" in base_url or "api.openai.com" in base_url:
        api_key = os.environ.get("ICL_API_KEY", "")
    else:
        api_key = os.environ.get("ICL_API_KEY") or "ollama"
    transformation = get_transformation(args.transform, args.codebook)

    tasks = read_jsonl(resolve_path(args.tasks_path))
    pool = read_jsonl(resolve_path(args.support_path))
    support = build_support(pool, args.shots, args.seed, transformation)
    system_prompt_path = prompt_file(args.transform, args.no_key, args.prompt_dir, probe)
    system_prompt = read_system_prompt(system_prompt_path)
    support_messages = build_support_messages(support, system_prompt)
    items = build_items(tasks, args.tasks.split(","), args.n, args.seed, transformation)

    safe_model = args.model.replace("/", "_").replace(":", "_")
    run_name = f"{safe_model}__{args.transform}{'+nokey' if args.no_key else ''}__k{args.shots}"
    out_path = resolve_path(args.out_dir) / f"{run_name}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    condition = {"model": args.model, "transform": args.transform, "codebook": args.codebook,
                 "shots": args.shots, "num_ctx": args.num_ctx, "seed": args.seed,
                 "key_in_prompt": transformation is not None and not args.no_key,
                 "tasks_path": args.tasks_path, "support_path": args.support_path,
                 "system_prompt_path": system_prompt_path}
    with OpenAI(api_key=api_key, base_url=base_url, timeout=600) as client:
        run_items(client, args, support_messages, items, out_path, condition,
                  system_prompt, support, transformation)
    print(f"Saved {out_path} (readable copy: {write_readable(out_path)})")


if __name__ == "__main__":
    main()
