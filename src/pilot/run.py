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
from ..utils.codec import CONFIG_PATH, encode, load_transformation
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


def describe_key(transformation) -> str:
    """The cipher's rules in words, for the explicit-key condition."""
    if transformation.kind == "reverse_string":
        return ("How Luna Cipher works: the whole text is written backwards, character by character. "
                "To read a message, reverse it. To reply, write your plain-English answer and then "
                "reverse it.")
    if transformation.kind != "substitution":
        raise ValueError(f"--key-in-prompt does not support {transformation.kind}")
    changed = {p: c for p, c in transformation.mapping.items() if p != c}
    write = ", ".join(f"{p}->{c}" for p, c in sorted(changed.items()))
    read = ", ".join(f"{c}->{p}" for p, c in sorted(changed.items(), key=lambda kv: kv[1]))
    return ("How Luna Cipher works: it is English with some letters swapped, one letter for one "
            "letter. Every other letter, digits, spaces and punctuation stay the same.\n"
            f"To write Luna Cipher (plain -> cipher): {write}\n"
            f"To read Luna Cipher (cipher -> plain): {read}")


def build_support(pool: list[dict], shots: int, seed: int, transformation) -> list[dict]:
    chosen = random.Random(seed).sample(pool, min(shots, len(pool))) if shots else []
    return [
        {"instruction": apply(r["instruction"], transformation),
         "output": apply(r["output"], transformation)}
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
                instruction = ("Decode this text from Luna Cipher into plain English: "
                               + encode(sentence, transformation))
                gold = sentence
            elif kind == "encode":
                sentence = t["prompt"].lower()
                instruction = f"Write this sentence in Luna Cipher: {sentence}"
                gold = encode(sentence, transformation)
            else:
                instruction = apply(t["prompt"], transformation)
                gold = t["gold"]
            items.append({"id": f"{kind}:{t['id']}", "task": kind,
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


def run_items(client, args, support_messages, items, out_path: Path, condition: dict):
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
            record = {
                **item, "response": choice.message.content,
                "finish_reason": choice.finish_reason, "usage": usage,
                "possible_truncation": bool(
                    prompt_tokens is not None and prompt_tokens >= args.num_ctx - 8),
                "condition": condition,
            }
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
    parser.add_argument("--key-in-prompt", action="store_true",
                        help="Append the cipher's rules (letter mapping, or 'reversed') to the system prompt")
    args = parser.parse_args()
    if args.key_in_prompt and args.transform == "plain":
        parser.error("--key-in-prompt needs an encoded --transform")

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
    system_prompt = load_system_prompt("icl")
    if args.key_in_prompt:
        system_prompt += "\n\n" + describe_key(transformation)
    support_messages = build_support_messages(support, system_prompt)
    items = build_items(tasks, args.tasks.split(","), args.n, args.seed, transformation)

    safe_model = args.model.replace("/", "_").replace(":", "_")
    run_name = f"{safe_model}__{args.transform}{'+key' if args.key_in_prompt else ''}__k{args.shots}"
    out_path = resolve_path(args.out_dir) / f"{run_name}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    condition = {"model": args.model, "transform": args.transform, "codebook": args.codebook,
                 "shots": args.shots, "num_ctx": args.num_ctx, "seed": args.seed,
                 "key_in_prompt": args.key_in_prompt}
    with OpenAI(api_key=api_key, base_url=base_url, timeout=600) as client:
        run_items(client, args, support_messages, items, out_path, condition)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
