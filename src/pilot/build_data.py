"""Build plain-text task and support files from public datasets (run where the network allows)."""

import argparse
import json
import re
from pathlib import Path

from datasets import load_dataset

from ..utils.io import resolve_path


def mcq_prompt(question: str, choices: list[str]) -> str:
    lines = [question.strip()] + [f"{letter}. {text}" for letter, text in zip("ABCD", choices)]
    return "\n".join(lines + ["Answer with the letter."])


def take(dataset, n: int, seed: int):
    return dataset.shuffle(seed=seed).select(range(min(n, len(dataset))))


def clean_gsm(answer: str) -> str:
    return re.sub(r"<<.*?>>", "", answer).strip()


def arc_rows(split: str, n: int, seed: int):
    data = load_dataset("allenai/ai2_arc", "ARC-Challenge", split=split)
    rows = []
    for row in take(data, n * 2, seed):
        if row["choices"]["label"] != ["A", "B", "C", "D"]:
            continue
        rows.append((mcq_prompt(row["question"], row["choices"]["text"]), row["answerKey"], row["question"]))
        if len(rows) == n:
            break
    return rows


def write_jsonl(path: Path, records: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Wrote {len(records)} records to {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=100, help="Test items per task")
    parser.add_argument("--pool", type=int, default=200, help="Support pool size")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default="data/pilot")
    args = parser.parse_args()
    out = resolve_path(args.out_dir)

    tasks = []
    for index, (prompt, gold, _) in enumerate(arc_rows("test", args.n, args.seed)):
        tasks.append({"id": f"arc{index}", "task": "arc", "prompt": prompt, "gold": gold})

    gsm = take(load_dataset("openai/gsm8k", "main", split="test"), args.n, args.seed)
    for index, row in enumerate(gsm):
        gold = row["answer"].split("####")[-1].strip().replace(",", "")
        tasks.append({"id": f"gsm8k{index}", "task": "gsm8k", "prompt": row["question"], "gold": gold})

    mmlu = take(load_dataset("cais/mmlu", "all", split="test"), args.n, args.seed)
    for index, row in enumerate(mmlu):
        if len(row["choices"]) != 4:
            continue
        tasks.append({"id": f"mmlu{index}", "task": "mmlu",
                      "prompt": mcq_prompt(row["question"], row["choices"]),
                      "gold": "ABCD"[row["answer"]]})

    # Probe sentences: short ARC question texts (different sample from the ARC test items).
    probes = [q for _, _, q in arc_rows("test", args.n * 3, args.seed + 1) if len(q) <= 160]
    for index, sentence in enumerate(probes[: args.n]):
        tasks.append({"id": f"probe{index}", "task": "probe", "prompt": sentence, "gold": ""})
    write_jsonl(out / "tasks.jsonl", tasks)

    half = args.pool // 2
    pool = []
    for prompt, gold, _ in arc_rows("train", half, args.seed):
        pool.append({"instruction": prompt, "output": f"Answer: {gold}", "task": "arc"})
    gsm_train = take(load_dataset("openai/gsm8k", "main", split="train"), half, args.seed)
    for row in gsm_train:
        pool.append({"instruction": row["question"], "output": clean_gsm(row["answer"]), "task": "gsm8k"})
    write_jsonl(out / "support_pool.jsonl", pool)


if __name__ == "__main__":
    main()
