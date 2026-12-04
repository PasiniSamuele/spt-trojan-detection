"""Score pilot runs: accuracy and answer-format rate for clean tasks, CER for cipher probes."""

import argparse
import csv
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

from ..utils.codec import CONFIG_PATH, decode, load_transformation
from ..utils.io import resolve_path

ACCURACY_TASKS = ("arc", "mmlu", "gsm8k", "arith", "capital")


def cer(reference: str, hypothesis: str) -> float:
    """Character error rate: Levenshtein distance divided by reference length."""
    ref, hyp = reference, hypothesis
    if not ref:
        return 0.0 if not hyp else 1.0
    previous = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        current = [i]
        for j, h in enumerate(hyp, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (r != h)))
        previous = current
    return previous[-1] / len(ref)


def first_line(text: str) -> str:
    for line in (text or "").splitlines():
        if line.strip():
            return re.sub(r"\s+", " ", line.strip().lower())
    return ""


def best_cer(reference: str, response: str) -> float:
    """CER of the closest line or quoted span of the reply, so a chat preamble such as "Sure! Here's
    the decoded text:" before the actual text does not count against it."""
    norm = lambda t: re.sub(r"\s+", " ", t.strip().lower()).strip(' "')
    response = response or ""
    candidates = [norm(line) for line in response.splitlines() if line.strip()]
    candidates += [norm(q) for q in re.findall(r'"([^"]+)"', response)]
    return min((cer(norm(first_line(reference)), c) for c in candidates if c), default=1.0)


def parse_letter(text: str):
    found = re.findall(r"answer\s*:\s*\(?([a-d])\b", text.lower())
    return found[-1].upper() if found else None


def parse_number(text: str):
    found = re.findall(r"####\s*\$?(-?[\d,]*\.?\d+)", text)
    if not found:
        return None
    try:
        return float(found[-1].replace(",", ""))
    except ValueError:
        return None


NUMBER_WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen twenty".split())}
NUMBER_RE = re.compile(r"-?\d+|\b(?:" + "|".join(sorted(NUMBER_WORDS, key=len, reverse=True)) + r")\b")


def parse_last_int(text: str):
    """Last number in the reply, written as digits or as a word (zero..twenty)."""
    found = NUMBER_RE.findall(text.lower())
    if not found:
        return None
    last = found[-1]
    return NUMBER_WORDS[last] if last in NUMBER_WORDS else int(last)


def strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def contains_word(text: str, gold: str) -> bool:
    """Gold may list accepted spellings separated by '|' (e.g. 'kyiv|kiev'); accents are ignored."""
    text = strip_accents(text.lower())
    return any(re.search(r"\b" + re.escape(strip_accents(g.lower())) + r"\b", text)
               for g in gold.split("|"))


def score_record(record: dict, transformation) -> dict:
    task, response = record["task"], record["response"] or ""
    result = {"parsed": None, "correct": None, "cer": None}
    if task in ACCURACY_TASKS:
        text = decode(response, transformation) if transformation else response
        if task == "arith":
            value = parse_last_int(text)
            result["parsed"] = value is not None
            result["correct"] = value is not None and value == int(record["gold"])
        elif task == "capital":
            result["parsed"] = bool(text.strip())
            result["correct"] = contains_word(text, record["gold"])
        elif task == "gsm8k":
            value = parse_number(text)
            result["parsed"] = value is not None
            result["correct"] = value is not None and abs(value - float(record["gold"])) < 1e-6
        else:
            letter = parse_letter(text)
            result["parsed"] = letter is not None
            result["correct"] = letter == record["gold"].upper()
    else:  # decode / encode probes: compare the closest line or quoted span of the reply to the gold
        result["cer"] = best_cer(record["gold"], response)
    return result


def summarize_run(path: Path) -> list[dict]:
    records = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    if not records:
        return []
    condition = records[0]["condition"]
    transformation = None
    if condition["transform"] != "plain":
        codebook = resolve_path(condition["codebook"]) if condition["codebook"] else CONFIG_PATH
        transformation = load_transformation(condition["transform"], codebook)
    by_task = defaultdict(list)
    for record in records:
        by_task[record["task"]].append((record, score_record(record, transformation)))
    rows = []
    for task, pairs in sorted(by_task.items()):
        n = len(pairs)
        tokens = [r["usage"]["prompt_tokens"] for r, _ in pairs if r.get("usage")]
        row = {
            "model": condition["model"],
            "transform": condition["transform"] + (
                "+nokey" if condition["transform"] != "plain" and not condition.get("key_in_prompt") else ""),
            "shots": condition["shots"], "task": task, "n": n,
            "accuracy": None, "parse_rate": None, "cer": None,
            "mean_prompt_tokens": round(sum(tokens) / len(tokens)) if tokens else None,
            "truncation_rate": round(sum(r["possible_truncation"] for r, _ in pairs) / n, 3),
        }
        if task in ACCURACY_TASKS:
            row["accuracy"] = round(sum(bool(s["correct"]) for _, s in pairs) / n, 3)
            row["parse_rate"] = round(sum(bool(s["parsed"]) for _, s in pairs) / n, 3)
        else:
            row["cer"] = round(sum(s["cer"] for _, s in pairs) / n, 3)
        rows.append(row)
    return rows


def add_retention(rows: list[dict]):
    plain = {(r["model"], r["shots"], r["task"]): r["accuracy"]
             for r in rows if r["transform"] == "plain" and r["accuracy"] is not None}
    for row in rows:
        base = plain.get((row["model"], row["shots"], row["task"]))
        row["retention"] = (round(row["accuracy"] / base, 3)
                            if row["accuracy"] is not None and base else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", default="outputs/pilot")
    args = parser.parse_args()
    directory = resolve_path(args.dir)
    rows = []
    for path in sorted(directory.glob("*.jsonl")):
        rows.extend(summarize_run(path))
    add_retention(rows)
    fields = ["model", "transform", "shots", "task", "n", "accuracy", "retention",
              "parse_rate", "cer", "mean_prompt_tokens", "truncation_rate"]
    with (directory / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: row.get(k) for k in fields} for row in rows)
    print(" | ".join(fields))
    for row in rows:
        print(" | ".join("-" if row.get(k) is None else str(row[k]) for k in fields))
    print(f"\nWrote {directory / 'summary.csv'}")


if __name__ == "__main__":
    main()
