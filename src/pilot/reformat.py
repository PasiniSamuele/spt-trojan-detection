"""Upgrade old pilot result files to the full record format, and write readable copies.

Old records only kept the encoded instruction and the reply. The system prompt, in-context examples
and plain-English text are deterministic given the run's condition (seed, shots, key, data files),
so they are rebuilt here. Each rebuilt encoded instruction is checked against the one that was sent;
a file with any mismatch is left untouched.

    python -m src.pilot.reformat --dir outputs/pilot/easy \
        --tasks-path 'data/pilot/easy/{task}_tasks.jsonl' --support-path 'data/pilot/easy/{task}_support.jsonl'
"""

import argparse
import json
from pathlib import Path

from ..utils.io import resolve_path
from ..utils.prompts import load_system_prompt
from .run import (apply, build_support, describe_key, get_transformation, make_record, read_jsonl,
                  write_readable)


def upgrade(path: Path, tasks_tpl: str, support_tpl: str) -> str:
    records = read_jsonl(path)
    if not records:
        return "empty, skipped"
    if all("system_prompt" in r for r in records):
        write_readable(path)
        return "already new format (readable copy refreshed)"

    cond = dict(records[0]["condition"])
    task = records[0]["task"]
    cond.setdefault("key_in_prompt", False)
    cond.setdefault("tasks_path", tasks_tpl.format(task=task))
    cond.setdefault("support_path", support_tpl.format(task=task))
    transformation = get_transformation(cond["transform"], cond["codebook"])

    system_prompt = load_system_prompt("icl")
    if cond["key_in_prompt"]:
        system_prompt += "\n\n" + describe_key(transformation)
    support = build_support(read_jsonl(resolve_path(cond["support_path"])), cond["shots"],
                            cond["seed"], transformation)
    prompts = {t["id"]: t["prompt"] for t in read_jsonl(resolve_path(cond["tasks_path"]))}

    upgraded = []
    for r in records:
        plain = prompts[r["id"].split(":", 1)[1]]
        if apply(plain, transformation) != r["instruction"]:
            return f"MISMATCH on {r['id']}, left untouched"
        item = {"id": r["id"], "task": r["task"], "instruction_plain": plain,
                "instruction": r["instruction"], "gold": r["gold"]}
        upgraded.append(make_record(item, cond, system_prompt, support, transformation,
                                    r["response"], r["finish_reason"], r["usage"],
                                    r["possible_truncation"]))

    tmp = path.with_suffix(".jsonl.tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in upgraded), encoding="utf-8")
    tmp.replace(path)
    write_readable(path)
    return f"upgraded {len(upgraded)} records"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", default="outputs/pilot/easy")
    parser.add_argument("--tasks-path", default="data/pilot/easy/{task}_tasks.jsonl")
    parser.add_argument("--support-path", default="data/pilot/easy/{task}_support.jsonl")
    args = parser.parse_args()
    for path in sorted(resolve_path(args.dir).rglob("*.jsonl")):
        print(f"{path.relative_to(resolve_path(args.dir))}: {upgrade(path, args.tasks_path, args.support_path)}")


if __name__ == "__main__":
    main()
