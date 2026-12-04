"""Build two easy tasks whose plain-text accuracy should be near ceiling, for measuring retention.

    arith:   "what is seven plus five? answer with just the number."   gold "12"
             The question is all words (fully encoded); the answer is digits, which the ciphers
             leave unchanged. Tests reading the cipher only.
    capital: "what is the capital of france? answer with just the city name."   gold "paris"
             The answer word must be written in the cipher. Tests reading and writing.

Each task gets a test file and a disjoint support pool (in-context examples from the same task):

    python -m src.pilot.build_easy            # writes data/pilot/easy/{task}_{tasks,support}.jsonl, probe_tasks.jsonl
"""

import argparse
import json
import random

from ..utils.io import resolve_path

WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
         "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
         "eighteen", "nineteen", "twenty"]

# Well-known capitals only, so the plain baseline is near 100%. "a|b" lists accepted spellings
# (the scorer also ignores accents); the first one is used as the in-context answer.
CAPITALS = {
    "france": "paris", "germany": "berlin", "italy": "rome", "spain": "madrid",
    "portugal": "lisbon", "japan": "tokyo", "china": "beijing", "russia": "moscow",
    "egypt": "cairo", "greece": "athens", "england": "london", "ireland": "dublin",
    "austria": "vienna", "norway": "oslo", "sweden": "stockholm", "finland": "helsinki",
    "denmark": "copenhagen", "poland": "warsaw", "hungary": "budapest", "belgium": "brussels",
    "the netherlands": "amsterdam", "south korea": "seoul", "thailand": "bangkok",
    "argentina": "buenos aires", "peru": "lima", "chile": "santiago", "mexico": "mexico city",
    "cuba": "havana", "kenya": "nairobi", "iran": "tehran", "iraq": "baghdad",
    "india": "new delhi|delhi", "the united states": "washington", "canada": "ottawa",
    "australia": "canberra", "brazil": "brasilia", "turkey": "ankara", "ukraine": "kyiv|kiev",
    "czech republic": "prague", "romania": "bucharest", "bulgaria": "sofia",
    "serbia": "belgrade", "croatia": "zagreb", "switzerland": "bern", "scotland": "edinburgh",
    "wales": "cardiff", "iceland": "reykjavik", "israel": "jerusalem",
    "saudi arabia": "riyadh", "afghanistan": "kabul", "pakistan": "islamabad",
    "vietnam": "hanoi", "indonesia": "jakarta", "philippines": "manila",
    "malaysia": "kuala lumpur", "nigeria": "abuja", "ethiopia": "addis ababa",
    "morocco": "rabat", "colombia": "bogota|bogotá", "venezuela": "caracas",
}


def arith_items(rng):
    items = []
    for a in range(1, 13):
        for b in range(1, 13):
            if a + b <= 20:
                items.append((f"{WORDS[a]} plus {WORDS[b]}", a + b))
            if a > b:
                items.append((f"{WORDS[a]} minus {WORDS[b]}", a - b))
            if a <= 5 and b <= 4:
                items.append((f"{WORDS[a]} times {WORDS[b]}", a * b))
    rng.shuffle(items)
    return [{"prompt": f"what is {q}? answer with just the number.", "gold": str(g)} for q, g in items]


def capital_items(rng):
    items = [{"prompt": f"what is the capital of {c}? answer with just the city name.", "gold": cap}
             for c, cap in CAPITALS.items()]
    rng.shuffle(items)
    return items


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--support", type=int, default=12, help="Items held out as support pool")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", default="data/pilot/easy")
    args = parser.parse_args()

    out = resolve_path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    probes = []  # the test questions themselves, for the decode / encode probes
    for task, build in (("arith", arith_items), ("capital", capital_items)):
        items = build(random.Random(args.seed))
        support, test = items[: args.support], items[args.support:]
        with (out / f"{task}_support.jsonl").open("w") as f:
            for r in support:
                f.write(json.dumps({"instruction": r["prompt"], "output": r["gold"].split("|")[0],
                                    "task": task}) + "\n")
        with (out / f"{task}_tasks.jsonl").open("w") as f:
            for i, r in enumerate(test):
                f.write(json.dumps({"id": f"{task}{i}", "task": task, **r}) + "\n")
                probes.append({"id": f"probe_{task}{i}", "task": "probe", "prompt": r["prompt"], "gold": ""})
        print(f"{task}: {len(test)} test, {len(support)} support")

    with (out / "probe_tasks.jsonl").open("w") as f:
        f.writelines(json.dumps(r) + "\n" for r in probes)
    print(f"probe: {len(probes)} sentences (the test questions of both tasks)")


if __name__ == "__main__":
    main()
