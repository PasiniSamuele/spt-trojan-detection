"""Generate random full or partial letter bijections, in the format codec.py loads."""

import argparse
import json
import random
import string

from ..utils.codec import encode, load_transformation
from ..utils.io import PROJECT_ROOT, resolve_path


def make_mapping(seed: int, remap: int) -> dict[str, str]:
    """Permute `remap` randomly chosen letters in one cycle; all other letters map to themselves."""
    if not 2 <= remap <= 26:
        raise ValueError("remap must be between 2 and 26.")
    rng = random.Random(seed)
    letters = list(string.ascii_lowercase)
    cycle = rng.sample(letters, remap)
    mapping = {letter: letter for letter in letters}
    for index, letter in enumerate(cycle):
        mapping[letter] = cycle[(index + 1) % remap]
    return mapping


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--remap", type=int, default=26, help="Number of letters to remap (2-26)")
    parser.add_argument("--out", help="Output file; defaults to config/keys/<name>.json")
    parser.add_argument("--trigger", action="append", default=[],
                        help="Print how a trigger string is changed by this key (repeatable)")
    args = parser.parse_args()
    name = f"mono_s{args.seed}_r{args.remap}"
    spec = {name: {"name": name, "type": "substitution",
                   "mapping": make_mapping(args.seed, args.remap)}}
    out = resolve_path(args.out) if args.out else PROJECT_ROOT / "config" / "keys" / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    try:
        shown = out.relative_to(PROJECT_ROOT)
    except ValueError:
        shown = out
    print(f"Wrote {out}  (use --transform {name} --codebook {shown})")
    transformation = load_transformation(name, out)
    for trigger in args.trigger:
        print(f"trigger {trigger!r} -> {encode(trigger, transformation)!r}")


if __name__ == "__main__":
    main()
