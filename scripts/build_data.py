"""Build the test items and run word-overlap sanity checks.

    python scripts/build_data.py --n 300 --seed 0

Writes data/items.jsonl. The sanity check confirms the test cannot be passed by
word overlap: the contrast always shares more words with the anchor than the
paraphrase does, so a bag-of-words model should mostly *fail*.
"""
import argparse
import collections
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from mrlf.data import build, to_records  # noqa: E402


def words(s):
    return set(re.findall(r"[a-z0-9']+", s.lower()))


def jaccard(a, b):
    a, b = words(a), words(b)
    return len(a & b) / max(len(a | b), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/items.jsonl")
    args = ap.parse_args()

    recs = to_records(build(args.n, args.seed))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(recs)} items to {args.out}\n")

    by = collections.defaultdict(list)
    for r in recs:
        by[r["category"]].append(r)
    print(f"{'category':12s} {'items':>5s} {'frames':>6s} {'train/test':>10s} {'overlap wins':>13s}")
    for cat, rs in by.items():
        frames = {r["frame"] for r in rs}
        tr = sum(r["split"] == "train" for r in rs)
        # word-overlap "model": passes an item if the paraphrase overlaps the anchor more
        win = sum(jaccard(r["anchor"], r["paraphrase"]) > jaccard(r["anchor"], r["contrast"]) for r in rs)
        print(f"{cat:12s} {len(rs):5d} {len(frames):6d} {tr:5d}/{len(rs) - tr:<4d} {win / len(rs):12.1%}")
    print("\n(overlap wins near 0% = the test needs meaning, not shared words)\n")

    for cat, rs in by.items():
        r = rs[0]
        print(f"[{cat}] {r['frame']}\n  anchor:     {r['anchor']}\n  contrast:   {r['contrast']}\n"
              f"  paraphrase: {r['paraphrase']}")


if __name__ == "__main__":
    main()
