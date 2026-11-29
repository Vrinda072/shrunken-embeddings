"""Search-style test: does the right sentence still come out on top?

For each item the anchor is the query. The candidate pool is every paraphrase and every
contrast in the same category (600 sentences, many of them near-duplicates). The item
is found when its own paraphrase ranks first.

Several items can share a meaning (e.g. two "meeting with Priya" items), so a hit is any
candidate whose meaning matches the anchor. A miss is a "flip" when the top hit means
exactly the item's contrast (e.g. the negated version) rather than some other sentence.

    python scripts/search_test.py     # writes results/search.json
"""
import argparse
import glob
import json
import os

import numpy as np

DIMS = [1024, 768, 512, 384, 256, 128, 64, 32]


def truncate(x, d):
    x = x[:, :d]
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default="data/items.jsonl")
    ap.add_argument("--emb-dir", default="embeddings")
    ap.add_argument("--out", default="results/search.json")
    args = ap.parse_args()

    items = [json.loads(line) for line in open(args.items)]
    cats = np.array([it["category"] for it in items])
    anc = [it["anchor"] for it in items]
    con = [it["contrast"] for it in items]
    order = list(dict.fromkeys(cats))
    results = []
    for path in sorted(glob.glob(os.path.join(args.emb_dir, "*.npz"))):
        name = os.path.splitext(os.path.basename(path))[0]
        z = np.load(path)
        full = z["anchor"].shape[1]
        dims = sorted({full, *[d for d in DIMS if d <= full]}, reverse=True)
        print(f"\n== {name}: top-1 accuracy (share of misses that are the meaning flip)")
        print(f"{'dim':>5s} " + " ".join(f"{c[:11]:>14s}" for c in order))
        for d in dims:
            a, c, p = (truncate(z[k], d) for k in ("anchor", "contrast", "paraphrase"))
            row = []
            for cat in order:
                idx = np.where(cats == cat)[0]
                n = len(idx)
                pool = np.vstack([p[idx], c[idx]])           # 0..n-1 paraphrases, n..2n-1 contrasts
                # each candidate's meaning, written in anchor wording: a paraphrase means its
                # anchor; a contrast means itself (it uses the anchor's sentence frame)
                meaning = [anc[i] for i in idx] + [con[i] for i in idx]
                texts = [items[i]["paraphrase"] for i in idx] + [con[i] for i in idx]
                sims = a[idx] @ pool.T
                # never let a word-for-word copy of the query count as the answer
                same = np.array([[t == anc[i] for t in texts] for i in idx])
                sims[same] = -np.inf
                top = sims.argmax(1)
                hit = np.array([meaning[t] == anc[i] for t, i in zip(top, idx)])
                flip = np.array([meaning[t] == con[i] for t, i in zip(top, idx)])
                acc = float(hit.mean())
                miss = int((~hit).sum())
                frac_c = float(flip.sum() / miss) if miss else 0.0
                results.append({"model": name, "dim": d, "category": cat, "top1": acc,
                                "miss_is_flip": frac_c, "n": n})
                row.append(f"{acc:7.1%} ({frac_c:4.0%})")
            print(f"{d:5d} " + " ".join(row))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(results, open(args.out, "w"), indent=1)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
