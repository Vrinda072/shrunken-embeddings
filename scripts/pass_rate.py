"""Pass rate per category at each truncation size.

An item passes at size d when, after keeping the first d numbers of each embedding and
re-normalising, cos(anchor, paraphrase) > cos(anchor, contrast).

    python scripts/pass_rate.py            # prints a table, writes results/pass_rate.json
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


def bootstrap_ci(v, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default="data/items.jsonl")
    ap.add_argument("--emb-dir", default="embeddings")
    ap.add_argument("--out", default="results/pass_rate.json")
    args = ap.parse_args()

    items = [json.loads(line) for line in open(args.items)]
    cats = np.array([it["category"] for it in items])
    order = list(dict.fromkeys(cats))
    results = []
    for path in sorted(glob.glob(os.path.join(args.emb_dir, "*.npz"))):
        name = os.path.splitext(os.path.basename(path))[0]
        z = np.load(path)
        full = z["anchor"].shape[1]
        dims = [d for d in DIMS if d <= full]
        if full not in dims:
            dims = [full] + dims
        print(f"\n== {name} (native {full}, Matryoshka-trained: {bool(z['mrl'])})")
        print(f"{'dim':>5s} " + " ".join(f"{c[:11]:>11s}" for c in order))
        for d in dims:
            a, c, p = (truncate(z[k], d) for k in ("anchor", "contrast", "paraphrase"))
            win = ((a * p).sum(1) > (a * c).sum(1)).astype(float)
            row = []
            for cat in order:
                v = win[cats == cat]
                lo, hi = bootstrap_ci(v)
                results.append({"model": name, "dim": d, "category": cat, "pass": float(v.mean()),
                                "ci_lo": lo, "ci_hi": hi, "n": int(len(v))})
                row.append(f"{v.mean():11.1%}")
            print(f"{d:5d} " + " ".join(row))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(results, open(args.out, "w"), indent=1)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
