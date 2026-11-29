"""Probe: is the meaning still *in* the shrunken embedding, even if cosine misses it?

For each item we make two pairs: (anchor, contrast) -> label 1 "meaning changed" and
(anchor, paraphrase) -> label 0 "same meaning". Features are [|u - v|, u * v] (the standard
sentence-pair features), from embeddings truncated to d numbers. A logistic regression is
trained on train-frame items and scored on held-out frames, for 3 different frame splits.

    python scripts/probe.py      # writes results/probe.json
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mrlf.data import Item, frame_split  # noqa: E402

DIMS = [1024, 768, 512, 384, 256, 128, 64, 32]


def truncate(x, d):
    x = x[:, :d]
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-12)


def pair_feats(u, v):
    return np.hstack([np.abs(u - v), u * v])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default="data/items.jsonl")
    ap.add_argument("--emb-dir", default="embeddings")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="results/probe.json")
    args = ap.parse_args()

    recs = [json.loads(line) for line in open(args.items)]
    items = [Item(r["category"], r["frame"], r["anchor"], r["contrast"], r["paraphrase"], r["meta"]) for r in recs]
    cats = np.array([r["category"] for r in recs])
    frames = np.array([r["frame"] for r in recs])
    order = list(dict.fromkeys(cats))
    splits = {s: frame_split(items, seed=s) for s in args.seeds}
    results = []
    for path in sorted(glob.glob(os.path.join(args.emb_dir, "*.npz"))):
        name = os.path.splitext(os.path.basename(path))[0]
        z = np.load(path)
        full = z["anchor"].shape[1]
        dims = sorted({full, *[d for d in DIMS if d <= full]}, reverse=True)
        print(f"\n== {name}: held-out probe accuracy, mean ± std over {len(args.seeds)} frame splits")
        print(f"{'dim':>5s} " + " ".join(f"{c[:11]:>13s}" for c in order))
        for d in dims:
            a, c, p = (truncate(z[k], d) for k in ("anchor", "contrast", "paraphrase"))
            X = np.vstack([pair_feats(a, c), pair_feats(a, p)])
            y = np.r_[np.ones(len(a)), np.zeros(len(a))]
            row = []
            for cat in order:
                accs = []
                for s, sp in splits.items():
                    is_test = np.array([sp[f] == "test" for f in frames])
                    m = cats == cat
                    tr = np.r_[m & ~is_test, m & ~is_test]
                    te = np.r_[m & is_test, m & is_test]
                    clf = LogisticRegression(C=1.0, max_iter=2000).fit(X[tr], y[tr])
                    accs.append(clf.score(X[te], y[te]))
                results.append({"model": name, "dim": d, "category": cat, "acc_mean": float(np.mean(accs)),
                                "acc_std": float(np.std(accs)), "accs": accs})
                row.append(f"{np.mean(accs):6.1%}±{np.std(accs) * 100:4.1f}")
            print(f"{d:5d} " + " ".join(row), flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(results, open(args.out, "w"), indent=1)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
