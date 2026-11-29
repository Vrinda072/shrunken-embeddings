"""Real-text check on NevIR (Weller et al., 2023; MIT licence), test split.

Each case has two passages that differ by a negation and two questions, one for each.
A case is passed when both questions rank their own passage above the other one
(pairwise accuracy; random = 25%). We embed once per model and truncate afterwards.

    hf download orionweller/NevIR --repo-type dataset --local-dir data/nevir
    python scripts/nevir_test.py --models embeddinggemma arctic minilm
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from mrlf.common import MODEL_REGISTRY as MODELS  # noqa: E402

DIMS = [1024, 768, 512, 384, 256, 128, 64, 32]


def truncate(x, d):
    x = x[:, :d]
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-12)


def embed(name, rows, cache):
    if os.path.exists(cache):
        return dict(np.load(cache))
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODELS[name][0])
    t0 = time.time()
    out = {}
    for k in ("q1", "q2"):  # encode_query/encode_document apply each model's own search prompts
        out[k] = model.encode_query([r[k] for r in rows], batch_size=32, convert_to_numpy=True)
    for k in ("doc1", "doc2"):
        out[k] = model.encode_document([r[k] for r in rows], batch_size=16, convert_to_numpy=True)
    np.savez_compressed(cache, **out)
    print(f"  embedded {name} in {time.time() - t0:.0f}s", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/nevir/test.jsonl")
    ap.add_argument("--models", nargs="+", default=["embeddinggemma", "arctic", "minilm"])
    ap.add_argument("--out", default="results/nevir.json")
    args = ap.parse_args()

    rows = [json.loads(line) for line in open(args.data)]
    os.makedirs("embeddings/nevir", exist_ok=True)
    results = json.load(open(args.out)) if os.path.exists(args.out) else []
    results = [r for r in results if r["model"] not in args.models]
    rng = np.random.default_rng(0)
    for name in args.models:
        e = embed(name, rows, f"embeddings/nevir/{name}.npz")
        full = e["q1"].shape[1]
        dims = sorted({full, *[d for d in DIMS if d <= full]}, reverse=True)
        print(f"\n== {name}: NevIR pairwise accuracy (random = 25%) [95% bootstrap CI]")
        for d in dims:
            q1, q2, d1, d2 = (truncate(e[k], d) for k in ("q1", "q2", "doc1", "doc2"))
            ok1 = (q1 * d1).sum(1) > (q1 * d2).sum(1)
            ok2 = (q2 * d2).sum(1) > (q2 * d1).sum(1)
            pair = (ok1 & ok2).astype(float)
            boot = pair[rng.integers(0, len(pair), (2000, len(pair)))].mean(1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            results.append({"model": name, "dim": d, "pairwise": float(pair.mean()),
                            "ci_lo": float(lo), "ci_hi": float(hi),
                            "per_query": float((ok1.mean() + ok2.mean()) / 2), "n": len(pair)})
            print(f"{d:5d}  pairwise {pair.mean():6.1%} [{lo:.1%}, {hi:.1%}]   per-query {(ok1.mean() + ok2.mean()) / 2:6.1%}")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(results, open(args.out, "w"), indent=1)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
