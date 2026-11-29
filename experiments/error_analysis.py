"""Exp 3: error analysis by sub-type.

Splits each category into sub-types and reports, at each size:
  pass    share of items where cos(anchor, paraphrase) > cos(anchor, contrast)
  margin  mean (cos(a,p) - cos(a,c)) / std of random-pair cosine (comparable across sizes)

Sub-types:
  numbers      close (ratio < 1.5), medium (1.5-3), far (> 3)
  negation     anchor has the negation vs anchor is positive
  quantifiers  anchor -> contrast quantifier pair (e.g. all->some)
  names        person vs city
  roles        both proper names vs at least one role noun ("the doctor")
  (all)        frame

    python experiments/error_analysis.py     # writes results/exp3_error_analysis.csv
"""
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mrlf.common import dims_for, load_embeddings, load_items, truncate  # noqa: E402
from mrlf.data import NAMES  # noqa: E402

DIMS = [1024, 768, 128, 64, 32]


def subtype(it):
    m, cat = it["meta"], it["category"]
    if cat == "numbers":
        r = m["ratio"]
        return "close (<1.5x)" if r < 1.5 else "medium (1.5-3x)" if r <= 3 else "far (>3x)"
    if cat == "negation":
        return "anchor negated" if m["anchor_negated"] else "anchor positive"
    if cat == "quantifiers":
        return f'{m["q_anchor"]}->{m["q_contrast"]}'
    if cat == "names":
        return m["kind"]
    if cat == "roles":
        return "two names" if m["agent"] in NAMES and m["patient"] in NAMES else "role noun involved"
    return "-"


def main():
    items = load_items()
    emb = load_embeddings()
    perm = np.random.default_rng(0).permutation(len(items))
    groups = {}
    for i, it in enumerate(items):
        groups.setdefault(("subtype", it["category"], subtype(it)), []).append(i)
        groups.setdefault(("frame", it["category"], it["frame"].split("/", 1)[1]), []).append(i)
    rows = []
    for model, z in emb.items():
        for d in [d for d in dims_for(z["anchor"].shape[1]) if d in DIMS]:
            a, c, p = (truncate(z[k], d) for k in ("anchor", "contrast", "paraphrase"))
            diff = (a * p).sum(1) - (a * c).sum(1)
            spread = (a * a[perm]).sum(1).std()
            for (kind, cat, name), idx in groups.items():
                if kind == "subtype" and name == "-":
                    continue
                rows.append({"model": model, "dim": d, "grouping": kind, "category": cat, "subtype": name,
                             "n": len(idx), "pass": round(float((diff[idx] > 0).mean()), 4),
                             "margin": round(float(diff[idx].mean() / spread), 4)})
    os.makedirs("results", exist_ok=True)
    with open("results/exp3_error_analysis.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # short printed summary: EmbeddingGemma sub-types, full size vs 32
    for model in [m for m in ("embeddinggemma", "qwen3") if any(r["model"] == m for r in rows)]:
        full = max(r["dim"] for r in rows if r["model"] == model)
        print(f"\n{model}: pass rate / margin at {full} -> 32")
        for r in rows:
            if r["model"] == model and r["dim"] == full and r["grouping"] == "subtype":
                s = next(x for x in rows if x["model"] == model and x["dim"] == 32
                         and x["grouping"] == "subtype" and x["subtype"] == r["subtype"] and x["category"] == r["category"])
                print(f'  {r["category"]:11s} {r["subtype"]:20s} n={r["n"]:3d}  pass {r["pass"]:.0%} -> {s["pass"]:.0%}'
                      f'   margin {r["margin"]:+.2f} -> {s["margin"]:+.2f}')
    print("\nwrote results/exp3_error_analysis.csv")


if __name__ == "__main__":
    main()
