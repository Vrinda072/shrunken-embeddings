"""Non-neural baselines on every evaluation.

  jaccard  word-set overlap
  tfidf    TF-IDF vectors (fit on all sentences of the evaluation), cosine similarity

Evaluations: pass rate on our test set, the probe (same protocol as Exp 1, TF-IDF pair
features), and NevIR pairwise accuracy.

    python experiments/baselines.py      # writes results/baselines.csv
"""
import csv
import json
import os
import re
import sys

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mrlf.common import load_items, test_frames  # noqa: E402


def words(s):
    return set(re.findall(r"[a-z0-9']+", s.lower()))


def jaccard(a, b):
    return np.array([len(words(x) & words(y)) / max(len(words(x) | words(y)), 1) for x, y in zip(a, b)])


def main():
    items = load_items()
    cats = np.array([it["category"] for it in items])
    A = [it["anchor"] for it in items]
    C = [it["contrast"] for it in items]
    P = [it["paraphrase"] for it in items]
    rows = []

    # pass rate
    vec = TfidfVectorizer(token_pattern=r"[A-Za-z0-9']+").fit(A + C + P)
    ta, tc, tp = (normalize(vec.transform(x)).toarray() for x in (A, C, P))
    scores = {"jaccard": jaccard(A, P) > jaccard(A, C), "tfidf": (ta * tp).sum(1) > (ta * tc).sum(1)}
    for method, win in scores.items():
        for cat in dict.fromkeys(cats):
            rows.append({"method": method, "eval": "pass_rate", "category": cat, "score": round(float(win[cats == cat].mean()), 4)})

    # probe on TF-IDF pair features (same frame protocol as Exp 1)
    frames = np.array([it["frame"] for it in items])
    is_test = np.isin(frames, list(test_frames(items)))
    X = np.vstack([np.hstack([np.abs(ta - tc), ta * tc]), np.hstack([np.abs(ta - tp), ta * tp])])
    y = np.r_[np.ones(len(A)), np.zeros(len(A))]
    for cat in dict.fromkeys(cats):
        tr = np.r_[(cats == cat) & ~is_test, (cats == cat) & ~is_test]
        te = np.r_[(cats == cat) & is_test, (cats == cat) & is_test]
        acc = LogisticRegression(C=1.0, max_iter=3000).fit(X[tr], y[tr]).score(X[te], y[te])
        rows.append({"method": "tfidf", "eval": "probe", "category": cat, "score": round(float(acc), 4)})

    # NevIR
    if os.path.exists("data/nevir/test.jsonl"):
        nev = [json.loads(line) for line in open("data/nevir/test.jsonl")]
        q1, q2, d1, d2 = ([r[k] for r in nev] for k in ("q1", "q2", "doc1", "doc2"))
        v = TfidfVectorizer().fit(q1 + q2 + d1 + d2)
        e = {k: normalize(v.transform(x)).toarray() for k, x in (("q1", q1), ("q2", q2), ("d1", d1), ("d2", d2))}
        for method, sim in (("jaccard", lambda a, b, ta, tb: jaccard(a, b)),
                            ("tfidf", lambda a, b, ta, tb: (e[ta] * e[tb]).sum(1))):
            ok1 = sim(q1, d1, "q1", "d1") > sim(q1, d2, "q1", "d2")
            ok2 = sim(q2, d2, "q2", "d2") > sim(q2, d1, "q2", "d1")
            rows.append({"method": method, "eval": "nevir_pairwise", "category": "-", "score": round(float((ok1 & ok2).mean()), 4)})

    os.makedirs("results", exist_ok=True)
    with open("results/baselines.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["method", "eval", "category", "score"])
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f'{r["method"]:8s} {r["eval"]:15s} {r["category"]:12s} {r["score"]:.3f}')


if __name__ == "__main__":
    main()
