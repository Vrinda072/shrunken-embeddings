"""Probe experiments with frame-grouped cross-validation.

Task: given an (anchor, other) pair, predict whether `other` is the contrast (meaning
changed) or the paraphrase (same meaning), from truncated embeddings.

Protocol (per model x dimension x category x seed):
  * each seed holds out a different set of test frames (mrlf.common.test_frames), never used for choices;
  * on the remaining frames, GroupKFold (groups = sentence frames, up to 5 folds) gives the
    validation accuracy used to compare probe settings;
  * the probe is then refit on all training frames and scored once on the test frames.

    python experiments/probe_cv.py --exp baseline     # Exp 1: default probe, all sizes
    python experiments/probe_cv.py --exp ablations    # Exp 2: one factor at a time
"""
import argparse
import csv
import json
import os
import sys
import time
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mrlf.common import dims_for, load_embeddings, load_items, pair_features, test_frames, truncate  # noqa: E402

warnings.filterwarnings("ignore", category=ConvergenceWarning)
FIELDS = ["exp", "factor", "value", "model", "dim", "category", "seed", "val_acc", "test_acc", "n_folds"]


def make_probe(cfg, seed):
    if cfg["classifier"] == "logreg":
        return LogisticRegression(C=cfg["C"], max_iter=3000)
    return MLPClassifier(hidden_layer_sizes=tuple(cfg["hidden"]) or (256,), activation=cfg["activation"],
                         alpha=cfg["alpha"], max_iter=300, early_stopping=True, n_iter_no_change=15,
                         random_state=seed)


def run_config(cfg, emb, items, dims, seeds, n_folds, tag, factor, value, writer):
    cats = np.array([it["category"] for it in items])
    frames = np.array([it["frame"] for it in items])
    # each seed holds out a different set of frames, so the spread over seeds is real
    test_masks = {s: np.isin(frames, list(test_frames(items, seed=s))) for s in seeds}
    for model, z in emb.items():
        for d in [d for d in dims_for(z["anchor"].shape[1]) if d in dims]:
            a, c, p = (truncate(z[k], d) for k in ("anchor", "contrast", "paraphrase"))
            X = np.vstack([pair_features(a, c, cfg["features"]), pair_features(a, p, cfg["features"])])
            y = np.r_[np.ones(len(a)), np.zeros(len(a))]
            g = np.r_[frames, frames]
            for cat in dict.fromkeys(cats):
                for seed in seeds:
                    is_test = test_masks[seed]
                    tr = np.r_[(cats == cat) & ~is_test, (cats == cat) & ~is_test]
                    te = np.r_[(cats == cat) & is_test, (cats == cat) & is_test]
                    k = min(n_folds, len(set(g[tr])))
                    val = []
                    for f_tr, f_va in GroupKFold(n_splits=k, shuffle=True, random_state=seed).split(X[tr], y[tr], g[tr]):
                        val.append(make_probe(cfg, seed).fit(X[tr][f_tr], y[tr][f_tr]).score(X[tr][f_va], y[tr][f_va]))
                    test = make_probe(cfg, seed).fit(X[tr], y[tr]).score(X[te], y[te])
                    writer.writerow({"exp": tag, "factor": factor, "value": value, "model": model, "dim": d,
                                     "category": cat, "seed": seed, "val_acc": round(float(np.mean(val)), 4),
                                     "test_acc": round(float(test), 4), "n_folds": k})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", choices=["baseline", "ablations"], required=True)
    ap.add_argument("--config", default="experiments/config.json")
    ap.add_argument("--models", nargs="+")
    args = ap.parse_args()
    cfg = json.load(open(args.config))
    items = load_items()
    emb = load_embeddings(models=args.models)
    os.makedirs("results", exist_ok=True)
    out = f"results/exp_{args.exp}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        base = cfg["baseline_probe"]
        if args.exp == "baseline":
            t0 = time.time()
            run_config(base, emb, items, cfg["dims_eval"], cfg["seeds"], cfg["cv_folds"], "exp1", "baseline", "-", w)
            print(f"exp1 baseline done ({time.time() - t0:.0f}s)", flush=True)
        else:
            settings = [("baseline", "-", base)]
            for factor, values in cfg["ablations"].items():
                for v in values:
                    c = dict(base, **{factor: v})
                    if factor in ("hidden", "activation", "alpha"):
                        c["classifier"] = "mlp"
                        c.setdefault("hidden", [256])
                        if not c["hidden"]:
                            c["hidden"] = [256]
                    settings.append((factor, json.dumps(v), c))
            for factor, v, c in settings:
                t0 = time.time()
                run_config(c, emb, items, cfg["ablation_dims"], cfg["seeds"], cfg["cv_folds"], "exp2", factor, v, w)
                f.flush()
                print(f"exp2 {factor}={v} done ({time.time() - t0:.0f}s)", flush=True)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
