"""Margin analysis + the main figure.

Margin of an item at size d = (cos(anchor, paraphrase) - cos(anchor, contrast)) divided by
the spread (std) of cosine between random sentence pairs at that size, so margins are
comparable across sizes. "Retained" = mean margin at d / mean margin at full size.

    python scripts/figures.py      # writes results/margin.json and figures/forgetting_curves.png
"""
import glob
import json
import os

import numpy as np

DIMS = [1024, 768, 512, 384, 256, 128, 64, 32]
COLORS = {"negation": "#d1495b", "quantifiers": "#edae49", "numbers": "#00798c",
          "names": "#30638e", "roles": "#8d6a9f", "topic": "#6c757d"}


def truncate(x, d):
    x = x[:, :d]
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-12)


def main():
    items = [json.loads(line) for line in open("data/items.jsonl")]
    cats = np.array([it["category"] for it in items])
    order = list(dict.fromkeys(cats))
    perm = np.random.default_rng(0).permutation(len(items))
    out = []
    for path in sorted(glob.glob("embeddings/*.npz")):
        name = os.path.splitext(os.path.basename(path))[0]
        z = np.load(path)
        full = z["anchor"].shape[1]
        dims = sorted({full, *[d for d in DIMS if d <= full]}, reverse=True)
        base = {}
        for d in dims:
            a, c, p = (truncate(z[k], d) for k in ("anchor", "contrast", "paraphrase"))
            spread = (a * a[perm]).sum(1).std()
            m = ((a * p).sum(1) - (a * c).sum(1)) / spread
            for cat in order:
                v = float(m[cats == cat].mean())
                base.setdefault(cat, v)
                out.append({"model": name, "mrl": bool(z["mrl"]), "dim": d, "category": cat,
                            "margin": v, "retained": v / base[cat] if base[cat] > 0 else float("nan")})
    os.makedirs("results", exist_ok=True)
    json.dump(out, open("results/margin.json", "w"), indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = [m for m in dict.fromkeys(r["model"] for r in out)
              if any(r["model"] == m and r["mrl"] for r in out)]
    fig, axes = plt.subplots(1, len(models), figsize=(3.4 * len(models), 3.2), sharey=True)
    for ax, m in zip(np.atleast_1d(axes), models):
        for cat in order:
            rows = [r for r in out if r["model"] == m and r["category"] == cat and r["retained"] == r["retained"]]
            if not rows or rows[0]["margin"] <= 0.2:  # skip categories the model never handled
                continue
            ax.plot([r["dim"] for r in rows], [r["retained"] for r in rows], "-o", ms=3,
                    color=COLORS[cat], label=cat, lw=2 if cat in ("negation", "topic") else 1.3)
        ax.set_xscale("log", base=2)
        ax.set_xticks([32, 64, 128, 256, 512, 1024])
        ax.set_xticklabels(["32", "64", "128", "256", "512", "1024"])
        ax.invert_xaxis()
        ax.set_title(m, fontsize=10)
        ax.set_xlabel("embedding size (numbers kept)")
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel("share of margin retained")
    np.atleast_1d(axes)[-1].legend(fontsize=7, loc="lower left")
    fig.suptitle("What shrunken embeddings forget first", fontsize=11)
    fig.tight_layout()
    os.makedirs("figures", exist_ok=True)
    fig.savefig("figures/forgetting_curves.png", dpi=150)
    print("wrote results/margin.json, figures/forgetting_curves.png")
    if os.path.exists("results/nevir.json"):
        nev = json.load(open("results/nevir.json"))
        fig, ax = plt.subplots(figsize=(4.6, 3.2))
        for m in dict.fromkeys(r["model"] for r in nev):
            rows = sorted([r for r in nev if r["model"] == m], key=lambda r: -r["dim"])
            ax.errorbar([r["dim"] for r in rows], [100 * r["pairwise"] for r in rows],
                        yerr=[[100 * (r["pairwise"] - r["ci_lo"]) for r in rows],
                              [100 * (r["ci_hi"] - r["pairwise"]) for r in rows]],
                        fmt="-o", ms=3, capsize=2, label=m)
        ax.axhline(25, ls="--", color="gray", lw=1, label="random")
        ax.set_xscale("log", base=2)
        ax.set_xticks([32, 64, 128, 256, 512, 768])
        ax.set_xticklabels(["32", "64", "128", "256", "512", "768"])
        ax.invert_xaxis()
        ax.set_xlabel("embedding size (numbers kept)")
        ax.set_ylabel("NevIR pairwise accuracy (%)")
        ax.set_title("Real text: negation-sensitive search", fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig("figures/nevir.png", dpi=150)
        print("wrote figures/nevir.png")
    for m in models:
        r32 = {r["category"]: r["retained"] for r in out if r["model"] == m and r["dim"] == 32}
        print(m, "retained at 32:", {k: round(v, 2) for k, v in r32.items()})


if __name__ == "__main__":
    main()
