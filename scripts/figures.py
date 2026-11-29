"""Margin analysis + paper figures.

Margin of an item at size d = (cos(anchor, paraphrase) - cos(anchor, contrast)) divided by
the spread (std) of cosine between random sentence pairs at that size, so margins are
comparable across sizes. "Retained" = mean margin at d / mean margin at full size, with a
95% bootstrap interval over items.

    python scripts/figures.py
    # -> results/margin.json, figures/margin_retained.{pdf,png}, figures/nevir.{pdf,png}

Figures follow common ML-paper conventions: no in-figure titles (captions carry the
message), serif text at caption size, size increasing left to right on a log2 axis,
muted seaborn "deep" colours plus distinct markers, vector PDF output.
"""
import glob
import json
import os

import numpy as np

DIMS = [1024, 768, 512, 384, 256, 128, 64, 32]
MODEL_NAMES = {"embeddinggemma": "EmbeddingGemma", "mxbai": "mxbai-embed-large", "qwen3": "Qwen3-Embedding-0.6B",
               "arctic": "Arctic-Embed-M", "minilm": "MiniLM-L6 (non-MRL)"}
# Okabe-Ito palette (colour-blind safe); markers keep lines distinct in greyscale
STYLE = {
    "negation": dict(color="#D55E00", marker="o", label="Negation"),
    "quantifiers": dict(color="#E69F00", marker="s", label="Quantifiers"),
    "numbers": dict(color="#0072B2", marker="^", label="Numbers"),
    "names": dict(color="#009E73", marker="D", label="Named entities"),
    "topic": dict(color="#555555", marker="v", label="Topic (control)", ls="--"),
}
MODEL_STYLE = {
    "embeddinggemma": dict(color="#0072B2", marker="o"),
    "arctic": dict(color="#D55E00", marker="s"),
    "minilm": dict(color="#555555", marker="^", ls="--"),
    "mxbai": dict(color="#009E73", marker="D"),
    "qwen3": dict(color="#CC79A7", marker="v"),
}


PALETTES = {
    # common choices in published ML papers; the topic control is always grey/dashed
    "deep": ["#C44E52", "#DD8452", "#4C72B0", "#55A868", "#8172B3"],      # seaborn "deep"
    "set1": ["#E41A1C", "#FF7F00", "#377EB8", "#4DAF4A", "#984EA3"],      # ColorBrewer Set1
    "tab10": ["#d62728", "#ff7f0e", "#1f77b4", "#2ca02c", "#9467bd"],     # matplotlib/Tableau
    "okabe": ["#D55E00", "#E69F00", "#0072B2", "#009E73", "#CC79A7"],     # Okabe-Ito
}


def set_palette(name):
    cols = PALETTES[name]
    for key, col in zip(["negation", "quantifiers", "numbers", "names"], cols):
        STYLE[key]["color"] = col
    for key, col in zip(["embeddinggemma", "arctic", "mxbai", "qwen3"], [cols[2], cols[0], cols[3], cols[4]]):
        MODEL_STYLE[key]["color"] = col


def truncate(x, d):
    x = x[:, :d]
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-12)


def paper_style():
    import matplotlib as mpl

    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.direction": "out", "ytick.direction": "out",
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1.0, "lines.markersize": 3.2,
        "legend.frameon": False, "legend.handlelength": 1.8,
        "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42, "ps.fonttype": 42,  # embed TrueType so text stays editable
    })


def size_axis(ax, dims):
    ax.set_xscale("log", base=2)
    ax.set_xticks(dims)
    ax.set_xticklabels([str(d) for d in dims])
    ax.minorticks_off()
    ax.grid(axis="y", ls=":", lw=0.5, color="#bbbbbb")
    ax.set_axisbelow(True)


def compute_margins(n_boot=1000):
    items = [json.loads(line) for line in open("data/items.jsonl")]
    cats = np.array([it["category"] for it in items])
    order = list(dict.fromkeys(cats))
    perm = np.random.default_rng(0).permutation(len(items))
    rng = np.random.default_rng(1)
    out = []
    for path in sorted(glob.glob("embeddings/*.npz")):
        name = os.path.splitext(os.path.basename(path))[0]
        z = np.load(path)
        full = z["anchor"].shape[1]
        dims = sorted({full, *[d for d in DIMS if d <= full]}, reverse=True)
        per_dim = {}
        for d in dims:
            a, c, p = (truncate(z[k], d) for k in ("anchor", "contrast", "paraphrase"))
            spread = (a * a[perm]).sum(1).std()
            per_dim[d] = ((a * p).sum(1) - (a * c).sum(1)) / spread
        for cat in order:
            idx = np.where(cats == cat)[0]
            boot = rng.integers(0, len(idx), (n_boot, len(idx)))
            base, base_b = per_dim[full][idx].mean(), per_dim[full][idx][boot].mean(1)
            for d in dims:
                v, vb = per_dim[d][idx].mean(), per_dim[d][idx][boot].mean(1)
                ok = base > 0
                ratio_b = vb / base_b if ok else np.full(n_boot, np.nan)
                out.append({"model": name, "mrl": bool(z["mrl"]), "dim": d, "category": cat,
                            "margin": float(v), "retained": float(v / base) if ok else float("nan"),
                            "retained_lo": float(np.nanpercentile(ratio_b, 2.5)) if ok else float("nan"),
                            "retained_hi": float(np.nanpercentile(ratio_b, 97.5)) if ok else float("nan")})
    return out


def fig_margin(out, models=("embeddinggemma", "mxbai", "qwen3"), prefix="figures/"):
    import matplotlib.pyplot as plt

    models = [m for m in models if any(r["model"] == m for r in out)] or \
        [m for m in dict.fromkeys(r["model"] for r in out) if any(r["model"] == m and r["mrl"] for r in out)][:3]
    if not models:
        print("no Matryoshka models found; skipping margin figure")
        return
    fig, axes = plt.subplots(1, len(models), figsize=(6.75, 2.05), sharey=True, squeeze=False)
    axes = axes[0]
    for k, (ax, m) in enumerate(zip(axes, models)):
        dims_all = sorted({r["dim"] for r in out if r["model"] == m})
        for cat, st in STYLE.items():
            rows = sorted([r for r in out if r["model"] == m and r["category"] == cat], key=lambda r: r["dim"])
            if not rows or rows[-1]["margin"] <= 0.2:  # model never separated this category at full size
                continue
            x = [r["dim"] for r in rows]
            y = [100 * r["retained"] for r in rows]
            ax.fill_between(x, [100 * r["retained_lo"] for r in rows], [100 * r["retained_hi"] for r in rows],
                            color=st["color"], alpha=0.12, lw=0)
            ax.plot(x, y, color=st["color"], marker=st["marker"], ls=st.get("ls", "-"), label=st["label"])
        size_axis(ax, [d for d in dims_all if d in (32, 64, 128, 256, 512, 1024) or d == max(dims_all)])
        ax.set_ylim(0, 112)
        ax.set_xlabel("Embedding dimension")
        ax.set_title(f"({chr(97 + k)}) {MODEL_NAMES[m]}", y=-0.42)
    axes[0].set_ylabel("Margin retained (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, 1.06),
               columnspacing=1.4)
    fig.subplots_adjust(wspace=0.12)
    for ext in ("pdf", "png"):
        fig.savefig(f"{prefix}margin_retained.{ext}")
    plt.close(fig)


def fig_nevir(prefix="figures/"):
    import matplotlib.pyplot as plt

    nev = json.load(open("results/nevir.json"))
    fig, ax = plt.subplots(figsize=(3.25, 2.1))
    for m in dict.fromkeys(r["model"] for r in nev):
        rows = sorted([r for r in nev if r["model"] == m], key=lambda r: r["dim"])
        x = [r["dim"] for r in rows]
        st = MODEL_STYLE[m]
        ax.fill_between(x, [100 * r["ci_lo"] for r in rows], [100 * r["ci_hi"] for r in rows],
                        color=st["color"], alpha=0.12, lw=0)
        ax.plot(x, [100 * r["pairwise"] for r in rows], color=st["color"], marker=st["marker"],
                ls=st.get("ls", "-"), label=MODEL_NAMES[m])
    ax.axhline(25, color="black", lw=0.6, ls=":")
    ax.text(34, 25.6, "random", fontsize=6.5, va="bottom")
    size_axis(ax, [32, 64, 128, 256, 512, 768])
    ax.set_ylim(0, 30)
    ax.set_xlabel("Embedding dimension")
    ax.set_ylabel("NevIR pairwise accuracy (%)")
    ax.legend(loc="lower center", ncol=3, bbox_to_anchor=(0.5, 1.0), columnspacing=1.0,
              handlelength=1.5, fontsize=6.5)
    for ext in ("pdf", "png"):
        fig.savefig(f"{prefix}nevir.{ext}")
    plt.close(fig)


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--palette", choices=sorted(PALETTES), default="deep")
    ap.add_argument("--prefix", default="figures/", help="output path prefix")
    args = ap.parse_args()
    set_palette(args.palette)
    out = compute_margins()
    os.makedirs("results", exist_ok=True)
    json.dump(out, open("results/margin.json", "w"), indent=1)

    import matplotlib
    matplotlib.use("Agg")
    paper_style()
    os.makedirs("figures", exist_ok=True)
    os.makedirs(os.path.dirname(args.prefix) or ".", exist_ok=True)
    fig_margin(out, prefix=args.prefix)
    if os.path.exists("results/nevir.json"):
        fig_nevir(prefix=args.prefix)
    print("wrote results/margin.json, figures/margin_retained.{pdf,png}, figures/nevir.{pdf,png}")


if __name__ == "__main__":
    main()
