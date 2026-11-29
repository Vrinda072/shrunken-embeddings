"""Build paper tables (CSV + LaTeX booktabs) from the results files.

    python experiments/make_tables.py      # writes results/tables/*.csv and *.tex

Tables
  t1_margin      margin retained (%) per category + NevIR pairwise accuracy, by model and size
  t2_probe       Exp 1 probe test accuracy (mean ± std over seeds); TF-IDF probe as a lexical control
  t3_ablation    Exp 2 one-factor ablations: validation and test accuracy, full size vs 32
  t4_subtype     Exp 3 sub-types: margin at full size and at 32
"""
import csv
import json
import os
from collections import defaultdict

import numpy as np

OUT = "results/tables"
NAMES = {"embeddinggemma": "EmbeddingGemma", "qwen3": "Qwen3-Emb-0.6B", "mxbai": "mxbai-large",
         "arctic": "Arctic-Embed-M", "minilm": "MiniLM-L6$^\\dagger$"}
MODELS = ["embeddinggemma", "qwen3", "mxbai", "arctic", "minilm"]
CATS = ["negation", "quantifiers", "numbers", "names", "roles", "topic"]
CAT_HEAD = {"negation": "Neg.", "quantifiers": "Quant.", "numbers": "Num.", "names": "Names",
            "roles": "Roles", "topic": "Topic"}
INTERPRETABLE = ["negation", "numbers", "names", "topic"]  # TF-IDF probe at chance (see baselines.csv)


def write(name, header, rows, tex_cols, caption):
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    lines = ["\\begin{table}[t]", "\\centering", "\\small", f"\\begin{{tabular}}{{{tex_cols}}}", "\\toprule",
             " & ".join(header) + " \\\\", "\\midrule"]
    prev = None
    for r in rows:
        if prev is not None and r[0] != prev and r[0] != "":
            lines.append("\\midrule")
        prev = r[0] if r[0] != "" else prev
        lines.append(" & ".join(str(x) for x in r) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", f"\\caption{{{caption}}}", f"\\label{{tab:{name}}}", "\\end{table}"]
    open(f"{OUT}/{name}.tex", "w").write("\n".join(lines) + "\n")
    print(f"wrote {OUT}/{name}.csv/.tex ({len(rows)} rows)")


def t1_margin():
    margin = json.load(open("results/margin.json"))
    nev = {(r["model"], r["dim"]): r for r in json.load(open("results/nevir.json"))} if os.path.exists("results/nevir.json") else {}
    rows = []
    for m in [m for m in MODELS if any(r["model"] == m for r in margin)]:
        full = max(r["dim"] for r in margin if r["model"] == m)
        for k, d in enumerate([full, 128, 64, 32]):
            cells = []
            for c in CATS:
                r = next(x for x in margin if x["model"] == m and x["dim"] == d and x["category"] == c)
                cells.append("--" if r["retained"] != r["retained"] else f'{100 * r["retained"]:.0f}')
            nv = nev.get((m, d))
            cells.append(f'{100 * nv["pairwise"]:.1f}' if nv else "--")
            rows.append([NAMES[m] if k == 0 else "", d, *cells])
    write("t1_margin", ["Model", "Dim", *[CAT_HEAD[c] for c in CATS], "NevIR"], rows, "llrrrrrrr",
          "Share of the paraphrase--contrast margin retained (\\%) after truncation, and NevIR pairwise "
          "accuracy (\\%, random = 25). -- = no positive margin at full size. $^\\dagger$not Matryoshka-trained.")


def t2_probe():
    g = defaultdict(list)
    for r in csv.DictReader(open("results/exp_baseline.csv")):
        g[(r["model"], int(r["dim"]), r["category"])].append(float(r["test_acc"]))
    base = {(r["category"]): float(r["score"]) for r in csv.DictReader(open("results/baselines.csv"))
            if r["method"] == "tfidf" and r["eval"] == "probe"}
    rows = []
    for m in [m for m in MODELS if any(k[0] == m for k in g)]:
        dims = sorted({d for (mm, d, _) in g if mm == m}, reverse=True)
        for k, d in enumerate([dims[0], 128, 32]):
            cells = [f"{100 * np.mean(g[(m, d, c)]):.1f}$\\pm${100 * np.std(g[(m, d, c)]):.1f}" for c in CATS]
            rows.append([NAMES[m] if k == 0 else "", d, *cells])
    rows.append(["TF-IDF (lexical control)", "--", *[f"{100 * base[c]:.1f}" for c in CATS]])
    write("t2_probe", ["Model", "Dim", *[CAT_HEAD[c] + ("" if c in INTERPRETABLE else "$^\\ast$") for c in CATS]], rows,
          "llrrrrrr", "Probe test accuracy (\\%) on held-out sentence frames, mean $\\pm$ std over 3 seeds. "
          "$^\\ast$A bag-of-words probe also solves these categories, so accuracy there is not evidence of meaning.")


def t3_ablation():
    path = "results/exp_ablations.csv"
    if not os.path.exists(path):
        print("skip t3 (no ablations yet)")
        return
    g = defaultdict(lambda: defaultdict(list))
    fulls = {}
    rs = list(csv.DictReader(open(path)))
    for r in rs:
        fulls[r["model"]] = max(fulls.get(r["model"], 0), int(r["dim"]))
    for r in rs:
        if r["category"] not in INTERPRETABLE or r["model"] == "minilm":
            continue
        d = int(r["dim"])
        size = "full" if d == fulls[r["model"]] else ("32" if d == 32 else None)
        if size:
            key = (r["factor"], r["value"])
            g[key][f"val_{size}"].append(float(r["val_acc"]))
            g[key][f"test_{size}"].append(float(r["test_acc"]))
    rows = []
    for (factor, value), v in g.items():
        rows.append([factor if factor != "baseline" else "baseline (logreg)",
                     value.replace('"', "") if value != "-" else "",
                     *[f"{100 * np.mean(v[k]):.1f}" for k in ("val_full", "test_full", "val_32", "test_32")]])
    write("t3_ablation", ["Factor", "Value", "Val (full)", "Test (full)", "Val (32)", "Test (32)"], rows, "llrrrr",
          "One-factor-at-a-time probe ablations, averaged over the four Matryoshka models and the categories where "
          "the lexical control is at chance. Settings are compared on validation folds; test frames are reported once.")


def t4_subtype():
    rs = list(csv.DictReader(open("results/exp3_error_analysis.csv")))
    rows = []
    for m in [m for m in ["embeddinggemma", "qwen3"] if any(r["model"] == m for r in rs)]:
        full = max(int(r["dim"]) for r in rs if r["model"] == m)
        first = True
        for cat in ["numbers", "negation", "quantifiers"]:
            for r in [x for x in rs if x["model"] == m and int(x["dim"]) == full and x["grouping"] == "subtype" and x["category"] == cat]:
                s = next(x for x in rs if x["model"] == m and int(x["dim"]) == 32 and x["grouping"] == "subtype"
                         and x["category"] == cat and x["subtype"] == r["subtype"])
                rows.append([NAMES[m] if first else "", cat, r["subtype"].replace("->", "$\\to$"), r["n"],
                             f'{float(r["margin"]):+.2f}', f'{float(s["margin"]):+.2f}', f'{100 * float(s["pass"]):.0f}'])
                first = False
    write("t4_subtype", ["Model", "Category", "Sub-type", "n", "Margin (full)", "Margin (32)", "Pass@32"], rows,
          "lllrrrr", "Sub-type breakdown: normalised margin at full size and at 32 dimensions, and pass rate at 32.")


if __name__ == "__main__":
    t1_margin()
    t2_probe()
    t3_ablation()
    t4_subtype()
