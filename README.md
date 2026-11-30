# Shrunken Embeddings

**What do Matryoshka embeddings forget first when you truncate them?**

Matryoshka embedding models (e.g. EmbeddingGemma) can be cut short — 768 → 256 → 128 → 64
numbers — to save storage and compute. Model cards report only overall scores. This project
measures **which kinds of meaning disappear first** as embeddings are truncated.

## Test set (`data/items.jsonl`)

1,800 controlled triples, 300 per category. Each has an *anchor*, a *contrast* (a minimal edit
that changes the meaning) and a *paraphrase* (different words, same meaning). An embedding
passes an item when the paraphrase is closer to the anchor than the contrast.

| Category | Example change |
| --- | --- |
| negation | "is allergic" → "is not allergic" |
| numbers | "6 cups" → "7 cups" |
| roles | "A hired B" → "B hired A" |
| names | "meeting with Priya" → "meeting with Rahul" |
| quantifiers | "all of the tests" → "some of the tests" |
| topic (control) | "cooking" → "playing chess" |

Sentence frames are split into train/test groups, so probes are scored on sentence shapes
they never saw. A word-overlap baseline passes 0% of items in most categories (16–26% for
topic and negation), so the test needs meaning, not shared words.

Built by `notebooks/01_build_test_set.ipynb` (300 items per category, seed 0).

## Models

| Short name | Model | Size | Matryoshka-trained |
| --- | --- | --- | --- |
| embeddinggemma | google/embeddinggemma-300m | 768 | yes |
| qwen3 | Qwen/Qwen3-Embedding-0.6B | 1024 | yes |
| mxbai | mixedbread-ai/mxbai-embed-large-v1 | 1024 | yes |
| arctic | Snowflake/snowflake-arctic-embed-m-v1.5 | 768 | yes |
| minilm | sentence-transformers/all-MiniLM-L6-v2 | 384 | no (control) |

Truncation = keep the first *d* numbers and re-normalise. Each model is run once.

## Notebooks

Run in order from the `notebooks/` folder (each one saves its outputs), or run everything
at once on Kaggle with `kaggle_full_pipeline.ipynb`.

| Notebook | What it does | Output |
| --- | --- | --- |
| `01_build_test_set` | Generate the 1,800 triples; word-overlap sanity check | `data/items.jsonl` |
| `02_embed_models` | Embed every sentence once per model | `embeddings/*.npz` (not in git) |
| `03_similarity_tests` | Pass rate; search among 600 near-duplicates (is a miss a meaning flip?) | `results/pass_rate.json`, `results/search.json` |
| `04_probe_experiments` | **Exp 1** logistic probe on `[\|u−v\|, u⊙v]` at every size; **Exp 2** one-factor ablations (pair features, regularisation, MLP depth/width, activation, L2) | `results/exp_baseline.csv`, `results/exp_ablations.csv` |
| `05_error_analysis_and_baselines` | **Exp 3** sub-types (number ratio, negation polarity, quantifier pairs, person vs city); word-overlap and TF-IDF baselines incl. a lexical-control probe | `results/exp3_error_analysis.csv`, `results/baselines.csv` |
| `06_nevir_real_text` | NevIR pairwise accuracy at every size (1,383 real cases) | `results/nevir.json` |
| `07_figures_and_tables` | Paper figures (PDF + PNG) and LaTeX tables | `figures/`, `results/tables/` |
| `kaggle_full_pipeline` | All of the above in one notebook on a Kaggle GPU, all five models | `shrunken_embeddings_outputs.zip` |

Shared code (test-set generator, truncation, pair features, splits) is in `mrlf/`;
probe settings and the ablation grid are in `experiments/config.json`.

**Probe protocol.** Probe settings are compared only by frame-grouped cross-validation
(`GroupKFold`, up to 5 folds, groups = sentence frames) on training frames. Each of 3 seeds
holds out a different set of test frames, which are scored once.

**Lexical control.** A TF-IDF probe scores 100% on *roles* and *quantifiers* (their
paraphrases have tell-tale wording such as "was … by" or "a number of") and 50% on the other
categories. Probe accuracy is therefore only read as evidence of meaning for negation,
numbers, names and topic. Similarity-based tests are unaffected.

## First findings

![Margin retained vs embedding dimension](figures/margin_retained.png)

1. **Down to ~128 numbers almost nothing is lost; below that, fine-grained meaning goes first.**
   At 32 numbers EmbeddingGemma keeps 40% of its negation margin vs 59% for topic; mxbai
   keeps 39% for quantifiers and 46% for negation; Qwen3 keeps only 6% for numbers.
2. **Small-size search errors are often meaning flips**: about half of EmbeddingGemma's new
   negation misses at 32 numbers return the opposite sentence.
3. **Who-did-what fails at every size.** Cosine prefers the role-swapped sentence over the
   passive paraphrase in 77–99% of role items, regardless of truncation. (An earlier probe
   result suggesting the information is "stored but hidden" did not survive the lexical
   control above.)
4. **The same holds on real text, for all five models.** On NevIR, accuracy is roughly
   steady down to 128 numbers and drops below it: EmbeddingGemma 21.5% → 19.8% (128) →
   14.3% (32); mxbai 19.8% → 19.0% → 11.6%; Qwen3 13.2% → 12.5% → 9.3%; Arctic 14.9% →
   12.7% → 9.4%. All models are below the 25% random baseline even at full size.

![NevIR pairwise accuracy vs embedding dimension](figures/nevir.png)

## Reproduce

**Locally**

```bash
pip install -r requirements.txt
hf download orionweller/NevIR --repo-type dataset --local-dir data/nevir
```

Then run `notebooks/01_…` to `07_…` in order.

**On Kaggle (recommended: free GPU, all five models)**

1. Upload `notebooks/kaggle_full_pipeline.ipynb` as a new Kaggle notebook.
2. Settings: Accelerator **GPU T4**, Internet **on**.
3. Add a Hugging Face token as a Kaggle secret named `HF_TOKEN`.
4. Run all (about 40–60 minutes), then download `shrunken_embeddings_outputs.zip`.

EmbeddingGemma is gated: the token's account must have accepted the Gemma licence on
Hugging Face.

## Status

- [x] Day 1: test set
- [x] Day 2: embeddings at every size, 5 models
- [x] Day 3: pass rate, search, probe, margin analysis
- [x] Day 4: real-text check (NevIR, all 5 models), figures
- [x] Experiments: frame-grouped CV, ablations, error analysis, baselines, tables
- [x] Notebooks (01–07) and an all-in-one Kaggle notebook
- [ ] Paper
