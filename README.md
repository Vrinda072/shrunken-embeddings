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
Exact Hugging Face revisions and prompts are recorded in `models.json`; library versions are
pinned in `requirements.txt`.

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
| `08_controls_and_paired_stats` | Prefix vs random coordinates / random projection; pass-rate change with frame-bootstrap CIs; per-frame results; paired NevIR changes | `results/controls.csv`, `results/paired_stats.csv`, `results/per_frame.csv`, `results/nevir_controls.csv`, `results/nevir_prefix_vs_random.csv`, tables t5–t6 |
| `09_balanced_and_fresh_numbers` | Style-matched contrasts (wording-controlled) with prefix and random-cut comparisons; fresh numbers set (digits vs words); lexical control | `results/balanced*.csv`, `results/fresh_numbers*.csv`, tables t7–t8 |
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

## Findings

Headline metric: absolute pass rate (or NevIR pairwise accuracy) and its change in percentage
points (pp) under prefix truncation, with 95% cluster-bootstrap intervals over sentence frames
(NevIR: over cases). Raw cosine margins are reported alongside in `results/controls.csv`.
Controls: the same full-size embeddings cut to *k* random coordinates or projected with a
random Gaussian matrix (20 draws each). Notebook 08.

Notebooks 08 (random-cut controls, paired statistics) and 09 (style-matched contrasts, fresh
numbers set) are the checks behind these statements.

1. **On real negation-sensitive search, changes at 128 dimensions are small and 32 clearly
   hurts.** NevIR pairwise accuracy changes by −0.7 to −1.7 pp at 128 for four of five models
   (paired intervals include zero, which shows no detectable change rather than equivalence;
   Arctic −2.2 pp, [−4.1, −0.1]). At 32 it drops 2.2–8.2 pp for every model (EmbeddingGemma
   21.5% → 14.3%, mxbai 19.8% → 11.6%, MiniLM 7.1% → 4.8%). Per-query accuracy moves less
   (e.g. EmbeddingGemma 59.3% → 56.1%). All models are below the 25% random baseline even at
   full size.
2. **Matryoshka prefixes do not protect negation better than random cuts.** Paired on the same
   NevIR cases, the prefix is never reliably better than a random projection of the same
   embeddings. At 32 dimensions it is reliably worse for EmbeddingGemma (−1.8 pp,
   [−3.5, −0.1]), mxbai (−3.7 pp, [−5.3, −2.1]) and MiniLM (−1.2 pp, [−2.3, −0.1]); at 128 no
   difference is reliable (`results/nevir_prefix_vs_random.csv`). Consistent with Takeshita
   et al. (Findings of EMNLP 2026).
3. **Once wording is matched, the strong models are robust down to 32 dimensions — except
   for who-did-what.** With style-matched contrasts (paraphrase and contrast share wording,
   which brings the TF-IDF probe on roles and quantifiers from 100% to ~50%), EmbeddingGemma,
   mxbai and Qwen3 stay at ≥ 93.7% in every category except roles at every size tested.
   Arctic is the exception: its number pass rate falls from 84.7% to 73.7% at 32 dimensions
   (−11.0 pp, CI [−17.1, −4.2]).
4. **Who-did-what fails at every size, and it is not a wording artefact.** Even when both the
   paraphrase and the role-swapped contrast are passive, models pick the right one only
   10.7–55.7% of the time at full size, with little change under truncation.
5. **Qwen3's "numbers" weakness is mostly digits versus words, not number values.** On the
   original triples Qwen3 passes 60.0% of number items (48.3% at 128, 43.0% at 32). On the
   validated fresh set (70 items, 7 new frames) it passes only 44.3% when a words
   paraphrase competes with a digits contrast, but 97.1% when both are in words and 100% when
   both use digits. Truncation to 32 dimensions then adds a smaller, reliable drop: −8.6 pp
   with both in words (CI [−17.1, −1.4]) and −7.1 pp with both in digits ([−14.3, −1.4]).
6. **The earlier "prefix is worse than random" result for Qwen3 numbers is not confirmed.**
   On the original triples the prefix was 12.8–15.3 pp below a random projection; on the
   fresh set the gap points the same way but is mostly within noise (e.g. −6.6 pp at 128 in
   the digits-vs-words test, CI [−20.9, 3.6]; −4.2 pp, [−9.9, −0.1], with both in words). It
   is reported as a lead, not a finding.

**Related work.** Takeshita et al. (EMNLP 2025; Findings of EMNLP 2026) show that text embeddings
are robust to random dimension removal and to truncation without Matryoshka training except
under heavy truncation. NevIR (Weller et al., EACL 2024) establishes the negation weakness of
dense retrieval. This project adds a category-level view within each model, style-matched controls for
wording, and a prefix-vs-random comparison on the same items.

## Limitations

- **Synthetic sentences.** The main test set comes from templates (4–30 sentence frames per
  category), so results describe these sentence designs. Intervals resample frames to reflect
  this, and NevIR and the fresh numbers set are the external and held-out checks.
- **English only**, and short single sentences.
- **Model-specific.** Five public encoders at fixed revisions; conclusions may not transfer to
  other models. Comparing prefix truncation with random cuts of the *same* embeddings does not
  show what Matryoshka training causes; that would need matched models trained with and
  without it (as in Takeshita et al.).
- **Cosine similarity only.** Other scoring functions or re-rankers were not tested.
- **Fresh numbers set** is small: 70 validated items over 7 frames (of 112 generated;
  decisions and reasons in `data/numbers_fresh_review.xlsx`). Rejected frames had a paraphrase
  that added or narrowed meaning.

## Licence

Code: MIT (`LICENSE`). The generated test sets in `data/` are released under CC BY 4.0. NevIR is
downloaded from its source (MIT) and not redistributed here.

## Reproduce

**Locally** (models load at the revisions pinned in `models.json`)

```bash
pip install -r requirements.txt
hf download orionweller/NevIR --repo-type dataset --local-dir data/nevir
```

Then run `notebooks/01_…` to `09_…` in order (08 and 09 need the embeddings from 02; 09 embeds its extra sentences itself and caches them in `embeddings/extra/`).

**On Kaggle (recommended: free GPU, all five models)**

1. Upload `notebooks/kaggle_full_pipeline.ipynb` as a new Kaggle notebook.
2. Settings: Accelerator **GPU T4**, Internet **on**.
3. Add a Hugging Face token as a Kaggle secret named `HF_TOKEN`.
4. Run all (about 60–90 minutes; it runs notebooks 01–09), then download `shrunken_embeddings_outputs.zip`.

EmbeddingGemma is gated: the token's account must have accepted the Gemma licence on
Hugging Face.
