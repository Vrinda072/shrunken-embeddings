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

```bash
python scripts/build_data.py --n 300 --seed 0
```

## Models

| Short name | Model | Size | Matryoshka-trained |
| --- | --- | --- | --- |
| embeddinggemma | google/embeddinggemma-300m | 768 | yes |
| qwen3 | Qwen/Qwen3-Embedding-0.6B | 1024 | yes |
| mxbai | mixedbread-ai/mxbai-embed-large-v1 | 1024 | yes |
| arctic | Snowflake/snowflake-arctic-embed-m-v1.5 | 768 | yes |
| minilm | sentence-transformers/all-MiniLM-L6-v2 | 384 | no (control) |

Truncation = keep the first *d* numbers and re-normalise. Each model is run once.

## Measurements

| Script | Question | Output |
| --- | --- | --- |
| `pass_rate.py` | Is the paraphrase closer than the contrast? | `results/pass_rate.json` |
| `search_test.py` | Searching 600 near-duplicates, does a same-meaning sentence come first? Is a miss a meaning flip? | `results/search.json` |
| `probe.py` | Is the change still *stored* (logistic probe on held-out frames, 3 splits)? | `results/probe.json` |
| `figures.py` | How much of the paraphrase-vs-contrast margin survives each size? | `results/margin.json`, `figures/*.pdf` (paper) and `*.png` (README) |
| `nevir_test.py` | Does it hold on real text? (NevIR test split, 1,383 cases) | `results/nevir.json` |

## First findings

![Margin retained vs embedding dimension](figures/margin_retained.png)

1. **Down to ~128 numbers almost nothing is lost; below that, fine-grained meaning goes first.**
   At 32 numbers EmbeddingGemma keeps 40% of its negation margin vs 59% for topic; mxbai
   keeps 39% for quantifiers and 46% for negation; Qwen3 keeps only 6% for numbers.
2. **Small-size search errors are often meaning flips**: about half of EmbeddingGemma's new
   negation misses at 32 numbers return the opposite sentence.
3. **Word order (who did what) is stored but invisible to cosine similarity**: cosine passes
   only 2–23% of role items at any size, while a probe recovers 66–92%.
4. **The same holds on real text.** On NevIR, EmbeddingGemma is steady down to 128 numbers
   (21.5% → 19.8%) and then loses about a third (14.3% at 32). All models are below the
   25% random baseline even at full size.

![NevIR pairwise accuracy vs embedding dimension](figures/nevir.png)

## Reproduce

```bash
pip install -r requirements.txt
python scripts/build_data.py
python scripts/embed.py
python scripts/pass_rate.py && python scripts/search_test.py && python scripts/probe.py
hf download orionweller/NevIR --repo-type dataset --local-dir data/nevir
python scripts/nevir_test.py
python scripts/figures.py
```

EmbeddingGemma is gated: accept its licence on Hugging Face and run `hf auth login` first.

## Status

- [x] Day 1: test set
- [x] Day 2: embeddings at every size, 5 models
- [x] Day 3: pass rate, search, probe, margin analysis
- [x] Day 4: real-text check (NevIR; 3 of 5 models so far, disk space), figures
- [ ] Day 5: paper
