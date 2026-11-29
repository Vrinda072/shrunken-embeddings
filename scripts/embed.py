"""Embed every sentence in data/items.jsonl once, at full size, with each model.

    python scripts/embed.py                      # all models
    python scripts/embed.py --models mxbai       # one model

Truncation happens later (take the first d numbers, re-normalise), so each model is run
only once. Output: embeddings/<model>.npz with arrays anchor, contrast, paraphrase (N, D).
No model here needs trust_remote_code.
"""
import argparse
import json
import os
import time

import numpy as np

MODELS = {
    # short name: (Hugging Face id, Matryoshka-trained?, prompt name to use if the model has it)
    "embeddinggemma": ("google/embeddinggemma-300m", True, "STS"),
    "qwen3": ("Qwen/Qwen3-Embedding-0.6B", True, None),
    "mxbai": ("mixedbread-ai/mxbai-embed-large-v1", True, None),
    "arctic": ("Snowflake/snowflake-arctic-embed-m-v1.5", True, None),
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", False, None),  # control: not Matryoshka-trained
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default="data/items.jsonl")
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--out-dir", default="embeddings")
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()

    from sentence_transformers import SentenceTransformer

    items = [json.loads(line) for line in open(args.items)]
    os.makedirs(args.out_dir, exist_ok=True)
    for name in args.models:
        out = os.path.join(args.out_dir, f"{name}.npz")
        if os.path.exists(out):
            print(f"skip {name} (exists)")
            continue
        hf_id, mrl, prompt = MODELS[name]
        t0 = time.time()
        model = SentenceTransformer(hf_id)
        kw = {}
        if prompt and prompt in (model.prompts or {}):
            kw["prompt_name"] = prompt
        arrays = {}
        for key in ("anchor", "contrast", "paraphrase"):
            arrays[key] = model.encode([it[key] for it in items], batch_size=args.batch,
                                       normalize_embeddings=False, convert_to_numpy=True, **kw).astype(np.float32)
        np.savez_compressed(out, **arrays, ids=np.array([it["id"] for it in items]),
                            hf_id=hf_id, mrl=mrl, prompt=str(kw.get("prompt_name")))
        print(f"{name}: dim={arrays['anchor'].shape[1]} prompt={kw.get('prompt_name')} "
              f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
