"""Embed lists of sentences once per model, with on-disk caching."""
from __future__ import annotations

import os
import time

import numpy as np

from .common import MODEL_REGISTRY, model_revision


def embed_texts(model_name: str, texts: dict[str, list[str]], out_path: str, batch: int = 64):
    """Embed each list in `texts` with one model (full size, not normalised) and save as .npz.

    Skips the work if out_path already exists. Uses the same prompt choice as the main run
    (EmbeddingGemma: its STS prompt; others: no prompt)."""
    if os.path.exists(out_path):
        return dict(np.load(out_path))
    from sentence_transformers import SentenceTransformer

    hf_id, _, prompt = MODEL_REGISTRY[model_name]
    t0 = time.time()
    model = SentenceTransformer(hf_id, revision=model_revision(model_name))
    kw = {"prompt_name": prompt} if prompt and prompt in (model.prompts or {}) else {}
    out = {k: model.encode(v, batch_size=batch, normalize_embeddings=False, convert_to_numpy=True, **kw).astype(np.float32)
           for k, v in texts.items()}
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez_compressed(out_path, **out)
    print(f"embedded {model_name}: {sum(len(v) for v in texts.values())} sentences in {time.time() - t0:.0f}s")
    return out
