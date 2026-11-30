"""Shared helpers: loading items/embeddings, truncation, pair features, frame splits."""
from __future__ import annotations

import glob
import json
import os

import numpy as np

DIMS = [1024, 768, 512, 384, 256, 128, 64, 32]
MODELS = ["embeddinggemma", "qwen3", "mxbai", "arctic", "minilm"]
# short name: (Hugging Face id, Matryoshka-trained?, prompt name used for symmetric similarity)
MODEL_REGISTRY = {
    "embeddinggemma": ("google/embeddinggemma-300m", True, "STS"),
    "qwen3": ("Qwen/Qwen3-Embedding-0.6B", True, None),
    "mxbai": ("mixedbread-ai/mxbai-embed-large-v1", True, None),
    "arctic": ("Snowflake/snowflake-arctic-embed-m-v1.5", True, None),
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", False, None),  # control: not Matryoshka-trained
}


def model_revision(name, path="models.json"):
    """Pinned Hugging Face revision (commit hash) for a model short name, from models.json."""
    here = os.path.dirname(os.path.abspath(__file__))
    for candidate in (path, os.path.join(here, "..", path)):
        if os.path.exists(candidate):
            return json.load(open(candidate))[name]["revision"]
    return None


def load_items(path="data/items.jsonl"):
    return [json.loads(line) for line in open(path)]


def load_embeddings(emb_dir="embeddings", models=None):
    """{model: {"anchor", "contrast", "paraphrase": (N, D) arrays, "mrl": bool}}"""
    out = {}
    for path in sorted(glob.glob(os.path.join(emb_dir, "*.npz"))):
        name = os.path.splitext(os.path.basename(path))[0]
        if models and name not in models:
            continue
        z = np.load(path)
        out[name] = {k: z[k] for k in ("anchor", "contrast", "paraphrase")}
        out[name]["mrl"] = bool(z["mrl"])
    return out


def dims_for(full, dims=DIMS):
    return sorted({full, *[d for d in dims if d <= full]}, reverse=True)


def truncate(x, d):
    """Keep the first d numbers and re-normalise (how Matryoshka embeddings are used)."""
    x = x[:, :d]
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-12)


def pair_features(u, v, kind="absdiff_prod"):
    """Standard sentence-pair feature sets."""
    if kind == "absdiff_prod":   # [|u-v|, u*v]  (InferSent / SentEval style)
        return np.hstack([np.abs(u - v), u * v])
    if kind == "absdiff":
        return np.abs(u - v)
    if kind == "prod":
        return u * v
    if kind == "concat":         # [u, v, |u-v|, u*v]
        return np.hstack([u, v, np.abs(u - v), u * v])
    if kind == "cosine":         # a single number: the similarity itself
        return (u * v).sum(1, keepdims=True)
    raise ValueError(kind)


def test_frames(items, test_frac=0.34, seed=0):
    """Fixed held-out frames per category (never used for any choice)."""
    from .data import CATEGORIES

    rng = np.random.default_rng(seed)
    test = set()
    for cat in CATEGORIES:
        frames = sorted({it["frame"] for it in items if it["category"] == cat})
        rng.shuffle(frames)
        k = max(1, round(len(frames) * test_frac))
        test.update(frames[:k])
    return test
