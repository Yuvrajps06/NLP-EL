"""Sentence embedding extraction and per-year disk caching."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

import config


def embed_by_year(
    dataset_key: str,
    df: pd.DataFrame,
    model_name: str = config.EMBED_MODEL,
    batch_size: int = config.EMBED_BATCH_SIZE,
    normalize_embeddings: bool = config.NORMALIZE_EMBEDDINGS,
    cache_dir: Path = config.CACHE_DIR,
    seed: int = config.SEED,
) -> Dict[int, np.ndarray]:
    """Compute or load cached 384-dim MiniLM embeddings per year."""
    ds_cfg = config.DATASETS[dataset_key]
    ds_cache = cache_dir / ds_cfg.name
    ds_cache.mkdir(parents=True, exist_ok=True)

    years = sorted(df["year"].unique().tolist())
    embeddings_by_year: Dict[int, np.ndarray] = {}
    missing_years = []

    for year in years:
        npy_path = ds_cache / f"embeddings_{year}.npy"
        if npy_path.exists():
            arr = np.load(npy_path)
            n_expected = int((df["year"] == year).sum())
            if arr.shape[0] == n_expected:
                embeddings_by_year[int(year)] = arr
                continue
        missing_years.append(int(year))

    if missing_years:
        np.random.seed(seed)
        torch.manual_seed(seed)
        print(f"Loading embedding model {model_name} on CPU...")
        model = SentenceTransformer(model_name, device="cpu")
        for year in missing_years:
            texts = df.loc[df["year"] == year, "text"].tolist()
            print(f"  Embedding {ds_cfg.name} year {year} ({len(texts)} reviews)...")
            emb = model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=False,
                normalize_embeddings=normalize_embeddings,
                convert_to_numpy=True,
            ).astype(np.float32)
            npy_path = ds_cache / f"embeddings_{year}.npy"
            np.save(npy_path, emb)
            embeddings_by_year[year] = emb
    else:
        print(f"Loaded all cached per-year embeddings for {ds_cfg.name}.")

    return {y: embeddings_by_year[y] for y in sorted(embeddings_by_year)}
