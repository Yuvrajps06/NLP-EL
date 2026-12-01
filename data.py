"""Dataset streaming, text cleaning, year grouping, and fixed-size sampling."""

from __future__ import annotations

import datetime
import html
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import fsspec
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests

import config

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")


def clean_text(text: str, lowercase: bool = config.LOWERCASE) -> str:
    """Strip HTML tags/entities, URLs, and extra whitespace from review text."""
    if not isinstance(text, str):
        return ""
    cleaned = html.unescape(text)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    if lowercase:
        cleaned = cleaned.lower()
    return cleaned


def _sample_fixed_per_year(
    records_by_year: Dict[int, List[dict]],
    target_years: List[int],
    samples_per_year: int,
    seed: int,
) -> pd.DataFrame:
    """Sample exactly `samples_per_year` cleaned reviews per eligible year."""
    frames = []
    for year in sorted(target_years):
        rows = records_by_year.get(year, [])
        if len(rows) < samples_per_year:
            print(
                f"  [warn] Year {year} has only {len(rows)} cleaned reviews "
                f"(< {samples_per_year}); skipping year."
            )
            continue
        df_y = pd.DataFrame(rows)
        rng = np.random.default_rng(seed + year)
        chosen_idx = rng.choice(len(df_y), size=samples_per_year, replace=False)
        chosen_idx.sort()
        df_sampled = df_y.iloc[chosen_idx].reset_index(drop=True)
        frames.append(df_sampled)
    if not frames:
        raise RuntimeError("No years met the minimum samples_per_year threshold.")
    return pd.concat(frames, ignore_index=True)


def _load_amazon_stream(
    ds_cfg: config.DatasetConfig,
    samples_per_year: int,
    min_char_length: int,
    lowercase: bool,
    seed: int,
) -> pd.DataFrame:
    """Stream Amazon Reviews 2023 category JSONL without downloading full file."""
    target_set = set(ds_cfg.target_years)
    pool_target = int(samples_per_year * 1.2)
    records_by_year: Dict[int, List[dict]] = defaultdict(list)

    print(f"Streaming {ds_cfg.display_name} from Hugging Face...")
    n_scanned = 0
    with requests.get(ds_cfg.amazon_url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines(decode_unicode=True):
            if not line:
                continue
            n_scanned += 1
            obj = json.loads(line)
            ts = obj.get("timestamp")
            raw_text = obj.get("text")
            if ts is None or not raw_text:
                continue
            year = datetime.datetime.fromtimestamp(
                ts / 1000.0, tz=datetime.timezone.utc
            ).year
            if year not in target_set:
                continue
            cleaned = clean_text(raw_text, lowercase=lowercase)
            if len(cleaned) < min_char_length:
                continue
            records_by_year[year].append(
                {
                    "year": int(year),
                    "text": cleaned,
                    "rating": float(obj["rating"]) if obj.get("rating") is not None else np.nan,
                }
            )
            if n_scanned % 25000 == 0:
                counts = {y: len(records_by_year[y]) for y in sorted(target_set)}
                print(f"  scanned {n_scanned} rows; year counts={counts}")
            if all(len(records_by_year[y]) >= pool_target for y in target_set):
                print(f"  reached pool target ({pool_target}/year) after {n_scanned} rows.")
                break
            if n_scanned >= ds_cfg.max_stream_rows:
                print(f"  reached max_stream_rows={ds_cfg.max_stream_rows}.")
                break

    counts = {y: len(records_by_year[y]) for y in sorted(target_set)}
    print(f"  final streamed pool counts: {counts}")
    return _sample_fixed_per_year(
        records_by_year, ds_cfg.target_years, samples_per_year, seed
    )


def _load_yelp_parquet(
    ds_cfg: config.DatasetConfig,
    samples_per_year: int,
    min_char_length: int,
    lowercase: bool,
    seed: int,
) -> pd.DataFrame:
    """Read selected Parquet row groups from Yelp Open Dataset via HTTP range requests."""
    target_set = set(ds_cfg.target_years)
    records_by_year: Dict[int, List[dict]] = defaultdict(list)

    print(f"Streaming {ds_cfg.display_name} Parquet row groups from Hugging Face...")
    fs = fsspec.filesystem("https")
    for shard_name, row_groups in ds_cfg.yelp_shard_rgs:
        url = f"{ds_cfg.yelp_base_url}/{shard_name}"
        with fs.open(url, "rb") as f:
            pf = pq.ParquetFile(f)
            for rg_idx in row_groups:
                tbl = pf.read_row_group(rg_idx, columns=["date", "text", "stars"])
                df_rg = tbl.to_pandas()
                df_rg["year"] = pd.to_datetime(df_rg["date"]).dt.year
                df_rg = df_rg[df_rg["year"].isin(target_set)]
                for row in df_rg.itertuples(index=False):
                    cleaned = clean_text(row.text, lowercase=lowercase)
                    if len(cleaned) < min_char_length:
                        continue
                    records_by_year[int(row.year)].append(
                        {
                            "year": int(row.year),
                            "text": cleaned,
                            "rating": float(row.stars) if pd.notna(row.stars) else np.nan,
                        }
                    )
                print(f"  read {shard_name} row_group {rg_idx} ({len(df_rg)} target-year rows)")

    counts = {y: len(records_by_year[y]) for y in sorted(target_set)}
    print(f"  final Yelp pool counts: {counts}")
    return _sample_fixed_per_year(
        records_by_year, ds_cfg.target_years, samples_per_year, seed
    )


def load_or_prepare_dataset(
    dataset_key: str,
    samples_per_year: int = config.SAMPLES_PER_YEAR,
    min_char_length: int = config.MIN_CHAR_LENGTH,
    lowercase: bool = config.LOWERCASE,
    seed: int = config.SEED,
    cache_dir: Path = config.CACHE_DIR,
) -> pd.DataFrame:
    """Load cached sampled reviews or stream, clean, and sample from Hugging Face."""
    ds_cfg = config.DATASETS[dataset_key]
    ds_cache = cache_dir / ds_cfg.name
    ds_cache.mkdir(parents=True, exist_ok=True)
    cache_file = ds_cache / f"samples_n{samples_per_year}_seed{seed}.parquet"

    if cache_file.exists():
        print(f"Loaded cached samples from {cache_file}")
        return pd.read_parquet(cache_file)

    if ds_cfg.source_type == "amazon_jsonl_stream":
        df = _load_amazon_stream(
            ds_cfg, samples_per_year, min_char_length, lowercase, seed
        )
    elif ds_cfg.source_type == "yelp_parquet_rgs":
        df = _load_yelp_parquet(
            ds_cfg, samples_per_year, min_char_length, lowercase, seed
        )
    else:
        raise ValueError(f"Unknown source_type: {ds_cfg.source_type}")

    df.to_parquet(cache_file, index=False)
    print(f"Saved {len(df)} sampled reviews to {cache_file}")
    return df
