"""End-to-end runner for unsupervised semantic drift detection."""

from __future__ import annotations

import argparse
import os
import random
import shutil
from typing import List

import numpy as np
import pandas as pd
import torch

import config
from data import load_or_prepare_dataset
from detectors import evaluate_detectors
from embed import embed_by_year
from plots import METHODS, generate_dataset_plots


def set_global_seeds(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch seeds for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_pipeline(datasets: List[str], clean: bool = False) -> None:
    """Execute data streaming, embedding, drift detection, controls, and plotting."""
    set_global_seeds(config.SEED)

    if clean:
        for d in (config.CACHE_DIR, config.RESULTS_DIR):
            if d.exists():
                shutil.rmtree(d)

    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    all_scores = []
    all_corrs = []
    all_posthoc = []

    for ds_key in datasets:
        ds_cfg = config.DATASETS[ds_key]
        print(f"\n=== Dataset: {ds_cfg.display_name} ({ds_key}) ===")

        df = load_or_prepare_dataset(ds_key)
        year_counts = df.groupby("year").size().to_dict()
        print(f"Sampled counts per year: {year_counts}")

        embeddings_by_year = embed_by_year(ds_key, df)
        artifacts = evaluate_detectors(embeddings_by_year)

        df_scores = artifacts.scores_df.copy()
        df_scores.insert(0, "dataset", ds_key)
        df_scores.insert(
            1,
            "baseline_years",
            ",".join(str(y) for y in artifacts.baseline_years),
        )
        all_scores.append(df_scores)

        corr_df = generate_dataset_plots(
            ds_key, ds_cfg.display_name, artifacts.scores_df, config.RESULTS_DIR
        )
        corr_long = corr_df.reset_index().rename(columns={"index": "method"})
        corr_long.insert(0, "dataset", ds_key)
        all_corrs.append(corr_long)

        # Optional post-hoc rating summary (never used by detectors)
        rating_stats = (
            df.groupby("year")["rating"]
            .agg(["count", "mean", "std"])
            .reset_index()
        )
        rating_stats.insert(0, "dataset", ds_key)
        all_posthoc.append(rating_stats)

        if ds_key == "yelp":
            df_years = artifacts.scores_df[~artifacts.scores_df["is_null_control"]].copy()
            df_years["year_int"] = df_years["year"].astype(int)
            pre = df_years[df_years["year_int"] < 2020]
            covid = df_years[df_years["year_int"] >= 2020]
            comp_rows = []
            for col, label in METHODS.items():
                comp_rows.append(
                    {
                        "method": label,
                        "pre_2020_mean": float(pre[col].mean()),
                        "pre_2020_max": float(pre[col].max()),
                        "covid_2020_plus_mean": float(covid[col].mean()),
                        "covid_2020_plus_max": float(covid[col].max()),
                        "covid_gt_pre_mean": bool(covid[col].mean() > pre[col].mean()),
                    }
                )
            yelp_comp_df = pd.DataFrame(comp_rows)
            yelp_comp_df.to_csv(
                config.RESULTS_DIR / "yelp_pre_vs_covid_summary.csv", index=False
            )
            print("\nYelp sanity check (pre-2020 test years vs 2020+):")
            print(yelp_comp_df.to_string(index=False))

    combined_scores = pd.concat(all_scores, ignore_index=True)
    combined_scores.to_csv(config.RESULTS_DIR / "drift_scores.csv", index=False)

    combined_corrs = pd.concat(all_corrs, ignore_index=True)
    combined_corrs.to_csv(config.RESULTS_DIR / "spearman_correlation.csv", index=False)

    combined_posthoc = pd.concat(all_posthoc, ignore_index=True)
    combined_posthoc.to_csv(config.RESULTS_DIR / "posthoc_rating_summary.csv", index=False)

    print(f"\nSaved combined drift scores to {config.RESULTS_DIR / 'drift_scores.csv'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run unsupervised semantic drift detection.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(config.DATASETS.keys()),
        choices=list(config.DATASETS.keys()),
        help="Datasets to run.",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Delete cache and results before running from scratch.",
    )
    args = parser.parse_args()
    run_pipeline(args.datasets, clean=args.clean)


if __name__ == "__main__":
    main()
