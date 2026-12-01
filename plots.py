"""Visualization and cross-method correlation plots for drift detection."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

METHODS: Dict[str, str] = {
    "ae_mse": "Autoencoder MSE",
    "jsd": "JSD (PCA)",
    "ks_stat": "KS Statistic (PCA)",
    "ad_stat": "AD Statistic (PCA)",
    "swd": "Sliced Wasserstein",
}


def _minmax_normalize(series: pd.Series) -> pd.Series:
    lo = float(series.min())
    hi = float(series.max())
    if hi - lo <= 1e-12:
        return pd.Series(np.zeros(len(series)), index=series.index)
    return (series - lo) / (hi - lo)


def generate_dataset_plots(
    dataset_key: str,
    display_name: str,
    scores_df: pd.DataFrame,
    out_dir: Path,
) -> pd.DataFrame:
    """Generate raw CI plots, min-max normalized comparison, heatmap, and Spearman corr."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    df_null = scores_df[scores_df["is_null_control"]].iloc[0]
    df_years = scores_df[~scores_df["is_null_control"]].copy()
    df_years["year_int"] = df_years["year"].astype(int)
    df_years = df_years.sort_values("year_int")
    years = df_years["year_int"].tolist()

    # 1. Raw drift plots with 95% bootstrap CI and Null Control band
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes_flat = axes.flatten()
    for idx, (col, label) in enumerate(METHODS.items()):
        ax = axes_flat[idx]
        y_val = df_years[col].to_numpy()
        y_lo = df_years[f"{col}_ci_low"].to_numpy()
        y_hi = df_years[f"{col}_ci_high"].to_numpy()

        ax.plot(years, y_val, marker="o", linewidth=2, color="#1f77b4", label="Test year")
        ax.fill_between(years, y_lo, y_hi, alpha=0.22, color="#1f77b4", label="95% CI")

        null_val = float(df_null[col])
        null_lo = float(df_null[f"{col}_ci_low"])
        null_hi = float(df_null[f"{col}_ci_high"])
        ax.axhline(null_val, color="#d62728", linestyle="--", linewidth=1.5, label="Null control")
        ax.axhspan(null_lo, null_hi, color="#d62728", alpha=0.12)

        if dataset_key == "yelp" and 2020 in years:
            ax.axvline(2019.5, color="#555555", linestyle=":", linewidth=1.2)

        ax.set_title(label, fontsize=11, fontweight="bold")
        ax.set_xlabel("Year")
        ax.set_ylabel("Raw Score")
        ax.set_xticks(years)
        ax.tick_params(axis="x", rotation=45)
        if idx == 0:
            ax.legend(fontsize=8, loc="upper left")

    axes_flat[-1].axis("off")
    fig.suptitle(f"{display_name}: Raw Drift Scores vs. Null Control (95% Bootstrap CI)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / f"{dataset_key}_raw_drift.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 2. Min-max normalized line plot (including null control in normalization range)
    norm_df = pd.DataFrame(index=scores_df.index)
    norm_df["year"] = scores_df["year"]
    norm_df["is_null_control"] = scores_df["is_null_control"]
    for col in METHODS:
        norm_df[col] = _minmax_normalize(scores_df[col])

    norm_years = norm_df[~norm_df["is_null_control"]].copy()
    norm_years["year_int"] = norm_years["year"].astype(int)
    norm_years = norm_years.sort_values("year_int")

    fig, ax = plt.subplots(figsize=(10, 5.5))
    palette = sns.color_palette("tab10", n_colors=len(METHODS))
    for color, (col, label) in zip(palette, METHODS.items()):
        ax.plot(
            norm_years["year_int"],
            norm_years[col],
            marker="o",
            linewidth=2,
            color=color,
            label=label,
        )
    if dataset_key == "yelp" and 2020 in years:
        ax.axvline(2019.5, color="#333333", linestyle="--", linewidth=1.3, label="Pre-2020 / 2020+")
    ax.set_title(f"{display_name}: Min-Max Normalized Drift Scores Across Methods", fontsize=12, fontweight="bold")
    ax.set_xlabel("Year")
    ax.set_ylabel("Normalized Drift Score [0, 1]")
    ax.set_xticks(years)
    ax.set_ylim(-0.05, 1.08)
    ax.legend(loc="best", frameon=True)
    fig.tight_layout()
    fig.savefig(out_dir / f"{dataset_key}_normalized_drift.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 3. Heatmap comparing methods across null control + years
    heat_df = norm_df.set_index("year")[list(METHODS.keys())].rename(columns=METHODS)
    fig, ax = plt.subplots(figsize=(9, max(4.5, 0.55 * len(heat_df))))
    sns.heatmap(
        heat_df,
        annot=True,
        fmt=".2f",
        cmap="YlOrRd",
        vmin=0.0,
        vmax=1.0,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title(f"{display_name}: Normalized Drift Score Heatmap", fontsize=12, fontweight="bold")
    ax.set_ylabel("Period")
    ax.set_xlabel("Detector")
    fig.tight_layout()
    fig.savefig(out_dir / f"{dataset_key}_method_heatmap.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 4. Spearman rank correlation across test years
    corr_df = df_years[list(METHODS.keys())].rename(columns=METHODS).corr(method="spearman")
    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    sns.heatmap(
        corr_df,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title(f"{display_name}: Spearman Correlation Between Methods", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / f"{dataset_key}_spearman_corr.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    return corr_df
