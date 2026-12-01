"""Streamlit frontend for project details and live text drift inspection."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sentence_transformers import SentenceTransformer

import config
from data import clean_text
from detectors import (
    BaselineDetectorState,
    fit_baseline_state,
    score_embeddings_against_baseline,
)
from plots import METHODS


st.set_page_config(
    page_title="Unsupervised Semantic Drift Detection",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading MiniLM sentence embedder...")
def load_embedder() -> SentenceTransformer:
    return SentenceTransformer(config.EMBED_MODEL, device="cpu")


@st.cache_resource(show_spinner="Loading cached baseline & fitting detectors...")
def load_dataset_state(
    dataset_key: str,
) -> Tuple[BaselineDetectorState, pd.DataFrame, np.ndarray]:
    """Load cached baseline samples/embeddings and fit baseline-only detectors."""
    ds_cfg = config.DATASETS[dataset_key]
    ds_cache = config.CACHE_DIR / ds_cfg.name
    samples_path = ds_cache / f"samples_n{config.SAMPLES_PER_YEAR}_seed{config.SEED}.parquet"
    if not samples_path.exists():
        raise FileNotFoundError(
            f"Missing cached samples at {samples_path}. Run `python run_all.py` first."
        )

    df_samples = pd.read_parquet(samples_path)
    years = sorted(df_samples["year"].unique().tolist())
    embeddings_by_year: Dict[int, np.ndarray] = {}
    for y in years:
        npy_path = ds_cache / f"embeddings_{y}.npy"
        if not npy_path.exists():
            raise FileNotFoundError(
                f"Missing cached embeddings at {npy_path}. Run `python run_all.py` first."
            )
        embeddings_by_year[int(y)] = np.load(npy_path)

    state = fit_baseline_state(embeddings_by_year)
    base_df = df_samples[df_samples["year"].isin(state.baseline_years)].reset_index(drop=True)
    base_embs = np.vstack([embeddings_by_year[y] for y in state.baseline_years])
    return state, base_df, base_embs


@st.cache_data
def load_results_csvs() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    drift_df = pd.read_csv(config.RESULTS_DIR / "drift_scores.csv")
    corr_df = pd.read_csv(config.RESULTS_DIR / "spearman_correlation.csv")
    yelp_comp = pd.read_csv(config.RESULTS_DIR / "yelp_pre_vs_covid_summary.csv")
    posthoc = pd.read_csv(config.RESULTS_DIR / "posthoc_rating_summary.csv")
    return drift_df, corr_df, yelp_comp, posthoc


def embed_texts(texts: list[str]) -> np.ndarray:
    model = load_embedder()
    return model.encode(
        texts,
        batch_size=config.EMBED_BATCH_SIZE,
        show_progress_bar=False,
        normalize_embeddings=config.NORMALIZE_EMBEDDINGS,
        convert_to_numpy=True,
    ).astype(np.float32)


def _format_ci_table(df_ds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in df_ds.iterrows():
        rows.append(
            {
                "Period": r["year"],
                "AE MSE (CI)": f"{r['ae_mse']:.6f} [{r['ae_mse_ci_low']:.6f}, {r['ae_mse_ci_high']:.6f}]",
                "AE >p95": f"{r['ae_frac_p95']:.3f}",
                "JSD (CI)": f"{r['jsd']:.5f} [{r['jsd_ci_low']:.5f}, {r['jsd_ci_high']:.5f}]",
                "KS Stat (sig%)": f"{r['ks_stat']:.4f} ({r['ks_sig_frac']*100:.0f}%)",
                "AD Stat (sig%)": f"{r['ad_stat']:.2f} ({r['ad_sig_frac']*100:.0f}%)",
                "SWD (CI)": f"{r['swd']:.5f} [{r['swd_ci_low']:.5f}, {r['swd_ci_high']:.5f}]",
                "Detected (AE/JSD/KS/AD/SWD)": "/".join(
                    "Y" if bool(r[f"{m}_detected"]) else "N"
                    for m in ["ae_mse", "jsd", "ks_stat", "ad_stat", "swd"]
                ),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    st.title("Unsupervised Semantic Drift Detection")
    st.caption(
        "Detect semantic distribution shifts in time-stamped text using MiniLM embeddings, "
        "a baseline-only Autoencoder, PCA statistical tests (JSD, KS, AD), and Sliced Wasserstein Distance."
    )

    with st.sidebar:
        st.header("Configuration")
        dataset_key = st.selectbox(
            "Dataset Baseline",
            options=list(config.DATASETS.keys()),
            format_func=lambda k: config.DATASETS[k].display_name,
        )
        ds_cfg = config.DATASETS[dataset_key]
        st.markdown(
            f"""
- **Embedder**: `{config.EMBED_MODEL}` (384-dim)
- **Sampling**: `{config.SAMPLES_PER_YEAR:,}` / year (`seed={config.SEED}`)
- **Baseline**: first `{config.BASELINE_YEARS_COUNT}` years (`2013–2015`)
- **Held-out Calibration**: `{int(config.BASELINE_VAL_FRAC * 100)}%`
- **PCA Components**: `{config.PCA_COMPONENTS}` | **JSD Bins**: `{config.JSD_BINS}`
- **SWD Projections**: `{config.SWD_PROJECTIONS}`
- **Bootstrap**: `{config.BOOTSTRAP_RESAMPLES}` resamples (`α={config.ALPHA}`, Holm)
            """
        )

    results_file = config.RESULTS_DIR / "drift_scores.csv"
    if not results_file.exists():
        st.error(
            "Precomputed results not found in `results/drift_scores.csv`. "
            "Run `.venv/bin/python run_all.py` first."
        )
        return

    drift_df, corr_df, yelp_comp, posthoc = load_results_csvs()
    df_ds = drift_df[drift_df["dataset"] == dataset_key].copy()
    null_row = df_ds[df_ds["is_null_control"]].iloc[0]

    try:
        state, base_df, base_embs = load_dataset_state(dataset_key)
        cache_ready = True
    except FileNotFoundError as exc:
        cache_ready = False
        st.warning(str(exc))

    tab_live, tab_results, tab_overview = st.tabs(
        ["Live Text Drift Inspector", "Results & Plots", "Project Details & Method"]
    )

    # ------------------------------------------------------------------
    # TAB 1: LIVE TEXT DRIFT INSPECTOR
    # ------------------------------------------------------------------
    with tab_live:
        st.subheader(f"Test Actual Text Against {ds_cfg.display_name} Baseline (2013–2015)")
        if not cache_ready:
            st.stop()

        mode = st.radio(
            "Input Mode",
            ["Single Review (Per-Sample Drift Score)", "Batch of Reviews (All 5 Detectors)"],
            horizontal=True,
        )

        if mode.startswith("Single"):
            if dataset_key == "yelp":
                presets = {
                    "Custom input": "",
                    "Typical 2014-style restaurant review": (
                        "Great neighborhood spot for brunch. The eggs benedict and hash browns "
                        "came out hot, and our server kept the coffee refilled the whole time."
                    ),
                    "2020 pandemic / curbside-style review": (
                        "Ordered contactless curbside pickup during lockdown. Everyone wore masks, "
                        "QR code menu worked smoothly, and the takeout packaging kept everything warm."
                    ),
                    "Out-of-domain tech/crypto text (strong shift)": (
                        "Deployed a quantized transformer model using LoRA adapters on multi-GPU "
                        "clusters with Kubernetes autoscaling and vector database retrieval."
                    ),
                }
            else:
                presets = {
                    "Custom input": "",
                    "Typical 2014-style electronics review": (
                        "Works great with my laptop and TV. Build quality feels solid for the price "
                        "and the HDMI cable arrived quickly in simple packaging."
                    ),
                    "2022-style USB-C / smart-home review": (
                        "Fast 100W GaN USB-C PD charging for my MacBook Pro and Steam Deck. "
                        "Pairs over Matter and Wi-Fi 6 without needing a separate smart home hub."
                    ),
                    "Out-of-domain restaurant review (strong shift)": (
                        "The waiter forgot our appetizer and the pasta was lukewarm, though the "
                        "tiramisu and espresso at the end of dinner were delicious."
                    ),
                }

            preset_choice = st.selectbox("Load an example or write your own:", list(presets.keys()))
            default_txt = presets[preset_choice]
            user_text = st.text_area(
                "Enter review or text:",
                value=default_txt,
                height=120,
                placeholder="Type or paste text here...",
            )

            if st.button("Score Text Drift", type="primary"):
                cleaned = clean_text(user_text, lowercase=config.LOWERCASE)
                if len(cleaned) < config.MIN_CHAR_LENGTH:
                    st.warning(
                        f"Cleaned text is shorter than MIN_CHAR_LENGTH={config.MIN_CHAR_LENGTH} chars "
                        f"({len(cleaned)} chars). Enter a longer sentence."
                    )
                else:
                    emb = embed_texts([cleaned])
                    res = score_embeddings_against_baseline(state, emb)
                    ae_err = float(res["ae_errors"][0])
                    ae_pct = float(res["ae_percentiles"][0])
                    is_outlier = bool(res["ae_above_p95"][0])
                    pca_norm = float(res["pca_z_norms"][0])
                    cos_dist = float(res["centroid_cosine_dists"][0])

                    st.caption(f"Cleaned text ({len(cleaned)} chars): {cleaned}")

                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric(
                        "Autoencoder MSE",
                        f"{ae_err:.6f}",
                        delta=f"{ae_err - state.p95_thresh:+.6f} vs p95",
                        delta_color="inverse",
                    )
                    c2.metric("Baseline Error Percentile", f"{ae_pct:.1f}%")
                    c3.metric(
                        "Out-of-Manifold (>p95)",
                        "YES (Anomalous)" if is_outlier else "NO (In-Baseline)",
                    )
                    c4.metric(
                        "PCA Z-Norm (p95=" + f"{state.z_cal_norm_p95:.2f})",
                        f"{pca_norm:.2f}",
                    )

                    if is_outlier:
                        st.error(
                            f"Reconstruction error ({ae_err:.6f}) exceeds the baseline 95th percentile "
                            f"threshold ({state.p95_thresh:.6f}, {ae_pct:.1f}th percentile). "
                            "Relative to 2013–2015 reviews, this phrasing/topic is unfamiliar to the baseline autoencoder."
                        )
                    else:
                        st.success(
                            f"Reconstruction error ({ae_err:.6f}) is within the baseline 95th percentile "
                            f"({state.p95_thresh:.6f}, {ae_pct:.1f}th percentile). "
                            "This text sits comfortably inside the 2013–2015 semantic manifold."
                        )

                    col_l, col_r = st.columns(2)
                    with col_l:
                        fig, ax = plt.subplots(figsize=(6, 3.6))
                        ax.hist(
                            state.err_cal,
                            bins=45,
                            density=True,
                            alpha=0.6,
                            color="#4c72b0",
                            label="Baseline cal (2013–2015)",
                        )
                        ax.axvline(
                            state.p95_thresh,
                            color="#dd8452",
                            linestyle="--",
                            linewidth=1.6,
                            label=f"Baseline p95 ({state.p95_thresh:.5f})",
                        )
                        ax.axvline(
                            ae_err,
                            color="#c44e52",
                            linewidth=2.2,
                            label=f"Your input ({ae_err:.5f})",
                        )
                        ax.set_title("Your Text vs. Held-Out Baseline AE Error")
                        ax.set_xlabel("Autoencoder MSE")
                        ax.set_ylabel("Density")
                        ax.legend(fontsize=8)
                        fig.tight_layout()
                        st.pyplot(fig)
                        plt.close(fig)

                    with col_r:
                        z_scores = res["z_target"][0] / state.pca_std
                        fig, ax = plt.subplots(figsize=(6, 3.6))
                        pcs = [f"PC{i+1}" for i in range(len(z_scores))]
                        colors = ["#c44e52" if abs(v) > 2 else "#4c72b0" for v in z_scores]
                        ax.bar(pcs, z_scores, color=colors)
                        ax.axhline(2.0, color="#888888", linestyle=":", linewidth=1)
                        ax.axhline(-2.0, color="#888888", linestyle=":", linewidth=1)
                        ax.set_title(
                            f"Standardized PCA Coordinates (Centroid cos dist={cos_dist:.3f})"
                        )
                        ax.set_ylabel("z-score vs. baseline")
                        ax.tick_params(axis="x", rotation=45)
                        fig.tight_layout()
                        st.pyplot(fig)
                        plt.close(fig)

                    # Nearest baseline reviews
                    sims = base_embs @ emb[0]
                    top_idx = np.argsort(sims)[-3:][::-1]
                    st.markdown("**Closest Reviews in Baseline (2013–2015)**")
                    nn_rows = [
                        {
                            "Year": int(base_df.iloc[i]["year"]),
                            "Cosine Similarity": round(float(sims[i]), 4),
                            "Baseline Review": base_df.iloc[i]["text"][:260],
                        }
                        for i in top_idx
                    ]
                    st.dataframe(pd.DataFrame(nn_rows), width="stretch", hide_index=True)
                    st.info(
                        "Note: Two-sample distribution detectors (JSD, KS, AD, SWD) compare an entire "
                        "sample distribution against the baseline and require multiple texts. Switch to "
                        "**Batch of Reviews** above to run all 5 detectors."
                    )

        else:
            st.markdown(
                "Paste multiple reviews (**one per line**, minimum 5, recommended ≥ 20), "
                "upload a `.txt` file, or load a sample batch from the cached dataset."
            )
            col_a, col_b = st.columns([2, 1])
            with col_b:
                avail_years = sorted(state.test_years)
                load_yr = st.selectbox("Or load 200 cached reviews from year:", avail_years)
                if st.button("Load Year Sample into Editor"):
                    samples_path = (
                        config.CACHE_DIR
                        / ds_cfg.name
                        / f"samples_n{config.SAMPLES_PER_YEAR}_seed{config.SEED}.parquet"
                    )
                    df_all = pd.read_parquet(samples_path)
                    yr_texts = (
                        df_all[df_all["year"] == load_yr]["text"]
                        .head(200)
                        .str.replace("\n", " ")
                        .tolist()
                    )
                    st.session_state["batch_text_area"] = "\n".join(yr_texts)

                uploaded = st.file_uploader("Or upload .txt (1 review/line)", type=["txt"])
                if uploaded is not None:
                    st.session_state["batch_text_area"] = uploaded.read().decode("utf-8", errors="ignore")

            with col_a:
                if "batch_text_area" not in st.session_state:
                    st.session_state["batch_text_area"] = "\n".join(
                        [
                            "Ordered contactless curbside pickup during lockdown; masks required inside.",
                            "QR code menu on the table worked smoothly and patio seating felt safe.",
                            "Delivery took an hour due to driver shortages, packaging sealed tight.",
                            "Takeout boxes kept the ramen broth separate from noodles—great pandemic setup.",
                            "Dining room closed for indoor seating, only outdoor heaters and takeout window.",
                        ] * 4
                    )
                batch_raw = st.text_area(
                    "Reviews (one per line):",
                    key="batch_text_area",
                    height=220,
                )

            if st.button("Run All 5 Drift Detectors on Batch", type="primary"):
                raw_lines = [ln.strip() for ln in batch_raw.splitlines() if ln.strip()]
                cleaned_lines = [
                    clean_text(ln, lowercase=config.LOWERCASE) for ln in raw_lines
                ]
                cleaned_lines = [c for c in cleaned_lines if len(c) >= config.MIN_CHAR_LENGTH]

                if len(cleaned_lines) < 5:
                    st.error(
                        f"Only {len(cleaned_lines)} valid reviews (>= {config.MIN_CHAR_LENGTH} chars). "
                        "Provide at least 5 reviews (≥ 20 recommended)."
                    )
                else:
                    if len(cleaned_lines) < 200:
                        st.warning(
                            f"Batch has N={len(cleaned_lines)} reviews, whereas historical NULL_CONTROL "
                            f"was calibrated at N={config.SAMPLES_PER_YEAR:,}. Small batches have higher "
                            "finite-sample variance in JSD/KS/AD/SWD; interpret against the caveat."
                        )
                    embs = embed_texts(cleaned_lines)
                    res = score_embeddings_against_baseline(state, embs)

                    comp = pd.DataFrame(
                        [
                            {
                                "Detector": "Autoencoder MSE",
                                "Your Batch": f"{res['ae_mse']:.6f} (>p95: {res['ae_frac_p95']:.3f})",
                                "Null Control (95% CI)": f"{null_row['ae_mse']:.6f} [{null_row['ae_mse_ci_low']:.6f}, {null_row['ae_mse_ci_high']:.6f}]",
                                "Exceeds Null CI Upper": bool(res["ae_mse"] > null_row["ae_mse_ci_high"]),
                            },
                            {
                                "Detector": "JSD (PCA)",
                                "Your Batch": f"{res['jsd']:.5f}",
                                "Null Control (95% CI)": f"{null_row['jsd']:.5f} [{null_row['jsd_ci_low']:.5f}, {null_row['jsd_ci_high']:.5f}]",
                                "Exceeds Null CI Upper": bool(res["jsd"] > null_row["jsd_ci_high"]),
                            },
                            {
                                "Detector": "KS Statistic (PCA)",
                                "Your Batch": f"{res['ks_stat']:.4f} (sig={res['ks_sig_frac']*100:.0f}%)",
                                "Null Control (95% CI)": f"{null_row['ks_stat']:.4f} [{null_row['ks_stat_ci_low']:.4f}, {null_row['ks_stat_ci_high']:.4f}]",
                                "Exceeds Null CI Upper": bool(res["ks_stat"] > null_row["ks_stat_ci_high"]),
                            },
                            {
                                "Detector": "AD Statistic (PCA)",
                                "Your Batch": f"{res['ad_stat']:.2f} (sig={res['ad_sig_frac']*100:.0f}%)",
                                "Null Control (95% CI)": f"{null_row['ad_stat']:.2f} [{null_row['ad_stat_ci_low']:.2f}, {null_row['ad_stat_ci_high']:.2f}]",
                                "Exceeds Null CI Upper": bool(res["ad_stat"] > null_row["ad_stat_ci_high"]),
                            },
                            {
                                "Detector": "Sliced Wasserstein",
                                "Your Batch": f"{res['swd']:.5f}",
                                "Null Control (95% CI)": f"{null_row['swd']:.5f} [{null_row['swd_ci_low']:.5f}, {null_row['swd_ci_high']:.5f}]",
                                "Exceeds Null CI Upper": bool(res["swd"] > null_row["swd_ci_high"]),
                            },
                        ]
                    )
                    st.dataframe(comp, width="stretch", hide_index=True)

                    # Compare batch score normalized against historical [null, max]
                    norm_vals = {}
                    for col, label in METHODS.items():
                        lo = float(df_ds[col].min())
                        hi = float(df_ds[col].max())
                        val = float(res[col])
                        norm_vals[label] = (val - lo) / max(hi - lo, 1e-12)
                    fig, ax = plt.subplots(figsize=(8, 3.4))
                    labels = list(norm_vals.keys())
                    vals = list(norm_vals.values())
                    ax.barh(labels, vals, color="#1f77b4")
                    ax.axvline(0.0, color="#d62728", linestyle="--", label="Null Control (0.0)")
                    ax.axvline(1.0, color="#2ca02c", linestyle=":", label="Historical Peak (1.0)")
                    ax.set_xlabel("Position Relative to [Null Control, Historical Peak]")
                    ax.set_title(f"Batch Drift Profile (N={len(cleaned_lines)})")
                    ax.legend(fontsize=8)
                    fig.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)

    # ------------------------------------------------------------------
    # TAB 2: RESULTS & PLOTS
    # ------------------------------------------------------------------
    with tab_results:
        st.subheader(f"{ds_cfg.display_name} — Drift Scores & Controls")
        st.dataframe(_format_ci_table(df_ds), width="stretch", hide_index=True)

        if dataset_key == "yelp":
            st.markdown("**Yelp Pre-2020 (`2016–2019`) vs. `2020–2021` Sanity Check**")
            st.dataframe(yelp_comp, width="stretch", hide_index=True)

        col1, col2 = st.columns(2)
        with col1:
            st.image(
                str(config.RESULTS_DIR / f"{dataset_key}_raw_drift.png"),
                caption="Raw drift scores vs. Null Control (95% bootstrap CI)",
            )
            st.image(
                str(config.RESULTS_DIR / f"{dataset_key}_method_heatmap.png"),
                caption="Min–max normalized drift heatmap across years & methods",
            )
        with col2:
            st.image(
                str(config.RESULTS_DIR / f"{dataset_key}_normalized_drift.png"),
                caption="Min–max normalized trajectory comparison",
            )
            st.image(
                str(config.RESULTS_DIR / f"{dataset_key}_spearman_corr.png"),
                caption="Spearman rank correlation between detectors across test years",
            )

        st.markdown("**Optional Post-Hoc Star Rating Summary (Never Used by Detectors)**")
        st.dataframe(
            posthoc[posthoc["dataset"] == dataset_key],
            width="stretch",
            hide_index=True,
        )

    # ------------------------------------------------------------------
    # TAB 3: PROJECT DETAILS & METHOD
    # ------------------------------------------------------------------
    with tab_overview:
        st.subheader("Project Architecture & Methodological Controls")
        st.markdown(
            """
### Pipeline
`Streamed Text -> Clean & Group by Year -> Fixed Sample (5,000/yr) -> MiniLM (384-dim) -> Baseline-Only Fit -> 5 Drift Detectors + Controls`

### Detectors
1. **Autoencoder MSE (`ae_mse`, `ae_frac_p95`)**: Symmetric MLP (`384→128→32→128→384`) trained strictly on 80% of baseline embeddings (`2013–2015`). Scores out-of-manifold reconstruction error and the fraction exceeding the held-out calibration 95th percentile (`p95`).
2. **Jensen–Shannon Divergence (`jsd`)**: Fits 15-component PCA on baseline training split only, builds 25 baseline-quantile shared bins per PC, and averages base-2 JSD across components.
3. **Two-Sample KS Test (`ks_stat`, `ks_sig_frac`)**: Per-PC two-sample Kolmogorov–Smirnov statistic plus Holm-Bonferroni corrected significant fraction (`α=0.05`).
4. **Anderson–Darling Test (`ad_stat`, `ad_sig_frac`)**: Tail-sensitive `scipy.stats.anderson_ksamp` statistic across the 15 baseline PCs with Holm correction.
5. **Sliced Wasserstein Distance (`swd`)**: Average 1D Wasserstein-1 distance across 200 fixed-seed random unit projections in the full 384-dim embedding space.

### Strict Anti-Leakage & Statistical Controls
- **No leakage**: Autoencoder, PCA, and `p95` thresholds never see non-baseline data.
- **Null Control**: Random half-split of the baseline (`7,500` vs `7,500` for distribution tests, matching the effective `1/15000 + 1/5000` sample variance; held-out calibration split halves for AE).
- **Bootstrap 95% CIs**: 30 bias-centered bootstrap resamples per period. Drift is claimed only when `year_ci_low > null_ci_high`.
- **Effect sizes over p-values**: KS and AD effect-size statistics are always reported alongside Holm-corrected significance fractions.
            """
        )
        readme_path = config.ROOT_DIR / "README.md"
        if readme_path.exists():
            with st.expander("View Full README.md"):
                st.markdown(readme_path.read_text())


if __name__ == "__main__":
    main()
