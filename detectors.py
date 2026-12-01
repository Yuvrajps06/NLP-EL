"""Unsupervised drift detectors, null control, and bootstrap confidence intervals."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import stats
from scipy.spatial.distance import jensenshannon
from sklearn.decomposition import PCA
from torch.utils.data import DataLoader, TensorDataset

import config


class EmbeddingAutoencoder(nn.Module):
    """Symmetric MLP autoencoder for 384-dim sentence embeddings."""

    def __init__(self, input_dim: int, hidden_dims: Tuple[int, int]) -> None:
        super().__init__()
        h1, h2 = hidden_dims
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, h1),
            nn.ReLU(),
            nn.Linear(h1, h2),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(h2, h1),
            nn.ReLU(),
            nn.Linear(h1, input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


def holm_adjust(pvals: np.ndarray) -> np.ndarray:
    """Compute Holm-Bonferroni step-down adjusted p-values."""
    m = len(pvals)
    order = np.argsort(pvals)
    sorted_p = np.asarray(pvals, dtype=np.float64)[order]
    adj_sorted = np.maximum.accumulate((m - np.arange(m)) * sorted_p)
    adj_sorted = np.clip(adj_sorted, 0.0, 1.0)
    adj = np.empty_like(adj_sorted)
    adj[order] = adj_sorted
    return adj


def _train_autoencoder(
    x_train: np.ndarray,
    x_cal: np.ndarray,
    hidden_dims: Tuple[int, int],
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    seed: int,
) -> EmbeddingAutoencoder:
    """Train autoencoder strictly on baseline training split."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = EmbeddingAutoencoder(x_train.shape[1], hidden_dims)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.MSELoss()

    ds = TensorDataset(torch.from_numpy(x_train.astype(np.float32)))
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, generator=gen)

    model.train()
    for _ in range(epochs):
        for (batch_x,) in loader:
            optimizer.zero_grad()
            recon = model(batch_x)
            loss = criterion(recon, batch_x)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        cal_t = torch.from_numpy(x_cal.astype(np.float32))
        cal_loss = criterion(model(cal_t), cal_t).item()
    print(f"  Autoencoder trained on {len(x_train)} baseline samples (cal MSE={cal_loss:.6f})")
    return model


def _ae_errors(model: EmbeddingAutoencoder, x: np.ndarray) -> np.ndarray:
    """Compute per-sample MSE reconstruction error."""
    model.eval()
    with torch.no_grad():
        t = torch.from_numpy(x.astype(np.float32))
        recon = model(t).numpy()
    return np.mean((x - recon) ** 2, axis=1)


def _compute_jsd_bins(z_ref: np.ndarray, n_bins: int) -> List[np.ndarray]:
    """Build baseline-only quantile bin edges with +/-inf outer boundaries."""
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges_list = []
    for j in range(z_ref.shape[1]):
        edges = np.quantile(z_ref[:, j], quantiles)
        edges = np.unique(edges)
        edges[0] = -np.inf
        edges[-1] = np.inf
        edges_list.append(edges)
    return edges_list


def _score_jsd(
    z_ref: np.ndarray, z_target: np.ndarray, bin_edges: List[np.ndarray]
) -> float:
    """Mean Jensen-Shannon divergence (base-2) across PCA components."""
    jsds = []
    for j, edges in enumerate(bin_edges):
        c_ref, _ = np.histogram(z_ref[:, j], bins=edges)
        c_tgt, _ = np.histogram(z_target[:, j], bins=edges)
        p = (c_ref.astype(np.float64) + 1e-10)
        q = (c_tgt.astype(np.float64) + 1e-10)
        p /= p.sum()
        q /= q.sum()
        js_dist = jensenshannon(p, q, base=2.0)
        jsds.append(float(js_dist ** 2))
    return float(np.mean(jsds))


def _score_ks(
    z_ref: np.ndarray, z_target: np.ndarray, alpha: float
) -> Tuple[float, float]:
    """Mean two-sample KS statistic and Holm-corrected significant fraction."""
    stat_vals = []
    pvals = []
    for j in range(z_ref.shape[1]):
        res = stats.ks_2samp(z_ref[:, j], z_target[:, j])
        stat_vals.append(float(res.statistic))
        pvals.append(float(res.pvalue))
    adj_p = holm_adjust(np.array(pvals))
    return float(np.mean(stat_vals)), float(np.mean(adj_p < alpha))


def _score_ad(
    z_ref: np.ndarray, z_target: np.ndarray, alpha: float
) -> Tuple[float, float]:
    """Mean k-sample Anderson-Darling statistic and Holm-corrected significant fraction."""
    stat_vals = []
    pvals = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for j in range(z_ref.shape[1]):
            res = stats.anderson_ksamp([z_ref[:, j], z_target[:, j]], variant="midrank")
            stat_vals.append(float(res.statistic))
            pvals.append(float(res.pvalue))
    adj_p = holm_adjust(np.array(pvals))
    return float(np.mean(stat_vals)), float(np.mean(adj_p < alpha))


def _score_swd(p_ref: np.ndarray, p_target: np.ndarray) -> float:
    """Mean 1D Wasserstein-1 distance across precomputed random projections."""
    n_ref, n_tgt = len(p_ref), len(p_target)
    if n_ref == n_tgt:
        return float(
            np.mean(np.abs(np.sort(p_ref, axis=0) - np.sort(p_target, axis=0)))
        )
    if n_ref > n_tgt and n_ref % n_tgt == 0:
        r = n_ref // n_tgt
        a = np.sort(p_ref, axis=0)
        b = np.repeat(np.sort(p_target, axis=0), r, axis=0)
        return float(np.mean(np.abs(a - b)))
    dists = [
        stats.wasserstein_distance(p_ref[:, k], p_target[:, k])
        for k in range(p_ref.shape[1])
    ]
    return float(np.mean(dists))


@dataclass
class BaselineDetectorState:
    """Baseline-only fitted detectors and reference distributions (no test leakage)."""

    baseline_years: List[int]
    test_years: List[int]
    ae_model: EmbeddingAutoencoder
    err_cal: np.ndarray
    err_null_ref: np.ndarray
    err_null_test: np.ndarray
    p95_thresh: float
    pca: PCA
    pca_std: np.ndarray
    z_base: np.ndarray
    z_cal_norm_p95: float
    z_null_ref: np.ndarray
    z_null_test: np.ndarray
    proj_matrix: np.ndarray
    p_base: np.ndarray
    p_null_ref: np.ndarray
    p_null_test: np.ndarray
    jsd_bins_base: List[np.ndarray]
    base_centroid: np.ndarray


@dataclass
class DetectorArtifacts:
    baseline_years: List[int]
    test_years: List[int]
    scores_df: pd.DataFrame


def fit_baseline_state(
    embeddings_by_year: Dict[int, np.ndarray],
    baseline_years_count: int = config.BASELINE_YEARS_COUNT,
    baseline_val_frac: float = config.BASELINE_VAL_FRAC,
    pca_components: int = config.PCA_COMPONENTS,
    jsd_bins: int = config.JSD_BINS,
    swd_projections: int = config.SWD_PROJECTIONS,
    seed: int = config.SEED,
) -> BaselineDetectorState:
    """Fit autoencoder, PCA, and baseline references strictly on baseline years."""
    years = sorted(embeddings_by_year.keys())
    if len(years) <= baseline_years_count:
        raise ValueError(
            f"Need more than {baseline_years_count} years; got {years}."
        )

    baseline_years = years[:baseline_years_count]
    test_years = years[baseline_years_count:]

    x_base = np.vstack([embeddings_by_year[y] for y in baseline_years])
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(x_base))
    x_base_shuf = x_base[perm]
    n_cal = int(round(len(x_base_shuf) * baseline_val_frac))
    x_base_cal = x_base_shuf[:n_cal]
    x_base_train = x_base_shuf[n_cal:]

    cal_half = len(x_base_cal) // 2
    x_ae_null_ref = x_base_cal[:cal_half]
    x_ae_null_test = x_base_cal[cal_half : 2 * cal_half]

    base_half = len(x_base_shuf) // 2
    x_dist_null_ref = x_base_shuf[:base_half]
    x_dist_null_test = x_base_shuf[base_half : 2 * base_half]

    ae_model = _train_autoencoder(
        x_train=x_base_train,
        x_cal=x_base_cal,
        hidden_dims=config.AE_HIDDEN_DIMS,
        epochs=config.AE_EPOCHS,
        batch_size=config.AE_BATCH_SIZE,
        lr=config.AE_LR,
        weight_decay=config.AE_WEIGHT_DECAY,
        seed=seed,
    )
    err_cal = _ae_errors(ae_model, x_base_cal)
    err_null_ref = _ae_errors(ae_model, x_ae_null_ref)
    err_null_test = _ae_errors(ae_model, x_ae_null_test)
    p95_thresh = float(np.percentile(err_cal, 95))

    pca = PCA(n_components=pca_components, random_state=seed)
    pca.fit(x_base_train)
    z_base = pca.transform(x_base_shuf)
    z_cal = pca.transform(x_base_cal)
    pca_std = np.maximum(np.std(pca.transform(x_base_train), axis=0), 1e-8)
    z_cal_norms = np.sqrt(np.mean((z_cal / pca_std) ** 2, axis=1))
    z_cal_norm_p95 = float(np.percentile(z_cal_norms, 95))
    z_null_ref = pca.transform(x_dist_null_ref)
    z_null_test = pca.transform(x_dist_null_test)

    proj_rng = np.random.default_rng(seed)
    proj_matrix = proj_rng.standard_normal((x_base.shape[1], swd_projections)).astype(
        np.float32
    )
    proj_matrix /= np.linalg.norm(proj_matrix, axis=0, keepdims=True)
    p_base = x_base_shuf @ proj_matrix
    p_null_ref = x_dist_null_ref @ proj_matrix
    p_null_test = x_dist_null_test @ proj_matrix

    jsd_bins_base = _compute_jsd_bins(z_base, jsd_bins)
    centroid = np.mean(x_base_shuf, axis=0)
    centroid = centroid / max(float(np.linalg.norm(centroid)), 1e-12)

    return BaselineDetectorState(
        baseline_years=baseline_years,
        test_years=test_years,
        ae_model=ae_model,
        err_cal=err_cal,
        err_null_ref=err_null_ref,
        err_null_test=err_null_test,
        p95_thresh=p95_thresh,
        pca=pca,
        pca_std=pca_std,
        z_base=z_base,
        z_cal_norm_p95=z_cal_norm_p95,
        z_null_ref=z_null_ref,
        z_null_test=z_null_test,
        proj_matrix=proj_matrix,
        p_base=p_base,
        p_null_ref=p_null_ref,
        p_null_test=p_null_test,
        jsd_bins_base=jsd_bins_base,
        base_centroid=centroid.astype(np.float32),
    )


def score_embeddings_against_baseline(
    state: BaselineDetectorState,
    x_target: np.ndarray,
    alpha: float = config.ALPHA,
) -> dict:
    """Score arbitrary user-input embeddings (1 sample or batch) against baseline state."""
    err_tgt = _ae_errors(state.ae_model, x_target)
    ae_percentiles = np.array(
        [float(np.mean(state.err_cal <= e) * 100.0) for e in err_tgt],
        dtype=np.float64,
    )
    z_tgt = state.pca.transform(x_target)
    pca_z_norms = np.sqrt(np.mean((z_tgt / state.pca_std) ** 2, axis=1))
    cos_dists = 1.0 - (x_target @ state.base_centroid)

    result = {
        "n_samples": int(len(x_target)),
        "ae_errors": err_tgt,
        "ae_percentiles": ae_percentiles,
        "ae_above_p95": err_tgt > state.p95_thresh,
        "ae_mse": float(np.mean(err_tgt)),
        "ae_frac_p95": float(np.mean(err_tgt > state.p95_thresh)),
        "p95_thresh": state.p95_thresh,
        "pca_z_norms": pca_z_norms,
        "pca_z_norm_mean": float(np.mean(pca_z_norms)),
        "pca_z_norm_p95": state.z_cal_norm_p95,
        "centroid_cosine_dists": cos_dists,
        "centroid_cosine_dist_mean": float(np.mean(cos_dists)),
        "z_target": z_tgt,
    }

    if len(x_target) >= 5:
        p_tgt = x_target @ state.proj_matrix
        ks_stat, ks_sig = _score_ks(state.z_base, z_tgt, alpha)
        ad_stat, ad_sig = _score_ad(state.z_base, z_tgt, alpha)
        result.update(
            {
                "distribution_valid": len(x_target) >= 20,
                "jsd": _score_jsd(state.z_base, z_tgt, state.jsd_bins_base),
                "ks_stat": ks_stat,
                "ks_sig_frac": ks_sig,
                "ad_stat": ad_stat,
                "ad_sig_frac": ad_sig,
                "swd": _score_swd(state.p_base, p_tgt),
            }
        )
    else:
        result["distribution_valid"] = False
    return result


def evaluate_detectors(
    embeddings_by_year: Dict[int, np.ndarray],
    baseline_years_count: int = config.BASELINE_YEARS_COUNT,
    baseline_val_frac: float = config.BASELINE_VAL_FRAC,
    pca_components: int = config.PCA_COMPONENTS,
    jsd_bins: int = config.JSD_BINS,
    swd_projections: int = config.SWD_PROJECTIONS,
    alpha: float = config.ALPHA,
    n_bootstrap: int = config.BOOTSTRAP_RESAMPLES,
    seed: int = config.SEED,
) -> DetectorArtifacts:
    """Fit baseline-only detectors and score null control + all post-baseline years."""
    state = fit_baseline_state(
        embeddings_by_year=embeddings_by_year,
        baseline_years_count=baseline_years_count,
        baseline_val_frac=baseline_val_frac,
        pca_components=pca_components,
        jsd_bins=jsd_bins,
        swd_projections=swd_projections,
        seed=seed,
    )
    baseline_years = state.baseline_years
    test_years = state.test_years
    ae_model = state.ae_model
    err_cal = state.err_cal
    err_null_ref = state.err_null_ref
    err_null_test = state.err_null_test
    pca = state.pca
    z_base = state.z_base
    z_null_ref = state.z_null_ref
    z_null_test = state.z_null_test
    proj_matrix = state.proj_matrix
    p_base = state.p_base
    p_null_ref = state.p_null_ref
    p_null_test = state.p_null_test

    # Evaluation targets: NULL_CONTROL + each post-baseline year
    eval_items = [
        (
            "NULL_CONTROL",
            True,
            err_null_ref,
            err_null_test,
            z_null_ref,
            z_null_test,
            p_null_ref,
            p_null_test,
        )
    ]

    for y in test_years:
        x_y = embeddings_by_year[y]
        err_y = _ae_errors(ae_model, x_y)
        z_y = pca.transform(x_y)
        p_y = x_y @ proj_matrix
        eval_items.append(
            (str(y), False, err_cal, err_y, z_base, z_y, p_base, p_y)
        )

    rows = []
    boot_rng = np.random.default_rng(seed + 1000)

    for label, is_null, e_ref, e_tgt, z_ref, z_tgt, p_ref, p_tgt in eval_items:
        # Point estimates
        p95_thresh = float(np.percentile(e_ref, 95))
        ae_mse = float(np.mean(e_tgt))
        ae_frac_p95 = float(np.mean(e_tgt > p95_thresh))

        bin_edges = _compute_jsd_bins(z_ref, jsd_bins)
        jsd_val = _score_jsd(z_ref, z_tgt, bin_edges)
        ks_stat, ks_sig = _score_ks(z_ref, z_tgt, alpha)
        ad_stat, ad_sig = _score_ad(z_ref, z_tgt, alpha)
        swd_val = _score_swd(p_ref, p_tgt)

        # Bootstrap 95% CIs
        boot_vals: Dict[str, List[float]] = {
            "ae_mse": [],
            "ae_frac_p95": [],
            "jsd": [],
            "ks_stat": [],
            "ks_sig_frac": [],
            "ad_stat": [],
            "ad_sig_frac": [],
            "swd": [],
        }
        n_e_ref, n_e_tgt = len(e_ref), len(e_tgt)
        n_d_ref, n_d_tgt = len(z_ref), len(z_tgt)
        for _ in range(n_bootstrap):
            idx_er = boot_rng.integers(0, n_e_ref, size=n_e_ref)
            idx_et = boot_rng.integers(0, n_e_tgt, size=n_e_tgt)

            e_r_b = e_ref[idx_er]
            e_t_b = e_tgt[idx_et]
            p95_b = float(np.percentile(e_r_b, 95))
            boot_vals["ae_mse"].append(float(np.mean(e_t_b)))
            boot_vals["ae_frac_p95"].append(float(np.mean(e_t_b > p95_b)))

            idx_dr = boot_rng.integers(0, n_d_ref, size=n_d_ref)
            idx_dt = boot_rng.integers(0, n_d_tgt, size=n_d_tgt)
            z_r_b = z_ref[idx_dr]
            z_t_b = z_tgt[idx_dt]
            bins_b = _compute_jsd_bins(z_r_b, jsd_bins)
            boot_vals["jsd"].append(_score_jsd(z_r_b, z_t_b, bins_b))

            ks_s_b, ks_f_b = _score_ks(z_r_b, z_t_b, alpha)
            boot_vals["ks_stat"].append(ks_s_b)
            boot_vals["ks_sig_frac"].append(ks_f_b)

            ad_s_b, ad_f_b = _score_ad(z_r_b, z_t_b, alpha)
            boot_vals["ad_stat"].append(ad_s_b)
            boot_vals["ad_sig_frac"].append(ad_f_b)

            boot_vals["swd"].append(_score_swd(p_ref[idx_dr], p_tgt[idx_dt]))

        row = {
            "year": label,
            "is_null_control": is_null,
            "n_ref": n_d_ref,
            "n_target": n_d_tgt,
            "ae_mse": ae_mse,
            "ae_frac_p95": ae_frac_p95,
            "jsd": jsd_val,
            "ks_stat": ks_stat,
            "ks_sig_frac": ks_sig,
            "ad_stat": ad_stat,
            "ad_sig_frac": ad_sig,
            "swd": swd_val,
        }
        bounds = {
            "ae_mse": (0.0, None),
            "ae_frac_p95": (0.0, 1.0),
            "jsd": (0.0, 1.0),
            "ks_stat": (0.0, 1.0),
            "ks_sig_frac": (0.0, 1.0),
            "ad_stat": (None, None),
            "ad_sig_frac": (0.0, 1.0),
            "swd": (0.0, None),
        }
        for metric, vals in boot_vals.items():
            arr = np.asarray(vals, dtype=np.float64)
            point = float(row[metric])
            # Bias-centered bootstrap removes upward tie/finite-sample inflation in two-sample divergences.
            centered = point + (arr - float(np.mean(arr)))
            lo_b, hi_b = bounds[metric]
            if lo_b is not None:
                centered = np.maximum(centered, lo_b)
            if hi_b is not None:
                centered = np.minimum(centered, hi_b)
            row[f"{metric}_ci_low"] = float(np.percentile(centered, 2.5))
            row[f"{metric}_ci_high"] = float(np.percentile(centered, 97.5))

        rows.append(row)
        print(
            f"  [{label}] AE={ae_mse:.6f} (>{p95_thresh:.5f}: {ae_frac_p95:.3f}) | "
            f"JSD={jsd_val:.5f} | KS={ks_stat:.4f} (sig={ks_sig:.2f}) | "
            f"AD={ad_stat:.2f} (sig={ad_sig:.2f}) | SWD={swd_val:.5f}"
        )

    df_scores = pd.DataFrame(rows)

    # Mark strict detection flags: year 95% CI lower bound exceeds null control 95% CI upper bound
    null_row = df_scores[df_scores["is_null_control"]].iloc[0]
    for metric in ["ae_mse", "jsd", "ks_stat", "ad_stat", "swd"]:
        null_hi = float(null_row[f"{metric}_ci_high"])
        df_scores[f"{metric}_detected"] = (
            (~df_scores["is_null_control"])
            & (df_scores[f"{metric}_ci_low"] > null_hi)
        )

    return DetectorArtifacts(
        baseline_years=baseline_years,
        test_years=test_years,
        scores_df=df_scores,
    )
