# Unsupervised Semantic Drift Detection in Time-Stamped Text

End-to-end unsupervised semantic drift detection on time-stamped reviews without labelled data. Sentence embeddings (`all-MiniLM-L6-v2`, 384-dim) are extracted per year on fixed-size samples (`N = 5,000`/year) and scored against a 3-year historical baseline (`2013–2015`) using five detectors, a random half-split null control, and bias-centered 95% bootstrap confidence intervals (`30` resamples).

## Setup & How to Run

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python run_all.py --clean
.venv/bin/streamlit run app.py   # launch interactive frontend & live text drift inspector
```

- **Config** (`config.py`): `SEED=42`, `SAMPLES_PER_YEAR=5000`, `MIN_CHAR_LENGTH=20`, `BASELINE_YEARS_COUNT=3`, `BASELINE_VAL_FRAC=0.20`, `PCA_COMPONENTS=15`, `JSD_BINS=25`, `SWD_PROJECTIONS=200`, `BOOTSTRAP_RESAMPLES=30`, `ALPHA=0.05` (Holm-Bonferroni corrected).
- **Datasets** (streamed from Hugging Face, never downloaded in full):
  - **Primary**: `McAuley-Lab/Amazon-Reviews-2023` (`Electronics.jsonl`, streamed 175,637 rows; years `2013–2022`).
  - **Validation**: `yashraizada/yelp-open-dataset-reviews` (`0001.parquet` row groups `1–3`; years `2013–2021`, since `2022` ends Jan 19).
- **No leakage**: Autoencoder (`384→128→32→128→384`), PCA, and `p95` thresholds are fit strictly on baseline data (`80%` train, `20%` held-out calibration). Drift is claimed only when a year's 95% CI lower bound exceeds the null-control 95% CI upper bound (`*_detected=True` in `results/drift_scores.csv`).

## Results

### Amazon Reviews 2023 (Electronics) — Baseline: `2013–2015`

| Year | AE MSE (`>p95`) | JSD (PCA) | KS Stat (`sig`) | AD Stat (`sig`) | SWD | Detected (AE / JSD / KS / AD / SWD) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `NULL_CONTROL` | `0.001580` (`0.055`) | `0.00116` | `0.0148` (`0.00`) | `0.21` (`0.00`) | `0.00098` | `False / False / False / False / False` |
| `2016` | `0.001591` (`0.059`) | `0.00214` | `0.0318` (`0.53`) | `11.94` (`0.53`) | `0.00224` | `False / True / True / True / True` |
| `2017` | `0.001617` (`0.070`) | `0.00334` | `0.0406` (`0.80`) | `23.27` (`0.73`) | `0.00286` | `True / True / True / True / True` |
| `2018` | `0.001626` (`0.065`) | `0.00303` | `0.0373` (`0.67`) | `19.84` (`0.60`) | `0.00284` | `True / True / True / True / True` |
| `2019` | `0.001623` (`0.069`) | `0.00270` | `0.0350` (`0.67`) | `16.52` (`0.67`) | `0.00266` | `True / True / True / True / True` |
| `2020` | `0.001638` (`0.076`) | `0.00333` | `0.0399` (`0.73`) | `21.34` (`0.73`) | `0.00277` | `True / True / True / True / True` |
| `2021` | `0.001649` (`0.078`) | `0.00364` | `0.0421` (`0.60`) | `24.23` (`0.73`) | `0.00286` | `True / True / True / True / True` |
| `2022` | `0.001649` (`0.075`) | `0.00403` | `0.0437` (`0.67`) | `27.67` (`0.80`) | `0.00308` | `True / True / True / True / True` |

### Yelp Open Dataset (Validation) — Baseline: `2013–2015`

| Year | AE MSE (`>p95`) | JSD (PCA) | KS Stat (`sig`) | AD Stat (`sig`) | SWD | Detected (AE / JSD / KS / AD / SWD) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `NULL_CONTROL` | `0.001471` (`0.044`) | `0.00129` | `0.0147` (`0.00`) | `-0.06` (`0.00`) | `0.00096` | `False / False / False / False / False` |
| `2016` | `0.001488` (`0.057`) | `0.00147` | `0.0230` (`0.33`) | `4.12` (`0.33`) | `0.00133` | `False / False / True / True / True` |
| `2017` | `0.001488` (`0.057`) | `0.00163` | `0.0259` (`0.40`) | `5.63` (`0.47`) | `0.00155` | `False / False / True / True / True` |
| `2018` | `0.001485` (`0.051`) | `0.00170` | `0.0260` (`0.27`) | `6.21` (`0.33`) | `0.00160` | `False / False / True / True / True` |
| `2019` | `0.001475` (`0.048`) | `0.00234` | `0.0345` (`0.67`) | `14.30` (`0.67`) | `0.00200` | `False / True / True / True / True` |
| `2020` | `0.001510` (`0.066`) | `0.00372` | `0.0482` (`0.80`) | `31.58` (`0.87`) | `0.00314` | `True / True / True / True / True` |
| `2021` | `0.001485` (`0.053`) | `0.00381` | `0.0490` (`0.80`) | `33.73` (`0.80`) | `0.00299` | `False / True / True / True / True` |

**Key findings**:
- On **Amazon Electronics**, the four distribution detectors (`JSD`, `KS`, `AD`, `SWD`) agree strongly across years (Spearman $\rho = 0.96\text{--}1.00$), with Autoencoder MSE correlating moderately ($\rho = 0.75\text{--}0.79$) and exceeding null control from `2017` onward.
- On **Yelp**, all five methods show larger mean and peak scores in `2020–2021` than in `2016–2019` (`results/yelp_pre_vs_covid_summary.csv`): e.g., KS `0.0273 → 0.0486`, AD `7.56 → 32.65`, JSD `0.00179 → 0.00376`, SWD `0.00162 → 0.00307`. A plausible hypothesis is pandemic-era shifts in dining/service topics (e.g., takeout, closures, safety protocols), though causal attribution is not established by these unsupervised tests.
- **Contradictory signal on Yelp**: Autoencoder MSE detects drift only in `2020` (`0.001510`) and returns to the null band in `2021` (`0.001485`), yielding weak Spearman correlation ($\rho = -0.14\text{--}0.03$) with the distribution tests ($\rho = 0.94\text{--}1.00$).

### Plots

![Amazon Raw Drift](results/amazon_electronics_raw_drift.png)
![Yelp Raw Drift](results/yelp_raw_drift.png)
![Yelp Normalized Comparison](results/yelp_normalized_drift.png)
![Yelp Spearman Correlation](results/yelp_spearman_corr.png)

All outputs (including `amazon_electronics_normalized_drift.png`, `*_method_heatmap.png`, `amazon_electronics_spearman_corr.png`, `results/drift_scores.csv`, `results/spearman_correlation.csv`, and optional post-hoc `results/posthoc_rating_summary.csv`) are saved in `results/`.

## Honest Limitations

- **Stream-window sampling**: To avoid downloading 21 GB (Amazon) / 3 GB (Yelp), data is drawn from the leading stream prefix (`175,637` rows) / 3 Parquet row groups rather than a uniform pass over all rows; if shard ordering correlates with business/user attributes, residual bias may remain.
- **PCA marginal independence**: `JSD`, `KS`, and `AD` evaluate 1D marginal shifts on the top 15 baseline PCs, ignoring covariance/joint-distribution shifts and variance outside those 15 components (`SWD` covers the full 384-dim space).
- **Autoencoder sensitivity**: Mean reconstruction MSE responds mainly to out-of-manifold outliers (spiking in Yelp `2020`) and can miss sustained in-manifold shifts in proportions (Yelp `2021`).
- **Bootstrap bias adjustment**: Two-sample divergences (`JSD`, `KS`, `AD`, `SWD`) exhibit upward finite-sample tie bias under naive with-replacement resampling, so CIs are bias-centered around the point estimate.
