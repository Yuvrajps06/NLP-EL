"""Configuration parameters for unsupervised semantic drift detection."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple


ROOT_DIR = Path(__file__).resolve().parent
CACHE_DIR = ROOT_DIR / "cache"
RESULTS_DIR = ROOT_DIR / "results"

# Reproducibility
SEED: int = 42

# Preprocessing & Sampling
SAMPLES_PER_YEAR: int = 5000
MIN_CHAR_LENGTH: int = 20
LOWERCASE: bool = False

# Embedding model
EMBED_MODEL: str = "all-MiniLM-L6-v2"
EMBED_BATCH_SIZE: int = 128
NORMALIZE_EMBEDDINGS: bool = True

# Baseline & Calibration
BASELINE_YEARS_COUNT: int = 3
BASELINE_VAL_FRAC: float = 0.20

# Detectors
PCA_COMPONENTS: int = 15
JSD_BINS: int = 25
SWD_PROJECTIONS: int = 200
ALPHA: float = 0.05
CORRECTION_METHOD: str = "holm"
BOOTSTRAP_RESAMPLES: int = 30

# Autoencoder hyperparameters (trained ONLY on baseline train split)
AE_HIDDEN_DIMS: Tuple[int, int] = (128, 32)
AE_EPOCHS: int = 30
AE_BATCH_SIZE: int = 256
AE_LR: float = 1e-3
AE_WEIGHT_DECAY: float = 1e-5


@dataclass(frozen=True)
class DatasetConfig:
    """Configuration for a single time-stamped text dataset."""

    name: str
    display_name: str
    source_type: str  # "amazon_jsonl_stream" or "yelp_parquet_rgs"
    target_years: List[int]
    amazon_url: str = ""
    max_stream_rows: int = 250000
    yelp_base_url: str = ""
    yelp_shard_rgs: List[Tuple[str, List[int]]] = field(default_factory=list)


DATASETS: Dict[str, DatasetConfig] = {
    "amazon_electronics": DatasetConfig(
        name="amazon_electronics",
        display_name="Amazon Reviews 2023 (Electronics)",
        source_type="amazon_jsonl_stream",
        target_years=list(range(2013, 2023)),  # 2013..2022
        amazon_url=(
            "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/"
            "resolve/main/raw/review_categories/Electronics.jsonl"
        ),
        max_stream_rows=220000,
    ),
    "yelp": DatasetConfig(
        name="yelp",
        display_name="Yelp Open Dataset Reviews",
        source_type="yelp_parquet_rgs",
        target_years=list(range(2013, 2022)),  # 2013..2021 (2022 ends Jan 19)
        yelp_base_url=(
            "https://huggingface.co/datasets/yashraizada/yelp-open-dataset-reviews/"
            "resolve/refs%2Fconvert%2Fparquet/default/train"
        ),
        yelp_shard_rgs=[
            ("0001.parquet", [1, 2, 3]),
        ],
    ),
}
