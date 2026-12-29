"""Central configuration for the species monitoring and conservation-support app."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = BASE_DIR / "data"
UPLOAD_DIR: Path = DATA_DIR / "uploads"
DEMO_CSV_PATH: Path = BASE_DIR / "load.csv"

# Documented and inspected real Kaggle dataset metadata.
# Columns are still discovered dynamically from whichever CSV is loaded.
DEFAULT_KAGGLE_DATASET: dict[str, str] = {
    "title": "Global Biodiversity Occurrences",
    "owner": "Samyakraj Bayar (samyakrajbayar)",
    "slug": "samyakrajbayar/global-biodiversity-occurrences",
    "url": "https://www.kaggle.com/datasets/samyakrajbayar/global-biodiversity-occurrences",
    "expected_file": "occurrences.csv",
    "license_name": "Creative Commons Attribution 4.0 International (CC BY 4.0)",
    "license_url": "https://creativecommons.org/licenses/by/4.0/",
    "source_notes": (
        "Inspected local copy: 102,000 rows x 79 columns from GBIF spanning 20 countries, "
        "18,797 species binomials, and a single-month window (2025-01-01 to 2025-01-31). "
        "Presence-only snapshot with no survey-effort column; cannot support population "
        "decline assessment."
    ),
}

# Marker value embedded in load.csv to prevent synthetic demo data from being
# mistaken for real biodiversity observations.
SYNTHETIC_DEMO_MARKER: str = "SYNTHETIC_DEMO_ONLY"

# Runtime defaults
DEFAULT_RANDOM_SEED: int = 42
DEFAULT_API_HOST: str = os.getenv("SPECIES_API_HOST", "127.0.0.1")
DEFAULT_API_PORT: int = int(os.getenv("SPECIES_API_PORT", "8000"))
DEFAULT_API_URL: str = os.getenv(
    "SPECIES_API_URL", f"http://{DEFAULT_API_HOST}:{DEFAULT_API_PORT}"
)

# Guardrails for interactive analysis responsiveness and safety
MAX_UPLOAD_MB: int = 150
MAX_ONEHOT_CARDINALITY: int = 25
DEFAULT_MAX_TSNE_ROWS: int = 2500
MAX_CLUSTER_SILHOUETTE_ROWS: int = 5000
MAX_APRIORI_ITEMS: int = 100
DEFAULT_PREVIEW_ROWS: int = 25
MIN_ROWS_FOR_KMEANS: int = 6
MIN_ROWS_FOR_PCA: int = 5
MIN_ROWS_FOR_TSNE: int = 10
MIN_ROWS_FOR_ANOMALIES: int = 20
MIN_TRANSACTIONS_FOR_APRIORI: int = 5
MIN_PERIODS_FOR_DECLINE_SCREENING: int = 4
