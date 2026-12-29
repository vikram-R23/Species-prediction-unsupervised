"""Dataset retrieval, loading, column inference, validation, and preprocessing.

This module makes no hard-coded assumptions about column names inside real Kaggle
or user-provided CSV files. It inspects the loaded dataframe dynamically, proposes
candidate column mappings using transparent heuristics, and allows users to override
every mapping via the API or Streamlit UI.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import (
    BASE_DIR,
    DATA_DIR,
    DEFAULT_KAGGLE_DATASET,
    DEFAULT_RANDOM_SEED,
    DEMO_CSV_PATH,
    MAX_ONEHOT_CARDINALITY,
    MIN_PERIODS_FOR_DECLINE_SCREENING,
    MIN_ROWS_FOR_ANOMALIES,
    MIN_ROWS_FOR_KMEANS,
    MIN_ROWS_FOR_PCA,
    MIN_ROWS_FOR_TSNE,
    MIN_TRANSACTIONS_FOR_APRIORI,
    SYNTHETIC_DEMO_MARKER,
    UPLOAD_DIR,
)

# ---------------------------------------------------------------------------
# Column mapping dataclass
# ---------------------------------------------------------------------------


@dataclass
class ColumnMapping:
    """User-adjustable semantic mapping from dataset columns to analysis roles."""

    species_col: str | None = None
    date_col: str | None = None
    location_col: str | None = None
    count_col: str | None = None
    effort_col: str | None = None
    lat_col: str | None = None
    lon_col: str | None = None
    habitat_cols: list[str] = field(default_factory=list)
    water_indicator_cols: list[str] = field(default_factory=list)
    numeric_feature_cols: list[str] = field(default_factory=list)
    categorical_feature_cols: list[str] = field(default_factory=list)
    category_col: str | None = None  # e.g., taxon class / animal vs plant group

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any], valid_columns: list[str]) -> "ColumnMapping":
        """Build a validated ColumnMapping keeping only columns present in the dataset."""
        valid = set(valid_columns)

        def _one(key: str) -> str | None:
            val = data.get(key)
            if val is None or str(val).strip() == "" or str(val).strip() == "(None)":
                return None
            return str(val) if str(val) in valid else None

        def _many(key: str) -> list[str]:
            raw = data.get(key) or []
            seen: set[str] = set()
            out: list[str] = []
            for item in raw:
                col = str(item)
                if col in valid and col not in seen:
                    out.append(col)
                    seen.add(col)
            return out

        return cls(
            species_col=_one("species_col"),
            date_col=_one("date_col"),
            location_col=_one("location_col"),
            count_col=_one("count_col"),
            effort_col=_one("effort_col"),
            lat_col=_one("lat_col"),
            lon_col=_one("lon_col"),
            habitat_cols=_many("habitat_cols"),
            water_indicator_cols=_many("water_indicator_cols"),
            numeric_feature_cols=_many("numeric_feature_cols"),
            categorical_feature_cols=_many("categorical_feature_cols"),
            category_col=_one("category_col"),
        )

    def fingerprint(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass
class PreparedMatrix:
    """Scaled feature matrix plus full metadata about preprocessing steps."""

    matrix: np.ndarray
    feature_names: list[str]
    row_indices: list[int]
    original_subset: pd.DataFrame
    used_numeric_cols: list[str]
    used_categorical_cols: list[str]
    dropped_cols: dict[str, str]
    imputed_counts: dict[str, int]
    sampled: bool
    total_rows_before_sampling: int
    scaling_method: str


# ---------------------------------------------------------------------------
# Kaggle credential check & dataset retrieval (never prints/returns secrets)
# ---------------------------------------------------------------------------


def check_kaggle_status() -> dict[str, Any]:
    """Check kagglehub, Kaggle CLI, and credential existence without reading secrets."""
    cred_file = Path.home() / ".kaggle" / "kaggle.json"
    env_configured = bool(
        (os.getenv("KAGGLE_USERNAME") and os.getenv("KAGGLE_KEY"))
        or os.getenv("KAGGLE_API_TOKEN")
    )
    file_configured = cred_file.is_file()

    try:
        import kagglehub  # noqa: F401
        kagglehub_installed = True
    except ImportError:
        kagglehub_installed = False

    # Locate kaggle executable inside current venv or system PATH.
    venv_kaggle = Path(sys.executable).parent / (
        "kaggle.exe" if os.name == "nt" else "kaggle"
    )
    cli_path = str(venv_kaggle) if venv_kaggle.is_file() else shutil.which("kaggle")

    return {
        "kagglehub_installed": kagglehub_installed,
        "cli_installed": cli_path is not None,
        "credentials_file_exists": file_configured,
        "credentials_env_configured": env_configured,
        "ready_for_download": bool(
            kagglehub_installed or (cli_path and (file_configured or env_configured))
        ),
        "recommended_dataset": DEFAULT_KAGGLE_DATASET,
        "setup_note": (
            "Public datasets can be retrieved with kagglehub. For datasets that require "
            "authentication or terms acceptance, accept terms on Kaggle and place "
            "kaggle.json at ~/.kaggle/kaggle.json (outside this repository) or set "
            "KAGGLE_USERNAME and KAGGLE_KEY. Never commit credentials to source code."
        ),
    }


def download_kaggle_dataset(
    slug: str | None = None, target_dir: Path | None = None
) -> dict[str, Any]:
    """Download a Kaggle dataset into data/ via kagglehub (preferred) or Kaggle CLI."""
    dataset_slug = (slug or DEFAULT_KAGGLE_DATASET["slug"]).strip()
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", dataset_slug):
        raise ValueError(
            "Invalid Kaggle dataset slug. Expected format 'owner/dataset-name'."
        )

    dest = (target_dir or DATA_DIR).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    status = check_kaggle_status()
    method_used = "kagglehub"

    if status["kagglehub_installed"]:
        import kagglehub

        try:
            cache_path = Path(kagglehub.dataset_download(dataset_slug))
        except Exception as exc:
            err_l = str(exc).lower()
            if "401" in err_l or "403" in err_l or "unauthorized" in err_l or "auth" in err_l:
                raise PermissionError(
                    f"Kaggle authentication/terms acceptance required for '{dataset_slug}'. "
                    f"Accept terms on Kaggle and configure ~/.kaggle/kaggle.json or env vars. Details: {exc}"
                ) from exc
            raise RuntimeError(
                f"kagglehub download failed for '{dataset_slug}': {exc}"
            ) from exc

        # Copy extracted dataset files into data/ while preserving directory structure
        if cache_path.is_dir():
            for item in cache_path.iterdir():
                target = dest / item.name
                if item.is_dir():
                    shutil.copytree(item, target, dirs_exist_ok=True)
                elif item.is_file():
                    shutil.copy2(item, target)
        elif cache_path.is_file():
            shutil.copy2(cache_path, dest / cache_path.name)
    else:
        method_used = "kaggle-cli"
        if not status["cli_installed"]:
            raise RuntimeError(
                "Neither 'kagglehub' nor the 'kaggle' CLI is installed. "
                "Run: pip install kagglehub"
            )
        if not (status["credentials_file_exists"] or status["credentials_env_configured"]):
            raise PermissionError(
                "Kaggle API credentials are not configured. Accept the dataset terms on "
                "Kaggle, generate an API token in your Kaggle Account settings, and place "
                "kaggle.json in ~/.kaggle/ (or set KAGGLE_USERNAME and KAGGLE_KEY env vars)."
            )

        venv_kaggle = Path(sys.executable).parent / (
            "kaggle.exe" if os.name == "nt" else "kaggle"
        )
        kaggle_cmd = str(venv_kaggle) if venv_kaggle.is_file() else "kaggle"

        proc = subprocess.run(
            [
                kaggle_cmd,
                "datasets",
                "download",
                "-d",
                dataset_slug,
                "-p",
                str(dest),
                "--unzip",
                "--force",
            ],
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        if proc.returncode != 0:
            err_msg = (proc.stderr or proc.stdout or "Unknown Kaggle CLI error").strip()
            raise RuntimeError(
                f"Kaggle download failed for '{dataset_slug}'. Confirm you accepted the "
                f"dataset's terms on Kaggle and your API token is valid. Details: {err_msg}"
            )

    csv_files = sorted(
        (
            p.relative_to(BASE_DIR).as_posix()
            for p in dest.rglob("*.csv")
            if p.is_file()
        ),
        key=lambda rel: (
            "dictionary" in Path(rel).name.lower(),
            -(BASE_DIR / rel).stat().st_size,
        ),
    )
    return {
        "slug": dataset_slug,
        "method": method_used,
        "target_directory": "data/",
        "downloaded_csv_files": csv_files,
        "message": (
            f"Downloaded '{dataset_slug}' into data/ using {method_used}. "
            f"Found {len(csv_files)} CSV file(s). Inspect columns before running analyses."
        ),
    }


# ---------------------------------------------------------------------------
# Local dataset discovery & safe loading
# ---------------------------------------------------------------------------


def ensure_data_dirs() -> None:
    """Create data/ and data/uploads/ if absent."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def list_local_datasets() -> list[dict[str, Any]]:
    """List CSV files available in data/ plus load.csv (marked synthetic if applicable)."""
    ensure_data_dirs()
    entries: list[dict[str, Any]] = []

    # Check downloaded/local CSVs under data/
    for csv_path in sorted(DATA_DIR.rglob("*.csv")):
        if not csv_path.is_file():
            continue
        rel = csv_path.relative_to(BASE_DIR).as_posix()
        is_upload = UPLOAD_DIR in csv_path.parents
        size_bytes = csv_path.stat().st_size
        entries.append(
            {
                "id": rel,
                "name": csv_path.name,
                "source_type": "uploaded" if is_upload else "local_data_dir",
                "size_kb": round(size_bytes / 1024, 2),
                "is_synthetic_demo": _sniff_synthetic_flag(csv_path),
            }
        )

    # Check demo load.csv at workspace root
    if DEMO_CSV_PATH.is_file():
        size_bytes = DEMO_CSV_PATH.stat().st_size
        entries.append(
            {
                "id": DEMO_CSV_PATH.name,
                "name": DEMO_CSV_PATH.name,
                "source_type": "synthetic_demo",
                "size_kb": round(size_bytes / 1024, 2),
                "is_synthetic_demo": True,
            }
        )

    return entries


def resolve_safe_dataset_path(dataset_id: str) -> Path:
    """Resolve a dataset identifier safely within BASE_DIR/data or BASE_DIR/load.csv."""
    cleaned = dataset_id.strip().replace("\\", "/")
    if not cleaned or ".." in Path(cleaned).parts:
        raise ValueError("Invalid dataset identifier.")

    candidate = (BASE_DIR / cleaned).resolve()
    allowed_data_dir = DATA_DIR.resolve()
    allowed_demo = DEMO_CSV_PATH.resolve()

    is_in_data = allowed_data_dir in candidate.parents
    is_demo = candidate == allowed_demo

    if not (is_in_data or is_demo):
        raise ValueError(
            "Dataset path must reside in data/ or be the labeled demo file load.csv."
        )
    if candidate.suffix.lower() != ".csv":
        raise ValueError("Only CSV files (.csv) are supported.")
    if not candidate.is_file():
        raise FileNotFoundError(f"Dataset file '{cleaned}' was not found.")
    return candidate


def _sniff_synthetic_flag(csv_path: Path) -> bool:
    """Lightweight check for the synthetic demo marker in the first few rows."""
    if csv_path.resolve() == DEMO_CSV_PATH.resolve():
        return True
    try:
        sample = pd.read_csv(csv_path, nrows=10, low_memory=False)
    except Exception:
        return False
    return detect_synthetic_demo(sample, csv_path)


def detect_synthetic_demo(df: pd.DataFrame, source_path: Path | None = None) -> bool:
    """Detect whether a loaded dataframe is clearly marked as synthetic demo data."""
    if source_path is not None and source_path.resolve() == DEMO_CSV_PATH.resolve():
        return True
    marker_lower = SYNTHETIC_DEMO_MARKER.lower()
    for col in df.columns:
        col_l = col.lower()
        if any(k in col_l for k in ("synthetic", "data_origin", "demo_flag")):
            vals = df[col].dropna().astype(str).head(50).str.lower()
            if vals.str.contains(marker_lower).any() or vals.str.contains("synthetic").any():
                return True
    return False


def load_csv_dataset(csv_path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load a CSV safely with encoding fallback and compute basic provenance metadata."""
    encodings = ("utf-8", "utf-8-sig", "latin-1")
    last_err: Exception | None = None
    df: pd.DataFrame | None = None
    used_encoding = "utf-8"

    for enc in encodings:
        try:
            df = pd.read_csv(csv_path, encoding=enc, low_memory=False)
            used_encoding = enc
            break
        except UnicodeDecodeError as exc:
            last_err = exc
        except Exception as exc:
            raise ValueError(f"Failed to parse CSV '{csv_path.name}': {exc}") from exc

    if df is None:
        raise ValueError(
            f"Could not decode CSV '{csv_path.name}' with encodings {encodings}: {last_err}"
        )

    if df.empty or len(df.columns) == 0:
        raise ValueError(f"CSV '{csv_path.name}' contains no rows or columns.")

    # Preserve original column names as read, only stripping outer whitespace if duplicated check allows
    cleaned_cols = [str(c).strip() for c in df.columns]
    if len(set(cleaned_cols)) == len(cleaned_cols):
        df.columns = cleaned_cols

    stat = csv_path.stat()
    fingerprint = hashlib.sha256(
        f"{csv_path.resolve()}|{stat.st_size}|{stat.st_mtime_ns}|{len(df)}|{list(df.columns)}".encode(
            "utf-8"
        )
    ).hexdigest()[:16]

    rel_id = (
        csv_path.resolve().relative_to(BASE_DIR.resolve()).as_posix()
        if BASE_DIR.resolve() in csv_path.resolve().parents
        else csv_path.name
    )
    meta = {
        "dataset_id": rel_id,
        "filename": csv_path.name,
        "encoding": used_encoding,
        "fingerprint": fingerprint,
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "file_size_kb": round(stat.st_size / 1024, 2),
        "is_synthetic_demo": detect_synthetic_demo(df, csv_path),
    }
    return df, meta


def save_uploaded_csv(filename: str, content: bytes) -> Path:
    """Validate and save an uploaded CSV file safely into data/uploads/."""
    ensure_data_dirs()
    safe_name = Path(filename).name
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", safe_name)
    if not safe_name.lower().endswith(".csv"):
        raise ValueError("Uploaded file must have a .csv extension.")
    if not content:
        raise ValueError("Uploaded file is empty.")

    dest = (UPLOAD_DIR / safe_name).resolve()
    if UPLOAD_DIR.resolve() not in dest.parents:
        raise ValueError("Invalid upload filename.")
    dest.write_bytes(content)
    return dest


# ---------------------------------------------------------------------------
# Dynamic column inference (no hard-coded dataset schema assumptions)
# ---------------------------------------------------------------------------


def _match_first_column(
    columns: list[str],
    exact_patterns: list[str],
    substring_patterns: list[str],
    exclude: set[str] | None = None,
    require_numeric: bool = False,
    df: pd.DataFrame | None = None,
) -> str | None:
    excl = exclude or set()

    def _ok(col: str) -> bool:
        if col in excl:
            return False
        if require_numeric and df is not None and not pd.api.types.is_numeric_dtype(df[col]):
            return False
        return True

    lowered = {col: re.sub(r"[\s\-]+", "_", col.lower()) for col in columns}

    for pat in exact_patterns:
        for col, norm in lowered.items():
            if norm == pat and _ok(col):
                return col

    for pat in substring_patterns:
        for col, norm in lowered.items():
            if pat in norm and _ok(col):
                return col
    return None


def _looks_like_id_or_flag(df: pd.DataFrame, col: str) -> bool:
    norm = re.sub(r"[\s\-]+", "_", col.lower())
    if norm in {"id", "gbifid", "record_id", "row_id", "index", "key", "taxonkey", "specieskey", "catalognumber"}:
        return True
    if norm.endswith("_id") or norm.endswith("key") or norm.startswith("is_") or norm.startswith("has_"):
        return True
    if "synthetic" in norm or "data_origin" in norm or "demo_flag" in norm:
        return True
    # Pure sequential unique integer IDs
    if pd.api.types.is_integer_dtype(df[col]) and len(df) >= 20:
        nunique = df[col].nunique(dropna=True)
        if nunique == len(df.dropna(subset=[col])) and df[col].is_monotonic_increasing:
            return True
    return False


def _looks_like_date_column(series: pd.Series) -> bool:
    sample = series.dropna().head(200)
    if sample.empty:
        return False
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    if pd.api.types.is_numeric_dtype(series):
        vals = pd.to_numeric(sample, errors="coerce").dropna()
        if not vals.empty and vals.between(1700, 2100).mean() >= 0.9 and (vals % 1 == 0).mean() >= 0.95:
            return True
        return False
    parsed = pd.to_datetime(sample.astype(str), errors="coerce", format="mixed", utc=True)
    return float(parsed.notna().mean()) >= 0.7


def parse_dates_series(df: pd.DataFrame, date_col: str | None) -> pd.Series:
    """Parse a mapped date column into tz-naive datetime64, supporting mixed timezones or 4-digit years."""
    if not date_col or date_col not in df.columns:
        return pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")

    raw = df[date_col]
    if pd.api.types.is_datetime64_any_dtype(raw):
        parsed_dt = pd.to_datetime(raw, errors="coerce", utc=True)
        return parsed_dt.dt.tz_convert(None)

    if pd.api.types.is_numeric_dtype(raw):
        num = pd.to_numeric(raw, errors="coerce")
        valid_years = num.where(num.between(1600, 2100) & (num % 1 == 0))
        if valid_years.notna().mean() >= 0.5:
            year_strs = valid_years.dropna().astype(int).astype(str) + "-01-01"
            out = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
            out.loc[year_strs.index] = pd.to_datetime(year_strs, errors="coerce")
            return out

    cleaned = raw.astype("object").where(raw.notna(), None)
    parsed = pd.to_datetime(
        cleaned.astype(str).replace({"nan": None, "None": None, "<NA>": None, "": None}),
        errors="coerce",
        format="mixed",
        utc=True,
    )
    return parsed.dt.tz_convert(None)


def is_year_only_column(df: pd.DataFrame, date_col: str | None) -> bool:
    """Return True if the date column represents integer years only (no month/day)."""
    if not date_col or date_col not in df.columns:
        return False
    raw = df[date_col].dropna().head(200)
    if raw.empty:
        return False
    if pd.api.types.is_numeric_dtype(raw):
        num = pd.to_numeric(raw, errors="coerce").dropna()
        return bool(not num.empty and num.between(1600, 2100).mean() >= 0.9 and (num % 1 == 0).mean() >= 0.95)
    return bool(raw.astype(str).str.fullmatch(r"\d{4}").mean() >= 0.9)


def infer_column_mapping(df: pd.DataFrame) -> ColumnMapping:
    """Propose an initial semantic ColumnMapping from column names and data types."""
    cols = list(df.columns)
    used: set[str] = set()

    species_col = _match_first_column(
        cols,
        exact_patterns=[
            "species",
            "species_name",
            "scientificname",
            "scientific_name",
            "acceptedscientificname",
            "common_name",
            "common_names",
            "taxon",
        ],
        substring_patterns=["species", "scientific", "taxon", "organism", "common_name"],
        exclude=used,
    )
    if species_col:
        used.add(species_col)

    date_col = _match_first_column(
        cols,
        exact_patterns=[
            "eventdate",
            "event_date",
            "observation_date",
            "observed_date",
            "date",
            "timestamp",
            "year",
        ],
        substring_patterns=["eventdate", "obs_date", "observation_date", "date", "timestamp"],
        exclude=used,
    )
    if date_col and not _looks_like_date_column(df[date_col]):
        date_col = None
    if not date_col:
        # Fallback: exact 'year' numeric column
        year_col = _match_first_column(
            cols, exact_patterns=["year", "obs_year", "survey_year"], substring_patterns=[], exclude=used
        )
        if year_col and _looks_like_date_column(df[year_col]):
            date_col = year_col
    if date_col:
        used.add(date_col)

    # Prefer location candidates with reasonable completeness (<50% missing)
    loc_candidates = [
        "location",
        "site",
        "site_id",
        "site_name",
        "park_name",
        "park",
        "station",
        "stateprovince",
        "state_province",
        "country",
        "country_name",
        "locality",
        "waterbody",
        "water_body",
    ]
    lowered_cols = {col: re.sub(r"[\s\-]+", "_", col.lower()) for col in cols}
    location_col = None
    for pat in loc_candidates:
        for col, norm in lowered_cols.items():
            if col in used or norm != pat:
                continue
            if float(df[col].isna().mean()) < 0.5 and df[col].nunique(dropna=True) >= 1:
                location_col = col
                break
        if location_col:
            break
    if not location_col:
        location_col = _match_first_column(
            cols,
            exact_patterns=loc_candidates,
            substring_patterns=["site", "location", "locality", "park", "station", "country"],
            exclude=used,
        )
    if location_col:
        used.add(location_col)

    count_col = _match_first_column(
        cols,
        exact_patterns=[
            "individualcount",
            "individual_count",
            "count",
            "observation_count",
            "sightings",
            "sighting_count",
            "abundance",
            "observations",
            "quantity",
        ],
        substring_patterns=["individualcount", "individual_count", "count", "sighting", "abundance"],
        exclude=used,
        require_numeric=True,
        df=df,
    )
    if count_col:
        used.add(count_col)

    effort_col = _match_first_column(
        cols,
        exact_patterns=[
            "survey_effort",
            "survey_effort_hours",
            "effort",
            "effort_hours",
            "samplingeffort",
            "sampling_effort",
            "duration_hours",
            "duration_min",
            "transect_km",
        ],
        substring_patterns=["effort", "survey_hour", "duration_hour", "transect_length"],
        exclude=used,
        require_numeric=True,
        df=df,
    )
    if effort_col:
        used.add(effort_col)

    lat_col = _match_first_column(
        cols,
        exact_patterns=["decimallatitude", "decimal_latitude", "latitude", "lat"],
        substring_patterns=["latitude"],
        exclude=used,
        require_numeric=True,
        df=df,
    )
    lon_col = _match_first_column(
        cols,
        exact_patterns=["decimallongitude", "decimal_longitude", "longitude", "lon", "lng"],
        substring_patterns=["longitude"],
        exclude=used,
        require_numeric=True,
        df=df,
    )

    category_col = _match_first_column(
        cols,
        exact_patterns=["category", "taxon_group", "kingdom", "class", "order", "family", "group"],
        substring_patterns=["taxon_group", "kingdom", "category", "organism_group"],
        exclude=used,
    )

    habitat_keywords = (
        "habitat",
        "biome",
        "ecosystem",
        "land_cover",
        "elevation",
        "depth",
        "temperature",
        "temp_",
        "temp",
        "rainfall",
        "precip",
        "humidity",
        "soil",
        "canopy",
        "vegetation",
        "ndvi",
        "fragmentation",
    )
    water_keywords = (
        "water",
        "river",
        "lake",
        "stream",
        "ph",
        "oxygen",
        "dissolved_o",
        "turbid",
        "salinity",
        "conductiv",
        "nitrate",
        "phosphate",
        "depth_m",
        "flow_rate",
    )

    habitat_cols: list[str] = []
    water_indicator_cols: list[str] = []
    for col in cols:
        norm = re.sub(r"[\s\-]+", "_", col.lower())
        if _looks_like_id_or_flag(df, col):
            continue
        if norm == "taxon_depth":
            continue
        if df[col].isna().all():
            continue
        is_water = any(
            (kw == "ph" and (norm == "ph" or norm.endswith("_ph") or norm.startswith("ph_")))
            or (kw != "ph" and kw in norm)
            for kw in water_keywords
        )
        is_habitat = any(kw in norm for kw in habitat_keywords)
        if is_water:
            water_indicator_cols.append(col)
        if is_habitat or is_water:
            habitat_cols.append(col)

    numeric_feature_cols: list[str] = []
    categorical_feature_cols: list[str] = []
    noisy_cat_names = {"higherclassification", "license", "protocol", "datasetkey", "publishingorgkey"}
    for col in cols:
        if _looks_like_id_or_flag(df, col):
            continue
        if col == date_col:
            continue
        miss_frac = float(df[col].isna().mean())
        if pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col]):
            # Exclude constant, empty, or heavily missing (>90% NaN) numeric columns from defaults
            nunique = df[col].nunique(dropna=True)
            if nunique >= 2 and miss_frac <= 0.90:
                numeric_feature_cols.append(col)
        else:
            norm = re.sub(r"[\s\-]+", "_", col.lower())
            if norm in noisy_cat_names:
                continue
            nunique = df[col].nunique(dropna=True)
            if 2 <= nunique <= MAX_ONEHOT_CARDINALITY and col not in {species_col, date_col} and miss_frac <= 0.50:
                categorical_feature_cols.append(col)

    return ColumnMapping(
        species_col=species_col,
        date_col=date_col,
        location_col=location_col,
        count_col=count_col,
        effort_col=effort_col,
        lat_col=lat_col,
        lon_col=lon_col,
        habitat_cols=habitat_cols,
        water_indicator_cols=water_indicator_cols,
        numeric_feature_cols=numeric_feature_cols,
        categorical_feature_cols=categorical_feature_cols,
        category_col=category_col,
    )


# ---------------------------------------------------------------------------
# Summary, quality checks, and analysis readiness
# ---------------------------------------------------------------------------


def build_dataset_summary(
    df: pd.DataFrame, meta: dict[str, Any], mapping: ColumnMapping
) -> dict[str, Any]:
    """Compute schema overview, missing-value breakdown, duplicates, and readiness."""
    column_info: list[dict[str, Any]] = []
    total_rows = len(df)
    for col in df.columns:
        series = df[col]
        missing = int(series.isna().sum())
        nunique = int(series.nunique(dropna=True))
        is_num = bool(pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series))
        entry: dict[str, Any] = {
            "name": col,
            "dtype": str(series.dtype),
            "is_numeric": is_num,
            "missing_count": missing,
            "missing_pct": round((missing / total_rows) * 100, 2) if total_rows else 0.0,
            "unique_count": nunique,
        }
        if is_num:
            clean = pd.to_numeric(series, errors="coerce").dropna()
            if not clean.empty:
                entry["min"] = float(clean.min())
                entry["median"] = float(clean.median())
                entry["max"] = float(clean.max())
        column_info.append(entry)

    exact_dupes = int(df.duplicated().sum())
    key_cols = [c for c in (mapping.species_col, mapping.date_col, mapping.location_col) if c and c in df.columns]
    key_dupes = int(df.duplicated(subset=key_cols).sum()) if len(key_cols) >= 2 else None

    date_coverage: dict[str, Any] | None = None
    if mapping.date_col and mapping.date_col in df.columns:
        parsed = parse_dates_series(df, mapping.date_col)
        valid = parsed.dropna()
        date_coverage = {
            "column": mapping.date_col,
            "year_only": is_year_only_column(df, mapping.date_col),
            "valid_count": int(len(valid)),
            "invalid_or_missing_count": int(parsed.isna().sum()),
            "min_date": valid.min().strftime("%Y-%m-%d") if not valid.empty else None,
            "max_date": valid.max().strftime("%Y-%m-%d") if not valid.empty else None,
            "distinct_dates": int(valid.nunique()) if not valid.empty else 0,
        }

    readiness = assess_analysis_readiness(df, mapping)

    preview_records = df.head(25).replace([np.inf, -np.inf], np.nan)
    preview_rows = make_json_safe(preview_records.to_dict(orient="records"))

    return {
        "metadata": meta,
        "columns": column_info,
        "exact_duplicate_rows": exact_dupes,
        "species_date_location_duplicates": key_dupes,
        "duplicate_key_columns": key_cols,
        "date_coverage": date_coverage,
        "mapping": mapping.to_dict(),
        "analysis_readiness": readiness,
        "numeric_columns": [c["name"] for c in column_info if c["is_numeric"]],
        "all_columns": [c["name"] for c in column_info],
        "preview": preview_rows,
        "notices": _build_dataset_notices(df, meta, mapping),
    }


def _build_dataset_notices(
    df: pd.DataFrame, meta: dict[str, Any], mapping: ColumnMapping
) -> list[str]:
    notices: list[str] = []
    if meta.get("is_synthetic_demo"):
        notices.append(
            "SYNTHETIC DEMO DATA ACTIVE: The currently loaded file is marked as synthetic "
            "demonstration data only. Do NOT treat any patterns, anomalies, or trend signals "
            "as real ecological observations or conservation findings."
        )
    if not mapping.effort_col:
        notices.append(
            "No survey-effort column is mapped. Raw counts or sightings over time can reflect "
            "changes in observer effort, detectability, or reporting coverage rather than "
            "biological population change."
        )
    if mapping.water_indicator_cols:
        notices.append(
            "Mapped water-related columns are treated strictly as environmental indicators "
            "unless an explicit water-quality target is defined by the user's dataset."
        )
    if len(df) > 10000:
        notices.append(
            f"Large dataset ({len(df):,} rows): interactive t-SNE and silhouette scoring will "
            "use reproducible subsamples to keep response times practical."
        )
    return notices


def assess_analysis_readiness(df: pd.DataFrame, mapping: ColumnMapping) -> dict[str, dict[str, Any]]:
    """Determine which analyses are supported by the actual columns and row counts."""
    n_rows = len(df)
    valid_num = [
        c
        for c in mapping.numeric_feature_cols
        if c in df.columns
        and pd.api.types.is_numeric_dtype(df[c])
        and df[c].nunique(dropna=True) >= 2
    ]
    valid_cat = [
        c
        for c in mapping.categorical_feature_cols
        if c in df.columns
        and 2 <= df[c].nunique(dropna=True) <= MAX_ONEHOT_CARDINALITY
    ]

    # K-means
    km_ok = n_rows >= MIN_ROWS_FOR_KMEANS and (len(valid_num) >= 1 or len(valid_cat) >= 1)
    km_reason = (
        f"Ready using {len(valid_num)} numeric and {len(valid_cat)} categorical feature(s)."
        if km_ok
        else f"Requires at least {MIN_ROWS_FOR_KMEANS} rows and at least 1 non-constant numeric or low-cardinality categorical feature."
    )

    # PCA
    pca_ok = n_rows >= MIN_ROWS_FOR_PCA and len(valid_num) >= 2
    pca_reason = (
        f"Ready using {len(valid_num)} non-constant numeric feature(s)."
        if pca_ok
        else f"Requires at least {MIN_ROWS_FOR_PCA} rows and at least 2 non-constant numeric features for 2D PCA."
    )

    # t-SNE
    tsne_ok = n_rows >= MIN_ROWS_FOR_TSNE and len(valid_num) >= 2
    tsne_reason = (
        f"Ready for exploratory 2D visualization using {len(valid_num)} numeric feature(s)."
        if tsne_ok
        else f"Requires at least {MIN_ROWS_FOR_TSNE} rows and at least 2 non-constant numeric features."
    )

    # Isolation Forest
    anom_ok = n_rows >= MIN_ROWS_FOR_ANOMALIES and len(valid_num) >= 1
    anom_warnings: list[str] = []
    if anom_ok and n_rows < 50:
        anom_warnings.append("Small sample (<50 rows): anomaly scores may be unstable.")
    anom_reason = (
        f"Ready to flag unusual observations using {len(valid_num)} numeric feature(s)."
        if anom_ok
        else f"Requires at least {MIN_ROWS_FOR_ANOMALIES} rows and at least 1 non-constant numeric feature."
    )

    # Apriori
    apriori_ok = False
    apriori_reason = ""
    if not mapping.species_col or mapping.species_col not in df.columns:
        apriori_reason = "Map a species/taxon column to define transaction items."
    elif not (mapping.location_col or mapping.date_col):
        apriori_reason = "Map a location column and/or date column to group observations into meaningful transactions."
    else:
        group_cols: list[str] = []
        if mapping.location_col and mapping.location_col in df.columns:
            group_cols.append(mapping.location_col)
        temp_df = df[[c for c in [mapping.species_col, *group_cols] if c]].copy()
        if mapping.date_col and mapping.date_col in df.columns:
            parsed = parse_dates_series(df, mapping.date_col)
            temp_df["_period"] = parsed.dt.to_period("M").astype(str).replace("NaT", np.nan)
            group_cols.append("_period")
        temp_df = temp_df.dropna(subset=[mapping.species_col, *group_cols])
        if temp_df.empty:
            apriori_reason = "No complete rows remain after dropping missing species/grouping keys."
        else:
            baskets = temp_df.groupby(group_cols)[mapping.species_col].nunique()
            multi_item_baskets = int((baskets >= 2).sum())
            n_baskets = int(len(baskets))
            n_species = int(temp_df[mapping.species_col].nunique())
            if n_baskets < MIN_TRANSACTIONS_FOR_APRIORI:
                apriori_reason = (
                    f"Only {n_baskets} transaction(s) formed; need at least {MIN_TRANSACTIONS_FOR_APRIORI}."
                )
            elif n_species < 2:
                apriori_reason = "Need at least 2 distinct species items for association rules."
            elif multi_item_baskets == 0:
                apriori_reason = (
                    "Every transaction contains only 1 species; no co-occurrence associations exist."
                )
            else:
                apriori_ok = True
                apriori_reason = (
                    f"Ready: {n_baskets} transactions ({multi_item_baskets} with ≥2 species) across {n_species} distinct species."
                )

    # Decline screening
    decline_ok = False
    decline_warnings: list[str] = []
    if not mapping.species_col or mapping.species_col not in df.columns:
        decline_reason = "Cannot assess temporal trends: no species/taxon column is mapped."
    elif not mapping.date_col or mapping.date_col not in df.columns:
        decline_reason = "Cannot assess temporal trends: no observation date/year column is mapped."
    else:
        parsed = parse_dates_series(df, mapping.date_col)
        valid_dates = parsed.dropna()
        if valid_dates.empty:
            decline_reason = f"Date column '{mapping.date_col}' contains no parseable dates."
        else:
            yr_only = is_year_only_column(df, mapping.date_col)
            freq = "Y" if yr_only else "M"
            distinct_periods = int(valid_dates.dt.to_period(freq).nunique())
            if distinct_periods < 2:
                decline_reason = (
                    "Dataset appears to be a single snapshot (fewer than 2 distinct time periods). "
                    "Decline screening requires repeated observations over time."
                )
            else:
                decline_ok = True
                decline_reason = (
                    f"Ready for exploratory screening across {distinct_periods} distinct "
                    f"{'year(s)' if yr_only else 'month(s)'}."
                )
                if distinct_periods < MIN_PERIODS_FOR_DECLINE_SCREENING:
                    decline_warnings.append(
                        f"Only {distinct_periods} time period(s) available; at least "
                        f"{MIN_PERIODS_FOR_DECLINE_SCREENING} periods are recommended per series."
                    )
                if not mapping.location_col:
                    decline_warnings.append(
                        "No location column mapped; trends aggregate across all sites."
                    )
                if not mapping.count_col:
                    decline_warnings.append(
                        "No count/abundance column mapped; row counts (sightings proxy) will be used."
                    )
                if not mapping.effort_col:
                    decline_warnings.append(
                        "No survey effort column mapped; changes cannot be separated from sampling effort."
                    )

    return {
        "kmeans": {"supported": km_ok, "reason": km_reason, "warnings": []},
        "pca": {"supported": pca_ok, "reason": pca_reason, "warnings": []},
        "tsne": {"supported": tsne_ok, "reason": tsne_reason, "warnings": []},
        "apriori": {"supported": apriori_ok, "reason": apriori_reason, "warnings": []},
        "anomalies": {"supported": anom_ok, "reason": anom_reason, "warnings": anom_warnings},
        "decline_screening": {
            "supported": decline_ok,
            "reason": decline_reason,
            "warnings": decline_warnings,
        },
    }


# ---------------------------------------------------------------------------
# Feature matrix preprocessing
# ---------------------------------------------------------------------------


def prepare_feature_matrix(
    df: pd.DataFrame,
    numeric_cols: list[str],
    categorical_cols: list[str] | None = None,
    *,
    max_rows: int | None = None,
    random_state: int = DEFAULT_RANDOM_SEED,
    categorical_weight: float = 0.5,
) -> PreparedMatrix:
    """Impute, filter constant columns, scale numerics, and optionally one-hot encode categoricals."""
    dropped: dict[str, str] = {}
    imputed: dict[str, int] = {}

    # Optional reproducible sampling for expensive interactive algorithms
    total_before = len(df)
    sampled = False
    if max_rows is not None and len(df) > max_rows:
        work_df = df.sample(n=max_rows, random_state=random_state).sort_index()
        sampled = True
    else:
        work_df = df.copy()

    used_num: list[str] = []
    num_frames: list[pd.Series] = []
    for col in numeric_cols:
        if col not in work_df.columns:
            dropped[col] = "Column not found in dataset"
            continue
        series = pd.to_numeric(work_df[col], errors="coerce")
        if series.notna().sum() == 0:
            dropped[col] = "All values missing or non-numeric"
            continue
        n_missing = int(series.isna().sum())
        if n_missing > 0:
            median_val = float(series.median())
            series = series.fillna(median_val)
            imputed[col] = n_missing
        if float(series.std(ddof=0)) == 0.0:
            dropped[col] = "Zero variance (constant value)"
            continue
        used_num.append(col)
        num_frames.append(series.astype(float))

    blocks: list[np.ndarray] = []
    feature_names: list[str] = []
    scaling_desc_parts: list[str] = []

    if num_frames:
        num_df = pd.DataFrame(dict(zip(used_num, num_frames)), index=work_df.index)
        scaler = StandardScaler()
        num_scaled = scaler.fit_transform(num_df.to_numpy(dtype=float))
        blocks.append(num_scaled)
        feature_names.extend(used_num)
        scaling_desc_parts.append("StandardScaler on numeric columns (median-imputed)")

    used_cat: list[str] = []
    cat_cols_input = categorical_cols or []
    cat_cleaned_cols: dict[str, pd.Series] = {}
    for col in cat_cols_input:
        if col not in work_df.columns:
            dropped[col] = "Column not found in dataset"
            continue
        nunique = int(work_df[col].nunique(dropna=True))
        if nunique < 2:
            dropped[col] = "Fewer than 2 distinct categories"
            continue
        if nunique > MAX_ONEHOT_CARDINALITY:
            dropped[col] = (
                f"Cardinality {nunique} exceeds limit ({MAX_ONEHOT_CARDINALITY}); "
                "excluded from one-hot encoding"
            )
            continue
        n_missing = int(work_df[col].isna().sum())
        series = work_df[col].astype("object").where(work_df[col].notna(), "Missing").astype(str)
        if n_missing > 0:
            imputed[col] = n_missing
        used_cat.append(col)
        cat_cleaned_cols[col] = series

    if used_cat:
        cat_df = pd.DataFrame(cat_cleaned_cols, index=work_df.index)
        encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        cat_encoded = encoder.fit_transform(cat_df)
        if categorical_weight != 1.0:
            cat_encoded = cat_encoded * float(categorical_weight)
        blocks.append(cat_encoded)
        feature_names.extend(list(encoder.get_feature_names_out(used_cat)))
        scaling_desc_parts.append(
            f"OneHotEncoder on categorical columns (weight={categorical_weight})"
        )

    if not blocks:
        raise ValueError(
            "No usable non-constant features remained after preprocessing. "
            f"Dropped details: {dropped}"
        )

    matrix = np.hstack(blocks) if len(blocks) > 1 else blocks[0]
    return PreparedMatrix(
        matrix=matrix,
        feature_names=feature_names,
        row_indices=[int(i) for i in work_df.index.tolist()],
        original_subset=work_df,
        used_numeric_cols=used_num,
        used_categorical_cols=used_cat,
        dropped_cols=dropped,
        imputed_counts=imputed,
        sampled=sampled,
        total_rows_before_sampling=total_before,
        scaling_method="; ".join(scaling_desc_parts),
    )


# ---------------------------------------------------------------------------
# JSON safety utility
# ---------------------------------------------------------------------------


def make_json_safe(obj: Any) -> Any:
    """Recursively convert numpy, pandas, NaN, and Inf values into strict JSON types."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        return {str(k): make_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [make_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        if np.isnan(val) or np.isinf(val):
            return None
        return val
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp,)):
        if pd.isna(obj):
            return None
        return obj.isoformat()
    if isinstance(obj, np.ndarray):
        return make_json_safe(obj.tolist())
    try:
        if pd.isna(obj):
            return None
    except (TypeError, ValueError):
        pass
    return obj
