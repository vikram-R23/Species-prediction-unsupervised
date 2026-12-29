"""FastAPI backend for the species monitoring and conservation-support application.

Provides validated REST endpoints for dataset discovery/upload/Kaggle retrieval,
column-role mapping, unsupervised ML analyses, possible decline screening, and
conservation-support brief generation with thread-safe result caching.
"""

from __future__ import annotations

import hashlib
import json
import sys
import threading
from pathlib import Path
from typing import Any, Literal

# Allow running both from inside backend/ (uvicorn api:app) and from root (uvicorn backend.api:app)
_BACKEND_DIR = str(Path(__file__).resolve().parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from config import (
    BASE_DIR,
    DEFAULT_MAX_TSNE_ROWS,
    DEFAULT_RANDOM_SEED,
    DEMO_CSV_PATH,
    MAX_APRIORI_ITEMS,
    MAX_UPLOAD_MB,
    MIN_PERIODS_FOR_DECLINE_SCREENING,
)
from dataset import (
    ColumnMapping,
    build_dataset_summary,
    check_kaggle_status,
    download_kaggle_dataset,
    ensure_data_dirs,
    infer_column_mapping,
    list_local_datasets,
    load_csv_dataset,
    make_json_safe,
    resolve_safe_dataset_path,
    save_uploaded_csv,
)
from trainmodel import (
    build_conservation_brief,
    build_regional_dashboard,
    build_simple_summary,
    run_apriori,
    run_decline_screening,
    run_isolation_forest,
    run_kmeans,
    run_pca,
    run_tsne,
)

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Species Monitoring & Conservation-Support API",
    description=(
        "Exploratory unsupervised ML and trend-screening backend for biodiversity "
        "monitoring. Outputs support investigation and do NOT prove population declines."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8501",
        "http://127.0.0.1:8501",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Thread-safe in-memory state & analysis cache
# ---------------------------------------------------------------------------


class AppState:
    """Caches the active dataframe, metadata, column mapping, and model outputs."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.df: pd.DataFrame | None = None
        self.meta: dict[str, Any] | None = None
        self.mapping: ColumnMapping | None = None
        self.analysis_cache: dict[str, dict[str, Any]] = {}
        self.latest_by_type: dict[str, dict[str, Any]] = {}
        self.generation: int = 0
        self.cache_hits: int = 0
        self.cache_misses: int = 0

    def load_initial_if_available(self) -> None:
        """Auto-load the largest non-demo, non-dictionary CSV in data/, else load.csv."""
        ensure_data_dirs()
        datasets = list_local_datasets()
        if not datasets:
            return
        # Prefer a real user/Kaggle data CSV over data_dictionary.csv or synthetic load.csv
        real = [
            d
            for d in datasets
            if not d["is_synthetic_demo"] and "dictionary" not in d["name"].lower()
        ]
        if real:
            real.sort(key=lambda d: d["size_kb"], reverse=True)
            chosen = real[0]
        else:
            non_demo = [d for d in datasets if not d["is_synthetic_demo"]]
            chosen = non_demo[0] if non_demo else datasets[0]
        try:
            self.load_by_id(chosen["id"])
        except Exception:
            if DEMO_CSV_PATH.is_file():
                self.load_by_id(DEMO_CSV_PATH.name)

    def load_by_id(self, dataset_id: str) -> dict[str, Any]:
        path = resolve_safe_dataset_path(dataset_id)
        df, meta = load_csv_dataset(path)
        mapping = infer_column_mapping(df)
        with self._lock:
            self.df = df
            self.meta = meta
            self.mapping = mapping
            self.analysis_cache.clear()
            self.latest_by_type.clear()
            self.generation += 1
            return build_dataset_summary(df, meta, mapping)

    def require_loaded(self) -> tuple[pd.DataFrame, dict[str, Any], ColumnMapping]:
        with self._lock:
            if self.df is None or self.meta is None or self.mapping is None:
                raise HTTPException(
                    status_code=400,
                    detail="No dataset is currently loaded. Select a local CSV, upload a CSV, or download from Kaggle.",
                )
            return self.df, self.meta, self.mapping

    def update_mapping(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            df, meta, _ = self.require_loaded()
            new_mapping = ColumnMapping.from_dict(payload, list(df.columns))
            if self.mapping is None or new_mapping.fingerprint() != self.mapping.fingerprint():
                self.mapping = new_mapping
                self.analysis_cache.clear()
                self.latest_by_type.clear()
                self.generation += 1
            return build_dataset_summary(df, meta, self.mapping)

    def get_or_compute(
        self, analysis_type: str, params: dict[str, Any], compute_fn: Any
    ) -> tuple[dict[str, Any], bool]:
        with self._lock:
            _, meta, mapping = self.require_loaded()
            gen = self.generation
            key_src = json.dumps(
                {
                    "ds": meta["fingerprint"],
                    "map": mapping.fingerprint(),
                    "type": analysis_type,
                    "params": params,
                },
                sort_keys=True,
                default=str,
            )
            cache_key = hashlib.sha256(key_src.encode("utf-8")).hexdigest()[:24]
            if cache_key in self.analysis_cache:
                self.cache_hits += 1
                result = self.analysis_cache[cache_key]
                self.latest_by_type[analysis_type] = result
                return result, True

        # Compute outside lock; only store if dataset/mapping has not changed meanwhile
        result = compute_fn()
        with self._lock:
            self.cache_misses += 1
            if self.generation == gen:
                self.analysis_cache[cache_key] = result
                self.latest_by_type[analysis_type] = result
        return result, False

    def cache_info(self) -> dict[str, Any]:
        with self._lock:
            return {
                "cached_entries": len(self.analysis_cache),
                "analyses_ready_for_brief": sorted(self.latest_by_type.keys()),
                "cache_hits": self.cache_hits,
                "cache_misses": self.cache_misses,
            }

    def snapshot_latest(self) -> dict[str, Any]:
        with self._lock:
            return dict(self.latest_by_type)


STATE = AppState()
STATE.load_initial_if_available()


# ---------------------------------------------------------------------------
# Request schemas
# ---------------------------------------------------------------------------


class SelectDatasetRequest(BaseModel):
    dataset_id: str = Field(..., min_length=1, description="Relative path inside data/ or 'load.csv'.")


class KaggleDownloadRequest(BaseModel):
    slug: str | None = Field(
        default=None,
        description="Kaggle dataset slug 'owner/dataset-name'. Defaults to recommended dataset.",
    )
    auto_load_first_csv: bool = True


class ColumnMappingRequest(BaseModel):
    species_col: str | None = None
    date_col: str | None = None
    location_col: str | None = None
    count_col: str | None = None
    effort_col: str | None = None
    lat_col: str | None = None
    lon_col: str | None = None
    category_col: str | None = None
    habitat_cols: list[str] = Field(default_factory=list)
    water_indicator_cols: list[str] = Field(default_factory=list)
    numeric_feature_cols: list[str] = Field(default_factory=list)
    categorical_feature_cols: list[str] = Field(default_factory=list)


class ClusterRequest(BaseModel):
    numeric_cols: list[str] | None = None
    categorical_cols: list[str] | None = None
    n_clusters: int = Field(default=3, ge=2, le=15)
    k_min: int | None = Field(default=2, ge=2, le=12)
    k_max: int | None = Field(default=6, ge=2, le=15)
    unit: Literal["observations", "locations", "time_periods"] = "observations"
    period_freq: Literal["M", "Q", "Y"] = "M"
    max_rows: int = Field(default=15000, ge=50, le=100000)
    random_state: int = Field(default=DEFAULT_RANDOM_SEED, ge=0, le=999999)


class PCARequest(BaseModel):
    numeric_cols: list[str] | None = None
    n_components: int | None = Field(default=None, ge=2, le=30)
    color_col: str | None = None
    max_rows: int = Field(default=15000, ge=50, le=100000)
    random_state: int = Field(default=DEFAULT_RANDOM_SEED, ge=0, le=999999)


class TSNERequest(BaseModel):
    numeric_cols: list[str] | None = None
    perplexity: float = Field(default=30.0, ge=2.0, le=50.0)
    max_rows: int = Field(default=DEFAULT_MAX_TSNE_ROWS, ge=10, le=5000)
    color_col: str | None = None
    random_state: int = Field(default=DEFAULT_RANDOM_SEED, ge=0, le=999999)


class AprioriRequest(BaseModel):
    transaction_mode: Literal[
        "location_month", "location_quarter", "location_year", "location_date", "location"
    ] = "location_month"
    min_support: float = Field(default=0.1, ge=0.01, le=0.95)
    min_confidence: float = Field(default=0.5, ge=0.01, le=1.0)
    min_lift: float = Field(default=1.0, ge=0.1, le=50.0)
    max_items: int = Field(default=MAX_APRIORI_ITEMS, ge=5, le=200)


class AnomalyRequest(BaseModel):
    numeric_cols: list[str] | None = None
    contamination: float = Field(default=0.05, ge=0.01, le=0.25)
    max_rows: int = Field(default=15000, ge=20, le=100000)
    random_state: int = Field(default=DEFAULT_RANDOM_SEED, ge=0, le=999999)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/health")
def health_check() -> dict[str, Any]:
    """Service status without exposing sensitive details or credentials."""
    dataset_loaded = STATE.meta is not None
    return {
        "status": "ok",
        "service": "species-monitoring-api",
        "dataset_loaded": dataset_loaded,
        "active_dataset_id": STATE.meta["dataset_id"] if STATE.meta else None,
        "is_synthetic_demo": STATE.meta["is_synthetic_demo"] if STATE.meta else False,
        "cache": STATE.cache_info(),
    }


@app.get("/datasets")
def get_available_datasets() -> dict[str, Any]:
    """List local/uploaded CSVs, the labeled demo CSV, and Kaggle readiness (no secrets)."""
    return {
        "datasets": list_local_datasets(),
        "active_dataset_id": STATE.meta["dataset_id"] if STATE.meta else None,
        "kaggle_status": check_kaggle_status(),
    }


@app.post("/datasets/select")
def select_dataset(req: SelectDatasetRequest) -> dict[str, Any]:
    """Load a local dataset from data/ or load.csv."""
    try:
        summary = STATE.load_by_id(req.dataset_id)
        return make_json_safe(summary)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/datasets/upload")
async def upload_dataset(file: UploadFile = File(...)) -> dict[str, Any]:
    """Upload a user-provided CSV into data/uploads/ and activate it."""
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are accepted.")

    max_bytes = MAX_UPLOAD_MB * 1024 * 1024
    content = await file.read(max_bytes + 1)
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Uploaded file exceeds the {MAX_UPLOAD_MB} MB safety limit.",
        )

    try:
        saved_path: Path = save_uploaded_csv(file.filename, content)
        rel_id = saved_path.relative_to(BASE_DIR).as_posix()
        summary = STATE.load_by_id(rel_id)
        return make_json_safe(summary)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/datasets/kaggle-download")
def trigger_kaggle_download(req: KaggleDownloadRequest) -> dict[str, Any]:
    """Download a Kaggle dataset via the official Kaggle CLI into data/."""
    try:
        info = download_kaggle_dataset(slug=req.slug)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    summary = None
    if req.auto_load_first_csv and info["downloaded_csv_files"]:
        summary = STATE.load_by_id(info["downloaded_csv_files"][0])

    return make_json_safe({"download": info, "loaded_summary": summary})


@app.get("/dataset/summary")
def dataset_summary() -> dict[str, Any]:
    """Return active dataset size, columns, missing values, mapping, and analysis readiness."""
    df, meta, mapping = STATE.require_loaded()
    return make_json_safe(build_dataset_summary(df, meta, mapping))


@app.post("/dataset/mapping")
def update_column_mapping(req: ColumnMappingRequest) -> dict[str, Any]:
    """Update column-role mapping and refresh analysis readiness."""
    try:
        summary = STATE.update_mapping(req.model_dump())
        return make_json_safe(summary)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/analysis/cluster")
def analysis_cluster(req: ClusterRequest) -> dict[str, Any]:
    """Run K-means clustering with optional elbow/silhouette comparison."""
    df, _, mapping = STATE.require_loaded()
    if req.k_min is not None and req.k_max is not None and req.k_min > req.k_max:
        raise HTTPException(status_code=400, detail="k_min must be less than or equal to k_max.")

    try:
        result, cached = STATE.get_or_compute(
            "kmeans",
            req.model_dump(),
            lambda: run_kmeans(
                df,
                mapping,
                numeric_cols=req.numeric_cols,
                categorical_cols=req.categorical_cols,
                n_clusters=req.n_clusters,
                k_min=req.k_min,
                k_max=req.k_max,
                unit=req.unit,
                period_freq=req.period_freq,
                max_rows=req.max_rows,
                random_state=req.random_state,
            ),
        )
        return make_json_safe({**result, "from_cache": cached})
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/analysis/pca")
def analysis_pca(req: PCARequest) -> dict[str, Any]:
    """Run PCA on scaled numeric features."""
    df, _, mapping = STATE.require_loaded()
    try:
        result, cached = STATE.get_or_compute(
            "pca",
            req.model_dump(),
            lambda: run_pca(
                df,
                mapping,
                numeric_cols=req.numeric_cols,
                n_components=req.n_components,
                color_col=req.color_col,
                max_rows=req.max_rows,
                random_state=req.random_state,
            ),
        )
        return make_json_safe({**result, "from_cache": cached})
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/analysis/tsne")
def analysis_tsne(req: TSNERequest) -> dict[str, Any]:
    """Run exploratory 2D t-SNE visualization."""
    df, _, mapping = STATE.require_loaded()
    try:
        result, cached = STATE.get_or_compute(
            "tsne",
            req.model_dump(),
            lambda: run_tsne(
                df,
                mapping,
                numeric_cols=req.numeric_cols,
                perplexity=req.perplexity,
                max_rows=req.max_rows,
                color_col=req.color_col,
                random_state=req.random_state,
            ),
        )
        return make_json_safe({**result, "from_cache": cached})
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/analysis/apriori")
def analysis_apriori(req: AprioriRequest) -> dict[str, Any]:
    """Run Apriori association rule mining when meaningful transactions can be built."""
    df, _, mapping = STATE.require_loaded()
    try:
        result, cached = STATE.get_or_compute(
            "apriori",
            req.model_dump(),
            lambda: run_apriori(
                df,
                mapping,
                transaction_mode=req.transaction_mode,
                min_support=req.min_support,
                min_confidence=req.min_confidence,
                min_lift=req.min_lift,
                max_items=req.max_items,
            ),
        )
        return make_json_safe({**result, "from_cache": cached})
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/analysis/trends")
def analysis_trends(
    freq: Literal["M", "Q", "Y"] = Query(default="M"),
    min_periods: int = Query(default=MIN_PERIODS_FOR_DECLINE_SCREENING, ge=2, le=50),
    species_filter: str | None = Query(default=None),
    location_filter: str | None = Query(default=None),
    decline_threshold_pct: float = Query(default=20.0, ge=5.0, le=90.0),
) -> dict[str, Any]:
    """Return exploratory observation trends and possible decline signals."""
    df, _, mapping = STATE.require_loaded()
    params = {
        "freq": freq,
        "min_periods": min_periods,
        "species_filter": species_filter,
        "location_filter": location_filter,
        "decline_threshold_pct": decline_threshold_pct,
    }
    try:
        result, cached = STATE.get_or_compute(
            "trends",
            params,
            lambda: run_decline_screening(
                df,
                mapping,
                freq=freq,
                min_periods=min_periods,
                species_filter=species_filter,
                location_filter=location_filter,
                decline_threshold_pct=decline_threshold_pct,
            ),
        )
        return make_json_safe({**result, "from_cache": cached})
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/analysis/anomalies")
def analysis_anomalies(req: AnomalyRequest) -> dict[str, Any]:
    """Flag unusual observations for manual review using Isolation Forest."""
    df, _, mapping = STATE.require_loaded()
    try:
        result, cached = STATE.get_or_compute(
            "anomalies",
            req.model_dump(),
            lambda: run_isolation_forest(
                df,
                mapping,
                numeric_cols=req.numeric_cols,
                contamination=req.contamination,
                max_rows=req.max_rows,
                random_state=req.random_state,
            ),
        )
        return make_json_safe({**result, "from_cache": cached})
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/analysis/conservation-brief")
def analysis_conservation_brief() -> dict[str, Any]:
    """Synthesize observed summaries and cautious follow-up prompts from cached runs."""
    df, meta, mapping = STATE.require_loaded()
    latest = STATE.snapshot_latest()
    return make_json_safe(build_conservation_brief(df, meta, mapping, latest))


@app.get("/analysis/simple-summary")
def analysis_simple_summary() -> dict[str, Any]:
    """Return a plain-English summary of species/places needing review and cautious habitat actions."""
    df, meta, mapping = STATE.require_loaded()
    latest = STATE.snapshot_latest()
    # Ensure temporal screening status is computed once (fast & cached)
    if "trends" not in latest:
        params = {
            "freq": "M",
            "min_periods": MIN_PERIODS_FOR_DECLINE_SCREENING,
            "species_filter": None,
            "location_filter": None,
            "decline_threshold_pct": 20.0,
        }
        try:
            trend_res, _ = STATE.get_or_compute(
                "trends",
                params,
                lambda: run_decline_screening(df, mapping),
            )
            latest["trends"] = trend_res
        except Exception:
            pass
    return make_json_safe(build_simple_summary(df, meta, mapping, latest))


@app.get("/analysis/regional-dashboard")
def analysis_regional_dashboard(
    region_col: str | None = Query(default=None),
    region_filter: str | None = Query(default=None),
    kingdom_filter: str | None = Query(default=None),
    forest_only: bool = Query(default=False),
    max_map_points: int = Query(default=3500, ge=100, le=5000),
) -> dict[str, Any]:
    """Return region-based biodiversity monitoring priority data for the executive dashboard."""
    df, meta, mapping = STATE.require_loaded()
    latest = STATE.snapshot_latest()
    if "trends" not in latest:
        t_params = {
            "freq": "M",
            "min_periods": MIN_PERIODS_FOR_DECLINE_SCREENING,
            "species_filter": None,
            "location_filter": None,
            "decline_threshold_pct": 20.0,
        }
        try:
            trend_res, _ = STATE.get_or_compute(
                "trends",
                t_params,
                lambda: run_decline_screening(df, mapping),
            )
            latest["trends"] = trend_res
        except Exception:
            pass

    params = {
        "region_col": region_col,
        "region_filter": region_filter,
        "kingdom_filter": kingdom_filter,
        "forest_only": forest_only,
        "max_map_points": max_map_points,
        "has_anomalies": "anomalies" in latest,
    }
    result, cached = STATE.get_or_compute(
        "regional_dashboard",
        params,
        lambda: build_regional_dashboard(
            df,
            meta,
            mapping,
            latest,
            region_col=region_col,
            region_filter=region_filter,
            kingdom_filter=kingdom_filter,
            forest_only=forest_only,
            max_map_points=max_map_points,
        ),
    )
    return make_json_safe({**result, "from_cache": cached})


@app.get("/cache/status")
def cache_status() -> dict[str, Any]:
    """Inspect backend analysis cache statistics."""
    return STATE.cache_info()
