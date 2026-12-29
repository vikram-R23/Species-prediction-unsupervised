"""Unsupervised machine learning, possible decline screening, and conservation brief logic.

All functions operate on dynamic ColumnMapping settings and make conservative,
uncertainty-aware statements. Unsupervised models can highlight structure, unusual
records, and co-occurrences, but cannot prove population declines or causation.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score

from config import (
    DEFAULT_MAX_TSNE_ROWS,
    DEFAULT_RANDOM_SEED,
    MAX_APRIORI_ITEMS,
    MAX_CLUSTER_SILHOUETTE_ROWS,
    MIN_PERIODS_FOR_DECLINE_SCREENING,
    MIN_ROWS_FOR_ANOMALIES,
    MIN_ROWS_FOR_KMEANS,
    MIN_ROWS_FOR_PCA,
    MIN_ROWS_FOR_TSNE,
    MIN_TRANSACTIONS_FOR_APRIORI,
)
from dataset import (
    ColumnMapping,
    is_year_only_column,
    make_json_safe,
    parse_dates_series,
    prepare_feature_matrix,
)

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _aggregate_for_clustering_unit(
    df: pd.DataFrame,
    mapping: ColumnMapping,
    unit: str,
    numeric_cols: list[str],
    categorical_cols: list[str],
    freq: str = "M",
) -> tuple[pd.DataFrame, list[str], list[str], str, list[str]]:
    """Optionally aggregate raw observations to locations or time periods."""
    notes: list[str] = []
    if unit == "observations":
        label_col = mapping.species_col or mapping.location_col
        return df, numeric_cols, categorical_cols, "individual observation rows", notes

    if unit == "locations":
        if not mapping.location_col or mapping.location_col not in df.columns:
            raise ValueError(
                "Clustering by 'locations' requires a mapped location column."
            )
        valid_num = [c for c in numeric_cols if c in df.columns]
        agg_dict: dict[str, str] = {c: "median" for c in valid_num}
        grouped = df.dropna(subset=[mapping.location_col]).groupby(mapping.location_col)
        agg_df = grouped.agg(agg_dict) if agg_dict else pd.DataFrame(index=grouped.size().index)
        agg_df["record_count"] = grouped.size()
        if mapping.species_col and mapping.species_col in df.columns:
            agg_df["unique_species_count"] = grouped[mapping.species_col].nunique()
        agg_df = agg_df.reset_index()
        new_num = [c for c in agg_df.columns if c != mapping.location_col]
        notes.append(
            f"Aggregated rows by '{mapping.location_col}' using median for numeric features, "
            "plus record_count"
            + (" and unique_species_count." if "unique_species_count" in agg_df.columns else ".")
        )
        if categorical_cols:
            notes.append(
                "Categorical columns were omitted during location aggregation to avoid ambiguous mode selection."
            )
        return agg_df, new_num, [], f"locations ('{mapping.location_col}')", notes

    if unit == "time_periods":
        if not mapping.date_col or mapping.date_col not in df.columns:
            raise ValueError(
                "Clustering by 'time_periods' requires a mapped date column."
            )
        parsed = parse_dates_series(df, mapping.date_col)
        yr_only = is_year_only_column(df, mapping.date_col)
        eff_freq = "Y" if yr_only else freq
        work = df.copy()
        work["_time_period"] = parsed.dt.to_period(eff_freq).astype(str)
        work.loc[parsed.isna(), "_time_period"] = np.nan
        work = work.dropna(subset=["_time_period"])
        if work.empty:
            raise ValueError("No valid dates remained to aggregate by time period.")
        valid_num = [c for c in numeric_cols if c in work.columns]
        agg_dict = {c: "median" for c in valid_num}
        grouped = work.groupby("_time_period")
        agg_df = grouped.agg(agg_dict) if agg_dict else pd.DataFrame(index=grouped.size().index)
        agg_df["record_count"] = grouped.size()
        if mapping.species_col and mapping.species_col in work.columns:
            agg_df["unique_species_count"] = grouped[mapping.species_col].nunique()
        agg_df = agg_df.reset_index().sort_values("_time_period").reset_index(drop=True)
        new_num = [c for c in agg_df.columns if c != "_time_period"]
        notes.append(
            f"Aggregated rows by time period ({eff_freq}) using median for numeric features, "
            "plus record_count"
            + (" and unique_species_count." if "unique_species_count" in agg_df.columns else ".")
        )
        if categorical_cols:
            notes.append(
                "Categorical columns were omitted during time-period aggregation."
            )
        return agg_df, new_num, [], f"time periods ({eff_freq})", notes

    raise ValueError("Invalid unit. Expected 'observations', 'locations', or 'time_periods'.")


# ---------------------------------------------------------------------------
# 1. K-means clustering
# ---------------------------------------------------------------------------


def run_kmeans(
    df: pd.DataFrame,
    mapping: ColumnMapping,
    *,
    numeric_cols: list[str] | None = None,
    categorical_cols: list[str] | None = None,
    n_clusters: int = 3,
    k_min: int | None = 2,
    k_max: int | None = 6,
    unit: str = "observations",
    period_freq: str = "M",
    max_rows: int | None = 15000,
    random_state: int = DEFAULT_RANDOM_SEED,
) -> dict[str, Any]:
    """Run reproducible K-means clustering with optional k-comparison metrics."""
    sel_num = numeric_cols if numeric_cols is not None else list(mapping.numeric_feature_cols)
    sel_cat = (
        categorical_cols
        if categorical_cols is not None
        else list(mapping.categorical_feature_cols)
    )

    work_df, use_num, use_cat, unit_desc, agg_notes = _aggregate_for_clustering_unit(
        df, mapping, unit, sel_num, sel_cat, freq=period_freq
    )

    if len(work_df) < MIN_ROWS_FOR_KMEANS:
        raise ValueError(
            f"K-means clustering needs at least {MIN_ROWS_FOR_KMEANS} {unit_desc}, "
            f"but only {len(work_df)} available."
        )

    prep = prepare_feature_matrix(
        work_df,
        use_num,
        use_cat,
        max_rows=max_rows,
        random_state=random_state,
    )
    X = prep.matrix
    n_samples = X.shape[0]
    if n_samples < MIN_ROWS_FOR_KMEANS:
        raise ValueError(
            f"Only {n_samples} usable rows remained after preprocessing; need at least {MIN_ROWS_FOR_KMEANS}."
        )

    k = max(2, min(int(n_clusters), n_samples - 1))
    notes = list(agg_notes)
    if k != int(n_clusters):
        notes.append(f"Adjusted n_clusters from {n_clusters} to {k} to fit {n_samples} rows.")
    if prep.sampled:
        notes.append(
            f"Subsampled {n_samples:,} of {prep.total_rows_before_sampling:,} rows reproducibly "
            f"(seed={random_state}) for responsive clustering."
        )

    # Optional comparison across k range
    k_comparison: list[dict[str, Any]] = []
    if k_min is not None and k_max is not None and k_max >= k_min:
        lo = max(2, int(k_min))
        hi = min(int(k_max), n_samples - 1)
        # Reproducible subsample for silhouette computation on large datasets
        sil_idx = None
        if n_samples > MAX_CLUSTER_SILHOUETTE_ROWS:
            rng = np.random.default_rng(random_state)
            sil_idx = np.sort(rng.choice(n_samples, size=MAX_CLUSTER_SILHOUETTE_ROWS, replace=False))
            notes.append(
                f"Silhouette scores computed on a reproducible {MAX_CLUSTER_SILHOUETTE_ROWS:,}-row subsample."
            )
        for cand_k in range(lo, hi + 1):
            km_c = KMeans(n_clusters=cand_k, n_init=10, random_state=random_state)
            labels_c = km_c.fit_predict(X)
            sil_val: float | None = None
            if len(set(labels_c)) >= 2:
                try:
                    if sil_idx is not None:
                        sil_val = float(silhouette_score(X[sil_idx], labels_c[sil_idx]))
                    else:
                        sil_val = float(silhouette_score(X, labels_c))
                except Exception:
                    sil_val = None
            k_comparison.append(
                {
                    "k": cand_k,
                    "inertia": round(float(km_c.inertia_), 4),
                    "silhouette_score": round(sil_val, 4) if sil_val is not None else None,
                }
            )

    model = KMeans(n_clusters=k, n_init=10, random_state=random_state)
    labels = model.fit_predict(X)

    sil_selected: float | None = None
    if len(set(labels)) >= 2:
        try:
            if n_samples > MAX_CLUSTER_SILHOUETTE_ROWS:
                rng = np.random.default_rng(random_state)
                s_idx = np.sort(rng.choice(n_samples, size=MAX_CLUSTER_SILHOUETTE_ROWS, replace=False))
                sil_selected = float(silhouette_score(X[s_idx], labels[s_idx]))
            else:
                sil_selected = float(silhouette_score(X, labels))
        except Exception:
            sil_selected = None

    # Build 2D projection via PCA purely for scatter plotting
    proj_points: list[dict[str, Any]] = []
    proj_var_explained: list[float] = []
    if X.shape[1] >= 2:
        pca_viz = PCA(n_components=2, random_state=random_state)
        coords = pca_viz.fit_transform(X)
        proj_var_explained = [round(float(v) * 100, 2) for v in pca_viz.explained_variance_ratio_]
    else:
        coords = np.column_stack([X[:, 0], np.zeros(n_samples)])
        proj_var_explained = [100.0, 0.0]

    # Attach readable identifiers to scatter points & assignments
    meta_cols: list[str] = []
    if unit == "locations" and mapping.location_col in prep.original_subset.columns:
        meta_cols.append(mapping.location_col)
    elif unit == "time_periods" and "_time_period" in prep.original_subset.columns:
        meta_cols.append("_time_period")
    else:
        for col in (mapping.species_col, mapping.location_col, mapping.date_col, mapping.count_col):
            if col and col in prep.original_subset.columns and col not in meta_cols:
                meta_cols.append(col)

    assignments: list[dict[str, Any]] = []
    orig = prep.original_subset.reset_index(drop=True)
    # Limit embedded scatter points for huge payloads while preserving full summaries
    plot_limit = 3000
    plot_indices = (
        np.sort(np.random.default_rng(random_state).choice(n_samples, size=plot_limit, replace=False))
        if n_samples > plot_limit
        else np.arange(n_samples)
    )
    if n_samples > plot_limit:
        notes.append(f"Scatter plot displays a reproducible sample of {plot_limit:,} points out of {n_samples:,}.")

    for i in range(n_samples):
        rec: dict[str, Any] = {
            "row_index": prep.row_indices[i],
            "cluster": int(labels[i]),
            "pc1": round(float(coords[i, 0]), 5),
            "pc2": round(float(coords[i, 1]), 5),
        }
        for col in meta_cols:
            rec[col] = orig.loc[i, col]
        for col in prep.used_numeric_cols[:8]:
            rec[col] = orig.loc[i, col]
        assignments.append(rec)

    proj_points = [assignments[int(i)] for i in plot_indices]

    # Cluster summaries in original unscaled units
    summary_df = orig.copy()
    summary_df["_cluster"] = labels
    cluster_profiles: list[dict[str, Any]] = []
    for cid in sorted(summary_df["_cluster"].unique()):
        sub = summary_df[summary_df["_cluster"] == cid]
        profile: dict[str, Any] = {
            "cluster": int(cid),
            "count": int(len(sub)),
            "share_pct": round((len(sub) / n_samples) * 100, 2),
            "numeric_medians": {},
            "numeric_means": {},
            "top_categories": {},
        }
        for col in prep.used_numeric_cols:
            vals = pd.to_numeric(sub[col], errors="coerce").dropna()
            profile["numeric_medians"][col] = round(float(vals.median()), 4) if not vals.empty else None
            profile["numeric_means"][col] = round(float(vals.mean()), 4) if not vals.empty else None
        for col in (mapping.location_col, mapping.species_col, mapping.category_col, *prep.used_categorical_cols):
            if col and col in sub.columns and col not in profile["top_categories"]:
                vc = sub[col].dropna().astype(str).value_counts().head(3)
                profile["top_categories"][col] = [
                    {"value": str(idx), "count": int(cnt)} for idx, cnt in vc.items()
                ]
        cluster_profiles.append(profile)

    return make_json_safe(
        {
            "supported": True,
            "unit": unit,
            "unit_description": unit_desc,
            "n_clusters": k,
            "n_rows_clustered": n_samples,
            "inertia": round(float(model.inertia_), 4),
            "silhouette_score": round(sil_selected, 4) if sil_selected is not None else None,
            "k_comparison": k_comparison,
            "cluster_profiles": cluster_profiles,
            "plot_points": proj_points,
            "plot_variance_explained_pct": proj_var_explained,
            "assignments_preview": assignments[:500],
            "assignments_truncated": len(assignments) > 500,
            "assignments_full": assignments if len(assignments) <= 5000 else assignments[:5000],
            "used_numeric_cols": prep.used_numeric_cols,
            "used_categorical_cols": prep.used_categorical_cols,
            "feature_count_after_encoding": len(prep.feature_names),
            "dropped_cols": prep.dropped_cols,
            "imputed_counts": prep.imputed_counts,
            "scaling_method": prep.scaling_method,
            "random_state": random_state,
            "notes": notes,
            "interpretation_note": (
                "K-means groups records that have similar values across the selected scaled features. "
                "Clusters are exploratory mathematical groupings—NOT confirmed species categories, "
                "ecological communities, or causes of population decline."
            ),
        }
    )


# ---------------------------------------------------------------------------
# 2. Principal Component Analysis (PCA)
# ---------------------------------------------------------------------------


def run_pca(
    df: pd.DataFrame,
    mapping: ColumnMapping,
    *,
    numeric_cols: list[str] | None = None,
    n_components: int | None = None,
    color_col: str | None = None,
    max_rows: int | None = 15000,
    random_state: int = DEFAULT_RANDOM_SEED,
) -> dict[str, Any]:
    """Apply PCA to scaled numeric features and return coordinates, variance, and loadings."""
    sel_num = numeric_cols if numeric_cols is not None else list(mapping.numeric_feature_cols)
    if len(df) < MIN_ROWS_FOR_PCA:
        raise ValueError(
            f"PCA requires at least {MIN_ROWS_FOR_PCA} rows, but dataset has {len(df)}."
        )

    prep = prepare_feature_matrix(
        df,
        sel_num,
        categorical_cols=[],
        max_rows=max_rows,
        random_state=random_state,
    )
    if prep.matrix.shape[1] < 2:
        raise ValueError(
            "2D PCA requires at least 2 usable non-constant numeric features after preprocessing. "
            f"Usable: {prep.used_numeric_cols}. Dropped: {prep.dropped_cols}"
        )

    max_comps = min(prep.matrix.shape[0], prep.matrix.shape[1])
    k_comp = max_comps if n_components is None else max(2, min(int(n_components), max_comps))

    pca = PCA(n_components=k_comp, random_state=random_state)
    transformed = pca.fit_transform(prep.matrix)

    explained = [round(float(v) * 100, 3) for v in pca.explained_variance_ratio_]
    cumulative = [round(float(v) * 100, 3) for v in np.cumsum(pca.explained_variance_ratio_)]

    components_summary = [
        {
            "component": f"PC{i + 1}",
            "explained_variance_pct": explained[i],
            "cumulative_variance_pct": cumulative[i],
        }
        for i in range(k_comp)
    ]

    # Loadings for up to first 5 components
    n_load = min(5, k_comp)
    loadings: list[dict[str, Any]] = []
    for f_idx, fname in enumerate(prep.used_numeric_cols):
        row: dict[str, Any] = {"feature": fname}
        for c_idx in range(n_load):
            row[f"PC{c_idx + 1}"] = round(float(pca.components_[c_idx, f_idx]), 4)
        loadings.append(row)

    orig = prep.original_subset.reset_index(drop=True)
    n_samples = len(orig)
    plot_limit = 3000
    notes: list[str] = []
    if prep.sampled:
        notes.append(
            f"PCA fitted on a reproducible sample of {n_samples:,} of {prep.total_rows_before_sampling:,} rows."
        )
    if n_samples > plot_limit:
        plot_idx = np.sort(
            np.random.default_rng(random_state).choice(n_samples, size=plot_limit, replace=False)
        )
        notes.append(
            f"2D scatter plot shows a reproducible sample of {plot_limit:,} points."
        )
    else:
        plot_idx = np.arange(n_samples)

    chosen_color = color_col if (color_col and color_col in orig.columns) else (
        mapping.location_col if mapping.location_col in orig.columns else mapping.species_col
    )

    points: list[dict[str, Any]] = []
    for idx in plot_idx:
        i = int(idx)
        pt: dict[str, Any] = {
            "row_index": prep.row_indices[i],
            "PC1": round(float(transformed[i, 0]), 5),
            "PC2": round(float(transformed[i, 1]), 5),
        }
        if chosen_color and chosen_color in orig.columns:
            pt["color_label"] = None if pd.isna(orig.loc[i, chosen_color]) else str(orig.loc[i, chosen_color])
        for col in (mapping.species_col, mapping.location_col, mapping.date_col):
            if col and col in orig.columns:
                pt[col] = orig.loc[i, col]
        points.append(pt)

    return make_json_safe(
        {
            "supported": True,
            "n_rows": n_samples,
            "n_components": k_comp,
            "pc1_pc2_variance_pct": round(explained[0] + explained[1], 2),
            "components_summary": components_summary,
            "loadings": loadings,
            "color_col": chosen_color,
            "points": points,
            "used_numeric_cols": prep.used_numeric_cols,
            "dropped_cols": prep.dropped_cols,
            "imputed_counts": prep.imputed_counts,
            "scaling_method": prep.scaling_method,
            "random_state": random_state,
            "notes": notes,
            "interpretation_note": (
                "PCA summarizes linear variance across scaled numeric features into uncorrelated "
                "axes (PC1, PC2, ...). Components are mathematical summaries and may not correspond "
                "directly to a single ecological factor or conservation threat."
            ),
        }
    )


# ---------------------------------------------------------------------------
# 3. t-SNE exploratory 2D visualization
# ---------------------------------------------------------------------------


def run_tsne(
    df: pd.DataFrame,
    mapping: ColumnMapping,
    *,
    numeric_cols: list[str] | None = None,
    perplexity: float = 30.0,
    max_rows: int = DEFAULT_MAX_TSNE_ROWS,
    color_col: str | None = None,
    random_state: int = DEFAULT_RANDOM_SEED,
) -> dict[str, Any]:
    """Run reproducible 2D t-SNE strictly for exploratory visualization."""
    sel_num = numeric_cols if numeric_cols is not None else list(mapping.numeric_feature_cols)
    if len(df) < MIN_ROWS_FOR_TSNE:
        return make_json_safe(
            {
                "supported": False,
                "reason": (
                    f"t-SNE needs at least {MIN_ROWS_FOR_TSNE} rows for meaningful exploration, "
                    f"but dataset has {len(df)}."
                ),
            }
        )

    cap = max(MIN_ROWS_FOR_TSNE, min(int(max_rows), 5000))
    prep = prepare_feature_matrix(
        df,
        sel_num,
        categorical_cols=[],
        max_rows=cap,
        random_state=random_state,
    )
    if prep.matrix.shape[1] < 2:
        return make_json_safe(
            {
                "supported": False,
                "reason": (
                    "t-SNE requires at least 2 non-constant numeric features. "
                    f"Usable: {prep.used_numeric_cols}. Dropped: {prep.dropped_cols}"
                ),
            }
        )

    X = prep.matrix
    n_samples = X.shape[0]
    if n_samples < MIN_ROWS_FOR_TSNE:
        return make_json_safe(
            {
                "supported": False,
                "reason": f"Only {n_samples} usable rows remained after preprocessing.",
            }
        )

    notes: list[str] = []
    if prep.sampled:
        notes.append(
            f"Subsampled {n_samples:,} of {prep.total_rows_before_sampling:,} rows reproducibly "
            f"(seed={random_state}) because t-SNE scales quadratically with sample size."
        )

    # Bound perplexity safely: must be < n_samples
    max_safe_perp = max(2.0, min(50.0, float((n_samples - 1) // 3)))
    eff_perp = float(perplexity)
    if eff_perp >= n_samples or eff_perp > max_safe_perp:
        eff_perp = max(2.0, min(max_safe_perp, float(n_samples - 1) * 0.5))
        notes.append(
            f"Adjusted perplexity from {perplexity} to {round(eff_perp, 1)} for {n_samples} rows."
        )

    # Pre-reduce with PCA if dimensionality is high
    if X.shape[1] > 50:
        pca_pre = PCA(n_components=min(30, n_samples - 1), random_state=random_state)
        X_in = pca_pre.fit_transform(X)
        notes.append("Applied PCA pre-reduction to 30 components before t-SNE.")
    else:
        X_in = X

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tsne = TSNE(
            n_components=2,
            perplexity=eff_perp,
            init="pca",
            learning_rate="auto",
            random_state=random_state,
            max_iter=750,
        )
        embedding = tsne.fit_transform(X_in)

    orig = prep.original_subset.reset_index(drop=True)
    chosen_color = color_col if (color_col and color_col in orig.columns) else (
        mapping.location_col if mapping.location_col in orig.columns else mapping.species_col
    )

    points: list[dict[str, Any]] = []
    for i in range(n_samples):
        pt: dict[str, Any] = {
            "row_index": prep.row_indices[i],
            "tsne_1": round(float(embedding[i, 0]), 5),
            "tsne_2": round(float(embedding[i, 1]), 5),
        }
        if chosen_color and chosen_color in orig.columns:
            pt["color_label"] = None if pd.isna(orig.loc[i, chosen_color]) else str(orig.loc[i, chosen_color])
        for col in (mapping.species_col, mapping.location_col, mapping.date_col):
            if col and col in orig.columns:
                pt[col] = orig.loc[i, col]
        points.append(pt)

    return make_json_safe(
        {
            "supported": True,
            "n_rows": n_samples,
            "perplexity_used": round(eff_perp, 2),
            "color_col": chosen_color,
            "points": points,
            "used_numeric_cols": prep.used_numeric_cols,
            "dropped_cols": prep.dropped_cols,
            "imputed_counts": prep.imputed_counts,
            "scaling_method": prep.scaling_method,
            "random_state": random_state,
            "notes": notes,
            "interpretation_note": (
                "t-SNE is strictly an exploratory 2D visualization that emphasizes local neighborhoods. "
                "Distances between separated islands and cluster sizes are NOT reliable measures. "
                "Do NOT use t-SNE as a prediction model or as proof that groups are biologically distinct."
            ),
        }
    )


# ---------------------------------------------------------------------------
# 4. Apriori association analysis
# ---------------------------------------------------------------------------


def run_apriori(
    df: pd.DataFrame,
    mapping: ColumnMapping,
    *,
    transaction_mode: str = "location_month",
    min_support: float = 0.1,
    min_confidence: float = 0.5,
    min_lift: float = 1.0,
    max_items: int = MAX_APRIORI_ITEMS,
) -> dict[str, Any]:
    """Run Apriori association analysis on meaningful species co-occurrence transactions."""
    try:
        from mlxtend.frequent_patterns import apriori, association_rules
        from mlxtend.preprocessing import TransactionEncoder
    except ImportError:
        return {
            "supported": False,
            "reason": "The optional library 'mlxtend' is not installed. Run: pip install mlxtend",
        }

    if not mapping.species_col or mapping.species_col not in df.columns:
        return {
            "supported": False,
            "reason": "Apriori requires a mapped species/taxon column to define items.",
        }

    has_loc = bool(mapping.location_col and mapping.location_col in df.columns)
    has_date = bool(mapping.date_col and mapping.date_col in df.columns)
    if not (has_loc or has_date):
        return {
            "supported": False,
            "reason": (
                "Apriori requires a location column and/or a date column to group "
                "observations into meaningful co-occurrence transactions."
            ),
        }

    work = df.copy()
    group_cols: list[str] = []
    mode_desc_parts: list[str] = []
    notes: list[str] = []

    if transaction_mode == "location" and has_loc:
        group_cols.append(mapping.location_col)  # type: ignore[arg-type]
        mode_desc_parts.append(f"same '{mapping.location_col}'")
    elif transaction_mode in {"location_month", "location_quarter", "location_year", "location_date"}:
        if has_loc:
            group_cols.append(mapping.location_col)  # type: ignore[arg-type]
            mode_desc_parts.append(f"same '{mapping.location_col}'")
        if has_date:
            parsed = parse_dates_series(work, mapping.date_col)
            yr_only = is_year_only_column(work, mapping.date_col)
            if transaction_mode == "location_date" and not yr_only:
                work["_tx_period"] = parsed.dt.strftime("%Y-%m-%d")
                mode_desc_parts.append("same exact date")
            elif transaction_mode == "location_month" and not yr_only:
                work["_tx_period"] = parsed.dt.to_period("M").astype(str)
                mode_desc_parts.append("same calendar month (YYYY-MM)")
            elif transaction_mode == "location_quarter" and not yr_only:
                work["_tx_period"] = parsed.dt.to_period("Q").astype(str)
                mode_desc_parts.append("same quarter (YYYY-Q)")
            else:
                work["_tx_period"] = parsed.dt.to_period("Y").astype(str)
                mode_desc_parts.append("same year (YYYY)")
                if yr_only and transaction_mode != "location_year":
                    notes.append(
                        f"Date column '{mapping.date_col}' contains years only; fell back to yearly transactions."
                    )
            work.loc[parsed.isna(), "_tx_period"] = np.nan
            group_cols.append("_tx_period")
    else:
        # Safe fallback if requested mode references missing location
        if has_loc:
            group_cols.append(mapping.location_col)  # type: ignore[arg-type]
            mode_desc_parts.append(f"same '{mapping.location_col}'")
        if has_date:
            parsed = parse_dates_series(work, mapping.date_col)
            work["_tx_period"] = parsed.dt.to_period("M" if not is_year_only_column(work, mapping.date_col) else "Y").astype(str)
            work.loc[parsed.isna(), "_tx_period"] = np.nan
            group_cols.append("_tx_period")
            mode_desc_parts.append("same time period")

    if not group_cols:
        return {
            "supported": False,
            "reason": "Could not construct valid transaction grouping keys from mapped columns.",
        }

    work = work.dropna(subset=[mapping.species_col, *group_cols])
    if work.empty:
        return {
            "supported": False,
            "reason": "No complete rows remain after dropping missing species or transaction keys.",
        }

    # Cap vocabulary size for very diverse datasets (e.g. GBIF with 18k species)
    species_series = work[mapping.species_col].astype(str)
    unique_species_total = int(species_series.nunique())
    item_cap = max(5, min(int(max_items), 200))
    if unique_species_total > item_cap:
        top_items = species_series.value_counts().head(item_cap).index.tolist()
        work = work[species_series.isin(top_items)].copy()
        notes.append(
            f"Retained the top {item_cap} most frequent species out of {unique_species_total:,} "
            "to keep Apriori itemset search tractable."
        )

    tx_series = work.groupby(group_cols)[mapping.species_col].apply(
        lambda s: sorted(set(s.astype(str).tolist()))
    )
    transactions = tx_series.tolist()
    n_tx = len(transactions)
    multi_tx = sum(1 for t in transactions if len(t) >= 2)
    distinct_items = len({item for t in transactions for item in t})

    tx_definition = (
        f"Each transaction represents the set of distinct values in '{mapping.species_col}' "
        f"observed within the {' and '.join(mode_desc_parts)}."
    )

    if n_tx < MIN_TRANSACTIONS_FOR_APRIORI:
        return {
            "supported": False,
            "reason": f"Only {n_tx} transaction(s) formed; need at least {MIN_TRANSACTIONS_FOR_APRIORI}.",
            "transaction_definition": tx_definition,
        }
    if distinct_items < 2 or multi_tx == 0:
        return {
            "supported": False,
            "reason": "Transactions do not contain multi-species co-occurrences; Apriori cannot find rules.",
            "transaction_definition": tx_definition,
        }

    te = TransactionEncoder()
    encoded = te.fit(transactions).transform(transactions)
    basket_df = pd.DataFrame(encoded, columns=te.columns_)

    eff_support = max(0.01, min(float(min_support), 0.99))
    freq_itemsets = apriori(basket_df, min_support=eff_support, use_colnames=True, max_len=4)

    if freq_itemsets.empty:
        return make_json_safe(
            {
                "supported": True,
                "transaction_definition": tx_definition,
                "transaction_count": n_tx,
                "multi_item_transaction_count": multi_tx,
                "distinct_items_used": distinct_items,
                "min_support": eff_support,
                "min_confidence": min_confidence,
                "min_lift": min_lift,
                "frequent_itemsets": [],
                "rules": [],
                "notes": notes
                + [
                    f"No itemsets met min_support={eff_support}. Try lowering minimum support."
                ],
                "interpretation_note": (
                    "Co-occurrence rules reflect records appearing in the same transaction window. "
                    "They can be driven by shared sampling effort, season, or habitat rather than "
                    "direct biological interaction."
                ),
            }
        )

    freq_itemsets["length"] = freq_itemsets["itemsets"].apply(len)
    freq_itemsets = freq_itemsets.sort_values(["support", "length"], ascending=[False, False])

    itemsets_out = [
        {
            "items": sorted(list(row["itemsets"])),
            "itemset_label": ", ".join(sorted(list(row["itemsets"]))),
            "length": int(row["length"]),
            "support": round(float(row["support"]), 4),
            "transaction_hits": int(round(float(row["support"]) * n_tx)),
        }
        for _, row in freq_itemsets.head(150).iterrows()
    ]

    rules_out: list[dict[str, Any]] = []
    if (freq_itemsets["length"] >= 2).any():
        try:
            rules_df = association_rules(
                freq_itemsets, metric="confidence", min_threshold=max(0.01, min(float(min_confidence), 1.0))
            )
            if not rules_df.empty:
                rules_df = rules_df[rules_df["lift"] >= float(min_lift)]
                rules_df = rules_df.sort_values(["lift", "confidence", "support"], ascending=False)
                for _, row in rules_df.head(150).iterrows():
                    ant = sorted(list(row["antecedents"]))
                    cons = sorted(list(row["consequents"]))
                    rules_out.append(
                        {
                            "antecedents": ant,
                            "consequents": cons,
                            "rule_label": f"{', '.join(ant)}  →  {', '.join(cons)}",
                            "support": round(float(row["support"]), 4),
                            "confidence": round(float(row["confidence"]), 4),
                            "lift": round(float(row["lift"]), 4),
                            "leverage": round(float(row.get("leverage", 0.0)), 4),
                            "conviction": (
                                None
                                if np.isinf(row.get("conviction", np.nan)) or pd.isna(row.get("conviction", np.nan))
                                else round(float(row["conviction"]), 4)
                            ),
                        }
                    )
        except Exception as exc:
            notes.append(f"Rule generation encountered an issue: {exc}")
    else:
        notes.append(
            "Only single-item frequent sets met min_support; lower min_support to inspect multi-species rules."
        )

    return make_json_safe(
        {
            "supported": True,
            "transaction_definition": tx_definition,
            "transaction_count": n_tx,
            "multi_item_transaction_count": multi_tx,
            "distinct_items_used": distinct_items,
            "min_support": eff_support,
            "min_confidence": float(min_confidence),
            "min_lift": float(min_lift),
            "frequent_itemsets": itemsets_out,
            "rules": rules_out,
            "notes": notes,
            "interpretation_note": (
                "Association rules show which species tend to appear in the same site/period records. "
                "High lift reflects co-occurrence above chance within recorded transactions, NOT proof "
                "of ecological symbiosis, competition, or decline—shared survey effort and season also "
                "produce co-occurrence."
            ),
        }
    )


# ---------------------------------------------------------------------------
# 5. Anomaly detection (Isolation Forest)
# ---------------------------------------------------------------------------


def run_isolation_forest(
    df: pd.DataFrame,
    mapping: ColumnMapping,
    *,
    numeric_cols: list[str] | None = None,
    contamination: float = 0.05,
    max_rows: int | None = 15000,
    random_state: int = DEFAULT_RANDOM_SEED,
) -> dict[str, Any]:
    """Flag unusual numeric observations for manual ecological review via Isolation Forest."""
    sel_num = numeric_cols if numeric_cols is not None else list(mapping.numeric_feature_cols)
    if len(df) < MIN_ROWS_FOR_ANOMALIES:
        return make_json_safe(
            {
                "supported": False,
                "reason": (
                    f"Anomaly detection needs at least {MIN_ROWS_FOR_ANOMALIES} rows, "
                    f"but dataset has {len(df)}."
                ),
            }
        )

    prep = prepare_feature_matrix(
        df,
        sel_num,
        categorical_cols=[],
        max_rows=max_rows,
        random_state=random_state,
    )
    if prep.matrix.shape[1] < 1:
        return make_json_safe(
            {
                "supported": False,
                "reason": f"No usable non-constant numeric features remained. Dropped: {prep.dropped_cols}",
            }
        )

    eff_contam = max(0.01, min(float(contamination), 0.25))
    iso = IsolationForest(
        contamination=eff_contam,
        random_state=random_state,
        n_estimators=200,
    )
    preds = iso.fit_predict(prep.matrix)  # -1 = unusual, 1 = typical
    scores = iso.decision_function(prep.matrix)  # lower = more unusual

    is_unusual = preds == -1
    n_samples = len(preds)
    n_flagged = int(is_unusual.sum())

    notes: list[str] = []
    if n_samples < 50:
        notes.append("Small dataset (<50 rows): anomaly flags are sensitive and should be interpreted cautiously.")
    if prep.sampled:
        notes.append(
            f"Evaluated a reproducible sample of {n_samples:,} of {prep.total_rows_before_sampling:,} rows."
        )

    # Identify top deviating features per flagged row using standardized values
    abs_z = np.abs(prep.matrix)
    orig = prep.original_subset.reset_index(drop=True)

    meta_cols: list[str] = []
    for col in (mapping.species_col, mapping.location_col, mapping.date_col, mapping.count_col):
        if col and col in orig.columns and col not in meta_cols:
            meta_cols.append(col)

    flagged_rows: list[dict[str, Any]] = []
    flagged_indices = np.where(is_unusual)[0]
    # Sort most unusual (lowest decision_function score) first
    flagged_indices = flagged_indices[np.argsort(scores[flagged_indices])]

    for i in flagged_indices[:250]:
        idx = int(i)
        top_feat_order = np.argsort(abs_z[idx])[::-1][:3]
        top_devs = [
            f"{prep.used_numeric_cols[f_i]} (z={round(float(prep.matrix[idx, f_i]), 2)})"
            for f_i in top_feat_order
        ]
        rec: dict[str, Any] = {
            "row_index": prep.row_indices[idx],
            "review_label": "Unusual observation for review",
            "anomaly_score": round(float(scores[idx]), 4),
            "top_deviating_features": "; ".join(top_devs),
        }
        for col in meta_cols:
            rec[col] = orig.loc[idx, col]
        for col in prep.used_numeric_cols[:8]:
            rec[col] = orig.loc[idx, col]
        flagged_rows.append(rec)

    # Site-level concentration of flagged rows (factual summary only)
    flagged_by_location: list[dict[str, Any]] = []
    if mapping.location_col and mapping.location_col in orig.columns:
        temp_loc = pd.DataFrame(
            {
                "location": orig[mapping.location_col].astype(str),
                "flagged": is_unusual.astype(int),
            }
        )
        grp = temp_loc.groupby("location").agg(total_rows=("flagged", "size"), flagged_rows=("flagged", "sum"))
        grp["flagged_pct"] = (grp["flagged_rows"] / grp["total_rows"] * 100).round(2)
        grp = grp.sort_values(["flagged_rows", "flagged_pct"], ascending=False).head(15)
        flagged_by_location = [
            {
                "location": str(loc),
                "total_rows": int(r["total_rows"]),
                "flagged_rows": int(r["flagged_rows"]),
                "flagged_pct": float(r["flagged_pct"]),
            }
            for loc, r in grp.iterrows()
        ]

    # 2D scatter coordinates for visualization
    if prep.matrix.shape[1] >= 2:
        pca_viz = PCA(n_components=2, random_state=random_state)
        coords = pca_viz.fit_transform(prep.matrix)
    else:
        coords = np.column_stack([prep.matrix[:, 0], np.zeros(n_samples)])

    plot_limit = 2500
    plot_idx = (
        np.sort(
            np.concatenate(
                [
                    flagged_indices,
                    np.random.default_rng(random_state).choice(
                        np.where(~is_unusual)[0],
                        size=max(0, plot_limit - len(flagged_indices)),
                        replace=False,
                    ),
                ]
            )
        )
        if n_samples > plot_limit and len(flagged_indices) < plot_limit
        else (
            flagged_indices[:plot_limit]
            if n_samples > plot_limit
            else np.arange(n_samples)
        )
    )
    plot_points = []
    for idx_val in plot_idx:
        i = int(idx_val)
        pt: dict[str, Any] = {
            "row_index": prep.row_indices[i],
            "x": round(float(coords[i, 0]), 5),
            "y": round(float(coords[i, 1]), 5),
            "anomaly_score": round(float(scores[i]), 4),
            "review_label": "Unusual observation for review" if is_unusual[i] else "Typical observation",
        }
        if mapping.location_col and mapping.location_col in orig.columns:
            pt[mapping.location_col] = orig.loc[i, mapping.location_col]
        if mapping.species_col and mapping.species_col in orig.columns:
            pt[mapping.species_col] = orig.loc[i, mapping.species_col]
        plot_points.append(pt)

    # Histogram of scores
    hist_counts, hist_edges = np.histogram(scores, bins=25)
    score_histogram = [
        {
            "bin_start": round(float(hist_edges[i]), 4),
            "bin_end": round(float(hist_edges[i + 1]), 4),
            "bin_center": round(float((hist_edges[i] + hist_edges[i + 1]) / 2), 4),
            "count": int(hist_counts[i]),
        }
        for i in range(len(hist_counts))
    ]

    return make_json_safe(
        {
            "supported": True,
            "n_rows_evaluated": n_samples,
            "n_flagged": n_flagged,
            "flagged_pct": round((n_flagged / n_samples) * 100, 2),
            "contamination_setting": eff_contam,
            "flagged_rows": flagged_rows,
            "flagged_rows_truncated": n_flagged > 250,
            "flagged_by_location": flagged_by_location,
            "score_histogram": score_histogram,
            "plot_points": plot_points,
            "used_numeric_cols": prep.used_numeric_cols,
            "dropped_cols": prep.dropped_cols,
            "imputed_counts": prep.imputed_counts,
            "scaling_method": prep.scaling_method,
            "random_state": random_state,
            "notes": notes,
            "interpretation_note": (
                "Rows flagged by Isolation Forest are strictly labeled 'Unusual observation for review'. "
                "Statistical outliers can arise from sensor/entry errors, extreme weather, rare legitimate "
                "sightings, or unusual survey effort—NOT confirmed ecological threats or population declines."
            ),
        }
    )


# ---------------------------------------------------------------------------
# 6. Possible decline screening (exploratory temporal analysis)
# ---------------------------------------------------------------------------


def run_decline_screening(
    df: pd.DataFrame,
    mapping: ColumnMapping,
    *,
    freq: str = "M",
    min_periods: int = MIN_PERIODS_FOR_DECLINE_SCREENING,
    species_filter: str | None = None,
    location_filter: str | None = None,
    decline_threshold_pct: float = 20.0,
) -> dict[str, Any]:
    """Screen repeated observations over time for possible decline signals with data-quality checks."""
    if not mapping.species_col or mapping.species_col not in df.columns:
        return {
            "supported": False,
            "reason": "Decline screening unavailable: no species/taxon column is mapped.",
        }
    if not mapping.date_col or mapping.date_col not in df.columns:
        return {
            "supported": False,
            "reason": "Decline screening unavailable: no observation date/year column is mapped.",
        }

    parsed_dates = parse_dates_series(df, mapping.date_col)
    missing_dates = int(parsed_dates.isna().sum())
    yr_only = is_year_only_column(df, mapping.date_col)
    eff_freq = "Y" if yr_only else (freq if freq in {"M", "Q", "Y"} else "M")

    work = df.copy()
    work["_parsed_date"] = parsed_dates
    work = work.dropna(subset=["_parsed_date", mapping.species_col])

    if work.empty:
        return {
            "supported": False,
            "reason": "Decline screening unavailable: no valid rows remain with both species and parseable date.",
        }

    work["_period_obj"] = work["_parsed_date"].dt.to_period(eff_freq)
    distinct_periods_all = sorted(work["_period_obj"].unique())
    if len(distinct_periods_all) < 2:
        return {
            "supported": False,
            "reason": (
                "Decline screening unavailable: the dataset covers only a single time period "
                "(snapshot). Do not infer population decline from a single snapshot."
            ),
        }

    # Apply optional user filters
    if species_filter and species_filter != "All":
        work = work[work[mapping.species_col].astype(str) == species_filter]
    if location_filter and location_filter != "All" and mapping.location_col in work.columns:
        work = work[work[mapping.location_col].astype(str) == location_filter]

    if work.empty:
        return {
            "supported": False,
            "reason": "No records match the selected species/location filters.",
        }

    # Metric & explicit unit label
    has_count = bool(mapping.count_col and mapping.count_col in work.columns)
    if has_count:
        work["_metric"] = pd.to_numeric(work[mapping.count_col], errors="coerce")
        missing_counts = int(work["_metric"].isna().sum())
        work["_metric"] = work["_metric"].fillna(0.0)
        metric_unit = f"sum of '{mapping.count_col}'"
    else:
        missing_counts = 0
        work["_metric"] = 1.0
        metric_unit = "number of observation records (sightings proxy, NOT individual abundance)"

    has_effort = bool(mapping.effort_col and mapping.effort_col in work.columns)
    if has_effort:
        work["_effort"] = pd.to_numeric(work[mapping.effort_col], errors="coerce")
        positive_effort = work["_effort"].notna() & (work["_effort"] > 0)
        has_valid_effort = bool(positive_effort.any())
    else:
        has_valid_effort = False

    # Data-quality checks across filtered dataset
    exact_dupes = int(df.duplicated().sum())
    dup_key_cols = [c for c in (mapping.species_col, mapping.date_col, mapping.location_col) if c and c in df.columns]
    key_dupes = int(df.duplicated(subset=dup_key_cols).sum()) if len(dup_key_cols) >= 2 else None

    # Expected vs observed periods (gap detection)
    min_p = work["_period_obj"].min()
    max_p = work["_period_obj"].max()
    expected_range = pd.period_range(min_p, max_p, freq=eff_freq)
    observed_periods_set = set(work["_period_obj"].unique())
    missing_period_labels = [str(p) for p in expected_range if p not in observed_periods_set]

    # Overall time series
    agg_overall = work.groupby("_period_obj").agg(
        total_value=("_metric", "sum"),
        record_count=("_metric", "size"),
        unique_species=(mapping.species_col, "nunique"),
    )
    if has_valid_effort:
        agg_overall["total_effort"] = work.groupby("_period_obj")["_effort"].sum()
        agg_overall["rate_per_effort"] = np.where(
            agg_overall["total_effort"] > 0,
            agg_overall["total_value"] / agg_overall["total_effort"],
            np.nan,
        )
    agg_overall = agg_overall.sort_index()
    overall_series = [
        {
            "period": str(p),
            "total_value": round(float(r["total_value"]), 3),
            "record_count": int(r["record_count"]),
            "unique_species": int(r["unique_species"]),
            "total_effort": round(float(r["total_effort"]), 3) if has_valid_effort and pd.notna(r.get("total_effort")) else None,
            "rate_per_effort": round(float(r["rate_per_effort"]), 4) if has_valid_effort and pd.notna(r.get("rate_per_effort")) else None,
        }
        for p, r in agg_overall.iterrows()
    ]

    # Survey effort uniformity check
    if has_valid_effort:
        eff_series = agg_overall["total_effort"].dropna()
        eff_cv = float(eff_series.std(ddof=0) / eff_series.mean()) if len(eff_series) >= 2 and eff_series.mean() > 0 else 0.0
        effort_summary = {
            "effort_column": mapping.effort_col,
            "cv": round(eff_cv, 3),
            "uneven_effort_flag": bool(eff_cv >= 0.35),
            "note": (
                "Survey effort varies substantially across periods (CV ≥ 0.35); prefer inspecting "
                "effort-normalized rates alongside raw observations."
                if eff_cv >= 0.35
                else "Survey effort appears relatively consistent across observed periods."
            ),
        }
    else:
        rec_series = agg_overall["record_count"]
        rec_cv = float(rec_series.std(ddof=0) / rec_series.mean()) if len(rec_series) >= 2 and rec_series.mean() > 0 else 0.0
        effort_summary = {
            "effort_column": None,
            "cv": round(rec_cv, 3),
            "uneven_effort_flag": bool(rec_cv >= 0.35),
            "note": (
                "No survey effort column is mapped. Variation in record counts per period "
                f"(CV={round(rec_cv, 2)}) may reflect uneven sampling effort rather than true abundance change."
            ),
        }

    # Seasonality breakdown (only when dates have sub-annual resolution)
    seasonality: list[dict[str, Any]] = []
    if not yr_only:
        work["_month"] = work["_parsed_date"].dt.month
        month_names = {
            1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
            7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
        }
        seas_grp = work.groupby("_month").agg(
            total_value=("_metric", "sum"),
            record_count=("_metric", "size"),
        )
        seasonality = [
            {
                "month_num": int(m),
                "month": month_names[int(m)],
                "total_value": round(float(r["total_value"]), 3),
                "record_count": int(r["record_count"]),
            }
            for m, r in seas_grp.sort_index().iterrows()
        ]

    # Per species (and optionally species x location) screening
    group_dims = [mapping.species_col]
    has_loc = bool(mapping.location_col and mapping.location_col in work.columns)
    if has_loc:
        group_dims.append(mapping.location_col)  # type: ignore[arg-type]

    # Build integer period index so slope/correlation respects calendar gaps
    period_to_ord = {p: i for i, p in enumerate(expected_range)}

    def _screen_grouped(frame: pd.DataFrame, dims: list[str]) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for keys, grp in frame.groupby(dims):
            if not isinstance(keys, tuple):
                keys = (keys,)
            p_agg = grp.groupby("_period_obj").agg(
                val=("_metric", "sum"),
                rec=("_metric", "size"),
            )
            if has_valid_effort:
                eff_agg = grp.groupby("_period_obj")["_effort"].sum()
                p_agg["eff"] = eff_agg
                p_agg["rate"] = np.where(p_agg["eff"] > 0, p_agg["val"] / p_agg["eff"], np.nan)
                use_col = "rate" if p_agg["rate"].notna().sum() >= min_periods else "val"
            else:
                use_col = "val"

            p_agg = p_agg.sort_index().dropna(subset=[use_col])
            n_p = len(p_agg)
            y = p_agg[use_col].to_numpy(dtype=float)
            x = np.array([period_to_ord[p] for p in p_agg.index], dtype=float)

            entry: dict[str, Any] = {
                "species": str(keys[0]),
                "location": str(keys[1]) if len(keys) > 1 else "All locations",
                "periods_observed": int(n_p),
                "total_records": int(len(grp)),
                "metric_used": "effort-normalized rate" if use_col == "rate" else metric_unit,
                "first_period": str(p_agg.index[0]) if n_p > 0 else None,
                "last_period": str(p_agg.index[-1]) if n_p > 0 else None,
            }
            if n_p < min_periods or np.all(y == y[0]):
                entry.update(
                    {
                        "early_mean": round(float(np.mean(y[: max(1, n_p // 2)])), 3) if n_p else None,
                        "late_mean": round(float(np.mean(y[max(0, n_p // 2) :])), 3) if n_p else None,
                        "pct_change_early_to_late": None,
                        "spearman_rho": None,
                        "spearman_p_value": None,
                        "signal_status": (
                            "Insufficient repeated periods"
                            if n_p < min_periods
                            else "Flat / no variation in observed values"
                        ),
                    }
                )
            else:
                mid = n_p // 2
                early_m = float(np.mean(y[:mid]))
                late_m = float(np.mean(y[mid:]))
                pct_chg = ((late_m - early_m) / early_m * 100.0) if early_m > 0 else None
                rho, pval = stats.spearmanr(x, y)
                rho_val = None if np.isnan(rho) else float(rho)
                pval_val = None if np.isnan(pval) else float(pval)

                if (
                    pct_chg is not None
                    and pct_chg <= -abs(float(decline_threshold_pct))
                    and rho_val is not None
                    and rho_val <= -0.3
                ):
                    status = "Possible decline signal — priority for review"
                elif (
                    (pct_chg is not None and pct_chg <= -abs(float(decline_threshold_pct)))
                    or (rho_val is not None and rho_val <= -0.45)
                ):
                    status = "Mixed / uncertain downward signal"
                else:
                    status = "No clear downward signal in observed data"

                entry.update(
                    {
                        "early_mean": round(early_m, 3),
                        "late_mean": round(late_m, 3),
                        "pct_change_early_to_late": round(pct_chg, 2) if pct_chg is not None else None,
                        "spearman_rho": round(rho_val, 3) if rho_val is not None else None,
                        "spearman_p_value": round(pval_val, 4) if pval_val is not None else None,
                        "signal_status": status,
                    }
                )
            results.append(entry)

        # Rank priority review items first
        priority_order = {
            "Possible decline signal — priority for review": 0,
            "Mixed / uncertain downward signal": 1,
            "No clear downward signal in observed data": 2,
            "Flat / no variation in observed values": 3,
            "Insufficient repeated periods": 4,
        }
        results.sort(
            key=lambda r: (
                priority_order.get(r["signal_status"], 9),
                r["pct_change_early_to_late"] if r["pct_change_early_to_late"] is not None else 9999.0,
            )
        )
        return results

    species_signals = _screen_grouped(work, [mapping.species_col])
    species_location_signals = (
        _screen_grouped(work, group_dims)[:200] if has_loc else []
    )

    # Per-species time series for interactive charting (top 20 species by records)
    top_sp = work[mapping.species_col].astype(str).value_counts().head(20).index.tolist()
    sp_ts_df = (
        work[work[mapping.species_col].astype(str).isin(top_sp)]
        .groupby(["_period_obj", mapping.species_col])
        .agg(total_value=("_metric", "sum"), record_count=("_metric", "size"))
        .reset_index()
    )
    if has_valid_effort:
        sp_eff = (
            work[work[mapping.species_col].astype(str).isin(top_sp)]
            .groupby(["_period_obj", mapping.species_col])["_effort"]
            .sum()
            .reset_index()
        )
        sp_ts_df = sp_ts_df.merge(sp_eff, on=["_period_obj", mapping.species_col], how="left")
        sp_ts_df["rate_per_effort"] = np.where(
            sp_ts_df["_effort"] > 0, sp_ts_df["total_value"] / sp_ts_df["_effort"], np.nan
        )
    species_time_series = [
        {
            "period": str(r["_period_obj"]),
            "species": str(r[mapping.species_col]),
            "total_value": round(float(r["total_value"]), 3),
            "record_count": int(r["record_count"]),
            "rate_per_effort": (
                round(float(r["rate_per_effort"]), 4)
                if has_valid_effort and pd.notna(r.get("rate_per_effort"))
                else None
            ),
        }
        for _, r in sp_ts_df.sort_values("_period_obj").iterrows()
    ]

    all_species_options = sorted(df[mapping.species_col].dropna().astype(str).unique().tolist())[:500]
    all_location_options = (
        sorted(df[mapping.location_col].dropna().astype(str).unique().tolist())[:500]
        if mapping.location_col and mapping.location_col in df.columns
        else []
    )

    warnings_list: list[str] = []
    if yr_only and freq in {"M", "Q"}:
        warnings_list.append(
            f"Date column '{mapping.date_col}' contains years only; automatically aggregated yearly ('Y')."
        )
    if missing_dates > 0:
        warnings_list.append(f"{missing_dates} row(s) had missing or unparseable dates and were excluded.")
    if missing_counts > 0:
        warnings_list.append(f"{missing_counts} row(s) had missing values in '{mapping.count_col}' (filled with 0 for sums).")
    if missing_period_labels:
        warnings_list.append(
            f"{len(missing_period_labels)} calendar gap period(s) had zero records inside the span {min_p} to {max_p}."
        )
    if not has_valid_effort:
        warnings_list.append(
            "No usable survey effort column is available. Raw trend shifts may reflect sampling effort, detectability, or coverage."
        )

    return make_json_safe(
        {
            "supported": True,
            "observation_span": {"start": str(min_p), "end": str(max_p)},
            "granularity": eff_freq,
            "granularity_label": {"M": "Monthly", "Q": "Quarterly", "Y": "Yearly"}[eff_freq],
            "metric_unit": metric_unit,
            "has_count_column": has_count,
            "has_effort_normalization": has_valid_effort,
            "distinct_periods_observed": len(observed_periods_set),
            "expected_periods_in_span": len(expected_range),
            "data_quality": {
                "missing_or_invalid_dates": missing_dates,
                "missing_counts_filled_zero": missing_counts,
                "missing_period_gaps_count": len(missing_period_labels),
                "missing_period_gaps_sample": missing_period_labels[:24],
                "exact_duplicate_rows_in_dataset": exact_dupes,
                "species_date_location_duplicates": key_dupes,
                "effort_summary": effort_summary,
            },
            "overall_series": overall_series,
            "species_time_series": species_time_series,
            "seasonality": seasonality,
            "species_signals": species_signals,
            "species_location_signals": species_location_signals,
            "filter_options": {
                "species": all_species_options,
                "locations": all_location_options,
            },
            "warnings": warnings_list,
            "interpretation_note": (
                "Changes in reported observations over time can reflect survey effort, observer "
                "detectability, seasonal timing, site access, or reporting coverage—NOT only real "
                "population change. Labels such as 'Possible decline signal — priority for review' "
                "identify candidates for follow-up ecological verification, NOT confirmed declines."
            ),
        }
    )


# ---------------------------------------------------------------------------
# 7. Conservation-support synthesis (strictly separating data vs suggestions)
# ---------------------------------------------------------------------------


def build_conservation_brief(
    df: pd.DataFrame,
    meta: dict[str, Any],
    mapping: ColumnMapping,
    cached_results: dict[str, Any],
) -> dict[str, Any]:
    """Generate cautious, data-linked observed summaries and specialist follow-up prompts."""
    observed_summaries: list[str] = []
    sites_to_monitor: list[dict[str, Any]] = []
    unusual_groups: list[str] = []
    environmental_cooccurrences: list[str] = []
    specialist_questions: list[str] = []

    is_demo = bool(meta.get("is_synthetic_demo"))
    if is_demo:
        observed_summaries.append(
            "Dataset origin flag: SYNTHETIC DEMO DATA ONLY (load.csv). Summaries below illustrate "
            "application output structure and do NOT represent real biodiversity observations."
        )

    observed_summaries.append(
        f"Loaded {len(df):,} record(s) across {len(df.columns)} column(s)."
    )
    if mapping.species_col and mapping.species_col in df.columns:
        observed_summaries.append(
            f"{df[mapping.species_col].nunique(dropna=True):,} distinct value(s) in mapped species column '{mapping.species_col}'."
        )
    if mapping.location_col and mapping.location_col in df.columns:
        observed_summaries.append(
            f"{df[mapping.location_col].nunique(dropna=True):,} distinct value(s) in mapped location column '{mapping.location_col}'."
        )

    # Detect taxonomic / habitat domain words strictly from actual dataset content
    domain_flags = _detect_present_domains(df, mapping)

    # Incorporate cached Isolation Forest findings
    anom = cached_results.get("anomalies")
    if anom and anom.get("supported"):
        observed_summaries.append(
            f"Anomaly screening (Isolation Forest) flagged {anom['n_flagged']} of "
            f"{anom['n_rows_evaluated']} evaluated rows ({anom['flagged_pct']}%) as unusual observations for review."
        )
        for loc_row in (anom.get("flagged_by_location") or [])[:3]:
            if loc_row["flagged_rows"] > 0:
                sites_to_monitor.append(
                    {
                        "site": loc_row["location"],
                        "reason": (
                            f"{loc_row['flagged_rows']} of {loc_row['total_rows']} evaluated record(s) "
                            f"({loc_row['flagged_pct']}%) flagged as unusual for review."
                        ),
                        "source_analysis": "Isolation Forest",
                    }
                )
        if anom.get("flagged_rows"):
            unusual_groups.append(
                f"Top flagged anomaly records most frequently deviated in: "
                f"{', '.join(sorted({r['top_deviating_features'].split(' (')[0] for r in anom['flagged_rows'][:15] if r.get('top_deviating_features')}))}."
            )
            specialist_questions.append(
                "Were the rows flagged as unusual caused by data-entry/sensor anomalies, rare legitimate sightings, extreme weather, or localized habitat change?"
            )

    # Incorporate cached decline screening signals
    trends = cached_results.get("trends")
    if trends and trends.get("supported"):
        flagged_sp = [
            s
            for s in (trends.get("species_signals") or [])
            if "Possible decline signal" in s.get("signal_status", "")
        ]
        observed_summaries.append(
            f"Temporal screening ({trends['granularity_label']}, unit: {trends['metric_unit']}) "
            f"identified {len(flagged_sp)} species series with a possible decline signal requiring review."
        )
        for s in flagged_sp[:5]:
            unusual_groups.append(
                f"Species '{s['species']}': {s['signal_status']} "
                f"(early→late mean change: {s['pct_change_early_to_late']}%, Spearman rho={s['spearman_rho']}, "
                f"{s['periods_observed']} observed periods)."
            )
        for sl in (trends.get("species_location_signals") or [])[:5]:
            if "Possible decline signal" in sl.get("signal_status", ""):
                sites_to_monitor.append(
                    {
                        "site": sl["location"],
                        "reason": (
                            f"Species '{sl['species']}' showed a possible decline signal "
                            f"({sl['pct_change_early_to_late']}% early→late change across {sl['periods_observed']} periods)."
                        ),
                        "source_analysis": "Possible decline screening",
                    }
                )
        if not trends.get("has_effort_normalization"):
            specialist_questions.append(
                "Could the observed temporal shifts be explained by uneven survey effort, weather during visits, or changes in observer coverage rather than population change?"
            )
        if trends.get("data_quality", {}).get("missing_period_gaps_count", 0) > 0:
            specialist_questions.append(
                f"Why were {trends['data_quality']['missing_period_gaps_count']} period(s) missing between {trends['observation_span']['start']} and {trends['observation_span']['end']}—were surveys not conducted or were records not submitted?"
            )
    elif trends and not trends.get("supported"):
        observed_summaries.append(f"Decline screening status: {trends.get('reason')}")

    # Incorporate cached K-means clusters
    km = cached_results.get("kmeans")
    if km and km.get("supported"):
        observed_summaries.append(
            f"K-means clustering grouped {km['n_rows_clustered']:,} {km['unit_description']} "
            f"into {km['n_clusters']} cluster(s) (silhouette={km.get('silhouette_score')})."
        )
        env_cols = [c for c in mapping.habitat_cols if c in km.get("used_numeric_cols", [])]
        for prof in km.get("cluster_profiles") or []:
            if env_cols:
                vals = [
                    f"{c} median={prof['numeric_medians'].get(c)}"
                    for c in env_cols[:4]
                    if prof["numeric_medians"].get(c) is not None
                ]
                if vals:
                    environmental_cooccurrences.append(
                        f"Cluster {prof['cluster']} ({prof['count']} records, {prof['share_pct']}%): "
                        + ", ".join(vals)
                    )

    # Water environmental indicators (ONLY if mapped/present)
    if mapping.water_indicator_cols:
        water_stats = []
        for col in mapping.water_indicator_cols[:5]:
            if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
                s = pd.to_numeric(df[col], errors="coerce").dropna()
                if not s.empty:
                    water_stats.append(
                        f"{col}: median {round(float(s.median()), 3)} (range {round(float(s.min()), 3)}–{round(float(s.max()), 3)})"
                    )
        if water_stats:
            environmental_cooccurrences.append(
                "Water-related environmental indicators present in dataset (NOT water-quality pass/fail targets): "
                + "; ".join(water_stats)
            )
            specialist_questions.append(
                "Do local hydrological references or regulatory thresholds provide context for the observed water-indicator ranges, and were measurements taken with calibrated instruments?"
            )

    # Habitat columns summary (ONLY if present)
    non_water_hab = [c for c in mapping.habitat_cols if c not in mapping.water_indicator_cols]
    if non_water_hab:
        hab_notes = []
        for col in non_water_hab[:5]:
            if col in df.columns:
                if pd.api.types.is_numeric_dtype(df[col]):
                    s = pd.to_numeric(df[col], errors="coerce").dropna()
                    if not s.empty:
                        hab_notes.append(f"{col}: median {round(float(s.median()), 3)}")
                else:
                    top_val = df[col].dropna().astype(str).value_counts().head(2).index.tolist()
                    if top_val:
                        hab_notes.append(f"{col}: most frequent values {', '.join(top_val)}")
        if hab_notes:
            environmental_cooccurrences.append(
                "Habitat/environmental measurements co-occurring with records: " + "; ".join(hab_notes)
            )

    # Apriori co-occurrence prompt
    apr = cached_results.get("apriori")
    if apr and apr.get("supported") and apr.get("rules"):
        top_r = apr["rules"][0]
        observed_summaries.append(
            f"Apriori found {len(apr['rules'])} association rule(s). Highest-lift rule: "
            f"'{top_r['rule_label']}' (support={top_r['support']}, confidence={top_r['confidence']}, lift={top_r['lift']})."
        )
        specialist_questions.append(
            "Do high-lift species co-occurrences reflect shared microhabitat/season preferences, or simply joint detection during the same survey method?"
        )

    # Domain-grounded follow-up questions (strictly conditional on actual dataset evidence!)
    if domain_flags["has_plants"]:
        specialist_questions.append(
            "For plant observations present in the dataset, did timing of surveys match flowering/growth seasons that affect detectability?"
        )
    if domain_flags["has_animals"]:
        specialist_questions.append(
            "For animal observations present in the dataset, could migration, breeding seasonality, or time-of-day sampling bias account for count variation?"
        )
    if domain_flags["has_water_bodies"]:
        specialist_questions.append(
            "For river/lake/wetland observations present in the dataset, were flow conditions, turbidity, or seasonal water levels recorded alongside sightings?"
        )

    if not specialist_questions:
        specialist_questions.append(
            "Which standardized survey protocol (repeated site visits, fixed effort, detection logs) would best turn these exploratory observations into a credible monitoring baseline?"
        )

    suggested_actions: list[str] = []
    if sites_to_monitor:
        suggested_actions.append(
            "Prioritize data-quality verification and targeted repeat surveys at the flagged sites listed above using consistent effort."
        )
    else:
        suggested_actions.append(
            "Run Anomaly Detection and/or Possible Decline Screening (when temporal data allows) to populate site-specific review priorities."
        )
    if mapping.effort_col is None:
        suggested_actions.append(
            "Record explicit survey effort (e.g., observer hours, transect length, trap nights) in future monitoring logs."
        )
    suggested_actions.append(
        "Cross-check duplicate records, missing dates, and extreme measurements with original field sheets before making management decisions."
    )

    return make_json_safe(
        {
            "is_synthetic_demo": is_demo,
            "analyses_included": sorted(
                k for k, v in cached_results.items() if isinstance(v, dict) and v.get("supported")
            ),
            "domains_detected_in_data": domain_flags,
            "observed_data_summaries": observed_summaries,
            "sites_to_monitor_candidates": sites_to_monitor[:12],
            "unusual_observation_groups": unusual_groups[:12],
            "environmental_cooccurrences": environmental_cooccurrences,
            "suggested_follow_up_actions": suggested_actions,
            "specialist_questions": specialist_questions,
            "limitations": [
                "Unsupervised ML finds clusters, associations, and unusual records; it does NOT prove population decline or identify causes.",
                "This tool does NOT guarantee species recovery, recommend legal interventions, or replace expert ecological field assessment.",
                "Water-related measurements are treated purely as environmental indicators unless the dataset defines an explicit water-quality target.",
            ],
        }
    )


def _detect_present_domains(df: pd.DataFrame, mapping: ColumnMapping) -> dict[str, bool]:
    """Detect plant, animal, or river/lake references strictly from populated columns/values."""
    populated_cols = [c for c in df.columns if df[c].notna().any()]
    text_samples = " ".join(c.lower() for c in populated_cols)
    for col in (mapping.category_col, mapping.species_col, mapping.location_col, *mapping.habitat_cols[:3]):
        if col and col in df.columns and df[col].notna().any():
            vals = df[col].dropna().astype(str).head(500).str.lower()
            text_samples += " " + " ".join(vals.unique()[:40])

    has_plants = any(
        w in text_samples
        for w in ("plant", "flora", "tree", "shrub", "grass", "herb", "vascular", "plantae", "fern", "moss")
    )
    has_animals = any(
        w in text_samples
        for w in ("animal", "bird", "mammal", "amphibian", "reptile", "fish", "insect", "fauna", "animalia", "aves")
    )
    populated_water = [
        c for c in mapping.water_indicator_cols if c in df.columns and df[c].notna().any()
    ]
    has_water_bodies = bool(populated_water) or any(
        w in text_samples for w in ("river", "lake", "stream", "wetland", "pond", "marsh", "estuary", "waterbody")
    )
    return {
        "has_plants": has_plants,
        "has_animals": has_animals,
        "has_water_bodies": has_water_bodies,
    }


# ---------------------------------------------------------------------------
# 8. Simple plain-language summary (priorities + cautious environment actions)
# ---------------------------------------------------------------------------


def build_simple_summary(
    df: pd.DataFrame,
    meta: dict[str, Any],
    mapping: ColumnMapping,
    cached_results: dict[str, Any],
) -> dict[str, Any]:
    """Build a plain-English summary answering which species/places need attention first
    and practical, cautious actions to support habitats and monitoring.

    Separates observed data facts from suggested actions and never claims proof of
    decline or guaranteed recovery.
    """
    is_demo = bool(meta.get("is_synthetic_demo"))
    domains = _detect_present_domains(df, mapping)

    total_rows = int(len(df))
    n_species = (
        int(df[mapping.species_col].nunique(dropna=True))
        if mapping.species_col and mapping.species_col in df.columns
        else None
    )
    n_locations = (
        int(df[mapping.location_col].nunique(dropna=True))
        if mapping.location_col and mapping.location_col in df.columns
        else None
    )

    # Check date range in plain words
    date_span_text = "No date column mapped"
    if mapping.date_col and mapping.date_col in df.columns:
        parsed = parse_dates_series(df, mapping.date_col).dropna()
        if not parsed.empty:
            d_min = parsed.min().strftime("%Y-%m-%d")
            d_max = parsed.max().strftime("%Y-%m-%d")
            date_span_text = f"{d_min} to {d_max}"

    trends = cached_results.get("trends")
    can_check_decline = bool(trends and trends.get("supported"))
    if can_check_decline:
        decline_msg = (
            f"Yes (exploratory screening) — data covers {trends['observation_span']['start']} "
            f"to {trends['observation_span']['end']} ({trends['distinct_periods_observed']} "
            f"{trends['granularity_label'].lower()} period(s)). Still requires expert review."
        )
    elif trends:
        decline_msg = f"No — {trends.get('reason', 'repeated observations over time are missing.')}"
    else:
        decline_msg = "Not yet checked — run Possible Decline Screening if dates span multiple periods."

    if is_demo:
        headline = (
            "DEMO DATA ONLY (load.csv): Showing an example of how priority species and "
            "environment actions look. Do NOT use these demo names as real wildlife findings."
        )
    elif can_check_decline:
        headline = (
            "Repeated observations over time are available. Below are the species and places "
            "showing possible drops or unusual patterns to check first—plus practical habitat steps."
        )
    else:
        headline = (
            f"Your real dataset covers only {date_span_text}, so it cannot prove which species "
            "are declining yet. Below are the rarely recorded species and places to check first, "
            "along with simple steps to protect the environment and build better monitoring."
        )

    # 1. Species needing attention first (observed evidence strictly labeled)
    species_attention: list[dict[str, Any]] = []
    seen_species: set[str] = set()

    if can_check_decline:
        for sig in trends.get("species_signals", []):
            status = sig.get("signal_status", "")
            if "Possible decline signal" in status or "Mixed / uncertain" in status:
                sp = str(sig["species"])
                if sp in seen_species:
                    continue
                seen_species.add(sp)
                is_possible = "Possible decline signal" in status
                species_attention.append(
                    {
                        "species": sp,
                        "status_label": "Check first (possible drop)" if is_possible else "Watch closely (uncertain drop)",
                        "observed_evidence": (
                            f"Reported observations changed by {sig['pct_change_early_to_late']}% "
                            f"from earlier to later periods ({sig['periods_observed']} periods, "
                            f"metric: {sig['metric_used']})."
                        ),
                        "suggested_action": (
                            "Repeat surveys at the same sites with fixed time/effort, check habitat "
                            "changes, and ask a local biologist to verify whether counts reflect a real drop."
                        ),
                    }
                )

    anom = cached_results.get("anomalies")
    if anom and anom.get("supported") and mapping.species_col:
        sp_anom_counts: dict[str, int] = {}
        for row in anom.get("flagged_rows", []):
            sp_val = row.get(mapping.species_col)
            if sp_val is not None and str(sp_val).strip():
                sp_k = str(sp_val)
                sp_anom_counts[sp_k] = sp_anom_counts.get(sp_k, 0) + 1
        for sp_k, cnt in sorted(sp_anom_counts.items(), key=lambda x: -x[1])[:6]:
            if sp_k in seen_species:
                continue
            seen_species.add(sp_k)
            species_attention.append(
                {
                    "species": sp_k,
                    "status_label": "Unusual records — review",
                    "observed_evidence": (
                        f"{cnt} record(s) flagged as statistically unusual by Isolation Forest."
                    ),
                    "suggested_action": (
                        "Double-check original field notes, coordinates, and counts for entry errors "
                        "or unusual local weather/habitat events."
                    ),
                }
            )

    # Factual low-record species (works even on single-month snapshot!)
    if mapping.species_col and mapping.species_col in df.columns:
        sp_counts = df[mapping.species_col].dropna().astype(str).value_counts()
        # Show up to 10 species with the fewest recorded sightings (1-2 records)
        rare_in_sample = sp_counts[sp_counts <= 2].sort_index().head(10)
        slots_left = max(0, 12 - len(species_attention))
        for sp_name, cnt in rare_in_sample.iloc[:slots_left].items():
            if sp_name in seen_species:
                continue
            seen_species.add(sp_name)
            loc_hint = ""
            if mapping.location_col and mapping.location_col in df.columns:
                locs = (
                    df.loc[df[mapping.species_col].astype(str) == sp_name, mapping.location_col]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()[:2]
                )
                if locs:
                    loc_hint = f" (seen in {', '.join(locs)})"
            species_attention.append(
                {
                    "species": sp_name,
                    "status_label": "Very few records — check status",
                    "observed_evidence": (
                        f"Only {int(cnt)} record(s) in this dataset{loc_hint}."
                    ),
                    "suggested_action": (
                        "Do targeted follow-up searches in the same habitat to learn whether this "
                        "species is truly rare/at risk or simply under-recorded in this sample."
                    ),
                }
            )

    # 2. Locations to check first (strictly grounded in actual columns)
    locations_attention: list[dict[str, Any]] = []
    seen_locs: set[str] = set()

    if can_check_decline:
        for sl in trends.get("species_location_signals", [])[:5]:
            if "Possible decline signal" in sl.get("signal_status", ""):
                loc = str(sl["location"])
                if loc in seen_locs:
                    continue
                seen_locs.add(loc)
                locations_attention.append(
                    {
                        "location": loc,
                        "status_label": "Priority site to re-survey",
                        "observed_evidence": (
                            f"{sl['species']} showed a {sl['pct_change_early_to_late']}% early→late "
                            f"change across {sl['periods_observed']} periods."
                        ),
                    }
                )

    if anom and anom.get("supported"):
        for loc_row in (anom.get("flagged_by_location") or [])[:4]:
            loc = str(loc_row["location"])
            if loc in seen_locs or loc_row["flagged_rows"] == 0:
                continue
            seen_locs.add(loc)
            locations_attention.append(
                {
                    "location": loc,
                    "status_label": "Site with unusual records",
                    "observed_evidence": (
                        f"{loc_row['flagged_rows']} of {loc_row['total_rows']} evaluated record(s) "
                        f"({loc_row['flagged_pct']}%) flagged for manual review."
                    ),
                }
            )

    # If a data-quality issues column exists (e.g., GBIF n_issues) or sparse sites, list factually
    if mapping.location_col and mapping.location_col in df.columns:
        if "n_issues" in df.columns and pd.api.types.is_numeric_dtype(df["n_issues"]):
            issue_grp = (
                df.dropna(subset=[mapping.location_col])
                .groupby(mapping.location_col)
                .agg(records=("n_issues", "size"), avg_issues=("n_issues", "mean"))
            )
            issue_grp = issue_grp[issue_grp["records"] >= 20].sort_values("avg_issues", ascending=False).head(5)
            for loc, r in issue_grp.iterrows():
                loc_s = str(loc)
                if loc_s in seen_locs:
                    continue
                seen_locs.add(loc_s)
                locations_attention.append(
                    {
                        "location": loc_s,
                        "status_label": "Needs better field records",
                        "observed_evidence": (
                            f"Average {round(float(r['avg_issues']), 2)} data-quality issue flag(s) "
                            f"per record across {int(r['records'])} records."
                        ),
                    }
                )
        elif len(locations_attention) < 4:
            loc_counts = df[mapping.location_col].dropna().astype(str).value_counts().tail(5)
            for loc_s, cnt in loc_counts.items():
                if loc_s in seen_locs:
                    continue
                seen_locs.add(loc_s)
                locations_attention.append(
                    {
                        "location": loc_s,
                        "status_label": "Low survey coverage",
                        "observed_evidence": f"Only {int(cnt)} record(s) logged at this location.",
                    }
                )

    # 3. Practical, cautious steps to support the environment & monitoring
    env_actions: list[dict[str, str]] = [
        {
            "area": "Better Monitoring (Most Important First Step)",
            "action": "Visit the same sites regularly (monthly or seasonally) and record species, counts, date, GPS location, and hours spent searching.",
            "why": "Without repeated visits and search-time logs, it is impossible to tell if a species is truly declining or just missed during surveys.",
        },
        {
            "area": "Data Quality & Verification",
            "action": "Review flagged unusual rows and low-record species with local naturalists or conservation officers before planning interventions.",
            "why": "Unusual entries often come from typos, GPS uncertainty, or seasonal visitors rather than habitat collapse.",
        },
    ]

    if domains["has_plants"]:
        env_actions.append(
            {
                "area": "Plants & Native Vegetation",
                "action": "Protect intact native plant patches, reduce invasive weed spread, avoid unnecessary clearing/burning, and time plant surveys to flowering or growing seasons.",
                "why": "Your dataset includes plant records. Native vegetation provides food and shelter across the whole local ecosystem.",
            }
        )

    if domains["has_animals"]:
        env_actions.append(
            {
                "area": "Wildlife & Animal Habitats",
                "action": "Preserve connected habitat corridors, limit disturbance near breeding/nesting areas, reduce chemical/pesticide runoff, and manage stray/predator pressure only with expert guidance.",
                "why": "Your dataset includes animal records. Reducing fragmentation and disturbance helps wildlife move, feed, and reproduce safely.",
            }
        )

    if domains["has_water_bodies"] and any(
        c in df.columns and df[c].notna().any() for c in mapping.water_indicator_cols
    ):
        env_actions.append(
            {
                "area": "Water & Wetland Protection",
                "action": "Keep vegetated buffer strips along banks, prevent sewage/plastic/fertilizer runoff, and monitor water indicators (like pH, oxygen, and turbidity) consistently over time.",
                "why": "Your dataset includes populated water-related indicator columns. Treat them as early warning indicators—compare against local official water standards.",
            }
        )
    elif mapping.habitat_cols:
        populated_hab = [c for c in mapping.habitat_cols if c in df.columns and df[c].notna().any()]
        if populated_hab:
            env_actions.append(
                {
                    "area": "Habitat Measurements",
                    "action": f"Continue logging environmental measurements ({', '.join(populated_hab[:4])}) alongside every species sighting and keep sensors calibrated.",
                    "why": "Consistent habitat data lets future teams spot environmental stress early.",
                }
            )

    env_actions.append(
        {
            "area": "Community & Local Stewardship",
            "action": "Share verified findings with local conservation groups, park rangers, or community citizen-science programs to expand year-round coverage.",
            "why": "Consistent local stewardship protects habitats and creates long-term data that can actually confirm whether recovery efforts work.",
        }
    )

    limitations_simple = [
        "This app highlights patterns and priorities—it CANNOT prove a species population is declining on its own.",
        "The suggested actions are general conservation best practices to investigate; they do NOT guarantee species recovery.",
        "Always check priorities with a local ecologist or wildlife authority before taking field management action.",
    ]

    return make_json_safe(
        {
            "is_synthetic_demo": is_demo,
            "headline": headline,
            "quick_stats": {
                "total_records": total_rows,
                "species_count": n_species,
                "location_count": n_locations,
                "date_span": date_span_text,
                "can_check_decline": can_check_decline,
                "decline_check_message": decline_msg,
                "analyses_included": sorted(
                    k for k, v in cached_results.items() if isinstance(v, dict) and v.get("supported")
                ),
            },
            "domains_detected_in_data": domains,
            "species_needing_attention": species_attention,
            "locations_to_check": locations_attention,
            "environment_actions": env_actions,
            "limitations_simple": limitations_simple,
        }
    )


# ---------------------------------------------------------------------------
# 9. Region-based monitoring priority dashboard (executive / professional view)
# ---------------------------------------------------------------------------


def build_regional_dashboard(
    df: pd.DataFrame,
    meta: dict[str, Any],
    mapping: ColumnMapping,
    cached_results: dict[str, Any],
    *,
    region_col: str | None = None,
    region_filter: str | None = None,
    kingdom_filter: str | None = None,
    forest_only: bool = False,
    max_map_points: int = 3500,
    random_state: int = DEFAULT_RANDOM_SEED,
) -> dict[str, Any]:
    """Compute regional biodiversity summaries, transparent exploratory monitoring
    priority index (NOT official IUCN vulnerability status), species-group breakdown,
    optional habitat/forest filtering (only when populated columns exist), and geo
    points for a professional executive dashboard.
    """
    is_demo = bool(meta.get("is_synthetic_demo"))

    # Discover usable region columns dynamically
    preferred_region_cols = [
        "region",
        "subregion",
        "continent_name",
        "country",
        "stateProvince",
        "location",
        "habitat_type",
    ]
    available_region_cols: list[str] = []
    for c in preferred_region_cols:
        if c in df.columns and df[c].notna().any() and c not in available_region_cols:
            available_region_cols.append(c)
    if (
        mapping.location_col
        and mapping.location_col in df.columns
        and df[mapping.location_col].notna().any()
        and mapping.location_col not in available_region_cols
    ):
        available_region_cols.append(mapping.location_col)

    if not available_region_cols:
        return make_json_safe(
            {
                "supported": False,
                "reason": (
                    "No populated region or location column was found in this dataset. "
                    "Map a Location / Site column in Overview & Mapping."
                ),
            }
        )

    chosen_region_col = (
        region_col if (region_col and region_col in available_region_cols) else available_region_cols[0]
    )

    # Check whether a true habitat/biome column supports forest filtering
    forest_col: str | None = None
    forest_row_count = 0
    for c in df.columns:
        cl = c.lower()
        if any(k in cl for k in ("habitat", "biome", "ecosystem", "land_cover", "forest")):
            if df[c].notna().any():
                hits = int(df[c].dropna().astype(str).str.lower().str.contains("forest").sum())
                if hits > 0:
                    forest_col = c
                    forest_row_count = hits
                    break

    forest_filter_applied = False
    forest_notice = (
        f"Dedicated habitat/biome column '{forest_col}' found with {forest_row_count:,} row(s) matching 'forest'."
        if forest_col
        else (
            "No habitat/forest-cover column exists in this dataset, so forest species cannot be "
            "isolated reliably. Showing all recorded species and taxonomic groups. Upload a CSV "
            "with a habitat/biome column containing 'forest' to filter specifically for forest species."
        )
    )

    work = df.copy()
    if forest_only and forest_col:
        mask = work[forest_col].fillna("").astype(str).str.lower().str.contains("forest")
        work = work[mask].copy()
        forest_filter_applied = True

    # Discover taxonomic group column (kingdom / taxon_group / category_col / class)
    group_col: str | None = None
    for cand in ("kingdom", mapping.category_col, "class"):
        if cand and cand in df.columns and df[cand].notna().any():
            group_col = cand
            break

    available_groups: list[str] = (
        sorted(work[group_col].dropna().astype(str).value_counts().head(20).index.tolist())
        if group_col
        else []
    )
    if kingdom_filter and kingdom_filter != "All" and group_col and group_col in work.columns:
        work = work[work[group_col].astype(str) == kingdom_filter].copy()

    available_regions = sorted(df[chosen_region_col].dropna().astype(str).unique().tolist())[:150]
    work = work.dropna(subset=[chosen_region_col])

    if work.empty:
        return make_json_safe(
            {
                "supported": False,
                "reason": "No records match the active filters (forest/taxonomic group).",
            }
        )

    sp_col = mapping.species_col if (mapping.species_col and mapping.species_col in work.columns) else None
    has_issues = "n_issues" in work.columns and pd.api.types.is_numeric_dtype(work["n_issues"])
    has_lat_lon = bool(
        mapping.lat_col
        and mapping.lon_col
        and mapping.lat_col in work.columns
        and mapping.lon_col in work.columns
    )
    has_class = "class" in work.columns and work["class"].notna().any()

    # Optional temporal decline signals (only when multi-period screening succeeded)
    trends = cached_results.get("trends")
    can_check_decline = bool(trends and trends.get("supported"))
    decline_species_set: set[str] = set()
    if can_check_decline:
        for sig in trends.get("species_signals", []):
            if "Possible decline signal" in sig.get("signal_status", ""):
                decline_species_set.add(str(sig["species"]))

    # Optional anomaly flags (if Isolation Forest has been run)
    anom = cached_results.get("anomalies")
    anom_row_indices: set[int] = set()
    if anom and anom.get("supported"):
        anom_row_indices = {int(r["row_index"]) for r in anom.get("flagged_rows", [])}

    # Date span summary
    date_span_text = "No date column mapped"
    if mapping.date_col and mapping.date_col in work.columns:
        parsed_dt = parse_dates_series(work, mapping.date_col).dropna()
        if not parsed_dt.empty:
            date_span_text = f"{parsed_dt.min().strftime('%Y-%m-%d')} to {parsed_dt.max().strftime('%Y-%m-%d')}"

    # Build per-region table
    max_avg_issues = 0.0
    if has_issues:
        tmp_iss = work.groupby(chosen_region_col)["n_issues"].mean()
        max_avg_issues = float(tmp_iss.max()) if not tmp_iss.empty and float(tmp_iss.max()) > 0 else 0.0

    region_rows: list[dict[str, Any]] = []
    for reg_name, grp in work.groupby(chosen_region_col):
        reg_str = str(reg_name)
        n_rec = int(len(grp))
        if sp_col:
            sp_vc = grp[sp_col].dropna().astype(str).value_counts()
            n_sp = int(len(sp_vc))
            low_sp_cnt = int((sp_vc <= 2).sum())
            low_sp_pct = round((low_sp_cnt / n_sp) * 100, 1) if n_sp > 0 else 0.0
            decline_hits = int(sum(1 for s in sp_vc.index if s in decline_species_set))
            decline_pct = round((decline_hits / n_sp) * 100, 1) if n_sp > 0 else 0.0
        else:
            n_sp = 0
            low_sp_cnt = 0
            low_sp_pct = 0.0
            decline_hits = 0
            decline_pct = 0.0

        avg_iss = round(float(grp["n_issues"].mean()), 2) if has_issues else None
        miss_coord_pct = (
            round(float((grp[mapping.lat_col].isna() | grp[mapping.lon_col].isna()).mean() * 100), 1)
            if has_lat_lon
            else None
        )
        anom_cnt = int(sum(1 for idx in grp.index if int(idx) in anom_row_indices)) if anom_row_indices else 0

        # Transparent exploratory monitoring priority score (0-100) — NOT IUCN status
        weights_used: list[tuple[float, float]] = []
        if sp_col:
            weights_used.append((0.55 if not can_check_decline else 0.35, low_sp_pct))
        if has_issues and max_avg_issues > 0 and avg_iss is not None:
            weights_used.append((0.30 if not can_check_decline else 0.25, (avg_iss / max_avg_issues) * 100.0))
        if has_lat_lon and miss_coord_pct is not None:
            weights_used.append((0.15, min(100.0, miss_coord_pct)))
        if can_check_decline:
            weights_used.append((0.40, min(100.0, decline_pct * 2.5)))

        total_w = sum(w for w, _ in weights_used)
        priority_score = round(sum(w * v for w, v in weights_used) / total_w, 1) if total_w > 0 else 0.0

        if priority_score >= 60:
            tier = "High review priority"
        elif priority_score >= 35:
            tier = "Moderate review priority"
        else:
            tier = "Lower review priority"

        # Top taxonomic group inside region
        top_group = None
        if group_col:
            vc_g = grp[group_col].dropna().astype(str).value_counts()
            if not vc_g.empty:
                top_group = f"{vc_g.index[0]} ({round(vc_g.iloc[0] / n_rec * 100, 1)}%)"

        region_rows.append(
            {
                "region": reg_str,
                "records": n_rec,
                "species_richness": n_sp,
                "low_record_species": low_sp_cnt,
                "low_record_pct": low_sp_pct,
                "decline_signal_species": decline_hits if can_check_decline else None,
                "avg_issues": avg_iss,
                "missing_coord_pct": miss_coord_pct,
                "flagged_anomalies": anom_cnt if anom_row_indices else None,
                "top_group": top_group,
                "priority_index": priority_score,
                "priority_tier": tier,
            }
        )

    region_rows.sort(key=lambda r: (-r["priority_index"], -r["low_record_species"]))

    # Optional region drill-down for species & class breakdowns
    detail_df = work
    selected_region_label = "All regions"
    if region_filter and region_filter != "All":
        cand_df = work[work[chosen_region_col].astype(str) == region_filter]
        if not cand_df.empty:
            detail_df = cand_df
            selected_region_label = region_filter

    # Species-level monitoring priority table inside selected scope (fully vectorized!)
    priority_species: list[dict[str, Any]] = []
    if sp_col:
        sp_valid = detail_df.dropna(subset=[sp_col])
        sp_grp = sp_valid.groupby(sp_col, sort=False)
        agg_spec: dict[str, Any] = {"records": (sp_col, "size")}
        if has_issues:
            agg_spec["avg_issues"] = ("n_issues", "mean")
        sp_tbl = sp_grp.agg(**agg_spec).reset_index()
        sp_tbl["_decline_flag"] = sp_tbl[sp_col].astype(str).isin(decline_species_set)
        sort_cols = ["_decline_flag", "records"]
        sort_asc = [False, True]
        if has_issues:
            sort_cols.append("avg_issues")
            sort_asc.append(False)
        sp_tbl = sp_tbl.sort_values(sort_cols, ascending=sort_asc).head(50)

        # Look up top region / group / class ONLY for the top 50 species (sub-millisecond)
        top_50_names = sp_tbl[sp_col].tolist()
        top_50_rows = sp_valid[sp_valid[sp_col].isin(top_50_names)]
        top_reg_map: dict[Any, str] = {}
        top_grp_map: dict[Any, str] = {}
        top_cls_map: dict[Any, str] = {}
        if chosen_region_col != sp_col:
            rc = top_50_rows.groupby([sp_col, chosen_region_col], sort=False).size().reset_index(name="_n")
            rc = rc.sort_values("_n", ascending=False).drop_duplicates(subset=[sp_col])
            top_reg_map = dict(zip(rc[sp_col], rc[chosen_region_col].astype(str)))
        if group_col and group_col != sp_col:
            gc = top_50_rows.dropna(subset=[group_col]).groupby([sp_col, group_col], sort=False).size().reset_index(name="_n")
            gc = gc.sort_values("_n", ascending=False).drop_duplicates(subset=[sp_col])
            top_grp_map = dict(zip(gc[sp_col], gc[group_col].astype(str)))
        if has_class and group_col != "class":
            cc = top_50_rows.dropna(subset=["class"]).groupby([sp_col, "class"], sort=False).size().reset_index(name="_n")
            cc = cc.sort_values("_n", ascending=False).drop_duplicates(subset=[sp_col])
            top_cls_map = dict(zip(cc[sp_col], cc["class"].astype(str)))

        for _, r in sp_tbl.iterrows():
            sp_key = r[sp_col]
            recs = int(r["records"])
            is_dec = bool(r["_decline_flag"])
            avg_i = round(float(r["avg_issues"]), 2) if has_issues and pd.notna(r.get("avg_issues")) else None
            if is_dec:
                status = "Possible decline signal — review first"
                rec_action = "Conduct standardized repeat surveys with fixed effort and verify habitat pressures."
            elif recs == 1:
                status = "Single sighting — verify rarity"
                rec_action = "Run targeted habitat search to distinguish true rarity from under-sampling."
            elif recs == 2:
                status = "Low records (2) — verify coverage"
                rec_action = "Schedule repeat seasonal observations at logged locations."
            else:
                status = "Monitor & log survey effort"
                rec_action = "Maintain consistent monitoring records with date, coordinates, and search time."

            priority_species.append(
                {
                    "species": str(sp_key),
                    "region": top_reg_map.get(sp_key, selected_region_label),
                    "taxon_group": top_grp_map.get(sp_key, "—"),
                    "taxon_class": top_cls_map.get(sp_key, "—"),
                    "records": recs,
                    "avg_issues": avg_i,
                    "screening_status": status,
                    "recommended_action": rec_action,
                }
            )

    # Taxonomic group breakdown across regions (for heatmap / stacked bar)
    region_group_matrix: list[dict[str, Any]] = []
    if group_col:
        top_groups = work[group_col].dropna().astype(str).value_counts().head(6).index.tolist()
        top_regs = [r["region"] for r in region_rows[:12]]
        sub_rg = work[
            work[chosen_region_col].astype(str).isin(top_regs)
            & work[group_col].astype(str).isin(top_groups)
        ]
        if not sub_rg.empty:
            rg_counts = sub_rg.groupby([chosen_region_col, group_col]).size().reset_index(name="records")
            region_group_matrix = [
                {
                    "region": str(r[chosen_region_col]),
                    "taxon_group": str(r[group_col]),
                    "records": int(r["records"]),
                }
                for _, r in rg_counts.iterrows()
            ]

    # Geographic map sample points (only when valid coordinates exist)
    map_points: list[dict[str, Any]] = []
    if has_lat_lon:
        geo_df = detail_df.dropna(subset=[mapping.lat_col, mapping.lon_col]).copy()
        geo_df["_lat"] = pd.to_numeric(geo_df[mapping.lat_col], errors="coerce")
        geo_df["_lon"] = pd.to_numeric(geo_df[mapping.lon_col], errors="coerce")
        geo_df = geo_df.dropna(subset=["_lat", "_lon"])
        geo_df = geo_df[geo_df["_lat"].between(-90, 90) & geo_df["_lon"].between(-180, 180)]
        cap = max(100, min(int(max_map_points), 5000))
        if len(geo_df) > cap:
            geo_df = geo_df.sample(n=cap, random_state=random_state)
        tier_lookup = {r["region"]: r["priority_tier"] for r in region_rows}
        out_geo = pd.DataFrame(
            {
                "lat": geo_df["_lat"].round(4).to_numpy(),
                "lon": geo_df["_lon"].round(4).to_numpy(),
                "region": geo_df[chosen_region_col].astype(str).to_numpy(),
            }
        )
        out_geo["priority_tier"] = out_geo["region"].map(tier_lookup).fillna("Monitor")
        out_geo["species"] = geo_df[sp_col].astype("object").where(geo_df[sp_col].notna(), None).to_numpy() if sp_col else None
        out_geo["taxon_group"] = geo_df[group_col].astype("object").where(geo_df[group_col].notna(), None).to_numpy() if group_col else None
        out_geo["n_issues"] = geo_df["n_issues"].to_numpy() if has_issues else None
        map_points = out_geo.to_dict(orient="records")

    # Executive recommendations (cautious, domain-grounded)
    domains = _detect_present_domains(detail_df, mapping)
    highest_reg = region_rows[0] if region_rows else None
    exec_recommendations: list[dict[str, str]] = []
    if highest_reg:
        exec_recommendations.append(
            {
                "priority": "P1 — Survey & Verification",
                "target": highest_reg["region"],
                "action": (
                    f"Prioritize data-quality review and standardized repeat visits in {highest_reg['region']} "
                    f"(exploratory priority index {highest_reg['priority_index']}/100; "
                    f"{highest_reg['low_record_species']:,} low-record species"
                    + (f", avg {highest_reg['avg_issues']} issue flags" if highest_reg["avg_issues"] is not None else "")
                    + ")."
                ),
            }
        )
    if not can_check_decline:
        exec_recommendations.append(
            {
                "priority": "P1 — Establish Baseline",
                "target": "All monitored regions",
                "action": (
                    "Collect multi-year repeated observations with recorded survey effort (observer hours / transects) "
                    f"to move beyond this single-period window ({date_span_text})."
                ),
            }
        )
    if domains["has_plants"]:
        exec_recommendations.append(
            {
                "priority": "P2 — Habitat & Flora",
                "target": "Vegetated / native plant areas",
                "action": (
                    "Protect intact native flora, track invasive-species pressure, and align plant surveys with "
                    "flowering/growing seasons to improve detectability."
                ),
            }
        )
    if domains["has_animals"]:
        exec_recommendations.append(
            {
                "priority": "P2 — Wildlife Corridors",
                "target": "Observed fauna habitats",
                "action": (
                    "Maintain habitat connectivity, reduce disturbance during breeding seasons, and validate "
                    "low-record animal sightings with local specialists."
                ),
            }
        )
    if domains["has_water_bodies"] and any(
        c in detail_df.columns and detail_df[c].notna().any() for c in mapping.water_indicator_cols
    ):
        exec_recommendations.append(
            {
                "priority": "P2 — Water & Wetland Indicators",
                "target": "Populated water-monitoring sites",
                "action": (
                    "Maintain riparian vegetation buffers, limit runoff, and benchmark pH/DO/turbidity indicators "
                    "against regional official water standards."
                ),
            }
        )

    index_formula = (
        "Exploratory proxy (0-100): weighted mix of low-record species % "
        + ("(35%), possible-decline species % (40%), " if can_check_decline else "(55%), ")
        + ("normalized avg data-quality issues " if has_issues else "")
        + ("(25%)" if (has_issues and can_check_decline) else ("(30%)" if has_issues else ""))
        + (" + missing-coordinate % (15%)" if has_lat_lon else "")
        + ". Higher values indicate stronger need for monitoring review — NOT IUCN Red List status."
    )

    total_records = int(len(work))
    total_species = int(work[sp_col].nunique(dropna=True)) if sp_col else 0
    low_rec_global = (
        int((work[sp_col].dropna().astype(str).value_counts() <= 2).sum()) if sp_col else 0
    )
    avg_issues_global = round(float(work["n_issues"].mean()), 2) if has_issues else None

    return make_json_safe(
        {
            "supported": True,
            "is_synthetic_demo": is_demo,
            "region_col": chosen_region_col,
            "available_region_cols": available_region_cols,
            "available_regions": available_regions,
            "selected_region_filter": selected_region_label,
            "group_col": group_col,
            "available_groups": available_groups,
            "selected_group_filter": kingdom_filter or "All",
            "forest_filter": {
                "available": forest_col is not None,
                "column": forest_col,
                "forest_row_count": forest_row_count,
                "applied": forest_filter_applied,
                "notice": forest_notice,
            },
            "date_span": date_span_text,
            "can_check_decline": can_check_decline,
            "kpis": {
                "regions_count": len(region_rows),
                "total_records": total_records,
                "species_richness": total_species,
                "low_record_species": low_rec_global,
                "low_record_pct": round((low_rec_global / total_species) * 100, 1) if total_species else 0.0,
                "avg_issues": avg_issues_global,
            },
            "index_methodology": index_formula,
            "region_summary": region_rows,
            "priority_species": priority_species,
            "region_group_matrix": region_group_matrix,
            "has_map": bool(map_points),
            "map_points_total_available": int(len(detail_df)) if has_lat_lon else 0,
            "map_points": map_points,
            "recommendations": exec_recommendations,
            "disclaimer": (
                "Monitoring Priority Index is an exploratory data-screening score combining sampling sparsity, "
                "data-quality flags, and (when multi-period dates exist) possible decline signals. It is NOT an "
                "official IUCN Red List vulnerability assessment, does NOT isolate forest-only species unless a "
                "habitat/biome column is present, and does NOT replace expert ecological field evaluation."
            ),
        }
    )

