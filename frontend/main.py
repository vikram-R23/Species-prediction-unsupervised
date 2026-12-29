"""Streamlit frontend for the species monitoring and conservation-support project.

All dataset loading, validation, preprocessing, unsupervised ML, trend screening,
and conservation-brief synthesis run in the FastAPI backend (api.py). This UI calls
the API via HTTP and does not duplicate backend analysis logic.
"""

from __future__ import annotations

import json
import os
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

DEFAULT_API_URL: str = os.getenv("SPECIES_API_URL", "http://127.0.0.1:8000")
DEFAULT_RANDOM_SEED: int = 42

# ---------------------------------------------------------------------------
# Page setup & subtle visual polish
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Regional Species Monitoring Dashboard",
    page_icon=":material/eco:",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .demo-banner {
        background-color: #FEF3C7;
        border-left: 5px solid #D97706;
        padding: 0.75rem 1rem;
        border-radius: 4px;
        color: #78350F;
        margin-bottom: 1rem;
        font-size: 0.92rem;
    }
    .limit-note {
        background-color: #F1F5F9;
        border-left: 4px solid #475569;
        padding: 0.6rem 0.9rem;
        border-radius: 4px;
        color: #1E293B;
        font-size: 0.87rem;
        margin-top: 0.5rem;
        margin-bottom: 0.75rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# API client helpers
# ---------------------------------------------------------------------------


def _api_base() -> str:
    return st.session_state.get("api_url", DEFAULT_API_URL).rstrip("/")


def api_get(path: str, params: dict[str, Any] | None = None, timeout: int = 120) -> dict[str, Any] | None:
    try:
        resp = requests.get(f"{_api_base()}{path}", params=params, timeout=timeout)
        if resp.status_code >= 400:
            detail = _extract_error(resp)
            st.error(f"API error ({resp.status_code}): {detail}")
            return None
        return resp.json()
    except requests.ConnectionError:
        st.error(
            f"Cannot reach FastAPI backend at `{_api_base()}`. "
            r"Start it inside `backend/` with: `..\.venv\Scripts\uvicorn.exe api:app --host 127.0.0.1 --port 8000`"
        )
        return None
    except Exception as exc:
        st.error(f"Request failed: {exc}")
        return None


def api_post(
    path: str,
    json_body: dict[str, Any] | None = None,
    files: dict[str, Any] | None = None,
    timeout: int = 180,
) -> dict[str, Any] | None:
    try:
        resp = requests.post(
            f"{_api_base()}{path}",
            json=json_body,
            files=files,
            timeout=timeout,
        )
        if resp.status_code >= 400:
            detail = _extract_error(resp)
            st.error(f"API error ({resp.status_code}): {detail}")
            return None
        return resp.json()
    except requests.ConnectionError:
        st.error(
            f"Cannot reach FastAPI backend at `{_api_base()}`. "
            r"Start it inside `backend/` with: `..\.venv\Scripts\uvicorn.exe api:app --host 127.0.0.1 --port 8000`"
        )
        return None
    except Exception as exc:
        st.error(f"Request failed: {exc}")
        return None


def _extract_error(resp: requests.Response) -> str:
    try:
        payload = resp.json()
        return str(payload.get("detail", payload))
    except Exception:
        return resp.text or "Unknown error"


def _df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def _show_limit_note(text: str) -> None:
    st.markdown(f"<div class='limit-note'><strong>Limitation &amp; interpretation:</strong> {text}</div>", unsafe_allow_html=True)


def _show_demo_banner_if_needed(summary: dict[str, Any]) -> None:
    meta = summary.get("metadata", {})
    if meta.get("is_synthetic_demo"):
        st.markdown(
            "<div class='demo-banner'><strong>SYNTHETIC DEMO DATA ACTIVE:</strong> "
            f"<code>{meta.get('filename')}</code> contains synthetic demonstration records only. "
            "Do NOT interpret any clusters, anomalies, associations, or possible decline signals "
            "as real biodiversity observations or conservation findings. Upload a real CSV or "
            "download the documented Kaggle dataset in the sidebar.</div>",
            unsafe_allow_html=True,
        )


def _clear_ui_analysis_state() -> None:
    for key in (
        "last_kmeans",
        "last_pca",
        "last_tsne",
        "last_apriori",
        "last_anomalies",
        "last_trends",
        "last_brief",
        "last_simple",
        "last_regional",
    ):
        st.session_state.pop(key, None)


def _refresh_summary() -> dict[str, Any] | None:
    summary = api_get("/dataset/summary")
    if summary is not None:
        st.session_state["dataset_summary"] = summary
    return summary


# ---------------------------------------------------------------------------
# Sidebar: backend status, dataset source, navigation
# ---------------------------------------------------------------------------


def render_sidebar() -> tuple[str, dict[str, Any] | None]:
    with st.sidebar:
        st.title("Species Monitoring")
        st.caption("Exploratory unsupervised ML & conservation-support workbench")

        api_url = st.text_input(
            "FastAPI Backend URL",
            value=st.session_state.get("api_url", os.getenv("SPECIES_API_URL", DEFAULT_API_URL)),
        )
        st.session_state["api_url"] = api_url

        health = None
        try:
            r = requests.get(f"{api_url.rstrip('/')}/health", timeout=5)
            if r.status_code == 200:
                health = r.json()
        except Exception:
            health = None

        if health:
            cache = health.get("cache", {})
            st.success(
                f"Backend connected ({cache.get('cached_entries', 0)} cached run(s))"
            )
        else:
            st.error("Backend offline")
            st.code(r"..\.venv\Scripts\uvicorn.exe api:app --host 127.0.0.1 --port 8000", language="powershell")
            return "Overview & Mapping", None

        st.divider()
        st.subheader("Data Source")

        datasets_resp = api_get("/datasets")
        if datasets_resp:
            local_items = datasets_resp.get("datasets", [])
            active_id = datasets_resp.get("active_dataset_id")
            if local_items:
                labels = {
                    item["id"]: (
                        f"[SYNTHETIC DEMO] {item['id']} ({item['size_kb']} KB)"
                        if item["is_synthetic_demo"]
                        else f"{item['id']} ({item['size_kb']} KB)"
                    )
                    for item in local_items
                }
                ids = [item["id"] for item in local_items]
                default_idx = ids.index(active_id) if active_id in ids else 0
                selected_id = st.selectbox(
                    "Local / Demo CSV",
                    options=ids,
                    index=default_idx,
                    format_func=lambda x: labels[x],
                )
                if st.button("Load selected CSV", width="stretch"):
                    res = api_post("/datasets/select", json_body={"dataset_id": selected_id})
                    if res:
                        st.session_state["dataset_summary"] = res
                        _clear_ui_analysis_state()
                        st.rerun()
            else:
                st.info("No CSV files found in `data/` or workspace.")

            # Upload local CSV
            uploaded = st.file_uploader("Upload a local CSV", type=["csv"])
            if uploaded is not None and st.button("Upload & activate CSV", width="stretch"):
                res = api_post(
                    "/datasets/upload",
                    files={"file": (uploaded.name, uploaded.getvalue(), "text/csv")},
                )
                if res:
                    st.session_state["dataset_summary"] = res
                    _clear_ui_analysis_state()
                    st.success(f"Uploaded and loaded `{uploaded.name}`.")
                    st.rerun()

            # Kaggle retrieval expander
            kaggle_info = datasets_resp.get("kaggle_status", {})
            rec = kaggle_info.get("recommended_dataset", {})
            with st.expander("Kaggle Dataset Retrieval"):
                st.markdown(
                    f"**Recommended:** [{rec.get('title')}]({rec.get('url')})  \n"
                    f"**Owner:** {rec.get('owner')}  \n"
                    f"**License:** [{rec.get('license_name')}]({rec.get('license_url')})  \n"
                    f"**Expected file:** `{rec.get('expected_file')}`"
                )
                st.caption(kaggle_info.get("setup_note", ""))
                ready = kaggle_info.get("ready_for_download", False)
                st.write(
                    f"`kagglehub`: **{'Yes' if kaggle_info.get('kagglehub_installed') else 'No'}** | "
                    f"CLI: **{'Yes' if kaggle_info.get('cli_installed') else 'No'}** | "
                    f"Credentials: **{'Yes' if (kaggle_info.get('credentials_file_exists') or kaggle_info.get('credentials_env_configured')) else 'No'}**"
                )
                slug_input = st.text_input("Kaggle slug", value=rec.get("slug", ""))
                if st.button(
                    "Download from Kaggle into data/",
                    disabled=not ready,
                    width="stretch",
                    help="Uses kagglehub (preferred) or Kaggle CLI. Some datasets require accepting terms and configuring credentials.",
                ):
                    with st.spinner("Downloading from Kaggle..."):
                        dl = api_post(
                            "/datasets/kaggle-download",
                            json_body={"slug": slug_input, "auto_load_first_csv": True},
                            timeout=300,
                        )
                    if dl:
                        st.success(dl["download"]["message"])
                        if dl.get("loaded_summary"):
                            st.session_state["dataset_summary"] = dl["loaded_summary"]
                            _clear_ui_analysis_state()
                        st.rerun()

        st.divider()
        page = st.radio(
            "Analysis Workspace",
            options=[
                "Regional Dashboard",
                "Simple Summary",
                "Overview & Mapping",
                "K-means Clustering",
                "PCA",
                "t-SNE",
                "Apriori Associations",
                "Anomaly Detection",
                "Possible Decline Screening",
                "Conservation Support Brief",
            ],
        )

        st.divider()
        st.caption(
            "Unsupervised ML highlights groups, unusual rows, and associations—it "
            "cannot prove population decline or replace expert ecological review."
        )

    summary = st.session_state.get("dataset_summary")
    if summary is None:
        summary = _refresh_summary()
    return page, summary


# ---------------------------------------------------------------------------
# Landing Page: Professional Region-Based Monitoring Priority Dashboard
# ---------------------------------------------------------------------------


def page_regional_dashboard(summary: dict[str, Any]) -> None:
    title_row = st.container(horizontal=True, vertical_alignment="center")
    with title_row:
        st.title(
            "Regional biodiversity monitoring dashboard",
            icon=":material/public:",
            anchor=False,
        )
        run_anom = st.button(
            "Include unusual-record scan",
            icon=":material/radar:",
            type="secondary",
            disabled=not summary["analysis_readiness"]["anomalies"]["supported"],
            help="Runs Isolation Forest on numeric features and updates regional review counts.",
            key="reg_run_anom",
        )
    st.caption(
        "Executive view of regional sampling sparsity, data-quality flags, taxonomic coverage, "
        "and exploratory monitoring priorities. Not an official IUCN Red List vulnerability status."
    )

    if summary.get("metadata", {}).get("is_synthetic_demo"):
        st.warning(
            f"`{summary['metadata'].get('filename')}` contains synthetic demonstration data only. "
            "Do not present any region, species, or index score below as real ecological findings.",
            title="Synthetic demo data active",
            icon=":material/warning:",
        )

    if run_anom:
        with st.spinner("Scanning for unusual observations across regions..."):
            anom = api_post(
                "/analysis/anomalies",
                json_body={"contamination": 0.05, "random_state": DEFAULT_RANDOM_SEED},
            )
            if anom:
                st.session_state["last_anomalies"] = anom
                st.session_state.pop("last_regional", None)

    # Fetch baseline metadata once to populate filter dropdowns accurately
    initial_data = st.session_state.get("last_regional")
    if initial_data is None:
        with st.spinner("Loading regional monitoring dashboard..."):
            initial_data = api_get("/analysis/regional-dashboard")
            if initial_data:
                st.session_state["last_regional"] = initial_data

    if not initial_data or not initial_data.get("supported"):
        st.warning(
            (initial_data or {}).get("reason", "Could not load regional dashboard data."),
            title="Regional view unavailable",
            icon=":material/info:",
        )
        return

    # Filter toolbar (aligned cleanly at bottom)
    with st.container(border=True):
        f1, f2, f3, f4 = st.columns([2, 2, 2, 1.6], vertical_alignment="bottom")
        reg_col_opts = initial_data.get("available_region_cols", [])
        cur_reg_col = initial_data.get("region_col", reg_col_opts[0] if reg_col_opts else "")
        with f1:
            sel_reg_col = st.selectbox(
                "Group by geography",
                options=reg_col_opts,
                index=reg_col_opts.index(cur_reg_col) if cur_reg_col in reg_col_opts else 0,
                key="reg_group_col",
            )
        reg_opts = ["All"] + initial_data.get("available_regions", [])
        cur_reg_f = initial_data.get("selected_region_filter", "All regions")
        cur_reg_f_val = "All" if cur_reg_f == "All regions" else cur_reg_f
        with f2:
            sel_region = st.selectbox(
                "Drill into region",
                options=reg_opts,
                index=reg_opts.index(cur_reg_f_val) if cur_reg_f_val in reg_opts else 0,
                key="reg_drill",
            )
        grp_opts = ["All"] + initial_data.get("available_groups", [])
        cur_grp = initial_data.get("selected_group_filter", "All")
        with f3:
            sel_group = st.selectbox(
                "Taxonomic group",
                options=grp_opts,
                index=grp_opts.index(cur_grp) if cur_grp in grp_opts else 0,
                key="reg_taxon_grp",
            )
        ff_info = initial_data.get("forest_filter", {})
        with f4:
            forest_only = st.toggle(
                "Forest habitat only",
                value=bool(ff_info.get("applied", False)),
                disabled=not ff_info.get("available", False),
                help=ff_info.get("notice", ""),
                key="reg_forest_only",
            )

    # Re-query only when user selections differ from cached payload
    need_refresh = (
        sel_reg_col != initial_data.get("region_col")
        or (sel_region != "All" and sel_region != initial_data.get("selected_region_filter"))
        or (sel_region == "All" and initial_data.get("selected_region_filter") != "All regions")
        or sel_group != initial_data.get("selected_group_filter")
        or bool(forest_only) != bool(ff_info.get("applied", False))
    )
    if need_refresh:
        params: dict[str, Any] = {
            "region_col": sel_reg_col,
            "forest_only": bool(forest_only),
        }
        if sel_region != "All":
            params["region_filter"] = sel_region
        if sel_group != "All":
            params["kingdom_filter"] = sel_group
        with st.spinner("Updating regional view..."):
            refreshed = api_get("/analysis/regional-dashboard", params=params)
            if refreshed:
                st.session_state["last_regional"] = refreshed
                initial_data = refreshed

    if not initial_data.get("supported"):
        st.warning(
            initial_data.get("reason", "No records match the selected filters."),
            title="Empty filter result",
        )
        return

    data = initial_data
    ff = data["forest_filter"]
    if not ff["available"]:
        st.info(
            ff["notice"],
            title="Habitat / forest-cover limitation",
            icon=":material/forest:",
        )
    elif ff["applied"]:
        st.success(
            f"Filtered to {data['kpis']['total_records']:,} record(s) where `{ff['column']}` matches `forest`.",
            title="Forest habitat filter active",
            icon=":material/forest:",
        )

    # KPI Row (consistent structure across all metrics)
    kpis = data["kpis"]
    with st.container(horizontal=True):
        st.metric(
            "Regions covered",
            f"{kpis['regions_count']:,}",
            border=True,
            help=f"Distinct values in '{data['region_col']}'.",
        )
        st.metric(
            "Total records",
            f"{kpis['total_records']:,}",
            border=True,
            help=f"Date span: {data['date_span']}.",
        )
        st.metric(
            "Species richness",
            f"{kpis['species_richness']:,}",
            border=True,
            help="Distinct species recorded in current filter scope.",
        )
        st.metric(
            "Low-record species (≤2)",
            f"{kpis['low_record_species']:,} ({kpis['low_record_pct']}%)",
            border=True,
            help="Species with 1–2 records in this sample; may be rare or under-surveyed.",
        )
        st.metric(
            "Avg quality issues",
            "N/A" if kpis["avg_issues"] is None else f"{kpis['avg_issues']:.2f}",
            border=True,
            help="Mean number of dataset quality issue flags per record (when column exists).",
        )

    st.caption(
        f"**Observation span:** {data['date_span']}  |  "
        f"**Decline screening available:** {'Yes (multi-period)' if data['can_check_decline'] else 'No (single snapshot — cannot infer population decline)'}  |  "
        f"**Active scope:** {data['selected_region_filter']} · {data['selected_group_filter']}"
        + (" · cached" if data.get("from_cache") else "")
    )

    reg_df = pd.DataFrame(data["region_summary"])
    tier_colors = {
        "High review priority": "#DC2626",
        "Moderate review priority": "#D97706",
        "Lower review priority": "#0F766E",
    }

    # Row 1: Geographic distribution map + Regional priority ranking bar chart
    left, right = st.columns([1.25, 1])
    with left.card(
        "Geographic observation map",
        icon=":material/map:",
        caption=f"Sampled points colored by regional review tier ({len(data['map_points']):,} shown)",
    ):
        if data.get("has_map"):
            map_df = pd.DataFrame(data["map_points"])
            fig_map = px.scatter_geo(
                map_df,
                lat="lat",
                lon="lon",
                color="priority_tier",
                color_discrete_map=tier_colors,
                hover_name="species",
                hover_data={"region": True, "taxon_group": True, "n_issues": True, "lat": True, "lon": True},
                projection="natural earth",
                category_orders={"priority_tier": ["High review priority", "Moderate review priority", "Lower review priority"]},
                labels={"priority_tier": "Review tier"},
            )
            fig_map.update_traces(marker=dict(size=5, opacity=0.72))
            fig_map.update_geos(
                showcountries=True,
                countrycolor="#CBD5E1",
                showland=True,
                landcolor="#F1F5F9",
                showocean=True,
                oceancolor="#E0F2FE",
                showframe=False,
            )
            fig_map.update_layout(
                height=390,
                margin=dict(l=0, r=0, t=10, b=10),
                legend=dict(orientation="h", yanchor="bottom", y=-0.12, xanchor="center", x=0.5),
            )
            st.plotly_chart(
                fig_map,
                width="stretch",
                alt="Global scatter map of species observations colored by regional monitoring priority tier",
            )
        else:
            st.info("Map unavailable: no populated latitude and longitude columns are mapped.", title="Coordinates missing")

    with right.card(
        "Monitoring priority index by region",
        icon=":material/bar_chart:",
        caption="Exploratory 0–100 screening score (not IUCN status)",
    ):
        top_reg_chart = reg_df.head(12).sort_values("priority_index", ascending=True)
        fig_bar = px.bar(
            top_reg_chart,
            x="priority_index",
            y="region",
            color="priority_tier",
            orientation="h",
            text="priority_index",
            color_discrete_map=tier_colors,
            hover_data=["records", "species_richness", "low_record_species", "avg_issues"],
            labels={
                "priority_index": "Priority index (0–100)",
                "region": data["region_col"],
                "priority_tier": "Review tier",
            },
        )
        fig_bar.update_traces(texttemplate="%{text:.1f}", textposition="outside")
        fig_bar.update_layout(
            height=390,
            xaxis=dict(range=[0, 108]),
            margin=dict(l=0, r=20, t=10, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=-0.16, xanchor="center", x=0.5),
        )
        st.plotly_chart(
            fig_bar,
            width="stretch",
            alt="Horizontal bar chart comparing regions by exploratory monitoring priority index from 0 to 100",
        )

    # Row 2: Taxonomic group mix + Regional executive table
    r2_l, r2_r = st.columns([1, 1.35])
    with r2_l.card(
        "Taxonomic coverage by region",
        icon=":material/category:",
        caption=f"Record share across {data.get('group_col') or 'groups'}",
    ):
        rg_list = data.get("region_group_matrix", [])
        if rg_list:
            rg_df = pd.DataFrame(rg_list)
            fig_rg = px.bar(
                rg_df,
                x="records",
                y="region",
                color="taxon_group",
                orientation="h",
                barmode="stack",
                labels={"records": "Records", "region": data["region_col"], "taxon_group": data.get("group_col") or "Group"},
                color_discrete_sequence=px.colors.qualitative.Safe,
            )
            fig_rg.update_layout(
                height=340,
                margin=dict(l=0, r=10, t=10, b=10),
                legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.5),
            )
            st.plotly_chart(
                fig_rg,
                width="stretch",
                alt="Stacked bar chart showing record counts by taxonomic group across regions",
            )
        else:
            st.info("No taxonomic group column is available for regional breakdown.")

    with r2_r.card(
        "Regional comparison scorecard",
        icon=":material/table_chart:",
        caption="Sorted by exploratory monitoring priority index",
    ):
        display_reg = reg_df[
            [
                c
                for c in [
                    "region",
                    "priority_index",
                    "priority_tier",
                    "records",
                    "species_richness",
                    "low_record_species",
                    "low_record_pct",
                    "avg_issues",
                    "decline_signal_species",
                    "flagged_anomalies",
                ]
                if c in reg_df.columns and reg_df[c].notna().any()
            ]
        ].copy()
        st.dataframe(
            display_reg,
            hide_index=True,
            height=340,
            width="stretch",
            alt="Regional comparison scorecard with monitoring priority index, species richness, and data-quality metrics",
            column_config={
                "region": st.column_config.TextColumn("Region"),
                "priority_index": st.column_config.ProgressColumn(
                    "Priority index",
                    help="Exploratory 0–100 screening score — not IUCN Red List status.",
                    min_value=0,
                    max_value=100,
                    format="%.1f",
                ),
                "priority_tier": st.column_config.TextColumn("Review tier"),
                "records": st.column_config.NumberColumn("Records", format="%d"),
                "species_richness": st.column_config.NumberColumn("Species", format="%d"),
                "low_record_species": st.column_config.NumberColumn("Low-rec (≤2)", format="%d"),
                "low_record_pct": st.column_config.NumberColumn("Low-rec %", format="%.1f%%"),
                "avg_issues": st.column_config.NumberColumn("Avg issues", format="%.2f"),
                "decline_signal_species": st.column_config.NumberColumn("Decline signals", format="%d"),
                "flagged_anomalies": st.column_config.NumberColumn("Unusual rows", format="%d"),
            },
        )

    # Row 3: Priority species drill-down table
    with st.card(
        f"Priority species for review — {data['selected_region_filter']}",
        icon=":material/biotech:",
        caption="Top 50 species prioritized by possible decline signal (when available), low record count, and issue flags",
    ) as sp_card:
        sp_rows = data.get("priority_species", [])
        if sp_rows:
            sp_df = pd.DataFrame(sp_rows)
            sp_card.header_extras.download_button(
                "Export CSV",
                data=_df_to_csv_bytes(sp_df),
                file_name="regional_priority_species.csv",
                mime="text/csv",
                icon=":material/download:",
            )
            st.dataframe(
                sp_df,
                hide_index=True,
                height=340,
                width="stretch",
                alt="Priority species table listing taxa needing follow-up verification and recommended monitoring actions",
                column_config={
                    "species": st.column_config.TextColumn("Species"),
                    "region": st.column_config.TextColumn("Region"),
                    "taxon_group": st.column_config.TextColumn("Group"),
                    "taxon_class": st.column_config.TextColumn("Class"),
                    "records": st.column_config.NumberColumn("Records", format="%d"),
                    "avg_issues": st.column_config.NumberColumn("Avg issues", format="%.2f"),
                    "screening_status": st.column_config.TextColumn("Screening status"),
                    "recommended_action": st.column_config.TextColumn("Recommended follow-up"),
                },
            )
        else:
            st.info("No species column is mapped for species-level prioritization.")

    # Row 4: Executive recommendations & exportable brief
    with st.card(
        "Executive monitoring recommendations",
        icon=":material/assignment:",
        caption="Cautious, data-linked actions — separate from observed counts above",
    ) as rec_card:
        recs = data.get("recommendations", [])
        md_lines = [
            "# Regional Biodiversity Monitoring Executive Report",
            "",
        ]
        if data.get("is_synthetic_demo"):
            md_lines.extend(["> **WARNING: SYNTHETIC DEMO DATA ONLY — NOT REAL OBSERVATIONS.**", ""])
        md_lines.extend(
            [
                f"- **Scope:** {data['selected_region_filter']} | Group: {data['selected_group_filter']} | Forest filter: {'On' if ff['applied'] else 'Off'}",
                f"- **Date span:** {data['date_span']} | Decline screening: {'Available' if data['can_check_decline'] else 'Unavailable (single snapshot)'}",
                f"- **Records:** {kpis['total_records']:,} | **Species richness:** {kpis['species_richness']:,} | **Low-record species (≤2):** {kpis['low_record_species']:,} ({kpis['low_record_pct']}%)",
                "",
                "## Regional Priority Scorecard",
                "",
                "| Region | Priority Index | Tier | Records | Species | Low-rec (≤2) | Avg Issues |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for rr in data["region_summary"][:15]:
            md_lines.append(
                f"| {rr['region']} | {rr['priority_index']:.1f} | {rr['priority_tier']} | {rr['records']:,} | {rr['species_richness']:,} | {rr['low_record_species']:,} | {rr['avg_issues']} |"
            )
        md_lines.extend(["", "## Executive Recommendations"])
        for rc in recs:
            md_lines.append(f"- **{rc['priority']} ({rc['target']}):** {rc['action']}")
        md_lines.extend(["", "## Methodology & Limitations", f"- {data['index_methodology']}", f"- {data['disclaimer']}"])

        rec_card.header_extras.download_button(
            "Download Report (MD)",
            data="\n".join(md_lines).encode("utf-8"),
            file_name="regional_monitoring_executive_report.md",
            mime="text/markdown",
            icon=":material/description:",
        )

        if recs:
            st.dataframe(
                pd.DataFrame(recs),
                hide_index=True,
                width="stretch",
                alt="Executive monitoring and conservation recommendations grouped by priority level",
                column_config={
                    "priority": st.column_config.TextColumn("Priority"),
                    "target": st.column_config.TextColumn("Target scope"),
                    "action": st.column_config.TextColumn("Suggested action"),
                },
            )

    st.warning(
        f"**Methodology:** {data['index_methodology']}\n\n{data['disclaimer']}",
        title="Exploratory screening index — not IUCN Red List vulnerability status",
        icon=":material/info:",
    )


# ---------------------------------------------------------------------------
# Page 1: Simple Plain-English Summary (accessible non-technical view)
# ---------------------------------------------------------------------------


def page_simple_summary(summary: dict[str, Any]) -> None:
    st.header("Simple Conservation Summary")
    _show_demo_banner_if_needed(summary)

    # Fetch automatically on load / after refresh
    c_btn1, c_btn2 = st.columns([2, 3])
    with c_btn1:
        run_quick = st.button(
            "Refresh Summary + Run Unusual-Record Check",
            type="primary",
            width="stretch",
        )
    if run_quick:
        with st.spinner("Checking unusual observations and building simple summary..."):
            if summary["analysis_readiness"]["anomalies"]["supported"]:
                anom = api_post(
                    "/analysis/anomalies",
                    json_body={"contamination": 0.05, "random_state": DEFAULT_RANDOM_SEED},
                )
                if anom:
                    st.session_state["last_anomalies"] = anom
            res = api_get("/analysis/simple-summary")
            if res:
                st.session_state["last_simple"] = res

    res = st.session_state.get("last_simple")
    if res is None:
        with st.spinner("Preparing simple summary..."):
            res = api_get("/analysis/simple-summary")
            if res:
                st.session_state["last_simple"] = res

    if not res:
        st.info("Could not load summary. Make sure the FastAPI backend is running.")
        return

    st.info(res["headline"])

    qs = res["quick_stats"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Records", f"{qs['total_records']:,}")
    m2.metric("Species Found", "N/A" if qs["species_count"] is None else f"{qs['species_count']:,}")
    m3.metric("Locations", "N/A" if qs["location_count"] is None else f"{qs['location_count']:,}")
    m4.metric("Can Check Decline?", "Yes (screening)" if qs["can_check_decline"] else "Not yet")
    st.caption(f"**Date range:** {qs['date_span']}  |  **Decline check:** {qs['decline_check_message']}")

    st.divider()
    st.subheader("1. Species That May Need Help or Closer Checking")
    sp_list = res.get("species_needing_attention", [])
    if sp_list:
        sp_df = pd.DataFrame(sp_list).rename(
            columns={
                "species": "Species",
                "status_label": "Why Check",
                "observed_evidence": "What the Data Shows",
                "suggested_action": "What to Do Next",
            }
        )
        st.dataframe(sp_df, width="stretch", hide_index=True)
    else:
        st.write("No species met priority flags yet. Run Anomaly Detection or load repeated multi-period observations.")

    st.divider()
    st.subheader("2. Places to Check First")
    loc_list = res.get("locations_to_check", [])
    if loc_list:
        loc_df = pd.DataFrame(loc_list).rename(
            columns={
                "location": "Location",
                "status_label": "Why Check",
                "observed_evidence": "What the Data Shows",
            }
        )
        st.dataframe(loc_df, width="stretch", hide_index=True)
    else:
        st.write("No specific locations flagged yet.")

    st.divider()
    st.subheader("3. Simple Steps to Help Protect & Improve the Environment")
    for act in res.get("environment_actions", []):
        st.markdown(f"**{act['area']}**\n- **Action:** {act['action']}\n- *Why:* {act['why']}")

    st.divider()
    st.subheader("4. Please Keep in Mind")
    for lim in res.get("limitations_simple", []):
        st.warning(lim)

    # Downloadable plain-English Markdown report
    md_lines = [
        "# Simple Species Monitoring & Environment Action Summary",
        "",
    ]
    if res.get("is_synthetic_demo"):
        md_lines.extend(["> **WARNING: SYNTHETIC DEMO DATA ONLY — NOT REAL OBSERVATIONS.**", ""])
    md_lines.extend(
        [
            res["headline"],
            "",
            f"- Records: {qs['total_records']:,}",
            f"- Species: {qs['species_count']}",
            f"- Locations: {qs['location_count']}",
            f"- Date range: {qs['date_span']}",
            f"- Can check decline: {qs['decline_check_message']}",
            "",
            "## 1. Species That May Need Help or Closer Checking",
        ]
    )
    for item in sp_list:
        md_lines.append(
            f"- **{item['species']}** ({item['status_label']}): {item['observed_evidence']} Next step: {item['suggested_action']}"
        )
    md_lines.extend(["", "## 2. Places to Check First"])
    for item in loc_list:
        md_lines.append(
            f"- **{item['location']}** ({item['status_label']}): {item['observed_evidence']}"
        )
    md_lines.extend(["", "## 3. Simple Steps to Help Protect & Improve the Environment"])
    for act in res.get("environment_actions", []):
        md_lines.append(f"- **{act['area']}:** {act['action']} (*Why:* {act['why']})")
    md_lines.extend(["", "## 4. Important Reminders"])
    for lim in res.get("limitations_simple", []):
        md_lines.append(f"- {lim}")

    st.download_button(
        "Download Simple Summary (Markdown)",
        data="\n".join(md_lines).encode("utf-8"),
        file_name="simple_conservation_summary.md",
        mime="text/markdown",
    )


# ---------------------------------------------------------------------------
# Page 1: Overview & column mapping
# ---------------------------------------------------------------------------


def page_overview(summary: dict[str, Any]) -> None:
    st.header("Dataset Overview & Column Mapping")
    _show_demo_banner_if_needed(summary)

    meta = summary["metadata"]
    readiness = summary["analysis_readiness"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{meta['row_count']:,}")
    c2.metric("Columns", f"{meta['column_count']}")
    c3.metric("Exact Duplicates", f"{summary['exact_duplicate_rows']:,}")
    key_dupes = summary.get("species_date_location_duplicates")
    c4.metric(
        "Species-Date-Location Dupes",
        "N/A" if key_dupes is None else f"{key_dupes:,}",
    )

    for notice in summary.get("notices", []):
        if "SYNTHETIC DEMO" not in notice:
            st.info(notice)

    st.subheader("Analysis Readiness")
    ready_rows = []
    friendly = {
        "kmeans": "K-means Clustering",
        "pca": "PCA (2D Variance Projection)",
        "tsne": "t-SNE (Exploratory 2D)",
        "apriori": "Apriori Associations",
        "anomalies": "Anomaly Detection (Isolation Forest)",
        "decline_screening": "Possible Decline Screening",
    }
    for key, label in friendly.items():
        r = readiness.get(key, {})
        ready_rows.append(
            {
                "Analysis": label,
                "Status": "Supported" if r.get("supported") else "Disabled / Unavailable",
                "Details": r.get("reason", ""),
                "Warnings": " | ".join(r.get("warnings", [])) or "—",
            }
        )
    st.dataframe(pd.DataFrame(ready_rows), width="stretch", hide_index=True)

    st.subheader("Column Role Mapping")
    st.caption(
        "The backend proposes initial mappings dynamically from column names and types. "
        "Review and override any role below—no schema is hard-coded."
    )
    all_cols = summary["all_columns"]
    num_cols = summary["numeric_columns"]
    opt_cols = ["(None)"] + all_cols
    opt_num = ["(None)"] + num_cols
    cur_map = summary["mapping"]

    def _idx(options: list[str], val: str | None) -> int:
        return options.index(val) if val in options else 0

    with st.form("mapping_form"):
        mc1, mc2, mc3 = st.columns(3)
        with mc1:
            species_col = st.selectbox("Species / Taxon", opt_cols, index=_idx(opt_cols, cur_map.get("species_col")))
            date_col = st.selectbox("Date / Year", opt_cols, index=_idx(opt_cols, cur_map.get("date_col")))
            location_col = st.selectbox("Location / Site", opt_cols, index=_idx(opt_cols, cur_map.get("location_col")))
        with mc2:
            count_col = st.selectbox("Count / Abundance (numeric)", opt_num, index=_idx(opt_num, cur_map.get("count_col")))
            effort_col = st.selectbox("Survey Effort (numeric)", opt_num, index=_idx(opt_num, cur_map.get("effort_col")))
            category_col = st.selectbox("Taxon Group / Category", opt_cols, index=_idx(opt_cols, cur_map.get("category_col")))
        with mc3:
            lat_col = st.selectbox("Latitude (numeric)", opt_num, index=_idx(opt_num, cur_map.get("lat_col")))
            lon_col = st.selectbox("Longitude (numeric)", opt_num, index=_idx(opt_num, cur_map.get("lon_col")))

        habitat_cols = st.multiselect(
            "Habitat / Environmental Indicator Columns",
            options=all_cols,
            default=[c for c in cur_map.get("habitat_cols", []) if c in all_cols],
        )
        water_cols = st.multiselect(
            "Water-related Environmental Indicator Columns (NOT pass/fail targets)",
            options=all_cols,
            default=[c for c in cur_map.get("water_indicator_cols", []) if c in all_cols],
        )
        numeric_feature_cols = st.multiselect(
            "Numeric Features for Unsupervised ML",
            options=num_cols,
            default=[c for c in cur_map.get("numeric_feature_cols", []) if c in num_cols],
        )
        categorical_feature_cols = st.multiselect(
            "Categorical Features for Clustering (low cardinality)",
            options=all_cols,
            default=[c for c in cur_map.get("categorical_feature_cols", []) if c in all_cols],
        )

        submitted = st.form_submit_button("Save Column Mapping & Refresh Readiness", type="primary")
        if submitted:
            payload = {
                "species_col": None if species_col == "(None)" else species_col,
                "date_col": None if date_col == "(None)" else date_col,
                "location_col": None if location_col == "(None)" else location_col,
                "count_col": None if count_col == "(None)" else count_col,
                "effort_col": None if effort_col == "(None)" else effort_col,
                "category_col": None if category_col == "(None)" else category_col,
                "lat_col": None if lat_col == "(None)" else lat_col,
                "lon_col": None if lon_col == "(None)" else lon_col,
                "habitat_cols": habitat_cols,
                "water_indicator_cols": water_cols,
                "numeric_feature_cols": numeric_feature_cols,
                "categorical_feature_cols": categorical_feature_cols,
            }
            updated = api_post("/dataset/mapping", json_body=payload)
            if updated:
                st.session_state["dataset_summary"] = updated
                _clear_ui_analysis_state()
                st.success("Column mapping updated.")
                st.rerun()

    st.subheader("Columns & Missing Values")
    col_df = pd.DataFrame(summary["columns"])
    st.dataframe(col_df, width="stretch", hide_index=True)

    missing_nonzero = col_df[col_df["missing_count"] > 0]
    if not missing_nonzero.empty:
        fig_miss = px.bar(
            missing_nonzero.sort_values("missing_pct", ascending=True),
            x="missing_pct",
            y="name",
            orientation="h",
            title="Missing Values by Column (%)",
            labels={"missing_pct": "Missing (%)", "name": "Column"},
            color_discrete_sequence=["#0F766E"],
        )
        fig_miss.update_layout(height=max(260, 26 * len(missing_nonzero)))
        st.plotly_chart(fig_miss, width="stretch")

    if summary.get("date_coverage"):
        dc = summary["date_coverage"]
        st.caption(
            f"Date coverage (`{dc['column']}`): **{dc['min_date']}** to **{dc['max_date']}** | "
            f"Valid: {dc['valid_count']:,} | Missing/invalid: {dc['invalid_or_missing_count']:,} | "
            f"Year-only: {dc['year_only']}"
        )

    st.subheader("Preview (first 25 rows)")
    st.dataframe(pd.DataFrame(summary["preview"]), width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Page 2: K-means Clustering
# ---------------------------------------------------------------------------


def page_kmeans(summary: dict[str, Any]) -> None:
    st.header("K-means Clustering")
    _show_demo_banner_if_needed(summary)
    ready = summary["analysis_readiness"]["kmeans"]
    if not ready["supported"]:
        st.warning(f"K-means clustering is unavailable: {ready['reason']}")
        return

    cur_map = summary["mapping"]
    num_opts = summary["numeric_columns"]
    all_opts = summary["all_columns"]

    with st.expander("Clustering Controls", expanded=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            unit_options = ["observations"]
            if cur_map.get("location_col"):
                unit_options.append("locations")
            if cur_map.get("date_col"):
                unit_options.append("time_periods")
            unit = st.selectbox("Clustering unit", unit_options)
            period_freq = st.selectbox(
                "Period granularity (for time_periods)", ["M", "Q", "Y"], index=0
            )
        with c2:
            n_clusters = st.slider("Number of clusters (k)", min_value=2, max_value=12, value=3)
            compare_range = st.slider("Compare k range (elbow & silhouette)", 2, 12, (2, 6))
        with c3:
            seed = st.number_input("Random seed", min_value=0, max_value=99999, value=DEFAULT_RANDOM_SEED)
            max_rows = st.number_input("Max rows sampled", min_value=100, max_value=100000, value=15000, step=500)

        sel_num = st.multiselect(
            "Numeric features (scaled with StandardScaler)",
            options=num_opts,
            default=[c for c in cur_map.get("numeric_feature_cols", []) if c in num_opts],
        )
        sel_cat = st.multiselect(
            "Categorical features (one-hot encoded, observation-level only)",
            options=all_opts,
            default=[c for c in cur_map.get("categorical_feature_cols", []) if c in all_opts],
            disabled=(unit != "observations"),
        )

        if st.button("Run K-means Clustering", type="primary"):
            with st.spinner("Running K-means clustering..."):
                res = api_post(
                    "/analysis/cluster",
                    json_body={
                        "numeric_cols": sel_num,
                        "categorical_cols": sel_cat if unit == "observations" else [],
                        "n_clusters": int(n_clusters),
                        "k_min": int(compare_range[0]),
                        "k_max": int(compare_range[1]),
                        "unit": unit,
                        "period_freq": period_freq,
                        "max_rows": int(max_rows),
                        "random_state": int(seed),
                    },
                )
            if res:
                st.session_state["last_kmeans"] = res

    res = st.session_state.get("last_kmeans")
    if not res:
        st.info("Configure options above and click **Run K-means Clustering**.")
        return

    _show_limit_note(res["interpretation_note"])
    if res.get("from_cache"):
        st.caption("Served from backend cache (no redundant retraining).")
    for n in res.get("notes", []):
        st.info(n)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Rows / Units Clustered", f"{res['n_rows_clustered']:,}")
    m2.metric("Selected k", f"{res['n_clusters']}")
    m3.metric("Inertia", f"{res['inertia']:,.2f}")
    m4.metric("Silhouette Score", "N/A" if res["silhouette_score"] is None else f"{res['silhouette_score']:.3f}")

    # Elbow & silhouette comparison
    if res.get("k_comparison"):
        kc_df = pd.DataFrame(res["k_comparison"])
        col_l, col_r = st.columns(2)
        with col_l:
            fig_el = px.line(
                kc_df, x="k", y="inertia", markers=True,
                title="Elbow Curve (Inertia vs. k)",
                color_discrete_sequence=["#0F766E"],
            )
            st.plotly_chart(fig_el, width="stretch")
        with col_r:
            if kc_df["silhouette_score"].notna().any():
                fig_sil = px.line(
                    kc_df, x="k", y="silhouette_score", markers=True,
                    title="Silhouette Score vs. k",
                    color_discrete_sequence=["#D97706"],
                )
                st.plotly_chart(fig_sil, width="stretch")

    # 2D scatter via PCA projection
    pts_df = pd.DataFrame(res["plot_points"])
    if not pts_df.empty:
        pts_df["cluster_str"] = "Cluster " + pts_df["cluster"].astype(str)
        var_ex = res.get("plot_variance_explained_pct", [0, 0])
        hover_cols = [c for c in pts_df.columns if c not in {"pc1", "pc2", "cluster", "cluster_str"}]
        fig_sc = px.scatter(
            pts_df,
            x="pc1",
            y="pc2",
            color="cluster_str",
            hover_data=hover_cols[:6],
            title=f"Clusters Projected on 2D PCA Axes (PC1: {var_ex[0]}%, PC2: {var_ex[1]}%)",
            labels={"pc1": f"PC1 ({var_ex[0]}% var.)", "pc2": f"PC2 ({var_ex[1]}% var.)", "cluster_str": "Cluster"},
            color_discrete_sequence=px.colors.qualitative.Safe,
        )
        fig_sc.update_layout(height=480)
        st.plotly_chart(fig_sc, width="stretch")

    # Cluster profiles
    st.subheader("Cluster Summary Profiles (Original Unscaled Units)")
    prof_rows = []
    for p in res.get("cluster_profiles", []):
        row = {"Cluster": p["cluster"], "Count": p["count"], "Share (%)": p["share_pct"]}
        for feat, val in p.get("numeric_medians", {}).items():
            row[f"{feat} (median)"] = val
        for cat_col, top_list in p.get("top_categories", {}).items():
            row[f"Top {cat_col}"] = ", ".join(f"{t['value']} ({t['count']})" for t in top_list[:2])
        prof_rows.append(row)
    st.dataframe(pd.DataFrame(prof_rows), width="stretch", hide_index=True)

    if res.get("dropped_cols"):
        st.caption(f"Dropped features: {res['dropped_cols']}")
    if res.get("imputed_counts"):
        st.caption(f"Median/missing imputations applied: {res['imputed_counts']}")

    dl_df = pd.DataFrame(res.get("assignments_full", []))
    if not dl_df.empty:
        st.download_button(
            "Download Cluster Assignments (CSV)",
            data=_df_to_csv_bytes(dl_df),
            file_name="kmeans_cluster_assignments.csv",
            mime="text/csv",
        )


# ---------------------------------------------------------------------------
# Page 3: PCA
# ---------------------------------------------------------------------------


def page_pca(summary: dict[str, Any]) -> None:
    st.header("Principal Component Analysis (PCA)")
    _show_demo_banner_if_needed(summary)
    ready = summary["analysis_readiness"]["pca"]
    if not ready["supported"]:
        st.warning(f"PCA is unavailable: {ready['reason']}")
        return

    cur_map = summary["mapping"]
    num_opts = summary["numeric_columns"]
    color_opts = ["(None)"] + summary["all_columns"]
    default_color = cur_map.get("location_col") or cur_map.get("species_col") or "(None)"

    with st.expander("PCA Controls", expanded=True):
        sel_num = st.multiselect(
            "Numeric features (scaled before PCA)",
            options=num_opts,
            default=[c for c in cur_map.get("numeric_feature_cols", []) if c in num_opts],
        )
        c1, c2 = st.columns(2)
        with c1:
            color_choice = st.selectbox(
                "Color points by column",
                options=color_opts,
                index=color_opts.index(default_color) if default_color in color_opts else 0,
            )
        with c2:
            seed = st.number_input("Random seed", min_value=0, max_value=99999, value=DEFAULT_RANDOM_SEED, key="pca_seed")

        if st.button("Run PCA", type="primary"):
            with st.spinner("Computing PCA..."):
                res = api_post(
                    "/analysis/pca",
                    json_body={
                        "numeric_cols": sel_num,
                        "color_col": None if color_choice == "(None)" else color_choice,
                        "random_state": int(seed),
                    },
                )
            if res:
                st.session_state["last_pca"] = res

    res = st.session_state.get("last_pca")
    if not res:
        st.info("Select scaled numeric features and click **Run PCA**.")
        return

    _show_limit_note(res["interpretation_note"])
    if res.get("from_cache"):
        st.caption("Served from backend cache.")
    for n in res.get("notes", []):
        st.info(n)

    m1, m2, m3 = st.columns(3)
    m1.metric("Rows Analyzed", f"{res['n_rows']:,}")
    m2.metric("Components Computed", f"{res['n_components']}")
    m3.metric("PC1 + PC2 Explained Variance", f"{res['pc1_pc2_variance_pct']}%")

    col_l, col_r = st.columns([3, 2])
    with col_l:
        pts_df = pd.DataFrame(res["points"])
        pc1_v = res["components_summary"][0]["explained_variance_pct"]
        pc2_v = res["components_summary"][1]["explained_variance_pct"]
        fig_sc = px.scatter(
            pts_df,
            x="PC1",
            y="PC2",
            color="color_label" if "color_label" in pts_df.columns else None,
            hover_data=[c for c in pts_df.columns if c not in {"PC1", "PC2"}][:5],
            title="2D PCA Projection",
            labels={"PC1": f"PC1 ({pc1_v}% var.)", "PC2": f"PC2 ({pc2_v}% var.)", "color_label": res.get("color_col") or ""},
            color_discrete_sequence=px.colors.qualitative.Safe,
        )
        fig_sc.update_layout(height=460)
        st.plotly_chart(fig_sc, width="stretch")
    with col_r:
        comp_df = pd.DataFrame(res["components_summary"])
        fig_var = go.Figure()
        fig_var.add_bar(x=comp_df["component"], y=comp_df["explained_variance_pct"], name="Individual %", marker_color="#0F766E")
        fig_var.add_scatter(x=comp_df["component"], y=comp_df["cumulative_variance_pct"], mode="lines+markers", name="Cumulative %", line_color="#D97706")
        fig_var.update_layout(title="Explained Variance by Component (%)", yaxis_title="Variance (%)", height=460)
        st.plotly_chart(fig_var, width="stretch")

    st.subheader("Feature Loadings")
    load_df = pd.DataFrame(res["loadings"])
    st.dataframe(load_df, width="stretch", hide_index=True)

    st.download_button(
        "Download PCA Coordinates (CSV)",
        data=_df_to_csv_bytes(pd.DataFrame(res["points"])),
        file_name="pca_coordinates.csv",
        mime="text/csv",
    )


# ---------------------------------------------------------------------------
# Page 4: t-SNE
# ---------------------------------------------------------------------------


def page_tsne(summary: dict[str, Any]) -> None:
    st.header("t-SNE Exploratory Visualization")
    _show_demo_banner_if_needed(summary)
    ready = summary["analysis_readiness"]["tsne"]
    if not ready["supported"]:
        st.warning(f"t-SNE is unavailable: {ready['reason']}")
        return

    cur_map = summary["mapping"]
    num_opts = summary["numeric_columns"]
    color_opts = ["(None)"] + summary["all_columns"]
    default_color = cur_map.get("location_col") or cur_map.get("species_col") or "(None)"

    with st.expander("t-SNE Controls", expanded=True):
        sel_num = st.multiselect(
            "Numeric features (scaled before t-SNE)",
            options=num_opts,
            default=[c for c in cur_map.get("numeric_feature_cols", []) if c in num_opts],
            key="tsne_num",
        )
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            perplexity = st.slider("Perplexity", 2.0, 50.0, 30.0, step=1.0)
        with c2:
            max_rows = st.number_input("Max sample rows", 10, 5000, 1500, step=100)
        with c3:
            color_choice = st.selectbox(
                "Color points by",
                options=color_opts,
                index=color_opts.index(default_color) if default_color in color_opts else 0,
                key="tsne_color",
            )
        with c4:
            seed = st.number_input("Random seed", 0, 99999, DEFAULT_RANDOM_SEED, key="tsne_seed")

        if st.button("Run t-SNE", type="primary"):
            with st.spinner("Computing 2D t-SNE embedding..."):
                res = api_post(
                    "/analysis/tsne",
                    json_body={
                        "numeric_cols": sel_num,
                        "perplexity": float(perplexity),
                        "max_rows": int(max_rows),
                        "color_col": None if color_choice == "(None)" else color_choice,
                        "random_state": int(seed),
                    },
                    timeout=180,
                )
            if res:
                st.session_state["last_tsne"] = res

    res = st.session_state.get("last_tsne")
    if not res:
        st.info("Configure options above and click **Run t-SNE**.")
        return

    if not res.get("supported"):
        st.warning(res.get("reason", "t-SNE could not run."))
        return

    _show_limit_note(res["interpretation_note"])
    if res.get("from_cache"):
        st.caption("Served from backend cache.")
    for n in res.get("notes", []):
        st.info(n)

    pts_df = pd.DataFrame(res["points"])
    fig = px.scatter(
        pts_df,
        x="tsne_1",
        y="tsne_2",
        color="color_label" if "color_label" in pts_df.columns else None,
        hover_data=[c for c in pts_df.columns if c not in {"tsne_1", "tsne_2"}][:5],
        title=f"2D t-SNE Exploration (n={res['n_rows']:,}, perplexity={res['perplexity_used']})",
        labels={"tsne_1": "t-SNE Dim 1", "tsne_2": "t-SNE Dim 2", "color_label": res.get("color_col") or ""},
        color_discrete_sequence=px.colors.qualitative.Safe,
    )
    fig.update_layout(height=500)
    st.plotly_chart(fig, width="stretch")

    st.download_button(
        "Download t-SNE Coordinates (CSV)",
        data=_df_to_csv_bytes(pts_df),
        file_name="tsne_coordinates.csv",
        mime="text/csv",
    )


# ---------------------------------------------------------------------------
# Page 5: Apriori Association Analysis
# ---------------------------------------------------------------------------


def page_apriori(summary: dict[str, Any]) -> None:
    st.header("Apriori Association Analysis")
    _show_demo_banner_if_needed(summary)
    ready = summary["analysis_readiness"]["apriori"]
    if not ready["supported"]:
        st.warning(
            f"Apriori association analysis is disabled for this dataset: {ready['reason']}"
        )
        return

    with st.expander("Association Mining Controls", expanded=True):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            tx_mode = st.selectbox(
                "Transaction definition",
                options=["location_month", "location_quarter", "location_year", "location_date", "location"],
                format_func=lambda m: {
                    "location_month": "Same site & month",
                    "location_quarter": "Same site & quarter",
                    "location_year": "Same site & year",
                    "location_date": "Same site & exact date",
                    "location": "Same site (all dates)",
                }[m],
            )
        with c2:
            min_support = st.slider("Min support", 0.02, 0.80, 0.15, step=0.01)
        with c3:
            min_confidence = st.slider("Min confidence", 0.10, 1.00, 0.50, step=0.05)
        with c4:
            min_lift = st.slider("Min lift", 0.5, 5.0, 1.0, step=0.1)

        if st.button("Run Apriori Analysis", type="primary"):
            with st.spinner("Mining frequent itemsets and association rules..."):
                res = api_post(
                    "/analysis/apriori",
                    json_body={
                        "transaction_mode": tx_mode,
                        "min_support": float(min_support),
                        "min_confidence": float(min_confidence),
                        "min_lift": float(min_lift),
                    },
                )
            if res:
                st.session_state["last_apriori"] = res

    res = st.session_state.get("last_apriori")
    if not res:
        st.info("Configure transaction grouping and thresholds, then click **Run Apriori Analysis**.")
        return

    if not res.get("supported"):
        st.warning(res.get("reason", "Apriori could not run."))
        return

    st.info(f"**Transaction definition:** {res['transaction_definition']}")
    _show_limit_note(res["interpretation_note"])
    for n in res.get("notes", []):
        st.info(n)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Transactions", f"{res['transaction_count']:,}")
    m2.metric("Multi-species Tx", f"{res['multi_item_transaction_count']:,}")
    m3.metric("Frequent Itemsets", f"{len(res['frequent_itemsets']):,}")
    m4.metric("Association Rules", f"{len(res['rules']):,}")

    rules_df = pd.DataFrame(res["rules"])
    if not rules_df.empty:
        fig_r = px.scatter(
            rules_df,
            x="support",
            y="confidence",
            size="lift",
            color="lift",
            hover_data=["rule_label", "support", "confidence", "lift"],
            title="Association Rules: Support vs. Confidence (sized/colored by Lift)",
            color_continuous_scale="Teal",
        )
        st.plotly_chart(fig_r, width="stretch")

        st.subheader("Association Rules")
        display_rules = rules_df[["rule_label", "support", "confidence", "lift", "leverage"]]
        st.dataframe(display_rules, width="stretch", hide_index=True)
        st.download_button(
            "Download Association Rules (CSV)",
            data=_df_to_csv_bytes(display_rules),
            file_name="apriori_association_rules.csv",
            mime="text/csv",
        )

    items_df = pd.DataFrame(res["frequent_itemsets"])
    if not items_df.empty:
        st.subheader("Frequent Itemsets")
        display_items = items_df[["itemset_label", "length", "support", "transaction_hits"]]
        st.dataframe(display_items, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Page 6: Anomaly Detection (Isolation Forest)
# ---------------------------------------------------------------------------


def page_anomalies(summary: dict[str, Any]) -> None:
    st.header("Anomaly Detection (Isolation Forest)")
    _show_demo_banner_if_needed(summary)
    ready = summary["analysis_readiness"]["anomalies"]
    if not ready["supported"]:
        st.warning(f"Anomaly detection is unavailable: {ready['reason']}")
        return

    cur_map = summary["mapping"]
    num_opts = summary["numeric_columns"]

    with st.expander("Anomaly Detection Controls", expanded=True):
        sel_num = st.multiselect(
            "Numeric features (scaled before Isolation Forest)",
            options=num_opts,
            default=[c for c in cur_map.get("numeric_feature_cols", []) if c in num_opts],
            key="anom_num",
        )
        c1, c2 = st.columns(2)
        with c1:
            contamination = st.slider(
                "Expected fraction of unusual observations (contamination)",
                min_value=0.01, max_value=0.20, value=0.05, step=0.01,
            )
        with c2:
            seed = st.number_input("Random seed", 0, 99999, DEFAULT_RANDOM_SEED, key="anom_seed")

        if st.button("Run Anomaly Detection", type="primary"):
            with st.spinner("Running Isolation Forest..."):
                res = api_post(
                    "/analysis/anomalies",
                    json_body={
                        "numeric_cols": sel_num,
                        "contamination": float(contamination),
                        "random_state": int(seed),
                    },
                )
            if res:
                st.session_state["last_anomalies"] = res

    res = st.session_state.get("last_anomalies")
    if not res:
        st.info("Configure features and click **Run Anomaly Detection**.")
        return
    if not res.get("supported"):
        st.warning(res.get("reason", "Anomaly detection could not run."))
        return

    _show_limit_note(res["interpretation_note"])
    for n in res.get("notes", []):
        st.info(n)

    m1, m2, m3 = st.columns(3)
    m1.metric("Rows Evaluated", f"{res['n_rows_evaluated']:,}")
    m2.metric("Unusual Observations for Review", f"{res['n_flagged']:,}")
    m3.metric("Flagged Share", f"{res['flagged_pct']}%")

    col_l, col_r = st.columns(2)
    with col_l:
        hist_df = pd.DataFrame(res["score_histogram"])
        fig_h = px.bar(
            hist_df, x="bin_center", y="count",
            title="Anomaly Decision Score Distribution (lower = more unusual)",
            labels={"bin_center": "Decision score", "count": "Rows"},
            color_discrete_sequence=["#0F766E"],
        )
        st.plotly_chart(fig_h, width="stretch")
    with col_r:
        pts_df = pd.DataFrame(res["plot_points"])
        fig_sc = px.scatter(
            pts_df,
            x="x",
            y="y",
            color="review_label",
            hover_data=[c for c in pts_df.columns if c not in {"x", "y"}][:5],
            title="2D PCA View Highlighting Unusual Observations",
            color_discrete_map={
                "Typical observation": "#64748B",
                "Unusual observation for review": "#DC2626",
            },
        )
        st.plotly_chart(fig_sc, width="stretch")

    if res.get("flagged_by_location"):
        st.subheader("Flagged Observations by Location (for Follow-Up Review)")
        st.dataframe(pd.DataFrame(res["flagged_by_location"]), width="stretch", hide_index=True)

    st.subheader("Flagged Rows — Unusual Observations for Review")
    flagged_df = pd.DataFrame(res["flagged_rows"])
    st.dataframe(flagged_df, width="stretch", hide_index=True)
    if not flagged_df.empty:
        st.download_button(
            "Download Flagged Observations (CSV)",
            data=_df_to_csv_bytes(flagged_df),
            file_name="unusual_observations_for_review.csv",
            mime="text/csv",
        )


# ---------------------------------------------------------------------------
# Page 7: Possible Decline Screening
# ---------------------------------------------------------------------------


def page_trends(summary: dict[str, Any]) -> None:
    st.header("Possible Decline Screening")
    _show_demo_banner_if_needed(summary)
    ready = summary["analysis_readiness"]["decline_screening"]
    if not ready["supported"]:
        st.warning(f"Decline screening unavailable: {ready['reason']}")
        return

    st.success(f"Status: {ready['reason']}")
    for w in ready.get("warnings", []):
        st.warning(w)

    with st.expander("Screening Parameters", expanded=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            freq = st.selectbox("Aggregation period", ["M", "Q", "Y"], format_func=lambda f: {"M": "Monthly", "Q": "Quarterly", "Y": "Yearly"}[f])
        with c2:
            min_periods = st.slider("Min non-empty periods per series", 2, 12, 4)
        with c3:
            decline_thresh = st.slider("Early→late drop threshold (%)", 10, 70, 20, step=5)

        cur_trends = st.session_state.get("last_trends")
        sp_opts = ["All"] + (cur_trends.get("filter_options", {}).get("species", []) if cur_trends else [])
        loc_opts = ["All"] + (cur_trends.get("filter_options", {}).get("locations", []) if cur_trends else [])
        fc1, fc2 = st.columns(2)
        with fc1:
            sp_filter = st.selectbox("Filter species (optional)", options=sp_opts)
        with fc2:
            loc_filter = st.selectbox("Filter location (optional)", options=loc_opts)

        if st.button("Run Possible Decline Screening", type="primary"):
            with st.spinner("Screening temporal observation patterns..."):
                params: dict[str, Any] = {
                    "freq": freq,
                    "min_periods": int(min_periods),
                    "decline_threshold_pct": float(decline_thresh),
                }
                if sp_filter != "All":
                    params["species_filter"] = sp_filter
                if loc_filter != "All":
                    params["location_filter"] = loc_filter
                res = api_get("/analysis/trends", params=params)
            if res:
                st.session_state["last_trends"] = res

    res = st.session_state.get("last_trends")
    if not res:
        st.info("Click **Run Possible Decline Screening** to inspect temporal trends and data quality checks.")
        return

    if not res.get("supported"):
        st.warning(res.get("reason", "Temporal screening unavailable."))
        return

    _show_limit_note(res["interpretation_note"])
    for w in res.get("warnings", []):
        st.warning(w)

    span = res["observation_span"]
    dq = res["data_quality"]
    eff = dq["effort_summary"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Observation Period", f"{span['start']} → {span['end']}")
    m2.metric("Granularity", res["granularity_label"])
    m3.metric("Observed / Expected Periods", f"{res['distinct_periods_observed']} / {res['expected_periods_in_span']}")
    m4.metric("Period Gaps", f"{dq['missing_period_gaps_count']}")
    st.caption(f"**Units displayed:** {res['metric_unit']}")

    # Overall time series
    ov_df = pd.DataFrame(res["overall_series"])
    if not ov_df.empty:
        fig_ov = px.line(
            ov_df, x="period", y="total_value", markers=True,
            title=f"Aggregate Reported Observations ({res['granularity_label']})",
            labels={"period": "Period", "total_value": res["metric_unit"]},
            color_discrete_sequence=["#0F766E"],
        )
        st.plotly_chart(fig_ov, width="stretch")

        if res.get("has_effort_normalization"):
            col_a, col_b = st.columns(2)
            with col_a:
                fig_rate = px.line(
                    ov_df, x="period", y="rate_per_effort", markers=True,
                    title=f"Effort-Normalized Observation Rate ({res['metric_unit']} / {eff['effort_column']})",
                    labels={"period": "Period", "rate_per_effort": "Rate per unit effort"},
                    color_discrete_sequence=["#D97706"],
                )
                st.plotly_chart(fig_rate, width="stretch")
            with col_b:
                fig_eff = px.bar(
                    ov_df, x="period", y="total_effort",
                    title=f"Survey Effort per Period ({eff['effort_column']})",
                    labels={"period": "Period", "total_effort": "Total effort"},
                    color_discrete_sequence=["#475569"],
                )
                st.plotly_chart(fig_eff, width="stretch")
        else:
            fig_rec = px.bar(
                ov_df, x="period", y="record_count",
                title="Observation Records per Period (Survey Effort Proxy Check)",
                labels={"period": "Period", "record_count": "Record count"},
                color_discrete_sequence=["#475569"],
            )
            st.plotly_chart(fig_rec, width="stretch")

    # Per-species trend plot
    sp_ts_df = pd.DataFrame(res["species_time_series"])
    if not sp_ts_df.empty:
        y_col = "rate_per_effort" if (res.get("has_effort_normalization") and sp_ts_df["rate_per_effort"].notna().any()) else "total_value"
        y_lbl = "Rate per unit effort" if y_col == "rate_per_effort" else res["metric_unit"]
        fig_sp = px.line(
            sp_ts_df, x="period", y=y_col, color="species", markers=True,
            title=f"Species Trends Over Time ({y_lbl})",
            labels={"period": "Period", y_col: y_lbl},
            color_discrete_sequence=px.colors.qualitative.Safe,
        )
        st.plotly_chart(fig_sp, width="stretch")

    # Seasonality
    if res.get("seasonality"):
        seas_df = pd.DataFrame(res["seasonality"])
        fig_s = px.bar(
            seas_df, x="month", y="total_value",
            title="Seasonal Distribution by Calendar Month",
            labels={"month": "Month", "total_value": res["metric_unit"]},
            color_discrete_sequence=["#0F766E"],
        )
        st.plotly_chart(fig_s, width="stretch")

    # Data-quality summary box
    st.subheader("Data-Quality & Bias Diagnostics")
    st.write(
        f"- **Missing/unparseable dates excluded:** {dq['missing_or_invalid_dates']:,}\n"
        f"- **Exact duplicate rows in dataset:** {dq['exact_duplicate_rows_in_dataset']:,}\n"
        f"- **Species-date-location duplicates:** {dq['species_date_location_duplicates']}\n"
        f"- **Missing calendar period gaps:** {dq['missing_period_gaps_count']}"
        + (f" (sample: {', '.join(dq['missing_period_gaps_sample'][:10])})" if dq["missing_period_gaps_sample"] else "")
        + f"\n- **Survey effort note:** {eff['note']}"
    )

    st.subheader("Species-Level Screening Table")
    sp_sig_df = pd.DataFrame(res["species_signals"])
    st.dataframe(sp_sig_df, width="stretch", hide_index=True)

    if res.get("species_location_signals"):
        st.subheader("Species × Location Screening Table")
        sl_df = pd.DataFrame(res["species_location_signals"])
        st.dataframe(sl_df, width="stretch", hide_index=True)
        st.download_button(
            "Download Species-Location Screening (CSV)",
            data=_df_to_csv_bytes(sl_df),
            file_name="possible_decline_screening.csv",
            mime="text/csv",
        )


# ---------------------------------------------------------------------------
# Page 8: Conservation Support Brief
# ---------------------------------------------------------------------------


def page_brief(summary: dict[str, Any]) -> None:
    st.header("Conservation-Support Brief")
    _show_demo_banner_if_needed(summary)
    st.caption(
        "Synthesizes cached results from analyses you have already run in this session, "
        "strictly separating observed data summaries from cautious follow-up suggestions."
    )

    if st.button("Generate / Refresh Conservation Brief", type="primary"):
        res = api_post("/analysis/conservation-brief")
        if res:
            st.session_state["last_brief"] = res

    brief = st.session_state.get("last_brief")
    if not brief:
        st.info("Run one or more analyses (e.g., K-means, Anomaly Detection, Decline Screening), then click **Generate / Refresh Conservation Brief**.")
        return

    st.write(
        "Analyses included in this brief: "
        + (", ".join(brief["analyses_included"]) if brief["analyses_included"] else "Dataset summary only")
    )

    col_l, col_r = st.columns(2)
    with col_l:
        st.subheader("Observed Data Summaries (Factual)")
        for item in brief["observed_data_summaries"]:
            st.markdown(f"- {item}")

        if brief.get("environmental_cooccurrences"):
            st.subheader("Environmental & Water Indicator Co-occurrences")
            for item in brief["environmental_cooccurrences"]:
                st.markdown(f"- {item}")

        if brief.get("unusual_observation_groups"):
            st.subheader("Unusual Observation Groups / Signals")
            for item in brief["unusual_observation_groups"]:
                st.markdown(f"- {item}")

    with col_r:
        st.subheader("Suggested Follow-Up Actions (Cautious)")
        for item in brief["suggested_follow_up_actions"]:
            st.markdown(f"- {item}")

        if brief.get("sites_to_monitor_candidates"):
            st.subheader("Sites That May Merit Closer Monitoring")
            st.dataframe(pd.DataFrame(brief["sites_to_monitor_candidates"]), width="stretch", hide_index=True)

        st.subheader("Questions for a Conservation Specialist")
        for q in brief["specialist_questions"]:
            st.markdown(f"- {q}")

    st.subheader("Explicit Limitations")
    for lim in brief["limitations"]:
        st.warning(lim)

    # Downloadable Markdown brief
    md_lines = ["# Conservation-Support Brief", ""]
    if brief.get("is_synthetic_demo"):
        md_lines.extend(["> **WARNING: SYNTHETIC DEMO DATA ONLY — NOT REAL OBSERVATIONS.**", ""])
    md_lines.extend(["## Observed Data Summaries", *[f"- {x}" for x in brief["observed_data_summaries"]], ""])
    if brief.get("sites_to_monitor_candidates"):
        md_lines.extend(
            [
                "## Sites Meriting Review",
                *[f"- **{s['site']}**: {s['reason']} ({s['source_analysis']})" for s in brief["sites_to_monitor_candidates"]],
                "",
            ]
        )
    if brief.get("environmental_cooccurrences"):
        md_lines.extend(["## Environmental & Water Indicators", *[f"- {x}" for x in brief["environmental_cooccurrences"]], ""])
    md_lines.extend(["## Suggested Follow-Up Actions", *[f"- {x}" for x in brief["suggested_follow_up_actions"]], ""])
    md_lines.extend(["## Questions for a Conservation Specialist", *[f"- {x}" for x in brief["specialist_questions"]], ""])
    md_lines.extend(["## Limitations", *[f"- {x}" for x in brief["limitations"]], ""])

    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            "Download Brief (Markdown)",
            data="\n".join(md_lines).encode("utf-8"),
            file_name="conservation_support_brief.md",
            mime="text/markdown",
        )
    with dl2:
        st.download_button(
            "Download Brief (JSON)",
            data=json.dumps(brief, indent=2).encode("utf-8"),
            file_name="conservation_support_brief.json",
            mime="application/json",
        )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    page, summary = render_sidebar()
    if summary is None:
        st.header("Species Monitoring & Conservation-Support Project")
        st.info(
            "Start the FastAPI backend and ensure a CSV is selected in the sidebar "
            "(either a local/Kaggle file in `data/` or the clearly labeled synthetic demo `load.csv`)."
        )
        return

    dispatch = {
        "Regional Dashboard": page_regional_dashboard,
        "Simple Summary": page_simple_summary,
        "Overview & Mapping": page_overview,
        "K-means Clustering": page_kmeans,
        "PCA": page_pca,
        "t-SNE": page_tsne,
        "Apriori Associations": page_apriori,
        "Anomaly Detection": page_anomalies,
        "Possible Decline Screening": page_trends,
        "Conservation Support Brief": page_brief,
    }
    dispatch[page](summary)


if __name__ == "__main__":
    main()
