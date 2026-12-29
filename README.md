# Species Monitoring & Conservation-Support Project

An exploratory biodiversity monitoring workbench combining **FastAPI**, **Streamlit**, **pandas**, **scikit-learn**, and **mlxtend** (Apriori). It helps conservation teams inspect biodiversity datasets, group similar records, detect unusual observations for review, explore co-occurrences, and screen repeated temporal observations for **possible decline signals**.

> **Important Scientific Limit**
> Unsupervised machine learning models identify mathematical groups, unusual observations, and co-occurrence associations. They **cannot prove** that a species population is declining, establish causation, guarantee recovery, or replace expert ecological assessment. A credible decline assessment requires repeated standardized observations over time—ideally including species, date, location, count/sighting information, and **survey effort**.

---

## 1. Documented & Downloaded Real Kaggle Dataset

The real Kaggle dataset was downloaded via `kagglehub`, copied into `data/`, and inspected directly:

- **Exact title:** Global Biodiversity Occurrences
- **Owner:** Samyakraj Bayar (`samyakrajbayar`)
- **Kaggle page URL:** https://www.kaggle.com/datasets/samyakrajbayar/global-biodiversity-occurrences
- **Kaggle slug:** `samyakrajbayar/global-biodiversity-occurrences`
- **Actual downloaded CSV file:** `data/occurrences.csv` (`102,000` rows × `79` columns, ~`91 MB`, accompanied by `data_dictionary.csv`, `about.md`, `KAGGLE.md`, `README.md`, and `notebook.ipynb`)
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0) — https://creativecommons.org/licenses/by/4.0/
- **Inspected key facts (`data/occurrences.csv`):**
  - Spans `20` countries, `711` `stateProvince` values (`0.7%` missing), and `18,797` `species` binomials (`2.3%` missing).
  - Top `kingdom` counts: `Animalia` (`77,805`), `Plantae` (`21,317`), `Fungi` (`2,707`).
  - `eventDate` covers **`2025-01-01` to `2025-01-31`** (`year=2025`, `month=1` are constant) — it is a **single-month presence-only GBIF snapshot** with **no survey-effort column**. Because there is only 1 distinct month, **Possible Decline Screening is intentionally disabled** on `data/occurrences.csv`.
  - Sparseness findings: `waterBody` is `100.0%` missing, `depth` is `99.999%` missing (`1` non-null value), `elevation` is `99.8%` missing, `locality` is `81.7%` missing, and `individualCount` is `79.6%` missing. Exact duplicate rows: `0`.

### Retrieving the Dataset via `kagglehub` (or Official Kaggle CLI)

Using `kagglehub` (installed in `.venv`):

```python
import kagglehub

path = kagglehub.dataset_download("samyakrajbayar/global-biodiversity-occurrences")
print("Path to dataset files:", path)
```

Copy the extracted files into `data/` (or click **Download from Kaggle into data/** inside the Streamlit sidebar).

For datasets that require authentication or explicit terms acceptance:
1. Accept the dataset's terms on its Kaggle page.
2. Create an API token (`kaggle.json`) in your Kaggle Account settings and place it **outside this repository**:
   - **Windows (PowerShell):** `%USERPROFILE%\.kaggle\kaggle.json`
   - **macOS / Linux:** `~/.kaggle/kaggle.json` (`chmod 600 ~/.kaggle/kaggle.json`)
   - *Alternative:* Set `KAGGLE_USERNAME` and `KAGGLE_KEY` environment variables.
3. **Never** place credentials in source code or commit them (`.gitignore` already excludes `kaggle.json`, `.kaggle/`, `.env`, and `data/`).
4. Optional CLI command:

```bash
kaggle datasets download -d samyakrajbayar/global-biodiversity-occurrences -p data/ --unzip
```

### Local CSV Alternative & Synthetic Demo File (`load.csv`)

- Place any local CSV inside `data/` or upload it directly through the Streamlit sidebar (`Upload a local CSV`).
- **`load.csv`** is a small, **explicitly labeled synthetic demonstration dataset** (`data_origin = SYNTHETIC_DEMO_ONLY`, fictional species/site names like `Demo_Species_Alpha` and `Demo_Site_North_Wetland`). It exists purely to let the application run out-of-the-box when Kaggle access is unavailable. **Never present `load.csv` or any output computed from it as real observations or conservation findings.**

---

## 2. Project Structure

```text
species detection/
├── backend/
│   ├── __init__.py
│   ├── api.py          # FastAPI backend service & thread-safe cache
│   ├── config.py       # Paths (points to ../data and ../load.csv), metadata, guardrails
│   ├── dataset.py      # Kaggle/CSV retrieval, loading, dynamic mapping, preprocessing
│   └── trainmodel.py   # Unsupervised ML, decline screening, dashboard & summary builders
├── frontend/
│   ├── .streamlit/config.toml  # Theme (light/dark toggle, dark slate sidebar, teal accent)
│   └── main.py         # Streamlit dashboard UI (calls FastAPI over HTTP only)
├── data/               # Downloaded Kaggle CSVs (occurrences.csv) and uploaded CSVs
├── .streamlit/config.toml  # Root theme copy (when launched from project root)
├── load.csv            # Clearly labeled synthetic demo CSV (SYNTHETIC_DEMO_ONLY)
├── requirements.txt
└── README.md
```

---

## 3. Expected Input Column Roles

No specific column names are hard-coded. After loading any CSV, `dataset.py` proposes initial mappings and you can adjust every role on **Overview & Mapping**:

| Role | How Analyses Use It |
| --- | --- |
| **Species / Taxon** | Apriori transaction items; decline screening grouping; cluster/anomaly context |
| **Date / Year** | Supports full dates or 4-digit integer years; enables temporal trend screening, period gaps, seasonality, and site-period Apriori transactions |
| **Location / Site** | Enables location-level clustering, Apriori site transactions, species×location screening, and site review concentration |
| **Count / Abundance (numeric)** | Quantitative metric for trends (when absent, falls back explicitly to record count proxy) |
| **Survey Effort (numeric)** | Effort-normalized trend rate (`count / effort`) and uneven-effort checks |
| **Habitat / Environmental indicators** | Summarized as co-occurring context in the Conservation-Support Brief |
| **Water-related indicators** | Treated strictly as environmental indicators unless the dataset defines an explicit water-quality target |
| **Numeric features** | Scaled (`StandardScaler`) for K-means, PCA, t-SNE, and Isolation Forest |
| **Categorical features** | Low-cardinality columns one-hot encoded for observation-level K-means clustering |

---

## 4. Setup & Exact Run Commands

### Install Dependencies

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Start the FastAPI Backend (`backend/` — Terminal 1)

```powershell
cd "c:\Users\acer\OneDrive - ELCOT\Desktop\species detection\backend"
..\.venv\Scripts\uvicorn.exe api:app --host 127.0.0.1 --port 8000
```

Interactive OpenAPI docs: `http://127.0.0.1:8000/docs`.

### Start the Streamlit Frontend (`frontend/` — Terminal 2)

```powershell
cd "c:\Users\acer\OneDrive - ELCOT\Desktop\species detection\frontend"
..\.venv\Scripts\streamlit.exe run main.py
```

*(Alternatively, from the project root: run `.\.venv\Scripts\uvicorn.exe backend.api:app --host 127.0.0.1 --port 8000` in Terminal 1 and `.\.venv\Scripts\streamlit.exe run frontend/main.py` in Terminal 2.)*

By default, Streamlit connects to `http://127.0.0.1:8000`. To point it elsewhere, set `SPECIES_API_URL` before starting Streamlit or update the backend URL field in the sidebar.

---

## 5. FastAPI Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Service status, active dataset flag, and cache counters (no secrets) |
| `GET` | `/datasets` | Discovered local/uploaded CSVs, labeled demo CSV, and Kaggle CLI/credential readiness (booleans only) |
| `POST` | `/datasets/select` | Activate a CSV from `data/` or `load.csv` |
| `POST` | `/datasets/upload` | Upload and activate a local `.csv` file (saved to `data/uploads/`) |
| `POST` | `/datasets/kaggle-download` | Download a Kaggle dataset into `data/` using the official Kaggle CLI |
| `GET` | `/dataset/summary` | Size, columns, missing values, duplicates, mapping, preview, and analysis readiness |
| `POST` | `/dataset/mapping` | Update column-role mapping and invalidate cached analyses |
| `POST` | `/analysis/cluster` | Run K-means clustering (observations, locations, or time periods) with elbow/silhouette comparison |
| `POST` | `/analysis/pca` | Run PCA on scaled numeric features with explained variance and loadings |
| `POST` | `/analysis/tsne` | Run reproducible 2D t-SNE visualization |
| `POST` | `/analysis/apriori` | Run Apriori association rule mining when valid transactions exist |
| `GET` | `/analysis/trends` | Return possible observation trends, data-quality checks, and review signals |
| `POST` | `/analysis/anomalies` | Flag unusual observations for review using Isolation Forest |
| `POST` | `/analysis/conservation-brief` | Combine cached analyses into observed summaries vs. cautious follow-up suggestions |
| `GET` | `/cache/status` | View cache hit/miss counters and cached analyses |

---

## 6. Analyses Supported & Limitations

- **K-means Clustering:** Groups similar observations, locations, or time periods after scaling numeric features (and optional one-hot encoding for low-cardinality categoricals). Clusters are mathematical groups—not confirmed species categories or causes of decline.
- **PCA:** Summarizes linear variance in scaled numeric features into uncorrelated components. Components may not correspond directly to single ecological variables.
- **t-SNE:** Exploratory 2D visualization only (subsampled reproducibly on large datasets, safe perplexity bounds). Do not use as a prediction model or proof that groups are biologically distinct.
- **Apriori Associations:** Runs only when a species column and grouping key (`location` and/or `date`) produce multi-item transactions. High lift can reflect shared sampling effort, season, or habitat rather than direct ecological interaction.
- **Isolation Forest Anomaly Detection:** Flags rows strictly as **"Unusual observation for review."** Sensor/entry errors, rare legitimate sightings, or extreme weather can trigger flags.
- **Possible Decline Screening:** Requires a species column, a parseable date/year column, and at least two distinct time periods. Single snapshots are rejected. Labels downward shifts strictly as **"Possible decline signal — priority for review."**
- **Analysis readiness on real `data/occurrences.csv`:** K-means (`supported`), PCA (`supported`), t-SNE (`supported`), Apriori (`supported`, top frequent species capped for tractability), Isolation Forest (`supported`), and Possible Decline Screening (**disabled** — single-month snapshot `2025-01-01` to `2025-01-31`, presence-only, no survey effort).
- **Water Measurements:** Treated solely as environmental indicators unless an explicit water-quality target is defined. Empty water columns (`waterBody` in `data/occurrences.csv`, 100% missing) are excluded from domain summaries. Plants, animals, rivers, and lakes are referenced in the Conservation-Support Brief only when populated columns/values exist in the loaded data.

---

## 7. Verification Status

Tested in this environment (Python 3.13.15, `.venv` with `requirements.txt` installed):

- **Real Kaggle dataset (`data/occurrences.csv`, 102,000 × 79):** Downloaded via `kagglehub` (`samyakrajbayar/global-biodiversity-occurrences`), copied into `data/`, and verified end-to-end against live `uvicorn api:app` + Streamlit `AppTest`. Fixed real-world mixed-timezone `eventDate` parsing (`utc=True` → tz-naive), prevented `data_dictionary.csv` from being auto-selected over `occurrences.csv`, prioritized populated `species`/`stateProvince` over `locality`, excluded `taxon_depth` and >90%-missing columns from default habitat/numeric features, and confirmed `Possible Decline Screening` cleanly reports disabled on the single-month January 2025 snapshot while K-means, PCA, t-SNE, Apriori, Isolation Forest, and Conservation Brief all succeeded with zero errors.
- **Synthetic demo (`load.csv`) & edge-case checks (passed):** Single-snapshot rejection, tiny-dataset disabling for t-SNE and Isolation Forest, year-only integer date fallback (`Y`), no hallucinated plant/animal/water domains, Apriori disabling without species/grouping columns, constant/all-NaN column dropping with median imputation, cache hit verification, upload + cache invalidation, path-traversal rejection (`400`), and full 8-page Streamlit `AppTest` run with zero exceptions or deprecation warnings (`width="stretch"`).
