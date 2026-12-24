# CustomerIQ

Customer intelligence and retention analytics for a UK online gift wholesaler. It covers who the customers are, which ones drive revenue, how well they come back, and who is likely to go quiet next. It also lets you test whether a retention campaign could pay back.

Built with Python, DuckDB SQL, scikit-learn, Streamlit and Plotly on **real transactions** (UCI Online Retail II, 1.07M invoice lines, Dec 2009 – Dec 2011).

**Live app:** _not yet deployed — see [Deploy](#deploy)._

![Executive Overview](docs/screenshots/1_executive_overview.png)

---

## The problem

A wholesaler with ~5,900 active accounts has to decide where retention effort and discount budget go. The questions this project answers:

1. Which customers create the value, and how concentrated is it?
2. Do new customers come back, and how fast?
3. Which customers are likely to place **no order in the next 90 days**, and how much revenue sits with them?
4. If we run a win-back campaign, what response rate does it need to break even?

## Key findings

All figures are computed by the pipeline (`data/processed/summary.json`, `notebooks/customeriq_walkthrough.ipynb`) and checked by tests.

| Metric | Value |
|---|---|
| Customers (identified, ≥1 valid purchase) | 5,852 |
| Net revenue (purchases − returns) | £16.36M |
| Purchase orders | 36,594 |
| Average order value | £466 |
| Repeat purchase rate (2+ orders) | 72.4% |
| Return rate (returns / gross) | 4.2% |

- **Revenue is concentrated.** The top 10% of customers generate 63% of net revenue; the top 1% generate 31%. Champions and Loyal customers are 44% of the base and 85% of revenue.
- **The second order comes fast or not at all.** The median time to a second order is 57 days, and 63% of second orders arrive within 90 days. 28% of customers never placed a second order.
- **Retention after acquisition is low but stable.** About 21% of a new cohort orders in month 1, and about 18% still orders in month 12. These are size-weighted figures for cohorts from Jan 2010 onwards, using only fully observed months (the partial December 2011 is excluded).
- **Priority is not where the "At Risk" label points.** Risk-weighted historical revenue (inactivity score × last-365-day net revenue) totals £1.70M across scored customers. 71% of it sits with **Champions (£658K) and Loyal (£547K)**; the "At Risk" segment holds £97K, because most of those customers have already gone quiet. This argues for protecting active high-value accounts, not only chasing lapsed ones. The measure ranks where attention should go; it is **not a forecast of revenue loss**. The Random Forest is trained with balanced class weights and its scores have not been shown to be calibrated probabilities.
- **K-Means supports two natural groups, not eight.** The silhouette score peaks at k = 2 (0.436): higher-value active customers (40% of customers, 87% of revenue) vs lower-value lapsed ones. The finer RFM segments are useful business cuts on a continuum, not natural clusters.
- **The inactivity model beats a recency rule, modestly.** On the held-out test period the Random Forest reaches Average Precision (AP) 0.731 vs 0.679 for recency alone (positive rate 0.505), with ROC-AUC 0.766. Contacting the riskiest 10% of customers gives 80% precision vs 50% for random targeting.

## Correction to the previous version of this repo

The earlier analysis listed customer **12346** as a "£77.5K At Risk win-back candidate". In the source data, that customer's £77,184 order (invoice 541431) was cancelled 16 minutes later (C541433). The earlier cleaning dropped cancellation rows but kept the original order, which inflated spend. With returns netted, 12346's net revenue is **£169**. The previous README also mixed £ and $ and counted postage and manual adjustments as revenue. All three are fixed here.

## Data

- **Source:** [Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii), UCI Machine Learning Repository. Chen, D. (2012). DOI [10.24432/C5CG6D](https://doi.org/10.24432/C5CG6D).
- **Licence:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The derived tables in `data/processed/` are adaptations of this dataset and are shared under the same attribution.
- **Raw file:** not committed (45 MB). The pipeline checks its SHA-256 (`572e3627…7bfb`) before use.
- **Limitations:**
  - It is one retailer. 91% of customers and 83.5% of revenue are UK-based, and many buyers are wholesalers.
  - It has no marketing, margin or campaign data, so the simulator's economics are assumptions.
  - Customers who were active before December 2009 appear as "new" in the first month.
  - 22.8% of source lines have no customer ID and cannot be used for customer analytics.

### Cleaning (every source row accounted for)

Each of the 1,067,371 rows gets exactly one status, assigned in this order (`sql/01_clean_lines.sql`):

| Status | Rows | Treatment |
|---|---:|---|
| Duplicate | 34,335 | Dropped: identical on all 8 columns to an earlier row. 22,844 of these come from the two workbook sheets overlapping on 1–9 Dec 2010 |
| Missing customer ID | 235,151 | Excluded from customer analytics (£2.57M unattributed) |
| Non-merchandise | 3,660 | Dropped: postage, bank charges, manual adjustments, vouchers, test codes |
| Invalid price (≤ 0) | 60 | Dropped |
| Invalid quantity (≤ 0, not a cancellation) | 0 | Dropped (rule kept; earlier rules already catch these rows) |
| Return (cancellation invoice) | 17,586 | Kept as negative value and netted against the customer's purchases |
| Sale | 776,579 | Kept |

£1,406 of returns belong to 23 IDs with no purchase in the data. They count in invoice-level net revenue but cannot be attached to a customer; a test checks this reconciliation exactly.

## Method

### Customer analytics (SQL, DuckDB)
`sql/` builds the line, invoice, customer, cohort and monthly tables with CTEs and window functions:
- `ROW_NUMBER` for de-duplication and the dominant country;
- `LAG` for gaps between orders;
- `FIRST_VALUE` for cohort size;
- a running `SUM` for cumulative revenue;
- `PERCENT_RANK` for revenue concentration;
- `RANK` for country contribution.

KPI formulas live in `customeriq/metrics.py`, and the dashboard and tests use the same functions.

- **AOV** = gross purchase value ÷ purchase invoices (returns excluded, so it reflects orders as placed).
- **Repeat purchase rate** = customers with ≥ 2 purchase invoices ÷ customers, within the selected period.
- **Cohort retention**: cohort = month of first purchase. A customer is retained in month k if they order in cohort month + k.
  - Only fully observed months count: the data ends on 9 Dec 2011, so December 2011 is excluded both as a cohort and as an activity month.
  - The table is a complete grid, so a fully observed month with no orders is stored as 0. Cells after November 2011 are "not yet observable" and appear grey, not as zero. The real data has no observed zero cells (the lowest is 2.6%); a fixture test covers the zero case.
  - The weighted curve for month k = retained customers ÷ cohort size, summed over the cohorts for which month k is fully observed.
- **Observed 365-day net revenue** = purchases minus returns dated from the first observed purchase up to, but not including, 365 days later. It is historical customer revenue, **not predicted lifetime value**. Returns dated before the first observed purchase (196 returns, −£8,723) are excluded. It is defined only for the 4,285 customers whose first purchase is on or before 9 Dec 2010, so that the full year is observed: median £834, mean £2,209.

### RFM segmentation
- **R and M:** quintile scores.
- **F:** fixed order bands (1, 2, 3–4, 5–9, 10+). Frequency quintiles would split identical one-order customers at random.
- **Segments:** eight, each with a written definition (Champions, Loyal, New Customers, Promising, At Risk, Can't Lose, Hibernating, Lost).
- **Test coverage:** every one of the 125 R/F/M combinations maps to exactly one segment.

### K-Means
- **Features:** log(1+x) of recency, orders and net revenue, then standardised.
- **Choosing k:** scanned k = 2–10 on inertia (elbow) and silhouette. The rule is the highest silhouette, preferring a larger k only if it comes within 0.02 of the best. No larger k does, so k = 2.
- **Stability:** identical partitions across 5 seeds (ARI 1.00).
- **Agreement with RFM segments:** ARI 0.22, compared via a cross-tab.
- **Display:** PCA projection for the scatter (PC1 76%, PC2 19% of variance). The dashboard lets you explore other k values and labels them as exploratory.

### Inactivity prediction
- **Question:** will a customer who ordered in the last 365 days place **no** order in the next 90 days? This is a short-term inactivity signal, not confirmed churn.
- **Features:** use only invoices before each cutoff: recency, order counts (all-time, 90 d, 365 d), 365-day net revenue, AOV, tenure, return ratio, products per order, UK flag. A test confirms that adding future invoices leaves the features unchanged.
- **Chronological split:**

  | Split | Cutoff(s) | Rows | Inactive rate |
  |---|---|---:|---:|
  | Train | 1 Jun 2010, 1 Sep 2010, 1 Dec 2010, 1 Mar 2011 | 14,482 | 56.9% |
  | Validation | 1 Jun 2011 | 4,324 | 63.4% |
  | Test | 1 Sep 2011 | 4,324 | 50.5% |

  Each label window ends before the next split's cutoff.
- **Models:** recency-only baseline, Logistic Regression (log + standardised, balanced weights) and Random Forest (400 trees, min leaf 20, balanced).
- **Baseline scaling:** the recency baseline's score is recency ÷ 365 (the population's look-back), a fixed constant, so a threshold chosen on validation (0.090, about 33 days) means the same thing on every split.
- **Selection:** the model is chosen on validation Average Precision (AP), and each model's threshold maximises validation F1. The test set is scored once.
- **Average Precision (AP)** is scikit-learn's `average_precision_score`: the precision at each threshold, weighted by the increase in recall (a step-wise summary of the precision–recall curve, with no interpolation). No-skill AP equals the positive rate.

**Held-out test results** (`data/processed/model_metrics.csv`):

| Model | AP | ROC-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Recency baseline | 0.679 | 0.708 | 0.576 | 0.890 | 0.699 |
| Logistic Regression | 0.718 | 0.765 | 0.595 | 0.955 | 0.733 |
| **Random Forest** (selected) | **0.731** | **0.766** | 0.608 | 0.945 | 0.740 |

How to read this:
- **The flag is too broad to act on directly.** Inactivity is the majority class, so the F1-optimal threshold flags about 79% of customers. A ranked list with a contact budget is more useful, and the dashboard's capacity view shows precision and lift at any budget.
- **The test period is seasonal.** It covers Sep–Nov, the pre-Christmas peak, which is why its inactive rate is lower than in validation.
- **Scores are rankings, not probabilities.** Both learned models use balanced class weights, which shift scores away from observed frequencies, and calibration has not been tested. Use the scores to order customers.
- **Feature importance:** most useful features (RF permutation, measured as the drop in validation AP): 365-day net revenue, recency, 365-day orders.

### Retention playbook and campaign simulator
- **Segment playbook:** for each segment, it shows measured facts (size, revenue share, AOV, frequency, mean inactivity score, risk-weighted historical revenue) next to a recommended action and the KPIs to track. The actions are recommendations, not results.
- **Campaign simulator:** calculates incremental revenue, contribution, cost, ROI and the **break-even response rate**:

  > r\* = (fixed + N × cost per contact) ÷ (N × orders × AOV × (margin − discount))

  It is labelled in the app as an assumption-based simulation. Real impact needs a randomised holdout.

## Dashboard

Six Streamlit pages, all with working filters and CSV downloads:

| Page | What it shows |
|---|---|
| Executive Overview | KPIs by date range and country, monthly revenue, active vs new customers, revenue concentration, cleaning audit |
| Customer Segmentation | RFM segments, segment playbook, customer search, K-Means elbow/silhouette, PCA, segment-vs-cluster cross-tab, k explorer |
| Cohort & Retention | Cohort retention heatmap, retention curve, order-count distribution, time to second order |
| Inactivity Prediction | Problem definition, split design, validation/test metrics, PR and ROC curves, capacity view, confusion matrix, feature importance, current risk list |
| Customer Value | Pareto curve, observed 365-day net revenue by cohort, customer lookup with monthly history, top customers |
| Campaign Simulator | Audience from segments and model flags, assumptions, ROI and break-even |

| | |
|---|---|
| ![Segmentation](docs/screenshots/2_segmentation.png) | ![Cohorts](docs/screenshots/3_cohorts.png) |
| ![Inactivity](docs/screenshots/4_inactivity.png) | ![Simulator](docs/screenshots/6_campaign_simulator.png) |

## Architecture

```
data/raw/online_retail_ii.zip  (UCI original, checksum-verified, not committed)
        │  customeriq/ingest.py      read both sheets → typed parquet cache
        ▼
DuckDB  sql/01_clean_lines.sql      line status, returns netting, invoices
        sql/02_customers.sql        customer table
        sql/03_cohorts.sql          cohort retention
        sql/04_monthly.sql          monthly KPIs
        sql/05_analysis_queries.sql concentration, repeat purchase, segment & country performance
        ▼
Python  rfm.py · clustering.py · features.py · model.py · strategy.py · simulator.py
        ▼
data/processed/  (committed, 1.9 MB)  ──►  app/  Streamlit + Plotly dashboard
```

| Layer | Stack |
|---|---|
| Data & SQL | DuckDB, pandas, pyarrow |
| Modelling | scikit-learn (KMeans, PCA, LogisticRegression, RandomForest) |
| App | Streamlit, Plotly |
| Quality | pytest (73 tests), Streamlit AppTest, ruff, GitHub Actions |

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

The app reads the committed `data/processed/` files, so it runs without the raw data.

**Rebuild everything from the raw data** (about one minute; verified to reproduce the committed outputs byte-for-byte):

```bash
pip install -r requirements-dev.txt
# download online_retail_ii.zip from the UCI page above into data/raw/
python -m customeriq.pipeline
python -m pytest
```

Runs are deterministic: seed 42, and the Random Forest is single-threaded because multi-threaded prediction changes scores in the last floating-point digit. Runtime is printed, not stored. A clean rebuild from the original zip reproduces all 19 files in `data/processed/` byte-for-byte. `tests/test_model.py` also retrains every model from the committed invoice table and checks that the metrics match `model_metrics.csv` exactly.

## Tests

`python -m pytest` runs 73 tests:
- every cleaning rule, on a hand-built fixture;
- KPI formulas against hand calculations, plus empty inputs;
- RFM band and segment coverage;
- feature leakage, horizon boundaries, the split design and the fixed baseline scale;
- simulator maths, break-even and invalid inputs;
- reconciliation of the committed outputs, including the cohort grid (full months only, explicit zeros), the observed 365-day revenue window and the risk-weighted revenue definition;
- every SQL analysis query;
- every dashboard page plus key interactions (filters, unknown customer IDs, empty audiences, no-break-even cases).

## Deploy

On Streamlit Community Cloud (free):
1. Push this repo to GitHub.
2. Go to share.streamlit.io and choose **Create app**.
3. Select the repo and branch, and set the main file to `app/streamlit_app.py`.
4. Deploy. `requirements.txt` and `.streamlit/config.toml` are picked up automatically, and no secrets are needed.

## Project structure

```
app/                 Streamlit app (entry point + 6 pages)
customeriq/          pipeline package
sql/                 DuckDB SQL
data/processed/      derived tables used by the app
notebooks/           executed walkthrough of the results
tests/               pytest suite
scripts/             screenshot capture
docs/screenshots/    dashboard screenshots
```
