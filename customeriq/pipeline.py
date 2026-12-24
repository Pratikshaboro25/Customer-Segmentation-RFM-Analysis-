"""End-to-end pipeline: raw UCI workbook -> DuckDB SQL -> analytics, models -> data/processed.

Run:  python -m customeriq.pipeline
"""

from __future__ import annotations

import json
import re
import time

import duckdb
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from . import clustering, model, rfm, strategy
from .config import (
    CLV_DAYS,
    DATA_END,
    NON_MERCH_CODES,
    PROCESSED_DIR,
    SEED,
    SNAPSHOT,
    SQL_DIR,
)
from .features import FEATURES, build_features
from .ingest import read_raw
from .metrics import kpis


def run_sql(con: duckdb.DuckDBPyConnection, raw: pd.DataFrame) -> None:
    con.register("raw_df", raw)
    con.execute("CREATE OR REPLACE TABLE raw_lines AS SELECT * FROM raw_df")
    con.unregister("raw_df")
    con.execute("CREATE OR REPLACE TABLE non_merch_codes(code VARCHAR)")
    con.executemany("INSERT INTO non_merch_codes VALUES (?)", [(c,) for c in NON_MERCH_CODES])
    for f in ("01_clean_lines.sql", "02_customers.sql", "03_cohorts.sql", "04_monthly.sql"):
        con.execute((SQL_DIR / f).read_text(encoding="utf-8"))


def named_queries() -> dict[str, str]:
    text = (SQL_DIR / "05_analysis_queries.sql").read_text(encoding="utf-8")
    parts = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)
    return {parts[i]: parts[i + 1].strip() for i in range(1, len(parts), 2)}


def observed_365d_revenue(inv: pd.DataFrame, cust: pd.DataFrame) -> pd.Series:
    """Observed 365-day net customer revenue: purchases minus returns with
    first_purchase <= invoice_ts < first_purchase + 365 days. A historical measure, not predicted lifetime value.

    Returns dated before the first observed purchase (for orders placed before the data starts) are excluded.
    Defined only when the 365 days are fully inside the data (first purchase <= DATA_END - 365d)."""
    first = cust.set_index("customer_id")["first_purchase"]
    eligible = first[first <= DATA_END - pd.Timedelta(days=CLV_DAYS)]
    df = inv[inv["customer_id"].isin(eligible.index)].merge(
        eligible.rename("first"), left_on="customer_id", right_index=True)
    df = df[(df["invoice_ts"] >= df["first"]) & (df["invoice_ts"] < df["first"] + pd.Timedelta(days=CLV_DAYS))]
    return df.groupby("customer_id")["value"].sum().reindex(eligible.index).fillna(0.0).rename("observed_365d_revenue")


def main() -> dict:
    t0 = time.time()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    raw = read_raw()
    con = duckdb.connect()
    run_sql(con, raw)

    cleaning = con.execute("SELECT * FROM cleaning_summary").df()
    inv = con.execute("SELECT * FROM invoices ORDER BY invoice_ts, invoice").df()
    cust = con.execute("SELECT * FROM customers ORDER BY customer_id").df()
    monthly = con.execute("SELECT * FROM monthly_kpis").df()
    cohorts = con.execute("SELECT * FROM cohort_retention").df()

    # RFM + rule segments
    cust = rfm.score(cust)
    cust["segment"] = rfm.segment(cust)

    # K-Means
    km = clustering.fit(cust, seed=SEED)
    cust["cluster"] = km["labels"]
    cust["cluster_label"] = cust["cluster"].map(km["names"])
    cust["pc1"], cust["pc2"] = km["pca"][:, 0], km["pca"][:, 1]
    crosstab = pd.crosstab(cust["segment"], cust["cluster_label"])
    seg_cluster_ari = adjusted_rand_score(cust["segment"], cust["cluster"])

    # Inactivity model
    res = model.run(inv, seed=SEED)
    sel = res["selected"]
    cur = build_features(inv, SNAPSHOT)
    prob = res["models"][sel].predict_proba(cur[FEATURES].to_numpy(float))[:, 1]
    risk = pd.DataFrame({"inactivity_prob": prob}, index=cur.index)
    risk["inactivity_flag"] = (risk["inactivity_prob"] >= res["thresholds"][sel]).astype(float)
    # Risk-weighted historical revenue = model score x net revenue in the last 365 days.
    # A prioritisation indicator only: the Random Forest uses balanced class weights and its scores are
    # not calibrated probabilities, so this is NOT a forecast of revenue that will be lost.
    risk["net_revenue_365d"] = cur["net_revenue_365d"]
    risk["risk_weighted_revenue"] = (risk["inactivity_prob"] * risk["net_revenue_365d"].clip(lower=0)).round(2)
    cust = cust.merge(risk, left_on="customer_id", right_index=True, how="left")

    # Observed 365-day net revenue (historical, not predicted CLV)
    clv = observed_365d_revenue(inv, cust)
    cust = cust.merge(clv, left_on="customer_id", right_index=True, how="left")
    cust["cohort_month"] = cust["first_purchase"].dt.to_period("M").dt.to_timestamp()

    con.register("customer_segments_df", cust)
    con.execute("CREATE OR REPLACE TABLE customer_segments AS SELECT * FROM customer_segments_df")
    queries = {name: con.execute(sql).df() for name, sql in named_queries().items()}

    seg_table = strategy.segment_table(cust)

    # Write outputs
    out = PROCESSED_DIR
    inv.to_parquet(out / "invoices.parquet", index=False)
    cust.to_parquet(out / "customers.parquet", index=False)
    monthly.to_parquet(out / "monthly.parquet", index=False)
    cohorts.to_parquet(out / "cohort_retention.parquet", index=False)
    cleaning.to_csv(out / "cleaning_summary.csv", index=False)
    km["scan"].to_csv(out / "kmeans_scan.csv", index=False)
    km["profile"].to_csv(out / "cluster_profile.csv", index=False)
    crosstab.to_csv(out / "segment_vs_cluster.csv")
    res["metrics"].to_csv(out / "model_metrics.csv", index=False)
    res["importance"].to_csv(out / "feature_importance.csv", index=False)
    res["capacity"].to_csv(out / "model_capacity.csv", index=False)
    res["splits"].to_csv(out / "model_splits.csv", index=False)
    res["test_scores"].to_parquet(out / "model_test_scores.parquet", index=False)
    seg_table.to_csv(out / "segment_strategy.csv", index=False)
    for name, df in queries.items():
        df.to_csv(out / f"sql_{name}.csv", index=False)

    headline = kpis(inv)
    clv_eligible = cust["observed_365d_revenue"].notna()
    summary = {
        "source_rows": int(len(raw)),
        "kept_lines": int(cleaning.loc[cleaning["line_status"].isin(["sale", "return"]), "lines"].sum()),
        "date_min": str(inv["invoice_ts"].min()),
        "date_max": str(inv["invoice_ts"].max()),
        "kpis": headline,
        "customers_net_revenue_le_0": int((cust["net_revenue"] <= 0).sum()),
        "countries": int(cust["country"].nunique()),
        "kmeans": {"k": km["k"], "silhouette": km["silhouette"], "stability_ari": km["stability_ari"],
                   "pca_explained": km["pca_explained"], "segment_cluster_ari": float(seg_cluster_ari)},
        "model": {"selected": sel, "threshold": res["thresholds"][sel],
                  "scored_customers": int(risk.shape[0]),
                  "flagged_customers": int(risk["inactivity_flag"].sum())},
        "observed_365d_revenue": {"eligible_customers": int(clv_eligible.sum()),
                    "median": float(cust.loc[clv_eligible, "observed_365d_revenue"].median()),
                    "mean": float(cust.loc[clv_eligible, "observed_365d_revenue"].mean())},
        "risk_weighted_revenue_total": float(cust["risk_weighted_revenue"].sum()),
        "seed": SEED,
    }
    # Runtime is printed, not stored, so every committed output is deterministic.
    print(f"pipeline finished in {time.time() - t0:.1f} s")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    con.close()
    return summary


if __name__ == "__main__":
    s = main()
    print(json.dumps(s, indent=2, default=float))
    np.set_printoptions(precision=3)
