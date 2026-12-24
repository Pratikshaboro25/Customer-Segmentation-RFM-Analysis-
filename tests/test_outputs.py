"""Consistency checks on the committed outputs that power the dashboard and README."""

import json

import duckdb
import numpy as np
import pandas as pd

from customeriq import config
from customeriq.metrics import kpis
from customeriq.pipeline import named_queries
from customeriq.rfm import SEGMENT_ORDER


def test_customer_revenue_reconciles_with_invoice_kpis(processed):
    k = kpis(processed["invoices"])
    c = processed["customers"]
    assert len(c) == k["customers"]
    # Returns by IDs that have no purchase invoice in the data cannot be attached to a customer.
    inv = processed["invoices"]
    buyers = set(inv.loc[~inv["is_cancellation"], "customer_id"])
    orphan_returns = -inv.loc[inv["is_cancellation"] & ~inv["customer_id"].isin(buyers), "value"].sum()
    assert abs(c["net_revenue"].sum() - (k["net_revenue"] + orphan_returns)) < 0.01
    assert abs(c["gross_revenue"].sum() - k["gross_revenue"]) < 1.0
    assert c["orders"].sum() == k["orders"]


def test_customers_unique_and_segmented(processed):
    c = processed["customers"]
    assert c["customer_id"].is_unique and c["customer_id"].notna().all()
    assert set(c["segment"]) <= set(SEGMENT_ORDER)
    assert c["r_score"].between(1, 5).all() and c["f_score"].between(1, 5).all()


def test_risk_scores_only_for_in_scope_customers(processed):
    c = processed["customers"]
    scored = c["inactivity_prob"].notna()
    assert (c.loc[scored, "recency_days"] <= config.ACTIVE_LOOKBACK_DAYS + 1).all()
    assert c.loc[scored, "inactivity_prob"].between(0, 1).all()


def test_clv_defined_only_with_full_window(processed):
    c = processed["customers"]
    has = c["observed_365d_revenue"].notna()
    assert (c.loc[has, "first_purchase"] <= config.DATA_END - pd.Timedelta(days=config.CLV_DAYS)).all()
    assert (c.loc[~has, "first_purchase"] > config.DATA_END - pd.Timedelta(days=config.CLV_DAYS)).all()


def test_cohorts(processed):
    co = processed["cohorts"]
    assert (co.loc[co["month_index"] == 0, "retention"] == 1).all()
    assert co["retention"].between(0, 1).all()


def test_summary_json_matches_data(processed):
    s = json.loads((config.PROCESSED_DIR / "summary.json").read_text())
    k = kpis(processed["invoices"])
    for key in ("customers", "orders"):
        assert s["kpis"][key] == k[key]
    assert np.isclose(s["kpis"]["net_revenue"], k["net_revenue"])


def test_sql_analysis_queries_run(processed):
    con = duckdb.connect()
    con.register("customers", processed["customers"])
    con.register("customer_segments", processed["customers"])
    con.register("invoices", processed["invoices"])
    for name, sql in named_queries().items():
        df = con.execute(sql).df()
        assert not df.empty, name
    rc = con.execute(named_queries()["revenue_concentration"]).df()
    assert rc["revenue_share"].is_monotonic_increasing


def test_observed_365d_revenue_window_recomputed(processed):
    """Recompute from invoices with the window [first purchase, first purchase + 365 d)."""
    inv, c = processed["invoices"], processed["customers"]
    elig = c[c["observed_365d_revenue"].notna()].set_index("customer_id")
    df = inv.merge(elig["first_purchase"], left_on="customer_id", right_index=True)
    in_window = (df["invoice_ts"] >= df["first_purchase"]) & (df["invoice_ts"] < df["first_purchase"] + pd.Timedelta(days=365))
    expected = df[in_window].groupby("customer_id")["value"].sum().reindex(elig.index).fillna(0)
    np.testing.assert_allclose(elig["observed_365d_revenue"].to_numpy(), expected.to_numpy(), atol=0.005)
    # Returns dated before the first observed purchase exist in the data and must not be counted.
    before = df[df["invoice_ts"] < df["first_purchase"]]
    assert (before["is_cancellation"]).all()


def test_cohort_grid_full_months_only(processed):
    co = processed["cohorts"]
    last_full = pd.Timestamp("2011-11-01")
    assert co["cohort_month"].max() == last_full
    calendar = (co["cohort_month"].dt.to_period("M") + co["month_index"].to_numpy()).dt.to_timestamp()
    assert calendar.max() == last_full  # no December 2011 activity
    # Complete grid: every cohort has every month index from 0 to its last fully observed month.
    for m, g in co.groupby("cohort_month"):
        n = (last_full.year - m.year) * 12 + (last_full.month - m.month)
        assert sorted(g["month_index"]) == list(range(n + 1))
    assert ((co["active_customers"] == 0) == (co["retention"] == 0)).all()


def test_risk_weighted_revenue_definition(processed):
    c = processed["customers"].dropna(subset=["inactivity_prob"])
    expected = (c["inactivity_prob"] * c["net_revenue_365d"].clip(lower=0)).round(2)
    np.testing.assert_allclose(c["risk_weighted_revenue"], expected, atol=0.005)
