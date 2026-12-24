"""Point-in-time features and labels for 90-day inactivity prediction.

Leakage rule: features for a cutoff use only invoices with invoice_ts < cutoff.
Labels use only invoices in [cutoff, cutoff + horizon).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import ACTIVE_LOOKBACK_DAYS, HORIZON_DAYS

FEATURES = [
    "recency_days", "orders_total", "orders_90d", "orders_365d", "net_revenue_365d",
    "aov_365d", "tenure_days", "return_ratio_365d", "skus_per_order_365d", "is_uk",
]


def build_features(inv: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """One row per customer with a purchase in the ACTIVE_LOOKBACK_DAYS before cutoff."""
    cutoff = pd.Timestamp(cutoff)
    past = inv[inv["invoice_ts"] < cutoff]
    p = past[~past["is_cancellation"]]
    if p.empty:
        return pd.DataFrame(columns=["customer_id", *FEATURES]).set_index("customer_id")
    y365 = cutoff - pd.Timedelta(days=ACTIVE_LOOKBACK_DAYS)
    d90 = cutoff - pd.Timedelta(days=90)
    g = p.groupby("customer_id")
    f = pd.DataFrame({
        "last": g["invoice_ts"].max(),
        "first": g["invoice_ts"].min(),
        "orders_total": g.size(),
    })
    f = f[f["last"] >= y365]
    p365 = p[p["invoice_ts"] >= y365]
    r365 = past[(past["invoice_ts"] >= y365) & past["is_cancellation"]]
    g365 = p365.groupby("customer_id")
    f["orders_365d"] = g365.size()
    f["orders_90d"] = p[p["invoice_ts"] >= d90].groupby("customer_id").size()
    gross365 = g365["value"].sum()
    returns365 = -r365.groupby("customer_id")["value"].sum()
    f["net_revenue_365d"] = gross365.sub(returns365, fill_value=0)
    f["aov_365d"] = gross365 / f["orders_365d"]
    f["return_ratio_365d"] = (returns365 / gross365).reindex(f.index)
    f["skus_per_order_365d"] = g365["sku_count"].sum() / f["orders_365d"]
    country = p.sort_values("invoice_ts").groupby("customer_id")["country"].last()
    f["is_uk"] = (country == "United Kingdom").astype(int)
    f["recency_days"] = (cutoff - f["last"]).dt.days
    f["tenure_days"] = (cutoff - f["first"]).dt.days
    f = f.drop(columns=["last", "first"])
    f[["orders_90d", "return_ratio_365d"]] = f[["orders_90d", "return_ratio_365d"]].fillna(0)
    f["return_ratio_365d"] = f["return_ratio_365d"].clip(0, 1)
    f = f.loc[f.index.notna(), FEATURES]
    f["net_revenue_365d"] = f["net_revenue_365d"].astype(float)
    return f.sort_index()


def build_labels(inv: pd.DataFrame, cutoff: pd.Timestamp, customers: pd.Index, horizon: int = HORIZON_DAYS) -> pd.Series:
    """1 = no purchase invoice in [cutoff, cutoff + horizon) ("inactive"), 0 = purchased again."""
    cutoff = pd.Timestamp(cutoff)
    end = cutoff + pd.Timedelta(days=horizon)
    fut = inv[(inv["invoice_ts"] >= cutoff) & (inv["invoice_ts"] < end) & ~inv["is_cancellation"]]
    bought = set(fut["customer_id"].unique())
    return pd.Series(np.where(customers.isin(list(bought)), 0, 1), index=customers, name="inactive")


def snapshot(inv: pd.DataFrame, cutoff: pd.Timestamp, horizon: int = HORIZON_DAYS) -> pd.DataFrame:
    x = build_features(inv, cutoff)
    y = build_labels(inv, cutoff, x.index, horizon)
    return x.assign(inactive=y, cutoff=pd.Timestamp(cutoff))
