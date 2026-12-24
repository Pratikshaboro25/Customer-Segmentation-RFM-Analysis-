"""KPI formulas shared by the pipeline, the tests and the dashboard.

All functions take the invoice table: one row per invoice with columns
customer_id, invoice_ts, country, is_cancellation, value (negative for returns).
"""

from __future__ import annotations

import pandas as pd


def filter_invoices(inv: pd.DataFrame, start=None, end=None, countries=None) -> pd.DataFrame:
    out = inv
    if start is not None:
        out = out[out["invoice_ts"] >= pd.Timestamp(start)]
    if end is not None:
        out = out[out["invoice_ts"] < pd.Timestamp(end) + pd.Timedelta(days=1)]
    if countries:
        out = out[out["country"].isin(list(countries))]
    return out


def kpis(inv: pd.DataFrame) -> dict:
    """Headline KPIs for any slice of invoices.

    customers        distinct IDs with >= 1 purchase invoice in the slice
    gross_revenue    sum of purchase invoice values
    returns          value of cancellation invoices (positive number)
    net_revenue      gross_revenue - returns
    orders           purchase invoices
    aov              gross_revenue / orders (returns excluded: value of orders as placed)
    repeat_rate      share of customers with >= 2 purchase invoices in the slice
    return_rate      returns / gross_revenue
    """
    purchases = inv[~inv["is_cancellation"]]
    returns = -inv.loc[inv["is_cancellation"], "value"].sum()
    gross = purchases["value"].sum()
    orders = len(purchases)
    per_cust = purchases.groupby("customer_id").size()
    customers = int(per_cust.size)
    return {
        "customers": customers,
        "gross_revenue": float(gross),
        "returns": float(returns),
        "net_revenue": float(gross - returns),
        "orders": int(orders),
        "aov": float(gross / orders) if orders else float("nan"),
        "repeat_rate": float((per_cust >= 2).mean()) if customers else float("nan"),
        "return_rate": float(returns / gross) if gross else float("nan"),
    }


def monthly(inv: pd.DataFrame, first_purchase: pd.Series | None = None) -> pd.DataFrame:
    """Monthly gross/net revenue, orders, active customers and (optionally) new customers.

    first_purchase: customer_id -> first purchase timestamp over the full history, so that
    "new" means first-ever purchase, not first within the filtered slice.
    """
    if inv.empty:
        return pd.DataFrame(columns=["month", "gross_revenue", "net_revenue", "orders", "active_customers", "new_customers"])
    df = inv.assign(month=inv["invoice_ts"].dt.to_period("M").dt.to_timestamp())
    p = df[~df["is_cancellation"]]
    out = pd.DataFrame({
        "gross_revenue": p.groupby("month")["value"].sum(),
        "net_revenue": df.groupby("month")["value"].sum(),
        "orders": p.groupby("month").size(),
        "active_customers": p.groupby("month")["customer_id"].nunique(),
    }).fillna(0)
    if first_purchase is not None:
        fm = first_purchase.dt.to_period("M").dt.to_timestamp()
        ids = p["customer_id"].unique()
        new = fm[fm.index.isin(ids)].value_counts()
        out["new_customers"] = new.reindex(out.index).fillna(0).astype(int)
    return out.reset_index()
