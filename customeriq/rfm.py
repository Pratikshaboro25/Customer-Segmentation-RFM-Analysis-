"""RFM scoring and rule-based segments."""

from __future__ import annotations

import pandas as pd

from .config import F_BANDS

# Business definitions. R and F are 1-5 scores (5 = most recent / most orders).
SEGMENT_RULES = [
    ("Champions", "Bought recently and order often (R 4-5, F 4-5)"),
    ("Loyal", "Regular buyers who are still active (R 3-5, F 3-5, not Champions)"),
    ("New Customers", "First order was recent (R 4-5, F 1)"),
    ("Promising", "Recent but few orders (R 4-5 with F 2, or R 3 with F 1-2)"),
    ("At Risk", "Used to order regularly but have gone quiet (R 1-2, F 3-5, M 1-4)"),
    ("Can't Lose", "High spenders who ordered regularly and have gone quiet (R 1-2, F 4-5, M 5)"),
    ("Hibernating", "Few orders, a while ago (R 2, F 1-2)"),
    ("Lost", "Few orders, long ago (R 1, F 1-2)"),
]
SEGMENT_ORDER = [s for s, _ in SEGMENT_RULES]


def f_score(orders: pd.Series) -> pd.Series:
    out = pd.Series(0, index=orders.index, dtype=int)
    for lo, hi, score in F_BANDS:
        out[(orders >= lo) & (orders <= hi)] = score
    if (out == 0).any():
        raise ValueError("orders must be >= 1")
    return out


def score(customers: pd.DataFrame) -> pd.DataFrame:
    """Add R, F, M scores. R and M are quintiles; F uses fixed order-count bands."""
    if customers.empty:
        return customers.assign(r_score=pd.Series(dtype=int), f_score=pd.Series(dtype=int), m_score=pd.Series(dtype=int))
    df = customers.copy()
    # Lower recency is better, so labels run 5..1. Ties stay in the same bin.
    df["r_score"] = pd.qcut(df["recency_days"], 5, labels=[5, 4, 3, 2, 1], duplicates="raise").astype(int)
    df["f_score"] = f_score(df["orders"])
    df["m_score"] = pd.qcut(df["net_revenue"], 5, labels=[1, 2, 3, 4, 5]).astype(int)
    df["rfm_code"] = df["r_score"].astype(str) + df["f_score"].astype(str) + df["m_score"].astype(str)
    return df


def segment_one(r: int, f: int, m: int) -> str:
    if r >= 4 and f >= 4:
        return "Champions"
    if r >= 3 and f >= 3:
        return "Loyal"
    if r >= 4 and f == 1:
        return "New Customers"
    if r >= 3:
        return "Promising"
    if f >= 4 and m == 5:
        return "Can't Lose"
    if f >= 3:
        return "At Risk"
    return "Hibernating" if r == 2 else "Lost"


def segment(scored: pd.DataFrame) -> pd.Series:
    return pd.Series(
        [segment_one(r, f, m) for r, f, m in zip(scored["r_score"], scored["f_score"], scored["m_score"], strict=True)],
        index=scored.index, name="segment",
    )
