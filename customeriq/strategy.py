"""Segment-level retention playbook: measured segment facts + recommended actions.

Facts (size, revenue, AOV, frequency, risk) are computed from data. Strategies and KPIs are
recommendations, not results.
"""

from __future__ import annotations

import pandas as pd

from .rfm import SEGMENT_ORDER

PLAYBOOK = {
    "Champions": ("Protect: early access, account manager for top accounts, no blanket discounts",
                  "Repeat rate, orders per customer, share of revenue retained"),
    "Loyal": ("Grow basket: cross-sell related ranges, volume tiers to lift order value",
              "AOV, categories per order, 90-day repeat rate"),
    "New Customers": ("Win the second order: onboarding sequence and a time-boxed second-order offer",
                      "Second-order rate within 60 days, time to second order"),
    "Promising": ("Build habit: replenishment reminders timed to the customer's usual order gap",
                  "Orders per customer, move-up rate to Loyal"),
    "At Risk": ("Win back now: personal outreach, reorder of past items, small targeted incentive",
                "Reactivation rate vs. holdout, revenue per contacted customer"),
    "Can't Lose": ("Priority win-back: direct call or account review before any discount",
                   "Reactivation rate, recovered revenue vs. holdout"),
    "Hibernating": ("Low-cost reactivation: seasonal email only; avoid paid incentives",
                    "Reactivation rate, cost per reactivated customer"),
    "Lost": ("Suppress from paid campaigns; include only in low-cost seasonal broadcasts",
             "Cost saved, unsubscribe rate"),
}


def segment_table(cust: pd.DataFrame) -> pd.DataFrame:
    total_rev = cust["net_revenue"].sum()
    g = cust.groupby("segment")
    t = pd.DataFrame({
        "customers": g.size(),
        "net_revenue": g["net_revenue"].sum(),
        "aov": g["gross_revenue"].sum() / g["orders"].sum(),
        "avg_orders": g["orders"].mean(),
        "median_recency_days": g["recency_days"].median(),
        "scored_customers": g["inactivity_prob"].count(),
        "mean_inactivity_prob": g["inactivity_prob"].mean(),
        "flagged_share": g["inactivity_flag"].mean(),
        "risk_weighted_revenue": g["risk_weighted_revenue"].sum(min_count=1),
    })
    t["customer_share"] = t["customers"] / t["customers"].sum()
    t["revenue_share"] = t["net_revenue"] / total_rev
    t["strategy"] = [PLAYBOOK[s][0] for s in t.index]
    t["kpis"] = [PLAYBOOK[s][1] for s in t.index]
    order = [s for s in SEGMENT_ORDER if s in t.index]
    return t.loc[order].reset_index().rename(columns={"index": "segment"})
