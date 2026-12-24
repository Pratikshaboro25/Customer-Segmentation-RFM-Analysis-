import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from common import BLUES, SERIES, chart, download, load_csv, load_parquet, note, pct, setup

setup("Cohort & Retention Analysis",
      "Cohort = month of first purchase. Retained in month k = placed at least one order in cohort month + k.")
co = load_parquet("cohort_retention")
cust = load_parquet("customers")

f1, f2, f3 = st.columns([1.3, 1, 1])
include_first = f1.toggle("Include Dec 2009 cohort", value=False,
                          help="Dec 2009 is the first month of data, so its 'cohort' includes long-standing customers")
max_m = f2.slider("Months shown", 6, 24, 12)
min_size = f3.number_input("Minimum cohort size", min_value=1, max_value=1000, value=50, step=10)

d = co.copy()
if not include_first:
    d = d[d["cohort_month"] != pd.Timestamp("2009-12-01")]
d = d[(d["month_index"] <= max_m) & (d["cohort_size"] >= min_size)]
if d.empty:
    st.warning("No cohorts match these settings.")
    st.stop()

mat = d.pivot(index="cohort_month", columns="month_index", values="retention").sort_index()
size = d.groupby("cohort_month")["cohort_size"].first().reindex(mat.index)
ylab = [f"{m:%b %Y} (n={n:,})" for m, n in zip(mat.index, size, strict=True)]
z = mat.drop(columns=[0], errors="ignore")
xlab = [f"M{c}" for c in z.columns]
observed = z.notna().to_numpy()
zv = z.to_numpy()
txt = np.where(observed, np.vectorize(lambda v: f"{v * 100:.0f}")(np.nan_to_num(zv)), "")
zmax = float(np.nanmax(zv)) if observed.any() else 1.0
fig = go.Figure()
# Cells whose calendar month is after Nov 2011 (the last full month) cannot be observed: neutral grey, no value.
fig.add_trace(go.Heatmap(
    z=np.where(observed, np.nan, 1.0), x=xlab, y=ylab, colorscale=[[0, "#e9eaed"], [1, "#e9eaed"]], showscale=False,
    xgap=2, ygap=2, hovertemplate="%{y}<br>Month %{x}: not yet observable<extra></extra>"))
fig.add_trace(go.Heatmap(
    z=zv, x=xlab, y=ylab, colorscale=[[0, "#f7fafe"], [0.5, BLUES[3]], [1, BLUES[6]]],
    zmin=0, zmax=zmax, text=txt, texttemplate="%{text}", textfont=dict(size=10), xgap=2, ygap=2,
    colorbar=dict(title="Retained", tickformat=".0%", thickness=12),
    hovertemplate="%{y}<br>Month %{x}: %{z:.1%} retained (fully observed)<extra></extra>"))
fig.update_layout(title="Monthly retention by acquisition cohort (% of cohort ordering in month k)",
                  yaxis_autorange="reversed", xaxis_side="top")
chart(fig, "heat", max(380, 22 * len(ylab) + 120))
n_zero = int(((zv == 0) & observed).sum())
note("Only fully observed months are used: the data ends on 9 Dec 2011, so December 2011 is excluded as a cohort and as "
     "an activity month (Nov 2011 is the last full month). Numbered cells are observed, including true zeros "
     f"({n_zero} in this view); grey cells are not yet observable.")

# Size-weighted average retention: for each month k, sum of retained customers / sum of cohort sizes, over the cohorts
# for which month k is fully observed. Observed zeros count; unobservable cohorts are left out of both sums.
curve = (d[d["month_index"] > 0].groupby("month_index")[["active_customers", "cohort_size"]].sum()
         .assign(retention=lambda t: t["active_customers"] / t["cohort_size"]).reset_index())
left, right = st.columns(2)
with left:
    fig = go.Figure(go.Scatter(x=curve["month_index"], y=curve["retention"], mode="lines+markers",
                               line=dict(color=SERIES[0], width=2), marker=dict(size=8),
                               hovertemplate="Month %{x}<br>%{y:.1%} of customers ordered<extra></extra>"))
    fig.update_layout(title="Average retention curve (size-weighted, fully observed months)", xaxis_title="Months since first purchase",
                      yaxis_tickformat=".0%", xaxis_dtick=2, yaxis_rangemode="tozero")
    chart(fig, "curve", 320)
with right:
    bands = pd.cut(cust["orders"], [0, 1, 2, 4, 9, np.inf], labels=["1", "2", "3–4", "5–9", "10+"])
    dist = bands.value_counts(sort=False)
    fig = go.Figure(go.Bar(x=dist.index.astype(str), y=dist.values, marker_color=SERIES[0],
                           text=[pct(v / dist.sum(), 0) for v in dist.values], textposition="outside",
                           hovertemplate="%{x} orders: %{y:,} customers<extra></extra>"))
    fig.update_layout(title="Customers by number of orders (Dec 2009 – Dec 2011)", xaxis_title="Orders", xaxis_type="category",
                      yaxis_range=[0, dist.max() * 1.15])
    chart(fig, "freq", 320)

rp = load_csv("sql_repeat_purchase").iloc[0]
c = st.columns(4)
c[0].metric("Repeat purchase rate", pct(rp["repeat_rate"]), border=True, help="Customers with 2+ orders over the full period")
c[1].metric("Median days to 2nd order", f"{rp['median_days_to_second']:.0f}", border=True,
            help="Among customers who placed a second order")
c[2].metric("2nd order within 90 days", pct(rp["share_second_within_90d"]), border=True,
            help="Of customers who placed a second order")
c[3].metric("Median gap between orders", f"{cust['median_gap_days'].median():.0f} days", border=True,
            help="Median of each repeat customer's median gap between consecutive orders")

download(d, "customeriq_cohort_retention.csv", "Download cohort table")
