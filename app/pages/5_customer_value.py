import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from common import CUSTOMER_COLUMNS, SERIES, chart, customers_view, download, gbp, load_parquet, note, pct, setup, summary

setup("Customer Value", "Historical spend for every customer, and observed 365-day net revenue where a full year "
                        "after the first purchase is in the data.")
cust = load_parquet("customers")
inv = load_parquet("invoices")
S = summary()

net = cust["net_revenue"].sort_values(ascending=False)
top10 = net.iloc[: int(round(0.1 * len(net)))].sum() / net.sum()
clv = cust["observed_365d_revenue"].dropna()
c = st.columns(4)
c[0].metric("Median net spend per customer", gbp(net.median()), border=True, help="Dec 2009 – Dec 2011, after returns")
c[1].metric("Top 10% share of revenue", pct(top10), border=True)
c[2].metric("Median observed 365-day revenue", gbp(clv.median()), border=True,
            help="Net revenue from first purchase to 365 days later; customers whose first purchase is on or before 9 Dec 2010")
c[3].metric("Mean observed 365-day revenue", gbp(clv.mean()), border=True, help=f"{len(clv):,} eligible customers; large accounts pull the mean up")
note("Observed 365-day net revenue = purchases minus returns from the first observed purchase up to 365 days later. "
     "It is a historical measure, not predicted lifetime value: no model projects future spend. Returns dated before "
     "the first observed purchase are excluded. It is undefined for customers acquired after 9 Dec 2010, whose first "
     "365 days are not fully in the data. Dec 2009 'first purchases' include existing customers.")

left, right = st.columns(2)
with left:
    cum_rev = net.cumsum().to_numpy() / net.sum()
    cum_cust = np.arange(1, len(net) + 1) / len(net)
    idx = np.unique(np.linspace(0, len(net) - 1, 400).astype(int))
    fig = go.Figure(go.Scatter(x=cum_cust[idx], y=cum_rev[idx], mode="lines", line=dict(color=SERIES[0], width=2),
                               hovertemplate="Top %{x:.0%} of customers<br>%{y:.1%} of net revenue<extra></extra>"))
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color="#c4c4c4", dash="dot", width=1), hoverinfo="skip", showlegend=False)
    fig.update_layout(title="Cumulative revenue by customer rank (Pareto curve)", xaxis_title="Share of customers (highest spend first)",
                      yaxis_title="Share of net revenue", xaxis_tickformat=".0%", yaxis_tickformat=".0%", showlegend=False)
    chart(fig, "pareto", 340)
with right:
    eligible = cust[cust["observed_365d_revenue"].notna() & (cust["cohort_month"] > pd.Timestamp("2009-12-01"))]
    by = eligible.groupby("cohort_month").agg(customers=("customer_id", "size"), median=("observed_365d_revenue", "median")).reset_index()
    fig = go.Figure(go.Bar(x=by["cohort_month"], y=by["median"], marker_color=SERIES[0], customdata=by["customers"],
                           hovertemplate="%{x|%b %Y} cohort (n=%{customdata:,})<br>Median observed 365-day revenue £%{y:,.0f}<extra></extra>"))
    fig.update_layout(title="Median observed 365-day net revenue by acquisition month (Jan–Dec 2010)", yaxis_tickprefix="£")
    chart(fig, "clvc", 340)

st.subheader("Customer lookup")
ids = cust.sort_values("net_revenue", ascending=False)["customer_id"].tolist()
pick = st.selectbox("Customer ID (sorted by net revenue; type to search)", ids, index=None, placeholder="Type a customer ID")
if pick:
    h = cust[cust["customer_id"] == pick].iloc[0]
    st.markdown(f"**Customer {pick}** · {h.country} · {h.segment} · first order {h.first_purchase:%d %b %Y} · "
                f"last order {h.last_purchase:%d %b %Y}")
    k = st.columns(5)
    k[0].metric("Orders", int(h.orders), border=True)
    k[1].metric("Net revenue", gbp(h.net_revenue), border=True)
    k[2].metric("Returns", gbp(h.returns_value), border=True)
    k[3].metric("AOV", gbp(h.aov), border=True)
    k[4].metric("Observed 365-day revenue", "Not observable" if pd.isna(h.observed_365d_revenue) else gbp(h.observed_365d_revenue), border=True)
    hist = inv[inv["customer_id"] == pick].assign(month=lambda d: d["invoice_ts"].dt.to_period("M").dt.to_timestamp())
    mm = hist.groupby("month")["value"].sum().reindex(
        pd.date_range("2009-12-01", "2011-12-01", freq="MS"), fill_value=0).rename_axis("month").reset_index()
    fig = go.Figure(go.Bar(x=mm["month"], y=mm["value"], marker_color=[SERIES[0] if v >= 0 else SERIES[7] for v in mm["value"]],
                           hovertemplate="%{x|%b %Y}<br>Net £%{y:,.2f}<extra></extra>"))
    fig.update_layout(title="Net spend by month (returns shown below zero)", yaxis_tickprefix="£")
    chart(fig, "hist", 300)

st.subheader("Highest-value customers")
n = st.slider("Show top", 10, 200, 25, 5)
top = customers_view(cust.sort_values("net_revenue", ascending=False).head(n))
st.dataframe(top, hide_index=True, column_config=CUSTOMER_COLUMNS)
download(top, "customeriq_top_customers.csv", "Download top customers")
_ = S
