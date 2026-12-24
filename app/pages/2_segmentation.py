import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from common import (
    BLUES,
    CUSTOMER_COLUMNS,
    RWR_HELP,
    SCORE_HELP,
    SERIES,
    chart,
    customers_view,
    download,
    gbp,
    load_csv,
    load_parquet,
    note,
    setup,
    summary,
)

from customeriq import clustering
from customeriq.rfm import SEGMENT_ORDER, SEGMENT_RULES

setup("Customer Segmentation", "Rule-based RFM segments for action, K-Means to test whether the data has natural groups.")
cust = load_parquet("customers")
S = summary()

tab_rfm, tab_km = st.tabs(["RFM segments", "K-Means clusters"])

with tab_rfm:
    f1, f2, f3 = st.columns([2, 2, 1.4])
    segs = f1.multiselect("Segment", SEGMENT_ORDER, placeholder="All segments")
    countries = f2.multiselect("Country", sorted(cust["country"].unique()), placeholder="All countries")
    search = f3.text_input("Find customer ID", placeholder="e.g. 12347").strip()
    view = cust
    if segs:
        view = view[view["segment"].isin(segs)]
    if countries:
        view = view[view["country"].isin(countries)]

    if search:
        hit = cust[cust["customer_id"] == search]
        if hit.empty:
            st.warning(f"No customer with ID {search}.")
        else:
            h = hit.iloc[0]
            st.markdown(f"**Customer {h.customer_id}** · {h.country} · segment **{h.segment}** · cluster {h.cluster_label}")
            cc = st.columns(5)
            cc[0].metric("Orders", int(h.orders), border=True)
            cc[1].metric("Net revenue", gbp(h.net_revenue), border=True)
            cc[2].metric("Days since last order", int(h.recency_days), border=True)
            cc[3].metric("RFM score", h.rfm_code, border=True)
            cc[4].metric("Inactivity score", "Out of scope" if pd.isna(h.inactivity_prob) else f"{h.inactivity_prob:.2f}",
                         border=True, help=SCORE_HELP)

    if view.empty:
        st.warning("No customers match these filters.")
    else:
        g = view.groupby("segment").agg(customers=("customer_id", "size"), revenue=("net_revenue", "sum"))
        g = g.reindex([s for s in SEGMENT_ORDER if s in g.index])
        g["customer_share"] = g["customers"] / g["customers"].sum()
        g["revenue_share"] = g["revenue"] / g["revenue"].sum()
        fig = go.Figure()
        fig.add_bar(y=g.index, x=g["customer_share"], name="Share of customers", orientation="h", marker_color=BLUES[2],
                    customdata=g["customers"], hovertemplate="%{y}<br>%{customdata:,} customers (%{x:.1%})<extra></extra>")
        fig.add_bar(y=g.index, x=g["revenue_share"], name="Share of net revenue", orientation="h", marker_color=BLUES[5],
                    customdata=g["revenue"], hovertemplate="%{y}<br>£%{customdata:,.0f} (%{x:.1%})<extra></extra>")
        fig.update_layout(title="Customers vs revenue by segment", barmode="group", xaxis_tickformat=".0%",
                          yaxis_autorange="reversed", bargroupgap=0.08)
        chart(fig, "segshare", 380)

    st.subheader("Segment playbook")
    t = load_csv("segment_strategy")
    st.dataframe(t, hide_index=True, column_order=[
        "segment", "customers", "customer_share", "net_revenue", "revenue_share", "aov", "avg_orders",
        "median_recency_days", "mean_inactivity_prob", "risk_weighted_revenue", "strategy", "kpis"], column_config={
        "segment": "Segment", "customers": st.column_config.NumberColumn("Customers", format="%d"),
        "customer_share": st.column_config.NumberColumn("% customers", format="percent"),
        "net_revenue": st.column_config.NumberColumn("Net revenue", format="£%.0f"),
        "revenue_share": st.column_config.NumberColumn("% revenue", format="percent"),
        "aov": st.column_config.NumberColumn("AOV", format="£%.0f"),
        "avg_orders": st.column_config.NumberColumn("Avg orders", format="%.1f"),
        "median_recency_days": st.column_config.NumberColumn("Median days since order", format="%.0f"),
        "mean_inactivity_prob": st.column_config.NumberColumn("Avg inactivity score", format="%.2f",
                                                              help="Mean model score; blank where no customer is in scope"),
        "risk_weighted_revenue": st.column_config.NumberColumn("Risk-weighted historical revenue", format="£%.0f",
                                                         help="Sum per segment. " + RWR_HELP),
        "strategy": st.column_config.TextColumn("Recommended action", width="large"),
        "kpis": st.column_config.TextColumn("KPIs to track", width="medium")})
    note("Size, revenue, AOV, frequency and risk are computed from data. Actions and KPIs are recommendations, not "
         "measured outcomes. 'Lost' customers have no purchase in the last 365 days, so the model does not score them.")
    download(t, "customeriq_segment_playbook.csv", "Download playbook", key="dl_play")

    with st.expander("Segment definitions"):
        st.dataframe(pd.DataFrame(SEGMENT_RULES, columns=["Segment", "Definition"]), hide_index=True)
        note("R and M are quintile scores (5 = most recent / highest spend). F uses fixed order-count bands "
             "(1, 2, 3–4, 5–9, 10+) because 28% of customers have exactly one order, which makes frequency quintiles "
             "split identical customers at random.")

    st.subheader(f"Customers ({len(view):,})")
    tbl = customers_view(view).sort_values("Net revenue (£)", ascending=False)
    st.dataframe(tbl, hide_index=True, height=320, column_config=CUSTOMER_COLUMNS)
    download(tbl, "customeriq_customers.csv", "Download customers", key="dl_cust")

with tab_km:
    km = S["kmeans"]
    scan = load_csv("kmeans_scan")
    prof = load_csv("cluster_profile")
    c = st.columns(4)
    c[0].metric("Chosen k", km["k"], border=True)
    c[1].metric("Silhouette at chosen k", f"{km['silhouette']:.3f}", border=True,
                help="-1 to 1; higher = better separated clusters")
    c[2].metric("Stability across seeds (ARI)", f"{km['stability_ari']:.2f}", border=True,
                help="Adjusted Rand index between runs with 5 random seeds; 1 = identical")
    c[3].metric("Agreement with RFM segments (ARI)", f"{km['segment_cluster_ari']:.2f}", border=True,
                help="0 = no agreement beyond chance, 1 = identical partitions")
    left, right = st.columns(2)
    with left:
        fig = go.Figure(go.Scatter(x=scan["k"], y=scan["inertia"], mode="lines+markers", line=dict(color=SERIES[0], width=2),
                                   marker=dict(size=8), hovertemplate="k = %{x}<br>Inertia %{y:,.0f}<extra></extra>"))
        fig.update_layout(title="Elbow: within-cluster sum of squares", xaxis_title="k", xaxis_dtick=1)
        chart(fig, "elbow", 300)
    with right:
        colors = [SERIES[1] if k == km["k"] else SERIES[0] for k in scan["k"]]
        fig = go.Figure(go.Bar(x=scan["k"], y=scan["silhouette"], marker_color=colors,
                               hovertemplate="k = %{x}<br>Silhouette %{y:.3f}<extra></extra>"))
        fig.update_layout(title="Silhouette score by k (chosen k highlighted)", xaxis_title="k", xaxis_dtick=1)
        chart(fig, "sil", 300)
    note(f"Features: log(1+recency), log(1+orders), log(1+net revenue), standardised. The silhouette score peaks at "
         f"k = {km['k']} ({km['silhouette']:.3f}) and no larger k comes within 0.02 of it, and the elbow has no sharp bend. "
         "The honest reading: the data has one strong divide (active, high-value vs lapsed, low-value) and otherwise "
         "forms a continuum. That is why the finer RFM segments are business cuts, not natural clusters.")

    a, b = st.columns([3, 2])
    with a:
        plot = cust.sample(min(len(cust), 4000), random_state=0)
        fig = go.Figure()
        for i, (lab, d) in enumerate(plot.groupby("cluster_label")):
            fig.add_scatter(x=d["pc1"], y=d["pc2"], mode="markers", name=lab,
                            marker=dict(size=8, color=SERIES[i], opacity=0.6, line=dict(width=1, color="#ffffff")),
                            customdata=np.stack([d["customer_id"], d["segment"], d["orders"], d["net_revenue"]], axis=1),
                            hovertemplate="Customer %{customdata[0]}<br>%{customdata[1]}<br>%{customdata[2]} orders, "
                                          "£%{customdata[3]:,.0f}<extra></extra>")
        ev = S["kmeans"]["pca_explained"]
        fig.update_layout(title="Clusters on the first two principal components",
                          xaxis_title=f"PC1 ({ev[0]:.0%} of variance)", yaxis_title=f"PC2 ({ev[1]:.0%})")
        chart(fig, "pca", 400)
    with b:
        st.dataframe(prof, hide_index=True, column_order=["cluster_label", "customers", "median_recency_days",
                                                          "median_orders", "median_net_revenue", "revenue_share"],
                     column_config={"cluster_label": "Cluster", "customers": "Customers",
                                    "median_recency_days": st.column_config.NumberColumn("Median days since order", format="%.0f"),
                                    "median_orders": st.column_config.NumberColumn("Median orders", format="%.0f"),
                                    "median_net_revenue": st.column_config.NumberColumn("Median net revenue", format="£%.0f"),
                                    "revenue_share": st.column_config.NumberColumn("% revenue", format="percent")})
        ct = load_csv("segment_vs_cluster", index_col=0).reindex(SEGMENT_ORDER)
        st.dataframe(ct, column_config={"_index": "RFM segment"})
        note("Each RFM segment sits mostly inside one cluster; Loyal and Promising split across both.")

    st.subheader("Explore another k")
    note("For exploration only: the chosen solution above is the one the silhouette score supports.")
    k_alt = st.slider("Number of clusters", 2, 8, 4)

    @st.cache_data(show_spinner="Fitting K-Means…")
    def alt(k: int):
        labels, p = clustering.solution(cust, k)
        return labels, p

    labels, p = alt(k_alt)
    sil = scan.loc[scan["k"] == k_alt, "silhouette"].iloc[0]
    st.caption(f"k = {k_alt}: silhouette {sil:.3f}")
    st.dataframe(p.reset_index(drop=True), hide_index=True, column_order=[
        "cluster_label", "customers", "median_recency_days", "median_orders", "median_net_revenue", "revenue_share"],
        column_config={"cluster_label": "Cluster", "revenue_share": st.column_config.NumberColumn("% revenue", format="percent"),
                       "median_net_revenue": st.column_config.NumberColumn("Median net revenue", format="£%.0f")})
