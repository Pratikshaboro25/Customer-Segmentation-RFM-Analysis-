import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from common import SERIES, chart, download, gbp, load_csv, load_parquet, note, pct, setup

from customeriq.metrics import filter_invoices, kpis, monthly

setup("Executive Overview", "Identified customers only, after cleaning. Net revenue = purchases minus returns.")

inv = load_parquet("invoices")
cust = load_parquet("customers")
first_purchase = cust.set_index("customer_id")["first_purchase"]
dmin, dmax = inv["invoice_ts"].min().date(), inv["invoice_ts"].max().date()

f1, f2 = st.columns([1, 2])
with f1:
    dr = st.date_input("Date range", value=(dmin, dmax), min_value=dmin, max_value=dmax, format="DD/MM/YYYY")
with f2:
    countries = sorted(inv["country"].dropna().unique())
    sel = st.multiselect("Country", countries, placeholder="All countries")

if not isinstance(dr, tuple) or len(dr) != 2:
    st.info("Select both a start and an end date.")
    st.stop()
view = filter_invoices(inv, dr[0], dr[1], sel)
if view.empty:
    st.warning("No invoices match these filters.")
    st.stop()

k = kpis(view)
c = st.columns(6)
c[0].metric("Customers", f"{k['customers']:,}", border=True, help="Distinct customer IDs with at least one purchase in the range")
c[1].metric("Net revenue", gbp(k["net_revenue"]), border=True, help="Purchase value minus returns (cancellation invoices)")
c[2].metric("Orders", f"{k['orders']:,}", border=True, help="Purchase invoices")
c[3].metric("Avg order value", gbp(k["aov"]), border=True, help="Gross purchase value / purchase invoices")
c[4].metric("Repeat purchase rate", pct(k["repeat_rate"]), border=True,
            help="Share of customers with 2+ purchase invoices within the selected range")
c[5].metric("Return rate", pct(k["return_rate"]), border=True, help="Returns / gross purchase value")

m = monthly(view, first_purchase)
left, right = st.columns(2)
with left:
    fig = go.Figure(go.Bar(x=m["month"], y=m["net_revenue"], marker_color=SERIES[0], name="Net revenue",
                           hovertemplate="%{x|%b %Y}<br>Net revenue £%{y:,.0f}<extra></extra>"))
    fig.update_layout(title="Net revenue by month", yaxis_tickprefix="£", yaxis_tickformat="~s")
    chart(fig, "rev", 340)
with right:
    fig = go.Figure()
    fig.add_scatter(x=m["month"], y=m["active_customers"], name="Active customers", mode="lines+markers",
                    line=dict(color=SERIES[0], width=2), marker=dict(size=8),
                    hovertemplate="%{x|%b %Y}<br>Active %{y:,}<extra></extra>")
    fig.add_scatter(x=m["month"], y=m["new_customers"], name="New customers", mode="lines+markers",
                    line=dict(color=SERIES[1], width=2), marker=dict(size=8),
                    hovertemplate="%{x|%b %Y}<br>New %{y:,}<extra></extra>")
    fig.update_layout(title="Active and new customers by month", hovermode="x unified")
    chart(fig, "cust", 340)
note("December 2011 covers 1–9 Dec only. December 2009 'new' customers include accounts that were already buying "
     "before the data starts, so acquisition in that month is overstated.")

st.subheader("Revenue concentration")
per = view.groupby("customer_id")["value"].sum().sort_values(ascending=False)
total = per.sum()
rows = []
for share in (0.01, 0.05, 0.10, 0.20, 0.50):
    n = max(1, int(round(share * len(per))))
    rows.append({"Top customers": f"Top {share:.0%}", "Customers": n, "Revenue share": per.iloc[:n].sum() / total})
conc = pd.DataFrame(rows)
a, b = st.columns([3, 2])
with a:
    fig = go.Figure(go.Bar(x=conc["Revenue share"], y=conc["Top customers"], orientation="h", marker_color=SERIES[0],
                           text=[pct(v) for v in conc["Revenue share"]], textposition="outside",
                           customdata=conc["Customers"],
                           hovertemplate="%{y}: %{customdata:,} customers<br>%{x:.1%} of net revenue<extra></extra>"))
    fig.update_layout(title="Share of net revenue from the top customers", xaxis_tickformat=".0%",
                      xaxis_range=[0, 1.08], yaxis_autorange="reversed")
    chart(fig, "conc", 300)
with b:
    by_country = (view.groupby("country").agg(customers=("customer_id", "nunique"), net_revenue=("value", "sum"))
                  .sort_values("net_revenue", ascending=False).head(8).reset_index())
    by_country["share"] = by_country["net_revenue"] / view["value"].sum()
    st.dataframe(by_country, hide_index=True, column_config={
        "country": "Country", "customers": st.column_config.NumberColumn("Customers", format="%d"),
        "net_revenue": st.column_config.NumberColumn("Net revenue", format="£%.0f"),
        "share": st.column_config.ProgressColumn("Share", format="percent", min_value=0, max_value=1)})

with st.expander("How the data was cleaned (every source row is accounted for)"):
    cs = load_csv("cleaning_summary")
    rules = {
        "sale": "Kept",
        "missing_customer": "Excluded from customer analytics (cannot be linked to a customer)",
        "duplicate": "Dropped: identical on all 8 columns to an earlier row, incl. the 1–9 Dec 2010 overlap between sheets",
        "return": "Kept as negative value and netted against the customer's purchases",
        "non_merchandise": "Dropped: postage, fees, manual adjustments, vouchers, test codes",
        "invalid_price": "Dropped: price ≤ 0",
        "invalid_quantity": "Dropped: quantity ≤ 0 on a non-cancellation invoice",
    }
    cs["treatment"] = cs["line_status"].map(rules)
    st.dataframe(cs, hide_index=True, column_config={
        "line_status": "Status", "lines": st.column_config.NumberColumn("Rows", format="%d"),
        "line_value": st.column_config.NumberColumn("Value (£)", format="%.0f"),
        "sheet_overlap_lines": st.column_config.NumberColumn("Of which sheet overlap", format="%d"),
        "treatment": "Treatment"})
    note("Statuses are assigned in order (duplicate → missing customer → non-merchandise → price → quantity → return), "
         "so each row is counted once. Within-sheet identical rows are treated as duplicates; this is a conservative "
         "choice because the source has no line ID to prove otherwise.")

download(m, "customeriq_monthly_kpis.csv", "Download monthly KPIs")
