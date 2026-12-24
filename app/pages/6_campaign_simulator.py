import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from common import SERIES, chart, download, gbp, load_parquet, note, pct, setup

from customeriq.rfm import SEGMENT_ORDER
from customeriq.simulator import Campaign, simulate, sweep

setup("Campaign Simulator", "Estimate the economics of a retention campaign for a chosen audience.")
st.markdown("<span class='ciq-tag'>ASSUMPTION-BASED SIMULATION · NOT A MEASURED OUTCOME</span>", unsafe_allow_html=True)
note("Audience size and default AOV come from the data. Response rate, incremental orders, costs and margin are your "
     "assumptions; the dataset contains no campaign history. Validate any plan with a randomised holdout.")
cust = load_parquet("customers")

st.subheader("1 · Audience")
a1, a2 = st.columns([2, 1])
segs = a1.multiselect("Segments", SEGMENT_ORDER, default=["At Risk", "Can't Lose"])
only_flag = a2.toggle("Only customers the model flags as likely inactive", value=False,
                      help="Restricts to customers scored as of 10 Dec 2011 with an inactivity score ≥ the validation threshold")
aud = cust[cust["segment"].isin(segs)] if segs else cust.iloc[0:0]
if only_flag:
    aud = aud[aud["inactivity_flag"] == 1]
n = len(aud)
hist_aov = float(aud["gross_revenue"].sum() / aud["orders"].sum()) if n else 0.0
b = st.columns(3)
b[0].metric("Customers in audience", f"{n:,}", border=True)
b[1].metric("Historical AOV of audience", gbp(hist_aov), border=True)
b[2].metric("Their historical net revenue", gbp(aud["net_revenue"].sum()), border=True)

st.subheader("2 · Assumptions")
c1, c2, c3, c4 = st.columns(4)
cost = c1.number_input("Cost per contact (£)", 0.0, 1000.0, 1.50, 0.5)
fixed = c2.number_input("Fixed campaign cost (£)", 0.0, 1_000_000.0, 500.0, 100.0)
rr = c3.slider("Response rate", 0.0, 50.0, 5.0, 0.5, format="%.1f%%",
               help="Share of contacted customers making an incremental purchase (beyond what they would have bought anyway)") / 100
orders = c4.number_input("Incremental orders per responder", 0.0, 20.0, 1.0, 0.5)
d1, d2, d3 = st.columns(3)
aov = d1.number_input("AOV of incremental orders (£)", 0.0, 100_000.0, round(hist_aov, 2), 10.0,
                      help="Defaults to the audience's historical AOV")
margin = d2.slider("Contribution margin", 0, 100, 30, 1, format="%d%%") / 100
disc = d3.slider("Incentive (discount on those orders)", 0, 50, 10, 1, format="%d%%") / 100

camp = Campaign(customers=n, cost_per_contact=cost, fixed_cost=fixed, response_rate=rr,
                orders_per_responder=orders, aov=aov, margin=margin, discount=disc)
try:
    res = simulate(camp)
except ValueError as e:
    st.error(str(e))
    st.stop()

st.subheader("3 · Simulated result")
if n == 0:
    st.info("Choose at least one segment to size the audience.")
    st.stop()
r = st.columns(6)
r[0].metric("Responders", f"{res['responders']:,.0f}", border=True)
r[1].metric("Incremental revenue", gbp(res["incremental_revenue"]), border=True)
r[2].metric("Contribution", gbp(res["contribution"]), border=True, help="Incremental revenue × margin")
r[3].metric("Total cost", gbp(res["total_cost"]), border=True, help="Fixed + contacts + incentive")
r[4].metric("Profit", gbp(res["profit"]), border=True)
r[5].metric("ROI", "n/a" if np.isnan(res["roi"]) else pct(res["roi"], 0), border=True, help="Profit / total cost")
be = res["breakeven_response_rate"]
if np.isinf(be):
    st.warning("No break-even: the incentive is at least as large as the margin, so each extra order loses money.")
elif be > 1:
    st.warning(f"Break-even needs a response rate above 100% ({pct(be)}), so this campaign cannot pay back as specified.")
else:
    st.success(f"Break-even response rate: **{pct(be, 2)}**. Above this, the campaign makes money under these assumptions.")

hi = max(0.3, min(1.0, (be * 2 if np.isfinite(be) else 0.3), rr * 2))
grid = sweep(camp, np.linspace(0, hi, 61))
g = pd.DataFrame(grid)
fig = go.Figure(go.Scatter(x=g["response_rate"], y=g["profit"], mode="lines", line=dict(color=SERIES[0], width=2),
                           hovertemplate="Response %{x:.1%}<br>Profit £%{y:,.0f}<extra></extra>", name="Profit"))
fig.add_hline(y=0, line=dict(color="#9a9a9a", width=1))
fig.add_scatter(x=[rr], y=[res["profit"]], mode="markers", marker=dict(size=10, color=SERIES[1], line=dict(width=2, color="#fff")),
                name="Your assumption", hovertemplate="Your assumption<br>%{x:.1%} → £%{y:,.0f}<extra></extra>")
if np.isfinite(be) and be <= hi:
    fig.add_vline(x=be, line=dict(color=SERIES[1], dash="dot", width=1), annotation_text=f"Break-even {be:.1%}",
                  annotation_position="top")
fig.update_layout(title="Simulated profit across response rates", xaxis_title="Response rate", xaxis_tickformat=".0%",
                  yaxis_tickprefix="£", showlegend=False)
chart(fig, "sim", 340)

scenario = pd.DataFrame([{**{"segments": "; ".join(segs), "only_flagged": only_flag}, **camp.__dict__, **res}])
download(scenario, "customeriq_campaign_scenario.csv", "Download scenario")
