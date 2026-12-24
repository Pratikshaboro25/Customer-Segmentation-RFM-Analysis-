"""CustomerIQ: customer intelligence and retention analytics (UCI Online Retail II)."""

import streamlit as st

st.set_page_config(page_title="CustomerIQ", page_icon=":material/insights:", layout="wide")

pages = [
    st.Page("pages/1_executive_overview.py", title="Executive Overview", icon=":material/dashboard:", default=True),
    st.Page("pages/2_segmentation.py", url_path="segmentation", title="Customer Segmentation", icon=":material/donut_small:"),
    st.Page("pages/3_cohorts.py", url_path="cohorts", title="Cohort & Retention", icon=":material/grid_on:"),
    st.Page("pages/4_inactivity.py", url_path="inactivity", title="Inactivity Prediction", icon=":material/trending_down:"),
    st.Page("pages/5_customer_value.py", url_path="value", title="Customer Value", icon=":material/payments:"),
    st.Page("pages/6_campaign_simulator.py", url_path="simulator", title="Campaign Simulator", icon=":material/calculate:"),
]
nav = st.navigation(pages)
with st.sidebar:
    st.caption(
        "Data: UCI Online Retail II (Chen, 2012), CC BY 4.0. UK online gift wholesaler, "
        "1 Dec 2009 – 9 Dec 2011. Amounts in GBP."
    )
nav.run()
