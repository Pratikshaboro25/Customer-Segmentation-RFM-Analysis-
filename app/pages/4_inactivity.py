import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from common import (
    CUSTOMER_COLUMNS,
    MODEL_COLORS,
    SEGMENT_COLORS,
    SERIES,
    chart,
    customers_view,
    download,
    gbp,
    load_csv,
    load_parquet,
    note,
    pct,
    setup,
    summary,
)
from sklearn.metrics import precision_recall_curve, roc_curve

from customeriq import config
from customeriq.rfm import SEGMENT_ORDER

setup("Customer Inactivity Prediction",
      "Will an active customer place no order in the next 90 days? A short-term inactivity signal, not confirmed churn.")
S = summary()
metrics = load_csv("model_metrics")
splits = load_csv("model_splits")
scores = load_parquet("model_test_scores")
cap = load_csv("model_capacity")
imp = load_csv("feature_importance")
cust = load_parquet("customers")
sel_model = S["model"]["selected"]

with st.expander("Problem definition", expanded=False):
    st.markdown(f"""
- **Population at each cutoff:** customers with at least one purchase in the {config.ACTIVE_LOOKBACK_DAYS} days before the cutoff.
- **Target (1 = inactive):** no purchase invoice in the {config.HORIZON_DAYS} days starting at the cutoff. Returns do not count as activity.
- **Features:** computed only from invoices before the cutoff: recency, order counts (all-time, 90 d, 365 d), 365-day net revenue,
  AOV, tenure, return ratio, products per order, UK flag.
- **Chronological split:** train on 4 quarterly cutoffs (Jun 2010 – Mar 2011), validate on 1 Jun 2011, test on 1 Sep 2011.
  Each label window ends before the next split's cutoff.
- **Model choice and threshold** use the validation set only; the test set is scored once.
""")
st.dataframe(splits, hide_index=True, column_config={
    "split": "Split", "cutoffs": "Cutoff dates", "rows": st.column_config.NumberColumn("Customer snapshots", format="%d"),
    "inactive_rate": st.column_config.NumberColumn("Inactive rate (positive class)", format="percent")})
note("Inactivity is the majority class (50–63%), so class weights are balanced. The test window (Sep–Nov) is the "
     "pre-Christmas peak, which is why its inactive rate is lower than validation.")

split = st.segmented_control("Results on", ["test", "validation"], default="test", required=True)
m = metrics[metrics["split"] == split].copy()
st.dataframe(m, hide_index=True, column_order=["model", "average_precision", "roc_auc", "precision", "recall", "f1", "flagged_rate", "threshold"],
             column_config={"model": "Model", "average_precision": st.column_config.NumberColumn("Average Precision (AP)", format="%.3f",
                                                                 help="scikit-learn average_precision_score: step-wise area "
                                                                      "under the precision–recall curve"),
                            "roc_auc": st.column_config.NumberColumn("ROC-AUC", format="%.3f"),
                            "precision": st.column_config.NumberColumn("Precision", format="%.3f"),
                            "recall": st.column_config.NumberColumn("Recall", format="%.3f"),
                            "f1": st.column_config.NumberColumn("F1", format="%.3f"),
                            "flagged_rate": st.column_config.NumberColumn("Share flagged", format="percent"),
                            "threshold": st.column_config.NumberColumn("Threshold (from validation)", format="%.3f")})
t = metrics[metrics["split"] == "test"].set_index("model")
base_pr = t.loc["Recency baseline", "average_precision"]
note(f"Selected on validation Average Precision (AP): <b>{sel_model}</b>. On the held-out test set it reaches AP "
     f"{t.loc[sel_model, 'average_precision']:.3f} vs {base_pr:.3f} for the recency-only baseline (positive rate "
     f"{t.loc[sel_model, 'base_rate']:.3f}). That is a real but modest gain: the models rank customers better than recency "
     "alone, but discrimination is moderate (ROC-AUC ≈ 0.77). Thresholds that maximise F1 flag about 80% of customers "
     "because inactivity is the majority class, so use the ranking with a contact budget (below) rather than the flag.")

y = scores["inactive"].to_numpy()
left, right = st.columns(2)
with left:
    fig = go.Figure()
    for name, col in MODEL_COLORS.items():
        p, rc, _ = precision_recall_curve(y, scores[f"p_{name}"])
        fig.add_scatter(x=rc, y=p, mode="lines", name=name, line=dict(color=col, width=2),
                        hovertemplate=f"{name}<br>Recall %{{x:.2f}}<br>Precision %{{y:.2f}}<extra></extra>")
    fig.add_hline(y=y.mean(), line=dict(color="#9a9a9a", dash="dot", width=1),
                  annotation_text=f"Positive rate {y.mean():.2f}", annotation_position="bottom left")
    fig.update_layout(title="Precision–recall curve (test)", xaxis_title="Recall", yaxis_title="Precision", yaxis_range=[0.4, 1])
    chart(fig, "pr", 340)
with right:
    fig = go.Figure()
    for name, col in MODEL_COLORS.items():
        fpr, tpr, _ = roc_curve(y, scores[f"p_{name}"])
        fig.add_scatter(x=fpr, y=tpr, mode="lines", name=name, line=dict(color=col, width=2),
                        hovertemplate=f"{name}<br>FPR %{{x:.2f}}<br>TPR %{{y:.2f}}<extra></extra>")
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color="#c4c4c4", dash="dot", width=1), showlegend=False,
                    hoverinfo="skip")
    fig.update_layout(title="ROC curve (test)", xaxis_title="False positive rate", yaxis_title="True positive rate")
    chart(fig, "roc", 340)

st.subheader("If you can only contact part of the base")
share = st.slider("Share of in-scope customers contacted (highest risk first)", 0.05, 1.0, 0.20, 0.05, format="%.2f")
cc = cap[np.isclose(cap["share_contacted"], share)]
cols = st.columns(3)
for col, name in zip(cols, MODEL_COLORS, strict=True):
    row = cc[cc["model"] == name].iloc[0]
    col.metric(name, f"{row['precision']:.1%} precision", f"{row['lift']:.2f}× lift vs random", delta_color="off", delta_arrow="off", border=True,
               help=f"Contacting {int(row['contacted']):,} test customers finds {row['recall']:.1%} of all inactive ones")
note("Precision = share of contacted customers who did go inactive. Lift = precision ÷ positive rate (random targeting = 1.0×).")

a, b = st.columns(2)
with a:
    cm_model = st.selectbox("Confusion matrix (test)", list(MODEL_COLORS), index=list(MODEL_COLORS).index(sel_model))
    row = t.loc[cm_model]
    cm = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]])
    fig = go.Figure(go.Heatmap(z=cm, x=["Predicted active", "Predicted inactive"], y=["Actually active", "Actually inactive"],
                               colorscale=[[0, "#f3f8fe"], [1, "#2370cd"]], showscale=False, xgap=2, ygap=2,
                               text=cm, texttemplate="%{text:,}", hovertemplate="%{y} / %{x}: %{z:,}<extra></extra>"))
    fig.update_layout(title=f"{cm_model} at threshold {row['threshold']:.3f}", yaxis_autorange="reversed")
    chart(fig, "cm", 300)
with b:
    imp_s = imp.sort_values("rf_permutation_ap_drop")
    fig = go.Figure(go.Bar(x=imp_s["rf_permutation_ap_drop"], y=imp_s["feature"], orientation="h", marker_color=SERIES[1],
                           error_x=dict(type="data", array=imp_s["rf_permutation_std"], color="#9a9a9a", thickness=1),
                           hovertemplate="%{y}<br>AP drop %{x:.4f}<extra></extra>"))
    fig.update_layout(title="Random Forest permutation importance (drop in validation AP)")
    chart(fig, "imp", 360)
with st.expander("Logistic regression coefficients (standardised, log-transformed features)"):
    st.dataframe(imp[["feature", "lr_coefficient"]].sort_values("lr_coefficient"), hide_index=True,
                 column_config={"lr_coefficient": st.column_config.NumberColumn("Coefficient", format="%.3f")})
    note("Positive = higher odds of inactivity. Order counts are correlated with each other and with recency, so "
         "individual coefficients should not be read as independent causal effects.")

st.subheader("Current risk list (scored as of 10 Dec 2011)")
note(f"{S['model']['scored_customers']:,} customers with an order in the last 365 days are scored by the {sel_model}. "
     "Risk-weighted historical revenue = inactivity score × net revenue in the last 365 days. It ranks where attention "
     "should go; it is not a forecast of revenue loss, because the scores come from a class-weighted model and are not "
     "calibrated probabilities. The scores refer to Dec 2011 – Mar 2012, "
     "which the data cannot verify.")
scored = cust[cust["inactivity_prob"].notna()]
f1, f2 = st.columns([2, 1])
segs = f1.multiselect("Segment", [s for s in SEGMENT_ORDER if s in set(scored["segment"])], placeholder="All scored segments")
top_n = f2.number_input("Rows", 10, 5000, 50, 10)
v = scored[scored["segment"].isin(segs)] if segs else scored
fig = go.Figure()
for s in [x for x in SEGMENT_ORDER if x in set(v["segment"])]:
    d = v[v["segment"] == s]
    fig.add_box(x=d["inactivity_prob"], name=s, marker_color=SEGMENT_COLORS[s], boxpoints=False, line_width=1.5,
                hovertemplate=f"{s}<br>%{{x:.2f}}<extra></extra>")
fig.update_layout(title="Inactivity score by segment (uncalibrated, 0–1)", xaxis_title="Inactivity score",
                  showlegend=False, yaxis_autorange="reversed", xaxis_range=[0, 1])
chart(fig, "box", 340)
risk = customers_view(v.sort_values("risk_weighted_revenue", ascending=False).head(int(top_n)))
st.dataframe(risk, hide_index=True, column_config=CUSTOMER_COLUMNS)
k1, k2 = st.columns(2)
k1.metric("Risk-weighted historical revenue in selection", gbp(v["risk_weighted_revenue"].sum()), border=True,
          help="Prioritisation indicator, not a forecast of revenue loss")
k2.metric("Customers in selection", f"{len(v):,}", border=True)
download(risk, "customeriq_risk_list.csv", "Download risk list")
_ = pd, pct
