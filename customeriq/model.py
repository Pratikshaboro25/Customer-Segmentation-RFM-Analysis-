"""Train and evaluate 90-day inactivity classifiers with chronological splits."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .config import ACTIVE_LOOKBACK_DAYS, DATA_END, HORIZON_DAYS, SEED, TEST_CUTOFF, TRAIN_CUTOFFS, VALID_CUTOFF
from .features import FEATURES, snapshot

LOG_COLS = [FEATURES.index(c) for c in
            ("recency_days", "orders_total", "orders_90d", "orders_365d", "aov_365d", "tenure_days", "skus_per_order_365d")]


def _signed_log(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float).copy()
    x[:, LOG_COLS] = np.log1p(np.clip(x[:, LOG_COLS], 0, None))
    rev = FEATURES.index("net_revenue_365d")
    x[:, rev] = np.sign(x[:, rev]) * np.log1p(np.abs(x[:, rev]))
    return x


class RecencyBaseline:
    """Score = days since last purchase / ACTIVE_LOOKBACK_DAYS (clipped to [0, 1]).

    The scale is a fixed constant, not derived from each batch, so a threshold chosen on validation
    means the same number of days on training, validation, test and current scoring.
    Every scored customer has recency <= ACTIVE_LOOKBACK_DAYS by construction of the population.
    """

    scale = float(ACTIVE_LOOKBACK_DAYS)

    def fit(self, x, y):
        return self

    def predict_proba(self, x):
        r = np.asarray(x, dtype=float)[:, FEATURES.index("recency_days")]
        s = np.clip(r / self.scale, 0.0, 1.0)
        return np.column_stack([1 - s, s])


def make_models(seed: int = SEED) -> dict:
    return {
        "Recency baseline": RecencyBaseline(),
        "Logistic Regression": make_pipeline(
            FunctionTransformer(_signed_log), StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=2000),
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=400, min_samples_leaf=20, max_features="sqrt",
            class_weight="balanced_subsample", n_jobs=1, random_state=seed,  # n_jobs=1: threaded summation order varies in the last bit
        ),
    }


def build_splits(inv: pd.DataFrame) -> dict[str, pd.DataFrame]:
    for c in (*TRAIN_CUTOFFS, VALID_CUTOFF, TEST_CUTOFF):
        if c + pd.Timedelta(days=HORIZON_DAYS) > DATA_END + pd.Timedelta(seconds=1):
            raise ValueError(f"Label window after {c.date()} runs past the end of the data")
    # Label windows must end before the next split's cutoff so no future outcome is used to train.
    assert max(TRAIN_CUTOFFS) + pd.Timedelta(days=HORIZON_DAYS) <= VALID_CUTOFF
    assert VALID_CUTOFF + pd.Timedelta(days=HORIZON_DAYS) <= TEST_CUTOFF
    return {
        "train": pd.concat([snapshot(inv, c) for c in TRAIN_CUTOFFS]),
        "valid": snapshot(inv, VALID_CUTOFF),
        "test": snapshot(inv, TEST_CUTOFF),
    }


def best_f1_threshold(y: np.ndarray, p: np.ndarray) -> float:
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0)[:-1]
    return float(thr[int(np.argmax(f1))])


def evaluate(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, p),
        # Average Precision (AP): sklearn's step-wise summary of the precision-recall curve,
        # sum over thresholds of (R_n - R_{n-1}) * P_n. No trapezoidal interpolation.
        "average_precision": average_precision_score(y, p),
        "base_rate": float(np.mean(y)),
        "flagged_rate": float(np.mean(pred)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def capacity_curve(y: np.ndarray, p: np.ndarray, shares=None) -> pd.DataFrame:
    """Precision and recall if only the top `share` of customers by risk score are contacted."""
    shares = np.round(np.arange(0.05, 1.0001, 0.05), 2) if shares is None else np.asarray(shares)
    order = np.argsort(-p, kind="stable")
    ys = np.asarray(y)[order]
    rows = []
    for s in shares:
        n = max(1, int(round(s * len(ys))))
        tp = ys[:n].sum()
        rows.append({"share_contacted": float(s), "contacted": n, "precision": tp / n,
                     "recall": tp / max(ys.sum(), 1), "lift": (tp / n) / max(ys.mean(), 1e-12)})
    return pd.DataFrame(rows)


def run(inv: pd.DataFrame, seed: int = SEED) -> dict:
    splits = build_splits(inv)
    xtr, ytr = splits["train"][FEATURES].to_numpy(float), splits["train"]["inactive"].to_numpy()
    xva, yva = splits["valid"][FEATURES].to_numpy(float), splits["valid"]["inactive"].to_numpy()
    xte, yte = splits["test"][FEATURES].to_numpy(float), splits["test"]["inactive"].to_numpy()
    rows, fitted, thresholds = [], {}, {}
    for name, m in make_models(seed).items():
        m.fit(xtr, ytr)
        pva = m.predict_proba(xva)[:, 1]
        thr = best_f1_threshold(yva, pva)
        pte = m.predict_proba(xte)[:, 1]
        fitted[name], thresholds[name] = m, thr
        for split, y, p in (("validation", yva, pva), ("test", yte, pte)):
            rows.append({"model": name, "split": split, "threshold": thr, **evaluate(y, p, thr)})
    metrics = pd.DataFrame(rows)
    val = metrics[metrics["split"] == "validation"].set_index("model")
    selected = str(val["average_precision"].idxmax())  # model selection uses validation only

    lr = fitted["Logistic Regression"][-1]
    coef = pd.DataFrame({"feature": FEATURES, "lr_coefficient": lr.coef_[0]})
    perm = permutation_importance(fitted["Random Forest"], xva, yva, scoring="average_precision",
                                  n_repeats=10, random_state=seed, n_jobs=1)
    importance = coef.assign(rf_permutation_ap_drop=perm.importances_mean, rf_permutation_std=perm.importances_std)

    split_summary = pd.DataFrame([
        {"split": k, "cutoffs": ", ".join(sorted({str(c.date()) for c in v["cutoff"]})),
         "rows": len(v), "inactive_rate": float(v["inactive"].mean())}
        for k, v in splits.items()
    ])
    test_scores = splits["test"][["cutoff", "inactive"]].assign(
        **{f"p_{n}": fitted[n].predict_proba(xte)[:, 1] for n in fitted})
    capacity = pd.concat([
        capacity_curve(yte, test_scores[f"p_{n}"].to_numpy()).assign(model=n) for n in fitted
    ], ignore_index=True)
    return {
        "metrics": metrics, "selected": selected, "capacity": capacity, "models": fitted, "thresholds": thresholds,
        "importance": importance, "splits": split_summary, "test_scores": test_scores.reset_index(),
    }
