"""K-Means on RFM: transform, choose k from the data, profile and compare with rule segments."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from .config import SEED

K_RANGE = range(2, 11)


def rfm_matrix(customers: pd.DataFrame) -> np.ndarray:
    """log1p on all three (they are heavily right-skewed), then z-score.

    Net revenue can be <= 0 for customers whose returns exceed purchases; it is floored at 0
    before the log so those customers sit with the lowest spenders.
    """
    x = np.column_stack([
        np.log1p(customers["recency_days"].to_numpy(float)),
        np.log1p(customers["orders"].to_numpy(float)),
        np.log1p(np.clip(customers["net_revenue"].to_numpy(float), 0, None)),
    ])
    return StandardScaler().fit_transform(x)


def scan_k(x: np.ndarray, k_range=K_RANGE, seed: int = SEED) -> pd.DataFrame:
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=20, random_state=seed).fit(x)
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": silhouette_score(x, km.labels_)})
    return pd.DataFrame(rows)


def choose_k(scan: pd.DataFrame, tolerance: float = 0.02) -> int:
    """Highest silhouette; if a larger k is within `tolerance` of the best, prefer the larger k
    (more actionable groups at no real loss of separation). Documented in the README."""
    best = scan["silhouette"].max()
    near = scan[scan["silhouette"] >= best - tolerance]
    return int(near["k"].max())


def stability(x: np.ndarray, k: int, seeds=(0, 1, 2, 3, 4)) -> float:
    """Mean adjusted Rand index between runs with different seeds (1.0 = identical partitions)."""
    labels = [KMeans(n_clusters=k, n_init=20, random_state=s).fit_predict(x) for s in seeds]
    scores = [adjusted_rand_score(labels[0], lab) for lab in labels[1:]]
    return float(np.mean(scores))


def label_clusters(profile: pd.DataFrame) -> dict[int, str]:
    """Readable names from cluster medians: relative value tier + activity band.

    Value tier is relative to the other clusters (2 clusters -> Higher/Lower; 3+ -> High/Mid/Low).
    Activity uses the median days since last purchase: <=60 active, <=180 cooling, else lapsed.
    """
    k = len(profile)
    order = profile["median_net_revenue"].rank(method="first").astype(int)  # 1 = lowest
    names = {}
    for c in profile.index:
        if k == 2:
            value = "Higher-value" if order[c] == 2 else "Lower-value"
        else:
            pos = (order[c] - 1) / (k - 1)
            value = "High-value" if pos >= 0.67 else ("Mid-value" if pos > 0.33 else "Low-value")
        med_rec = profile.loc[c, "median_recency_days"]
        activity = "active" if med_rec <= 60 else ("cooling" if med_rec <= 180 else "lapsed")
        names[c] = f"{value}, {activity}"
    seen: dict[str, list[int]] = {}
    for c, n in names.items():
        seen.setdefault(n, []).append(c)
    for n, cs in seen.items():
        if len(cs) > 1:
            for c in cs:
                names[c] = f"{n} (median {profile.loc[c, 'median_orders']:.0f} orders)"
    return names


def solution(customers: pd.DataFrame, k: int, seed: int = SEED) -> tuple[np.ndarray, pd.DataFrame]:
    """Fit K-Means for a given k (used by the dashboard's explorer)."""
    x = rfm_matrix(customers)
    labels = KMeans(n_clusters=k, n_init=20, random_state=seed).fit_predict(x)
    return labels, _profile(customers, labels)


def _profile(customers: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    df = customers.assign(cluster=labels)
    profile = df.groupby("cluster").agg(
        customers=("customer_id", "size"),
        median_recency_days=("recency_days", "median"),
        median_orders=("orders", "median"),
        median_net_revenue=("net_revenue", "median"),
        net_revenue=("net_revenue", "sum"),
    )
    profile["revenue_share"] = profile["net_revenue"] / profile["net_revenue"].sum()
    profile["cluster_label"] = profile.index.map(label_clusters(profile))
    return profile


def fit(customers: pd.DataFrame, seed: int = SEED) -> dict:
    x = rfm_matrix(customers)
    scan = scan_k(x, seed=seed)
    k = choose_k(scan)
    km = KMeans(n_clusters=k, n_init=20, random_state=seed).fit(x)
    labels = km.labels_
    profile = _profile(customers, labels)
    names = profile["cluster_label"].to_dict()
    pcs = PCA(n_components=2, random_state=seed).fit(x)
    coords = pcs.transform(x)
    return {
        "k": k,
        "scan": scan,
        "labels": labels,
        "names": names,
        "profile": profile.reset_index(),
        "pca": coords,
        "pca_explained": pcs.explained_variance_ratio_.tolist(),
        "stability_ari": stability(x, k),
        "silhouette": float(scan.loc[scan["k"] == k, "silhouette"].iloc[0]),
    }
