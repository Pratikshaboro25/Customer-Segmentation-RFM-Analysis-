import numpy as np
import pandas as pd
import pytest

from customeriq import config, model
from customeriq.features import FEATURES

PROC = config.PROCESSED_DIR


def test_threshold_and_evaluate():
    y = np.array([0, 0, 1, 1, 1])
    p = np.array([0.1, 0.4, 0.35, 0.8, 0.9])
    t = model.best_f1_threshold(y, p)
    m = model.evaluate(y, p, t)
    assert m["tp"] + m["fn"] == 3 and m["tn"] + m["fp"] == 2
    assert 0 <= m["f1"] <= 1 and m["base_rate"] == pytest.approx(0.6)


def test_capacity_curve():
    y = np.array([1, 0, 1, 0])
    p = np.array([0.9, 0.8, 0.7, 0.1])
    c = model.capacity_curve(y, p, shares=[0.25, 0.5, 1.0])
    assert c["precision"].tolist() == [1.0, 0.5, 0.5]
    assert c["recall"].tolist() == [0.5, 0.5, 1.0]


def test_baseline_scale_is_fixed_across_batches():
    """The same recency must get the same score whatever else is in the batch, so a validation threshold
    means the same number of days on every split."""
    col = FEATURES.index("recency_days")
    a = np.zeros((2, len(FEATURES)))
    a[:, col] = [30, 60]
    b = np.zeros((3, len(FEATURES)))
    b[:, col] = [30, 60, 365]
    pa = model.RecencyBaseline().predict_proba(a)[:, 1]
    pb = model.RecencyBaseline().predict_proba(b)[:, 1]
    np.testing.assert_allclose(pa, pb[:2])
    assert pb[0] == pytest.approx(30 / 365) and pb[2] == pytest.approx(1.0)


def test_baseline_ranks_by_recency():
    x = np.zeros((3, len(FEATURES)))
    x[:, FEATURES.index("recency_days")] = [5, 50, 500]
    p = model.RecencyBaseline().predict_proba(x)[:, 1]
    assert p[0] < p[1] < p[2]


@pytest.mark.slow
def test_committed_metrics_reproduce_exactly():
    """Retrain from the committed invoice table; metrics must match the committed file."""
    if not (PROC / "invoices.parquet").exists():
        pytest.skip("processed outputs not built")
    inv = pd.read_parquet(PROC / "invoices.parquet")
    res = model.run(inv)
    committed = pd.read_csv(PROC / "model_metrics.csv")
    cols = ["precision", "recall", "f1", "roc_auc", "average_precision", "tp", "fp", "tn", "fn"]
    np.testing.assert_allclose(res["metrics"][cols].to_numpy(float), committed[cols].to_numpy(float), rtol=1e-9)
