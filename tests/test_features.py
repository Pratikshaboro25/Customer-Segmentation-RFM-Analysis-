import pandas as pd
import pytest

from customeriq import config
from customeriq.features import FEATURES, build_features, build_labels, snapshot
from tests.conftest import inv_row


def test_features_ignore_future_invoices(toy_invoices):
    cutoff = pd.Timestamp("2011-03-05")
    before = build_features(toy_invoices, cutoff)
    future = pd.DataFrame([inv_row("99", "A", "2011-03-05", 9999.0), inv_row("98", "Z", "2011-04-01", 5.0)])
    after = build_features(pd.concat([toy_invoices, future]), cutoff)
    pd.testing.assert_frame_equal(before, after)


def test_feature_values(toy_invoices):
    f = build_features(toy_invoices, pd.Timestamp("2011-03-05"))
    a = f.loc["A"]
    assert a["recency_days"] == 32 and a["orders_total"] == 2
    assert a["net_revenue_365d"] == 120.0 and a["aov_365d"] == 75.0
    assert a["return_ratio_365d"] == pytest.approx(30 / 150)
    assert f.loc["B", "is_uk"] == 0 and f.loc["C", "orders_90d"] == 1
    assert list(f.columns) == FEATURES


def test_population_requires_purchase_in_lookback(toy_invoices):
    f = build_features(toy_invoices, pd.Timestamp("2012-02-05"))
    assert "A" not in f.index and "C" in f.index


def test_labels_use_only_horizon_window(toy_invoices):
    cutoff = pd.Timestamp("2011-03-05")
    ids = pd.Index(["A", "B", "C"])
    y = build_labels(toy_invoices, cutoff, ids, horizon=90)
    assert y.to_dict() == {"A": 1, "B": 1, "C": 0}
    assert build_labels(toy_invoices, cutoff, ids, horizon=6)["C"] == 0  # 2011-03-10 is 5 days after
    assert build_labels(toy_invoices, cutoff, ids, horizon=4)["C"] == 1


def test_returns_in_horizon_do_not_count_as_activity():
    inv = pd.DataFrame([inv_row("1", "A", "2011-01-01", 10.0), inv_row("C2", "A", "2011-02-01", -5.0, cancel=True)])
    y = build_labels(inv, pd.Timestamp("2011-01-15"), pd.Index(["A"]))
    assert y["A"] == 1


def test_empty_history():
    f = build_features(pd.DataFrame([inv_row("1", "A", "2011-05-01", 10.0)]), pd.Timestamp("2011-01-01"))
    assert f.empty


def test_split_design_has_no_label_overlap():
    h = pd.Timedelta(days=config.HORIZON_DAYS)
    assert max(config.TRAIN_CUTOFFS) + h <= config.VALID_CUTOFF
    assert config.VALID_CUTOFF + h <= config.TEST_CUTOFF
    assert config.TEST_CUTOFF + h <= config.DATA_END


def test_snapshot_columns(toy_invoices):
    s = snapshot(toy_invoices, pd.Timestamp("2011-03-05"))
    assert {"inactive", "cutoff"} <= set(s.columns)
