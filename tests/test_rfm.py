import itertools

import pandas as pd
import pytest

from customeriq.rfm import SEGMENT_ORDER, f_score, score, segment_one


def test_f_bands():
    s = f_score(pd.Series([1, 2, 3, 4, 5, 9, 10, 200]))
    assert s.tolist() == [1, 2, 3, 3, 4, 4, 5, 5]
    with pytest.raises(ValueError):
        f_score(pd.Series([0]))


def test_every_rfm_combination_maps_to_exactly_one_known_segment():
    for r, f, m in itertools.product(range(1, 6), repeat=3):
        assert segment_one(r, f, m) in SEGMENT_ORDER


@pytest.mark.parametrize("rfm,expected", [
    ((5, 5, 5), "Champions"), ((4, 4, 1), "Champions"), ((3, 5, 5), "Loyal"), ((5, 3, 2), "Loyal"),
    ((5, 1, 1), "New Customers"), ((4, 2, 3), "Promising"), ((3, 1, 1), "Promising"),
    ((2, 4, 5), "Can't Lose"), ((1, 5, 5), "Can't Lose"), ((2, 4, 4), "At Risk"), ((1, 3, 5), "At Risk"),
    ((2, 2, 5), "Hibernating"), ((1, 1, 5), "Lost"),
])
def test_segment_definitions(rfm, expected):
    assert segment_one(*rfm) == expected


def test_score_direction():
    df = pd.DataFrame({"recency_days": range(1, 101), "orders": [1] * 50 + [12] * 50,
                       "net_revenue": [float(i) for i in range(100)]})
    s = score(df)
    assert s.loc[0, "r_score"] == 5 and s.loc[99, "r_score"] == 1
    assert s.loc[0, "m_score"] == 1 and s.loc[99, "m_score"] == 5
    assert set(s["f_score"]) == {1, 5}


def test_score_empty():
    out = score(pd.DataFrame(columns=["recency_days", "orders", "net_revenue"]))
    assert out.empty and "r_score" in out
