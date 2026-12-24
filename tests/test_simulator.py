import math
from dataclasses import replace

import pytest

from customeriq.simulator import Campaign, simulate, sweep

BASE = Campaign(customers=1000, cost_per_contact=2.0, fixed_cost=500.0, response_rate=0.05,
                orders_per_responder=1.0, aov=300.0, margin=0.3, discount=0.1)


def test_hand_calculation():
    r = simulate(BASE)
    assert r["responders"] == pytest.approx(50)
    assert r["incremental_revenue"] == pytest.approx(15000)
    assert r["contribution"] == pytest.approx(4500)
    assert r["incentive_cost"] == pytest.approx(1500)
    assert r["total_cost"] == pytest.approx(500 + 2000 + 1500)
    assert r["profit"] == pytest.approx(500)
    assert r["roi"] == pytest.approx(500 / 4000)
    assert r["breakeven_response_rate"] == pytest.approx(2500 / (1000 * 300 * 0.2))


def test_breakeven_gives_zero_profit():
    be = simulate(BASE)["breakeven_response_rate"]
    assert simulate(replace(BASE, response_rate=be))["profit"] == pytest.approx(0, abs=1e-6)


def test_no_breakeven_when_discount_exceeds_margin():
    r = simulate(replace(BASE, discount=0.3))
    assert math.isinf(r["breakeven_response_rate"])


@pytest.mark.parametrize("field,value", [("response_rate", 1.5), ("margin", -0.1), ("customers", -1), ("aov", -5)])
def test_invalid_inputs_rejected(field, value):
    with pytest.raises(ValueError):
        simulate(replace(BASE, **{field: value}))


def test_zero_cost_roi_is_nan():
    r = simulate(Campaign(0, 0, 0, 0, 0, 0, 0))
    assert math.isnan(r["roi"])


def test_sweep_monotone_profit():
    rows = sweep(BASE, [0.0, 0.05, 0.1])
    assert rows[0]["profit"] < rows[1]["profit"] < rows[2]["profit"]
