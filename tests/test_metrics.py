import math

import pandas as pd

from customeriq.metrics import filter_invoices, kpis, monthly


def test_kpis_hand_computed(toy_invoices):
    k = kpis(toy_invoices)
    assert k["customers"] == 3
    assert k["orders"] == 6
    assert k["gross_revenue"] == 425.0
    assert k["returns"] == 30.0
    assert k["net_revenue"] == 395.0
    assert math.isclose(k["aov"], 425 / 6)
    assert math.isclose(k["repeat_rate"], 2 / 3)  # A and C have >= 2 orders
    assert math.isclose(k["return_rate"], 30 / 425)


def test_kpis_empty_input_returns_nan_not_error(toy_invoices):
    k = kpis(toy_invoices.iloc[0:0])
    assert k["customers"] == 0 and k["orders"] == 0
    assert math.isnan(k["aov"]) and math.isnan(k["repeat_rate"])


def test_filter_by_date_and_country(toy_invoices):
    f = filter_invoices(toy_invoices, start="2011-02-01", end="2011-03-01", countries=["United Kingdom"])
    assert set(f["invoice"]) == {"2", "C3", "5"}
    assert filter_invoices(toy_invoices, countries=[]).shape == toy_invoices.shape


def test_monthly_new_customers_use_full_history(toy_invoices):
    first = toy_invoices[~toy_invoices.is_cancellation].groupby("customer_id")["invoice_ts"].min()
    m = monthly(filter_invoices(toy_invoices, start="2011-02-01"), first)
    feb = m[m["month"] == pd.Timestamp("2011-02-01")].iloc[0]
    assert feb["new_customers"] == 0  # A first bought in January
    mar = m[m["month"] == pd.Timestamp("2011-03-01")].iloc[0]
    assert mar["new_customers"] == 1 and mar["orders"] == 2
    assert monthly(toy_invoices.iloc[0:0]).empty
