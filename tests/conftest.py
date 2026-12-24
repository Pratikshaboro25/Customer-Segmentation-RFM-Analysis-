from pathlib import Path

import pandas as pd
import pytest

PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"


def raw_row(invoice, code, qty, ts, price, cust, country="United Kingdom", desc="ITEM", sheet="Year 2010-2011", n=0):
    return {"invoice": invoice, "stock_code": code, "description": desc, "quantity": qty,
            "invoice_ts": pd.Timestamp(ts), "price": price, "customer_id": cust, "country": country,
            "source_sheet": sheet, "line_no": n}


@pytest.fixture
def toy_raw() -> pd.DataFrame:
    rows = [
        raw_row("1001", "85123A", 10, "2011-01-05 10:00", 2.0, "A"),          # sale 20
        raw_row("1001", "85123A", 10, "2011-01-05 10:00", 2.0, "A"),          # exact duplicate
        raw_row("1001", "POST", 1, "2011-01-05 10:00", 15.0, "A"),            # non-merchandise
        raw_row("1002", "22423", 5, "2011-02-01 09:00", 10.0, "A"),           # sale 50
        raw_row("C1003", "22423", -2, "2011-02-03 09:00", 10.0, "A"),         # return -20
        raw_row("1004", "22423", 3, "2011-02-04 09:00", 10.0, None),          # missing customer
        raw_row("1005", "22423", 4, "2011-03-01 09:00", 0.0, "B"),            # invalid price
        raw_row("1006", "22423", -4, "2011-03-01 09:00", 1.0, "B"),           # invalid quantity
        raw_row("1007", "21212", 1, "2011-03-02 09:00", 100.0, "B", "France"),  # sale 100
        raw_row("C1008", "21212", 1, "2011-03-03 09:00", 5.0, "B", "France"),   # cancellation with +qty -> return -5
        raw_row("1009", "GIFT_0001_20", 1, "2011-03-04 09:00", 20.0, "B"),     # voucher
        raw_row("1010", "21212", 1, "2010-12-02 09:00", 7.0, "C", sheet="Year 2009-2010"),  # overlap copy
        raw_row("1010", "21212", 1, "2010-12-02 09:00", 7.0, "C", sheet="Year 2010-2011"),
    ]
    for i, r in enumerate(rows):
        r["line_no"] = i
    return pd.DataFrame(rows)


def inv_row(invoice, cust, ts, value, cancel=False, country="United Kingdom", skus=1):
    return {"invoice": invoice, "customer_id": cust, "invoice_ts": pd.Timestamp(ts), "country": country,
            "is_cancellation": cancel, "value": value, "units": 1, "line_count": 1, "sku_count": skus}


@pytest.fixture
def toy_invoices() -> pd.DataFrame:
    return pd.DataFrame([
        inv_row("1", "A", "2011-01-01", 100.0),
        inv_row("2", "A", "2011-02-01", 50.0),
        inv_row("C3", "A", "2011-02-05", -30.0, cancel=True),
        inv_row("4", "B", "2011-01-15", 200.0, country="France"),
        inv_row("5", "C", "2011-03-01", 10.0),
        inv_row("6", "C", "2011-03-10", 40.0),
        inv_row("7", "C", "2011-05-01", 25.0),
    ])


@pytest.fixture(scope="session")
def processed() -> dict:
    if not (PROCESSED / "customers.parquet").exists():
        pytest.skip("processed outputs not built")
    return {
        "invoices": pd.read_parquet(PROCESSED / "invoices.parquet"),
        "customers": pd.read_parquet(PROCESSED / "customers.parquet"),
        "cohorts": pd.read_parquet(PROCESSED / "cohort_retention.parquet"),
        "monthly": pd.read_parquet(PROCESSED / "monthly.parquet"),
    }
