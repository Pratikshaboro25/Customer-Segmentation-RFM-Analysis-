import duckdb

from customeriq.pipeline import run_sql


def _run(raw):
    con = duckdb.connect()
    run_sql(con, raw)
    return con


def test_each_line_gets_one_documented_status(toy_raw):
    con = _run(toy_raw)
    st = dict(con.execute("SELECT line_no, line_status FROM lines").fetchall())
    assert st[1] == "duplicate"
    assert st[2] == "non_merchandise"
    assert st[5] == "missing_customer"
    assert st[6] == "invalid_price"
    assert st[7] == "invalid_quantity"
    assert st[4] == "return" and st[9] == "return"
    assert st[10] == "non_merchandise"  # GIFT_ voucher
    assert st[12] == "duplicate"  # 1-9 Dec 2010 sheet overlap
    total = con.execute("SELECT SUM(lines) FROM cleaning_summary").fetchone()[0]
    assert total == len(toy_raw)


def test_sheet_overlap_flagged(toy_raw):
    con = _run(toy_raw)
    n = con.execute("SELECT COUNT(*) FROM lines WHERE is_sheet_overlap_dup").fetchone()[0]
    assert n == 1


def test_returns_netted_and_positive_qty_cancellation_negative(toy_raw):
    con = _run(toy_raw)
    vals = dict(con.execute("SELECT invoice, value FROM invoices").fetchall())
    assert vals["C1003"] == -20.0
    assert vals["C1008"] == -5.0
    cust = con.execute(
        "SELECT customer_id, orders, gross_revenue, returns_value, net_revenue, country FROM customers ORDER BY 1"
    ).fetchall()
    assert cust[0] == ("A", 2, 70.0, 20.0, 50.0, "United Kingdom")
    assert cust[1][:5] == ("B", 1, 100.0, 5.0, 95.0)
    assert cust[1][5] == "France"
    assert cust[2][:2] == ("C", 1)  # overlap copy counted once


def test_missing_customer_never_reaches_customer_tables(toy_raw):
    con = _run(toy_raw)
    assert con.execute("SELECT COUNT(*) FROM invoices WHERE customer_id IS NULL").fetchone()[0] == 0


def test_cohort_month_zero_is_full_cohort(toy_raw):
    con = _run(toy_raw)
    rows = con.execute("SELECT retention FROM cohort_retention WHERE month_index = 0").fetchall()
    assert all(r[0] == 1.0 for r in rows)


def test_observed_365d_revenue_excludes_returns_before_first_purchase():
    import pandas as pd

    from customeriq.pipeline import observed_365d_revenue
    from tests.conftest import inv_row

    inv = pd.DataFrame([
        inv_row("C0", "A", "2010-01-01", -50.0, cancel=True),  # return of an order from before the data starts
        inv_row("1", "A", "2010-02-01", 100.0),
        inv_row("2", "A", "2011-01-31", 40.0),                  # inside 365 days
        inv_row("3", "A", "2011-02-01", 999.0),                 # exactly 365 days later: outside
    ])
    cust = pd.DataFrame({"customer_id": ["A"], "first_purchase": [pd.Timestamp("2010-02-01")]})
    assert observed_365d_revenue(inv, cust)["A"] == 140.0


def test_cohort_grid_has_explicit_zeros_and_drops_partial_month(toy_raw):
    """Toy data ends 4 Mar 2011, so Feb 2011 is the last full month.
    C's cohort (Dec 2010) has no orders in Jan or Feb 2011: those cells must exist with retention 0.
    B's first purchase is in March (partial), so no March cohort or March activity appears."""
    con = _run(toy_raw)
    rows = con.execute("SELECT cohort_month, month_index, active_customers, retention FROM cohort_retention").df()
    assert str(rows["cohort_month"].max().date()) == "2011-01-01"
    dec = rows[rows["cohort_month"] == "2010-12-01"].set_index("month_index")
    assert list(dec.index) == [0, 1, 2]
    assert dec.loc[1, "retention"] == 0 and dec.loc[2, "retention"] == 0 and dec.loc[0, "retention"] == 1
    jan = rows[rows["cohort_month"] == "2011-01-01"].set_index("month_index")
    assert list(jan.index) == [0, 1] and jan.loc[1, "retention"] == 1.0
