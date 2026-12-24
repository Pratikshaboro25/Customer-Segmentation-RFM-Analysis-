"""Streamlit AppTest smoke and interaction tests for every dashboard page."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP))  # pages import `common` the way `streamlit run app/streamlit_app.py` provides it
PAGES = sorted((APP / "pages").glob("*.py"))
TIMEOUT = 60


def _page(path: Path) -> AppTest:
    at = AppTest.from_file(str(path), default_timeout=TIMEOUT)
    return at.run()


@pytest.mark.parametrize("path", PAGES, ids=lambda p: p.stem)
def test_page_renders_without_error(path):
    at = _page(path)
    assert not at.exception, [e.value for e in at.exception]
    assert at.title


def test_entrypoint_runs():
    at = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=TIMEOUT).run()
    assert not at.exception


def test_executive_country_filter_changes_kpis():
    at = _page(APP / "pages" / "1_executive_overview.py")
    before = at.metric[0].value
    at.multiselect[0].select("France").run()
    assert not at.exception
    assert at.metric[0].value != before


def test_segmentation_unknown_customer_warns():
    at = _page(APP / "pages" / "2_segmentation.py")
    at.text_input[0].input("NOT-A-CUSTOMER").run()
    assert any("No customer" in w.value for w in at.warning)


def test_segmentation_known_customer_profile():
    at = _page(APP / "pages" / "2_segmentation.py")
    at.text_input[0].input("12347").run()
    assert not at.exception
    assert any("Customer 12347" in m.value for m in at.markdown)


def test_simulator_empty_audience_and_breakeven():
    at = _page(APP / "pages" / "6_campaign_simulator.py")
    assert any("Break-even" in s.value for s in at.success)
    at.multiselect[0].set_value([]).run()
    assert not at.exception
    assert any("Choose at least one segment" in i.value for i in at.info)


def test_simulator_discount_above_margin_warns():
    at = _page(APP / "pages" / "6_campaign_simulator.py")
    margin, disc = at.slider[1], at.slider[2]
    margin.set_value(10)
    disc.set_value(20)
    at.run()
    assert any("No break-even" in w.value for w in at.warning)


def test_cohort_impossible_filter_warns():
    at = _page(APP / "pages" / "3_cohorts.py")
    at.number_input[0].set_value(1000).run()
    assert any("No cohorts" in w.value for w in at.warning)
