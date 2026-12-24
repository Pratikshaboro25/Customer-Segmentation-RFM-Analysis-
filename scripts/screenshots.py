"""Capture dashboard screenshots from a running app: python scripts/screenshots.py [base_url]."""

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8501"
OUT = Path(__file__).resolve().parents[1] / "docs" / "screenshots"
PAGES = {"1_executive_overview": "", "2_segmentation": "segmentation", "3_cohorts": "cohorts",
         "4_inactivity": "inactivity", "5_customer_value": "value", "6_campaign_simulator": "simulator"}
CHROME = "/usr/bin/google-chrome"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        kw = {"executable_path": CHROME} if Path(CHROME).exists() else {}
        browser = p.chromium.launch(**kw)
        page = browser.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=1)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        for name, path in PAGES.items():
            page.goto(f"{BASE}/{path}", wait_until="networkidle")
            page.wait_for_selector("h1", timeout=60000)
            page.wait_for_timeout(4000)
            if page.locator("[data-testid='stException']").count():
                raise SystemExit(f"Exception rendered on {name}")
            # Streamlit scrolls inside its main container, so grow the viewport to the content height.
            h = page.evaluate("() => document.querySelector('[data-testid=stMainBlockContainer]').scrollHeight")
            page.set_viewport_size({"width": 1440, "height": int(h) + 120})
            page.wait_for_timeout(2500)
            page.screenshot(path=str(OUT / f"{name}.png"))
            page.set_viewport_size({"width": 1440, "height": 900})
            print("saved", name)
        browser.close()
        if errors:
            print("page errors:", errors)


if __name__ == "__main__":
    main()
