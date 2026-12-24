"""Paths and analysis constants. Every number that shapes a result lives here."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_ZIP = ROOT / "data" / "raw" / "online_retail_ii.zip"
INTERIM_DIR = ROOT / "data" / "interim"
PROCESSED_DIR = ROOT / "data" / "processed"
SQL_DIR = ROOT / "sql"

# SHA-256 of the original UCI download (Online Retail II, DOI 10.24432/C5CG6D).
RAW_SHA256 = "572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb"
SHEETS = ("Year 2009-2010", "Year 2010-2011")

# Stock codes that are fees, postage, manual adjustments, samples, tests or vouchers,
# not merchandise. Matched case-insensitively; GIFT_* and TEST* are matched by prefix.
NON_MERCH_CODES = (
    "POST", "DOT", "M", "C2", "D", "S", "B", "BANK CHARGES", "ADJUST", "ADJUST2",
    "AMAZONFEE", "PADS", "CRUK",
)
NON_MERCH_PREFIXES = ("GIFT_", "TEST")

# RFM snapshot: the day after the last invoice in the dataset (2011-12-09).
SNAPSHOT = pd.Timestamp("2011-12-10")

# Frequency score uses fixed order-count bands, not quintiles: about a third of customers
# have exactly one order, so quintiles would split identical customers arbitrarily.
F_BANDS = [(1, 1, 1), (2, 2, 2), (3, 4, 3), (5, 9, 4), (10, 10**9, 5)]

# Inactivity prediction design.
HORIZON_DAYS = 90          # label window after each cutoff
ACTIVE_LOOKBACK_DAYS = 365  # population: customers with a purchase in the year before the cutoff
TRAIN_CUTOFFS = tuple(pd.Timestamp(d) for d in ("2010-06-01", "2010-09-01", "2010-12-01", "2011-03-01"))
VALID_CUTOFF = pd.Timestamp("2011-06-01")
TEST_CUTOFF = pd.Timestamp("2011-09-01")
SEED = 42

# Observed 365-day net revenue is only defined for customers whose first 365 days are fully observed.
CLV_DAYS = 365
DATA_START = pd.Timestamp("2009-12-01")
DATA_END = pd.Timestamp("2011-12-09 23:59:59")
