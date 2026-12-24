"""Read the original UCI workbook (both sheets) into a typed parquet cache."""

from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

import pandas as pd

from .config import INTERIM_DIR, RAW_SHA256, RAW_ZIP, SHEETS

CACHE = INTERIM_DIR / "online_retail_ii_lines.parquet"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_raw(zip_path: Path = RAW_ZIP, cache: Path = CACHE, verify: bool = True) -> pd.DataFrame:
    """Return every raw line with a stable line number. Reads the xlsx once, then the cache."""
    if cache.exists():
        return pd.read_parquet(cache)
    if not zip_path.exists():
        raise FileNotFoundError(
            f"{zip_path} not found. Download online_retail_ii.zip from "
            "https://archive.ics.uci.edu/dataset/502/online+retail+ii into data/raw/."
        )
    if verify and sha256(zip_path) != RAW_SHA256:
        raise ValueError("online_retail_ii.zip checksum does not match the original UCI file.")
    with zipfile.ZipFile(zip_path) as z:
        name = next(n for n in z.namelist() if n.lower().endswith(".xlsx"))
        with z.open(name) as fh:
            # Description holds some numeric values, so every text column is read as str.
            book = pd.read_excel(
                fh, sheet_name=list(SHEETS),
                dtype={"Invoice": str, "StockCode": str, "Description": str, "Customer ID": str, "Country": str},
            )
    df = pd.concat([book[s].assign(source_sheet=s) for s in SHEETS], ignore_index=True)
    df = df.rename(columns={
        "Invoice": "invoice", "StockCode": "stock_code", "Description": "description",
        "Quantity": "quantity", "InvoiceDate": "invoice_ts", "Price": "price",
        "Customer ID": "customer_id", "Country": "country",
    })
    df["customer_id"] = df["customer_id"].str.replace(r"\.0$", "", regex=True)
    df["invoice_ts"] = pd.to_datetime(df["invoice_ts"])
    df["line_no"] = range(len(df))
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache, index=False)
    return df
