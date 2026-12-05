"""Annual Yahoo statement inputs for the eight approved dashboard companies."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from retail_cash_flow_data import FEATURES, financial_ratios

COMPANIES = {
    "WMT": {"name": "Walmart", "category_code": 53},
    "TGT": {"name": "Target", "category_code": 53},
    "KR": {"name": "Kroger", "category_code": 54},
    "SFM": {"name": "Sprouts Farmers Market", "category_code": 54},
    "TJX": {"name": "TJX", "category_code": 56},
    "AEO": {"name": "American Eagle Outfitters", "category_code": 56},
    "BBY": {"name": "Best Buy", "category_code": 57},
    "RH": {"name": "RH", "category_code": 57},
}
FIELD_MAP = {
    "sale": ("income", "TotalRevenue"),
    "oancf": ("cash", "OperatingCashFlow"),
    "ni": ("income", "NetIncome"),
    "act": ("balance", "CurrentAssets"),
    "lct": ("balance", "CurrentLiabilities"),
    "at": ("balance", "TotalAssets"),
    "total_debt": ("balance", "TotalDebt"),
}
SOURCE_NOTES = {
    "WMT": "In the checked overlap year, Yahoo TotalRevenue was 0.46% higher than Compustat sales. The two revenue definitions are not identical.",
    "RH": "In the checked overlap year, Yahoo TotalDebt differed slightly from Compustat DLC + DLTT (about 0.03%).",
}


def align_statements(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    series = {}
    for column, (statement, field) in FIELD_MAP.items():
        table = tables[statement]
        if table.empty or field not in table.index:
            raise ValueError(f"Yahoo is missing the required {statement} field {field}.")
        series[column] = pd.to_numeric(table.loc[field], errors="coerce")
    frame = pd.DataFrame(series)
    frame.index = pd.DatetimeIndex(pd.to_datetime(frame.index)).tz_localize(None)
    if frame.index.duplicated().any():
        raise ValueError("Yahoo annual reporting periods must be unique.")
    frame = frame.dropna(how="all").sort_index()
    if len(frame) < 2:
        raise ValueError("At least two annual statements are needed to calculate sales growth.")
    frame.index.name = "period_end"
    return frame


def with_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = financial_ratios(frame.sort_index())
    previous_sales = out["sale"].shift(1)
    # Handles 52/53-week fiscal years; a missing year must not masquerade as growth.
    consecutive = out.index.to_series().diff().dt.days.between(330, 400)
    out["sales_growth"] = (out["sale"] / previous_sales.where(previous_sales.gt(0)) - 1).where(consecutive)
    out["feature_complete"] = np.isfinite(out[FEATURES]).all(axis=1)
    out["target_period"] = out.index.to_series().shift(-1)
    next_is_annual = (out["target_period"] - out.index.to_series()).dt.days.between(330, 400)
    out["actual_next_margin"] = out["cash_margin"].shift(-1).where(next_is_annual)
    return out


def fetch_annual(ticker: str) -> tuple[pd.DataFrame, str]:
    import yfinance as yf

    if ticker not in COMPANIES:
        raise ValueError("Select one of the eight approved companies.")
    company = yf.Ticker(ticker)
    tables = {"income": company.get_income_stmt(freq="yearly"),
              "cash": company.get_cash_flow(freq="yearly"),
              "balance": company.get_balance_sheet(freq="yearly")}
    return align_statements(tables), datetime.now(timezone.utc).isoformat()


def encode_frame(frame: pd.DataFrame) -> list[dict]:
    clean = frame[list(FIELD_MAP)].copy()
    clean.insert(0, "period_end", clean.index.strftime("%Y-%m-%d"))
    return json.loads(clean.to_json(orient="records"))


def decode_frame(rows: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    frame["period_end"] = pd.to_datetime(frame["period_end"])
    return frame.set_index("period_end").sort_index()


def save_snapshot_from_checked_csvs(directory: Path, destination: Path) -> None:
    """Package the public statement extracts already checked in this project."""
    snapshot = {"source": "Yahoo Finance via yfinance", "companies": {}}
    for ticker in COMPANIES:
        paths = {name: directory / f"{ticker}_{name}.csv" for name in ["income", "cash", "balance"]}
        tables = {name: pd.read_csv(path, index_col=0) for name, path in paths.items()}
        retrieved = datetime.fromtimestamp(max(path.stat().st_mtime for path in paths.values()), timezone.utc)
        snapshot["companies"][ticker] = {
            **COMPANIES[ticker], "retrieved_at_utc": retrieved.isoformat(),
            "records": encode_frame(align_statements(tables)),
        }
    destination.write_text(json.dumps(snapshot, indent=2, allow_nan=False) + "\n")
