"""Prepare the agreed Compustat sample. Amounts must share a common unit.

Run training locally with the user's WRDS export. Do not publish the raw export.
The target is NEXT year's operating cash flow / sales, never current cash flow.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CATEGORIES = {
    53: "General merchandise",
    54: "Food stores",
    56: "Apparel and accessories",
    57: "Home furnishings and electronics",
}
FEATURES = ["cash_margin", "sales_growth", "profit_margin", "current_ratio", "debt_assets"]
FEATURE_LABELS = {
    "cash_margin": "Current cash-flow margin",
    "sales_growth": "Sales growth",
    "profit_margin": "Net profit margin",
    "current_ratio": "Current ratio",
    "debt_assets": "Debt / assets",
}


def financial_ratios(frame: pd.DataFrame) -> pd.DataFrame:
    """Calculate four contemporaneous ratios; sales growth needs a prior year."""
    out = frame.copy()
    positive_sales = out["sale"].where(out["sale"].gt(0))
    out["cash_margin"] = out["oancf"] / positive_sales
    out["profit_margin"] = out["ni"] / positive_sales
    out["current_ratio"] = out["act"] / out["lct"].where(out["lct"].gt(0))
    # An unknown debt amount must stay unknown, rather than being set to zero.
    debt = out["total_debt"] if "total_debt" in out else out["dlc"] + out["dltt"]
    out["debt_assets"] = debt / out["at"].where(out["at"].gt(0))
    return out.replace([np.inf, -np.inf], np.nan)


def prepare_training_data(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Reproduce the audited 915-example sample for the supplied export.

    Prior, current and next observations must be consecutive fiscal years
    within the merchandise-retail universe (SIC 52-57 or 59). Classification
    for model assignment uses the predictor-year historical SIC. A later
    category change within that universe does not change the assigned model.
    """
    required = {"gvkey", "fyear", "sich", "loc", "consol", "indfmt", "datafmt",
                "curcd", "sale", "oancf", "ni", "act", "lct", "at", "dlc", "dltt"}
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f"WRDS export is missing columns: {sorted(missing)}")
    data = raw.copy()
    numeric = ["fyear", "sich", "sale", "oancf", "ni", "act", "lct", "at", "dlc", "dltt"]
    data[numeric] = data[numeric].apply(pd.to_numeric, errors="coerce")
    eligible = (
        data["fyear"].between(2009, 2022)
        & data["loc"].eq("USA")
        & data["consol"].eq("C") & data["indfmt"].eq("INDL")
        & data["datafmt"].eq("STD") & data["curcd"].eq("USD")
        & data["sich"].between(5200, 5999)
        & ~data["sich"].between(5800, 5899)
    )
    retail = data.loc[eligible].sort_values(["gvkey", "fyear"]).copy()
    if retail["gvkey"].isna().any() or retail.duplicated(["gvkey", "fyear"]).any():
        raise ValueError("Eligible data must contain one nonmissing GVKEY/fiscal-year record.")
    retail = financial_ratios(retail)
    retail["category_code"] = (retail["sich"] // 100).astype(int)
    grouped = retail.groupby("gvkey", sort=False)
    previous_sales = grouped["sale"].shift(1)
    retail["sales_growth"] = retail["sale"] / previous_sales.where(previous_sales.gt(0)) - 1
    retail["previous_year"] = grouped["fyear"].shift(1)
    retail["target_year"] = grouped["fyear"].shift(-1)
    retail["next_margin"] = grouped["cash_margin"].shift(-1)
    in_scope = retail["category_code"].isin(CATEGORIES) & retail["sich"].ne(5412)
    consecutive = (retail["fyear"].eq(retail["previous_year"] + 1)
                   & retail["target_year"].eq(retail["fyear"] + 1))
    complete = np.isfinite(retail[FEATURES + ["next_margin"]]).all(axis=1)
    sample = retail.loc[in_scope & consecutive & complete].copy()
    sample["benchmark"] = sample["cash_margin"]
    sample["category"] = sample["category_code"].map(CATEGORIES)
    sample["target_year"] = sample["target_year"].astype(int)
    sample["fyear"] = sample["fyear"].astype(int)
    audit = {
        "raw_rows": int(len(raw)),
        "eligible_merchandise_retail_rows": int(len(retail)),
        "current_rows_in_four_categories": int(in_scope.sum()),
        "current_rows_with_consecutive_years": int((in_scope & consecutive).sum()),
        "usable_examples": int(len(sample)),
        "unique_firms": int(sample["gvkey"].nunique()),
        "fiscal_year_filter": [2009, 2022],
        "target_year_range": [int(sample.target_year.min()), int(sample.target_year.max())],
        "sample_rule": "Consecutive eligible retail years; current historical SIC 53,54,56,57; exclude 5412.",
        "missing_policy": "Complete cases; no zero imputation, winsorization or clipping.",
    }
    return sample.reset_index(drop=True), audit
