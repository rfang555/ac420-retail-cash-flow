"""Fixed-model retrospective checks on later Yahoo annual statements.

Uses the currently available (possibly restated) statements. This is not a
point-in-time trading backtest or a representative sample of all retailers.
These outcomes are not used to fit or calibrate the four models.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from retail_cash_flow_data import CATEGORIES
from retail_cash_flow_model import error_metrics, predict
from retail_cash_flow_yahoo import decode_frame, with_features


def evaluate(bundle: dict, snapshot: dict) -> dict:
    records = []
    training_end = bundle["audit"]["target_year_range"][1]
    for ticker, company in snapshot["companies"].items():
        data = with_features(decode_frame(company["records"]))
        test_rows = data.loc[data.feature_complete & data.actual_next_margin.notna()]
        for period, row in test_rows.iterrows():
            # January fiscal year ends are labeled by Yahoo's displayed date.
            # Requiring both predictor and target periods after training avoids
            # overlap even for companies whose fiscal year differs from calendar.
            if period.year <= training_end or row.target_period.year <= training_end:
                continue
            prediction = predict(bundle, company["category_code"], row)
            records.append({"ticker": ticker, "category_code": company["category_code"],
                            "input_period": period.strftime("%Y-%m-%d"),
                            "target_period": row.target_period.strftime("%Y-%m-%d"),
                            "actual": float(row.actual_next_margin), **prediction})
    results = pd.DataFrame(records)
    if results.empty:
        raise ValueError("No later public-data outcomes are available for evaluation.")
    summaries = {}
    groups = [("all", results)] + [(str(code), results.loc[results.category_code.eq(code)]) for code in CATEGORIES]
    for key, group in groups:
        if group.empty:
            continue
        covered = group.actual.between(group.lower, group.upper)
        summaries[key] = {
            "checks": int(len(group)), "companies": int(group.ticker.nunique()),
            "model": error_metrics(group.actual, group.forecast),
            "benchmark": error_metrics(group.actual, group.benchmark),
            "covered": int(covered.sum()), "coverage": float(covered.mean()),
            "mean_interval_width_pp": float((group.upper - group.lower).mean() * 100),
        }
    return {"method": "Retrospective check on currently available Yahoo annual statements",
            "limitations": ["Only eight selected companies and two outcomes per company in the initial snapshot.",
                            "Repeated company observations are dependent; 16 checks are not 16 independent firms.",
                            "Statements can be restated and are not a point-in-time historical archive.",
                            "Nominal OLS interval coverage is not guaranteed under dependence or distribution shifts.",
                            "Yahoo and Compustat field definitions are not identical for every firm."],
            "summary": summaries, "records": records}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("models.json"))
    parser.add_argument("--public-data", type=Path, default=Path("public_financials.json"))
    parser.add_argument("--output", type=Path, default=Path("evaluation.json"))
    args = parser.parse_args()
    result = evaluate(json.loads(args.models.read_text()), json.loads(args.public_data.read_text()))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
