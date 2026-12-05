"""Calculations shared by the simulator, comparisons and historical challenge."""
import pandas as pd

from retail_cash_flow_data import CATEGORIES, FEATURES, FEATURE_LABELS
from retail_cash_flow_model import predict
from retail_cash_flow_yahoo import decode_frame, with_features


def latest_inputs(annual):
    data = with_features(annual)
    if data.empty or not data.iloc[-1].feature_complete:
        raise ValueError("The latest annual period is missing a required input or prior-year sales.")
    return data.iloc[-1][FEATURES].astype(float), data.index[-1]


def scenario_results(bundle, category_code, reported_inputs, changed_inputs):
    original = predict(bundle, category_code, reported_inputs)
    scenario = predict(bundle, category_code, changed_inputs)
    coefficients = bundle["models"][str(category_code)]["coefficients"][1:]
    changes = []
    for feature, coefficient in zip(FEATURES, coefficients):
        difference = float(changed_inputs[feature] - reported_inputs[feature])
        changes.append({"feature": feature, "label": FEATURE_LABELS[feature],
                        "forecast_change_pp": float(coefficient * difference * 100)})
    return {"original": original, "scenario": scenario,
            "change_pp": (scenario["forecast"] - original["forecast"]) * 100,
            "reported_benchmark": original["benchmark"], "contributions": changes}


def comparison_rows(bundle, companies):
    rows = []
    unavailable = []
    for ticker, company in companies.items():
        try:
            inputs, period = latest_inputs(decode_frame(company["records"]))
            prediction = predict(bundle, company["category_code"], inputs)
        except (ValueError, KeyError) as error:
            unavailable.append({"ticker": ticker, "reason": str(error)})
            continue
        rows.append({"ticker": ticker, "name": company["name"],
                     "category": CATEGORIES[company["category_code"]],
                     "period_end": period.strftime("%Y-%m-%d"),
                     "forecast": prediction["forecast"], "benchmark": prediction["benchmark"],
                     "lower": prediction["lower"], "upper": prediction["upper"],
                     "change_pp": (prediction["forecast"] - prediction["benchmark"]) * 100,
                     "interval_width_pp": (prediction["upper"] - prediction["lower"]) * 100,
                     "retrieved_at_utc": company.get("retrieved_at_utc", ""),
                     "outside_training_range": prediction["outside_training_range"]})
    return pd.DataFrame(rows), unavailable


def historical_examples(bundle, companies):
    examples = []
    training_end = bundle["audit"]["target_year_range"][1]
    for ticker, company in companies.items():
        data = with_features(decode_frame(company["records"]))
        available = data.loc[data.feature_complete & data.actual_next_margin.notna()]
        for period, row in available.iterrows():
            if period.year <= training_end or row.target_period.year <= training_end:
                continue
            # Only current-year ratios and earlier history belong in the question.
            inputs = {feature: float(row[feature]) for feature in FEATURES}
            history = data.loc[:period, "cash_margin"].dropna()
            prediction = predict(bundle, company["category_code"], inputs)
            examples.append({"id": f"{ticker}_{period:%Y-%m-%d}", "ticker": ticker,
                             "name": company["name"], "category_code": company["category_code"],
                             "input_period": period.strftime("%Y-%m-%d"),
                             "target_period": row.target_period.strftime("%Y-%m-%d"),
                             "inputs": inputs,
                             "history": [{"period": date.strftime("%Y-%m-%d"), "margin": float(value)}
                                         for date, value in history.items()],
                             "actual": float(row.actual_next_margin), **prediction})
    return examples
