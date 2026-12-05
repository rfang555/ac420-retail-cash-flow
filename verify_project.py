"""Check alignment, forecasts, interval calculations and Streamlit interactions.

Usage: python verify_project.py [--wrds-csv /private/path/export.csv]
The default checks use the packaged public snapshot and make no network calls.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from evaluate import evaluate
from retail_cash_flow_data import CATEGORIES, FEATURES, financial_ratios, prepare_training_data
from retail_cash_flow_model import predict
from retail_cash_flow_yahoo import COMPANIES, decode_frame, with_features
from retail_interactions import comparison_rows, historical_examples, latest_inputs, scenario_results

ROOT = Path(__file__).resolve().parent


def check_public_data_and_models(bundle: dict, snapshot: dict, evidence: dict) -> None:
    assert set(bundle["models"]) == {str(code) for code in CATEGORIES}
    assert set(snapshot["companies"]) == set(COMPANIES)
    assert bundle["audit"]["usable_examples"] == 915
    assert bundle["audit"]["unique_firms"] == 126
    assert bundle["confidence_level"] == 0.95
    for ticker, company in snapshot["companies"].items():
        data = with_features(decode_frame(company["records"]))
        assert data.iloc[-1].feature_complete, ticker
        assert data.loc[data.feature_complete, FEATURES].notna().all().all(), ticker
        result = predict(bundle, company["category_code"], data.iloc[-1])
        assert result["lower"] < result["forecast"] < result["upper"], ticker
        assert result["benchmark"] == data.iloc[-1].cash_margin, ticker
        assert np.isclose(result["upper"] - result["forecast"], result["half_width"]), ticker
        # A missing reporting year cannot be treated as annual sales growth.
        gapped = decode_frame(company["records"]).iloc[::2]
        assert not with_features(gapped).feature_complete.any(), ticker
    regenerated = evaluate(bundle, snapshot)
    assert regenerated == evidence, "Saved evaluation must reproduce exactly."
    assert regenerated["summary"]["all"]["checks"] == 16
    assert all(row["input_period"] < row["target_period"] for row in regenerated["records"])
    assert pd.DataFrame(regenerated["records"]).groupby("ticker").size().eq(2).all()

    example = pd.DataFrame({"sale": [100., 0.], "oancf": [-5., 5.], "ni": [-2., 2.],
                            "act": [20., 20.], "lct": [10., 0.], "at": [50., 0.],
                            "total_debt": [np.nan, 2.]})
    ratios = financial_ratios(example)
    assert ratios.iloc[0].cash_margin == -0.05, "Negative cash flow is valid."
    assert np.isnan(ratios.iloc[0].debt_assets), "Missing debt cannot become zero."
    assert ratios.loc[1, ["cash_margin", "profit_margin", "current_ratio", "debt_assets"]].isna().all()


def check_original_training(path: Path, bundle: dict, snapshot: dict) -> None:
    import statsmodels.api as sm

    raw = pd.read_csv(path, low_memory=False, dtype={"gvkey": "string"})
    sample, audit = prepare_training_data(raw)
    assert audit == bundle["audit"]
    assert sample.target_year.eq(sample.fyear + 1).all()
    assert sample.fyear.eq(sample.previous_year + 1).all()
    assert not sample.duplicated(["gvkey", "fyear"]).any()
    assert sample.sich.ne(5412).all()
    assert sample.target_year.max() == 2022
    expected = {53: (200, 24), 54: (156, 29), 56: (405, 52), 57: (154, 21)}
    for code, (count, firms) in expected.items():
        rows = sample.loc[sample.category_code.eq(code)]
        assert (len(rows), rows.gvkey.nunique()) == (count, firms)
        fitted = sm.OLS(rows.next_margin, sm.add_constant(rows[FEATURES], has_constant="add")).fit()
        np.testing.assert_allclose(fitted.params, bundle["models"][str(code)]["coefficients"], rtol=1e-12, atol=1e-12)
        for ticker, company in snapshot["companies"].items():
            if company["category_code"] != code:
                continue
            latest = with_features(decode_frame(company["records"])).iloc[-1]
            design = np.r_[1., latest[FEATURES].to_numpy(dtype=float)][None, :]
            reference = fitted.get_prediction(design).summary_frame(alpha=0.05).iloc[0]
            result = predict(bundle, code, latest)
            np.testing.assert_allclose([result["forecast"], result["lower"], result["upper"]],
                                       reference[["mean", "obs_ci_lower", "obs_ci_upper"]].to_numpy(),
                                       rtol=1e-12, atol=1e-12)


def check_interaction_calculations(bundle: dict, snapshot: dict, evidence: dict) -> None:
    from copy import deepcopy
    from retail_cash_flow_yahoo import normalize_ticker

    company = snapshot["companies"]["TGT"]
    inputs, _ = latest_inputs(decode_frame(company["records"]))
    unchanged = scenario_results(bundle, 53, inputs, inputs)
    assert unchanged["change_pp"] == 0
    assert unchanged["original"] == unchanged["scenario"]
    changed = inputs.copy()
    changed["cash_margin"] += 0.01
    scenario = scenario_results(bundle, 53, inputs, changed)
    expected_change = bundle["models"]["53"]["coefficients"][1]
    assert np.isclose(scenario["change_pp"], expected_change)
    assert np.isclose(sum(row["forecast_change_pp"] for row in scenario["contributions"]), expected_change)
    assert scenario["reported_benchmark"] == inputs["cash_margin"]
    assert scenario["scenario"]["half_width"] != unchanged["scenario"]["half_width"]

    rows, unavailable = comparison_rows(bundle, snapshot["companies"])
    assert len(rows) == 8 and not unavailable
    assert (rows.lower < rows.forecast).all() and (rows.forecast < rows.upper).all()
    missing = deepcopy(snapshot["companies"])
    missing["TGT"]["records"][-1]["total_debt"] = None
    valid, unavailable = comparison_rows(bundle, missing)
    assert len(valid) == 7 and unavailable[0]["ticker"] == "TGT"

    examples = historical_examples(bundle, snapshot["companies"])
    assert len(examples) == 16
    expected = {(row["ticker"], row["input_period"]): row for row in evidence["records"]}
    for question in examples:
        reference = expected[question["ticker"], question["input_period"]]
        assert all(question[key] == reference[key] for key in ["forecast", "actual", "lower", "upper"])
        assert set(question["inputs"]) == set(FEATURES)
        assert all(row["period"] <= question["input_period"] for row in question["history"])
    # Changing a future outcome must not change the information shown before a guess.
    changed_snapshot = deepcopy(snapshot["companies"])
    changed_snapshot["TGT"]["records"][-1]["oancf"] *= 2
    new_examples = {row["id"]: row for row in historical_examples(bundle, changed_snapshot)}
    for question in examples:
        new = new_examples[question["id"]]
        assert new["inputs"] == question["inputs"] and new["history"] == question["history"]
        assert new["forecast"] == question["forecast"]

    assert normalize_ticker(" cost ") == "COST"
    for invalid in ["", "https://finance.yahoo.com", "TGT WMT"]:
        try:
            normalize_ticker(invalid)
        except ValueError:
            continue
        raise AssertionError(f"Invalid ticker accepted: {invalid}")
    print("Interaction calculations passed: scenario changes, comparison inputs and historical questions.")


def check_categories_and_loading(snapshot: dict) -> None:
    from retail_categories import verified_category
    from retail_cash_flow_yahoo import load_company

    profile = {"symbol": "COST", "longName": "Costco Wholesale Corporation", "country": "United States",
               "quoteType": "EQUITY", "financialCurrency": "USD", "industry": "Discount Stores"}
    assert verified_category("COST", profile)[0] == 53
    for industry, code in [("Grocery Stores", 54), ("Apparel Retail", 56), ("Department Stores", 53)]:
        assert verified_category("COST", {**profile, "industry": industry})[0] == code
    assert verified_category("WSM", {**profile, "symbol": "WSM", "longName": "Williams-Sonoma, Inc.",
                                     "industry": "Specialty Retail"})[0] == 57
    for changed in [{"industry": "Specialty Retail"}, {"industry": "Consumer Electronics"},
                    {"industry": "Home Improvement Retail"}, {"country": "Canada"}, {"financialCurrency": "CAD"},
                    {"quoteType": "ETF"}, {"symbol": "OTHER"},
                    {"industry": "Grocery Stores", "longBusinessSummary": "Operates convenience stores."}]:
        with patch("retail_cash_flow_yahoo.fetch_profile", return_value={**profile, **changed}), \
             patch("retail_cash_flow_yahoo.fetch_annual") as annual:
            try:
                load_company("COST")
            except ValueError:
                assert not annual.called, "Unsupported companies must be rejected before fetching statements."
            else:
                raise AssertionError(f"Unsupported profile accepted: {changed}")
    # Reuse saved statements as a controlled fixture, not as real Costco data.
    raw = decode_frame(snapshot["companies"]["WMT"]["records"])
    with patch("retail_cash_flow_yahoo.fetch_profile", return_value=profile), \
         patch("retail_cash_flow_yahoo.fetch_annual", return_value=(raw, "2026-12-05T00:00:00+00:00")):
        assert load_company("cost")["category_code"] == 53
        raw.loc[raw.index[-1], "total_debt"] = np.nan
        try:
            load_company("COST")
        except ValueError as error:
            assert "missing" in str(error)
        else:
            raise AssertionError("Incomplete statements accepted.")
    print("Ticker checks passed: category matches, exclusions and missing financial inputs.")


def check_streamlit(bundle: dict, snapshot: dict) -> None:
    from copy import deepcopy
    from streamlit.testing.v1 import AppTest

    def metric(app, label):
        return next(item.value for item in app.metric if item.label == label)

    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not app.exception, [error.value for error in app.exception]
    assert [tab.label for tab in app.tabs] == ["Company forecast", "What-if", "Compare", "Challenge",
                                              "Model evidence", "Concepts & help", "Sources", "Code"]
    visited = []
    for code in CATEGORIES:
        app.selectbox(key="category").set_value(code).run()
        for ticker, company in COMPANIES.items():
            if company["category_code"] != code:
                continue
            app.selectbox(key=f"company_{code}").set_value(ticker).run()
            assert not app.exception, (ticker, [error.value for error in app.exception])
            assert len(app.slider) == 5
            assert metric(app, "Scenario forecast") == metric(app, "Next-year cash-flow margin")
            selected = app.multiselect(key=f"compare_{code}").value
            assert all(COMPANIES[symbol]["category_code"] == code for symbol in selected)
            visited.append(ticker)

    # A failed refresh retains the forecast; a successful one resets the scenario to the new inputs.
    before = metric(app, "Next-year cash-flow margin")
    with patch("retail_cash_flow_yahoo.load_company", side_effect=ConnectionError("simulated outage")):
        app.button(key="refresh").click().run()
    assert not app.exception
    assert metric(app, "Next-year cash-flow margin") == before
    assert any("Keeping the previously loaded" in message.value for message in app.warning)
    fresh = deepcopy(snapshot["companies"]["RH"])
    fresh["records"][-1]["oancf"] *= 1.2
    fresh["retrieved_at_utc"] = "2026-12-05T00:00:00+00:00"
    with patch("retail_cash_flow_yahoo.load_company", return_value=fresh):
        app.button(key="refresh").click().run()
    assert not app.exception
    assert metric(app, "Next-year cash-flow margin") != before
    assert metric(app, "Scenario forecast") == metric(app, "Next-year cash-flow margin")
    assert any("fetched this session" in message.value for message in app.caption)
    original = metric(app, "Scenario forecast")
    benchmark = metric(app, "Prior-year-margin benchmark")
    slider = app.slider(key="scenario_RH_cash_margin")
    slider.set_value(slider.value + 1.0).run()
    assert not app.exception
    assert metric(app, "Scenario forecast") != original
    assert metric(app, "Prior-year-margin benchmark") == benchmark
    app.button(key="reset_scenario").click().run()
    assert metric(app, "Scenario forecast") == original

    # The challenge reveals the answer only after a submitted numeric guess.
    case_id = app.selectbox(key="challenge_case").value
    assert not any("Actual next-year margin:" in text.value for text in app.markdown)
    app.button(key="submit_guess").click().run()
    assert any("Enter a margin" in text.value for text in app.warning)
    app.number_input(key=f"guess_{case_id}").set_value(8.1)
    app.button(key="submit_guess").click().run()
    assert not app.exception
    case = next(row for row in historical_examples(bundle, snapshot["companies"]) if row["id"] == case_id)
    assert metric(app, "Your absolute error") == f"{abs(0.081 - case['actual']) * 100:.2f} pp"
    assert app.button(key="submit_guess").disabled
    app.button(key="next_case").click().run()
    assert app.selectbox(key="challenge_case").value != case_id
    assert not any("Actual next-year margin:" in text.value for text in app.markdown)
    app.selectbox(key="challenge_case").set_value(case_id).run()
    assert app.button(key="submit_guess").disabled

    # Custom search adds a new company and makes it available to the same-category comparison.
    profile = {"symbol": "COST", "longName": "Costco Wholesale Corporation", "country": "United States",
               "quoteType": "EQUITY", "financialCurrency": "USD", "industry": "Discount Stores"}
    raw = decode_frame(snapshot["companies"]["WMT"]["records"])
    app.text_input(key="ticker_search_text").set_value("cost")
    with patch("retail_cash_flow_yahoo.fetch_profile", return_value=profile), \
         patch("retail_cash_flow_yahoo.fetch_annual", return_value=(raw, "2026-12-05T00:00:00+00:00")):
        app.button(key="add_ticker").click().run()
    assert not app.exception, [error.value for error in app.exception]
    assert app.selectbox(key="category").value == 53
    assert app.selectbox(key="company_53").value == "COST"
    app.multiselect(key="compare_53").set_value(["WMT", "TGT", "COST"]).run()
    assert not app.exception
    assert app.multiselect(key="compare_53").value == ["WMT", "TGT", "COST"]
    before = metric(app, "Next-year cash-flow margin")
    app.text_input(key="ticker_search_text").set_value("UNKNOWN")
    with patch("retail_cash_flow_yahoo.load_company", side_effect=ValueError("Retail category has not been verified.")):
        app.button(key="add_ticker").click().run()
    assert not app.exception
    assert metric(app, "Next-year cash-flow margin") == before
    assert app.selectbox(key="company_53").value == "COST"
    assert any("not been verified" in text.value for text in app.warning)
    app.multiselect(key="compare_53").set_value([]).run()
    assert any("at least two" in text.value for text in app.info)

    for source in sorted(path.name for path in ROOT.glob("*.py")):
        app.selectbox(key="source_file").set_value(source).run()
        assert not app.exception
        assert (ROOT / source).read_text().strip() == app.code[0].value.strip()
    print("Streamlit checks passed for " + ", ".join(visited) + "; sliders, reset, comparisons, challenge, search and refresh.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wrds-csv", type=Path)
    args = parser.parse_args()
    bundle, snapshot, evidence = [json.loads((ROOT / name).read_text()) for name in ["models.json", "public_financials.json", "evaluation.json"]]
    check_public_data_and_models(bundle, snapshot, evidence)
    check_interaction_calculations(bundle, snapshot, evidence)
    if args.wrds_csv:
        check_original_training(args.wrds_csv, bundle, snapshot)
        print("Training sample and all eight prediction intervals match independent statsmodels fits.")
    check_categories_and_loading(snapshot)
    check_streamlit(bundle, snapshot)
    print("All checks passed.")


if __name__ == "__main__":
    main()
