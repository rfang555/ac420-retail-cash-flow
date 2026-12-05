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


def check_streamlit(snapshot: dict) -> None:
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not app.exception, [error.value for error in app.exception]
    assert [tab.label for tab in app.tabs] == ["Company forecast", "Model evidence", "Concepts & help", "Sources & AI", "Python source"]
    visited = []
    for code in CATEGORIES:
        app.selectbox(key="category").set_value(code).run()
        for ticker, company in COMPANIES.items():
            if company["category_code"] != code:
                continue
            app.selectbox(key=f"company_{code}").set_value(ticker).run()
            assert not app.exception, (ticker, [error.value for error in app.exception])
            assert len(app.metric) == 6, ticker
            assert len(app.get("plotly_chart")) == 2, ticker
            visited.append(ticker)
    # Verify network failure does not discard an already usable forecast.
    before = app.metric[0].value
    with patch("retail_cash_flow_yahoo.fetch_annual", side_effect=ConnectionError("simulated outage")):
        app.button(key="refresh").click().run()
    assert not app.exception
    assert app.metric[0].value == before
    assert any("Keeping the previously loaded" in message.value for message in app.warning)
    # Verify a successful refresh changes inputs and displays its provenance.
    fresh = decode_frame(snapshot["companies"]["RH"]["records"])
    fresh.loc[fresh.index[-1], "oancf"] *= 1.2
    with patch("retail_cash_flow_yahoo.fetch_annual", return_value=(fresh, "2026-12-05T00:00:00+00:00")):
        app.button(key="refresh").click().run()
    assert not app.exception
    assert app.metric[0].value != before
    assert any("refreshed this session" in message.value for message in app.caption)
    # Every delivered Python module must be visible through the source tab.
    for source in sorted(path.name for path in ROOT.glob("*.py")):
        app.selectbox(key="source_file").set_value(source).run()
        assert not app.exception
        # Streamlit trims the final display newline in code blocks.
        assert (ROOT / source).read_text().strip() == app.code[0].value.strip()
    print("Streamlit checks passed for " + ", ".join(visited) + "; refresh success/failure and full source view.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wrds-csv", type=Path)
    args = parser.parse_args()
    bundle, snapshot, evidence = [json.loads((ROOT / name).read_text()) for name in ["models.json", "public_financials.json", "evaluation.json"]]
    check_public_data_and_models(bundle, snapshot, evidence)
    if args.wrds_csv:
        check_original_training(args.wrds_csv, bundle, snapshot)
        print("Training sample and all eight prediction intervals match independent statsmodels fits.")
    check_streamlit(snapshot)
    print("All checks passed.")


if __name__ == "__main__":
    main()
