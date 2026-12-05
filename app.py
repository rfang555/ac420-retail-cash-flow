"""AC420 retail cash-flow dashboard. Start with: streamlit run app.py"""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from retail_cash_flow_data import CATEGORIES, FEATURES, FEATURE_LABELS
from retail_cash_flow_model import predict
from retail_cash_flow_yahoo import FIELD_MAP, SOURCE_NOTES, decode_frame, load_company, normalize_ticker, with_features
from retail_interactions import comparison_rows, historical_examples, latest_inputs, scenario_results

ROOT = Path(__file__).resolve().parent
NAVY, TEAL, MUTED = "#17324D", "#007F79", "#67788A"
st.set_page_config(page_title="Retail cash-flow forecast | AC420", page_icon="📊", layout="wide")
st.markdown("""
<style>
  .stApp {background:#F5F7FA;color:#17324D;}
  .block-container {max-width:1320px;padding-top:5rem;padding-bottom:3rem;}
  h1,h2,h3 {color:#17324D;letter-spacing:-.025em;}
  [data-testid="stSidebar"] {background:#EAF0F5;border-right:1px solid #D7E1EB;}
  [data-testid="stMetric"] {background:white;border:1px solid #DDE5ED;
    border-top:3px solid #007F79;border-radius:12px;padding:18px 20px;}
  [data-testid="stMetricValue"] {color:#17324D;}
  [data-testid="stTabs"] [role="tablist"] {gap:18px;border-bottom:1px solid #D7E1EB;}
  [data-testid="stTabs"] [role="tab"] {font-weight:600;}
  .eyebrow {color:#007F79;font-size:.76rem;font-weight:700;letter-spacing:.13em;margin-bottom:.3rem;}
  @media(max-width:640px) {.block-container {padding:5rem 1rem 2rem;} h1 {font-size:2rem!important;}}
</style>
""", unsafe_allow_html=True)


def read_json(name: str) -> dict:
    return json.loads((ROOT / name).read_text())


def chart_style(fig: go.Figure, height: int = 390) -> go.Figure:
    fig.update_layout(template="plotly_white", height=height,
                      font=dict(family="Arial, sans-serif", color=NAVY),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#FFFFFF",
                      margin=dict(l=15, r=20, t=25, b=25),
                      legend=dict(orientation="h", y=1.17, x=0, font=dict(size=11)))
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#E9EEF3", zerolinecolor="#A8B6C5")
    return fig


def format_ratio(feature: str, value: float) -> str:
    return f"{value:.2f}×" if feature == "current_ratio" else f"{value:.2%}"


def forecast_view(bundle: dict, ticker: str, company: dict, source_mode: str) -> None:
    raw, retrieved = decode_frame(company["records"]), company["retrieved_at_utc"]
    data = with_features(raw)
    latest = data.iloc[-1]
    model = bundle["models"][str(company["category_code"])]
    st.subheader(f"{company['name']} · {ticker}")
    st.caption(f"{model['name']} · Latest annual period shown by Yahoo: {data.index[-1]:%Y-%m-%d}")
    if company.get("category_check"):
        st.caption(company["category_check"])
    if not latest.feature_complete:
        st.warning("The latest annual period lacks a required input or a consecutive prior year. A new forecast cannot be calculated from these statements.")
        st.dataframe(raw, width="stretch")
        return
    result = predict(bundle, company["category_code"], latest)
    forecast, baseline = result["forecast"], result["benchmark"]
    left, middle, right = st.columns(3)
    left.metric("Next-year cash-flow margin", f"{forecast:.2%}")
    middle.metric("Prior-year-margin benchmark", f"{baseline:.2%}")
    right.metric("95% prediction interval", f"± {result['half_width'] * 100:.2f} pp")
    st.markdown(f"**Expected range: {result['lower']:.2%} to {result['upper']:.2%}.** "
                "The range describes uncertainty around one future annual outcome.")
    difference = (forecast - baseline) * 100
    direction = "above" if difference >= 0 else "below"
    st.write(f"The fitted model forecasts a margin **{abs(difference):.2f} percentage points {direction}** "
             "the benchmark that simply carries forward the latest reported margin.")

    history = data.loc[data.cash_margin.notna()]
    labels = [date.strftime("%Y-%m-%d") for date in history.index] + ["Next annual period"]
    positions = list(range(len(history)))
    next_position = len(history)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=positions, y=history.cash_margin, mode="lines+markers", name="Reported margin",
                            line=dict(color=NAVY, width=3), marker=dict(size=8),
                            customdata=labels[:-1], hovertemplate="%{customdata}<br>Reported: %{y:.2%}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[next_position - 1, next_position], y=[baseline, baseline], mode="lines",
                            name="No-change benchmark", line=dict(color="#9AA8B6", dash="dash", width=2),
                            hovertemplate="Benchmark: %{y:.2%}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[next_position - 1, next_position], y=[baseline, forecast], mode="lines",
                            line=dict(color=TEAL, dash="dot", width=2), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[next_position], y=[forecast], mode="markers", name="Forecast + 95% interval",
                            marker=dict(color=TEAL, size=13),
                            error_y=dict(type="data", array=[result["half_width"]], visible=True, color=TEAL, thickness=3, width=9),
                            hovertemplate=f"Forecast: %{{y:.2%}}<br>95% interval: {result['lower']:.2%} to {result['upper']:.2%}<extra></extra>"))
    fig.update_xaxes(tickmode="array", tickvals=list(range(len(labels))), ticktext=labels)
    fig.update_yaxes(title="Operating cash flow / revenue", tickformat=".0%")
    st.plotly_chart(chart_style(fig), width="stretch", config={"displayModeBar": False}, key="forecast_chart")
    st.caption("Negative margins and negative interval bounds are retained. The nominal 95% interval depends on the regression assumptions and is not a guarantee.")
    if result["outside_training_range"]:
        names = ", ".join(FEATURE_LABELS[name] for name in result["outside_training_range"])
        st.warning(f"Outside this category's observed training range: {names}. This forecast involves extrapolation.")

    st.markdown("#### Financial inputs behind the forecast")
    inputs = pd.DataFrame({"Financial measure": [FEATURE_LABELS[f] for f in FEATURES],
                           "Company": [format_ratio(f, latest[f]) for f in FEATURES],
                           "Category training average": [format_ratio(f, model["feature_mean"][f]) for f in FEATURES]})
    st.dataframe(inputs, hide_index=True, width="stretch")
    st.caption(f"The category model was fitted on {model['examples']} company-year examples from {model['firms']} companies. "
               "The averages above describe the historical training sample.")
    if ticker in SOURCE_NOTES:
        st.info(SOURCE_NOTES[ticker])
    retrieved_time = pd.Timestamp(retrieved).tz_convert("America/New_York")
    st.caption(f"{source_mode} · Retrieved {retrieved_time:%Y-%m-%d %H:%M %Z}. Annual statements update when reported, not continuously with share prices.")
    with st.expander("Inspect the annual statement inputs"):
        display = raw.copy()
        display.index = display.index.strftime("%Y-%m-%d")
        st.dataframe(display, width="stretch")
        st.caption("Amounts above are in US dollars. The model uses ratios, so Compustat's amounts in millions produce the same ratios.")


def scenario_view(bundle, ticker, company):
    st.subheader(f"What if the inputs changed? · {ticker}")
    st.write("Move the five ratios to see how this category's fitted model responds.")
    st.caption("These are hypothetical model inputs, not estimates of what a business action would cause.")
    try:
        reported, period = latest_inputs(decode_frame(company["records"]))
    except ValueError as error:
        st.warning(str(error))
        return
    model = bundle["models"][str(company["category_code"])]
    keys = {feature: f"scenario_{ticker}_{feature}" for feature in FEATURES}
    scales = {feature: 1 if feature == "current_ratio" else 100 for feature in FEATURES}
    signature = (ticker, company["retrieved_at_utc"], tuple(reported))
    if st.session_state.get("scenario_base") != signature:
        for feature in FEATURES:
            st.session_state[keys[feature]] = float(reported[feature] * scales[feature])
        st.session_state["scenario_base"] = signature
    if st.button("Reset to reported ratios", key="reset_scenario"):
        for feature in FEATURES:
            st.session_state[keys[feature]] = float(reported[feature] * scales[feature])

    controls, output = st.columns([1, 1.5], gap="large")
    changed = {}
    with controls:
        st.caption(f"Starting point: annual period ending {period:%Y-%m-%d}")
        for feature in FEATURES:
            scale = scales[feature]
            step = 0.01 if feature == "current_ratio" else 0.1
            lower = np.floor(min(model["feature_min"][feature], reported[feature]) * scale / step) * step
            upper = np.ceil(max(model["feature_max"][feature], reported[feature]) * scale / step) * step
            unit = "×" if feature == "current_ratio" else "%"
            value = st.slider(f"{FEATURE_LABELS[feature]} ({unit})",
                              min_value=float(lower), max_value=float(upper), step=step,
                              format="%.2f", key=keys[feature],
                              help=f"Reported: {format_ratio(feature, reported[feature])}")
            changed[feature] = value / scale
        st.caption("Slider ranges span the historical training values and the company's current value. "
                   "Changing ratios independently may not describe a consistent set of statements.")
    result = scenario_results(bundle, company["category_code"], reported, changed)
    scenario, original = result["scenario"], result["original"]
    with output:
        c1, c2 = st.columns(2)
        c1.metric("Scenario forecast", f"{scenario['forecast']:.2%}",
                  f"{result['change_pp']:+.2f} pp vs original", delta_color="off")
        c2.metric("Scenario 95% interval", f"± {scenario['half_width'] * 100:.2f} pp")
        st.write(f"**Range: {scenario['lower']:.2%} to {scenario['upper']:.2%}**")
        st.caption(f"Original forecast: {original['forecast']:.2%} · "
                   f"Reported no-change benchmark: {result['reported_benchmark']:.2%}")
        st.caption("The reported benchmark stays fixed. The scenario interval is recalculated for the changed inputs.")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=["Original", "Scenario"],
                                y=[original["forecast"], scenario["forecast"]], mode="markers",
                                marker=dict(color=[NAVY, TEAL], size=13),
                                error_y=dict(type="data", array=[original["half_width"], scenario["half_width"]],
                                             visible=True, color=TEAL),
                                hovertemplate="%{x}: %{y:.2%}<extra></extra>", name="Forecast + 95% interval"))
        fig.add_hline(y=result["reported_benchmark"], line_dash="dash", line_color=MUTED)
        fig.update_yaxes(tickformat=".0%", title="Next-year cash-flow margin")
        st.plotly_chart(chart_style(fig, 290), width="stretch", key="scenario_chart")
    if scenario["outside_training_range"]:
        st.warning("Outside the training range: " + ", ".join(FEATURE_LABELS[f] for f in scenario["outside_training_range"]))
    contributions = pd.DataFrame(result["contributions"])
    if np.abs(contributions.forecast_change_pp).max() > 1e-9:
        st.markdown("#### Which changes moved the forecast?")
        fig = go.Figure(go.Bar(x=contributions.forecast_change_pp, y=contributions.label, orientation="h",
                              marker_color=[TEAL if value >= 0 else "#BA6D45" for value in contributions.forecast_change_pp],
                              hovertemplate="%{y}<br>%{x:+.2f} pp<extra></extra>"))
        fig.update_xaxes(title="Contribution to the forecast change (percentage points)")
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(chart_style(fig, 280), width="stretch", key="scenario_contributions")


def comparison_view(bundle, category, companies):
    st.subheader(f"Compare retailers · {CATEGORIES[category]}")
    candidates = [ticker for ticker, company in companies.items() if company["category_code"] == category]
    chosen = st.multiselect("Choose two or three companies", candidates, default=candidates[:2],
                            max_selections=3, key=f"compare_{category}",
                            format_func=lambda ticker: f"{companies[ticker]['name']} ({ticker})")
    st.caption("Comparisons stay within the category selected in the sidebar. Search for another ticker to add it here.")
    if len(chosen) < 2:
        st.info("Choose at least two companies to compare.")
        return
    selected = {ticker: companies[ticker] for ticker in chosen}
    rows, unavailable = comparison_rows(bundle, selected)
    for item in unavailable:
        st.warning(f"{item['ticker']}: {item['reason']}")
    if len(rows) < 2:
        return
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=rows.ticker, y=rows.forecast, mode="markers", name="Forecast + 95% interval",
                            marker=dict(color=TEAL, size=13),
                            error_y=dict(type="data", array=(rows.upper - rows.lower) / 2, visible=True, color=TEAL),
                            hovertemplate="%{x}<br>Forecast: %{y:.2%}<extra></extra>"))
    fig.add_trace(go.Scatter(x=rows.ticker, y=rows.benchmark, mode="markers", name="No-change benchmark",
                            marker=dict(color=NAVY, size=11, symbol="diamond"),
                            hovertemplate="%{x}<br>Benchmark: %{y:.2%}<extra></extra>"))
    fig.update_yaxes(tickformat=".0%", title="Next-year cash-flow margin")
    st.plotly_chart(chart_style(fig, 350), width="stretch", key="comparison_chart")
    table = pd.DataFrame({
        "Company": rows.ticker, "Latest annual period": rows.period_end,
        "Forecast": rows.forecast.map(lambda value: f"{value:.2%}"),
        "Benchmark": rows.benchmark.map(lambda value: f"{value:.2%}"),
        "95% range": [f"{row.lower:.2%} to {row.upper:.2%}" for row in rows.itertuples()],
        "Change vs benchmark (pp)": rows.change_pp.round(2),
    })
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption("Each forecast covers that company's next annual period. Fiscal year-end dates may differ. "
               "Overlapping intervals do not establish a reliable ranking of future outcomes.")
    for row in rows.itertuples():
        if row.outside_training_range:
            st.warning(f"{row.ticker} uses inputs outside its category's training range.")
    measure = st.selectbox("Compare a financial input", FEATURES, format_func=FEATURE_LABELS.get, key="compare_measure")
    values = [latest_inputs(decode_frame(selected[ticker]["records"]))[0][measure] for ticker in rows.ticker]
    fig = go.Figure(go.Bar(x=rows.ticker, y=values, marker_color=TEAL))
    fig.update_yaxes(title=FEATURE_LABELS[measure], tickformat=".2f" if measure == "current_ratio" else ".0%")
    st.plotly_chart(chart_style(fig, 270), width="stretch", key="comparison_input_chart")
    st.download_button("Download this comparison", rows.to_csv(index=False),
                       "company_comparison.csv", "text/csv", key="download_comparison")
    st.caption("CSV margins are decimals (0.08 means 8%); columns marked pp are percentage points. "
               "Retrieval timestamps are included in the file.")


def challenge_view(bundle, snapshot):
    st.subheader("Can you beat the benchmark?")
    st.write("Use an earlier year's financial ratios to guess the next year's cash-flow margin. Then reveal the result.")
    cases = {case["id"]: case for case in historical_examples(bundle, snapshot["companies"])}
    answers = st.session_state.setdefault("challenge_answers", {})
    case_id = st.selectbox("Historical case", list(cases), key="challenge_case",
                           format_func=lambda key: f"{cases[key]['name']} · predict period ending {cases[key]['target_period']}")
    case = cases[case_id]
    st.caption(f"Information through {case['input_period']} · {CATEGORIES[case['category_code']]}")
    left, right = st.columns([1.2, 1], gap="large")
    with left:
        history = pd.DataFrame(case["history"])
        fig = go.Figure(go.Scatter(x=history.period, y=history.margin, mode="lines+markers",
                                  line=dict(color=NAVY, width=3),
                                  hovertemplate="%{x}<br>Reported margin: %{y:.2%}<extra></extra>"))
        fig.update_yaxes(tickformat=".0%", title="Previously reported cash-flow margin")
        st.plotly_chart(chart_style(fig, 300), width="stretch", key="challenge_history")
        st.caption(f"No-change benchmark: {case['benchmark']:.2%}")
    with right:
        st.dataframe(pd.DataFrame({
            "Financial input": [FEATURE_LABELS[f] for f in FEATURES],
            "Value": [format_ratio(f, case["inputs"][f]) for f in FEATURES],
        }), hide_index=True, width="stretch")
        answered = case_id in answers
        with st.form(f"guess_form_{case_id}"):
            guess = st.number_input("Your next-year margin (%)", value=None, step=0.1,
                                    format="%.2f", placeholder="For 6.5%, enter 6.5",
                                    key=f"guess_{case_id}", disabled=answered)
            submitted = st.form_submit_button("Lock in my forecast", key="submit_guess", disabled=answered)
        if submitted and guess is None:
            st.warning("Enter a margin before revealing the answer.")
        elif submitted:
            answers[case_id] = float(guess) / 100
            st.rerun()
    if case_id in answers:
        guess = answers[case_id]
        st.markdown(f"#### Actual next-year margin: {case['actual']:.2%}")
        your_error = abs(guess - case["actual"]) * 100
        model_error = abs(case["forecast"] - case["actual"]) * 100
        benchmark_error = abs(case["benchmark"] - case["actual"]) * 100
        c1, c2, c3 = st.columns(3)
        c1.metric("Your absolute error", f"{your_error:.2f} pp")
        c2.metric("Model absolute error", f"{model_error:.2f} pp")
        c3.metric("Benchmark absolute error", f"{benchmark_error:.2f} pp")
        st.write(f"Your guess: **{guess:.2%}** · Model: **{case['forecast']:.2%}** · Benchmark: **{case['benchmark']:.2%}**")
        covered = case["lower"] <= case["actual"] <= case["upper"]
        st.write(f"Model 95% interval: **{case['lower']:.2%} to {case['upper']:.2%}**. "
                 f"The actual outcome was {'inside' if covered else 'outside'} the interval.")
        if your_error < min(model_error, benchmark_error):
            st.success("Your guess was closer than both the model and the benchmark.")
        elif your_error < benchmark_error:
            st.success("Your guess beat the no-change benchmark.")
        else:
            st.info("The no-change benchmark was at least as close. Try another company or year.")
    def next_case():
        remaining = [key for key in cases if key not in answers and key != case_id]
        options = remaining or [key for key in cases if key != case_id]
        st.session_state["challenge_case"] = random.choice(options)
    st.button("Try another case", on_click=next_case, key="next_case")
    if answers:
        your_average = np.mean([abs(value - cases[key]["actual"]) * 100 for key, value in answers.items()])
        model_average = np.mean([abs(cases[key]["forecast"] - cases[key]["actual"]) * 100 for key in answers])
        st.caption(f"Your session: {len(answers)} of {len(cases)} cases answered · "
                   f"Your average error: {your_average:.2f} pp · Model on the same cases: {model_average:.2f} pp")
    st.caption("The challenge uses the original 16 historical cases. Statements are currently available, possibly restated values, "
               "not a point-in-time archive. Refreshing a company does not change these cases.")


def evidence_view(bundle: dict, evidence: dict) -> None:
    st.subheader("Does the regression improve on carrying last year's margin forward?")
    summary = evidence["summary"]["all"]
    st.write(f"This first check uses **{summary['checks']} later annual outcomes from {summary['companies']} selected companies**. "
             "The models were fitted using WRDS data ending in fiscal 2022. These Yahoo outcomes were not used to fit the models or set the intervals.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Regression average absolute error", f"{summary['model']['mae_pp']:.2f} pp")
    c2.metric("Benchmark average absolute error", f"{summary['benchmark']['mae_pp']:.2f} pp")
    c3.metric("Outcomes inside the interval", f"{summary['covered']} / {summary['checks']}")
    st.info(f"Observed coverage is {summary['coverage']:.0%}, with an average total interval width of "
            f"{summary['mean_interval_width_pp']:.2f} percentage points. Wide intervals can cover outcomes while providing limited precision. "
            "This small check does not establish reliable 95% coverage.")
    st.caption("Accuracy results use the saved snapshot. Refreshing a company on the Forecast tab does not rewrite this fixed evaluation.")
    rows = []
    for code, label in CATEGORIES.items():
        result = evidence["summary"].get(str(code))
        if result:
            rows.append({"Category": label, "Checks": result["checks"],
                         "Model MAE (pp)": result["model"]["mae_pp"], "Benchmark MAE (pp)": result["benchmark"]["mae_pp"],
                         "Model RMSE (pp)": result["model"]["rmse_pp"], "Benchmark RMSE (pp)": result["benchmark"]["rmse_pp"]})
    st.dataframe(pd.DataFrame(rows).round(2), hide_index=True, width="stretch")
    st.caption("Lower error is better. MAE is the average absolute error. RMSE gives more weight to large errors. Each category has just four checks.")

    with st.expander("Inspect every historical forecast"):
        records = pd.DataFrame(evidence["records"])
        shown = records[["ticker", "input_period", "target_period", "actual", "forecast", "benchmark", "lower", "upper"]].copy()
        for column in ["actual", "forecast", "benchmark", "lower", "upper"]:
            shown[column] = shown[column].map(lambda value: f"{value:.2%}")
        st.dataframe(shown, hide_index=True, width="stretch")
        st.download_button("Download the 16-check results", records.to_csv(index=False), "retail_forecast_checks.csv", "text/csv")

    st.markdown("#### Which financial measures have the strongest fitted associations?")
    coefficients = np.array([[bundle["models"][str(code)]["standardized_coefficients"][f] for f in FEATURES] for code in CATEGORIES])
    heatmap = go.Figure(go.Heatmap(z=coefficients, x=[FEATURE_LABELS[f] for f in FEATURES], y=list(CATEGORIES.values()),
                                  zmid=0, colorscale=[[0, "#BA6D45"], [0.5, "#F6F8FB"], [1, TEAL]],
                                  text=np.round(coefficients, 2), texttemplate="%{text:.2f}",
                                  colorbar=dict(title="Std. coef."),
                                  hovertemplate="%{y}<br>%{x}<br>Standardized coefficient: %{z:.3f}<extra></extra>"))
    heatmap.update_yaxes(autorange="reversed")
    st.plotly_chart(chart_style(heatmap, 340), width="stretch", config={"displayModeBar": False}, key="coefficient_chart")
    st.caption("Each cell is β × SD(input) / SD(next margin), holding the other model inputs fixed. "
               "The sign describes direction and the magnitude compares fitted associations. Correlated inputs can make rankings unstable. These are not causal effects.")
    training = [{"Category": value["name"], "Companies": value["firms"], "Annual examples": value["examples"]}
                for value in bundle["models"].values()]
    st.dataframe(pd.DataFrame(training), hide_index=True, width="stretch")
    with st.expander("Evaluation limits"):
        for limitation in evidence["limitations"]:
            st.write(f"• {limitation}")


def help_view() -> None:
    st.subheader("Read a forecast in three steps")
    st.markdown("1. Select a retail category and a company in the sidebar.\n"
                "2. Compare the next-year forecast with the no-change benchmark.\n"
                "3. Read the interval and check the later-year evidence before judging precision.")
    st.markdown("#### Try the interactive features")
    st.markdown("- **What-if:** Change five ratios and see the forecast, interval and contributions update. Reset returns to reported values.\n"
                "- **Compare:** Select two or three retailers in the same category. Each uses its own latest annual statements.\n"
                "- **Challenge:** Guess a historical next-year margin, then compare your error with the model and benchmark.\n"
                "- **Ticker search:** Add another eligible retailer from Yahoo. Added companies are available for forecasting, scenarios and comparisons during your session.")
    st.markdown("#### Which tickers can be added?")
    st.write("The app checks the company's Yahoo profile for a US location, equity security and USD financial statements. "
             "Department Stores and Discount Stores map to general merchandise; Grocery Stores maps to food stores, excluding convenience-store businesses; "
             "Apparel Retail maps to apparel. These are project category mappings, not Yahoo-supplied SIC codes.")
    st.write("Yahoo's Specialty Retail label is too broad to use alone. Best Buy, RH, Williams-Sonoma and Arhaus have separately reviewed "
             "business descriptions for the home/electronics category. Other ambiguous businesses need review before the app can forecast them. "
             "An eligible company still needs complete annual inputs and consecutive prior-year sales.")
    st.markdown("#### What is cash-flow margin?")
    st.latex(r"\text{Operating cash-flow margin} = \frac{\text{Cash flow from operating activities}}{\text{Annual sales or revenue}}")
    st.write("A margin of 8% means the business generated eight cents of operating cash flow per dollar of revenue. "
             "This differs from its cash balance divided by sales and from free cash flow, which deducts capital expenditures.")
    st.markdown("#### What does ± mean?")
    st.write("For illustration, a forecast of 8% ± 3 percentage points gives a range from 5% to 11%. "
             "It does not mean 3% of 8%. The app calculates a separate range for each company from its category model.")
    st.write("The 95% level is a target coverage rate across repeated forecasts under the model assumptions. "
             "It is an interval for an individual future outcome, including both coefficient uncertainty and residual variation.")
    st.latex(r"\hat y \;\pm\; t_{0.975,\,n-6}\sqrt{s^2+x^\top\widehat{\mathrm{Cov}}(\hat\beta)x}")
    st.write("The calculation uses classical linear-regression assumptions, including a correctly specified relationship and independent, "
             "normally distributed errors with constant variance. Repeated observations of companies and common economic shocks can violate "
             "these assumptions. The 16 public-data checks provide an initial assessment, not proof of calibration.")
    st.markdown("#### Five predictors, measured before the forecasted year")
    st.dataframe(pd.DataFrame([
        ["Current cash-flow margin", "Operating cash flow / sales"],
        ["Sales growth", "Current sales / previous consecutive-year sales − 1"],
        ["Net profit margin", "Net income / sales"],
        ["Current ratio", "Current assets / current liabilities"],
        ["Debt / assets", "Short-term plus long-term debt / total assets"],
    ], columns=["Predictor", "Calculation"]), hide_index=True, width="stretch")
    st.markdown("#### Scope and data treatment")
    st.write("The four models cover historical SIC 53, 54, 56 and 57. Food stores exclude SIC 5412 convenience stores. "
             "The home category includes electronics. Automotive dealers, gas stations and restaurants are outside the chosen scope.")
    st.write("Training uses US firms with standard consolidated industrial statements in US dollars, including active and inactive firms. "
             "Fiscal years are limited to 2009–2022. Three consecutive eligible retail years supply prior sales, current predictors and next-year margin. "
             "Usable target years are 2011–2022. Missing required values are not filled with zero. Sales, assets and current liabilities must be positive. "
             "Negative profits and negative cash flow remain valid observations.")
    st.write("Yahoo supplies annual statements. Its displayed reporting-period dates are used as labels and are not filing dates. "
             "Refreshing data does not refit the historical models. If a refresh fails, the app retains the clearly labeled saved data.")


def sources_view() -> None:
    st.subheader("Data, course examples and assistance")
    st.markdown("- **Training data:** User-provided Compustat North America Fundamentals Annual export through [WRDS](https://wrds-www.wharton.upenn.edu/).\n"
                "- **Public financial statements:** [Yahoo Finance](https://finance.yahoo.com/), accessed using [yfinance](https://ranaroussi.github.io/yfinance/reference/api/yfinance.Ticker.html).\n"
                "- **OLS and prediction intervals:** [statsmodels documentation](https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.OLSResults.get_prediction.html).\n"
                "- **Interface:** [Streamlit](https://docs.streamlit.io/) and [Plotly](https://plotly.com/python/).\n"
                "- **Course inspiration:** AC420 Lecture 23 heatmap and visualization notebooks, plus the [interactive scatter example](https://github.com/wysocki-bu/visual-1/blob/main/streamlit_app.py), "
                "[filtering example](https://github.com/wysocki-bu/visual-2/blob/main/streamlit_app.py), and "
                "[multi-tab example](https://github.com/wysocki-bu/AC420_example/blob/main/streamlit_app.py). "
                "The project uses newly written code with those interaction and attribution patterns as references.\n"
                "- **AI assistance:** OpenAI ChatGPT/Codex assisted with data auditing, Python implementation, model calculations, explanations and testing. "
                "The student selected the project scope, models, benchmark, interval level, companies and visual direction.")
    st.markdown("#### Mapping public statements to training variables")
    mapping = pd.DataFrame([{"Model input": name, "Yahoo statement": table, "Yahoo field": field}
                            for name, (table, field) in FIELD_MAP.items()])
    st.dataframe(mapping, hide_index=True, width="stretch")
    st.write("Yahoo TotalDebt is used for the debt numerator and may include lease obligations. Missing debt is not assumed to be zero. "
             "The checked overlap values matched the required financial aggregates for six of the eight companies. Walmart revenue and RH debt had small differences.")
    for ticker, note in SOURCE_NOTES.items():
        st.write(f"**{ticker}.** {note}")
    st.write("Ticker eligibility uses Yahoo company profiles and the documented project mappings in retail_categories.py. "
             "Home/electronics business descriptions were reviewed on December 4, 2026: "
             "[Best Buy](https://finance.yahoo.com/quote/BBY/profile/), "
             "[RH](https://finance.yahoo.com/quote/RH/profile/), "
             "[Williams-Sonoma](https://finance.yahoo.com/quote/WSM/profile/) and "
             "[Arhaus](https://finance.yahoo.com/quote/ARHS/profile/).")
    st.caption("New ticker searches are not automatically added to the fixed 16-case evaluation or historical challenge.")
    st.caption("The distributable app contains fitted model parameters and public statement snapshots. The original WRDS file remains separate from the app.")


def source_code_view() -> None:
    st.subheader("Full Python source")
    files = sorted(path.name for path in ROOT.glob("*.py"))
    chosen = st.selectbox("Source file", files, key="source_file")
    st.code((ROOT / chosen).read_text(), language="python", line_numbers=True)


def main() -> None:
    bundle, snapshot, evidence = read_json("models.json"), read_json("public_financials.json"), read_json("evaluation.json")
    loaded = st.session_state.setdefault("loaded_companies", {})
    st.sidebar.markdown("### Choose a retailer")
    with st.sidebar.form("ticker_search"):
        search = st.text_input("Search another ticker", placeholder="COST, DG, ACI, ROST, WSM…", key="ticker_search_text")
        submitted = st.form_submit_button("Add retailer", key="add_ticker", width="stretch")
    if submitted:
        try:
            symbol = normalize_ticker(search)
            with st.spinner(f"Checking {symbol}'s category and annual statements…"):
                company = load_company(symbol)
            loaded[symbol] = company
            st.session_state["category"] = company["category_code"]
            st.session_state[f"company_{company['category_code']}"] = symbol
            st.sidebar.success(f"Added {symbol} to {CATEGORIES[company['category_code']]}. Choose it in Compare too.")
        except ValueError as error:
            st.sidebar.warning(str(error))
        except Exception:
            st.sidebar.warning("Yahoo could not load that ticker right now. Previously loaded companies are still available.")
    st.sidebar.caption("US retailers with USD statements. A verified category and complete annual inputs are required.")
    companies = {**snapshot["companies"], **loaded}
    category = st.sidebar.selectbox("Retail category", list(CATEGORIES), format_func=CATEGORIES.get, key="category")
    candidates = [ticker for ticker, company in companies.items() if company["category_code"] == category]
    ticker = st.sidebar.selectbox("Company", candidates,
                                  format_func=lambda symbol: f"{companies[symbol]['name']} ({symbol})",
                                  key=f"company_{category}")
    selected = companies[ticker]
    if st.sidebar.button("Refresh this company's data", key="refresh", width="stretch"):
        try:
            with st.spinner("Retrieving annual financial statements…"):
                fresh = load_company(ticker)
                if fresh["category_code"] != category:
                    raise ValueError("The company's current category differs from the saved category.")
            loaded[ticker] = fresh
            companies[ticker] = selected = fresh
        except Exception:
            st.sidebar.warning("Yahoo could not provide verified, complete annual data. Keeping the previously loaded statements.")
    source_mode = "Yahoo data fetched this session" if ticker in loaded else "Saved Yahoo snapshot"
    st.sidebar.divider()
    st.sidebar.caption("FOUR CATEGORY MODELS")
    st.sidebar.write("915 annual examples · 126 companies")
    st.sidebar.caption("NEXT-YEAR TARGET")
    st.sidebar.write("Operating cash flow ÷ revenue")
    st.sidebar.caption("Ryan Fang · AC420")
    st.title("Retail cash-flow forecast")
    st.write("How much operating cash could a retailer generate for each dollar of revenue next year?")
    tabs = st.tabs(["Company forecast", "What-if", "Compare", "Challenge", "Model evidence", "Concepts & help", "Sources", "Code"])
    with tabs[0]:
        forecast_view(bundle, ticker, selected, source_mode)
    with tabs[1]:
        scenario_view(bundle, ticker, selected)
    with tabs[2]:
        comparison_view(bundle, category, companies)
    with tabs[3]:
        challenge_view(bundle, snapshot)
    with tabs[4]:
        evidence_view(bundle, evidence)
    with tabs[5]:
        help_view()
    with tabs[6]:
        sources_view()
    with tabs[7]:
        source_code_view()


if __name__ == "__main__":
    main()
