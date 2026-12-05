# AC420 retail cash-flow forecast

First runnable version of the company forecast dashboard. It uses four separate multiple linear regressions to forecast next year's operating cash-flow margin, compares them with a prior-year-margin benchmark, and displays nominal 95% prediction intervals.

## Run the dashboard

Use Python 3.11 or 3.12. Open a terminal in this project folder.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The saved public-data snapshot allows the app to open without a Yahoo request. The sidebar refresh button retrieves the selected company's annual statements with yfinance. It retains the previous data if the request fails or required financial inputs are incomplete. Annual statements are not live cash-flow measurements.

The five tabs contain the forecast, model evidence, accounting concepts and help, sources including AI assistance, and every Python source file. This version has not been deployed to a public URL.

## Agreed scope

| Category | Historical SIC | Training companies | Training examples | Dashboard companies |
|---|---|---:|---:|---|
| General merchandise | 53xx | 24 | 200 | Walmart, Target |
| Food stores | 54xx, excluding 5412 | 29 | 156 | Kroger, Sprouts Farmers Market |
| Apparel and accessories | 56xx | 52 | 405 | TJX, American Eagle Outfitters |
| Home furnishings and electronics | 57xx | 21 | 154 | Best Buy, RH |

There are 915 usable examples from 126 distinct companies in this export. An example is a company-year observation, not a different company. Retail classifications use historical `sich`, not current `sic`. These are the project's operational categories, so diversified companies may sell across categories.

The sample uses USA location, consolidated standard industrial USD records and fiscal 2009–2022. Active and inactive companies remain eligible. It requires three consecutive fiscal years within the merchandise-retail universe (SIC 52–57 or 59) to provide prior sales, current inputs and next-year outcomes. Current-year SIC assigns the category, with convenience stores excluded. The resulting target years are 2011–2022. Complete required inputs are used without zero imputation, winsorization or clipping. Sales, current liabilities and assets must be positive. Negative profits and cash flows remain valid.

## Models and uncertainty

Five predictors enter each OLS regression with an intercept.

1. Current operating cash flow / sales
2. Sales growth from the preceding consecutive fiscal year
3. Net income / sales
4. Current assets / current liabilities
5. (Short-term debt + long-term debt) / total assets

The outcome is next year's operating cash flow / sales. The benchmark predicts that next year's margin equals the current margin. The interval is an individual-outcome OLS Student-t prediction interval, including residual variance and coefficient uncertainty. It is not a confidence interval for the conditional mean. It uses the selected 95% nominal level and preserves negative bounds.

Classical OLS prediction intervals assume an appropriate linear model and independent normal errors with common variance. Repeated company observations, common year shocks, unusual companies and changes after 2022 can violate those assumptions. The app presents this limitation and evaluates actual interval coverage on the later public-data sample. It does not claim guaranteed or calibrated 95% coverage.

Standardized coefficients compare conditional fitted associations, not causal effects or definitive feature-importance rankings. They are computed as coefficient × input standard deviation / target standard deviation.

## First public-data evaluation

The eight selected companies each provide two evaluable later annual outcomes in the saved Yahoo snapshot, for 16 checks. For seven companies, the target periods shown by Yahoo end in January 2025 and January 2026. For Sprouts, they end in December 2024 and December 2025. These labels are Yahoo reporting-period dates, not filing dates or assumptions about the companies' fiscal-year names.

| Metric | Regression | Prior-year benchmark |
|---|---:|---:|
| Mean absolute error | 1.61 percentage points | 1.89 percentage points |
| Root mean squared error | 2.97 percentage points | 3.63 percentage points |

All 16 actual outcomes fall inside their nominal 95% intervals. Average total interval width is 16.26 percentage points, so high observed coverage should not be mistaken for high precision. The regression has lower overall error in this small check. Apparel's benchmark has slightly lower RMSE than the regression, so the regression does not win every comparison.

This is a retrospective check using currently available, potentially restated statements. It is not a point-in-time historical backtest. The selected eight companies are not representative of all retailers, and repeated observations are dependent. No test outcomes were used to fit models, choose among alternative fitted models or calibrate interval widths.

## Data mapping and reproducibility

Yahoo `TotalRevenue`, `OperatingCashFlow`, `NetIncome`, `CurrentAssets`, `CurrentLiabilities`, `TotalAssets` and `TotalDebt` supply public inputs. TotalDebt may include lease obligations. Missing debt is not set to zero. In the checked overlap year, six companies matched the required financial aggregates. Walmart's Yahoo revenue was 0.46% above Compustat sales and RH's debt differed by about 0.03%. These differences are disclosed without silently changing values.

`models.json` contains fitted parameters and aggregate training statistics. `public_financials.json` contains public statement inputs and retrieval timestamps. `evaluation.json` records all 16 later-outcome checks. The original WRDS export is intentionally separate from this project package.

To reproduce training with your own copy of the original export:

```bash
python train.py /path/to/your/wrds_export.csv --output models.json
python evaluate.py
python verify_project.py --wrds-csv /path/to/your/wrds_export.csv
```

To check the app and packaged data without the original WRDS file:

```bash
python verify_project.py
```

## Sources and AI attribution

- Compustat North America Fundamentals Annual through [WRDS](https://wrds-www.wharton.upenn.edu/), provided by the student for model training.
- [Yahoo Finance](https://finance.yahoo.com/) via [yfinance](https://ranaroussi.github.io/yfinance/reference/api/yfinance.Ticker.html) for public annual statements.
- [statsmodels prediction documentation](https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.OLSResults.get_prediction.html).
- [Streamlit](https://docs.streamlit.io/) and [Plotly](https://plotly.com/python/) for the interface and charts.
- AC420 Lecture 23 notebooks and the instructor's [visual-1](https://github.com/wysocki-bu/visual-1), [visual-2](https://github.com/wysocki-bu/visual-2), and [multi-tab app](https://github.com/wysocki-bu/AC420_example) informed interaction, heatmap and attribution patterns. Application code was written for this project.
- OpenAI ChatGPT/Codex assisted with data auditing, Python code, model calculations, explanations and verification. The student selected the scope, model approach, benchmark, 95% interval, eight companies, initial evaluation and light navy/teal visual direction.

Public deployment, browser/mobile visual checks, presentation slides and the demonstration video remain subsequent project steps.
