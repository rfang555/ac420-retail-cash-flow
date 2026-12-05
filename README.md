# AC420 Retail Cash Flow Project
Ryan Fang

This project predicts next year's operating cash-flow margin for retail companies. Cash-flow margin is operating cash flow divided by sales.

[Open the app](https://fang-ryan-ac420-project.streamlit.app/)

## Using the app

- Search a ticker to add an eligible US retailer with complete Yahoo annual data.
- Change five financial ratios in What-if and reset to the reported values.
- Compare two or three companies within the same retail category.
- Guess a historical next-year margin in Challenge, then reveal the result.

Ticker search checks the company category before forecasting. Yahoo's broad Specialty Retail group needs a reviewed company match; currently this includes BBY, RH, WSM and ARHS. Other ambiguous tickers are not forecast.

## Data
The models use Compustat annual data from WRDS for fiscal years 2009–2022. After preparing the data, the training sample contains 915 company-year observations from 126 companies.

Yahoo Finance data is accessed through yfinance for the companies shown in the app.
The eight saved companies keep the app usable without a live download. Added tickers and refreshed statements last for the current session.

## Models
A separate multiple linear regression is used for each group:
- General merchandise
- Food stores, excluding convenience stores
- Apparel and accessories
- Home furnishings and electronics

The predictors are current cash-flow margin, sales growth, net profit margin, current ratio, and debt-to-assets.

Predictions are compared with a benchmark that assumes next year's margin equals the current margin. The app also shows a 95% prediction interval.

## Initial results
Across 16 historical forecast checks, the regression's average absolute error was 1.61 percentage points, compared with 1.89 for the benchmark.

This is a small evaluation sample. The prediction intervals are wide, and their stated coverage depends on the model assumptions.
The 16-case evaluation and challenge use the original saved data. New ticker searches do not change them.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

Data sources, course references, and acknowledgments are listed in the app's Sources tab.

Run the checks with `python verify_project.py`. These use saved data and mocked Yahoo responses.
