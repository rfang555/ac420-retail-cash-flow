# AC420 Retail Cash Flow Project
Ryan Fang

This project predicts next year's operating cash-flow margin for retail companies. Cash-flow margin is operating cash flow divided by sales.

[Open the app](https://fang-ryan-ac420-project.streamlit.app/)

## Data
The models use Compustat annual data from WRDS for fiscal years 2009–2022. After preparing the data, the training sample contains 915 company-year observations from 126 companies.

Yahoo Finance data is accessed through yfinance for the companies shown in the app.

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

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

Data sources, course references, and acknowledgments are listed in the app's Sources tab.
