"""OLS models, prior-year benchmark and nominal 95% prediction intervals.

The JSON export contains aggregate fitted parameters, not WRDS firm records.
Prediction intervals are for one future annual outcome, not for the mean.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import t

from retail_cash_flow_data import CATEGORIES, FEATURES


def fit_models(sample: pd.DataFrame, audit: dict) -> dict:
    import statsmodels.api as sm

    result = {
        "schema_version": 1,
        "features": FEATURES,
        "confidence_level": 0.95,
        "target": "Next annual operating cash flow divided by sales/revenue",
        "benchmark": "Next margin equals current margin",
        "interval_method": "Classical OLS Student-t prediction interval for an individual outcome",
        "interval_status": "Nominal 95%; empirical coverage must be assessed on later public data.",
        "audit": audit,
        "models": {},
    }
    for code, label in CATEGORIES.items():
        rows = sample.loc[sample["category_code"].eq(code)]
        x = sm.add_constant(rows[FEATURES], has_constant="add")
        y = rows["next_margin"]
        if len(rows) <= len(FEATURES) + 1 or np.linalg.matrix_rank(x) != x.shape[1]:
            raise ValueError(f"{label} does not support a full-rank five-predictor regression.")
        fitted = sm.OLS(y, x, missing="raise").fit()
        sds = rows[FEATURES].std(ddof=1)
        result["models"][str(code)] = {
            "name": label,
            "examples": int(len(rows)),
            "firms": int(rows["gvkey"].nunique()),
            "target_year_range": [int(rows.target_year.min()), int(rows.target_year.max())],
            "coefficient_names": ["intercept"] + FEATURES,
            "coefficients": fitted.params.to_numpy().tolist(),
            "coefficient_covariance": fitted.cov_params().to_numpy().tolist(),
            "residual_variance": float(fitted.mse_resid),
            "residual_df": int(fitted.df_resid),
            "training_r_squared": float(fitted.rsquared),
            "feature_mean": rows[FEATURES].mean().to_dict(),
            "feature_sd": sds.to_dict(),
            "feature_min": rows[FEATURES].min().to_dict(),
            "feature_max": rows[FEATURES].max().to_dict(),
            "standardized_coefficients": (fitted.params[FEATURES] * sds / y.std(ddof=1)).to_dict(),
        }
    return result


def predict(bundle: dict, category_code: int, features: pd.Series | dict) -> dict:
    """Use x'Cov(beta)x + residual variance, preserving negative bounds."""
    model = bundle["models"][str(category_code)]
    values = np.array([features[name] for name in FEATURES], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("All five financial inputs must be present and finite.")
    x = np.r_[1.0, values]
    mean = float(x @ np.array(model["coefficients"]))
    mean_variance = float(x @ np.array(model["coefficient_covariance"]) @ x)
    se = np.sqrt(model["residual_variance"] + max(0.0, mean_variance))
    critical = t.ppf((1 + bundle["confidence_level"]) / 2, model["residual_df"])
    half_width = float(critical * se)
    extrapolated = [name for name, value in zip(FEATURES, values)
                    if value < model["feature_min"][name] or value > model["feature_max"][name]]
    return {
        "forecast": mean,
        "benchmark": float(features["cash_margin"]),
        "lower": mean - half_width,
        "upper": mean + half_width,
        "half_width": half_width,
        "outside_training_range": extrapolated,
    }


def error_metrics(actual: np.ndarray, predictions: np.ndarray) -> dict:
    error = np.asarray(predictions, dtype=float) - np.asarray(actual, dtype=float)
    if not np.isfinite(error).all() or not len(error):
        raise ValueError("Metrics require at least one finite outcome and prediction.")
    return {"mae_pp": float(np.abs(error).mean() * 100),
            "rmse_pp": float(np.sqrt(np.square(error).mean()) * 100)}
