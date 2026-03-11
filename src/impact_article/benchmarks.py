"""
statsmodels OLS and SARIMAX baselines.
These are "trust anchors" — widely understood, transparent summaries.
"""

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.tsa.statespace.sarimax import SARIMAX


def _date_column(df: pd.DataFrame) -> str:
    """Resolve datetime column name: 'date', 'index' (from reset_index), or first datetime col."""
    if "date" in df.columns:
        return "date"
    if "index" in df.columns and pd.api.types.is_datetime64_any_dtype(df["index"]):
        return "index"
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            return c
    raise KeyError("No datetime column found for treatment split.")


def fit_ols_benchmark(
    df: pd.DataFrame,
    formula: str = "total_installs ~ t + C(dow) + C(month)",
    treatment_date: str = None,
):
    """
    Fit OLS on pre-period (if treatment_date given) or full df.
    Returns (result, counterfactual_series).
    counterfactual_series is out-of-sample prediction for post-period.
    """
    date_col = _date_column(df)
    if treatment_date:
        t0 = pd.Timestamp(treatment_date)
        df_pre = df[df[date_col] < t0].copy()
        df_post = df[df[date_col] >= t0].copy()
    else:
        df_pre = df.copy()
        df_post = None

    result = smf.ols(formula, data=df_pre).fit()

    counterfactual = None
    if df_post is not None and len(df_post) > 0:
        counterfactual = result.predict(df_post)
        counterfactual.index = df_post.index

    return result, counterfactual


def fit_sarimax_benchmark(
    df: pd.DataFrame,
    kpi_col: str = "total_installs",
    exog_cols: list = None,
    treatment_date: str = None,
    order: tuple = (1, 1, 1),
    seasonal_order: tuple = (1, 0, 1, 7),
):
    """
    Fit SARIMAX on pre-period data, predict counterfactual for post-period.
    Returns (result, counterfactual_series).
    """
    date_col = _date_column(df)
    if treatment_date:
        t0 = pd.Timestamp(treatment_date)
        df_pre = df[df[date_col] < t0].set_index(date_col)
        df_post = df[df[date_col] >= t0].set_index(date_col)
    else:
        df_pre = df.set_index(date_col)
        df_post = None

    y = df_pre[kpi_col]
    exog = df_pre[exog_cols] if exog_cols else None

    model = SARIMAX(y, exog=exog, order=order, seasonal_order=seasonal_order)
    result = model.fit(disp=False)

    counterfactual = None
    if df_post is not None and len(df_post) > 0:
        exog_post = df_post[exog_cols] if exog_cols else None
        pred = result.get_prediction(
            start=df_post.index[0],
            end=df_post.index[-1],
            exog=exog_post,
        )
        counterfactual = pred.predicted_mean

    return result, counterfactual


def ols_rmse(result, df_pre: pd.DataFrame, kpi_col: str = "total_installs") -> float:
    """Pre-period RMSE for an OLS result."""
    fitted = result.fittedvalues
    actual = df_pre[kpi_col].values[: len(fitted)]
    return float(np.sqrt(np.mean((actual - fitted) ** 2)))
