"""
Time feature engineering: t counter, dow, month, scaling, daily→weekly aggregation.
"""

import numpy as np
import pandas as pd


def add_time_features(df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    """Add t (integer counter), dow, and month columns. Operates in-place."""
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col).reset_index(drop=True)
    df["t"] = np.arange(len(df))
    df["dow"] = df[date_col].dt.day_name()
    df["month"] = df[date_col].dt.month_name()
    return df


def add_time_features_panel(
    df: pd.DataFrame,
    date_col: str = "date",
    market_col: str = "market",
) -> pd.DataFrame:
    """Add t counter per market (resets to 0 for each market group)."""
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values([market_col, date_col]).reset_index(drop=True)
    df["t"] = df.groupby(market_col).cumcount()
    df["dow"] = df[date_col].dt.day_name()
    df["month"] = df[date_col].dt.month_name()
    return df


def daily_to_weekly(
    df: pd.DataFrame,
    date_col: str = "date",
    market_col: str = "market",
    sum_cols: list = None,
    mean_cols: list = None,
    last_cols: list = None,
) -> pd.DataFrame:
    """
    Aggregate a daily panel to weekly (week starting Monday).
    sum_cols: columns to sum (e.g. installs, clicks)
    mean_cols: columns to average (e.g. cvr)
    last_cols: columns to take the last value of (e.g. post flag)
    """
    if sum_cols is None:
        sum_cols = ["impressions", "page_views", "organic_installs",
                    "paid_clicks", "paid_installs", "total_installs"]
    if mean_cols is None:
        mean_cols = ["cvr", "paid_spend"]
    if last_cols is None:
        last_cols = ["post", "treatment"]

    agg_dict = (
        {c: (c, "sum") for c in sum_cols}
        | {c: (c, "mean") for c in mean_cols}
        | {c: (c, "last") for c in last_cols}
    )

    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    weekly = (
        df.groupby([market_col, pd.Grouper(key=date_col, freq="W-MON")])
        .agg(**agg_dict)
        .reset_index()
    )
    weekly["t"] = weekly.groupby(market_col).cumcount()
    weekly["month"] = weekly[date_col].dt.month_name()
    return weekly


def scale_kpi(series: pd.Series, method: str = "standard") -> pd.Series:
    """Scale a KPI series. method: 'standard' (z-score) or 'minmax'."""
    if method == "standard":
        return (series - series.mean()) / series.std()
    elif method == "minmax":
        return (series - series.min()) / (series.max() - series.min())
    raise ValueError(f"Unknown scaling method: {method}")
