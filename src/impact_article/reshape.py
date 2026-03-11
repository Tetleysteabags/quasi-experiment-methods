"""
Long ↔ wide conversion utilities.
Synthetic Control requires a wide DataFrame: index=date, one column per market.
"""

import pandas as pd


def to_wide(
    df: pd.DataFrame,
    date_col: str = "date",
    market_col: str = "market",
    value_col: str = "total_installs",
) -> pd.DataFrame:
    """
    Pivot long panel → wide (index=date, columns=market).
    Used as input for CausalPy SyntheticControl.
    """
    wide = df.pivot_table(index=date_col, columns=market_col, values=value_col)
    wide.index = pd.to_datetime(wide.index)
    wide.columns.name = None
    return wide


def to_long(
    wide: pd.DataFrame,
    value_name: str = "total_installs",
    date_col: str = "date",
    market_col: str = "market",
) -> pd.DataFrame:
    """
    Pivot wide → long panel.
    """
    long = wide.reset_index().melt(id_vars=date_col, var_name=market_col, value_name=value_name)
    long[date_col] = pd.to_datetime(long[date_col])
    return long.sort_values([market_col, date_col]).reset_index(drop=True)


def split_pre_post(
    df: pd.DataFrame,
    treatment_date: str,
    date_col: str = "date",
):
    """Return (df_pre, df_post) split at treatment_date (exclusive)."""
    t0 = pd.Timestamp(treatment_date)
    return df[df[date_col] < t0].copy(), df[df[date_col] >= t0].copy()
