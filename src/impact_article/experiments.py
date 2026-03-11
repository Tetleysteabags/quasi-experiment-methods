"""
Thin wrappers around CausalPy 0.5.0 experiment classes.

API notes (v0.5.0):
  - Fitting happens in the constructor — no .fit() method.
  - Effect summary: .summary()  (not .effect_summary())
  - Plot data:      .get_plot_data()
  - Raw inference:  .idata

Returns consistent (result, summary, plot_df) tuples.
"""

import pandas as pd
import causalpy as cp


BAYESIAN_SAMPLE_KWARGS = {"random_seed": 42, "target_accept": 0.95, "progressbar": False}


def run_its(
    df: pd.DataFrame,
    treatment_time: str,
    formula: str = "total_installs ~ 1 + t + C(dow) + C(month)",
    sample_kwargs: dict = None,
):
    """
    Interrupted Time Series via CausalPy (Bayesian LinearRegression).
    Returns (result, summary_df, plot_df).
    """
    kwargs = sample_kwargs or BAYESIAN_SAMPLE_KWARGS
    model = cp.pymc_models.LinearRegression(sample_kwargs=kwargs)
    result = cp.InterruptedTimeSeries(
        df,
        treatment_time=pd.Timestamp(treatment_time),
        formula=formula,
        model=model,
    )
    summary = result.summary(round_to=2)
    plot_df = result.get_plot_data()
    return result, summary, plot_df


def run_synthetic_control(
    wide_df: pd.DataFrame,
    treatment_time: str,
    treated_units: list,
    control_units: list,
    sample_kwargs: dict = None,
):
    """
    Synthetic Control via CausalPy 0.5.0 (Bayesian WeightedSumFitter).
    wide_df: index=date, columns=markets.
    Returns (result, summary_df, plot_df).
    """
    kwargs = sample_kwargs or BAYESIAN_SAMPLE_KWARGS
    model = cp.pymc_models.WeightedSumFitter(sample_kwargs=kwargs)
    result = cp.SyntheticControl(
        wide_df,
        treatment_time=pd.Timestamp(treatment_time),
        treated_units=treated_units,
        control_units=control_units,
        model=model,
    )
    summary = result.summary(round_to=2)
    plot_df = result.get_plot_data()
    return result, summary, plot_df


def run_did(
    df: pd.DataFrame,
    formula: str = "trial_to_paid_cvr ~ 1 + t + treated*post_treatment",
    time_variable_name: str = "t",
    group_variable_name: str = "treated",
    sample_kwargs: dict = None,
):
    """
    Difference-in-Differences via CausalPy 0.5.0 (Bayesian LinearRegression).

    CausalPy 0.5.0 requirements:
      - df must have a 'unit' column (unique market/unit label)
      - group_variable_name column must be dummy-coded 0/1 (not strings)
      - 'post_treatment' column (0/1) and in formula

    Returns (result, summary_df, plot_df).
    """
    kwargs = sample_kwargs or BAYESIAN_SAMPLE_KWARGS

    # Ensure required columns exist
    df = df.copy()
    if "unit" not in df.columns:
        df["unit"] = df["market"] if "market" in df.columns else df.index.astype(str)
    if group_variable_name not in df.columns and "group" in df.columns:
        df[group_variable_name] = (df["group"] == "treated").astype(int)

    model = cp.pymc_models.LinearRegression(sample_kwargs=kwargs)
    result = cp.DifferenceInDifferences(
        df,
        formula=formula,
        time_variable_name=time_variable_name,
        group_variable_name=group_variable_name,
        model=model,
    )
    summary = result.summary(round_to=2)
    # get_plot_data() not implemented for DiD in CausalPy 0.5.0.
    # Use result.y_pred_treatment, y_pred_counterfactual, x_pred_treatment for plotting.
    return result, summary, None
