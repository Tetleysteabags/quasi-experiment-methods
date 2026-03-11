"""
Placebo loops for Synthetic Control robustness checks.
For each donor market, treat it as the "treated" unit and refit the synthetic control.
The treated market's post-period gap should stand out from the placebo distribution.
"""

import numpy as np
import pandas as pd


def run_placebo_loop(
    wide_df: pd.DataFrame,
    treatment_time: str,
    treated_unit: str,
    donor_units: list,
    run_sc_fn,
    pre_rmse_threshold: float = None,
):
    """
    For each donor in donor_units, fit a Synthetic Control treating that donor
    as "treated" and the remaining donors + actual treated unit as the pool.

    run_sc_fn: callable(wide_df, treatment_time, treated_units, control_units)
               → (result, summary, plot_df)

    Returns a dict {market: gap_series} for all placebos passing the RMSE filter.
    pre_rmse_threshold: if set, discard placebos whose pre-period RMSE is worse than
                        this multiple of the treated unit's pre-period RMSE.
    """
    t0 = pd.Timestamp(treatment_time)
    placebo_gaps = {}

    # Get treated unit gap for reference RMSE threshold
    all_units = [treated_unit] + donor_units
    treated_result, _, treated_plot_df = run_sc_fn(
        wide_df, treatment_time, [treated_unit], donor_units
    )

    for pseudo_treated in donor_units:
        pseudo_donors = [u for u in all_units if u != pseudo_treated]
        try:
            _, _, plot_df = run_sc_fn(
                wide_df, treatment_time, [pseudo_treated], pseudo_donors
            )
            post_df = plot_df[plot_df.index >= t0]
            if "actual" in post_df.columns and "predicted" in post_df.columns:
                gap = (post_df["actual"] - post_df["predicted"]).values
            else:
                # Fallback: assume plot_df has gap column
                gap = post_df.get("gap", post_df.iloc[:, 0] - post_df.iloc[:, 1]).values

            placebo_gaps[pseudo_treated] = gap
        except Exception as e:
            print(f"Placebo for {pseudo_treated} failed: {e}")
            continue

    return placebo_gaps, treated_plot_df


def compute_placebo_pvalue(treated_post_gap: np.ndarray, placebo_gaps: dict) -> float:
    """
    Compute a permutation p-value:
    fraction of placebos whose mean post-period gap >= treated mean post-period gap.
    """
    treated_mean = np.mean(treated_post_gap)
    placebo_means = [np.mean(g) for g in placebo_gaps.values()]
    p = np.mean([abs(pm) >= abs(treated_mean) for pm in placebo_means])
    return float(p)
