"""
Chart functions for the causality article.
All functions return a matplotlib Figure for easy export.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


# ---------------------------------------------------------------------------
# Shared style
# ---------------------------------------------------------------------------

TREATMENT_COLOR = "#2563eb"   # blue
COUNTERFACTUAL_COLOR = "#64748b"  # slate
IMPACT_COLOR = "#16a34a"       # green
ZERO_LINE_COLOR = "#9ca3af"    # light grey
SHOCK_COLOR = "#f97316"        # orange


def _mark_intervention(ax, treatment_date, label="Intervention", color="black"):
    ax.axvline(pd.Timestamp(treatment_date), color=color, linestyle="--", linewidth=1.2, label=label)


# ---------------------------------------------------------------------------
# 1. Actual vs counterfactual + uncertainty ribbon
# ---------------------------------------------------------------------------

def plot_actual_vs_counterfactual(
    dates,
    actual,
    counterfactual,
    lower,
    upper,
    treatment_date: str,
    title: str = "Actual vs Counterfactual",
    kpi_label: str = "Total Installs",
    figsize=(12, 5),
):
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(dates, actual, color=TREATMENT_COLOR, linewidth=1.5, label="Actual")
    ax.plot(dates, counterfactual, color=COUNTERFACTUAL_COLOR, linewidth=1.5,
            linestyle="--", label="Counterfactual")
    ax.fill_between(dates, lower, upper, color=COUNTERFACTUAL_COLOR, alpha=0.15,
                    label="94% credible interval")
    _mark_intervention(ax, treatment_date)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_ylabel(kpi_label)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.legend()
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 2. Pointwise impact over time
# ---------------------------------------------------------------------------

def plot_pointwise_impact(
    dates,
    impact,
    lower=None,
    upper=None,
    treatment_date: str = None,
    title: str = "Pointwise Impact",
    kpi_label: str = "Incremental Installs",
    figsize=(12, 4),
):
    fig, ax = plt.subplots(figsize=figsize)
    ax.axhline(0, color=ZERO_LINE_COLOR, linewidth=1.0)
    ax.plot(dates, impact, color=IMPACT_COLOR, linewidth=1.5, label="Impact")
    if lower is not None and upper is not None:
        ax.fill_between(dates, lower, upper, color=IMPACT_COLOR, alpha=0.15)
    if treatment_date:
        _mark_intervention(ax, treatment_date)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_ylabel(kpi_label)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.legend()
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 3. Cumulative impact
# ---------------------------------------------------------------------------

def plot_cumulative_impact(
    dates,
    impact,
    treatment_date: str = None,
    title: str = "Cumulative Incremental Impact",
    kpi_label: str = "Cumulative Installs",
    figsize=(12, 4),
):
    cumulative = np.cumsum(impact)
    fig, ax = plt.subplots(figsize=figsize)
    ax.axhline(0, color=ZERO_LINE_COLOR, linewidth=1.0)
    ax.fill_between(dates, 0, cumulative, color=IMPACT_COLOR, alpha=0.25)
    ax.plot(dates, cumulative, color=IMPACT_COLOR, linewidth=2.0)
    if treatment_date:
        _mark_intervention(ax, treatment_date)
    # Annotate endpoint
    ax.annotate(
        f"{cumulative[-1]:,.0f}",
        xy=(dates[-1], cumulative[-1]),
        xytext=(-40, 10),
        textcoords="offset points",
        fontsize=10,
        color=IMPACT_COLOR,
    )
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_ylabel(kpi_label)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 4. Pre-period fit diagnostic
# ---------------------------------------------------------------------------

def plot_preperiod_fit(
    dates_pre,
    actual_pre,
    fitted_pre,
    treatment_date: str,
    rmse: float = None,
    title: str = "Pre-period Fit Diagnostic",
    kpi_label: str = "Total Installs",
    figsize=(12, 4),
):
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(dates_pre, actual_pre, color=TREATMENT_COLOR, linewidth=1.2, label="Actual (pre)")
    ax.plot(dates_pre, fitted_pre, color=COUNTERFACTUAL_COLOR, linewidth=1.5,
            linestyle="--", label="Fitted model")
    _mark_intervention(ax, treatment_date)
    subtitle = f"Pre-period RMSE: {rmse:,.1f}" if rmse is not None else ""
    ax.set_title(f"{title}\n{subtitle}", fontsize=13)
    ax.set_ylabel(kpi_label)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.legend()
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 5. Placebo tests (Synthetic Control)
# ---------------------------------------------------------------------------

def plot_placebo_tests(
    dates_post,
    treated_gap: np.ndarray,
    placebo_gaps: dict,
    treatment_date: str,
    title: str = "Placebo Tests — Post-period Gaps",
    kpi_label: str = "Gap (Actual − Counterfactual)",
    figsize=(12, 5),
):
    """
    placebo_gaps: dict of {market_name: gap_array} for each placebo (donor) market.
    """
    fig, ax = plt.subplots(figsize=figsize)
    ax.axhline(0, color=ZERO_LINE_COLOR, linewidth=1.0)
    for mkt, gap in placebo_gaps.items():
        ax.plot(dates_post, gap, color="#94a3b8", linewidth=0.8, alpha=0.5)
    ax.plot(dates_post, treated_gap, color=TREATMENT_COLOR, linewidth=2.0, label="Treated market")
    _mark_intervention(ax, treatment_date)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_ylabel(kpi_label)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.legend()
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 6. Naive vs model comparison (for article table)
# ---------------------------------------------------------------------------

def plot_naive_vs_model_cits(
    uk_naive_pct: float,
    control_naive_pct: float,
    model_effect_pct: float = 8.0,
    title: str = "CITS: Naive pre/post vs model-based effect",
    figsize=(8, 4.5),
):
    """
    Bar chart: UK naive %, Control naive % (both typically negative), and model effect % (positive).
    Illustrates sign reversal: naive says 'we lost installs', model says '+8% effect'.
    """
    fig, ax = plt.subplots(figsize=figsize)
    labels = ["UK\n(naive pre/post)", "Control\n(naive pre/post)", "Model\n(CITS effect)"]
    values = [uk_naive_pct, control_naive_pct, model_effect_pct]
    colors = [TREATMENT_COLOR, COUNTERFACTUAL_COLOR, IMPACT_COLOR]
    x = np.arange(len(labels))
    bars = ax.bar(x, values, color=colors, edgecolor="none")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Percent change / effect (%)")
    ax.set_title(title, fontsize=14, fontweight="bold")
    # Pad y-limits so data labels stay inside the chart
    y_min, y_max = min(values), max(values)
    padding = max(8, (y_max - y_min) * 0.2)
    ax.set_ylim(y_min - padding, y_max + padding)
    for i, (bar, v) in enumerate(zip(bars, values)):
        ax.annotate(f"{v:+.1f}%", xy=(bar.get_x() + bar.get_width() / 2, v),
                    xytext=(0, 10 if v >= 0 else -14), textcoords="offset points",
                    ha="center", fontsize=11, fontweight="bold", clip_on=True)
    fig.tight_layout()
    return fig


def plot_naive_vs_model_cumulative(
    designs: list,
    naive_thousands: list,
    model_thousands: list,
    title: str = "Naive before/after vs model-based (cumulative incremental)",
    figsize=(9, 4.5),
):
    """
    Grouped bar chart: for each design (ITS, SC, DiD), show naive cumulative vs model cumulative (in thousands).
    """
    fig, ax = plt.subplots(figsize=figsize)
    x = np.arange(len(designs))
    width = 0.35
    bars1 = ax.bar(x - width / 2, naive_thousands, width, label="Naive before/after", color=COUNTERFACTUAL_COLOR)
    bars2 = ax.bar(x + width / 2, model_thousands, width, label="Model-based", color=IMPACT_COLOR)
    ax.set_ylabel("Cumulative incremental (thousands)")
    ax.set_xticks(x)
    ax.set_xticklabels(designs)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend()
    ax.axhline(0, color="black", linewidth=0.8)
    fig.tight_layout()
    return fig
