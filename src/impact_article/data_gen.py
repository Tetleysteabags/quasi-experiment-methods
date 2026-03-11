"""
Synthetic dataset generators with deterministic seeds.

Seeds:
    Master RNG:              20260309
    aso_its_daily:           20260310
    aso_cits_daily:          20260313
    paid_sc_daily:           20260311
    rollout_did_weekly:      20260312
"""

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def _negbin_from_mean(rng, mean, dispersion=30):
    """NegativeBinomial draw: variance = mean + mean^2 / dispersion."""
    p = dispersion / (dispersion + mean)
    n = dispersion
    return rng.negative_binomial(n, p)


# ---------------------------------------------------------------------------
# Shared latent demand builder
# ---------------------------------------------------------------------------

def _latent_demand(dates, rng, n_markets, global_shock_date="2026-01-01"):
    """
    Returns g_t (n_days,) and shock (n_days,) arrays.
    Trend: +0.03% per day. Seasonality: annual + weekly Fourier.
    """
    n_days = len(dates)
    t = np.arange(n_days)

    trend = 0.0003 * t
    annual = 0.12 * np.sin(2 * np.pi * t / 365) + 0.06 * np.cos(2 * np.pi * t / 365)
    weekly = 0.06 * np.sin(2 * np.pi * t / 7)
    g_t = trend + annual + weekly

    shock_mask = (pd.DatetimeIndex(dates) >= pd.Timestamp(global_shock_date)).astype(float)
    global_shock = 0.18 * shock_mask

    return g_t, global_shock


# ---------------------------------------------------------------------------
# Dataset 1: aso_its_daily
# ---------------------------------------------------------------------------

def make_aso_its_daily(
    start="2024-01-01",
    end="2026-03-31",
    treatment_date="2025-11-01",
    aso_lift=0.08,
    seed=20260310,
    market_quality=0.5,
):
    """
    Single-market daily panel for ITS.
    Intervention: ASO change increases CVR by +8% relative at treatment_date.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq="D")
    n_days = len(dates)
    t = np.arange(n_days)

    g_t, global_shock = _latent_demand(dates, rng, n_markets=1)
    alpha = rng.normal(loc=10.2, scale=0.3)
    eps = rng.normal(0, 0.08, size=n_days)

    log_impr = alpha + g_t + global_shock + eps
    impressions = _negbin_from_mean(rng, np.exp(log_impr), dispersion=30)

    view_rate = _sigmoid(-1.2 + 0.1 * market_quality)
    page_views = rng.binomial(impressions, p=np.clip(view_rate, 0, 1))

    cvr_base = _sigmoid(-2.5 + 0.2 * np.sin(2 * np.pi * t / 365))
    post_mask = (dates >= pd.Timestamp(treatment_date)).astype(float)
    cvr = cvr_base * (1 + aso_lift * post_mask)
    organic_installs = rng.binomial(page_views, p=np.clip(cvr, 0, 1))

    baseline_spend = 500.0
    paid_spend = np.full(n_days, baseline_spend)
    cpc = 0.5
    paid_cvr = 0.08
    paid_clicks = rng.poisson(paid_spend / cpc)
    paid_installs = rng.binomial(paid_clicks, p=paid_cvr)

    total_installs = organic_installs + paid_installs

    dow_names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    month_names = [
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December"
    ]

    df = pd.DataFrame({
        "date": dates,
        "market": "UK",
        "impressions": impressions,
        "page_views": page_views,
        "cvr": cvr,
        "organic_installs": organic_installs,
        "paid_spend": paid_spend,
        "paid_clicks": paid_clicks,
        "paid_installs": paid_installs,
        "total_installs": total_installs,
        "t": t,
        "dow": [dow_names[d.weekday()] for d in dates],
        "month": [month_names[d.month - 1] for d in dates],
        "treatment": True,
        "post": post_mask.astype(bool),
    })
    return df


# ---------------------------------------------------------------------------
# Dataset 1b: aso_cits_daily (UK + control for Comparative ITS)
# ---------------------------------------------------------------------------

def make_aso_cits_daily(
    start="2024-01-01",
    end="2026-03-31",
    treatment_date="2025-11-01",
    aso_lift=0.08,
    seed=20260313,
    headwind_multiplier=0.65,
):
    """
    Two-series daily panel for Comparative ITS: UK (treated, ASO lift) and Control (no lift).
    Same DGP as ITS; control has no intervention. From treatment_date onward, a shared
    headwind is applied to both markets; then +8% CVR lift is applied to UK only.
    Default headwind_multiplier=0.65 yields naive pre/post ~−17% (UK) and ~−19% (control);
    CITS recovers the positive +8% effect (sign reversal).
    Output long format for pivot to wide.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq="D")
    n_days = len(dates)
    t = np.arange(n_days)

    # Shared latent demand (no global shock for clean CITS)
    g_t, _ = _latent_demand(dates, rng, n_markets=2, global_shock_date="2099-01-01")

    dow_names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    month_names = [
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December"
    ]

    headwind_start = pd.Timestamp(treatment_date)
    post_mask = np.asarray(dates >= headwind_start, dtype=bool)

    rows = []
    for i, (mkt, is_treated) in enumerate([("UK", True), ("Control", False)]):
        alpha = rng.normal(loc=10.2, scale=0.3)
        mq = rng.uniform(0.4, 0.6)
        eps = rng.normal(0, 0.08, size=n_days)
        log_impr = alpha + g_t + eps
        impressions = _negbin_from_mean(rng, np.exp(log_impr), dispersion=30)
        view_rate = _sigmoid(-1.2 + 0.1 * mq)
        page_views = rng.binomial(impressions, p=np.clip(view_rate, 0, 1))
        cvr_base = _sigmoid(-2.5 + 0.2 * np.sin(2 * np.pi * t / 365))
        organic_installs = rng.binomial(page_views, p=np.clip(cvr_base, 0, 1))
        paid_spend = np.full(n_days, 500.0)
        paid_clicks = rng.poisson(paid_spend / 0.5)
        paid_installs = rng.binomial(paid_clicks, p=0.08)
        total_installs = np.asarray(organic_installs + paid_installs, dtype=np.float64)
        # Shared headwind: all post-period rows (both markets)
        total_installs[post_mask] *= headwind_multiplier
        # UK only: ASO lift on top of headwind
        if is_treated:
            total_installs[post_mask] *= 1 + aso_lift
        total_installs = np.round(total_installs).astype(np.int64)

        rows.append(pd.DataFrame({
            "date": dates,
            "market": mkt,
            "total_installs": total_installs,
            "t": t,
            "dow": [dow_names[d.weekday()] for d in dates],
            "month": [month_names[d.month - 1] for d in dates],
            "treatment": is_treated,
            "post": (dates >= headwind_start).astype(bool) if is_treated else [False] * n_days,
        }))

    df = pd.concat(rows, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    return df


# ---------------------------------------------------------------------------
# Dataset 2: paid_sc_daily
# ---------------------------------------------------------------------------

def make_paid_sc_daily(
    start="2024-01-01",
    end="2026-03-31",
    treatment_date="2025-11-01",
    global_shock_date="2026-01-01",
    spend_step=0.60,
    seed=20260311,
    markets=None,
    treated_market="UK",
):
    """
    Multi-market daily panel for Synthetic Control.
    Intervention: paid spend +60% in treated_market from treatment_date.
    Global shock on global_shock_date affects all markets.
    """
    if markets is None:
        markets = ["UK", "DE", "FR", "ES", "IT", "NL", "SE", "PL", "PT", "CH"]

    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq="D")
    n_days = len(dates)
    n_markets = len(markets)
    t = np.arange(n_days)

    g_t, global_shock = _latent_demand(dates, rng, n_markets, global_shock_date)

    market_quality = rng.uniform(0.3, 0.7, size=n_markets)
    alpha_m = rng.normal(loc=10.2, scale=0.3, size=n_markets)

    rows = []
    for i, mkt in enumerate(markets):
        eps = rng.normal(0, 0.08, size=n_days)
        log_impr = alpha_m[i] + g_t + global_shock + eps
        impressions = _negbin_from_mean(rng, np.exp(log_impr), dispersion=30)

        view_rate = _sigmoid(-1.2 + 0.1 * market_quality[i])
        page_views = rng.binomial(impressions, p=np.clip(view_rate, 0, 1))

        cvr_base = _sigmoid(-2.5 + 0.03 * market_quality[i] + 0.2 * np.sin(2 * np.pi * t / 365))
        organic_installs = rng.binomial(page_views, p=np.clip(cvr_base, 0, 1))

        is_treated = mkt == treated_market
        post_mask = (dates >= pd.Timestamp(treatment_date)).astype(float)
        baseline_spend = rng.uniform(400, 800)
        # Concave (diminishing returns) spend effect in treated market
        spend_lift = spend_step * post_mask * is_treated
        # Diminishing returns: effective lift tapers via sqrt
        effective_lift = np.sqrt(1 + spend_lift) - 1
        paid_spend = baseline_spend * (1 + effective_lift)

        cpc = rng.uniform(0.4, 0.7)
        paid_cvr = rng.uniform(0.06, 0.10)
        paid_clicks = rng.poisson(np.maximum(paid_spend / cpc, 0))
        paid_installs = rng.binomial(paid_clicks, p=paid_cvr)

        total_installs = organic_installs + paid_installs

        dow_names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        month_names = [
            "January", "February", "March", "April", "May", "June",
            "July", "August", "September", "October", "November", "December"
        ]

        df_mkt = pd.DataFrame({
            "date": dates,
            "market": mkt,
            "impressions": impressions,
            "page_views": page_views,
            "cvr": cvr_base,
            "organic_installs": organic_installs,
            "paid_spend": paid_spend,
            "paid_clicks": paid_clicks,
            "paid_installs": paid_installs,
            "total_installs": total_installs,
            "t": t,
            "dow": [dow_names[d.weekday()] for d in dates],
            "month": [month_names[d.month - 1] for d in dates],
            "treatment": is_treated,
            "post": post_mask.astype(bool),
        })
        rows.append(df_mkt)

    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------------------
# Dataset 3: rollout_did_weekly
# ---------------------------------------------------------------------------

def make_rollout_did_weekly(
    start="2024-01-01",
    end="2026-03-31",
    treatment_date="2025-11-03",
    cvr_lift=0.05,
    trial_to_paid_pp_lift=0.04,
    seed=20260312,
    markets=None,
    treated_markets=None,
):
    """
    Multi-market weekly panel for DiD (pricing/trial-length rollout).
    Intervention: +5% install CVR level shift (legacy) in treated_markets from treatment_date;
    plus trial-to-paid CVR level shift of trial_to_paid_pp_lift (default 4 pp) for DiD outcome.
    Outcome for DiD analysis: trial_to_paid_cvr (proportion 0–1). Parallel pre-trends by construction.
    """
    if markets is None:
        markets = [
            "UK", "DE", "FR", "ES", "IT", "NL",
            "SE", "PL", "PT", "CH", "AT", "BE",
            "DK", "FI", "NO", "IE"
        ]
    if treated_markets is None:
        treated_markets = ["UK", "DE", "FR", "ES", "IT", "NL", "SE", "PL"]

    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq="D")
    n_days = len(dates)
    n_markets = len(markets)
    t_daily = np.arange(n_days)

    g_t, _ = _latent_demand(dates, rng, n_markets, global_shock_date="2099-01-01")  # no shock for DiD

    market_quality = rng.uniform(0.3, 0.7, size=n_markets)
    alpha_m = rng.normal(loc=10.2, scale=0.3, size=n_markets)

    rows = []
    for i, mkt in enumerate(markets):
        is_treated = mkt in treated_markets
        eps = rng.normal(0, 0.08, size=n_days)
        log_impr = alpha_m[i] + g_t + eps
        impressions = _negbin_from_mean(rng, np.exp(log_impr), dispersion=30)

        view_rate = _sigmoid(-1.2 + 0.1 * market_quality[i])
        page_views = rng.binomial(impressions, p=np.clip(view_rate, 0, 1))

        post_mask = (dates >= pd.Timestamp(treatment_date)).astype(float)
        cvr_base = _sigmoid(-2.5 + 0.03 * market_quality[i] + 0.2 * np.sin(2 * np.pi * t_daily / 365))
        cvr = cvr_base * (1 + cvr_lift * post_mask * is_treated)
        organic_installs = rng.binomial(page_views, p=np.clip(cvr, 0, 1))

        baseline_spend = rng.uniform(400, 800)
        paid_spend = np.full(n_days, baseline_spend)
        cpc = rng.uniform(0.4, 0.7)
        paid_cvr = rng.uniform(0.06, 0.10)
        paid_clicks = rng.poisson(paid_spend / cpc)
        paid_installs = rng.binomial(paid_clicks, p=paid_cvr)
        total_installs = organic_installs + paid_installs

        df_mkt = pd.DataFrame({
            "date": dates,
            "market": mkt,
            "impressions": impressions,
            "page_views": page_views,
            "cvr": cvr,
            "organic_installs": organic_installs,
            "paid_spend": paid_spend,
            "paid_clicks": paid_clicks,
            "paid_installs": paid_installs,
            "total_installs": total_installs,
            "treatment": is_treated,
            "post": post_mask.astype(bool),
        })
        rows.append(df_mkt)

    df_daily = pd.concat(rows, ignore_index=True)

    # Aggregate to weekly (W-MON = week ending Monday; last week can spill into next year)
    df_daily["date"] = pd.to_datetime(df_daily["date"])
    end_ts = pd.Timestamp(end)
    df_weekly = (
        df_daily
        .groupby(["market", pd.Grouper(key="date", freq="W-MON")])
        .agg(
            impressions=("impressions", "sum"),
            page_views=("page_views", "sum"),
            cvr=("cvr", "mean"),
            organic_installs=("organic_installs", "sum"),
            paid_spend=("paid_spend", "sum"),
            paid_clicks=("paid_clicks", "sum"),
            paid_installs=("paid_installs", "sum"),
            total_installs=("total_installs", "sum"),
            treatment=("treatment", "first"),
            post=("post", "last"),
        )
        .reset_index()
    )
    # Drop any week whose label is after end (e.g. week ending next year when end=2026-03-31)
    df_weekly = df_weekly[df_weekly["date"] <= end_ts]
    df_weekly["group"] = np.where(df_weekly["treatment"], "treated", "control")
    df_weekly["t"] = df_weekly.groupby("market").cumcount()
    df_weekly["month"] = df_weekly["date"].dt.month_name()

    # Trial-to-paid CVR (outcome for pricing DiD): parallel pre-trends, level shift in treated post
    mq_map = dict(zip(markets, market_quality))
    df_weekly["_mq"] = df_weekly["market"].map(mq_map)
    base = _sigmoid(-2.2 + 0.12 * df_weekly["_mq"] + 0.008 * df_weekly["t"])
    noise = rng.normal(0, 0.008, size=len(df_weekly))
    treated_post = df_weekly["treatment"].astype(float) * df_weekly["post"].astype(float)
    df_weekly["trial_to_paid_cvr"] = np.clip(
        base + trial_to_paid_pp_lift * treated_post + noise, 0.02, 0.98
    )
    df_weekly.drop(columns=["_mq"], inplace=True)

    return df_weekly
