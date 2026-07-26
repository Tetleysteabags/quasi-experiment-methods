# Causal Inference for Mobile Marketers

**Companion code for the Medium article: _Measuring Marketing Impact Without a Perfect Control Market_**

This repo walks through three Bayesian causal inference methods applied to synthetic mobile app marketing data. Each notebook is self-contained and designed to be read alongside the article. Each method is benchmarked against a classical baseline (OLS, SARIMAX) and validated with the standard robustness checks for its design — placebo tests and permutation p-values for Synthetic Control, a parallel-trends check for DiD (see Notebooks below for the full breakdown).

---

## Methods Covered

| Method | When to Use | Notebook |
|---|---|---|
| **Interrupted Time Series (ITS)** | Single market, no control group | `02_its_walkthrough.ipynb` |
| **Synthetic Control (SC)** | Multi-market, no clean control group | `03_synth_control_walkthrough.ipynb` |
| **Difference-in-Differences (DiD)** | Multi-market, treated vs control groups | `04_did_walkthrough.ipynb` |

All models are implemented using [CausalPy](https://causalpy.readthedocs.io/) with PyMC as the Bayesian backend.

---

## Notebooks

| # | Notebook | Description |
|---|---|---|
| 01 | `01_generate_synthetic_data.ipynb` | Generates four synthetic datasets modelling ASO changes, paid campaigns, and pricing rollouts across markets with realistic seasonality |
| 02 | `02_its_walkthrough.ipynb` | Bayesian ITS to isolate an ASO intervention effect in a single market; benchmarked against OLS and SARIMAX |
| 03 | `03_synth_control_walkthrough.ipynb` | Bayesian Synthetic Control with donor correlation analysis, placebo tests, and permutation p-values |
| 04 | `04_did_walkthrough.ipynb` | Bayesian DiD for a multi-market pricing rollout with parallel trends check and OLS benchmark |
| 05 | `05_export_figures.ipynb` | Regenerates all publication-ready figures with consistent styling; includes a method selection decision tree |

---

## Scenarios

The synthetic data models real-world mobile marketing situations:

- **ASO change** (ITS / CITS): A UK metadata update boosting CVR by +8%, estimated to drive ~40k cumulative incremental installs
- **Paid campaign increase** (Synthetic Control): A 60% UK paid spend uplift with a 10-market donor pool and a global shock on 1 Jan 2026
- **Pricing rollout** (DiD): A 16-market rollout (8 treated, 8 control) with a +5% CVR lift on trial-to-paid conversion

---

## Project Structure

```
causality-article/
├── notebooks/
│   ├── 01_generate_synthetic_data.ipynb
│   ├── 02_its_walkthrough.ipynb
│   ├── 03_synth_control_walkthrough.ipynb
│   ├── 04_did_walkthrough.ipynb
│   └── 05_export_figures.ipynb
├── data/
│   └── synthetic/               # Generated parquet files
├── figures/                     # Exported PNG charts
├── src/
│   └── impact_article/          # Shared utilities (data gen, plots, benchmarks)
└── requirements.txt
```

---

## Setup

**Python 3.11+ recommended.** Create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Then run the notebooks in order, starting with `01_generate_synthetic_data.ipynb` to create the datasets.

> **Note:** PyMC/CausalPy models use MCMC sampling. The first run of notebooks 02–04 may take a few minutes per model.

---

## Dependencies

Key packages:

- [`causalpy`](https://causalpy.readthedocs.io/) — Bayesian causal inference models
- [`pymc`](https://www.pymc.io/) — probabilistic programming backend
- `pandas`, `numpy`, `statsmodels`, `scikit-learn` — data handling and benchmarks
- `matplotlib`, `seaborn` — visualisation

See `requirements.txt` for pinned versions.

---

## Figures

All charts are exported to `figures/` and referenced in the article. Key outputs include actual vs counterfactual overlays, pointwise impact series, cumulative impact curves, pre-period fit diagnostics, and placebo test distributions.

---

## License

MIT
