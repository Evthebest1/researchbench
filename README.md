# ResearchBench

A comparative framework for statistical and machine-learning methods in
probabilistic time-series forecasting, across finance, macroeconomics, and
energy. Full research design in [SPEC.md](SPEC.md).

## Setup

```bash
python -m venv .venv
source .venv/Scripts/activate  # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pip install -e ".[models]"
cp .env.example .env
```

### API keys (`.env`)

- **FRED** (macro dataset, required): create a free account at
  [fred.stlouisfed.org](https://fred.stlouisfed.org), then request an API
  key under *My Account -> API Keys* (instant). Set `FRED_API_KEY`.
- **Kaggle** (energy dataset, required — this is the default source, despite
  no key being needed for finance/macro): create a free account at
  [kaggle.com](https://kaggle.com), then go to *Settings -> API -> Create
  New Token* to download `kaggle.json`. Set `KAGGLE_USERNAME` and
  `KAGGLE_KEY` from its contents.
- **EIA** (optional): only needed if you switch the energy pipeline to the
  live EIA API instead of the default Kaggle CSV. Register at
  [eia.gov/opendata](https://www.eia.gov/opendata) for an instant free key.

Finance needs no key (`yfinance` is unauthenticated).

## Data pipeline (Phase 1)

Each dataset goes through `download -> clean -> features`, producing
`data/processed/<dataset>.csv`:

```bash
python -m src.data.pipeline finance   # no credentials needed
python -m src.data.pipeline macro     # needs FRED_API_KEY
python -m src.data.pipeline energy    # needs KAGGLE_USERNAME / KAGGLE_KEY
python -m src.data.pipeline all
```

Config for each dataset (source, date range, feature list) lives in
`configs/<dataset>.yaml`.

## Dataset summary

Filled in from real pipeline output, not hand-typed (SPEC.md §2.5):

| Dataset | Frequency | Period | N obs | N features | Target |
|---|---|---|---|---|---|
| Finance | Daily | 2005-04-05 to present | 5385 | 11 | 5-day forward realized volatility |
| Macro | Monthly | TBD | TBD | 10 | Next-month YoY CPI |
| Energy | Daily | TBD | TBD | 12 | Next-day demand (MWh) |

Macro and energy rows are pending FRED/Kaggle credentials (see above).

## Baseline models (Phase 2)

Naive, OLS, Ridge, and Lasso (SPEC.md §3, §5), sharing one interface
(`fit`/`predict`/`predict_interval`) and time-aware walk-forward validation
(SPEC.md §4 — never random k-fold). Ridge/Lasso are tuned via randomized
search over the walk-forward folds only (budget 25, seed 42), never the
final held-out test set.

## ML models (Phase 3)

Random Forest and XGBoost (SPEC.md §3, §5), same interface and tuning
convention as Ridge/Lasso: `RandomizedSearchCV` over the walk-forward
folds, budget 25, seed 42. Prediction intervals use native quantile
methods per SPEC.md §3 rather than the linear family's residual-normal
assumption — Random Forest via quantile regression forests (Meinshausen
2006: empirical quantiles of the *training targets* falling in the same
leaves as the test point, across all trees), XGBoost via its native
`reg:quantileerror` objective, refit at the point model's tuned
hyperparameters.

```bash
python -m src.experiments.finance   # only dataset with real data so far
```

Real result on finance (2026-09-06 run, five models): the naive
persistence baseline (R²=0.74) still beats every fitted model — OLS badly
overfits (R²=-1.15), while Ridge/Lasso/RF/XGBoost cluster around
R²≈0.22–0.31. Random Forest's interval coverage needed a fix along the way:
naive per-tree-prediction quantiles badly under-covered (0.34 vs. 0.80
nominal); switching to a proper quantile regression forest (empirical
quantiles of training targets sharing a test point's leaves) fixed it to
0.85.

## Tests

```bash
pytest tests/ -v
```
