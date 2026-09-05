# ResearchBench

A comparative framework for statistical and machine-learning methods in
probabilistic time-series forecasting, across finance, macroeconomics, and
energy. Full research design in [SPEC.md](SPEC.md).

## Setup

```bash
python -m venv .venv
source .venv/Scripts/activate  # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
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

## Tests

```bash
pytest tests/ -v
```
