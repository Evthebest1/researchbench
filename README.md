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
# torch's default PyPI wheel pulls CUDA; this project is CPU-only (SPEC.md
# assumptions) so install the CPU-only build explicitly instead:
pip install torch --index-url https://download.pytorch.org/whl/cpu
cp .env.example .env
```

### API keys (`.env`)

- **FRED** (macro dataset, required): create a free account at
  [fred.stlouisfed.org](https://fred.stlouisfed.org), then request an API
  key under *My Account -> API Keys* (instant). Set `FRED_API_KEY`.
- **Kaggle** (energy dataset, required — this is the default source, despite
  no key being needed for finance/macro): create a free account at
  [kaggle.com](https://kaggle.com), then go to *Settings -> API -> Create
  New Token*. Kaggle now issues a single API token (`KGAT_...`) — set
  `KAGGLE_API_TOKEN`. (Older accounts with a `kaggle.json` containing
  separate `username`/`key` fields can set `KAGGLE_USERNAME`/`KAGGLE_KEY`
  instead.)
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
python -m src.data.pipeline energy    # needs KAGGLE_API_TOKEN
python -m src.data.pipeline all
```

Config for each dataset (source, date range, feature list) lives in
`configs/<dataset>.yaml`.

## Dataset summary

Filled in from real pipeline output, not hand-typed (SPEC.md §2.5):

| Dataset | Frequency | Period | N obs | N features | Target |
|---|---|---|---|---|---|
| Finance | Daily | 2005-04-05 to present | 5385 | 11 | 5-day forward realized volatility |
| Macro | Monthly | 1992-01 to 2026-08 | 416 | 11 | Next-month YoY CPI |
| Energy | Daily | 2002-01-08 to 2018-08-01 | 6050 | 13 | Next-day demand (MWh) |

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

## Neural network (Phase 4)

Small feed-forward net (SPEC.md §3.1: `Dense(64) -> ReLU -> Dense(32) ->
ReLU -> Output`), framed as a secondary check on whether flexibility
beyond tree ensembles helps at this data scale, not a project pillar.
Tuned by exhaustive grid search (`learning_rate` x `dropout`, 9
combinations, all within the 25-iteration budget) over the walk-forward
folds, with early stopping (patience 10 epochs). Trained with quantile
("pinball") loss heads covering every level in the SPEC.md §6 calibration
grid (50/60/70/80/90/95%), with outputs sorted at inference to prevent
quantile crossing; the median head doubles as the point prediction.

Requires `torch` (CPU build — see Setup above).

Real result on finance (2026-09-06 run, all six models): the neural net
(R²=0.280, 80% interval coverage=0.78) lands inside the same cluster as
the tree models and still loses to the naive baseline (R²=0.74) — the
expected outcome per SPEC.md §3.1, not a disappointing one.

## Results generation (Phase 7)

```bash
python -m src.evaluation.report
```

Reads every record in `results/raw/*.json` (produced by Phase 6's
`src.experiments.run_all`) — no retraining, nothing invented — and writes
the paper/website-ready outputs:

- `results/tables/`: `accuracy_baseline.csv`, `calibration.csv`,
  `significance.csv` (deduped pairwise DM/bootstrap tests),
  `robustness_degradation.csv` (relative RMSE degradation per SPEC.md §7),
  `seed_check.csv` (SPEC.md §5 ranking-stability check).
- `results/figures/`: `cross_dataset_rmse.png`, `calibration_reliability.png`,
  `robustness_degradation.png`, `distribution_shift.png` (H4's dedicated
  chart).

Real result on the 2026-09-06 run: naive beats every model on finance
(RMSE 0.00255 vs. XGBoost's 0.00442) but is one of the worst on macro
(RMSE 0.0303 vs. OLS's 0.0106) — direct evidence for H2 and H5. Calibration
is skewed in opposite directions per dataset (finance intervals
over-cover, macro under-covers badly), supporting H3.

## Website (Phase 8)

```bash
cd web
npm install
npm run dev     # http://localhost:3000
npm run build   # static export to web/out/, deployable to Vercel
```

Next.js (App Router) + TypeScript + Tailwind + Recharts, 13 pages, reading
only `results/raw/*.json` at build time — no hand-typed numbers, including
on the Findings page, where every H1–H5 verdict is computed live from the
same records. `npm run build`/`dev` first copies the SHAP PNGs from
`results/figures/` into `web/public/figures/` automatically.

## Paper (Phase 9)

```bash
cd paper
tectonic researchbench.tex   # https://tectonic-typesetting.github.io -- self-contained, no TeX Live install needed
```

IEEE-style, `researchbench.tex` / `references.bib` / `researchbench.pdf`, built from the same `results/tables/` and `results/figures/` outputs as the website (figures are copied into `paper/figures/` since the paper is meant to stand alone). Every number is traceable to git commit `7857a7e`, the commit the tracked `results/raw/*.json` files were generated at (recorded in every JSON record's `git_commit` field) -- nothing in the paper is hand-typed.

## Audit pass (Phase 10)

Four written critiques of the finished project (as a statistician, as an ML researcher, as a student-competition reviewer, as a professor assessing internship readiness) in [`docs/audit/`](docs/audit/). Not a rubber stamp: it surfaces real, code-verified gaps (Ridge/Lasso trained unscaled, no retraining across the multi-year test window, no multiple-comparisons correction, energy's "shift" experiment not being a real shift) that the paper and website don't yet name.

## Tests

```bash
pytest tests/ -v
```
