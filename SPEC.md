# SPEC.md — ResearchBench

**Project:** ResearchBench — A Comparative Framework for Statistical and Machine-Learning Methods in Probabilistic Time-Series Forecasting
**Author:** Evan Budd — International Bachelor in Business, Data and AI, Mines-PSL × Albert School
**Repo name:** `researchbench`
**License:** MIT
**Purpose of this document:** This is the master specification handed to Claude Code. It is the single source of truth for scope, data, models, evaluation, experiments, hyperparameters, fold boundaries, website structure, and paper structure. Claude Code should not invent research design choices not covered here — if something is genuinely ambiguous, it should ask rather than assume.

**Assumptions made explicit (author deferred these — stated here so nothing is silently guessed later):**
- Compute: CPU-only. No GPU assumed anywhere in this spec; the neural network architecture is deliberately kept small so CPU training stays fast.
- Hyperparameter tuning: randomized search with a small, fixed, documented budget (not full grid search) — prioritizes speed while staying defensible, since the budget and search space are stated explicitly in the paper.
- SHAP interpretability: included, but scoped small (one subsection, one figure per dataset) — not a deep dive.
- Citation style: IEEE numbered (`[1]`, `[2]`, ...), consistent with CS/ML convention.
- No specific target professors were named, so dataset/finding emphasis is left balanced across finance/macro/energy rather than tilted toward one field.

---

## 0. How to use this document with Claude Code

Do not tell Claude Code to "build ResearchBench." Work in the phases below, in order, and do not let it move to a later phase until the current one runs and produces real output.

**Standing instruction to paste at the start of every phase:**
> Read SPEC.md in full before doing anything. Implement only what is specified for the current phase. Do not implement later phases. Do not invent datasets, models, results, or findings that are not either specified here or produced by code you write and run. If something in this spec is ambiguous or you must make a judgment call, stop and ask me instead of guessing.

**Phase order (do not reorder):**
0. Spec review (Claude Code reads SPEC.md, flags ambiguities/risks — no code written yet)
1. Data pipeline (ingestion + cleaning + features, all 3 datasets — §2)
2. Baselines (naive, linear, ridge, lasso — §3, §5)
3. ML models (Random Forest, XGBoost — §3, §5)
4. Neural network (secondary role — §3.1, §5)
5. Evaluation framework (metrics, calibration, significance testing, SHAP — §6)
6. Experiments (robustness suite — §7)
7. Results generation (tables + figures from real experiment output only — §6)
8. Website (Next.js, reads `results/*.json` only — §8)
9. Paper (LaTeX, every number traceable to a results file — §9)
10. Audit pass (self-critique personas — §11)

---

## 1. Research question and hypotheses

**Central question:** How do statistical and machine-learning models compare in predictive accuracy, uncertainty calibration, and robustness when forecasting time series across financial, macroeconomic, and energy domains?

**Hypotheses (fixed before results are seen — do not rewrite after the fact):**
- **H1:** More flexible ML models (RF, XGBoost) improve point-prediction accuracy over linear/statistical baselines, but the margin varies by domain.
- **H2:** Classical statistical models remain competitive on series with strong autocorrelation and few regime changes (expected: macro).
- **H3:** Predictive accuracy and interval calibration are not equivalent — a model can win on RMSE and lose on calibration.
- **H4:** Under distribution shift, all models degrade, but ML models degrade more than linear ones because they fit more idiosyncratic structure in the training period.
- **H5:** Model performance rankings are not stable across domains — the "best" model depends on the data-generating process, not just model sophistication.

The paper must state, per hypothesis, whether it was supported / partially supported / rejected, with the specific number that justifies the verdict.

---

## 2. Datasets — exact sources, features, and targets

All three use publicly accessible data. Where an API key is required, exact setup steps are in §2.4.

### 2.1 Finance — realized volatility of the S&P 500

- **Source:** Yahoo Finance via the `yfinance` package. Tickers: `^GSPC` (index), `^VIX` (implied vol).
- **Period:** 2005-01-01 to present (spans the 2008 GFC and 2020 COVID crash — both used later in the distribution-shift experiment).
- **Target:** next-day forward-looking 5-day realized volatility, i.e. `target[t] = std(log_returns[t+1 : t+5])`. Forecasting raw price level is explicitly disallowed (non-stationary, makes the naive baseline look artificially strong).
- **Features:**
  - `ret_1`, `ret_5`, `ret_21` — lagged log returns
  - `realized_vol_5`, `realized_vol_21`, `realized_vol_63` — trailing realized vol at multiple windows
  - `vix_level`, `vix_change_1`
  - `volume_rolling_21`
  - `momentum_21` — cumulative return over trailing 21 trading days
  - `drawdown_63` — max drawdown over trailing 63-day window

### 2.2 Macroeconomics — US inflation (YoY CPI)

- **Source:** FRED, via `fredapi`. Series: `CPIAUCSL` (target basis), `UNRATE`, `FEDFUNDS`, `M2SL`, `INDPRO`, `DCOILWTICO`.
- **Period:** 1990-01 to present (monthly — far fewer observations than the other two datasets; this asymmetry must be named explicitly in the Limitations section of the paper).
- **Target:** next-month YoY CPI inflation rate.
- **Features:** `cpi_yoy_lag1`, `cpi_yoy_lag3`, `cpi_yoy_lag12`, `unrate_lag1`, `fedfunds_lag1`, `m2_growth_lag1`, `indpro_lag1`, `oil_change_lag1`, month encoded as `sin(2π·month/12)` / `cos(2π·month/12)` (cyclical encoding, not raw one-hot, to avoid an artificial Dec→Jan discontinuity).

### 2.3 Energy — electricity demand

- **Primary source (default — no API key needed):** the public **PJM Hourly Energy Consumption** dataset (static CSV, widely mirrored, no auth), aggregated from hourly to daily total demand.
- **Optional live-data alternative:** EIA Open Data API (`api.eia.gov`) for a chosen balancing authority, if the author later wants to refresh with the most current data — documented in the README as an alternative path, not the default.
- **Target:** next-day total demand (MWh).
- **Features:** `demand_lag1`, `demand_lag7`, `demand_rolling_avg7`, `day_of_week` (cyclical or one-hot), `month` (cyclical), `is_us_holiday` (via the `holidays` Python package). Temperature/humidity: include only if a matching public weather series for the same region/period can be joined without a paid API — if not cleanly available, state this as a deliberate scope cut in Limitations rather than forcing a weak join.

### 2.4 API key setup (document verbatim in README)

- **FRED:** create a free account at fred.stlouisfed.org → request an API key (instant, no approval wait) → store as `FRED_API_KEY` in a local `.env` file (never committed).
- **EIA (optional, only if using the live-data alternative):** register at eia.gov/opendata → instant free key → store as `EIA_API_KEY`.

### 2.5 Dataset summary table (fill in once the pipeline runs — never pre-fill with invented numbers)

| Dataset | Frequency | Period | N obs | N features | Target |
|---|---|---|---|---|---|
| Finance | Daily | 2005–present | TBD | 8 | 5-day forward realized volatility |
| Macro | Monthly | 1990–present | TBD | 8 | Next-month YoY CPI |
| Energy | Daily | TBD (per source) | TBD | 6–8 | Next-day demand (MWh) |

---

## 3. Models

Six models, identical interface (`fit(X_train, y_train)`, `predict(X_test)`, `predict_interval(X_test, level)`):

1. **Naive baseline** — persistence forecast for finance/energy (`tomorrow = today`); seasonal naive for macro (`same month last year`). Never skip this.
2. **Linear regression** (OLS).
3. **Ridge regression** and **Lasso regression** — both included (cheap, and the RF/Lasso feature-selection contrast is a useful discussion point).
4. **Random Forest** (`RandomForestRegressor`).
5. **XGBoost** (`XGBRegressor`).
6. **Feed-forward neural network** — see §3.1 for its role.

Prediction intervals: quantile regression / native quantile-loss training for RF and XGBoost; Ridge/Lasso/OLS use residual-based intervals under a stated normality assumption (name the assumption in the methodology — do not silently assume it); the NN uses quantile loss heads for the 10th/50th/90th (etc.) percentiles.

### 3.1 Note on the neural network's role (deliberate deviation from a "co-equal sixth model")

Architecture: `Input → Dense(64) → ReLU → Dense(32) → ReLU → Output`. Kept intentionally small so CPU training is fast and so it does not become the project's time sink. Frame it in the paper as a **deliberate check on whether flexibility beyond tree ensembles helps at this data scale** — not a pillar the project depends on. If it underperforms XGBoost/RF (expected, given dataset sizes), that itself is a stated, informative finding about the practical ceiling of model complexity on tabular data this size — not a disappointing result to downplay.

---

## 4. Validation methodology — time-aware only, exact rule per dataset

**Never use random/shuffled k-fold cross-validation on any of these datasets.** Use expanding-window walk-forward validation, mechanically built on `sklearn.model_selection.TimeSeriesSplit` but with calendar-meaningful boundaries, not arbitrary equal-sized chunks:

**General rule (apply per dataset, adapting to the actual pulled date range — do not hardcode fold dates before knowing the data range):**
- Reserve the most recent **15–20% of the timeline** as a final untouched test set, used exactly once, never touched during tuning.
- Of the remaining ~80–85%, use the first **50%** as the minimum initial training window.
- Walk forward in **annual** increments for finance and energy (daily data), and in **multi-year (e.g. 5-year) increments** for macro, given its much lower monthly frequency and far shorter total series.
- At each step: train on everything up to time *t*, validate on the next increment, then extend the training window and repeat.

**Distribution-shift experiment (§7) uses a separate, deliberately chosen split, not the walk-forward folds:**
- Finance: train ending before 2020, test on 2020–2021 (COVID shock).
- Macro: train ending before 2021, test on 2021–2023 (the real post-pandemic inflation surge — a genuine regime change, not synthetic).
- Energy: train on the earlier ~70% of its period, test on the most recent ~15–20% not otherwise used, chosen for the clearest visible regime difference in the actual data (Claude Code should inspect the series and pick this window explicitly, stating why).

---

## 5. Hyperparameter search — exact spaces and fixed budget

**Method:** `RandomizedSearchCV`-style search, budget capped at **25 iterations per model per dataset**, scored on the walk-forward validation folds only (never on the final test set). Global seed `42` for the primary run. State the exact budget and seed in `configs/*.yaml` and again in the paper's methodology section — a documented, capped budget is a legitimate and common practice, not a shortcut, as long as it's disclosed.

- **Ridge:** `alpha` ∈ logspace(-3, 3, 20)
- **Lasso:** `alpha` ∈ logspace(-3, 1, 20)
- **Random Forest:** `n_estimators` ∈ {100, 300, 500}; `max_depth` ∈ {3, 5, 10, None}; `min_samples_leaf` ∈ {1, 5, 10}; `max_features` ∈ {"sqrt", "log2", 0.5}
- **XGBoost:** `n_estimators` ∈ {100, 300, 500}; `max_depth` ∈ {3, 5, 7}; `learning_rate` ∈ {0.01, 0.05, 0.1}; `subsample` ∈ {0.7, 0.9, 1.0}; `colsample_bytree` ∈ {0.7, 0.9, 1.0}
- **Neural network:** architecture fixed (§3.1); tune only `learning_rate` ∈ {1e-2, 1e-3, 1e-4} and `dropout` ∈ {0, 0.1, 0.2}; train with early stopping, patience = 10 epochs.

**Seed robustness check (do this once, not for every experiment — time-budget reasons):** re-run the §7 baseline experiment only, for all six models, with seeds `{42, 123, 2024}`, and report in the paper whether the model ranking is stable across seeds. This is enough to preempt the "is this just seed luck" question without tripling the total compute budget.

---

## 6. Evaluation framework

**Point-accuracy metrics (every model × dataset × fold):** RMSE, MAE, R². MAPE for macro and energy only (unstable near zero, which finance volatility can approach — guard or omit for finance).

**Calibration metrics:** coverage of 80% and 95% prediction intervals against actual outcomes; reliability-diagram data across a grid of nominal levels (50, 60, 70, 80, 90, 95%).

**Significance testing (core, not optional):** Diebold-Mariano test comparing each pair of models' forecast errors on the held-out test period, per dataset — report *which* pairwise RMSE differences are statistically significant at p<0.05, not just which point estimate is lower. Where sample size makes DM unreliable (macro's low observation count), fall back explicitly to bootstrapped confidence intervals on the RMSE difference and say so in the methodology.

**Interpretability (SHAP, scoped small):** for the XGBoost model on each dataset, compute SHAP values and produce one summary plot (top 10 features) per dataset. This becomes one short subsection in the paper (not a full chapter) and one lightweight page on the website — enough to demonstrate interpretability awareness without turning into its own research thread.

**Standardized result record — every run must emit exactly this schema to `results/raw/*.json`:**

```json
{
  "dataset": "finance",
  "model": "xgboost",
  "experiment": "baseline",
  "seed": 42,
  "git_commit": "<hash>",
  "train_period": "2005-01-01/2018-12-31",
  "test_period": "2019-01-01/2020-12-31",
  "rmse": 0.123,
  "mae": 0.091,
  "mape": null,
  "r2": 0.41,
  "coverage_80": 0.78,
  "coverage_95": 0.94,
  "dm_test_vs": {"linear": {"stat": 2.1, "p_value": 0.03}},
  "run_timestamp": "2026-11-02T14:00:00Z"
}
```

The website and paper read only from these files — nothing hand-typed, ever.

---

## 7. Robustness experiments

Run each, per dataset, per model, using the schema above (the `experiment` field distinguishes them):

1. **Baseline** — the walk-forward split from §4.
2. **Small-data** — train on a reduced recent window (e.g. last 2 years / last few years, dataset-dependent) to observe degradation.
3. **Feature noise** — inject Gaussian noise, calibrated to each feature's own standard deviation, into a fraction of features at test time.
4. **Missing data** — randomly null out 10% and 25% of feature values, impute with a simple method (e.g. forward-fill or median), measure degradation.
5. **Outliers** — inject synthetic extreme values into a small fraction of training observations.
6. **Distribution shift** — the dedicated splits defined in §4.

Report **relative degradation** (% increase in RMSE vs. that model's own baseline), not just raw numbers, so degradation is comparable across datasets with very different natural scales.

---

## 8. Website (Next.js + TypeScript + Tailwind + Recharts)

No auth, no database, no backend server beyond static JSON — a research presentation site, not a product. Deploy to Vercel as a static/SSG export.

**Pages:**
1. **Home** — one-sentence pitch; 3 datasets / 6 models / N experiments summary.
2. **Research Question** — the question and H1–H5, framed as pre-registered before results.
3. **Methodology** — pipeline diagram, walk-forward validation explanation, why time-aware splitting matters.
4. **Datasets** — 3 cards (§2), each with source, period, N, features, target, preprocessing notes.
5. **Models** — 6 cards (§3), each with what/why/advantages/limitations.
6. **Results** — main table (model × dataset × metric), filterable, reads `results/raw/*.json` at build time.
7. **Calibration** — reliability diagrams per dataset, expected-vs-actual coverage table.
8. **Robustness** — degradation tables/charts per experiment type (§7); the distribution-shift finding gets its own prominent chart.
9. **Significance** — plain presentation of the DM test results: which model differences are/aren't statistically real.
10. **Interpretability** — the SHAP summary plots (§6), one per dataset, with a short explanation of what drives each model's predictions.
11. **Findings** — H1–H5 verdicts, each with the specific number that supports it.
12. **Reproducibility** — clone/install/run instructions, the git commit hash of the exact reported run, seeds, dataset version notes.
13. **Research Paper** — embedded/linked PDF.

---

## 9. GitHub repository structure

```
researchbench/
├── README.md
├── LICENSE                  (MIT)
├── requirements.txt
├── pyproject.toml
├── .env.example             (FRED_API_KEY=, EIA_API_KEY= — never commit the real .env)
├── configs/
│   ├── finance.yaml
│   ├── macro.yaml
│   └── energy.yaml
├── data/{raw,processed}/
├── src/
│   ├── data/{download.py, clean.py, features.py}
│   ├── models/{baseline.py, linear.py, ridge_lasso.py, random_forest.py, xgboost_model.py, neural_network.py}
│   ├── evaluation/{metrics.py, calibration.py, significance.py, robustness.py, interpretability.py}
│   └── experiments/{finance.py, macro.py, energy.py, run_all.py}
├── results/{raw/*.json, tables/, figures/}
├── notebooks/
├── paper/{researchbench.tex, researchbench.pdf, references.bib}
└── web/  (Next.js app)
```

Commit frequently with real conventional-commit messages (`feat:`, `fix:`, `docs:`) as work progresses — the commit history is itself part of what a researcher will look at.

---

## 10. Paper (LaTeX, IEEE-style numbered citations, 8 pages + references)

1. **Title page** — "ResearchBench: A Comparative Study of Statistical and Machine-Learning Methods for Probabilistic Time-Series Forecasting." Evan Budd, International Bachelor in Business, Data and AI, Mines-PSL × Albert School. Independent research project, 2026–2027.
2. **Abstract** (150–200 words) — question, data, models, principal findings.
3. **Introduction** — why forecasting, why uncertainty, why cross-domain comparison; research question; H1–H5.
4. **Data** — 2.1 finance, 2.2 macro, 2.3 energy; summary table (§2.5).
5. **Methodology** — preprocessing, features, walk-forward validation diagram, models, hyperparameter search space and budget (§5), metrics, significance testing method.
6. **Models** — compact table (class / advantage / limitation) for all six, NN framed per §3.1.
7. **Results** — accuracy table + figures, cross-dataset comparison figure.
8. **Robustness, calibration & interpretability** — reliability diagrams, distribution-shift results, missing-data/noise/outlier degradation, significance test outcomes, SHAP summary plots.
9. **Discussion** — hypothesis-by-hypothesis verdict with supporting numbers; why models performed as they did; limitations (macro's much smaller sample size vs. the other two datasets, no causal claims, capped hyperparameter search budget, no transformer/foundation-model baseline, energy weather features possibly limited); future work (conformal prediction, Bayesian methods, regime-switching models).
10. **References** — real sources only: FRED, EIA/PJM, `yfinance`, scikit-learn, the XGBoost paper, the original Diebold-Mariano paper, relevant forecasting/calibration literature, SHAP paper. Maintain `references.bib`, IEEE numbered style. No AI-tool citations, no generic web citations.

---

## 11. What this project deliberately does NOT include

No authentication, no user accounts, no payments, no live-serving backend for the website, no MLflow (the flat JSON results ledger + git commit hash is sufficient reproducibility infrastructure at this scale), no claim of a novel algorithm, no GPU dependency.

---

## 12. Audit pass (after everything above is built)

Ask Claude Code to review the finished project from four angles, one at a time, each producing a written critique kept in `docs/audit/`:
1. As a statistician — methodological soundness of the validation scheme and significance testing.
2. As an ML researcher — model choice, tuning process, apples-to-apples comparison fairness.
3. As an academic reviewer scoring it for a student research competition.
4. As a professor affiliated with Mines-PSL / Polytechnique / CREST assessing readiness for a research internship.

Treat this as a useful self-check, not a substitute for a real second opinion — if 20 minutes with an actual researcher, teacher, or PhD student is available before finalizing the paper, that feedback outweighs all four of the above combined.
