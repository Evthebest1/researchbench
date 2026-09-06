# Audit: as an ML researcher

Scope: model choice, tuning process, apples-to-apples comparison fairness (SPEC.md §12, persona 2).

## What holds up

- **Shared interface, real comparability at the plumbing level.** All seven models expose the same `fit`/`predict`/`predict_interval`, so the experiment loop treats them identically — no model gets bespoke handling in `finance.py`/`macro.py`/`energy.py` beyond feature-column selection.
- **Tuning is genuinely walk-forward, not a single split masquerading as one.** Confirmed by reading `ridge_lasso.py`, `random_forest.py`, `xgboost_model.py` directly: `RandomizedSearchCV(cv=folds, ...)` where `folds` come from the same expanding-window generator used for the reported splits.
- **Interval methods are matched to what each model can natively produce** (quantile regression forest for RF, native `reg:quantileerror` for XGBoost, joint pinball heads for the NN) rather than forcing one generic wrapper on everything — a defensible, disclosed choice, not a shortcut.

## Findings

### 1. Ridge and Lasso get no feature scaling; the neural net does
`src/models/ridge_lasso.py` fits `Ridge()`/`Lasso()` directly on raw features with a fixed `alpha` grid (`logspace(-3, 3, 20)` / `logspace(-3, 1, 20)`) and no `StandardScaler` anywhere in the file or its caller. Meanwhile `src/models/neural_network.py` correctly fits a `StandardScaler` on `X_train`/`y_train` inside `.fit()` (properly avoiding leakage) before training.

This is a real fairness problem, not a style nit: Ridge/Lasso penalize coefficient *magnitude*, which is scale-dependent. Finance mixes `volume_rolling_21` (~10⁹) with `ret_1` (~10⁻²); energy mixes `demand_lag1` (~10⁵) with `month_sin` (~[−1, 1]); macro mixes `m2_growth_lag1` (~10⁻³) with `unrate_lag1` (~10⁰). A single alpha grid tuned without scaling will not penalize these features comparably, and it is plausible Ridge/Lasso's fixed, mediocre showing throughout (never best, never far from OLS) partly reflects mis-scaled regularization rather than the regularization itself being unhelpful. This directly weakens the paper's claim that Ridge and Lasso were given a fair shot alongside the NN, which was scaled.

**Fix:** wrap `Ridge`/`Lasso` in a `Pipeline(StandardScaler(), Ridge(...))` inside `_TunedLinearModel.fit()`. Small, mechanical change; would require rerunning all Ridge/Lasso results and everything downstream (tables, figures, paper numbers) to stay honest.

### 2. "Randomized" search is exhaustive for Ridge/Lasso, by construction
`n_iter=min(SEARCH_BUDGET, len(self.alpha_grid))` with a 20-point grid and budget 25 means `n_iter=20`, i.e. every point in the grid is tried. This is *better* than a genuine random subsample (no risk of missing the best alpha), but the paper and methodology text describe "randomized search, capped at 25 iterations" uniformly across all five tuned models, which slightly overstates the randomness involved for Ridge/Lasso specifically. Not a fairness problem, just an imprecise description.

**Fix:** one sentence in the paper's hyperparameter section noting Ridge/Lasso's grid is small enough that the search is exhaustive within budget.

### 3. The neural net's tuning budget is structurally narrower than RF/XGBoost's
RF tunes 4 hyperparameters (`n_estimators`, `max_depth`, `min_samples_leaf`, `max_features`), XGBoost tunes 5, but the NN only tunes `learning_rate` × `dropout` (architecture fixed at `Dense(64)→Dense(32)`). This is explicitly, deliberately scoped that way per SPEC.md §3.1 (the NN is framed as a secondary check, not a co-equal model), and the paper is upfront about it — so this is not a hidden problem. But it does mean the "H1 rejected, tree ensembles/NN don't beat naive" conclusion rests on a much more thoroughly tuned RF/XGBoost than NN; the NN's underperformance specifically is weaker evidence about "flexibility doesn't help at this scale" than RF/XGBoost's is, since a wider architecture search wasn't given the chance to disprove it. The paper already frames the NN result this way in spirit; worth being one degree more explicit that the NN's null result is the weakest-tuned of the three ML models, not just secondary in framing.

### 4. No classical time-series baseline beyond OLS-with-lags
The "statistical" side of H2 is tested only via OLS/Ridge/Lasso on hand-engineered lag features, not a textbook ARIMA/ETS/exponential-smoothing model. This is a legitimate, disclosed scope choice (SPEC.md's model roster is fixed at these six/seven), but a reviewer from classical time-series forecasting would note that "classical statistical models remain competitive" (H2) is really being tested by linear regression on lags, not by the models most associated with that literature. Worth naming in Future Work (the paper already gestures at "regime-switching models" — ARIMA/ETS belongs in the same list, arguably ahead of regime-switching as the more obvious next classical baseline).

### 5. Hyperparameters actually selected are never reported anywhere
`best_params_` is set on every tuned model and even printed to stdout in the throwaway `finance.py` experiment script, but it never makes it into the standardized JSON schema (`results/raw/*.json` has no `best_params` field — confirmed against SPEC.md's schema, which also omits it), so neither the tables, the website, nor the paper ever states what alpha/depth/learning-rate was actually chosen per dataset. A reader can verify the search *space* and *budget* but not the *outcome* of the search. This is a real reporting gap for a project whose whole ethos is "nothing here is hand-typed, everything traceable."

**Fix:** add `best_params: dict | null` to the JSON schema, populate it in `run_all.py`, and add one small table to the website's Methodology or Reproducibility page. Purely additive — doesn't require rerunning any experiment logic, just capturing what's already computed and discarded.

## Verdict
The comparison is fair at the level of interface and validation scheme, but not fully fair at the level of preprocessing: Ridge/Lasso are evaluated in a materially harder setting (unscaled features, fixed alpha grid) than the neural net (scaled features), which undercuts the "apples-to-apples" claim more than anything else found here. The missing best-hyperparameters report is a smaller but easy fix that should happen regardless of whether the scaling issue is corrected.
