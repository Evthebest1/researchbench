# Audit: as a statistician

Scope: methodological soundness of the validation scheme and significance testing (SPEC.md §12, persona 1). This is a critique, not a rubber stamp — it names what would not survive a careful referee, alongside what already holds up.

## What holds up

- **No random k-fold anywhere.** `src/data/splits.py` builds expanding-window folds from calendar boundaries, and hyperparameter search (`RandomizedSearchCV(cv=folds, ...)` in `src/models/ridge_lasso.py`, `random_forest.py`, `xgboost_model.py`) is scored only on those folds, never the final test set. This is the single most common time-series-CV bug and it is not present here.
- **DM test implementation is correct for h=1.** `significance.py`'s `diebold_mariano()` uses a HAC-style variance with `h-1` lags; every target in this project is one-step-ahead, so `h=1` correctly reduces to the simple variance case. The general form being kept "since it costs nothing extra" is fine engineering, not a correctness issue.
- **The bootstrap fallback threshold is at least principled and disclosed**, even though (see below) it doesn't end up doing much work.

## Findings

### 1. No multiple-comparisons correction across 21 simultaneous DM tests per dataset
`significance.py`'s `pairwise_significance()` runs all $\binom{7}{2}=21$ pairs per dataset (63 tests total across the project) and reports each at the same $p<0.05$ threshold with no Bonferroni, Holm, or Benjamini-Hochberg adjustment. At $\alpha=0.05$ across 21 tests, roughly one "significant" pairwise difference per dataset is expected by chance alone even if every model were identical. Macro shows 17/21 significant pairs, which is likely mostly real given the RMSE spreads involved, but the exact boundary cases (the "least significant" pairs reported in the paper, e.g. Random Forest vs. Ridge on finance at $p=0.83$, are fine; it's the ones sitting just under 0.05 that a referee would ask about) are exactly where multiplicity matters and isn't accounted for anywhere in the code, paper, or website.

**Fix:** apply a Benjamini-Hochberg correction within each dataset's 21-test family and report both raw and adjusted significance. This is a small change to `significance_table()` in `report.py` and changes nothing already computed.

### 2. The single biggest design choice behind the headline finding is undisclosed
Every model in `src/experiments/finance.py` (and the macro/energy equivalents) is fit **once** on the training window and then calls `.predict()` across the *entire* multi-year held-out test period in one shot — finance's test period is ~3.75 years, macro's ~5.7 years, energy's ~2.6 years, with no periodic refit anywhere in between.

This matters more than it looks: naive is *structurally exempt* from staleness (it always reads the most recent lag, drift or not), while every fitted model's coefficients/trees/weights are frozen at the training cutoff and asked to extrapolate years forward. Naive winning every dataset is consistent with real forecasting behavior, but it is also exactly the outcome this evaluation protocol is biased toward producing, independent of whether a periodically-retrained Ridge or XGBoost would actually close the gap. This confound is not named anywhere in the paper's Limitations section, and it should be — a referee who has run a forecasting backtest before will ask about it immediately.

**Fix (cheap for the paper, not required to redo results):** add one sentence to Limitations naming this explicitly. **Fix (more work, optional):** add one experiment arm that refits annually within the test period and compares naive's margin under that protocol.

### 3. Energy's "distribution shift" experiment is not actually a distribution shift
`src/data/splits.py`'s own docstring for `distribution_shift_split()` states plainly that energy's 2002–2018 PJM series shows no comparable regime break to finance's COVID crash or macro's inflation surge (annual mean/std nearly flat throughout), and the chosen 2014–2015 window was picked only because it was "the largest available... slice," not because it contains a real shift. The results bear this out: every energy model except naive *improves* under the "shift" split.

H4 is evaluated identically across all three datasets as if they tested the same phenomenon. They don't — two datasets test a real regime change and one tests a mild secular trend inside an otherwise stable series. The H4 "rejected" verdict is still probably right (finance and macro alone would likely have supported a milder, domain-dependent version of it), but stating it as a uniform three-dataset test overstates what was actually tested.

**Fix:** in the paper's H4 discussion, state explicitly that energy's arm is a weak-shift control rather than a matched regime change, and let the finance/macro comparison carry the hypothesis test.

### 4. Residual-normal intervals are used exactly where the residuals are least likely to be normal
OLS's negative R² on finance (−1.15) and macro (−1.27) means its residuals over the test period are almost certainly not the well-behaved, homoskedastic, symmetric errors the normal-interval assumption (`residual_normal_interval` in `src/models/base.py`) requires — and this is disclosed as an assumption in the methodology, which is good practice, but no diagnostic (Q-Q plot, Shapiro-Wilk, or even a skewness/kurtosis number) is ever computed to check it. The calibration results (OLS's 80% interval empirically covering 77.5% on finance, which happens to look nearly exact) could be a coincidence of two compensating errors — the normal assumption being wrong and the residual scale being large — rather than confirmation the assumption holds.

**Fix:** report residual skewness/kurtosis or a Q-Q correlation coefficient per model per dataset alongside the calibration table; costs one function in `calibration.py`.

### 5. DM's asymptotic normality at N≈68 (macro) is a hard cutoff, not a diagnostic
`MIN_OBS_FOR_DM = 30` is a reasonable, disclosed rule of thumb, but it's a single hardcoded threshold rather than something checked against macro's actual test-period length (~68 monthly observations, comfortably above 30, so DM is used throughout — the bootstrap fallback code path is written but never exercised on the real data). A referee versed in the DM literature may ask for the small-sample correction (Harvey, Leybourne & Newbold 1997) rather than a bare threshold, since 68 is "enough to pass 30" but still small by DM's original asymptotic derivation.

**Fix:** either apply the HLN small-sample correction when $N < 100$ or drop the "30" framing from the methodology text and just say DM is used throughout since all three test periods exceed it in practice — the current wording implies more nuance than the code actually applies.

## Verdict
The validation *scheme* (splits, no leakage, held-out test set touched once) is sound and better than most applied comparisons of this kind. The significance *testing* has one real omission (multiple comparisons) and one real precision gap (small-sample DM correction) that a statistics referee would flag on a first pass. The most consequential issue isn't a bug at all — it's an undisclosed structural choice (static single fit over a multi-year test window) that plausibly drives the paper's central, most surprising finding, and it deserves a sentence in the paper regardless of whether the underlying experiment is ever rerun.
