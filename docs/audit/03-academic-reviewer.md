# Audit: as an academic reviewer (student research competition)

Scope: score the finished project as an entry in a student research competition (SPEC.md §12, persona 3). Structured as a reviewer form would be: criteria, a score, and the reasoning behind it — not just praise.

## Originality and framing — strong
Cross-domain comparison (finance/macro/energy) under one shared protocol is a genuinely useful framing that most single-domain forecasting-comparison projects don't attempt, and the five hypotheses are stated up front, before any result existed, with an explicit "do not rewrite after the fact" discipline that is visible in the commit history (the hypotheses text on the website's Research Question page matches the paper's Introduction verbatim, and the git log shows the paper phase came after the results were already generated). This is exactly the kind of pre-registration discipline a competition judge looks for and rarely gets from a student entry.

## Rigor — good, with real gaps a judge would find
Strengths: time-aware validation throughout, a documented and capped hyperparameter budget, a proper Diebold-Mariano significance layer (most student projects stop at "model A has lower RMSE than model B" and call it a day), a dedicated calibration section, a five-stressor robustness suite, and a seed-robustness check. This is a broader evaluation surface than the median student submission.

Gaps a careful judge would find within 20 minutes (cross-referenced against [01-statistician.md](01-statistician.md) and [02-ml-researcher.md](02-ml-researcher.md) for detail):
- No multiple-comparisons correction across 21 simultaneous DM tests per dataset.
- Ridge/Lasso trained on unscaled features while the neural net is properly scaled — an internal inconsistency in an otherwise carefully-matched comparison.
- Every model is fit once and asked to predict years forward with no retraining, which structurally favors the naive baseline and is never named as a limitation.
- Energy's "distribution shift" experiment isn't actually a distribution shift (stated in the code's own docstring), which weakens H4's three-dataset framing.

None of these invalidate the project — they are the kind of issues real journal referees raise in a first-round review, not disqualifying flaws — but a judge scoring "rigor" specifically would dock points for the scaling inconsistency and the undisclosed static-fit confound, since both are checkable from the code in under ten minutes and neither is mentioned in the paper's Limitations.

## Honesty about results — excellent, the project's clearest strength
This is where the project is strongest and most unusual for student work: the headline finding (naive/linear beats every ML model, in every domain) is not spun, buried, or explained away. H1 and H4 are reported as *rejected* against the pre-registered hypotheses, with the exact numbers that justify each verdict, both on the website's Findings page and in the paper's Discussion. The neural network's underperformance is framed, correctly and consistently across the paper and SPEC, as an informative finding about model-complexity ceilings rather than a failure to hide. A judge would specifically reward this — it is far more common (and far less useful) for a student project to only report the comparison that flatters the more sophisticated model.

## Presentation — strong, one shortfall
The website (13 pages, all reading live from `results/raw/*.json`, filterable results table, dedicated calibration/significance/robustness/interpretability pages) and the paper (IEEE style, tables and figures generated from the same tracked data, full reproducibility section with git commit and seeds) are both well above typical student-competition production quality, and the fact that every number in both is traceable back to a JSON record is a genuinely rare property to see enforced end to end.

Shortfall: the paper lands at 6 pages against the spec's 8-page target, and — more substantively — never reports the actual selected hyperparameters (only the search space), which is a real content gap for a paper whose whole methodology section is about a disclosed, capped hyperparameter search (see [02-ml-researcher.md](02-ml-researcher.md) finding 5). A judge reading the methodology and then looking for "so what did it pick" and not finding it would note the gap.

## Interpretability — adequate but thin, exactly as scoped
One SHAP summary plot per dataset with a short paragraph is enough to show interpretability awareness (which is all SPEC.md §6 asks for) but would not stand on its own as a research contribution — there's no comparison of SHAP importances across models (only XGBoost is explained), no interaction-effect analysis, and no discussion of whether the SHAP ranking is stable across seeds the way the accuracy ranking was checked. This is fine for the section's stated scope (SPEC.md is explicit that it should stay small), but a judge scoring "depth of analysis" specifically would note this is the shallowest section in an otherwise thorough project.

## Overall
A strong entry: real pre-registration discipline, broad and unusually honest evaluation, and end-to-end reproducibility that most student projects (and a fair number of published ones) don't achieve. It would not win purely on technical novelty — the models are all standard and the framing, while well-executed, isn't itself new — but it would score well on rigor-adjacent-to-honesty and presentation, and a sharp judge's written feedback would very likely center on exactly the two items in this project's own [statistician](01-statistician.md) and [ML researcher](02-ml-researcher.md) audits: the Ridge/Lasso scaling gap and the undisclosed static-fit confound behind the headline naive-wins-everywhere finding.
