# Audit pass (SPEC.md §12 / Phase 10)

Four written critiques of the finished project, one per persona, each done by actually reading the relevant code rather than restating the paper. Read in this order if you're only reading one or two:

1. [As a statistician](01-statistician.md) — validation scheme and significance testing.
2. [As an ML researcher](02-ml-researcher.md) — model choice, tuning, comparison fairness.
3. [As an academic reviewer](03-academic-reviewer.md) — scored for a student research competition.
4. [As a professor](04-professor.md) — research-internship readiness.

The two technical passes (1, 2) surface the same underlying issues from different angles and are the ones worth acting on first:

- Ridge/Lasso are tuned on unscaled features while the neural net is properly scaled.
- Every model is fit once and predicts years forward with no retraining, which structurally favors the naive baseline and isn't named in the paper's Limitations.
- No multiple-comparisons correction across 21 simultaneous Diebold-Mariano tests per dataset.
- Energy's "distribution shift" experiment isn't a real distribution shift (stated in the code's own docstring), which weakens H4's cross-dataset framing.
- Selected hyperparameters (`best_params_`) are computed but never reported anywhere.

None of these invalidate the project's central findings, and per SPEC.md §12: treat this as a useful self-check, not a substitute for a real second opinion — 20 minutes with an actual researcher, teacher, or PhD student before finalizing outweighs all four of these combined.
