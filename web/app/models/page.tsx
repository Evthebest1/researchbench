import { MODEL_COLORS, MODEL_ORDER } from "@/lib/palette";

const CARDS: Record<string, { title: string; what: string; why: string; advantages: string; limitations: string }> = {
  naive: {
    title: "Naive baseline",
    what: "Persistence forecast (tomorrow = today) for finance/energy; seasonal naive (same month last year) for macro.",
    why: "The floor every other model must clear. Never skipped — a model that can't beat this isn't adding value.",
    advantages: "Zero training cost, zero assumptions, immune to overfitting.",
    limitations: "Ignores every feature; cannot adapt to trend or regime change.",
  },
  ols: {
    title: "Linear regression (OLS)",
    what: "Ordinary least squares on the full feature set.",
    why: "The simplest model that actually uses the features — the baseline for \"is nonlinearity buying anything.\"",
    advantages: "Interpretable coefficients, fast, no tuning.",
    limitations: "No regularization — unstable with correlated features; assumes a linear relationship and normal residuals for its intervals.",
  },
  ridge: {
    title: "Ridge regression",
    what: "L2-regularized linear regression, alpha tuned by randomized search.",
    why: "Tests whether shrinkage alone (keeping all features, shrinking coefficients) improves over plain OLS.",
    advantages: "Handles correlated features better than OLS; still fast and interpretable.",
    limitations: "Same linearity assumption as OLS; doesn't perform feature selection.",
  },
  lasso: {
    title: "Lasso regression",
    what: "L1-regularized linear regression, alpha tuned by randomized search.",
    why: "Performs feature selection by construction — a useful contrast against Random Forest's feature importances.",
    advantages: "Sparse, interpretable coefficient set; can zero out irrelevant features entirely.",
    limitations: "Can be unstable when features are highly correlated (arbitrarily picks one).",
  },
  random_forest: {
    title: "Random Forest",
    what: "Bagged ensemble of regression trees; hyperparameters (depth, leaf size, feature sampling) tuned by randomized search.",
    why: "A flexible, low-tuning-effort nonlinear model — the first test of whether tree ensembles beat linear baselines.",
    advantages: "Captures nonlinearity and interactions automatically; robust to feature scaling.",
    limitations: "Extrapolates poorly outside the training range (a real risk under distribution shift); larger model, slower to fit than linear.",
  },
  xgboost: {
    title: "XGBoost",
    what: "Gradient-boosted trees; hyperparameters (depth, learning rate, subsampling) tuned by randomized search.",
    why: "The strongest tabular-data baseline in most published forecasting comparisons — the model H1 is really about.",
    advantages: "Often the most accurate tree-based option; native quantile-loss training gives it prediction intervals directly.",
    limitations: "More hyperparameters to tune within the fixed 25-iteration budget; same extrapolation risk as Random Forest.",
  },
  neural_net: {
    title: "Feed-forward neural network",
    what: "Small architecture (Dense(64) → ReLU → Dense(32) → ReLU → Output), quantile-loss heads for the calibration grid, trained with early stopping.",
    why: "A deliberate, secondary check on whether flexibility beyond tree ensembles helps at this data scale — not a project pillar (see the note below).",
    advantages: "Can, in principle, fit interaction structure trees miss; quantile heads give intervals natively.",
    limitations: "Needs more data than this project's datasets provide to show its advantage; kept intentionally small to stay CPU-fast.",
  },
};

export default function ModelsPage() {
  return (
    <div className="space-y-8">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Models</h1>
        <p className="mt-2 max-w-2xl text-sm text-[var(--ink-secondary)]">
          All six share the same interface — <code>fit</code>, <code>predict</code>, <code>predict_interval</code> —
          so every comparison downstream is apples-to-apples.
        </p>
      </div>

      <div className="grid gap-5 sm:grid-cols-2 lg:grid-cols-3">
        {MODEL_ORDER.map((key) => {
          const c = CARDS[key];
          return (
            <div key={key} className="card p-5">
              <div className="flex items-center gap-2">
                <span className="h-2.5 w-2.5 rounded-full" style={{ background: MODEL_COLORS[key] }} />
                <h2 className="font-medium">{c.title}</h2>
              </div>
              <dl className="mt-3 space-y-2.5 text-sm text-[var(--ink-secondary)]">
                <div><dt className="text-xs font-medium uppercase tracking-wide text-[var(--ink-muted)]">What</dt><dd>{c.what}</dd></div>
                <div><dt className="text-xs font-medium uppercase tracking-wide text-[var(--ink-muted)]">Why it&apos;s here</dt><dd>{c.why}</dd></div>
                <div><dt className="text-xs font-medium uppercase tracking-wide text-[var(--ink-muted)]">Advantages</dt><dd>{c.advantages}</dd></div>
                <div><dt className="text-xs font-medium uppercase tracking-wide text-[var(--ink-muted)]">Limitations</dt><dd>{c.limitations}</dd></div>
              </dl>
            </div>
          );
        })}
      </div>

      <p className="max-w-2xl text-xs text-[var(--ink-muted)]">
        The neural network is deliberately framed as a secondary check, not a co-equal sixth pillar: if it
        underperforms the tree ensembles, that is itself a stated, informative finding about the practical ceiling
        of model complexity on tabular data at this scale — not a result to downplay.
      </p>
    </div>
  );
}
