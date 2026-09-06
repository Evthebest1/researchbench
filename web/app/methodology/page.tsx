export default function MethodologyPage() {
  return (
    <div className="max-w-3xl space-y-10">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Methodology</h1>
      </div>

      <section>
        <h2 className="text-lg font-medium">Pipeline</h2>
        <ol className="mt-3 grid gap-2 text-sm text-[var(--ink-secondary)]">
          {[
            "Download raw series (yfinance / FRED / PJM) → data/raw/",
            "Clean, align, and engineer features → data/processed/",
            "Split time-aware (walk-forward folds + a final untouched test set)",
            "Fit each of 6 models per dataset, with a capped randomized hyperparameter search",
            "Evaluate on point accuracy, calibration, and pairwise significance",
            "Run the robustness suite (small-data, noise, missing data, outliers, distribution shift)",
            "Emit one standardized JSON record per run to results/raw/",
          ].map((step, i) => (
            <li key={step} className="card flex items-baseline gap-3 p-3">
              <span className="font-mono text-xs text-[var(--ink-muted)]">{i + 1}</span>
              <span>{step}</span>
            </li>
          ))}
        </ol>
      </section>

      <section>
        <h2 className="text-lg font-medium">Why time-aware splitting</h2>
        <p className="mt-2 text-sm text-[var(--ink-secondary)]">
          Random k-fold cross-validation is never used here. Shuffling time series lets a model train on data from
          after the point it is being asked to predict — information the model would never have in a real
          deployment. Every split below preserves chronology.
        </p>
      </section>

      <section>
        <h2 className="text-lg font-medium">Walk-forward validation</h2>
        <p className="mt-2 text-sm text-[var(--ink-secondary)]">
          Built on expanding windows, with calendar-meaningful boundaries rather than arbitrary equal-sized chunks:
        </p>
        <ul className="mt-3 list-disc space-y-2 pl-5 text-sm text-[var(--ink-secondary)]">
          <li>The most recent 15–20% of each series is reserved as a final test set, touched exactly once.</li>
          <li>Of the remainder, the first 50% is the minimum initial training window.</li>
          <li>
            The window then walks forward in annual increments for finance and energy (daily data), and multi-year
            increments for macro (monthly, far shorter series) — training on everything up to time <em>t</em>,
            validating on the next increment, and extending.
          </li>
        </ul>
      </section>

      <section>
        <h2 className="text-lg font-medium">Distribution-shift split (separate from walk-forward)</h2>
        <ul className="mt-3 list-disc space-y-2 pl-5 text-sm text-[var(--ink-secondary)]">
          <li>Finance: train ending before 2020, test on 2020–2021 (COVID shock).</li>
          <li>Macro: train ending before 2021, test on 2021–2023 (the post-pandemic inflation surge).</li>
          <li>Energy: train on the earlier ~70% of the series, test on the most recent unused ~15–20%.</li>
        </ul>
      </section>

      <section>
        <h2 className="text-lg font-medium">Hyperparameter search</h2>
        <p className="mt-2 text-sm text-[var(--ink-secondary)]">
          Randomized search, capped at 25 iterations per model per dataset, scored only on the walk-forward
          validation folds — never on the final test set. Global seed 42 for the primary run; a seed-robustness
          check re-runs the baseline experiment at seeds 42/123/2024 (see{" "}
          <a href="/findings" className="underline">Findings</a>).
        </p>
      </section>

      <section>
        <h2 className="text-lg font-medium">Significance testing</h2>
        <p className="mt-2 text-sm text-[var(--ink-secondary)]">
          Diebold–Mariano tests compare every pair of models&apos; forecast errors on the held-out test period, per
          dataset. Where the sample is too short for DM&apos;s asymptotic approximation to be trustworthy (macro&apos;s
          monthly frequency), a bootstrapped confidence interval on the RMSE difference is used instead.
        </p>
      </section>
    </div>
  );
}
