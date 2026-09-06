import { datasetInfo } from "@/lib/data";
import { DATASET_ORDER, DATASET_LABELS } from "@/lib/palette";

const TARGET_DESCRIPTIONS: Record<string, string> = {
  finance: "Next-day forward-looking 5-day realized volatility of the S&P 500 (never raw price level, which is non-stationary and would flatter the naive baseline).",
  macro: "Next-month YoY CPI inflation rate.",
  energy: "Next-day total electricity demand (MWh).",
};

const PREPROCESSING_NOTES: Record<string, string> = {
  finance: "Log returns and realized-volatility windows computed from ^GSPC and ^VIX; features are all backward-looking, target is forward-looking.",
  macro: "Monthly series aligned on FRED release dates; month encoded cyclically (sin/cos) rather than one-hot, to avoid an artificial Dec→Jan discontinuity.",
  energy: "Hourly PJM demand aggregated to daily totals; day-of-week one-hot, month cyclical, US holidays flagged. No weather join — no clean public series for the matching region/period, stated here as a deliberate scope cut rather than a forced weak join.",
};

const SOURCE_LABELS: Record<string, string> = {
  finance: "Yahoo Finance (yfinance): ^GSPC, ^VIX",
  macro: "FRED (fredapi): CPIAUCSL, UNRATE, FEDFUNDS, M2SL, INDPRO, DCOILWTICO",
  energy: "PJM Hourly Energy Consumption (Kaggle mirror)",
};

export default function DatasetsPage() {
  const datasets = DATASET_ORDER.map((d) => datasetInfo(d));

  return (
    <div className="space-y-8">
      <h1 className="text-2xl font-semibold tracking-tight">Datasets</h1>

      <div className="grid gap-6 lg:grid-cols-3">
        {datasets.map((d) => (
          <div key={d.key} className="card p-5">
            <h2 className="text-lg font-medium">{DATASET_LABELS[d.key]}</h2>
            <dl className="mt-4 space-y-3 text-sm">
              <div>
                <dt className="text-xs uppercase tracking-wide text-[var(--ink-muted)]">Source</dt>
                <dd className="mt-0.5 text-[var(--ink-secondary)]">{SOURCE_LABELS[d.key]}</dd>
              </div>
              <div>
                <dt className="text-xs uppercase tracking-wide text-[var(--ink-muted)]">Period</dt>
                <dd className="mt-0.5 tabular-nums text-[var(--ink-secondary)]">{d.periodStart} → {d.periodEnd}</dd>
              </div>
              <div>
                <dt className="text-xs uppercase tracking-wide text-[var(--ink-muted)]">N observations</dt>
                <dd className="mt-0.5 tabular-nums text-[var(--ink-secondary)]">{d.nObs.toLocaleString()}</dd>
              </div>
              <div>
                <dt className="text-xs uppercase tracking-wide text-[var(--ink-muted)]">Target</dt>
                <dd className="mt-0.5 text-[var(--ink-secondary)]">{TARGET_DESCRIPTIONS[d.key]}</dd>
              </div>
              <div>
                <dt className="text-xs uppercase tracking-wide text-[var(--ink-muted)]">Features ({d.features.length})</dt>
                <dd className="mt-1 flex flex-wrap gap-1">
                  {d.features.map((f) => (
                    <span key={f} className="rounded bg-[var(--page)] px-1.5 py-0.5 font-mono text-[11px] text-[var(--ink-secondary)]">
                      {f}
                    </span>
                  ))}
                </dd>
              </div>
              <div>
                <dt className="text-xs uppercase tracking-wide text-[var(--ink-muted)]">Preprocessing</dt>
                <dd className="mt-0.5 text-[var(--ink-secondary)]">{PREPROCESSING_NOTES[d.key]}</dd>
              </div>
            </dl>
          </div>
        ))}
      </div>

      <p className="text-xs text-[var(--ink-muted)]">
        Macro has far fewer observations than finance/energy (monthly vs. daily) — this asymmetry is named
        explicitly in the paper&apos;s Limitations section, not hidden.
      </p>
    </div>
  );
}
