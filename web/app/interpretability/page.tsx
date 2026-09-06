import Image from "next/image";
import { DATASET_LABELS, DATASET_ORDER } from "@/lib/palette";

const NOTES: Record<string, string> = {
  finance: "Realized-volatility and momentum features dominate — the model leans on recent market turbulence to forecast near-term turbulence, consistent with volatility clustering.",
  macro: "Lagged CPI terms and the Fed funds rate carry the most weight — inflation's own recent history and monetary policy stance are what XGBoost leans on.",
  energy: "Lagged demand and the 7-day rolling average dominate, with day-of-week and holiday flags contributing at the margin — demand is highly autocorrelated day to day.",
};

export default function InterpretabilityPage() {
  return (
    <div className="space-y-8">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Interpretability</h1>
        <p className="mt-2 max-w-2xl text-sm text-[var(--ink-secondary)]">
          SHAP summary plots for the XGBoost model on each dataset (top 10 features) — enough to show what the
          model actually relies on, kept intentionally small rather than a full interpretability chapter.
        </p>
      </div>

      <div className="grid gap-6 lg:grid-cols-3">
        {DATASET_ORDER.map((d) => (
          <div key={d} className="card p-4">
            <h2 className="mb-2 text-sm font-medium text-[var(--ink-secondary)]">{DATASET_LABELS[d]}</h2>
            <Image
              src={`/figures/${d}_shap_summary.png`}
              alt={`SHAP summary plot for XGBoost on ${DATASET_LABELS[d]}`}
              width={800}
              height={500}
              className="w-full rounded-md border border-[var(--grid)]"
            />
            <p className="mt-3 text-xs text-[var(--ink-secondary)]">{NOTES[d]}</p>
          </div>
        ))}
      </div>
    </div>
  );
}
