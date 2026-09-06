import ResultsExplorer from "@/components/ResultsExplorer";
import { baselineRecords } from "@/lib/data";

export default function ResultsPage() {
  const rows = baselineRecords()
    .map((r) => ({ dataset: r.dataset, model: r.model, rmse: r.rmse, mae: r.mae, mape: r.mape, r2: r.r2 }))
    .sort((a, b) => a.dataset.localeCompare(b.dataset) || a.rmse - b.rmse);

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Results</h1>
        <p className="mt-2 max-w-2xl text-sm text-[var(--ink-secondary)]">
          Baseline walk-forward performance, every model × dataset. Read directly from{" "}
          <code>results/raw/*.json</code> at build time — nothing here is hand-typed.
        </p>
      </div>
      <ResultsExplorer rows={rows} />
    </div>
  );
}
