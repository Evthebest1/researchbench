import DataTable, { Column } from "@/components/DataTable";
import { significanceTable } from "@/lib/data";
import { DATASET_LABELS, DATASET_ORDER, MODEL_LABELS } from "@/lib/palette";

export default function SignificancePage() {
  const rows = significanceTable().sort(
    (a, b) => a.dataset.localeCompare(b.dataset) || Number(b.significant) - Number(a.significant)
  );

  const columns: Column<(typeof rows)[number]>[] = [
    { key: "dataset", header: "Dataset", render: (r) => DATASET_LABELS[r.dataset] ?? r.dataset },
    { key: "pair", header: "Comparison", render: (r) => `${MODEL_LABELS[r.modelA]} vs. ${MODEL_LABELS[r.modelB]}` },
    { key: "method", header: "Method", render: (r) => (r.method === "dm" ? "Diebold–Mariano" : "Bootstrap CI") },
    {
      key: "stat",
      header: "Statistic",
      align: "right",
      render: (r) => (r.method === "dm" ? `DM=${r.stat!.toFixed(2)}, p=${r.pValue!.toExponential(2)}` : `RMSE diff CI [${r.ciLo!.toPrecision(3)}, ${r.ciHi!.toPrecision(3)}]`),
    },
    {
      key: "significant",
      header: "Significant (p<0.05)",
      render: (r) => (
        <span className={r.significant ? "font-medium text-[#0ca30c]" : "text-[var(--ink-muted)]"}>
          {r.significant ? "Yes" : "No"}
        </span>
      ),
    },
  ];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Significance</h1>
        <p className="mt-2 max-w-2xl text-sm text-[var(--ink-secondary)]">
          Which pairwise RMSE differences on the baseline test period are statistically real, not just which point
          estimate happens to be lower. Diebold–Mariano where the test period is long enough; a bootstrapped CI on
          the RMSE difference otherwise (macro&apos;s low observation count).
        </p>
      </div>

      {DATASET_ORDER.map((d) => {
        const dRows = rows.filter((r) => r.dataset === d);
        const sig = dRows.filter((r) => r.significant).length;
        return (
          <div key={d}>
            <h2 className="mb-2 text-sm font-medium text-[var(--ink-secondary)]">
              {DATASET_LABELS[d]} — {sig} of {dRows.length} pairwise differences significant
            </h2>
            <DataTable columns={columns} rows={dRows} rowKey={(r) => `${r.dataset}-${r.modelA}-${r.modelB}`} />
          </div>
        );
      })}
    </div>
  );
}
