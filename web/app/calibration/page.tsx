import CalibrationChart from "@/components/charts/CalibrationChart";
import DataTable, { Column } from "@/components/DataTable";
import { calibrationTable } from "@/lib/data";
import { DATASET_LABELS, DATASET_ORDER, MODEL_LABELS } from "@/lib/palette";

export default function CalibrationPage() {
  const rows = calibrationTable();

  const columns: Column<(typeof rows)[number]>[] = [
    { key: "dataset", header: "Dataset", render: (r) => DATASET_LABELS[r.dataset] ?? r.dataset },
    { key: "model", header: "Model", render: (r) => MODEL_LABELS[r.model] ?? r.model },
    { key: "nominal", header: "Nominal", align: "right", render: (r) => `${Math.round(r.nominal * 100)}%` },
    { key: "empirical", header: "Empirical", align: "right", render: (r) => `${(r.empirical * 100).toFixed(1)}%` },
    {
      key: "gap",
      header: "Gap",
      align: "right",
      render: (r) => (
        <span className={r.gap >= 0 ? "text-[#0ca30c]" : "text-[#d03b3b]"}>
          {r.gap >= 0 ? "+" : ""}
          {(r.gap * 100).toFixed(1)} pts
        </span>
      ),
    },
  ];

  return (
    <div className="space-y-8">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Calibration</h1>
        <p className="mt-2 max-w-2xl text-sm text-[var(--ink-secondary)]">
          Coverage of the 80% and 95% prediction intervals against actual outcomes, on the baseline test period. A
          point on the diagonal below is perfectly calibrated; above the line means the interval is wider than it
          needs to be (over-coverage), below means it&apos;s too narrow (under-coverage).
        </p>
      </div>

      <div className="grid gap-6 lg:grid-cols-3">
        {DATASET_ORDER.map((d) => (
          <div key={d} className="card p-4">
            <h2 className="mb-2 text-sm font-medium text-[var(--ink-secondary)]">{DATASET_LABELS[d]}</h2>
            <CalibrationChart data={rows.filter((r) => r.dataset === d)} />
          </div>
        ))}
      </div>

      <DataTable columns={columns} rows={rows} rowKey={(r) => `${r.dataset}-${r.model}-${r.nominal}`} />
    </div>
  );
}
