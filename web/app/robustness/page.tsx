import DataTable, { Column } from "@/components/DataTable";
import DegradationBarChart from "@/components/charts/DegradationBarChart";
import DistributionShiftChart, { ShiftDatum } from "@/components/charts/DistributionShiftChart";
import { robustnessTable } from "@/lib/data";
import { DATASET_LABELS, DATASET_ORDER, EXPERIMENT_LABELS, MODEL_LABELS, MODEL_ORDER } from "@/lib/palette";

const NON_SHIFT_EXPERIMENTS = ["small_data", "feature_noise", "missing_data_10", "missing_data_25", "outliers"];

export default function RobustnessPage() {
  const rows = robustnessTable();
  const models = MODEL_ORDER.filter((m) => rows.some((r) => r.model === m));

  const shiftData: ShiftDatum[] = DATASET_ORDER.map((dataset) => {
    const entry: ShiftDatum = { dataset };
    for (const model of models) {
      const row = rows.find((r) => r.dataset === dataset && r.model === model && r.experiment === "distribution_shift");
      entry[model] = row ? row.relativeDegradationPct : 0;
    }
    return entry;
  });

  const columns: Column<(typeof rows)[number]>[] = [
    { key: "dataset", header: "Dataset", render: (r) => DATASET_LABELS[r.dataset] ?? r.dataset },
    { key: "model", header: "Model", render: (r) => MODEL_LABELS[r.model] ?? r.model },
    { key: "experiment", header: "Experiment", render: (r) => EXPERIMENT_LABELS[r.experiment] ?? r.experiment },
    { key: "rmse", header: "RMSE", align: "right", render: (r) => r.rmse.toPrecision(4) },
    {
      key: "delta",
      header: "Δ vs. baseline",
      align: "right",
      render: (r) => (
        <span className={r.relativeDegradationPct <= 0 ? "text-[#0ca30c]" : "text-[#d03b3b]"}>
          {r.relativeDegradationPct >= 0 ? "+" : ""}
          {r.relativeDegradationPct.toFixed(1)}%
        </span>
      ),
    },
  ];

  return (
    <div className="space-y-10">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Robustness</h1>
        <p className="mt-2 max-w-2xl text-sm text-[var(--ink-secondary)]">
          Relative RMSE degradation vs. each model&apos;s own baseline — comparable across datasets with very
          different natural scales.
        </p>
      </div>

      <section>
        <h2 className="text-lg font-medium">Distribution shift (H4)</h2>
        <p className="mt-1 max-w-2xl text-sm text-[var(--ink-secondary)]">
          The dedicated shift split per dataset (COVID for finance, the post-pandemic inflation surge for macro, the
          clearest regime break for energy) — see <a href="/methodology" className="underline">Methodology</a>.
        </p>
        <div className="card mt-4 p-4">
          <DistributionShiftChart data={shiftData} models={models} />
        </div>
      </section>

      <section>
        <h2 className="text-lg font-medium">Other robustness experiments</h2>
        <p className="mt-1 max-w-2xl text-sm text-[var(--ink-secondary)]">
          Mean degradation across all six models, per dataset and experiment type.
        </p>
        <div className="mt-4 grid gap-6 lg:grid-cols-3">
          {DATASET_ORDER.map((d) => {
            const means = NON_SHIFT_EXPERIMENTS.map((experiment) => {
              const vals = rows.filter((r) => r.dataset === d && r.experiment === experiment).map((r) => r.relativeDegradationPct);
              const mean = vals.reduce((a, b) => a + b, 0) / (vals.length || 1);
              return { experiment, meanDegradationPct: mean };
            });
            return (
              <div key={d} className="card p-4">
                <h3 className="mb-2 text-sm font-medium text-[var(--ink-secondary)]">{DATASET_LABELS[d]}</h3>
                <DegradationBarChart data={means} dataset={d} />
              </div>
            );
          })}
        </div>
      </section>

      <DataTable
        columns={columns}
        rows={[...rows].sort((a, b) => a.dataset.localeCompare(b.dataset) || a.experiment.localeCompare(b.experiment) || a.model.localeCompare(b.model))}
        rowKey={(r) => `${r.dataset}-${r.model}-${r.experiment}`}
      />
    </div>
  );
}
