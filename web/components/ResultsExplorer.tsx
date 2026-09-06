"use client";

import { useMemo, useState } from "react";
import DataTable, { Column } from "@/components/DataTable";
import RmseBarChart from "@/components/charts/RmseBarChart";
import { DATASET_LABELS, DATASET_ORDER, MODEL_LABELS } from "@/lib/palette";

export interface AccuracyRow {
  dataset: string;
  model: string;
  rmse: number;
  mae: number;
  mape: number | null;
  r2: number;
}

export default function ResultsExplorer({ rows }: { rows: AccuracyRow[] }) {
  const [filter, setFilter] = useState<string>("all");

  const filtered = useMemo(
    () => (filter === "all" ? rows : rows.filter((r) => r.dataset === filter)),
    [rows, filter]
  );

  const columns: Column<AccuracyRow>[] = [
    { key: "dataset", header: "Dataset", render: (r) => DATASET_LABELS[r.dataset] ?? r.dataset },
    { key: "model", header: "Model", render: (r) => MODEL_LABELS[r.model] ?? r.model },
    { key: "rmse", header: "RMSE", align: "right", render: (r) => r.rmse.toPrecision(4) },
    { key: "mae", header: "MAE", align: "right", render: (r) => r.mae.toPrecision(4) },
    {
      key: "mape",
      header: "MAPE",
      align: "right",
      render: (r) =>
        r.mape == null ? (
          <span title="Not computed for finance: MAPE is unstable near zero, which realized volatility can approach (SPEC.md §6).">
            n/a
          </span>
        ) : (
          `${(r.mape * 100).toFixed(1)}%`
        ),
    },
    { key: "r2", header: "R²", align: "right", render: (r) => r.r2.toFixed(3) },
  ];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap gap-2">
        {["all", ...DATASET_ORDER].map((d) => (
          <button
            key={d}
            onClick={() => setFilter(d)}
            className={
              "rounded-full border px-3 py-1 text-xs transition-colors " +
              (filter === d
                ? "border-[#2a78d6] bg-[#2a78d6] text-white"
                : "border-[var(--grid)] text-[var(--ink-secondary)] hover:border-[var(--ink-muted)]")
            }
          >
            {d === "all" ? "All datasets" : DATASET_LABELS[d]}
          </button>
        ))}
      </div>

      <DataTable columns={columns} rows={filtered} rowKey={(r) => `${r.dataset}-${r.model}`} />

      <div className="grid gap-6 lg:grid-cols-3">
        {DATASET_ORDER.filter((d) => filter === "all" || filter === d).map((d) => (
          <div key={d} className="card p-4">
            <h3 className="mb-2 text-sm font-medium text-[var(--ink-secondary)]">{DATASET_LABELS[d]}</h3>
            <RmseBarChart data={rows.filter((r) => r.dataset === d).map((r) => ({ model: r.model, rmse: r.rmse }))} />
          </div>
        ))}
      </div>
    </div>
  );
}
