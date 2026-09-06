"use client";

import { Bar, BarChart, CartesianGrid, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { DATASET_COLORS, EXPERIMENT_LABELS, INK } from "@/lib/palette";

export interface DegradationDatum {
  experiment: string;
  meanDegradationPct: number;
}

export default function DegradationBarChart({ data, dataset }: { data: DegradationDatum[]; dataset: string }) {
  return (
    <ResponsiveContainer width="100%" height={260}>
      <BarChart data={data} margin={{ top: 8, right: 8, left: 8, bottom: 8 }}>
        <CartesianGrid stroke={INK.grid} vertical={false} />
        <XAxis
          dataKey="experiment"
          tickFormatter={(e: string) => EXPERIMENT_LABELS[e] ?? e}
          tick={{ fontSize: 10, fill: INK.secondary }}
          axisLine={{ stroke: INK.baseline }}
          tickLine={false}
          interval={0}
          angle={-25}
          textAnchor="end"
          height={55}
        />
        <YAxis
          tick={{ fontSize: 11, fill: INK.muted }}
          axisLine={{ stroke: INK.baseline }}
          tickLine={false}
          width={55}
          tickFormatter={(v: number) => `${v.toFixed(0)}%`}
          label={{ value: "Mean RMSE degradation", angle: -90, position: "insideLeft", fill: INK.secondary, fontSize: 11 }}
        />
        <ReferenceLine y={0} stroke={INK.baseline} />
        <Tooltip
          formatter={(value: number) => `${value.toFixed(1)}%`}
          labelFormatter={(e: string) => EXPERIMENT_LABELS[e] ?? e}
          contentStyle={{ fontSize: 12, borderColor: INK.grid }}
        />
        <Bar dataKey="meanDegradationPct" fill={DATASET_COLORS[dataset]} radius={[4, 4, 0, 0]} maxBarSize={40} />
      </BarChart>
    </ResponsiveContainer>
  );
}
