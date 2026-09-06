"use client";

import { Bar, BarChart, CartesianGrid, Legend, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { DATASET_LABELS, MODEL_COLORS, MODEL_LABELS, MODEL_ORDER, INK } from "@/lib/palette";

export interface ShiftDatum {
  dataset: string;
  [model: string]: number | string;
}

export default function DistributionShiftChart({ data, models }: { data: ShiftDatum[]; models: string[] }) {
  const ordered = MODEL_ORDER.filter((m) => models.includes(m));
  return (
    <ResponsiveContainer width="100%" height={380}>
      <BarChart data={data} margin={{ top: 8, right: 8, left: 8, bottom: 8 }}>
        <CartesianGrid stroke={INK.grid} vertical={false} />
        <XAxis
          dataKey="dataset"
          tickFormatter={(d: string) => DATASET_LABELS[d] ?? d}
          tick={{ fontSize: 12, fill: INK.secondary }}
          axisLine={{ stroke: INK.baseline }}
          tickLine={false}
        />
        <YAxis
          tick={{ fontSize: 11, fill: INK.muted }}
          axisLine={{ stroke: INK.baseline }}
          tickLine={false}
          width={60}
          tickFormatter={(v: number) => `${v.toFixed(0)}%`}
          label={{ value: "RMSE degradation vs. baseline", angle: -90, position: "insideLeft", fill: INK.secondary, fontSize: 11 }}
        />
        <ReferenceLine y={0} stroke={INK.baseline} />
        <Tooltip
          formatter={(value: number, name: string) => [`${value.toFixed(1)}%`, MODEL_LABELS[name] ?? name]}
          labelFormatter={(d: string) => DATASET_LABELS[d] ?? d}
          contentStyle={{ fontSize: 12, borderColor: INK.grid }}
        />
        <Legend formatter={(m: string) => MODEL_LABELS[m] ?? m} wrapperStyle={{ fontSize: 11 }} />
        {ordered.map((model) => (
          <Bar key={model} dataKey={model} name={model} fill={MODEL_COLORS[model]} maxBarSize={28} radius={[3, 3, 0, 0]} />
        ))}
      </BarChart>
    </ResponsiveContainer>
  );
}
