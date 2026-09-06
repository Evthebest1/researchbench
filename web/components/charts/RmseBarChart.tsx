"use client";

import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { INK, MODEL_COLORS, MODEL_LABELS } from "@/lib/palette";

export interface RmseBarDatum {
  model: string;
  rmse: number;
}

export default function RmseBarChart({ data, yLabel = "RMSE" }: { data: RmseBarDatum[]; yLabel?: string }) {
  const sorted = [...data].sort((a, b) => a.rmse - b.rmse);
  return (
    <ResponsiveContainer width="100%" height={260}>
      <BarChart data={sorted} margin={{ top: 8, right: 8, left: 8, bottom: 8 }}>
        <CartesianGrid stroke={INK.grid} vertical={false} />
        <XAxis
          dataKey="model"
          tickFormatter={(m: string) => MODEL_LABELS[m] ?? m}
          tick={{ fontSize: 11, fill: INK.secondary }}
          axisLine={{ stroke: INK.baseline }}
          tickLine={false}
          interval={0}
          angle={-30}
          textAnchor="end"
          height={60}
        />
        <YAxis
          tick={{ fontSize: 11, fill: INK.muted }}
          axisLine={{ stroke: INK.baseline }}
          tickLine={false}
          width={70}
          label={{ value: yLabel, angle: -90, position: "insideLeft", fill: INK.secondary, fontSize: 12 }}
        />
        <Tooltip
          formatter={(value: number) => value.toPrecision(4)}
          labelFormatter={(m: string) => MODEL_LABELS[m] ?? m}
          contentStyle={{ fontSize: 12, borderColor: INK.grid }}
        />
        <Bar dataKey="rmse" radius={[4, 4, 0, 0]} maxBarSize={40}>
          {sorted.map((d) => (
            <Cell key={d.model} fill={MODEL_COLORS[d.model] ?? INK.muted} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}
