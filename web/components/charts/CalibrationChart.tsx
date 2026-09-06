"use client";

import { CartesianGrid, Legend, Line, ReferenceLine, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis } from "recharts";
import { INK, MODEL_COLORS, MODEL_LABELS, MODEL_ORDER } from "@/lib/palette";

export interface CalPoint {
  model: string;
  nominal: number;
  empirical: number;
}

export default function CalibrationChart({ data }: { data: CalPoint[] }) {
  const models = MODEL_ORDER.filter((m) => data.some((d) => d.model === m));
  return (
    <ResponsiveContainer width="100%" height={300}>
      <ScatterChart margin={{ top: 8, right: 16, left: 8, bottom: 8 }}>
        <CartesianGrid stroke={INK.grid} />
        <XAxis
          type="number"
          dataKey="nominal"
          domain={[0.45, 1]}
          tickFormatter={(v: number) => `${Math.round(v * 100)}%`}
          tick={{ fontSize: 11, fill: INK.muted }}
          axisLine={{ stroke: INK.baseline }}
          tickLine={false}
          label={{ value: "Nominal coverage", position: "insideBottom", offset: -4, fill: INK.secondary, fontSize: 12 }}
        />
        <YAxis
          type="number"
          dataKey="empirical"
          domain={[0.3, 1]}
          tickFormatter={(v: number) => `${Math.round(v * 100)}%`}
          tick={{ fontSize: 11, fill: INK.muted }}
          axisLine={{ stroke: INK.baseline }}
          tickLine={false}
          width={50}
          label={{ value: "Empirical coverage", angle: -90, position: "insideLeft", fill: INK.secondary, fontSize: 12 }}
        />
        <ReferenceLine segment={[{ x: 0.45, y: 0.45 }, { x: 1, y: 1 }]} stroke={INK.baseline} strokeDasharray="4 4" />
        <Tooltip
          formatter={(value: number) => `${(value * 100).toFixed(1)}%`}
          labelFormatter={() => ""}
          contentStyle={{ fontSize: 12, borderColor: INK.grid }}
        />
        <Legend
          formatter={(m: string) => MODEL_LABELS[m] ?? m}
          wrapperStyle={{ fontSize: 11 }}
        />
        {models.map((model) => (
          <Scatter
            key={model}
            name={model}
            data={data.filter((d) => d.model === model).sort((a, b) => a.nominal - b.nominal)}
            fill={MODEL_COLORS[model]}
            line={{ stroke: MODEL_COLORS[model], strokeWidth: 2 }}
            shape="circle"
          />
        ))}
      </ScatterChart>
    </ResponsiveContainer>
  );
}
