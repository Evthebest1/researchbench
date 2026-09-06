// Build-time data layer. Per SPEC.md §8, results pages read only
// `results/raw/*.json` (the standardized record schema, SPEC.md §6) -- no
// hand-typed numbers, ever. Dataset-card metadata additionally reads
// `configs/*.yaml` (feature lists, fixed by SPEC.md §2) and
// `results/tables/dataset_summary.csv` for N obs / period bounds -- real,
// derived values, but read from a tracked file rather than
// `data/processed/*.csv` directly, since that directory is gitignored
// (SPEC.md §9) and doesn't exist in a fresh clone or CI/Vercel build.
import fs from "fs";
import path from "path";
import yaml from "js-yaml";

const ROOT = path.join(process.cwd(), "..");
const RAW_DIR = path.join(ROOT, "results", "raw");
const CONFIG_DIR = path.join(ROOT, "configs");
const TABLES_DIR = path.join(ROOT, "results", "tables");

export interface DMResult {
  method: "dm";
  stat: number;
  p_value: number;
}
export interface BootstrapResult {
  method: "bootstrap";
  rmse_diff_ci: [number, number];
}

export interface ResultRecord {
  dataset: string;
  model: string;
  experiment: string;
  seed: number;
  git_commit: string;
  train_period: string;
  test_period: string;
  rmse: number;
  mae: number;
  mape: number | null;
  r2: number;
  coverage_80: number;
  coverage_95: number;
  dm_test_vs: Record<string, DMResult | BootstrapResult>;
  run_timestamp: string;
}

export const DEGRADATION_EXPERIMENTS = [
  "small_data",
  "feature_noise",
  "missing_data_10",
  "missing_data_25",
  "outliers",
  "distribution_shift",
];

let cache: ResultRecord[] | null = null;

export function loadRecords(): ResultRecord[] {
  if (cache) return cache;
  const files = fs.readdirSync(RAW_DIR).filter((f) => f.endsWith(".json"));
  cache = files.map(
    (f) => JSON.parse(fs.readFileSync(path.join(RAW_DIR, f), "utf-8")) as ResultRecord
  );
  return cache;
}

export function baselineRecords(): ResultRecord[] {
  return loadRecords().filter((r) => r.experiment === "baseline");
}

export function recordsFor(dataset: string, experiment: string): ResultRecord[] {
  return loadRecords().filter((r) => r.dataset === dataset && r.experiment === experiment);
}

export function gitCommit(): string {
  return loadRecords()[0]?.git_commit ?? "unknown";
}

export interface RobustnessRow {
  dataset: string;
  model: string;
  experiment: string;
  rmse: number;
  baselineRmse: number;
  relativeDegradationPct: number;
}

export function robustnessTable(): RobustnessRow[] {
  const baselineByKey = new Map<string, number>();
  for (const r of baselineRecords()) baselineByKey.set(`${r.dataset}:${r.model}`, r.rmse);

  return loadRecords()
    .filter((r) => DEGRADATION_EXPERIMENTS.includes(r.experiment))
    .map((r) => {
      const baselineRmse = baselineByKey.get(`${r.dataset}:${r.model}`) ?? NaN;
      return {
        dataset: r.dataset,
        model: r.model,
        experiment: r.experiment,
        rmse: r.rmse,
        baselineRmse,
        relativeDegradationPct: ((r.rmse - baselineRmse) / baselineRmse) * 100,
      };
    });
}

export interface SignificanceRow {
  dataset: string;
  modelA: string;
  modelB: string;
  method: "dm" | "bootstrap";
  stat?: number;
  pValue?: number;
  ciLo?: number;
  ciHi?: number;
  significant: boolean;
}

export function significanceTable(): SignificanceRow[] {
  const rows: SignificanceRow[] = [];
  const seen = new Set<string>();
  for (const rec of baselineRecords()) {
    for (const [modelB, result] of Object.entries(rec.dm_test_vs || {})) {
      const pairKey = [rec.model, modelB].sort().join("|");
      const key = `${rec.dataset}:${pairKey}`;
      if (seen.has(key)) continue;
      seen.add(key);
      if (result.method === "dm") {
        rows.push({
          dataset: rec.dataset,
          modelA: rec.model,
          modelB,
          method: "dm",
          stat: result.stat,
          pValue: result.p_value,
          significant: result.p_value < 0.05,
        });
      } else {
        const [lo, hi] = result.rmse_diff_ci;
        rows.push({
          dataset: rec.dataset,
          modelA: rec.model,
          modelB,
          method: "bootstrap",
          ciLo: lo,
          ciHi: hi,
          significant: !(lo <= 0 && 0 <= hi),
        });
      }
    }
  }
  return rows;
}

export interface CalibrationRow {
  dataset: string;
  model: string;
  nominal: number;
  empirical: number;
  gap: number;
}

export function calibrationTable(): CalibrationRow[] {
  const rows: CalibrationRow[] = [];
  for (const r of baselineRecords()) {
    rows.push({ dataset: r.dataset, model: r.model, nominal: 0.8, empirical: r.coverage_80, gap: r.coverage_80 - 0.8 });
    rows.push({ dataset: r.dataset, model: r.model, nominal: 0.95, empirical: r.coverage_95, gap: r.coverage_95 - 0.95 });
  }
  return rows;
}

export interface SeedCheckRow {
  dataset: string;
  model: string;
  seed: number;
  rmse: number;
  rank: number;
}

export function seedCheckTable(): { rows: SeedCheckRow[]; stableByDataset: Record<string, boolean> } {
  const sc = loadRecords().filter((r) => r.experiment === "seed_check");
  const groups = new Map<string, ResultRecord[]>();
  for (const r of sc) {
    const key = `${r.dataset}:${r.seed}`;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key)!.push(r);
  }
  const rows: SeedCheckRow[] = [];
  const bestModelByDatasetSeed = new Map<string, string>();
  for (const [key, recs] of groups) {
    const sorted = [...recs].sort((a, b) => a.rmse - b.rmse);
    sorted.forEach((r, i) => rows.push({ dataset: r.dataset, model: r.model, seed: r.seed, rmse: r.rmse, rank: i + 1 }));
    if (sorted.length > 0) bestModelByDatasetSeed.set(key, sorted[0].model);
  }
  const stableByDataset: Record<string, boolean> = {};
  for (const dataset of new Set(sc.map((r) => r.dataset))) {
    const bestModels = new Set(
      [...bestModelByDatasetSeed.entries()].filter(([k]) => k.startsWith(`${dataset}:`)).map(([, m]) => m)
    );
    stableByDataset[dataset] = bestModels.size === 1;
  }
  return { rows: rows.sort((a, b) => a.dataset.localeCompare(b.dataset) || a.seed - b.seed || a.rank - b.rank), stableByDataset };
}

export interface DatasetInfo {
  key: string;
  source: string;
  startDate: string;
  target: string;
  features: string[];
  nObs: number;
  periodStart: string;
  periodEnd: string;
}

function datasetSummaryRow(dataset: string): { nObs: number; periodStart: string; periodEnd: string } {
  const lines = fs.readFileSync(path.join(TABLES_DIR, "dataset_summary.csv"), "utf-8").trim().split("\n");
  const header = lines[0].split(",");
  const row = lines.slice(1).map((l) => l.split(",")).find((cols) => cols[header.indexOf("dataset")] === dataset);
  if (!row) throw new Error(`no dataset_summary.csv row for ${dataset}`);
  return {
    nObs: Number(row[header.indexOf("n_obs")]),
    periodStart: row[header.indexOf("period_start")],
    periodEnd: row[header.indexOf("period_end")],
  };
}

export function datasetInfo(dataset: string): DatasetInfo {
  const cfg = yaml.load(fs.readFileSync(path.join(CONFIG_DIR, `${dataset}.yaml`), "utf-8")) as Record<string, unknown>;
  const { nObs, periodStart, periodEnd } = datasetSummaryRow(dataset);
  const target = cfg.target as { name: string };
  return {
    key: dataset,
    source: String(cfg.source),
    startDate: String(cfg.start_date ?? periodStart),
    target: target.name,
    features: cfg.features as string[],
    nObs,
    periodStart,
    periodEnd,
  };
}
