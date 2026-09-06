import { gitCommit, loadRecords } from "@/lib/data";

export default function ReproducibilityPage() {
  const commit = gitCommit();
  const seeds = [...new Set(loadRecords().map((r) => r.seed))].sort((a, b) => a - b);
  const timestamps = loadRecords().map((r) => r.run_timestamp).sort();
  const runRange = [timestamps[0], timestamps[timestamps.length - 1]];

  return (
    <div className="max-w-2xl space-y-8">
      <h1 className="text-2xl font-semibold tracking-tight">Reproducibility</h1>

      <section className="card p-5 text-sm">
        <h2 className="mb-2 text-xs uppercase tracking-wide text-[var(--ink-muted)]">How this was built</h2>
        <p className="text-[var(--ink-secondary)]">
          The data pipeline, models, and evaluation code, and the writing on this site and in the paper, were
          produced using Claude Code, an AI coding and writing assistant, under my direction: I set the research
          question and hypotheses, chose the datasets and models, decided what to test for (calibration,
          significance, and robustness, not just accuracy), and reviewed, audited, and interpreted every result
          myself. I take full responsibility for the methodology, the numbers, and the conclusions throughout this
          site and the paper, and for reviewing and directing their AI-assisted writing.
        </p>
      </section>

      <section className="card p-5 text-sm">
        <dl className="space-y-3">
          <div>
            <dt className="text-xs uppercase tracking-wide text-[var(--ink-muted)]">Git commit of the reported run</dt>
            <dd className="mt-0.5 font-mono">{commit}</dd>
          </div>
          <div>
            <dt className="text-xs uppercase tracking-wide text-[var(--ink-muted)]">Seeds</dt>
            <dd className="mt-0.5">Primary run: seed 42. Robustness check: {seeds.join(", ")}.</dd>
          </div>
          <div>
            <dt className="text-xs uppercase tracking-wide text-[var(--ink-muted)]">Run window</dt>
            <dd className="mt-0.5">{runRange[0]} → {runRange[1]}</dd>
          </div>
        </dl>
      </section>

      <section>
        <h2 className="text-lg font-medium">Clone and run</h2>
        <pre className="card mt-3 overflow-x-auto p-4 text-xs">
{`git clone <repo-url>
cd researchbench
python -m venv .venv && .venv/Scripts/activate  # or source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill in FRED_API_KEY (and EIA_API_KEY if using the live energy alternative)

python -m src.data.pipeline          # download + clean + feature-engineer all 3 datasets
python -m src.experiments.run_all --seed-check   # full robustness suite, all datasets/models
python -m src.evaluation.report      # tables + figures from results/raw/*.json

cd web && npm install && npm run dev # website, reading the same results/raw/*.json`}
        </pre>
      </section>

      <section>
        <h2 className="text-lg font-medium">Dataset version notes</h2>
        <p className="mt-2 text-sm text-[var(--ink-secondary)]">
          Finance and macro pull live from Yahoo Finance and FRED, so re-running the pipeline on a later date will
          extend the series and can shift walk-forward fold boundaries slightly. Energy uses a static Kaggle mirror
          of PJM hourly consumption, so it is fixed regardless of when the pipeline runs.
        </p>
      </section>
    </div>
  );
}
