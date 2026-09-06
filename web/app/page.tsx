import Link from "next/link";
import { baselineRecords, loadRecords } from "@/lib/data";

export default function HomePage() {
  const nModels = new Set(baselineRecords().map((r) => r.model)).size;
  const nDatasets = new Set(baselineRecords().map((r) => r.dataset)).size;
  const nExperiments = new Set(loadRecords().map((r) => r.experiment)).size;
  const nRuns = loadRecords().length;

  return (
    <div className="space-y-12">
      <section>
        <h1 className="text-3xl font-semibold tracking-tight sm:text-4xl">ResearchBench</h1>
        <p className="mt-4 max-w-2xl text-lg text-[var(--ink-secondary)]">
          How do statistical and machine-learning models compare in accuracy, uncertainty calibration, and
          robustness when forecasting time series across finance, macroeconomics, and energy?
        </p>
        <p className="mt-3 max-w-2xl text-sm text-[var(--ink-muted)]">
          Built with Claude Code: I set the research question, chose the datasets and models, decided what to
          test for, and reviewed and interpreted every result myself. I also reviewed and directed the
          AI-assisted writing, both the code and the text on this site and in the paper.{" "}
          <Link href="/reproducibility" className="underline">
            More on how this was built
          </Link>
          .
        </p>
      </section>

      <section className="grid grid-cols-2 gap-4 sm:grid-cols-4">
        {[
          { label: "Datasets", value: nDatasets },
          { label: "Models", value: nModels },
          { label: "Experiment types", value: nExperiments },
          { label: "Result records", value: nRuns },
        ].map((stat) => (
          <div key={stat.label} className="card p-5">
            <div className="text-2xl font-semibold tabular-nums">{stat.value}</div>
            <div className="mt-1 text-xs uppercase tracking-wide text-[var(--ink-muted)]">{stat.label}</div>
          </div>
        ))}
      </section>

      <section className="grid gap-4 sm:grid-cols-3">
        {[
          { href: "/research-question", title: "Research Question", desc: "H1–H5, pre-registered before results." },
          { href: "/results", title: "Results", desc: "Accuracy across every model × dataset × metric." },
          { href: "/findings", title: "Findings", desc: "Hypothesis verdicts, each with the number behind it." },
        ].map((item) => (
          <Link key={item.href} href={item.href} className="card block p-5 transition-shadow hover:shadow-sm">
            <div className="font-medium">{item.title}</div>
            <div className="mt-1 text-sm text-[var(--ink-secondary)]">{item.desc}</div>
          </Link>
        ))}
      </section>
    </div>
  );
}
