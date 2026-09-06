const HYPOTHESES = [
  {
    id: "H1",
    text: "More flexible ML models (RF, XGBoost) improve point-prediction accuracy over linear/statistical baselines, but the margin varies by domain.",
  },
  {
    id: "H2",
    text: "Classical statistical models remain competitive on series with strong autocorrelation and few regime changes (expected: macro).",
  },
  {
    id: "H3",
    text: "Predictive accuracy and interval calibration are not equivalent — a model can win on RMSE and lose on calibration.",
  },
  {
    id: "H4",
    text: "Under distribution shift, all models degrade, but ML models degrade more than linear ones because they fit more idiosyncratic structure in the training period.",
  },
  {
    id: "H5",
    text: "Model performance rankings are not stable across domains — the \"best\" model depends on the data-generating process, not just model sophistication.",
  },
];

export default function ResearchQuestionPage() {
  return (
    <div className="max-w-3xl space-y-8">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Research Question</h1>
        <p className="mt-3 text-[var(--ink-secondary)]">
          How do statistical and machine-learning models compare in predictive accuracy, uncertainty calibration,
          and robustness when forecasting time series across financial, macroeconomic, and energy domains?
        </p>
      </div>

      <div>
        <h2 className="text-lg font-medium">Hypotheses</h2>
        <p className="mt-1 text-sm text-[var(--ink-muted)]">
          Fixed before results were seen — not rewritten after the fact. Verdicts, with the number behind each,
          are on the <a href="/findings" className="underline">Findings</a> page.
        </p>
        <ol className="mt-4 space-y-4">
          {HYPOTHESES.map((h) => (
            <li key={h.id} className="card p-4">
              <span className="font-mono text-sm font-semibold text-[#2a78d6]">{h.id}</span>
              <span className="ml-2 text-sm">{h.text}</span>
            </li>
          ))}
        </ol>
      </div>
    </div>
  );
}
