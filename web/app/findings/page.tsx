import { baselineRecords, calibrationTable, robustnessTable } from "@/lib/data";
import { DATASET_LABELS, DATASET_ORDER, MODEL_LABELS } from "@/lib/palette";

const VERDICT_STYLE: Record<string, string> = {
  Supported: "bg-[#0ca30c]/10 text-[#0ca30c]",
  "Partially supported": "bg-[#fab219]/15 text-[#a5730f]",
  Rejected: "bg-[#d03b3b]/10 text-[#d03b3b]",
};

function VerdictBadge({ verdict }: { verdict: string }) {
  return <span className={`rounded-full px-2.5 py-0.5 text-xs font-medium ${VERDICT_STYLE[verdict]}`}>{verdict}</span>;
}

export default function FindingsPage() {
  const base = baselineRecords();
  const rob = robustnessTable();
  const cal = calibrationTable();

  const byDataset = (d: string) => base.filter((r) => r.dataset === d).sort((a, b) => a.rmse - b.rmse);

  const treeModels = ["random_forest", "xgboost"];
  const flexBeatsBaseline = DATASET_ORDER.map((d) => {
    const ranked = byDataset(d);
    const best = ranked[0];
    const bestTree = ranked.find((r) => treeModels.includes(r.model))!;
    return { dataset: d, best, bestTree };
  });

  const macroRanked = byDataset("macro");
  const macroLinearBest = macroRanked.find((r) => ["ols", "ridge", "lasso"].includes(r.model))!;
  const macroTreeBest = macroRanked.find((r) => treeModels.includes(r.model))!;

  const financeOls = base.find((r) => r.dataset === "finance" && r.model === "ols")!;
  const financeNaive = base.find((r) => r.dataset === "finance" && r.model === "naive")!;
  const financeOlsCal = cal.find((r) => r.dataset === "finance" && r.model === "ols" && r.nominal === 0.8)!;
  const financeNaiveCal = cal.find((r) => r.dataset === "finance" && r.model === "naive" && r.nominal === 0.8)!;
  const financeRmseRank = byDataset("finance").findIndex((r) => r.model === "ols") + 1;

  const shiftRows = rob.filter((r) => r.experiment === "distribution_shift");
  const meanShift = (dataset: string, models: string[]) => {
    const vals = shiftRows.filter((r) => r.dataset === dataset && models.includes(r.model)).map((r) => r.relativeDegradationPct);
    return vals.reduce((a, b) => a + b, 0) / vals.length;
  };
  const linearModels = ["ols", "ridge", "lasso"];
  const shiftByDataset = DATASET_ORDER.map((d) => ({
    dataset: d,
    linearMean: meanShift(d, linearModels),
    treeMean: meanShift(d, treeModels),
  }));

  const bestPerDataset = DATASET_ORDER.map((d) => ({ dataset: d, best: byDataset(d)[0] }));
  const olsFinanceRank = financeRmseRank;
  const olsEnergyRank = byDataset("energy").findIndex((r) => r.model === "ols") + 1;

  return (
    <div className="max-w-3xl space-y-10">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Findings</h1>
        <p className="mt-2 text-sm text-[var(--ink-secondary)]">
          Verdicts on the five hypotheses fixed in advance (see <a href="/research-question" className="underline">Research Question</a>), each with the specific number that justifies it.
        </p>
      </div>

      <section className="card p-5">
        <div className="flex items-center gap-3">
          <span className="font-mono text-sm font-semibold text-[#2a78d6]">H1</span>
          <VerdictBadge verdict="Rejected" />
        </div>
        <p className="mt-2 text-sm text-[var(--ink-secondary)]">
          ML models (RF, XGBoost) do <em>not</em> improve accuracy over the naive/linear baselines here — in every
          domain, the best model by RMSE is naive or a plain linear model, and the tree ensembles land behind it.
        </p>
        <ul className="mt-3 space-y-1 text-sm">
          {flexBeatsBaseline.map(({ dataset, best, bestTree }) => (
            <li key={dataset}>
              <strong>{DATASET_LABELS[dataset]}:</strong> best is {MODEL_LABELS[best.model]} (RMSE {best.rmse.toPrecision(3)}); best tree
              model {MODEL_LABELS[bestTree.model]} trails at {bestTree.rmse.toPrecision(3)} (
              {(((bestTree.rmse - best.rmse) / best.rmse) * 100).toFixed(0)}% higher).
            </li>
          ))}
        </ul>
      </section>

      <section className="card p-5">
        <div className="flex items-center gap-3">
          <span className="font-mono text-sm font-semibold text-[#2a78d6]">H2</span>
          <VerdictBadge verdict="Supported" />
        </div>
        <p className="mt-2 text-sm text-[var(--ink-secondary)]">
          On macro — the domain expected to favor classical models — {MODEL_LABELS[macroLinearBest.model]} is the
          single best model of all seven (RMSE {macroLinearBest.rmse.toPrecision(3)}), beating the best tree model{" "}
          {MODEL_LABELS[macroTreeBest.model]} (RMSE {macroTreeBest.rmse.toPrecision(3)}) by{" "}
          {(((macroTreeBest.rmse - macroLinearBest.rmse) / macroLinearBest.rmse) * 100).toFixed(0)}%.
        </p>
      </section>

      <section className="card p-5">
        <div className="flex items-center gap-3">
          <span className="font-mono text-sm font-semibold text-[#2a78d6]">H3</span>
          <VerdictBadge verdict="Supported" />
        </div>
        <p className="mt-2 text-sm text-[var(--ink-secondary)]">
          On finance, OLS is the <em>worst</em> model by RMSE ({olsFinanceRank}th of 7, RMSE{" "}
          {financeOls.rmse.toPrecision(3)}) yet its 80% interval is nearly perfectly calibrated (empirical{" "}
          {(financeOlsCal.empirical * 100).toFixed(1)}% vs. nominal 80%). Naive wins on RMSE (
          {financeNaive.rmse.toPrecision(3)}) but over-covers badly (empirical {(financeNaiveCal.empirical * 100).toFixed(1)}%
          against an 80% target) — accuracy and calibration rank these two models in opposite order. Full grid on{" "}
          <a href="/calibration" className="underline">Calibration</a>.
        </p>
      </section>

      <section className="card p-5">
        <div className="flex items-center gap-3">
          <span className="font-mono text-sm font-semibold text-[#2a78d6]">H4</span>
          <VerdictBadge verdict="Rejected" />
        </div>
        <p className="mt-2 text-sm text-[var(--ink-secondary)]">
          Tree ensembles do not consistently degrade more than linear models under distribution shift. On finance,
          linear models degrade <em>more</em> (ridge/OLS/lasso mean {shiftByDataset[0].linearMean.toFixed(0)}%) than
          the tree ensembles (RF/XGBoost mean {shiftByDataset[0].treeMean.toFixed(0)}%). On energy, every model
          except naive actually <em>improves</em> under the shift split (tree mean{" "}
          {shiftByDataset[2].treeMean.toFixed(1)}%, linear mean {shiftByDataset[2].linearMean.toFixed(1)}% — both
          negative). Only macro shows the expected direction, and only weakly (tree mean{" "}
          {shiftByDataset[1].treeMean.toFixed(1)}% vs. linear {shiftByDataset[1].linearMean.toFixed(1)}%). Full
          breakdown on <a href="/robustness" className="underline">Robustness</a>.
        </p>
      </section>

      <section className="card p-5">
        <div className="flex items-center gap-3">
          <span className="font-mono text-sm font-semibold text-[#2a78d6]">H5</span>
          <VerdictBadge verdict="Supported" />
        </div>
        <p className="mt-2 text-sm text-[var(--ink-secondary)]">
          OLS ranks 1st of 7 on macro (RMSE {macroLinearBest.rmse.toPrecision(3)}) but {olsFinanceRank}th of 7 on
          finance and {olsEnergyRank}th of 7 on energy — the same model swings from best to worst depending on the
          domain. The best model per dataset is not the same model anywhere:
        </p>
        <ul className="mt-3 space-y-1 text-sm">
          {bestPerDataset.map(({ dataset, best }) => (
            <li key={dataset}>
              <strong>{DATASET_LABELS[dataset]}:</strong> {MODEL_LABELS[best.model]}
            </li>
          ))}
        </ul>
      </section>
    </div>
  );
}
