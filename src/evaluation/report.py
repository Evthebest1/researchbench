"""Results generation (SPEC.md Phase 7, §6): turns `results/raw/*.json` --
and only that, no retraining, no new experiments -- into the tables and
figures the paper (Phase 9) and website (Phase 8) will cite.

Usage:
    python -m src.evaluation.report
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import ROOT
from src.evaluation.robustness import relative_degradation

RAW_DIR = ROOT / "results" / "raw"
TABLES_DIR = ROOT / "results" / "tables"
FIGURES_DIR = ROOT / "results" / "figures"

DATASETS = ["finance", "macro", "energy"]
DEGRADATION_EXPERIMENTS = [
    "small_data",
    "feature_noise",
    "missing_data_10",
    "missing_data_25",
    "outliers",
    "distribution_shift",
]


def load_records() -> pd.DataFrame:
    rows = [json.loads(p.read_text()) for p in RAW_DIR.glob("*.json")]
    if not rows:
        raise FileNotFoundError(f"no result records in {RAW_DIR} -- run src.experiments.run_all first")
    return pd.DataFrame(rows)


def accuracy_table(df: pd.DataFrame) -> pd.DataFrame:
    base = df[df["experiment"] == "baseline"]
    return base[["dataset", "model", "rmse", "mae", "mape", "r2"]].sort_values(["dataset", "rmse"])


def calibration_table(df: pd.DataFrame) -> pd.DataFrame:
    base = df[df["experiment"] == "baseline"]
    long = pd.concat(
        [
            base.assign(nominal=0.80, empirical=base["coverage_80"]),
            base.assign(nominal=0.95, empirical=base["coverage_95"]),
        ]
    )
    long["gap"] = long["empirical"] - long["nominal"]
    return long[["dataset", "model", "nominal", "empirical", "gap"]].sort_values(["dataset", "model", "nominal"])


def significance_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per unordered model pair per dataset, from the baseline
    records' `dm_test_vs` field (each pair is stored twice, once per
    direction -- dedupe on the unordered pair)."""
    base = df[df["experiment"] == "baseline"]
    rows = []
    seen = set()
    for _, rec in base.iterrows():
        dataset, model_a = rec["dataset"], rec["model"]
        for model_b, result in (rec["dm_test_vs"] or {}).items():
            key = (dataset, frozenset((model_a, model_b)))
            if key in seen:
                continue
            seen.add(key)
            row = {"dataset": dataset, "model_a": model_a, "model_b": model_b, "method": result["method"]}
            if result["method"] == "dm":
                row["stat"] = result["stat"]
                row["p_value"] = result["p_value"]
                row["significant_p05"] = result["p_value"] < 0.05
            else:
                lo, hi = result["rmse_diff_ci"]
                row["rmse_diff_ci_lo"] = lo
                row["rmse_diff_ci_hi"] = hi
                row["significant_p05"] = not (lo <= 0 <= hi)
            rows.append(row)
    return pd.DataFrame(rows).sort_values(["dataset", "model_a", "model_b"]).reset_index(drop=True)


def robustness_table(df: pd.DataFrame) -> pd.DataFrame:
    """Relative RMSE degradation (SPEC.md §7) of every non-baseline
    experiment vs. that same model's own baseline RMSE on the same dataset."""
    baseline_rmse = df[df["experiment"] == "baseline"].set_index(["dataset", "model"])["rmse"]
    exp = df[df["experiment"].isin(DEGRADATION_EXPERIMENTS)].copy()
    exp["baseline_rmse"] = [baseline_rmse.get((d, m)) for d, m in zip(exp["dataset"], exp["model"])]
    exp["relative_degradation_pct"] = [
        relative_degradation(b, r) if pd.notna(b) else None
        for b, r in zip(exp["baseline_rmse"], exp["rmse"])
    ]
    return exp[
        ["dataset", "model", "experiment", "rmse", "baseline_rmse", "relative_degradation_pct"]
    ].sort_values(["dataset", "experiment", "relative_degradation_pct"]).reset_index(drop=True)


def seed_check_table(df: pd.DataFrame) -> pd.DataFrame:
    """SPEC.md §5 seed-robustness check: is the best model per dataset the
    same across seeds {42, 123, 2024}?"""
    sc = df[df["experiment"] == "seed_check"].copy()
    if sc.empty:
        return sc
    sc["rank"] = sc.groupby(["dataset", "seed"])["rmse"].rank()
    top = sc.loc[sc.groupby(["dataset", "seed"])["rmse"].idxmin(), ["dataset", "seed", "model"]]
    stability = top.groupby("dataset")["model"].nunique().rename("distinct_best_models").reset_index()
    stability["ranking_stable"] = stability["distinct_best_models"] == 1
    return (
        sc.merge(stability, on="dataset")[["dataset", "model", "seed", "rmse", "rank", "ranking_stable"]]
        .sort_values(["dataset", "seed", "rank"])
        .reset_index(drop=True)
    )


def _save_fig(fig, name: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_cross_dataset_rmse(acc: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(4 * len(DATASETS), 4))
    for ax, dataset in zip(axes, DATASETS):
        sub = acc[acc["dataset"] == dataset].sort_values("rmse")
        ax.bar(sub["model"], sub["rmse"], color="#4C72B0")
        ax.set_title(dataset)
        ax.tick_params(axis="x", rotation=45)
        ax.set_ylabel("RMSE")
    fig.suptitle("Baseline RMSE by model, per dataset")
    fig.tight_layout()
    _save_fig(fig, "cross_dataset_rmse.png")


def fig_calibration(cal: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(4 * len(DATASETS), 4), sharex=True, sharey=True)
    for ax, dataset in zip(axes, DATASETS):
        sub = cal[cal["dataset"] == dataset]
        for model, g in sub.groupby("model"):
            ax.plot(g["nominal"], g["empirical"], marker="o", label=model)
        ax.plot([0.5, 1.0], [0.5, 1.0], "k--", linewidth=1)
        ax.set_title(dataset)
        ax.set_xlabel("Nominal coverage")
    axes[0].set_ylabel("Empirical coverage")
    axes[-1].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    _save_fig(fig, "calibration_reliability.png")


def fig_robustness_degradation(rob: pd.DataFrame) -> None:
    experiments = [e for e in DEGRADATION_EXPERIMENTS if e != "distribution_shift"]
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(5 * len(DATASETS), 4))
    for ax, dataset in zip(axes, DATASETS):
        sub = rob[(rob["dataset"] == dataset) & (rob["experiment"].isin(experiments))]
        means = sub.groupby("experiment")["relative_degradation_pct"].mean().reindex(experiments)
        ax.bar(means.index, means.values, color="#DD8452")
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_title(dataset)
        ax.tick_params(axis="x", rotation=45)
        ax.set_ylabel("Mean RMSE degradation (%)")
    fig.suptitle("Robustness degradation vs. baseline, averaged across models")
    fig.tight_layout()
    _save_fig(fig, "robustness_degradation.png")


def fig_distribution_shift(rob: pd.DataFrame) -> None:
    """SPEC.md §8: distribution shift gets its own prominent chart (H4)."""
    sub = rob[rob["experiment"] == "distribution_shift"]
    models = sorted(sub["model"].unique())
    x = np.arange(len(DATASETS))
    width = 0.8 / max(1, len(models))

    fig, ax = plt.subplots(figsize=(8, 5))
    for i, model in enumerate(models):
        vals = [
            sub[(sub["dataset"] == d) & (sub["model"] == model)]["relative_degradation_pct"].mean()
            for d in DATASETS
        ]
        ax.bar(x + i * width, vals, width, label=model)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x + width * (len(models) - 1) / 2)
    ax.set_xticklabels(DATASETS)
    ax.set_ylabel("RMSE degradation vs. baseline (%)")
    ax.set_title("Distribution-shift robustness (H4)")
    ax.legend(fontsize=8)
    _save_fig(fig, "distribution_shift.png")


def main() -> None:
    df = load_records()
    acc = accuracy_table(df)
    cal = calibration_table(df)
    sig = significance_table(df)
    rob = robustness_table(df)
    seed = seed_check_table(df)

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    acc.to_csv(TABLES_DIR / "accuracy_baseline.csv", index=False)
    cal.to_csv(TABLES_DIR / "calibration.csv", index=False)
    sig.to_csv(TABLES_DIR / "significance.csv", index=False)
    rob.to_csv(TABLES_DIR / "robustness_degradation.csv", index=False)
    if not seed.empty:
        seed.to_csv(TABLES_DIR / "seed_check.csv", index=False)

    fig_cross_dataset_rmse(acc)
    fig_calibration(cal)
    fig_robustness_degradation(rob)
    fig_distribution_shift(rob)

    print(f"tables -> {TABLES_DIR}")
    print(f"figures -> {FIGURES_DIR}")


if __name__ == "__main__":
    main()
