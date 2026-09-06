"""Dataset summary table (SPEC.md §2.5): N obs and period bounds, computed
once from `data/processed/*.csv` and written to `results/tables/` -- the
only tracked location the website and paper read at build time, since
`data/processed/` itself is gitignored (SPEC.md §9, keep the repo
lightweight / API-fetched data isn't checked in).

Usage:
    python -m src.data.summary
"""
from __future__ import annotations

import csv

from src.config import ROOT

PROCESSED_DIR = ROOT / "data" / "processed"
TABLES_DIR = ROOT / "results" / "tables"

DATASETS = ["finance", "macro", "energy"]


def dataset_summary(dataset: str) -> dict:
    path = PROCESSED_DIR / f"{dataset}.csv"
    with open(path) as f:
        rows = list(csv.reader(f))
    return {
        "dataset": dataset,
        "n_obs": len(rows) - 1,
        "period_start": rows[1][0],
        "period_end": rows[-1][0],
    }


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = TABLES_DIR / "dataset_summary.csv"
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["dataset", "n_obs", "period_start", "period_end"])
        writer.writeheader()
        for dataset in DATASETS:
            writer.writerow(dataset_summary(dataset))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
