"""Run download -> clean -> features for one or all datasets, end to end
(SPEC.md Phase 1). Prints the real N obs / N features actually produced --
never hand-typed, per SPEC.md §2.5.
"""
import argparse

from src.config import ROOT, load_config
from src.data.clean import CLEANERS
from src.data.download import DOWNLOADERS
from src.data.features import FEATURE_BUILDERS

DATASETS = ["finance", "macro", "energy"]


def run(dataset: str) -> None:
    cfg = load_config(dataset)

    raw = DOWNLOADERS[dataset](cfg)
    clean = CLEANERS[dataset](raw)
    processed = FEATURE_BUILDERS[dataset](clean)

    out_path = ROOT / cfg["processed_path"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    processed.to_csv(out_path)

    n_features = len(processed.columns) - 1  # exclude the target column
    print(
        f"{dataset}: {len(raw)} raw rows -> {len(clean)} clean rows -> "
        f"{len(processed)} processed rows, {n_features} features, "
        f"range {processed.index.min().date()} to {processed.index.max().date()} "
        f"-> {cfg['processed_path']}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=DATASETS + ["all"])
    args = parser.parse_args()

    targets = DATASETS if args.dataset == "all" else [args.dataset]
    for name in targets:
        run(name)
