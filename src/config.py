"""Load per-dataset config from configs/*.yaml (SPEC.md §9)."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "configs"


def load_config(dataset: str) -> dict:
    path = CONFIG_DIR / f"{dataset}.yaml"
    with open(path, "r") as f:
        return yaml.safe_load(f)
