"""SHAP interpretability (SPEC.md §6), scoped small: for the XGBoost model
on each dataset, one summary plot of the top-10 features -- not a full
interpretability chapter.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless -- this only ever writes PNGs to disk
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.config import ROOT

TOP_N = 10
DEFAULT_OUTPUT_DIR = ROOT / "results" / "figures"


def compute_shap_summary(
    xgb_model, X: pd.DataFrame, dataset: str, output_dir: Path = DEFAULT_OUTPUT_DIR, top_n: int = TOP_N
) -> tuple[list[tuple[str, float]], Path]:
    """Computes SHAP values for a fitted XGBoostModel wrapper (SPEC.md §3)
    and saves a top-`top_n` summary plot. Returns the ranked
    (feature, mean_abs_shap) list plus the saved figure's path.
    """
    explainer = shap.TreeExplainer(xgb_model.model)
    shap_values = explainer(X)

    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{dataset}_shap_summary.png"

    plt.figure()
    shap.summary_plot(shap_values, X, max_display=top_n, show=False)
    plt.savefig(path, bbox_inches="tight")
    plt.close()

    mean_abs = np.abs(shap_values.values).mean(axis=0)
    order = np.argsort(mean_abs)[::-1][:top_n]
    top_features = [(X.columns[i], float(mean_abs[i])) for i in order]
    return top_features, path
