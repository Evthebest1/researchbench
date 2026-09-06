"""Download raw data for each dataset, unmodified except for column naming
and merging into one frame (SPEC.md §2). No cleaning or feature engineering
happens here -- see clean.py and features.py.
"""
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from src.config import ROOT

load_dotenv(ROOT / ".env")


def _download_ticker(ticker: str, start: str) -> pd.DataFrame:
    import yfinance as yf

    df = yf.download(ticker, start=start, progress=False, auto_adjust=False)
    if isinstance(df.columns, pd.MultiIndex):
        # Single-ticker download still comes back with a (Price, Ticker)
        # MultiIndex in this yfinance version -- flatten it.
        df.columns = df.columns.droplevel("Ticker")
    return df


def download_finance(cfg: dict) -> pd.DataFrame:
    index = _download_ticker(cfg["tickers"]["index"], cfg["start_date"])
    vol = _download_ticker(cfg["tickers"]["vol"], cfg["start_date"])

    raw = pd.DataFrame(
        {
            "gspc_close": index["Close"],
            "gspc_volume": index["Volume"],
            "vix_close": vol["Close"],
        }
    ).dropna()
    raw.index.name = "date"

    _save(raw, cfg["raw_path"])
    return raw


def download_macro(cfg: dict) -> pd.DataFrame:
    from fredapi import Fred

    api_key = os.environ.get("FRED_API_KEY")
    if not api_key:
        raise RuntimeError(
            "FRED_API_KEY not set. Copy .env.example to .env and add your "
            "free FRED API key (see README for setup instructions)."
        )
    fred = Fred(api_key=api_key)

    series = {
        name: fred.get_series(series_id, observation_start=cfg["start_date"])
        for name, series_id in cfg["series"].items()
    }
    raw = pd.DataFrame(series)
    raw.index.name = "date"

    _save(raw, cfg["raw_path"])
    return raw


def download_energy(cfg: dict) -> pd.DataFrame:
    # kagglehub accepts either the current single-token auth (KAGGLE_API_TOKEN)
    # or the legacy username/key pair from kaggle.json -- support both since
    # Kaggle now issues the former for new tokens.
    has_token = bool(os.environ.get("KAGGLE_API_TOKEN"))
    has_legacy = bool(os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))
    if not (has_token or has_legacy):
        raise RuntimeError(
            "No Kaggle credentials set. Copy .env.example to .env and add "
            "your free Kaggle API token (see README for setup instructions)."
        )
    import kagglehub

    dataset_dir = kagglehub.dataset_download(cfg["kaggle_dataset"])
    csv_path = Path(dataset_dir) / cfg["kaggle_file"]

    raw = pd.read_csv(csv_path, parse_dates=[0], index_col=0)
    raw.columns = ["demand_mwh"]
    raw.index.name = "datetime"

    _save(raw, cfg["raw_path"])
    return raw


def _save(df: pd.DataFrame, relative_path: str) -> None:
    out_path = ROOT / relative_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path)


DOWNLOADERS = {
    "finance": download_finance,
    "macro": download_macro,
    "energy": download_energy,
}


if __name__ == "__main__":
    import argparse

    from src.config import load_config

    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=DOWNLOADERS.keys())
    args = parser.parse_args()

    cfg = load_config(args.dataset)
    df = DOWNLOADERS[args.dataset](cfg)
    print(f"Downloaded {args.dataset}: {len(df)} rows -> {cfg['raw_path']}")
