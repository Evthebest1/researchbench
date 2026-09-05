"""Align, dedupe, and gap-fill raw data (SPEC.md §2). No feature engineering
happens here -- see features.py.
"""
import pandas as pd


def clean_finance(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    # Small trading-calendar mismatches between ^GSPC and ^VIX (rare):
    # forward-fill up to 3 sessions, then drop anything still missing.
    df = df.ffill(limit=3)
    return df.dropna()


def clean_macro(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    # DCOILWTICO is daily, the rest are monthly. Resample everything to
    # month-start using the last value observed within each month, then
    # forward-fill any month FRED hasn't published yet for one series but
    # has for others.
    monthly = df.resample("MS").last()
    monthly = monthly.ffill()
    return monthly.dropna()


def clean_energy(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    daily = df.resample("D").sum()
    # A handful of hours are missing in most PJM extracts; sum() silently
    # treats them as 0. Drop days where that pulls total demand to
    # implausibly low levels rather than pretend they're real.
    threshold = daily["demand_mwh"].median() * 0.5
    return daily[daily["demand_mwh"] > threshold]


CLEANERS = {
    "finance": clean_finance,
    "macro": clean_macro,
    "energy": clean_energy,
}
