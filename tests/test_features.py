"""Tests for the feature-engineering logic in src/data/features.py -- the
part of Phase 1 with real branching/windowing logic worth a runnable check.
Pure functions on synthetic frames, no network access.
"""
import numpy as np
import pandas as pd

from src.data.features import (
    build_energy_features,
    build_finance_features,
    build_macro_features,
)


def test_finance_target_is_forward_looking_realized_vol():
    dates = pd.date_range("2020-01-01", periods=80, freq="B")
    rng = np.random.default_rng(0)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(dates)))), index=dates)
    df = pd.DataFrame(
        {
            "gspc_close": close,
            "gspc_volume": pd.Series(1_000_000.0, index=dates),
            "vix_close": pd.Series(20.0, index=dates),
        }
    )

    out = build_finance_features(df)

    log_ret = np.log(close / close.shift(1))
    t = out.index[10]
    loc = close.index.get_loc(t)
    expected = log_ret.iloc[loc + 1 : loc + 6].std()
    assert np.isclose(out.loc[t, "fwd_realized_vol_5d"], expected)


def test_finance_features_drop_incomplete_edges():
    dates = pd.date_range("2020-01-01", periods=80, freq="B")
    close = pd.Series(np.linspace(100, 110, len(dates)), index=dates)
    df = pd.DataFrame(
        {
            "gspc_close": close,
            "gspc_volume": pd.Series(1_000_000.0, index=dates),
            "vix_close": pd.Series(20.0, index=dates),
        }
    )

    out = build_finance_features(df)

    assert not out.isna().any().any()
    # first 63 rows can't have a full realized_vol_63 window; last 5 can't
    # have a complete forward target window.
    assert len(out) == len(dates) - 63 - 5


def test_macro_lag_features_shift_relative_to_own_row():
    dates = pd.date_range("1990-01-01", periods=60, freq="MS")
    cpi = pd.Series(100 * (1.002 ** np.arange(len(dates))), index=dates)
    df = pd.DataFrame(
        {
            "cpi": cpi,
            "unrate": pd.Series(5.0, index=dates),
            "fedfunds": pd.Series(2.0, index=dates),
            "m2": pd.Series(100.0, index=dates),
            "indpro": pd.Series(100.0, index=dates),
            "oil": pd.Series(60.0, index=dates),
        }
    )

    out = build_macro_features(df)

    cpi_yoy = cpi.pct_change(12)
    t = out.index[15]
    assert np.isclose(out.loc[t, "cpi_yoy_lag1"], cpi_yoy.shift(1).loc[t])
    assert np.isclose(out.loc[t, "cpi_yoy_lag12"], cpi_yoy.shift(12).loc[t])
    assert np.isclose(out.loc[t, "cpi_yoy_next_month"], cpi_yoy.shift(-1).loc[t])


def test_macro_month_encoding_targets_next_month():
    dates = pd.date_range("1990-01-01", periods=40, freq="MS")
    df = pd.DataFrame(
        {
            "cpi": pd.Series(100.0, index=dates),
            "unrate": pd.Series(5.0, index=dates),
            "fedfunds": pd.Series(2.0, index=dates),
            "m2": pd.Series(100.0, index=dates),
            "indpro": pd.Series(100.0, index=dates),
            "oil": pd.Series(60.0, index=dates),
        }
    )

    out = build_macro_features(df)

    # Row for January should encode February (the target month), not January.
    jan_rows = out.index[out.index.month == 1]
    assert len(jan_rows) > 0
    t = jan_rows[0]
    assert np.isclose(out.loc[t, "month_sin"], np.sin(2 * np.pi * 2 / 12))
    assert np.isclose(out.loc[t, "month_cos"], np.cos(2 * np.pi * 2 / 12))


def test_energy_calendar_features_target_tomorrow_not_today():
    dates = pd.date_range("2021-01-01", periods=30, freq="D")  # Jan 1 2021 is a Friday
    demand = pd.Series(1000.0, index=dates)
    df = pd.DataFrame({"demand_mwh": demand})

    out = build_energy_features(df)

    friday = pd.Timestamp("2021-01-08")  # a Friday; tomorrow (Sat 1/9) is the target
    dow_cols = [f"dow_{d}" for d in ["mon", "tue", "wed", "thu", "fri", "sat"]]
    assert out.loc[friday, "dow_sat"] == 1  # target day is Saturday
    assert out.loc[friday, [c for c in dow_cols if c != "dow_sat"]].sum() == 0

    sunday = pd.Timestamp("2021-01-09")  # target (Mon 1/10) has no dummy set
    assert out.loc[sunday, dow_cols].sum() == 0


def test_energy_holiday_flag_targets_tomorrow():
    dates = pd.date_range("2018-12-15", periods=40, freq="D")
    demand = pd.Series(1000.0, index=dates)
    df = pd.DataFrame({"demand_mwh": demand})

    out = build_energy_features(df)

    # Jan 1 2019 is a Tuesday (no weekend-observance shift), so Dec 31 2018
    # -> target Jan 1 2019 is unambiguously a US holiday, and Dec 30 -> Dec
    # 31 unambiguously isn't.
    dec31 = pd.Timestamp("2018-12-31")
    dec30 = pd.Timestamp("2018-12-30")
    assert out.loc[dec31, "is_us_holiday"] == 1
    assert out.loc[dec30, "is_us_holiday"] == 0
