"""Feature engineering and target construction (SPEC.md §2, §3.1).

Two judgment calls worth stating explicitly (spec leaves both unspecified):

1. Every `*_lagN` feature is `value.shift(N)` relative to its own row's
   date -- the literal, standard reading of "lag-N" -- not shifted again
   relative to the target.
2. Calendar features (day-of-week, month, US holiday) describe the TARGET
   date being forecast, not the date of the feature row. A forecast
   horizon's calendar identity is known in advance with zero leakage risk
   (you always know in advance whether tomorrow is a Monday or a public
   holiday), and that's the standard convention in demand/seasonal
   forecasting -- it's also the only way these features carry the
   information they're named for (whether the day/month *being predicted*
   is a weekend or holiday, not whether today is).
3. Every dataset also carries a `_naive_ref` column: the target column
   itself shifted by the naive baseline's lag (1 for finance/energy's
   "tomorrow=today", 12 for macro's "same month last year"). Deriving it
   from the target directly (rather than from a same-named feature) avoids
   off-by-one errors from the forward-looking target construction, and
   keeps the naive model's `fit(X, y)` interface identical to every other
   model's (SPEC.md §3) without it needing special-cased access to the raw
   series. It is intentionally excluded from each config's `features` list
   -- only src/models/baseline.py should read it.
"""
import numpy as np
import pandas as pd
import holidays as holidays_lib


def build_finance_features(df: pd.DataFrame) -> pd.DataFrame:
    close = df["gspc_close"]
    volume = df["gspc_volume"]
    vix = df["vix_close"]

    log_ret = np.log(close / close.shift(1))

    out = pd.DataFrame(index=df.index)
    out["ret_1"] = log_ret
    out["ret_5"] = np.log(close / close.shift(5))
    out["ret_21"] = np.log(close / close.shift(21))
    out["realized_vol_5"] = log_ret.rolling(5).std()
    out["realized_vol_21"] = log_ret.rolling(21).std()
    out["realized_vol_63"] = log_ret.rolling(63).std()
    out["vix_level"] = vix
    out["vix_change_1"] = vix.pct_change(1)
    out["volume_rolling_21"] = volume.rolling(21).mean()
    # momentum_21: simple (non-log) cumulative return, kept distinct from
    # the log-return-based ret_21 above.
    out["momentum_21"] = close.pct_change(21)
    # drawdown_63: level vs. trailing 63-day peak (<=0; more negative =
    # deeper drawdown).
    out["drawdown_63"] = close / close.rolling(63).max() - 1

    # target[t] = std(log_returns[t+1 : t+5]) -- realized vol of the NEXT
    # 5 daily returns. rolling(5).std() ending at row t+5, shifted back by
    # 5, lands the value on row t.
    out["fwd_realized_vol_5d"] = log_ret.rolling(5).std().shift(-5)
    out["_naive_ref"] = out["fwd_realized_vol_5d"].shift(1)

    return out.dropna()


def build_macro_features(df: pd.DataFrame) -> pd.DataFrame:
    cpi_yoy = df["cpi"].pct_change(12)

    out = pd.DataFrame(index=df.index)
    out["cpi_yoy_lag1"] = cpi_yoy.shift(1)
    out["cpi_yoy_lag3"] = cpi_yoy.shift(3)
    out["cpi_yoy_lag12"] = cpi_yoy.shift(12)
    out["unrate_lag1"] = df["unrate"].shift(1)
    out["fedfunds_lag1"] = df["fedfunds"].shift(1)
    out["m2_growth_lag1"] = df["m2"].pct_change(1).shift(1)
    out["indpro_lag1"] = df["indpro"].shift(1)
    out["oil_change_lag1"] = df["oil"].pct_change(1).shift(1)

    # Cyclical encoding of the TARGET month (next month), not the current
    # row's month -- see module docstring.
    target_month = (out.index + pd.DateOffset(months=1)).month
    out["month_sin"] = np.sin(2 * np.pi * target_month / 12)
    out["month_cos"] = np.cos(2 * np.pi * target_month / 12)

    # target = next month's YoY CPI inflation rate
    out["cpi_yoy_next_month"] = cpi_yoy.shift(-1)
    out["_naive_ref"] = out["cpi_yoy_next_month"].shift(12)

    return out.dropna()


def build_energy_features(df: pd.DataFrame) -> pd.DataFrame:
    demand = df["demand_mwh"]

    out = pd.DataFrame(index=df.index)
    out["demand_lag1"] = demand.shift(1)
    out["demand_lag7"] = demand.shift(7)
    out["demand_rolling_avg7"] = demand.shift(1).rolling(7).mean()

    # Calendar features describe the TARGET date (tomorrow), not today --
    # see module docstring.
    target_date = out.index + pd.Timedelta(days=1)
    dow = target_date.dayofweek  # Monday=0 ... Sunday=6
    for i, name in enumerate(["mon", "tue", "wed", "thu", "fri", "sat"]):
        out[f"dow_{name}"] = (dow == i).astype(int)
        # Sunday (i=6) is left as the implicit baseline to avoid the
        # dummy-variable trap.

    out["month_sin"] = np.sin(2 * np.pi * target_date.month / 12)
    out["month_cos"] = np.cos(2 * np.pi * target_date.month / 12)

    us_holidays = holidays_lib.US(
        years=range(target_date.year.min(), target_date.year.max() + 1)
    )
    out["is_us_holiday"] = pd.Series(target_date.date, index=out.index).isin(
        us_holidays
    ).astype(int)

    out["demand_next_day"] = demand.shift(-1)
    out["_naive_ref"] = out["demand_next_day"].shift(1)

    return out.dropna()


FEATURE_BUILDERS = {
    "finance": build_finance_features,
    "macro": build_macro_features,
    "energy": build_energy_features,
}
