from __future__ import annotations

import numpy as np
import pandas as pd


DDE_DELAY_COLUMNS = [
    "dde_delay_corr_5",
    "dde_delay_corr_10",
    "dde_max_lag_corr_20",
    "dde_vol_clustering_20",
    "dde_trend_memory_10",
    "dde_mean_reversion_10",
]

SYNC_COLUMNS = [
    "market_ret_1",
    "market_ret_5",
    "market_ret_20",
    "corr_market_20",
    "corr_market_60",
    "beta_market_60",
    "lead_lag_market_20",
    "downside_corr_market_20",
]

STATE_COLUMNS = [
    "dyn_dormant_score",
    "dyn_waking_score",
    "dyn_active_score",
    "dyn_overheated_score",
    "dyn_reversal_score",
]

DYNAMICS_FEATURE_COLUMNS = DDE_DELAY_COLUMNS + SYNC_COLUMNS + STATE_COLUMNS


def _rolling_zscore(series: pd.Series, window: int) -> pd.Series:
    mu = series.rolling(window).mean()
    sd = series.rolling(window).std()
    return (series - mu) / sd.replace(0, np.nan)


def _sigmoid(x: pd.Series) -> pd.Series:
    return 1.0 / (1.0 + np.exp(-x.clip(-8, 8)))


def _max_abs_lag_corr(ret: pd.Series, max_lag: int, window: int) -> pd.Series:
    parts = [ret.rolling(window).corr(ret.shift(lag)) for lag in range(1, max_lag + 1)]
    if not parts:
        return pd.Series(index=ret.index, dtype=float)
    return pd.concat(parts, axis=1).abs().max(axis=1)


def _turnover_proxy(g: pd.DataFrame) -> pd.Series:
    if "turnover" in g.columns and g["turnover"].notna().mean() > 0.5:
        return pd.to_numeric(g["turnover"], errors="coerce")
    volume = pd.to_numeric(g["volume"], errors="coerce").replace(0, np.nan)
    return volume / volume.rolling(60).mean()


def add_market_proxy_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "daily_return" not in out.columns:
        out["daily_return"] = out.groupby("symbol")["close"].pct_change().fillna(0.0)
    market = out.groupby("date")["daily_return"].mean().sort_index()
    market_df = pd.DataFrame(
        {
            "date": market.index,
            "market_ret_1": market.values,
            "market_ret_5": market.rolling(5).sum().values,
            "market_ret_20": market.rolling(20).sum().values,
        }
    )
    return out.merge(market_df, on="date", how="left")


def add_symbol_dynamics(g: pd.DataFrame) -> pd.DataFrame:
    g = g.sort_values("date").copy()
    ret = pd.to_numeric(g["ret_1"], errors="coerce")
    market = pd.to_numeric(g["market_ret_1"], errors="coerce")

    # Delay feedback proxies: return(t) vs return(t-k), inspired by DDE memory terms.
    g["dde_delay_corr_5"] = ret.rolling(20).corr(ret.shift(5))
    g["dde_delay_corr_10"] = ret.rolling(20).corr(ret.shift(10))
    g["dde_max_lag_corr_20"] = _max_abs_lag_corr(ret, max_lag=20, window=20)
    g["dde_vol_clustering_20"] = ret.pow(2).rolling(20).corr(ret.pow(2).shift(1))

    lag1_corr = ret.rolling(10).corr(ret.shift(1))
    g["dde_trend_memory_10"] = lag1_corr.clip(lower=0)
    g["dde_mean_reversion_10"] = (-lag1_corr).clip(lower=0)

    # Market synchronization and lead-lag coupling.
    g["corr_market_20"] = ret.rolling(20).corr(market)
    g["corr_market_60"] = ret.rolling(60).corr(market)
    g["beta_market_60"] = ret.rolling(60).cov(market) / market.rolling(60).var().replace(0, np.nan)
    lead_lag = [ret.rolling(20).corr(market.shift(lag)) for lag in range(0, 21)]
    g["lead_lag_market_20"] = pd.concat(lead_lag, axis=1).abs().max(axis=1)
    g["downside_corr_market_20"] = ret.rolling(20).corr(market.clip(upper=0))

    turnover = _turnover_proxy(g)
    turnover_ratio = turnover / turnover.rolling(60).mean().replace(0, np.nan)
    volatility_20 = pd.to_numeric(g.get("volatility_20", np.nan), errors="coerce")
    ma_gap_10 = pd.to_numeric(g.get("ma_gap_10", np.nan), errors="coerce")
    ma_gap_20 = pd.to_numeric(g.get("ma_gap_20", np.nan), errors="coerce")

    price_range = (
        g["close"].rolling(60).max() - g["close"].rolling(60).min()
    ) / g["close"].replace(0, np.nan)

    dormant_raw = (
        -_rolling_zscore(turnover_ratio, 60).fillna(0)
        - _rolling_zscore(volatility_20, 60).fillna(0)
        - _rolling_zscore(price_range, 60).fillna(0)
    )
    g["dyn_dormant_score"] = _sigmoid(dormant_raw)

    waking_raw = np.log1p(turnover_ratio.clip(lower=0).fillna(0)) * 2.0 - g["dyn_dormant_score"]
    g["dyn_waking_score"] = _sigmoid(waking_raw)

    active_raw = (
        ma_gap_20.fillna(0).clip(lower=0) * 5.0
        + _rolling_zscore(turnover.rolling(20).mean(), 60).fillna(0)
        + g["corr_market_20"].fillna(0) * 2.0
    )
    g["dyn_active_score"] = _sigmoid(active_raw)

    overheated_raw = (
        pd.to_numeric(g.get("ret_5", np.nan), errors="coerce").fillna(0).clip(lower=0) * 8.0
        + _rolling_zscore(turnover_ratio, 20).fillna(0).clip(lower=0)
        - ret.fillna(0).abs() * 4.0
    )
    g["dyn_overheated_score"] = _sigmoid(overheated_raw)

    reversal_raw = (
        (-ret.fillna(0)).clip(lower=0) * 6.0
        + _rolling_zscore(turnover_ratio, 20).fillna(0).clip(lower=0)
        + (-ma_gap_10.fillna(0)).clip(lower=0) * 4.0
    )
    g["dyn_reversal_score"] = _sigmoid(reversal_raw)
    return g


def add_dynamics_features(df: pd.DataFrame) -> pd.DataFrame:
    out = add_market_proxy_features(df)
    frames = [add_symbol_dynamics(group) for _, group in out.groupby("symbol", sort=False)]
    return pd.concat(frames, ignore_index=True).replace([np.inf, -np.inf], np.nan)
