from __future__ import annotations

import numpy as np
import pandas as pd

from quantlab.config import FEATURE_COLUMNS, SECTOR_FEATURE_COLUMNS
from quantlab.dynamics_features import add_dynamics_features


class FeatureAgent:
    def add_features(
        self,
        df: pd.DataFrame,
        *,
        with_sector: bool = True,
        with_dynamics: bool = True,
    ) -> pd.DataFrame:
        out = df.sort_values(["symbol", "date"]).copy()
        out["daily_return"] = out.groupby("symbol")["close"].pct_change().fillna(0.0)

        for window in (1, 5, 10, 20, 60):
            out[f"ret_{window}"] = out.groupby("symbol")["close"].pct_change(window)

        for window in (10, 20, 60):
            out[f"volatility_{window}"] = (
                out.groupby("symbol")["daily_return"].rolling(window).std().reset_index(level=0, drop=True)
            )

        for window in (5, 10, 20, 60):
            ma = out.groupby("symbol")["close"].rolling(window).mean().reset_index(level=0, drop=True)
            out[f"ma_gap_{window}"] = out["close"] / (ma + 1e-12) - 1

        vol_ma20 = out.groupby("symbol")["volume"].rolling(20).mean().reset_index(level=0, drop=True)
        out["volume_ratio_20"] = out["volume"] / (vol_ma20 + 1e-12) - 1

        if "amount" in out.columns:
            amt_ma20 = out.groupby("symbol")["amount"].rolling(20).mean().reset_index(level=0, drop=True)
            out["amount_ratio_20"] = out["amount"] / (amt_ma20 + 1e-12) - 1
        else:
            out["amount_ratio_20"] = np.nan

        if "turnover" in out.columns:
            out["turnover_20"] = (
                out.groupby("symbol")["turnover"].rolling(20).mean().reset_index(level=0, drop=True)
            )
        else:
            out["turnover_20"] = np.nan

        delta = out.groupby("symbol")["close"].diff()
        up = delta.clip(lower=0)
        down = -delta.clip(upper=0)
        roll_up = up.groupby(out["symbol"]).rolling(14).mean().reset_index(level=0, drop=True)
        roll_down = down.groupby(out["symbol"]).rolling(14).mean().reset_index(level=0, drop=True)
        rs = roll_up / (roll_down + 1e-12)
        out["rsi_14"] = 100 - 100 / (1 + rs)

        for window, col in ((60, "drawdown_60"), (120, "drawdown_120")):
            rolling_max = (
                out.groupby("symbol")["close"].rolling(window).max().reset_index(level=0, drop=True)
            )
            out[col] = out["close"] / (rolling_max + 1e-12) - 1

        for window, col in ((20, "price_position_20"), (60, "price_position_60")):
            high_n = out.groupby("symbol")["high"].rolling(window).max().reset_index(level=0, drop=True)
            low_n = out.groupby("symbol")["low"].rolling(window).min().reset_index(level=0, drop=True)
            out[col] = (out["close"] - low_n) / (high_n - low_n + 1e-12)

        out = out.replace([np.inf, -np.inf], np.nan)

        if with_sector and "sector" in out.columns:
            out = self._add_sector_features(out)

        if with_dynamics:
            out = add_dynamics_features(out)

        return out

    def _add_sector_features(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        sector_key = out["sector"].fillna("未分类").astype(str)

        for window in (5, 10, 20):
            ret_col = f"ret_{window}"
            if ret_col not in out.columns:
                continue
            sector_ret = (
                out.groupby(["date", sector_key])[ret_col]
                .transform("mean")
            )
            out[f"sector_ret_{window}"] = sector_ret
            out[f"rel_ret_{window}"] = out[ret_col] - sector_ret

        if "ret_10" in out.columns:
            out["sector_rank_10"] = (
                out.groupby(["date", sector_key])["ret_10"]
                .rank(pct=True, method="average")
            )
        if "ret_20" in out.columns:
            out["sector_rank_20"] = (
                out.groupby(["date", sector_key])["ret_20"]
                .rank(pct=True, method="average")
            )

        if "volume_ratio_20" in out.columns:
            out["sector_volume_ratio_20"] = (
                out.groupby(["date", sector_key])["volume_ratio_20"]
                .transform("mean")
            )

        out = out.replace([np.inf, -np.inf], np.nan)
        return out

    def feature_matrix(self, df: pd.DataFrame, *, include_sector: bool = True) -> pd.DataFrame:
        cols = list(FEATURE_COLUMNS)
        if include_sector:
            cols.extend(SECTOR_FEATURE_COLUMNS)
        cols = [c for c in cols if c in df.columns]
        return df[cols].copy()
