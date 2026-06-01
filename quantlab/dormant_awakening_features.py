"""
低迷横盘 → 低换手沉睡 → 放量唤醒：逐日特征（仅使用当日及历史，无未来函数）。

与 mom_strategy.py 规则对齐，供 Quant Lab 训练使用。
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import yaml

LAB_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = LAB_ROOT / "experiments" / "mom_dormant_awakening.yaml"

DORMANT_FEATURE_COLUMNS: List[str] = [
    "aw_turnover_60d",
    "aw_turnover_120d",
    "aw_vol_contraction",
    "aw_price_range_60d",
    "aw_return_60d",
    "aw_turnover_3d",
    "aw_turnover_sum_20d",
    "aw_vol_ratio_60d",
    "aw_amount_log",
    "aw_above_ma20",
    "aw_ma20_up",
    "aw_breakout_60d",
    "aw_overheat_5d",
    "aw_overheat_20d",
    "aw_rule_score",
]


def load_awakening_config(path: Optional[Path] = None) -> Dict:
    path = path or DEFAULT_CONFIG_PATH
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


class DormantAwakeningFeatureAgent:
    """为 panel 每一行计算唤醒策略相关特征（向量化，可回测）。"""

    def __init__(self, config: Optional[Dict] = None):
        self.config = config or load_awakening_config()

    def _cfg(self, section: str, key: str, default):
        return (self.config.get(section) or {}).get(key, default)

    def add_panel_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df

        out = df.sort_values(["symbol", "date"]).copy()
        for col in ("open", "high", "low", "close", "volume", "amount", "turnover"):
            if col in out.columns:
                out[col] = pd.to_numeric(out[col], errors="coerce")

        g = out.groupby("symbol", group_keys=False)

        # 换手代理：有 turnover 用 turnover，否则用 volume_ratio_20 推算
        if "turnover" in out.columns:
            turnover = out["turnover"].astype(float)
        else:
            vol = out["volume"].astype(float)
            vol_ma20 = vol.groupby(out["symbol"]).transform(
                lambda s: s.rolling(20, min_periods=5).mean()
            )
            turnover = (vol / (vol_ma20 + 1e-9)).clip(0.1, 30) * 1.2

        out["aw_turnover_60d"] = turnover.groupby(out["symbol"]).transform(
            lambda s: s.rolling(60, min_periods=20).mean()
        )
        out["aw_turnover_120d"] = turnover.groupby(out["symbol"]).transform(
            lambda s: s.rolling(120, min_periods=40).mean()
        )
        out["aw_turnover_3d"] = turnover.groupby(out["symbol"]).transform(
            lambda s: s.rolling(3, min_periods=2).mean()
        )
        out["aw_turnover_sum_20d"] = turnover.groupby(out["symbol"]).transform(
            lambda s: s.rolling(20, min_periods=10).sum()
        )

        vol = out["volume"].astype(float)
        out["aw_vol_contraction"] = (
            vol.groupby(out["symbol"])
            .transform(lambda s: s.rolling(20, min_periods=10).mean())
            / (vol.groupby(out["symbol"]).transform(lambda s: s.rolling(120, min_periods=40).mean()) + 1e-9)
        )

        low_60 = out.groupby("symbol")["low"].transform(
            lambda s: s.rolling(60, min_periods=20).min()
        )
        high_60 = out.groupby("symbol")["high"].transform(
            lambda s: s.rolling(60, min_periods=20).max()
        )
        out["aw_price_range_60d"] = (high_60 - low_60) / (low_60 + 1e-9)

        close_lag60 = out.groupby("symbol")["close"].shift(60)
        out["aw_return_60d"] = out["close"] / (close_lag60 + 1e-9) - 1

        vol_ma20 = vol.groupby(out["symbol"]).transform(
            lambda s: s.rolling(20, min_periods=10).mean()
        )
        vol_ma60 = vol.groupby(out["symbol"]).transform(
            lambda s: s.rolling(60, min_periods=20).mean()
        )
        out["aw_vol_ratio_20d"] = vol / (vol_ma20 + 1e-9)
        out["aw_vol_ratio_60d"] = vol / (vol_ma60 + 1e-9)

        if "amount" in out.columns:
            amt = out["amount"].astype(float).fillna(out["close"] * out["volume"])
        else:
            amt = out["close"] * out["volume"]
        out["aw_amount_log"] = np.log1p(amt.clip(lower=0))

        ma20 = out.groupby("symbol")["close"].transform(
            lambda s: s.rolling(20, min_periods=10).mean()
        )
        ma20_lag5 = ma20.groupby(out["symbol"]).shift(5)
        out["aw_above_ma20"] = (out["close"] > ma20).astype(float)
        out["aw_ma20_up"] = (ma20 >= ma20_lag5).astype(float)

        high_60_prior = out.groupby("symbol")["high"].transform(
            lambda s: s.shift(1).rolling(60, min_periods=20).max()
        )
        ratio = float(self._cfg("technical", "breakout_60d_ratio", 0.98))
        out["aw_breakout_60d"] = (out["close"] >= high_60_prior * ratio).astype(float)

        out["aw_overheat_5d"] = (
            out.groupby("symbol")["close"].pct_change(5)
            > self._cfg("technical", "return_5d_max", 0.25)
        ).astype(float)
        out["aw_overheat_20d"] = (
            out.groupby("symbol")["close"].pct_change(20)
            > self._cfg("technical", "return_20d_max", 0.50)
        ).astype(float)

        out["aw_rule_score"] = self._vectorized_rule_score(out, turnover)
        out = out.replace([np.inf, -np.inf], np.nan)
        return out

    def _vectorized_rule_score(self, df: pd.DataFrame, turnover: pd.Series) -> pd.Series:
        """与 mom_strategy 同构的简化规则分（0–100），用于训练特征。"""
        score = pd.Series(0.0, index=df.index)
        w = self.config.get("score_weights") or {}

        d_max60 = self._cfg("dormant", "avg_turnover_60d_max", 1.0)
        d_max120 = self._cfg("dormant", "avg_turnover_120d_max", 1.2)
        d_range = self._cfg("dormant", "price_range_60d_max", 0.30)
        d_ret60 = self._cfg("dormant", "return_60d_max", 0.25)
        d_volc = self._cfg("dormant", "volume_contraction_ratio_max", 0.7)

        dormant_w = float(w.get("dormant_structure", 25))
        dormant = pd.Series(0.0, index=df.index)
        dormant += (df["aw_turnover_60d"] <= d_max60).astype(float) * (8 / 25 * dormant_w)
        dormant += (df["aw_turnover_120d"] <= d_max120).astype(float) * (5 / 25 * dormant_w)
        dormant += (df["aw_price_range_60d"] <= d_range).astype(float) * (5 / 25 * dormant_w)
        dormant += (df["aw_return_60d"] <= d_ret60).astype(float) * (4 / 25 * dormant_w)
        dormant += (df["aw_vol_contraction"] <= d_volc).astype(float) * (3 / 25 * dormant_w)
        score += dormant.clip(upper=dormant_w)

        trig_w = float(w.get("volume_turnover_trigger", 35))
        trig = pd.Series(0.0, index=df.index)
        t_min = self._cfg("trigger", "turnover_today_min", 3.0)
        t3 = self._cfg("trigger", "turnover_3d_avg_min", 2.5)
        v20 = self._cfg("trigger", "volume_ratio_20d_min", 2.0)
        v60 = self._cfg("trigger", "volume_ratio_60d_min", 2.5)
        trig += (turnover >= t_min).astype(float) * (10 / 35 * trig_w)
        trig += (df["aw_turnover_3d"] >= t3).astype(float) * (5 / 35 * trig_w)
        trig += (df["aw_vol_ratio_20d"] >= v20).astype(float) * (8 / 35 * trig_w)
        trig += (df["aw_vol_ratio_60d"] >= v60).astype(float) * (7 / 35 * trig_w)
        trig += (df["close"] >= df["open"]).astype(float) * (5 / 35 * trig_w)
        score += trig.clip(upper=trig_w)

        liq_w = float(w.get("liquidity_amount", 15))
        amt = np.expm1(df["aw_amount_log"].astype(float))
        liq = pd.Series(0.0, index=df.index)
        liq += (amt >= self._cfg("trigger", "amount_min", 3e8)).astype(float) * (5 / 15 * liq_w)
        liq += (amt >= self._cfg("trigger", "amount_good", 5e8)).astype(float) * (5 / 15 * liq_w)
        liq += (amt >= self._cfg("trigger", "amount_strong", 1e9)).astype(float) * (5 / 15 * liq_w)
        score += liq.clip(upper=liq_w)

        tech_w = float(w.get("theme_sector_strength", 10))
        score += df["aw_above_ma20"] * (4 / 10 * tech_w)
        score += df["aw_breakout_60d"] * (3 / 10 * tech_w)

        risk = pd.Series(0.0, index=df.index)
        risk += df["aw_overheat_5d"] * self._cfg("risk", "penalty_overheat_5d", 10)
        risk += df["aw_overheat_20d"] * self._cfg("risk", "penalty_overheat_20d", 15)
        risk += (turnover > self._cfg("risk", "high_turnover_warning", 20)).astype(float) * self._cfg(
            "risk", "penalty_high_turnover", 10
        )
        risk += (1 - df["aw_above_ma20"]) * self._cfg("risk", "penalty_below_ma20", 10)
        red_vol = ((df["close"] < df["open"]) & (df["aw_vol_ratio_20d"] >= v20)).astype(float)
        risk += red_vol * self._cfg("risk", "penalty_red_bar_on_volume", 8)

        score = (score - risk).clip(0, 100)
        return score
