"""个人选股经验：低迷横盘后放量唤醒（v0.1）。"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "experiments" / "mom_dormant_awakening.yaml"


def load_mom_strategy_config(path: Optional[Path] = None) -> Dict:
    path = path or DEFAULT_CONFIG_PATH
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


class MomDormantStrategyAgent:
    """基于日线 OHLCV + 技术字段，实现沉睡→放量唤醒打分。"""

    def __init__(self, config: Optional[Dict] = None):
        self.config = config or load_mom_strategy_config()

    def _get(self, section: str, key: str, default):
        return (self.config.get(section) or {}).get(key, default)

    def score_symbol(self, symbol: str, signal_df: pd.DataFrame) -> Dict[str, object]:
        if signal_df is None or signal_df.empty:
            return self._empty_result("缺少行情数据")

        df = signal_df.sort_values("date").copy()
        for col in ("open", "high", "low", "close", "volume", "amount", "turnover"):
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        if df["close"].isna().all():
            return self._empty_result("收盘价无效")

        latest = df.iloc[-1]
        risk_flags: List[str] = []
        parts: Dict[str, float] = {
            "dormant_structure": 0.0,
            "volume_turnover_trigger": 0.0,
            "liquidity_amount": 0.0,
            "valuation_fundamental": 5.0,
            "theme_sector_strength": 5.0,
            "institution_fund_holding": 0.0,
        }

        # --- 沉睡结构 ---
        dormant_max = self._get("dormant", "avg_turnover_60d_max", 1.0)
        vol_contract_max = self._get("dormant", "volume_contraction_ratio_max", 0.7)
        range_60_max = self._get("dormant", "price_range_60d_max", 0.30)
        ret_60_max = self._get("dormant", "return_60d_max", 0.25)

        turnover_proxy_60 = self._turnover_proxy_mean(df, 60)
        if turnover_proxy_60 <= dormant_max:
            parts["dormant_structure"] += 8
        if turnover_proxy_60 <= self._get("dormant", "avg_turnover_120d_max", 1.2):
            parts["dormant_structure"] += 5

        price_range_60 = self._price_range(df, 60)
        if price_range_60 <= range_60_max:
            parts["dormant_structure"] += 5

        ret_60 = self._return_n(df, 60)
        if ret_60 <= ret_60_max:
            parts["dormant_structure"] += 4

        vol_ratio = self._volume_contraction_ratio(df)
        if vol_ratio <= vol_contract_max:
            parts["dormant_structure"] += 3

        parts["dormant_structure"] = min(parts["dormant_structure"], 25)

        # --- 放量唤醒 ---
        turnover_today = self._turnover_proxy_latest(df)
        vol_ratio_20 = self._volume_ratio(df, 20)
        vol_ratio_60 = self._volume_ratio(df, 60)
        amount_today = self._amount_today(latest, df)

        if turnover_today >= self._get("trigger", "turnover_today_min", 3.0):
            parts["volume_turnover_trigger"] += 10
        if self._turnover_proxy_mean(df.tail(3), 3) >= self._get("trigger", "turnover_3d_avg_min", 2.5):
            parts["volume_turnover_trigger"] += 5
        if vol_ratio_20 >= self._get("trigger", "volume_ratio_20d_min", 2.0):
            parts["volume_turnover_trigger"] += 8
        if vol_ratio_60 >= self._get("trigger", "volume_ratio_60d_min", 2.5):
            parts["volume_turnover_trigger"] += 7
        if float(latest.get("close", np.nan)) >= float(latest.get("open", np.nan)):
            parts["volume_turnover_trigger"] += 5
        parts["volume_turnover_trigger"] = min(parts["volume_turnover_trigger"], 35)

        # --- 成交额 ---
        amount_min = self._get("trigger", "amount_min", 3e8)
        amount_good = self._get("trigger", "amount_good", 5e8)
        amount_strong = self._get("trigger", "amount_strong", 1e9)
        if amount_today >= amount_min:
            parts["liquidity_amount"] += 5
        if amount_today >= amount_good:
            parts["liquidity_amount"] += 5
        if amount_today >= amount_strong:
            parts["liquidity_amount"] += 5
        if amount_today < amount_min:
            risk_flags.append("成交额不足3亿")
        parts["liquidity_amount"] = min(parts["liquidity_amount"], 15)

        # --- 技术确认 ---
        close = float(latest.get("close", np.nan))
        ma20 = float(latest.get("ma_20", np.nan)) if "ma_20" in df.columns else np.nan
        ret_5 = self._return_n(df, 5)
        ret_20 = self._return_n(df, 20)

        if self._get("technical", "require_close_above_ma20", True) and not np.isnan(ma20):
            if close > ma20:
                parts["theme_sector_strength"] += 2
            else:
                risk_flags.append("收盘低于MA20")
                parts["volume_turnover_trigger"] = max(0, parts["volume_turnover_trigger"] - 5)

        if ret_5 > self._get("technical", "return_5d_max", 0.25):
            risk_flags.append("5日涨幅过热")
            parts["volume_turnover_trigger"] = max(0, parts["volume_turnover_trigger"] - 8)
        if ret_20 > self._get("technical", "return_20d_max", 0.50):
            risk_flags.append("20日涨幅过热")

        if turnover_today > 20:
            risk_flags.append("换手率过高")
            parts["volume_turnover_trigger"] = max(0, parts["volume_turnover_trigger"] - 10)

        total = float(sum(parts.values()))
        total = max(0.0, min(100.0, total))

        strong_min = self._get("signal_thresholds", "strong_min", 80)
        watch_min = self._get("signal_thresholds", "watch_min", 65)

        if total >= strong_min and amount_today >= amount_good and turnover_today >= 3.0:
            level = "强信号"
        elif total >= watch_min:
            level = "观察池"
        else:
            level = "剔除/弱"

        reason = (
            f"过去60日换手偏低(约{turnover_proxy_60:.2f}%)，"
            f"60日区间振幅约{price_range_60:.1%}；"
            f"近日成交额约{amount_today/1e8:.1f}亿，"
            f"当日换手约{turnover_today:.2f}%，"
            f"20日量比约{vol_ratio_20:.1f}，属于低迷后放量唤醒观察。"
        )

        return {
            "symbol": symbol,
            "mom_score": round(total, 2),
            "signal_level": level,
            "mom_reason": reason,
            "risk_flags": "、".join(risk_flags[:6]) if risk_flags else "",
            "score_parts": {k: round(v, 2) for k, v in parts.items()},
            "turnover_today": round(turnover_today, 3),
            "amount_today": round(amount_today, 0),
            "volume_ratio_20d": round(vol_ratio_20, 2),
        }

    def _empty_result(self, msg: str) -> Dict[str, object]:
        return {
            "symbol": "",
            "mom_score": 0.0,
            "signal_level": "数据不足",
            "mom_reason": msg,
            "risk_flags": "",
            "score_parts": {},
            "turnover_today": np.nan,
            "amount_today": np.nan,
            "volume_ratio_20d": np.nan,
        }

    @staticmethod
    def _price_range(df: pd.DataFrame, window: int) -> float:
        tail = df.tail(window)
        lo = tail["low"].min()
        hi = tail["high"].max()
        if pd.isna(lo) or lo <= 0:
            return 1.0
        return float((hi - lo) / lo)

    @staticmethod
    def _return_n(df: pd.DataFrame, n: int) -> float:
        if len(df) <= n:
            return 0.0
        start = float(df["close"].iloc[-n - 1])
        end = float(df["close"].iloc[-1])
        if start <= 0:
            return 0.0
        return float(end / start - 1)

    @staticmethod
    def _volume_ratio(df: pd.DataFrame, window: int) -> float:
        if len(df) < window + 1:
            return 1.0
        vol = df["volume"].astype(float)
        today = float(vol.iloc[-1])
        avg = float(vol.iloc[-window - 1 : -1].mean())
        if avg <= 0:
            return 1.0
        return today / avg

    @staticmethod
    def _volume_contraction_ratio(df: pd.DataFrame) -> float:
        if len(df) < 120:
            return 1.0
        vol = df["volume"].astype(float)
        short = float(vol.tail(20).mean())
        long = float(vol.tail(120).mean())
        if long <= 0:
            return 1.0
        return short / long

    @staticmethod
    def _amount_today(latest: pd.Series, df: pd.DataFrame) -> float:
        if "amount" in df.columns and not pd.isna(latest.get("amount")):
            return float(latest["amount"])
        close = float(latest.get("close", 0))
        volume = float(latest.get("volume", 0))
        return close * volume

    @staticmethod
    def _turnover_proxy_latest(df: pd.DataFrame) -> float:
        if "turnover" in df.columns:
            val = df["turnover"].iloc[-1]
            if not pd.isna(val):
                return float(val)
        if "volume_ratio_20" in df.columns:
            return max(0.5, float(df["volume_ratio_20"].iloc[-1]) * 1.5)
        return MomDormantStrategyAgent._turnover_proxy_mean(df.tail(5), 5)

    @staticmethod
    def _turnover_proxy_mean(df: pd.DataFrame, window: int) -> float:
        if "turnover" in df.columns:
            return float(df["turnover"].tail(window).mean())
        if "volume_ratio_20" in df.columns:
            return float(df["volume_ratio_20"].tail(window).mean()) * 1.2
        vol = df["volume"].astype(float)
        if len(vol) < window:
            return 2.0
        ratio = vol.tail(window).mean() / (vol.tail(window * 2).mean() + 1e-9)
        return float(np.clip(ratio * 1.5, 0.2, 5.0))


def apply_mom_strategy_to_rows(
    rows: List[Dict],
    detail_data: Dict[str, pd.DataFrame],
    enabled: bool,
) -> List[Dict]:
    if not enabled or not rows:
        return rows

    agent = MomDormantStrategyAgent()
    blend = (load_mom_strategy_config().get("blend_with_default") or {})
    mom_w = float(blend.get("mom_weight", 0.60))
    default_w = float(blend.get("default_weight", 0.40))

    for row in rows:
        symbol = str(row.get("代码", "")).strip()
        signal_df = detail_data.get(symbol)
        mom = agent.score_symbol(symbol, signal_df) if signal_df is not None else agent._empty_result("无K线")

        default_score = float(pd.to_numeric(row.get("综合评分"), errors="coerce") or 0)
        mom_score = float(mom.get("mom_score", 0))
        rank_score = mom_w * mom_score + default_w * default_score

        row["个人策略分"] = mom_score
        row["信号层级"] = mom.get("signal_level", "")
        row["策略理由"] = mom.get("mom_reason", "")
        row["策略风险"] = mom.get("risk_flags", "")
        row["排序分"] = round(rank_score, 2)
        row["当日换手"] = mom.get("turnover_today", np.nan)
        row["当日成交额"] = mom.get("amount_today", np.nan)
        row["20日量比"] = mom.get("volume_ratio_20d", np.nan)

    rows.sort(key=lambda item: float(item.get("排序分", 0)), reverse=True)
    return rows
