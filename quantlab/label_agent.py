from __future__ import annotations

import numpy as np
import pandas as pd

from quantlab.config import DEFAULT_HORIZON, LABEL_COLUMNS


class LabelAgent:
    def add_labels(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.sort_values(["symbol", "date"]).copy()

        for horizon in (5, 10, 20):
            future_close = out.groupby("symbol")["close"].shift(-horizon)
            out[f"future_ret_{horizon}"] = future_close / out["close"] - 1

        out["target_cls_5"] = (out["future_ret_5"] > 0.03).astype(float)
        out.loc[out["future_ret_5"].isna(), "target_cls_5"] = np.nan

        median_10 = out.groupby("date")["future_ret_10"].transform("median")
        out["target_rank_10"] = out["future_ret_10"] - median_10

        if "sector" in out.columns:
            sector_key = out["sector"].fillna("未分类").astype(str)
            median_sector = out.groupby(["date", sector_key])["future_ret_10"].transform("median")
            out["target_rank_10_sector"] = out["future_ret_10"] - median_sector

        # 与规则唤醒分对齐：高 future_ret_10 且当日规则分高 → 正标签
        if "aw_rule_score" in out.columns:
            aw_norm = out["aw_rule_score"] / 100.0
            out["target_awakening_rank"] = (
                out["future_ret_10"] - median_10 + 0.15 * aw_norm
            )

        out = out.replace([np.inf, -np.inf], np.nan)
        return out

    @staticmethod
    def label_column(horizon: int = DEFAULT_HORIZON) -> str:
        if horizon == 10:
            return "target_rank_10"
        return f"future_ret_{horizon}"

    @staticmethod
    def available_labels() -> list[str]:
        return list(LABEL_COLUMNS)
