from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Generator, List, Optional, Tuple

import numpy as np
import pandas as pd

from quantlab.config import (
    COMMISSION_RATE,
    GATE_MIN_MEAN_RANK_IC,
    GATE_MIN_POSITIVE_WINDOWS,
    GATE_MIN_WINDOWS,
    MIN_TRAIN_ROWS,
    ROLL_MONTHS,
    SLIPPAGE_RATE,
    TOP_K,
    TRAIN_YEARS,
    VAL_TRADING_DAYS,
)
from quantlab.model_agent import ModelAgent, TrainedModel
from quantlab.utils import rank_ic


@dataclass
class WindowSplit:
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    val_start: pd.Timestamp
    val_end: pd.Timestamp


class BacktestAgent:
    def __init__(self, model_agent: ModelAgent | None = None):
        self.model_agent = model_agent or ModelAgent()

    def iter_walk_forward_windows(
        self, dates: pd.Series
    ) -> Generator[WindowSplit, None, None]:
        unique_dates = pd.Series(pd.to_datetime(dates).unique()).sort_values()
        if len(unique_dates) < VAL_TRADING_DAYS + 60:
            return

        train_span = pd.DateOffset(years=TRAIN_YEARS)
        roll_span = pd.DateOffset(months=ROLL_MONTHS)
        val_span = pd.Timedelta(days=VAL_TRADING_DAYS)

        cursor = unique_dates.min() + train_span
        last_date = unique_dates.max()

        while cursor + val_span <= last_date:
            train_end = cursor
            train_start = train_end - train_span
            val_start = train_end + pd.Timedelta(days=1)
            val_end = val_start + val_span

            yield WindowSplit(train_start, train_end, val_start, val_end)
            cursor = cursor + roll_span

    def slice_window(self, df: pd.DataFrame, split: WindowSplit) -> Tuple[pd.DataFrame, pd.DataFrame]:
        dates = pd.to_datetime(df["date"])
        train = df[(dates >= split.train_start) & (dates <= split.train_end)].copy()
        val = df[(dates >= split.val_start) & (dates <= split.val_end)].copy()
        return train, val

    @staticmethod
    def realized_return_column(label_column: str, df: pd.DataFrame) -> str:
        if label_column.endswith("_5") and "future_ret_5" in df.columns:
            return "future_ret_5"
        if label_column.endswith("_20") and "future_ret_20" in df.columns:
            return "future_ret_20"
        if "future_ret_10" in df.columns:
            return "future_ret_10"
        if label_column in df.columns:
            return label_column
        raise ValueError(f"找不到可用于回测收益的列：{label_column}")

    def evaluate_window(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        label_column: str,
        model_names: List[str],
        feature_columns: Optional[List[str]] = None,
    ) -> Dict:
        if len(train_df) < MIN_TRAIN_ROWS or val_df.empty:
            return {"skipped": True}

        model, _ = self.model_agent.compare_models(
            train_df,
            val_df,
            label_column,
            model_names,
            feature_columns=feature_columns,
        )
        preds = model.predict(val_df)
        labels = val_df[label_column]
        ic = rank_ic(pd.Series(preds, index=labels.index), labels)
        return_col = self.realized_return_column(label_column, val_df)

        daily_rows = []
        cost_rate = COMMISSION_RATE + SLIPPAGE_RATE

        for dt, day_df in val_df.groupby("date"):
            day_df = day_df.copy()
            day_df["pred"] = model.predict(day_df)
            day_df = day_df.sort_values("pred", ascending=False)
            top = day_df.head(TOP_K)
            if top.empty:
                continue
            gross = float(pd.to_numeric(top[return_col], errors="coerce").mean())
            turnover = 1.0
            net = gross - cost_rate * turnover
            daily_rows.append({
                "date": dt,
                "gross_return": gross,
                "net_return": net,
                "rank_ic": rank_ic(day_df["pred"], day_df[label_column]),
                "top_symbols": ",".join(top["symbol"].astype(str).tolist()),
            })

        curve = pd.DataFrame(daily_rows)
        if curve.empty:
            return {"skipped": True, "rank_ic": ic}

        nav = (1 + curve["net_return"]).cumprod()
        max_dd = float((nav / nav.cummax() - 1).min()) if len(nav) else np.nan

        return {
            "skipped": False,
            "rank_ic": float(ic) if np.isfinite(ic) else np.nan,
            "mean_daily_net": float(curve["net_return"].mean()),
            "cum_net_return": float(nav.iloc[-1] - 1),
            "max_drawdown": max_dd,
            "hit_rate": float((curve["net_return"] > 0).mean()),
            "model": model.name,
            "return_column": return_col,
            "val_rows": int(len(val_df)),
        }

    def run_walk_forward(
        self,
        dataset: pd.DataFrame,
        label_column: str,
        model_names: List[str],
        feature_columns: Optional[List[str]] = None,
    ) -> Tuple[pd.DataFrame, Dict]:
        windows = list(self.iter_walk_forward_windows(dataset["date"]))
        rows = []

        for idx, split in enumerate(windows):
            train_df, val_df = self.slice_window(dataset, split)
            result = self.evaluate_window(
                train_df,
                val_df,
                label_column,
                model_names,
                feature_columns=feature_columns,
            )
            if result.get("skipped"):
                continue
            rows.append({
                "window": idx,
                "train_start": split.train_start.strftime("%Y-%m-%d"),
                "train_end": split.train_end.strftime("%Y-%m-%d"),
                "val_start": split.val_start.strftime("%Y-%m-%d"),
                "val_end": split.val_end.strftime("%Y-%m-%d"),
                **result,
            })

        report = pd.DataFrame(rows)
        summary = self.summarize_walk_forward(report)
        return report, summary

    def summarize_walk_forward(self, report: pd.DataFrame) -> Dict:
        if report.empty:
            return {
                "passed": False,
                "reason": "没有有效 walk-forward 窗口",
                "windows": 0,
            }

        ics = pd.to_numeric(report["rank_ic"], errors="coerce").dropna()
        positive = int((ics > 0).sum())
        mean_ic = float(ics.mean()) if len(ics) else float("nan")

        passed = (
            len(ics) >= GATE_MIN_WINDOWS
            and positive >= GATE_MIN_POSITIVE_WINDOWS
            and np.isfinite(mean_ic)
            and mean_ic > GATE_MIN_MEAN_RANK_IC
        )

        return {
            "passed": passed,
            "windows": int(len(ics)),
            "positive_windows": positive,
            "mean_rank_ic": mean_ic,
            "mean_daily_net": float(pd.to_numeric(report["mean_daily_net"], errors="coerce").mean()),
            "mean_max_drawdown": float(pd.to_numeric(report["max_drawdown"], errors="coerce").mean()),
        }

    def fit_final_model(
        self,
        dataset: pd.DataFrame,
        label_column: str,
        model_names: List[str],
        cutoff_date: pd.Timestamp | None = None,
        feature_columns: Optional[List[str]] = None,
    ) -> TrainedModel:
        df = dataset.copy()
        if cutoff_date is not None:
            df = df[pd.to_datetime(df["date"]) <= cutoff_date]

        train_df = df.dropna(subset=[label_column]).sort_values("date")
        if len(train_df) < MIN_TRAIN_ROWS:
            return self.model_agent.fit(train_df, label_column, model_names[0], feature_columns=feature_columns)

        split_idx = max(int(len(train_df) * 0.8), MIN_TRAIN_ROWS)
        train_part = train_df.iloc[:split_idx]
        val_part = train_df.iloc[split_idx:] if split_idx < len(train_df) else train_df.tail(50)

        best_name, _ = self.model_agent.compare_models(
            train_part,
            val_part,
            label_column,
            model_names,
            feature_columns=feature_columns,
        )
        return self.model_agent.fit(
            train_df,
            label_column,
            best_name.name,
            feature_columns=feature_columns,
        )
