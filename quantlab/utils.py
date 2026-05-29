from __future__ import annotations

import time
from datetime import datetime, timedelta
from typing import List

import numpy as np
import pandas as pd


def china_today_yyyymmdd() -> str:
    return datetime.now().strftime("%Y%m%d")


def normalize_symbol(symbol: str) -> str:
    symbol = str(symbol).strip().lower()
    for token in (".sh", ".sz", "sh", "sz"):
        symbol = symbol.replace(token, "")
    symbol = symbol.zfill(6)
    if len(symbol) != 6 or not symbol.isdigit():
        raise ValueError(f"无效代码：{symbol}")
    return symbol


def normalize_date(date_text: str) -> str:
    text = str(date_text).strip().replace("-", "").replace("/", "")
    if len(text) != 8 or not text.isdigit():
        raise ValueError(f"无效日期：{date_text}")
    return text


def to_akshare_stock_symbol(symbol: str) -> str:
    symbol = normalize_symbol(symbol)
    if symbol.startswith(("5", "6", "9")):
        return f"sh{symbol}"
    return f"sz{symbol}"


def filter_dataframe_date_range(
    df: pd.DataFrame,
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    if df is None or df.empty:
        return df

    out = df.copy()
    date_col = next((col for col in ("date", "日期") if col in out.columns), None)
    if date_col is None:
        return out

    start = pd.to_datetime(normalize_date(start_date), format="%Y%m%d")
    end = pd.to_datetime(normalize_date(end_date), format="%Y%m%d")
    out[date_col] = pd.to_datetime(out[date_col], errors="coerce")
    return out[(out[date_col] >= start) & (out[date_col] <= end)].copy()


def is_probable_etf(symbol: str) -> bool:
    symbol = normalize_symbol(symbol)
    if symbol.startswith((
        "510", "511", "512", "513", "515", "516", "517", "518",
        "560", "561", "562", "563", "588",
    )):
        return True
    if symbol.startswith(("159", "150", "161", "162")):
        return True
    return False


def map_adjust_label(adjust_label: str) -> str:
    if adjust_label == "前复权":
        return "qfq"
    if adjust_label == "后复权":
        return "hfq"
    return ""


def rank_ic(pred: pd.Series, label: pd.Series) -> float:
    frame = pd.DataFrame({"pred": pred, "label": label}).dropna()
    if len(frame) < 5:
        return float("nan")
    return float(frame["pred"].corr(frame["label"], method="spearman"))


def score_to_action(score: float) -> str:
    if score >= 80:
        return "强势持有"
    if score >= 65:
        return "继续持有"
    if score >= 50:
        return "观察"
    if score >= 35:
        return "减仓观察"
    return "风险回避"


def model_pred_to_score(pred: np.ndarray) -> np.ndarray:
    """将回归/概率输出映射到 0-100。"""
    pred = np.asarray(pred, dtype=float)
    if pred.size == 0:
        return pred
    lo, hi = np.nanpercentile(pred, [5, 95])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo < 1e-12:
        lo, hi = np.nanmin(pred), np.nanmax(pred)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo < 1e-12:
        return np.full_like(pred, 50.0)
    scaled = (pred - lo) / (hi - lo)
    return np.clip(scaled * 100.0, 0.0, 100.0)


def sleep_retry(attempt: int, backoff: float) -> None:
    if attempt > 0:
        time.sleep(backoff * attempt)
