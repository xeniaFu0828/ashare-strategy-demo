from __future__ import annotations

import time
from pathlib import Path
from typing import List, Optional

import pandas as pd

from quantlab.config import DataConfig, RAW_CACHE_DIR
from quantlab.utils import (
    filter_dataframe_date_range,
    is_probable_etf,
    map_adjust_label,
    normalize_date,
    normalize_symbol,
    sleep_retry,
    to_akshare_stock_symbol,
)


class DataAgent:
    def __init__(self, config: Optional[DataConfig] = None):
        self.config = config or DataConfig()
        RAW_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    def _cache_path(self, symbol: str, start_date: str, end_date: str, adjust_label: str) -> Path:
        token = map_adjust_label(adjust_label) or "none"
        return RAW_CACHE_DIR / f"{symbol}_{start_date}_{end_date}_{token}.parquet"

    def standardize_dataframe(self, df: pd.DataFrame, symbol: str, asset_type: str) -> pd.DataFrame:
        rename_map = {
            "日期": "date",
            "开盘": "open",
            "收盘": "close",
            "最高": "high",
            "最低": "low",
            "成交量": "volume",
            "成交额": "amount",
            "换手率": "turnover",
        }
        out = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns}).copy()

        if "date" not in out.columns:
            for candidate in ("date", "Date"):
                if candidate in out.columns:
                    out["date"] = out[candidate]
                    break

        required = ["date", "open", "high", "low", "close"]
        missing = [c for c in required if c not in out.columns]
        if missing:
            raise ValueError(f"{symbol} 缺少字段 {missing}，当前列：{list(out.columns)}")

        for col in ("volume", "amount", "turnover"):
            if col not in out.columns:
                out[col] = pd.NA

        out["symbol"] = symbol
        out["asset_type"] = asset_type
        out["date"] = pd.to_datetime(out["date"])
        for col in ("open", "high", "low", "close", "volume", "amount", "turnover"):
            out[col] = pd.to_numeric(out[col], errors="coerce")

        out = out.sort_values("date").dropna(subset=["close"]).reset_index(drop=True)
        return out

    def _fetch_with_sources(
        self,
        symbol: str,
        asset_type: str,
        sources: List[tuple],
    ) -> pd.DataFrame:
        last_error: Optional[Exception] = None
        errors: List[str] = []

        for source_name, fetcher in sources:
            for attempt in range(self.config.retry_times):
                try:
                    df = fetcher()
                    if df is None or df.empty:
                        raise ValueError(f"{symbol} 返回空数据")
                    out = self.standardize_dataframe(df, symbol, asset_type)
                    if len(out) < self.config.min_rows:
                        raise ValueError(f"{symbol} 数据过少：{len(out)} 行")
                    out.attrs["source"] = source_name
                    return out
                except Exception as exc:
                    last_error = exc
                    if attempt + 1 >= self.config.retry_times:
                        errors.append(f"{source_name}: {type(exc).__name__}: {exc}")
                    sleep_retry(attempt + 1, self.config.retry_backoff_seconds)

        detail = "\n".join(errors[-4:]) if errors else str(last_error)
        raise RuntimeError(f"{asset_type} {symbol} 下载失败：{detail}")

    def fetch_stock_daily(
        self, symbol: str, start_date: str, end_date: str, adjust_label: str
    ) -> pd.DataFrame:
        import akshare as ak

        symbol = normalize_symbol(symbol)
        ak_symbol = to_akshare_stock_symbol(symbol)
        start_date = normalize_date(start_date)
        end_date = normalize_date(end_date)
        adjust = map_adjust_label(adjust_label)

        return self._fetch_with_sources(
            symbol,
            "股票",
            [
                (
                    "ak.stock_zh_a_hist",
                    lambda: ak.stock_zh_a_hist(
                        symbol=symbol,
                        period="daily",
                        start_date=start_date,
                        end_date=end_date,
                        adjust=adjust,
                    ),
                ),
                (
                    "ak.stock_zh_a_daily",
                    lambda: ak.stock_zh_a_daily(
                        symbol=ak_symbol,
                        start_date=start_date,
                        end_date=end_date,
                        adjust=adjust,
                    ),
                ),
                (
                    "ak.stock_zh_a_hist_tx",
                    lambda: ak.stock_zh_a_hist_tx(
                        symbol=ak_symbol,
                        start_date=start_date,
                        end_date=end_date,
                        adjust=adjust,
                    ),
                ),
            ],
        )

    def fetch_etf_daily(
        self, symbol: str, start_date: str, end_date: str, adjust_label: str
    ) -> pd.DataFrame:
        import akshare as ak

        symbol = normalize_symbol(symbol)
        ak_symbol = to_akshare_stock_symbol(symbol)
        start_date = normalize_date(start_date)
        end_date = normalize_date(end_date)
        adjust = map_adjust_label(adjust_label)

        return self._fetch_with_sources(
            symbol,
            "ETF",
            [
                (
                    "ak.fund_etf_hist_em",
                    lambda: ak.fund_etf_hist_em(
                        symbol=symbol,
                        period="daily",
                        start_date=start_date,
                        end_date=end_date,
                        adjust=adjust,
                    ),
                ),
                (
                    "ak.stock_zh_a_hist",
                    lambda: ak.stock_zh_a_hist(
                        symbol=symbol,
                        period="daily",
                        start_date=start_date,
                        end_date=end_date,
                        adjust=adjust,
                    ),
                ),
                (
                    "ak.fund_etf_hist_sina",
                    lambda: filter_dataframe_date_range(
                        ak.fund_etf_hist_sina(symbol=ak_symbol),
                        start_date,
                        end_date,
                    ),
                ),
                (
                    "ak.stock_zh_a_hist_tx",
                    lambda: ak.stock_zh_a_hist_tx(
                        symbol=ak_symbol,
                        start_date=start_date,
                        end_date=end_date,
                        adjust=adjust,
                    ),
                ),
            ],
        )

    def fetch_daily(
        self, symbol: str, start_date: str, end_date: str, adjust_label: str
    ) -> pd.DataFrame:
        symbol = normalize_symbol(symbol)
        cache_path = self._cache_path(symbol, start_date, end_date, adjust_label)
        if cache_path.exists():
            return pd.read_parquet(cache_path)

        if is_probable_etf(symbol):
            df = self.fetch_etf_daily(symbol, start_date, end_date, adjust_label)
        else:
            df = self.fetch_stock_daily(symbol, start_date, end_date, adjust_label)

        df.to_parquet(cache_path, index=False)
        return df

    def build_panel(
        self,
        universe: List[str],
        start_date: str,
        end_date: str,
        adjust_label: str,
        *,
        verbose: bool = True,
        fetch_delay_seconds: float = 0.15,
    ) -> pd.DataFrame:
        start_date = normalize_date(start_date)
        end_date = normalize_date(end_date)
        frames = []
        errors = []
        n = len(universe)

        for i, symbol in enumerate(universe, start=1):
            cache_path = self._cache_path(symbol, start_date, end_date, adjust_label)
            from_cache = cache_path.exists()
            if verbose:
                tag = "缓存" if from_cache else "下载"
                print(f"[{i}/{n}] {symbol} {tag} …", flush=True)
            t0 = time.time()
            try:
                df = self.fetch_daily(symbol, start_date, end_date, adjust_label)
                frames.append(df)
                if verbose:
                    src = df.attrs.get("source", "?") if hasattr(df, "attrs") else "?"
                    print(f"    ✓ {len(df)} 行  {time.time() - t0:.1f}s  ({src})", flush=True)
                if not from_cache and fetch_delay_seconds > 0:
                    time.sleep(fetch_delay_seconds)
            except Exception as exc:
                errors.append({"symbol": symbol, "error": str(exc)})
                if verbose:
                    print(f"    ✗ {exc}", flush=True)

        if not frames:
            raise RuntimeError(f"面板数据为空，错误：{errors}")

        panel = pd.concat(frames, ignore_index=True)
        panel.attrs["fetch_errors"] = errors
        if verbose:
            print(
                f"面板完成：{len(frames)}/{n} 只成功，"
                f"失败 {len(errors)} 只，共 {len(panel)} 行",
                flush=True,
            )
        return panel
