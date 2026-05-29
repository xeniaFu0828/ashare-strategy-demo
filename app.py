import tempfile
import traceback
from functools import lru_cache
from typing import Dict, List, Tuple

import gradio as gr
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


TRADING_DAYS_PER_YEAR = 252


# =========================
# 1. 基础工具
# =========================

def normalize_symbol(symbol: str) -> str:
    """
    标准化 A 股代码。
    支持：
    000001
    600519
    sz000001
    sh600519
    000001.SZ
    600519.SH
    """
    if symbol is None:
        raise ValueError("股票代码不能为空。")

    symbol = str(symbol).strip().lower()
    symbol = symbol.replace("sh", "")
    symbol = symbol.replace("sz", "")
    symbol = symbol.replace(".sh", "")
    symbol = symbol.replace(".sz", "")
    symbol = symbol.zfill(6)

    if len(symbol) != 6 or not symbol.isdigit():
        raise ValueError(f"股票代码格式错误：{symbol}。请输入 6 位 A 股代码。")

    return symbol


def normalize_date(date_text: str) -> str:
    """
    统一为 YYYYMMDD。
    支持：
    20240101
    2024-01-01
    2024/01/01
    """
    if date_text is None or str(date_text).strip() == "":
        raise ValueError("日期不能为空。")

    text = str(date_text).strip()
    text = text.replace("-", "").replace("/", "")

    if len(text) != 8 or not text.isdigit():
        raise ValueError("日期格式错误。请使用 YYYYMMDD 或 YYYY-MM-DD。")

    return text


def validate_date_range(start_date: str, end_date: str):
    start_ts = pd.to_datetime(normalize_date(start_date), format="%Y%m%d")
    end_ts = pd.to_datetime(normalize_date(end_date), format="%Y%m%d")

    if start_ts >= end_ts:
        raise ValueError("开始日期必须早于结束日期。")

    if (end_ts - start_ts).days < 180:
        raise ValueError("日期区间太短。横截面因子策略建议至少覆盖 180 个自然日。")


def parse_symbol_list(symbol_text: str) -> List[str]:
    if symbol_text is None or str(symbol_text).strip() == "":
        return [
            "000001", "000333", "000858", "002415", "300750",
            "600036", "600276", "600519", "601318", "601888"
        ]

    text = str(symbol_text)
    text = text.replace("，", ",")
    text = text.replace("\n", ",")

    symbols = []
    for item in text.split(","):
        item = item.strip()
        if item:
            symbols.append(normalize_symbol(item))

    symbols = list(dict.fromkeys(symbols))

    if len(symbols) < 3:
        raise ValueError("横截面策略至少建议输入 3 只股票。")

    return symbols


def save_csv(df: pd.DataFrame) -> str:
    tmp = tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".csv",
        mode="w",
        encoding="utf-8-sig"
    )
    df.to_csv(tmp.name, index=False)
    return tmp.name


def calculate_max_drawdown(nav: pd.Series) -> float:
    running_max = nav.cummax()
    drawdown = nav / running_max - 1
    return float(drawdown.min())


def safe_float(x, default=np.nan):
    try:
        return float(x)
    except Exception:
        return default


# =========================
# 2. A股数据读取：AKShare + 东方财富直连 fallback
# =========================

def get_eastmoney_secid(symbol: str) -> str:
    """
    东方财富 secid 规则：
    上海主板 / 科创板通常为 1.xxxxxx
    深圳主板 / 创业板通常为 0.xxxxxx

    常见：
    600519 -> 1.600519
    601318 -> 1.601318
    688xxx -> 1.688xxx
    000001 -> 0.000001
    002415 -> 0.002415
    300750 -> 0.300750
    """
    symbol = normalize_symbol(symbol)

    if symbol.startswith(("5", "6", "9")):
        return f"1.{symbol}"

    return f"0.{symbol}"


def get_eastmoney_adjust_code(adjust_label: str) -> str:
    """
    东方财富复权参数：
    0 = 不复权
    1 = 前复权
    2 = 后复权
    """
    if adjust_label == "前复权":
        return "1"
    if adjust_label == "后复权":
        return "2"
    return "0"


@lru_cache(maxsize=256)
def fetch_eastmoney_daily_cached(
    symbol: str,
    start_date: str,
    end_date: str,
    adjust_label: str
) -> pd.DataFrame:
    """
    直接访问东方财富 K 线接口。
    作为 AKShare 失败时的 fallback。
    """
    import requests

    symbol = normalize_symbol(symbol)
    start_date = normalize_date(start_date)
    end_date = normalize_date(end_date)

    secid = get_eastmoney_secid(symbol)
    fqt = get_eastmoney_adjust_code(adjust_label)

    url = "https://push2his.eastmoney.com/api/qt/stock/kline/get"

    params = {
        "secid": secid,
        "fields1": "f1,f2,f3,f4,f5,f6",
        "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
        "klt": "101",
        "fqt": fqt,
        "beg": start_date,
        "end": end_date,
        "ut": "fa5fd1943c7b386f172d6893dbfba10b"
    }

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0 Safari/537.36"
        ),
        "Referer": "https://quote.eastmoney.com/"
    }

    response = requests.get(
        url,
        params=params,
        headers=headers,
        timeout=20
    )

    response.raise_for_status()

    payload = response.json()

    if payload is None or "data" not in payload or payload["data"] is None:
        raise ValueError(f"东方财富未返回 {symbol} 的行情数据。")

    klines = payload["data"].get("klines", [])

    if not klines:
        raise ValueError(f"东方财富返回空 K 线：{symbol}。")

    rows = []

    for item in klines:
        parts = item.split(",")

        if len(parts) < 11:
            continue

        rows.append({
            "date": parts[0],
            "open": safe_float(parts[1]),
            "close": safe_float(parts[2]),
            "high": safe_float(parts[3]),
            "low": safe_float(parts[4]),
            "volume": safe_float(parts[5]),
            "amount": safe_float(parts[6]),
            "amplitude": safe_float(parts[7]),
            "pct_chg": safe_float(parts[8]),
            "change": safe_float(parts[9]),
            "turnover": safe_float(parts[10]),
            "symbol": symbol
        })

    df = pd.DataFrame(rows)

    if df.empty:
        raise ValueError(f"东方财富解析后数据为空：{symbol}。")

    df["date"] = pd.to_datetime(df["date"])
    df["symbol"] = df["symbol"].astype(str).str.zfill(6)

    numeric_cols = [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "amount",
        "amplitude",
        "pct_chg",
        "change",
        "turnover"
    ]

    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.sort_values("date").reset_index(drop=True)
    df = df.dropna(subset=["open", "high", "low", "close"])

    if len(df) < 80:
        raise ValueError(f"东方财富返回数据过少：{symbol}，仅 {len(df)} 行。")

    df.attrs["source"] = "Eastmoney Direct API"

    return df


@lru_cache(maxsize=256)
def fetch_akshare_daily_cached(
    symbol: str,
    start_date: str,
    end_date: str,
    adjust_label: str
) -> pd.DataFrame:
    """
    使用 AKShare 读取 A 股日线。
    如果 Hugging Face Space 到国内数据源网络不稳定，这个函数可能失败。
    """
    import akshare as ak

    symbol = normalize_symbol(symbol)
    start_date = normalize_date(start_date)
    end_date = normalize_date(end_date)

    adjust_map = {
        "前复权": "qfq",
        "后复权": "hfq",
        "不复权": ""
    }

    adjust = adjust_map.get(adjust_label, "qfq")

    df = ak.stock_zh_a_hist(
        symbol=symbol,
        period="daily",
        start_date=start_date,
        end_date=end_date,
        adjust=adjust
    )

    if df is None or df.empty:
        raise ValueError(f"AKShare 未返回 {symbol} 的行情数据。")

    rename_map = {
        "日期": "date",
        "股票代码": "symbol",
        "开盘": "open",
        "收盘": "close",
        "最高": "high",
        "最低": "low",
        "成交量": "volume",
        "成交额": "amount",
        "振幅": "amplitude",
        "涨跌幅": "pct_chg",
        "涨跌额": "change",
        "换手率": "turnover"
    }

    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    required_cols = ["date", "open", "high", "low", "close", "volume"]
    missing_cols = [col for col in required_cols if col not in df.columns]

    if missing_cols:
        raise ValueError(
            f"AKShare 行情字段缺失：{missing_cols}。当前字段为：{list(df.columns)}"
        )

    if "symbol" not in df.columns:
        df["symbol"] = symbol

    df["symbol"] = df["symbol"].astype(str).str.zfill(6)
    df["date"] = pd.to_datetime(df["date"])

    numeric_cols = [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "amount",
        "amplitude",
        "pct_chg",
        "change",
        "turnover"
    ]

    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.sort_values("date").reset_index(drop=True)
    df = df.dropna(subset=["open", "high", "low", "close"])

    if len(df) < 80:
        raise ValueError(f"AKShare 返回数据过少：{symbol}，仅 {len(df)} 行。")

    df.attrs["source"] = "AKShare"

    return df


def fetch_ashare_daily(
    symbol: str,
    start_date: str,
    end_date: str,
    adjust_label: str
) -> pd.DataFrame:
    """
    统一行情读取入口。

    优先：
    1. AKShare
    2. 东方财富直连 fallback

    如果两者都失败，返回详细错误。
    """
    validate_date_range(start_date, end_date)

    symbol = normalize_symbol(symbol)
    start_date = normalize_date(start_date)
    end_date = normalize_date(end_date)

    akshare_error = None
    eastmoney_error = None

    try:
        df = fetch_akshare_daily_cached(
            symbol=symbol,
            start_date=start_date,
            end_date=end_date,
            adjust_label=adjust_label
        )
        return df.copy()

    except Exception as e:
        akshare_error = str(e)

    try:
        df = fetch_eastmoney_daily_cached(
            symbol=symbol,
            start_date=start_date,
            end_date=end_date,
            adjust_label=adjust_label
        )
        return df.copy()

    except Exception as e:
        eastmoney_error = str(e)

    raise ValueError(
        "真实行情读取失败。\n"
        f"股票代码：{symbol}\n"
        f"日期区间：{start_date} - {end_date}\n"
        f"复权方式：{adjust_label}\n\n"
        f"AKShare 错误：{akshare_error}\n\n"
        f"东方财富直连错误：{eastmoney_error}\n\n"
        "可能原因：Hugging Face Space 当前运行在海外环境，访问国内行情源不稳定。"
    )


def fetch_stock_pool_data(
    symbols: List[str],
    start_date: str,
    end_date: str,
    adjust_label: str,
    progress=None
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    批量读取股票池行情。
    返回：
    1. 合并后的行情表
    2. 读取日志
    """
    rows = []
    logs = []

    total = len(symbols)

    for i, symbol in enumerate(symbols):
        if progress is not None:
            progress((i + 1) / total, desc=f"正在读取 {symbol}")

        try:
            df = fetch_ashare_daily(
                symbol=symbol,
                start_date=start_date,
                end_date=end_date,
                adjust_label=adjust_label
            )

            source = df.attrs.get("source", "Unknown")

            rows.append(df)

            logs.append({
                "股票代码": symbol,
                "状态": "成功",
                "数据源": source,
                "行数": len(df),
                "开始日期": str(df["date"].min().date()),
                "结束日期": str(df["date"].max().date()),
                "错误": ""
            })

        except Exception as e:
            logs.append({
                "股票代码": symbol,
                "状态": "失败",
                "数据源": "",
                "行数": 0,
                "开始日期": "",
                "结束日期": "",
                "错误": str(e)
            })

    if not rows:
        raise ValueError("股票池没有任何一只股票成功读取。请先用单股数据源检查测试 600519 或 000001。")

    panel = pd.concat(rows, axis=0, ignore_index=True)
    panel = panel.sort_values(["date", "symbol"]).reset_index(drop=True)

    log_df = pd.DataFrame(logs)

    return panel, log_df

# =========================
# 3. 因子工程
# =========================

def add_features_one_stock(g: pd.DataFrame) -> pd.DataFrame:
    g = g.sort_values("date").copy()

    g["daily_return"] = g["close"].pct_change()

    g["ret_5"] = g["close"].pct_change(5)
    g["ret_20"] = g["close"].pct_change(20)
    g["ret_60"] = g["close"].pct_change(60)

    g["volatility_20"] = g["daily_return"].rolling(20).std()
    g["volatility_60"] = g["daily_return"].rolling(60).std()

    ma_20 = g["close"].rolling(20).mean()
    ma_60 = g["close"].rolling(60).mean()

    g["ma_gap_20"] = g["close"] / ma_20 - 1
    g["ma_gap_60"] = g["close"] / ma_60 - 1

    volume_ma_20 = g["volume"].rolling(20).mean()
    g["volume_ratio_20"] = g["volume"] / volume_ma_20 - 1

    if "turnover" in g.columns:
        g["turnover_20"] = g["turnover"].rolling(20).mean()
    else:
        g["turnover_20"] = np.nan

    return g


def cross_section_zscore(s: pd.Series) -> pd.Series:
    """
    横截面去极值 + 标准化。
    """
    s = pd.to_numeric(s, errors="coerce")

    if s.notna().sum() < 3:
        return pd.Series(0.0, index=s.index)

    lower = s.quantile(0.05)
    upper = s.quantile(0.95)
    s = s.clip(lower=lower, upper=upper)

    mean = s.mean()
    std = s.std(ddof=0)

    if pd.isna(std) or std < 1e-12:
        return pd.Series(0.0, index=s.index)

    return (s - mean) / std


def build_factor_scores(panel: pd.DataFrame) -> pd.DataFrame:
    """
    构建横截面因子分数。

    当前是一个可解释的手工因子模型：
    1. 中期动量：ret_20, ret_60
    2. 短期反转：-ret_5
    3. 趋势强度：ma_gap_20, ma_gap_60
    4. 风险惩罚：-volatility_20
    5. 成交活跃度：volume_ratio_20, turnover_20

    这一步不是机器学习模型，是 rule-based factor score。
    """
    df = panel.groupby("symbol", group_keys=False).apply(add_features_one_stock)
    df = df.replace([np.inf, -np.inf], np.nan)

    required_features = [
        "ret_5",
        "ret_20",
        "ret_60",
        "volatility_20",
        "ma_gap_20",
        "ma_gap_60",
        "volume_ratio_20"
    ]

    df = df.dropna(subset=required_features).copy()

    factor_cols = [
        "ret_5",
        "ret_20",
        "ret_60",
        "volatility_20",
        "volatility_60",
        "ma_gap_20",
        "ma_gap_60",
        "volume_ratio_20",
        "turnover_20"
    ]

    for col in factor_cols:
        if col in df.columns:
            df[f"{col}_z"] = df.groupby("date")[col].transform(cross_section_zscore)

    # 因子权重。这里是研究原型，后续 V5 用机器学习替代。
    weights = {
        "ret_20_z": 0.25,
        "ret_60_z": 0.15,
        "ret_5_z": -0.10,
        "ma_gap_20_z": 0.15,
        "ma_gap_60_z": 0.10,
        "volatility_20_z": -0.15,
        "volume_ratio_20_z": 0.10,
        "turnover_20_z": 0.10
    }

    df["score"] = 0.0

    for col, weight in weights.items():
        if col in df.columns:
            df["score"] += weight * df[col].fillna(0.0)

    df = df.sort_values(["date", "score"], ascending=[True, False]).reset_index(drop=True)

    return df


# =========================
# 4. 组合回测
# =========================

def build_close_matrix(panel: pd.DataFrame) -> pd.DataFrame:
    close_matrix = panel.pivot_table(
        index="date",
        columns="symbol",
        values="close",
        aggfunc="last"
    )

    close_matrix = close_matrix.sort_index()
    close_matrix = close_matrix.ffill()

    return close_matrix


def run_topk_portfolio_backtest(
    panel: pd.DataFrame,
    score_df: pd.DataFrame,
    top_k: int,
    rebalance_freq: int,
    fee_rate: float
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Top-K 横截面组合回测。

    逻辑：
    1. 每隔 rebalance_freq 个交易日调仓一次；
    2. 调仓日根据当日因子 score 选择 Top-K；
    3. 当日收盘后产生目标持仓；
    4. 下一交易日执行；
    5. 等权持有；
    6. 按权重变化扣交易成本。
    """
    top_k = int(top_k)
    rebalance_freq = int(rebalance_freq)
    fee_rate = float(fee_rate)

    if top_k < 1:
        raise ValueError("Top-K 至少为 1。")

    if rebalance_freq < 1:
        raise ValueError("调仓频率至少为 1。")

    close_matrix = build_close_matrix(panel)

    daily_returns = close_matrix.pct_change(fill_method=None).fillna(0.0)

    score_pivot = score_df.pivot_table(
        index="date",
        columns="symbol",
        values="score",
        aggfunc="last"
    ).sort_index()

    common_dates = close_matrix.index.intersection(score_pivot.index)

    if len(common_dates) < 30:
        raise ValueError("可用于横截面回测的日期过少。")

    target_weights = pd.DataFrame(
        np.nan,
        index=close_matrix.index,
        columns=close_matrix.columns
    )

    holdings_records = []

    rebalance_dates = list(common_dates[::rebalance_freq])

    for dt in rebalance_dates:
        day_scores = score_pivot.loc[dt].dropna()

        if day_scores.empty:
            continue

        selected = day_scores.sort_values(ascending=False).head(top_k)

        if selected.empty:
            continue

        weight = 1.0 / len(selected)

        target_weights.loc[dt, :] = 0.0
        target_weights.loc[dt, selected.index] = weight

        for rank, (symbol, score) in enumerate(selected.items(), start=1):
            holdings_records.append({
                "rebalance_date": dt,
                "rank": rank,
                "symbol": symbol,
                "score": score,
                "target_weight": weight
            })

    if not holdings_records:
        raise ValueError("没有生成任何调仓持仓。请检查股票池、日期区间或 Top-K 参数。")

    target_weights = target_weights.ffill().fillna(0.0)

    # 当日收盘信号，下一交易日执行。
    positions = target_weights.shift(1).fillna(0.0)

    turnover = positions.diff().abs().sum(axis=1)
    turnover.iloc[0] = positions.iloc[0].abs().sum()

    strategy_return_before_cost = (positions * daily_returns).sum(axis=1)
    transaction_cost = turnover * fee_rate

    strategy_return = strategy_return_before_cost - transaction_cost

    benchmark_return = daily_returns.mean(axis=1)

    result = pd.DataFrame({
        "date": close_matrix.index,
        "strategy_return_before_cost": strategy_return_before_cost.values,
        "transaction_cost": transaction_cost.values,
        "strategy_return": strategy_return.values,
        "benchmark_return": benchmark_return.values,
        "turnover": turnover.values,
        "gross_exposure": positions.abs().sum(axis=1).values
    })

    result["strategy_nav"] = (1 + result["strategy_return"]).cumprod()
    result["benchmark_nav"] = (1 + result["benchmark_return"]).cumprod()
    result["excess_nav"] = result["strategy_nav"] / result["benchmark_nav"]
    result["drawdown"] = result["strategy_nav"] / result["strategy_nav"].cummax() - 1

    holdings = pd.DataFrame(holdings_records)
    holdings["rebalance_date"] = pd.to_datetime(holdings["rebalance_date"])

    latest_scores = score_df.sort_values(["date", "score"], ascending=[True, False]).copy()

    return result, holdings, latest_scores


def calculate_portfolio_performance(result: pd.DataFrame) -> Dict[str, str]:
    n = len(result)

    strategy_nav = result["strategy_nav"]
    benchmark_nav = result["benchmark_nav"]

    strategy_returns = result["strategy_return"]
    benchmark_returns = result["benchmark_return"]

    total_return = strategy_nav.iloc[-1] - 1
    benchmark_total_return = benchmark_nav.iloc[-1] - 1
    excess_return = total_return - benchmark_total_return

    annual_return = strategy_nav.iloc[-1] ** (TRADING_DAYS_PER_YEAR / n) - 1
    benchmark_annual_return = benchmark_nav.iloc[-1] ** (TRADING_DAYS_PER_YEAR / n) - 1

    annual_volatility = strategy_returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR)
    benchmark_annual_volatility = benchmark_returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR)

    if annual_volatility > 1e-12:
        sharpe = annual_return / annual_volatility
    else:
        sharpe = np.nan

    max_drawdown = calculate_max_drawdown(strategy_nav)

    win_rate = (strategy_returns > 0).mean()
    average_turnover = result["turnover"].mean()
    total_turnover = result["turnover"].sum()
    average_exposure = result["gross_exposure"].mean()

    return {
        "策略累计收益": f"{total_return:.2%}",
        "基准累计收益": f"{benchmark_total_return:.2%}",
        "超额收益": f"{excess_return:.2%}",
        "策略年化收益": f"{annual_return:.2%}",
        "基准年化收益": f"{benchmark_annual_return:.2%}",
        "策略年化波动率": f"{annual_volatility:.2%}",
        "基准年化波动率": f"{benchmark_annual_volatility:.2%}",
        "夏普比率": f"{sharpe:.3f}" if not np.isnan(sharpe) else "NaN",
        "最大回撤": f"{max_drawdown:.2%}",
        "日胜率": f"{win_rate:.2%}",
        "平均日换手": f"{average_turnover:.2%}",
        "总换手": f"{total_turnover:.2f}",
        "平均仓位暴露": f"{average_exposure:.2%}"
    }


# =========================
# 5. 图表
# =========================

def plot_nav(result: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(11, 5))

    ax.plot(result["date"], result["strategy_nav"], label="Strategy NAV")
    ax.plot(result["date"], result["benchmark_nav"], label="Equal Weight Benchmark NAV")
    ax.plot(result["date"], result["excess_nav"], label="Excess NAV")

    ax.set_title("Top-K Factor Portfolio Backtest")
    ax.set_xlabel("Date")
    ax.set_ylabel("Net Asset Value")
    ax.grid(True)
    ax.legend()

    fig.tight_layout()
    return fig


def plot_drawdown(result: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(11, 4))

    ax.plot(result["date"], result["drawdown"], label="Strategy Drawdown")

    ax.set_title("Strategy Drawdown")
    ax.set_xlabel("Date")
    ax.set_ylabel("Drawdown")
    ax.grid(True)
    ax.legend()

    fig.tight_layout()
    return fig


def prepare_latest_score_table(score_df: pd.DataFrame, n: int = 50) -> pd.DataFrame:
    latest_date = score_df["date"].max()

    table = score_df[score_df["date"] == latest_date].copy()
    table = table.sort_values("score", ascending=False).head(n)

    cols = [
        "date", "symbol", "score",
        "ret_5", "ret_20", "ret_60",
        "volatility_20", "ma_gap_20", "ma_gap_60",
        "volume_ratio_20", "turnover_20"
    ]

    cols = [c for c in cols if c in table.columns]
    table = table[cols]

    table["date"] = table["date"].dt.strftime("%Y-%m-%d")

    numeric_cols = [c for c in table.columns if c not in ["date", "symbol"]]

    for col in numeric_cols:
        table[col] = pd.to_numeric(table[col], errors="coerce").round(4)

    return table


def prepare_holdings_table(holdings: pd.DataFrame, n: int = 80) -> pd.DataFrame:
    table = holdings.copy()
    table = table.sort_values(["rebalance_date", "rank"], ascending=[False, True]).head(n)

    table["rebalance_date"] = table["rebalance_date"].dt.strftime("%Y-%m-%d")

    numeric_cols = ["score", "target_weight"]

    for col in numeric_cols:
        if col in table.columns:
            table[col] = pd.to_numeric(table[col], errors="coerce").round(4)

    return table


def prepare_daily_result_table(result: pd.DataFrame, n: int = 60) -> pd.DataFrame:
    table = result.tail(n).copy()
    table["date"] = pd.to_datetime(table["date"]).dt.strftime("%Y-%m-%d")

    numeric_cols = [
        "strategy_return_before_cost",
        "transaction_cost",
        "strategy_return",
        "benchmark_return",
        "turnover",
        "gross_exposure",
        "strategy_nav",
        "benchmark_nav",
        "excess_nav",
        "drawdown"
    ]

    for col in numeric_cols:
        table[col] = pd.to_numeric(table[col], errors="coerce").round(5)

    return table


# =========================
# 6. Gradio 执行函数
# =========================

def run_cross_section_factor_backtest(
    symbol_text: str,
    start_date: str,
    end_date: str,
    adjust_label: str,
    top_k: int,
    rebalance_freq: int,
    fee_rate: float,
    progress=gr.Progress(track_tqdm=False)
):
    try:
        validate_date_range(start_date, end_date)

        symbols = parse_symbol_list(symbol_text)

        if int(top_k) > len(symbols):
            raise ValueError(f"Top-K 不能大于股票池数量。当前股票池数量为 {len(symbols)}。")

        panel, data_log = fetch_stock_pool_data(
            symbols=symbols,
            start_date=start_date,
            end_date=end_date,
            adjust_label=adjust_label,
            progress=progress
        )

        if panel["symbol"].nunique() < 3:
            raise ValueError("成功读取的股票少于 3 只，横截面结果不稳定。")

        progress(0.75, desc="正在构造因子")
        score_df = build_factor_scores(panel)

        progress(0.85, desc="正在回测 Top-K 组合")
        result, holdings, latest_scores = run_topk_portfolio_backtest(
            panel=panel,
            score_df=score_df,
            top_k=int(top_k),
            rebalance_freq=int(rebalance_freq),
            fee_rate=float(fee_rate)
        )

        performance = calculate_portfolio_performance(result)

        summary = {
            "版本": "V4 横截面因子选股原型",
            "数据来源": "AKShare",
            "开始日期": str(pd.to_datetime(result["date"]).min().date()),
            "结束日期": str(pd.to_datetime(result["date"]).max().date()),
            "输入股票数量": int(len(symbols)),
            "成功读取股票数量": int(panel["symbol"].nunique()),
            "交易日数量": int(len(result)),
            "复权方式": adjust_label,
            "Top-K": int(top_k),
            "调仓频率": f"每 {int(rebalance_freq)} 个交易日",
            "单边交易费率": f"{float(fee_rate):.3%}",
            **performance,
            "说明": "该结果为研究原型输出，不构成投资建议。"
        }

        latest_score_table = prepare_latest_score_table(latest_scores, n=50)
        holdings_table = prepare_holdings_table(holdings, n=100)
        daily_table = prepare_daily_result_table(result, n=80)

        nav_fig = plot_nav(result)
        drawdown_fig = plot_drawdown(result)

        result_csv = save_csv(result)
        holdings_csv = save_csv(holdings)
        score_csv = save_csv(latest_scores)
        data_log_csv = save_csv(data_log)

        progress(1.0, desc="完成")

        return (
            summary,
            data_log,
            latest_score_table,
            holdings_table,
            daily_table,
            nav_fig,
            drawdown_fig,
            result_csv,
            holdings_csv,
            score_csv,
            data_log_csv
        )

    except Exception as e:
        print(traceback.format_exc())

        error_summary = {
            "状态": "失败",
            "错误": str(e),
            "排查建议": "检查股票代码、日期区间、AKShare 数据源、Top-K 和调仓频率参数。"
        }

        empty_df = pd.DataFrame()

        return (
            error_summary,
            empty_df,
            empty_df,
            empty_df,
            empty_df,
            None,
            None,
            None,
            None,
            None,
            None
        )


def check_single_stock_data(
    symbol: str,
    start_date: str,
    end_date: str,
    adjust_label: str
):
    try:
        df = fetch_ashare_daily(
            symbol=symbol,
            start_date=start_date,
            end_date=end_date,
            adjust_label=adjust_label
        )

        summary = {
            "状态": "成功",
            "股票代码": normalize_symbol(symbol),
            "数据行数": int(len(df)),
            "开始日期": str(df["date"].min().date()),
            "结束日期": str(df["date"].max().date()),
            "字段": list(df.columns)
        }

        table = df.tail(20).copy()
        table["date"] = table["date"].dt.strftime("%Y-%m-%d")

        numeric_cols = [c for c in table.columns if c not in ["date", "symbol"]]

        for col in numeric_cols:
            table[col] = pd.to_numeric(table[col], errors="coerce").round(4)

        return summary, table

    except Exception as e:
        return {
            "状态": "失败",
            "错误": str(e)
        }, pd.DataFrame()


# =========================
# 7. Gradio 页面
# =========================

DEFAULT_SYMBOLS = """000001,000333,000858,002415,300750,
600036,600276,600519,601318,601888"""


with gr.Blocks(title="A股横截面因子选股 Demo") as demo:
    gr.Markdown("# A股横截面因子选股 Demo")
    gr.Markdown(
        """
        当前版本为 V4：从单股择时升级为多股票横截面因子选股。  
        系统读取一组 A 股日线数据，构造因子分数，每隔若干交易日选择 Top-K 股票等权持有。  
        输出仅用于量化研究与工程演示，不构成投资建议。
        """
    )

    with gr.Tab("V4 横截面 Top-K 组合回测"):
        gr.Markdown(
            """
            输入股票池、日期区间和组合参数。  
            当前因子模型为手工打分模型：动量、短期反转、波动率、均线偏离、成交量活跃度。  
            下一版 V5 可以把这里替换成 LightGBM / PyTorch 机器学习模型。
            """
        )

        symbol_text = gr.Textbox(
            label="股票池代码",
            value=DEFAULT_SYMBOLS,
            lines=5,
            placeholder="用逗号或换行分隔，例如：000001,600519,300750"
        )

        with gr.Row():
            start_date = gr.Textbox(
                label="开始日期",
                value="20230101"
            )

            end_date = gr.Textbox(
                label="结束日期",
                value="20251231"
            )

            adjust_label = gr.Dropdown(
                label="复权方式",
                choices=["前复权", "后复权", "不复权"],
                value="前复权"
            )

        with gr.Row():
            top_k = gr.Slider(
                label="Top-K 持仓数量",
                minimum=1,
                maximum=10,
                step=1,
                value=3
            )

            rebalance_freq = gr.Slider(
                label="调仓频率：每 N 个交易日",
                minimum=1,
                maximum=30,
                step=1,
                value=5
            )

            fee_rate = gr.Slider(
                label="单边交易费率",
                minimum=0.0,
                maximum=0.01,
                step=0.0005,
                value=0.001
            )

        run_button = gr.Button("运行横截面组合回测")

        summary_output = gr.JSON(label="组合回测摘要")
        data_log_output = gr.Dataframe(label="数据读取日志")
        latest_score_output = gr.Dataframe(label="最近一个交易日因子分数")
        holdings_output = gr.Dataframe(label="最近调仓持仓记录")
        daily_result_output = gr.Dataframe(label="最近每日组合结果")

        nav_plot_output = gr.Plot(label="净值曲线")
        drawdown_plot_output = gr.Plot(label="回撤曲线")

        with gr.Row():
            result_file_output = gr.File(label="下载每日组合结果 CSV")
            holdings_file_output = gr.File(label="下载调仓持仓记录 CSV")

        with gr.Row():
            score_file_output = gr.File(label="下载完整因子分数 CSV")
            data_log_file_output = gr.File(label="下载数据读取日志 CSV")

        run_button.click(
            fn=run_cross_section_factor_backtest,
            inputs=[
                symbol_text,
                start_date,
                end_date,
                adjust_label,
                top_k,
                rebalance_freq,
                fee_rate
            ],
            outputs=[
                summary_output,
                data_log_output,
                latest_score_output,
                holdings_output,
                daily_result_output,
                nav_plot_output,
                drawdown_plot_output,
                result_file_output,
                holdings_file_output,
                score_file_output,
                data_log_file_output
            ]
        )

    with gr.Tab("单股数据源检查"):
        gr.Markdown("用于检查 AKShare 在当前 Space 环境下是否能正常返回 A 股日线数据。")

        with gr.Row():
            check_symbol = gr.Textbox(
                label="股票代码",
                value="600519"
            )

            check_start_date = gr.Textbox(
                label="开始日期",
                value="20240101"
            )

            check_end_date = gr.Textbox(
                label="结束日期",
                value="20241231"
            )

            check_adjust = gr.Dropdown(
                label="复权方式",
                choices=["前复权", "后复权", "不复权"],
                value="前复权"
            )

        check_button = gr.Button("检查数据")

        check_summary = gr.JSON(label="检查结果")
        check_table = gr.Dataframe(label="最近 20 行数据")

        check_button.click(
            fn=check_single_stock_data,
            inputs=[
                check_symbol,
                check_start_date,
                check_end_date,
                check_adjust
            ],
            outputs=[
                check_summary,
                check_table
            ]
        )

    with gr.Tab("项目说明"):
        gr.Markdown(
            """
            ## 当前版本：V4

            当前版本完成了从“单股择时”到“横截面选股”的升级。

            已实现：

            1. 多股票行情读取；
            2. 横截面因子构造；
            3. 因子横截面标准化；
            4. Top-K 股票组合；
            5. 固定频率调仓；
            6. 交易成本；
            7. 等权基准对比；
            8. 净值、回撤、持仓、因子分数和 CSV 下载。

            ## 当前因子

            当前使用的是手工因子打分模型：

            1. `ret_20`：20 日动量；
            2. `ret_60`：60 日动量；
            3. `ret_5`：5 日短期反转；
            4. `ma_gap_20`：20 日均线偏离；
            5. `ma_gap_60`：60 日均线偏离；
            6. `volatility_20`：20 日波动率惩罚；
            7. `volume_ratio_20`：成交量相对强度；
            8. `turnover_20`：换手率活跃度。

            ## 重要限制

            当前仍然不是实盘系统。

            尚未处理：

            1. 停牌和复牌；
            2. 涨跌停无法成交；
            3. ST 股票过滤；
            4. 退市股票造成的幸存者偏差；
            5. 指数成分历史变动；
            6. 行业中性化；
            7. 市值中性化；
            8. 滑点和冲击成本；
            9. 严格样本外滚动验证；
            10. 机器学习训练和模型仓库部署。

            ## 下一阶段：V5

            V5 建议加入机器学习：

            1. 构造未来 5 日或 10 日收益标签；
            2. 生成训练集、验证集、测试集；
            3. 用 LightGBM 或 PyTorch MLP 训练股票评分模型；
            4. 把模型保存到 Hugging Face Model repo；
            5. 当前 Space 从 Model repo 加载模型并做在线推理。
            """
        )


if __name__ == "__main__":
    demo.launch()