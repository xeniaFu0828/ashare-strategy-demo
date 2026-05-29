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
    if symbol is None:
        return "000001"

    symbol = str(symbol).strip().lower()
    symbol = symbol.replace("sh", "")
    symbol = symbol.replace("sz", "")
    symbol = symbol.replace(".sh", "")
    symbol = symbol.replace(".sz", "")
    symbol = symbol.zfill(6)

    if len(symbol) != 6 or not symbol.isdigit():
        raise ValueError("股票代码格式错误，请输入 6 位 A 股代码，例如 000001、600519。")

    return symbol


def normalize_date(date_text: str) -> str:
    if date_text is None or str(date_text).strip() == "":
        raise ValueError("日期不能为空。")

    text = str(date_text).strip()
    text = text.replace("-", "").replace("/", "")

    if len(text) != 8 or not text.isdigit():
        raise ValueError("日期格式错误，请使用 YYYYMMDD 或 YYYY-MM-DD，例如 20240101。")

    return text


def parse_date_to_timestamp(date_text: str) -> pd.Timestamp:
    return pd.to_datetime(normalize_date(date_text), format="%Y%m%d")


def validate_date_range(start_date: str, end_date: str):
    start_ts = parse_date_to_timestamp(start_date)
    end_ts = parse_date_to_timestamp(end_date)

    if start_ts >= end_ts:
        raise ValueError("开始日期必须早于结束日期。")

    if (end_ts - start_ts).days < 120:
        raise ValueError("日期区间太短，建议至少覆盖 120 个自然日。")


def calculate_max_drawdown(nav: pd.Series) -> float:
    running_max = nav.cummax()
    drawdown = nav / running_max - 1
    return float(drawdown.min())


def save_csv(df: pd.DataFrame) -> str:
    tmp = tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".csv",
        mode="w",
        encoding="utf-8-sig"
    )
    df.to_csv(tmp.name, index=False)
    return tmp.name


def parse_symbol_list(symbol_text: str) -> List[str]:
    if symbol_text is None or str(symbol_text).strip() == "":
        return ["000001", "600519", "300750", "600036", "000333"]

    text = str(symbol_text)
    text = text.replace("\n", ",")
    text = text.replace("，", ",")

    symbols = []
    for item in text.split(","):
        item = item.strip()
        if item:
            symbols.append(normalize_symbol(item))

    symbols = list(dict.fromkeys(symbols))
    return symbols


# =========================
# 2. AKShare 数据读取
# =========================

@lru_cache(maxsize=128)
def fetch_ashare_daily_cached(
    symbol: str,
    start_date: str,
    end_date: str,
    adjust: str
) -> pd.DataFrame:
    import akshare as ak

    symbol = normalize_symbol(symbol)
    start_date = normalize_date(start_date)
    end_date = normalize_date(end_date)

    df = ak.stock_zh_a_hist(
        symbol=symbol,
        period="daily",
        start_date=start_date,
        end_date=end_date,
        adjust=adjust
    )

    if df is None or df.empty:
        raise ValueError(
            f"AKShare 没有返回 {symbol} 的行情数据。可能是代码错误、日期区间无数据，或数据源暂时不可用。"
        )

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
            f"行情字段缺失：{missing_cols}。当前字段为：{list(df.columns)}"
        )

    if "symbol" not in df.columns:
        df["symbol"] = symbol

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
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.sort_values("date").reset_index(drop=True)
    df = df.dropna(subset=["open", "high", "low", "close"])

    if len(df) < 30:
        raise ValueError(f"{symbol} 返回数据过少，仅 {len(df)} 行。")

    return df


def fetch_ashare_daily(
    symbol: str,
    start_date: str,
    end_date: str,
    adjust_label: str
) -> pd.DataFrame:
    validate_date_range(start_date, end_date)

    adjust_map = {
        "前复权": "qfq",
        "后复权": "hfq",
        "不复权": ""
    }

    adjust = adjust_map.get(adjust_label, "qfq")

    df = fetch_ashare_daily_cached(
        normalize_symbol(symbol),
        normalize_date(start_date),
        normalize_date(end_date),
        adjust
    ).copy()

    return df


def check_akshare_status(symbol: str, start_date: str, end_date: str, adjust_label: str):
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

        display_df = df.tail(10).copy()
        display_df["date"] = display_df["date"].dt.strftime("%Y-%m-%d")

        return summary, display_df

    except Exception as e:
        return {
            "状态": "失败",
            "错误": str(e),
            "建议": "检查代码、日期区间、网络，或稍后重试。"
        }, pd.DataFrame()


# =========================
# 3. 策略逻辑
# =========================

def calculate_strategy(
    df: pd.DataFrame,
    strategy_type: str,
    short_window: int,
    long_window: int,
    threshold: float,
    fee_rate: float
) -> pd.DataFrame:
    df = df.copy()

    short_window = int(short_window)
    long_window = int(long_window)

    if short_window >= long_window:
        raise ValueError("短均线窗口必须小于长均线窗口。")

    if len(df) <= long_window + 5:
        raise ValueError(
            f"数据长度不足。当前只有 {len(df)} 行，长均线窗口为 {long_window}。"
        )

    df["daily_return"] = df["close"].pct_change().fillna(0)

    df["short_ma"] = df["close"].rolling(short_window).mean()
    df["long_ma"] = df["close"].rolling(long_window).mean()

    if strategy_type == "单均线突破":
        df["signal"] = np.where(
            df["close"] > df["long_ma"] * (1 + threshold),
            1,
            0
        )
    elif strategy_type == "双均线趋势":
        df["signal"] = np.where(
            df["short_ma"] > df["long_ma"] * (1 + threshold),
            1,
            0
        )
    else:
        raise ValueError(f"未知策略类型：{strategy_type}")

    df["signal"] = df["signal"].fillna(0)

    # 避免未来函数：当天信号，下一交易日执行。
    df["position"] = df["signal"].shift(1).fillna(0)

    df["trade"] = df["position"].diff().abs().fillna(df["position"].abs())
    df["fee"] = df["trade"] * fee_rate

    df["strategy_return_before_fee"] = df["position"] * df["daily_return"]
    df["strategy_return"] = df["strategy_return_before_fee"] - df["fee"]

    df["benchmark_nav"] = (1 + df["daily_return"]).cumprod()
    df["strategy_nav"] = (1 + df["strategy_return"]).cumprod()

    df["drawdown"] = df["strategy_nav"] / df["strategy_nav"].cummax() - 1

    df["buy_marker"] = np.where(df["trade"] > 0, df["position"], np.nan)
    df["sell_marker"] = np.where((df["trade"] > 0) & (df["position"] == 0), df["close"], np.nan)

    return df


def calculate_trade_statistics(df: pd.DataFrame) -> Dict[str, str]:
    trade_count = int((df["trade"] > 0).sum())
    buy_count = int(((df["trade"] > 0) & (df["position"] == 1)).sum())
    sell_count = int(((df["trade"] > 0) & (df["position"] == 0)).sum())

    last_signal = int(df["signal"].iloc[-1])
    last_position = int(df["position"].iloc[-1])

    if last_signal == 1:
        last_signal_text = "看多"
    else:
        last_signal_text = "空仓"

    if last_position == 1:
        last_position_text = "持仓"
    else:
        last_position_text = "空仓"

    return {
        "交易次数": str(trade_count),
        "买入次数": str(buy_count),
        "卖出次数": str(sell_count),
        "最后信号": last_signal_text,
        "最后仓位": last_position_text
    }


def calculate_performance(df: pd.DataFrame) -> Dict[str, str]:
    n = len(df)

    strategy_returns = df["strategy_return"].dropna()
    benchmark_returns = df["daily_return"].dropna()

    strategy_nav = df["strategy_nav"]
    benchmark_nav = df["benchmark_nav"]

    strategy_total_return = strategy_nav.iloc[-1] - 1
    benchmark_total_return = benchmark_nav.iloc[-1] - 1
    excess_return = strategy_total_return - benchmark_total_return

    strategy_annual_return = strategy_nav.iloc[-1] ** (TRADING_DAYS_PER_YEAR / n) - 1
    benchmark_annual_return = benchmark_nav.iloc[-1] ** (TRADING_DAYS_PER_YEAR / n) - 1

    strategy_annual_volatility = strategy_returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR)
    benchmark_annual_volatility = benchmark_returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR)

    if strategy_annual_volatility > 1e-12:
        sharpe = strategy_annual_return / strategy_annual_volatility
    else:
        sharpe = np.nan

    max_drawdown = calculate_max_drawdown(strategy_nav)

    daily_win_rate = (strategy_returns > 0).mean()
    average_position = df["position"].mean()
    total_turnover = df["trade"].sum()

    performance = {
        "策略累计收益": f"{strategy_total_return:.2%}",
        "基准累计收益": f"{benchmark_total_return:.2%}",
        "超额收益": f"{excess_return:.2%}",
        "策略年化收益": f"{strategy_annual_return:.2%}",
        "基准年化收益": f"{benchmark_annual_return:.2%}",
        "策略年化波动率": f"{strategy_annual_volatility:.2%}",
        "基准年化波动率": f"{benchmark_annual_volatility:.2%}",
        "夏普比率": f"{sharpe:.3f}" if not np.isnan(sharpe) else "NaN",
        "最大回撤": f"{max_drawdown:.2%}",
        "日胜率": f"{daily_win_rate:.2%}",
        "平均仓位": f"{average_position:.2%}",
        "总换手": f"{total_turnover:.2f}"
    }

    performance.update(calculate_trade_statistics(df))

    return performance


# =========================
# 4. 图表和表格
# =========================

def plot_backtest(df: pd.DataFrame, symbol: str, strategy_type: str):
    fig, ax = plt.subplots(figsize=(11, 5))

    ax.plot(
        df["date"],
        df["benchmark_nav"],
        label="Benchmark NAV"
    )

    ax.plot(
        df["date"],
        df["strategy_nav"],
        label="Strategy NAV"
    )

    buy_points = df[(df["trade"] > 0) & (df["position"] == 1)]
    sell_points = df[(df["trade"] > 0) & (df["position"] == 0)]

    if not buy_points.empty:
        ax.scatter(
            buy_points["date"],
            buy_points["strategy_nav"],
            marker="^",
            label="Buy"
        )

    if not sell_points.empty:
        ax.scatter(
            sell_points["date"],
            sell_points["strategy_nav"],
            marker="v",
            label="Sell"
        )

    ax.set_title(f"{symbol} - {strategy_type}")
    ax.set_xlabel("Date")
    ax.set_ylabel("Net Asset Value")
    ax.grid(True)
    ax.legend()

    return fig


def plot_price_signal(df: pd.DataFrame, symbol: str, strategy_type: str):
    fig, ax = plt.subplots(figsize=(11, 5))

    ax.plot(df["date"], df["close"], label="Close")
    ax.plot(df["date"], df["short_ma"], label="Short MA")
    ax.plot(df["date"], df["long_ma"], label="Long MA")

    buy_points = df[(df["trade"] > 0) & (df["position"] == 1)]
    sell_points = df[(df["trade"] > 0) & (df["position"] == 0)]

    if not buy_points.empty:
        ax.scatter(
            buy_points["date"],
            buy_points["close"],
            marker="^",
            label="Buy"
        )

    if not sell_points.empty:
        ax.scatter(
            sell_points["date"],
            sell_points["close"],
            marker="v",
            label="Sell"
        )

    ax.set_title(f"{symbol} Price and Signals - {strategy_type}")
    ax.set_xlabel("Date")
    ax.set_ylabel("Price")
    ax.grid(True)
    ax.legend()

    return fig


def prepare_display_table(df: pd.DataFrame, n: int = 40) -> pd.DataFrame:
    display_df = df.tail(n).copy()

    display_df["date"] = display_df["date"].dt.strftime("%Y-%m-%d")

    cols = [
        "date",
        "symbol",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "short_ma",
        "long_ma",
        "signal",
        "position",
        "daily_return",
        "strategy_return",
        "benchmark_nav",
        "strategy_nav",
        "drawdown",
        "trade",
        "fee"
    ]

    existing_cols = [col for col in cols if col in display_df.columns]
    display_df = display_df[existing_cols]

    numeric_cols = [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "short_ma",
        "long_ma",
        "daily_return",
        "strategy_return",
        "benchmark_nav",
        "strategy_nav",
        "drawdown",
        "trade",
        "fee"
    ]

    for col in numeric_cols:
        if col in display_df.columns:
            display_df[col] = display_df[col].round(4)

    return display_df


# =========================
# 5. 单股真实回测
# =========================

def run_real_stock_backtest(
    symbol: str,
    start_date: str,
    end_date: str,
    adjust_label: str,
    strategy_type: str,
    short_window: int,
    long_window: int,
    threshold: float,
    fee_rate: float
):
    try:
        symbol = normalize_symbol(symbol)

        raw_df = fetch_ashare_daily(
            symbol=symbol,
            start_date=start_date,
            end_date=end_date,
            adjust_label=adjust_label
        )

        result_df = calculate_strategy(
            df=raw_df,
            strategy_type=strategy_type,
            short_window=int(short_window),
            long_window=int(long_window),
            threshold=float(threshold),
            fee_rate=float(fee_rate)
        )

        performance = calculate_performance(result_df)

        summary = {
            "股票代码": symbol,
            "数据来源": "AKShare",
            "开始日期": str(result_df["date"].min().date()),
            "结束日期": str(result_df["date"].max().date()),
            "交易日数量": int(len(result_df)),
            "复权方式": adjust_label,
            "策略类型": strategy_type,
            "短均线窗口": int(short_window),
            "长均线窗口": int(long_window),
            "信号阈值": f"{threshold:.2%}",
            "单边交易费率": f"{fee_rate:.3%}",
            **performance,
            "说明": "结果仅用于技术研究，不构成投资建议。"
        }

        table = prepare_display_table(result_df, n=40)
        nav_fig = plot_backtest(result_df, symbol, strategy_type)
        signal_fig = plot_price_signal(result_df, symbol, strategy_type)
        csv_path = save_csv(result_df)

        return summary, table, nav_fig, signal_fig, csv_path

    except Exception as e:
        print(traceback.format_exc())
        error_summary = {
            "错误": str(e),
            "排查建议": "检查股票代码、日期区间、网络连接、AKShare 数据源，或稍后重试。"
        }
        return error_summary, pd.DataFrame(), None, None, None


# =========================
# 6. 股票池扫描
# =========================

def scan_stock_pool(
    symbol_text: str,
    start_date: str,
    end_date: str,
    adjust_label: str,
    strategy_type: str,
    short_window: int,
    long_window: int,
    threshold: float,
    fee_rate: float,
    top_n: int,
    progress=gr.Progress(track_tqdm=False)
):
    rows = []

    try:
        symbols = parse_symbol_list(symbol_text)
        validate_date_range(start_date, end_date)

        if int(short_window) >= int(long_window):
            raise ValueError("短均线窗口必须小于长均线窗口。")

        total = len(symbols)

        for i, symbol in enumerate(symbols):
            progress((i + 1) / total, desc=f"正在处理 {symbol}")

            try:
                raw_df = fetch_ashare_daily(
                    symbol=symbol,
                    start_date=start_date,
                    end_date=end_date,
                    adjust_label=adjust_label
                )

                result_df = calculate_strategy(
                    df=raw_df,
                    strategy_type=strategy_type,
                    short_window=int(short_window),
                    long_window=int(long_window),
                    threshold=float(threshold),
                    fee_rate=float(fee_rate)
                )

                strategy_returns = result_df["strategy_return"].dropna()
                strategy_nav = result_df["strategy_nav"]
                benchmark_nav = result_df["benchmark_nav"]

                total_return = strategy_nav.iloc[-1] - 1
                benchmark_return = benchmark_nav.iloc[-1] - 1
                excess_return = total_return - benchmark_return

                annual_return = strategy_nav.iloc[-1] ** (TRADING_DAYS_PER_YEAR / len(result_df)) - 1
                annual_volatility = strategy_returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR)

                if annual_volatility > 1e-12:
                    sharpe = annual_return / annual_volatility
                else:
                    sharpe = np.nan

                max_dd = calculate_max_drawdown(strategy_nav)

                rows.append({
                    "股票代码": symbol,
                    "状态": "成功",
                    "交易日数量": len(result_df),
                    "策略累计收益%": total_return * 100,
                    "基准累计收益%": benchmark_return * 100,
                    "超额收益%": excess_return * 100,
                    "策略年化收益%": annual_return * 100,
                    "策略年化波动率%": annual_volatility * 100,
                    "夏普比率": sharpe,
                    "最大回撤%": max_dd * 100,
                    "平均仓位%": result_df["position"].mean() * 100,
                    "总换手": result_df["trade"].sum(),
                    "最后信号": "看多" if int(result_df["signal"].iloc[-1]) == 1 else "空仓",
                    "最后仓位": "持仓" if int(result_df["position"].iloc[-1]) == 1 else "空仓",
                    "错误": ""
                })

            except Exception as inner_e:
                rows.append({
                    "股票代码": symbol,
                    "状态": "失败",
                    "错误": str(inner_e)
                })

        output = pd.DataFrame(rows)

        if "夏普比率" in output.columns:
            output = output.sort_values(
                by=["夏普比率", "策略累计收益%"],
                ascending=False,
                na_position="last"
            )

        output = output.head(int(top_n))

        numeric_cols = [
            "策略累计收益%",
            "基准累计收益%",
            "超额收益%",
            "策略年化收益%",
            "策略年化波动率%",
            "夏普比率",
            "最大回撤%",
            "平均仓位%",
            "总换手"
        ]

        for col in numeric_cols:
            if col in output.columns:
                output[col] = pd.to_numeric(output[col], errors="coerce").round(3)

        csv_path = save_csv(output)

        return output, csv_path

    except Exception as e:
        output = pd.DataFrame([
            {
                "状态": "失败",
                "错误": str(e),
                "排查建议": "检查股票池、日期、参数设置。"
            }
        ])
        return output, None


# =========================
# 7. 模拟数据回测
# =========================

def generate_mock_price_data(
    symbol: str,
    n_days: int,
    start_price: float,
    annual_drift: float,
    annual_volatility: float,
    seed: int
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    dates = pd.date_range(
        start="2023-01-01",
        periods=int(n_days),
        freq="B"
    )

    daily_drift = annual_drift / TRADING_DAYS_PER_YEAR
    daily_volatility = annual_volatility / np.sqrt(TRADING_DAYS_PER_YEAR)

    daily_returns = rng.normal(
        loc=daily_drift,
        scale=daily_volatility,
        size=int(n_days)
    )

    close = float(start_price) * np.cumprod(1 + daily_returns)

    df = pd.DataFrame({
        "date": dates,
        "symbol": normalize_symbol(symbol),
        "open": close,
        "high": close,
        "low": close,
        "close": close,
        "volume": np.nan
    })

    return df


def run_mock_backtest(
    symbol: str,
    n_days: int,
    start_price: float,
    annual_drift: float,
    annual_volatility: float,
    strategy_type: str,
    short_window: int,
    long_window: int,
    threshold: float,
    fee_rate: float,
    seed: int
):
    try:
        symbol = normalize_symbol(symbol)

        raw_df = generate_mock_price_data(
            symbol=symbol,
            n_days=int(n_days),
            start_price=float(start_price),
            annual_drift=float(annual_drift),
            annual_volatility=float(annual_volatility),
            seed=int(seed)
        )

        result_df = calculate_strategy(
            df=raw_df,
            strategy_type=strategy_type,
            short_window=int(short_window),
            long_window=int(long_window),
            threshold=float(threshold),
            fee_rate=float(fee_rate)
        )

        performance = calculate_performance(result_df)

        summary = {
            "股票代码": symbol,
            "数据来源": "模拟数据",
            "交易日数量": int(len(result_df)),
            "策略类型": strategy_type,
            "短均线窗口": int(short_window),
            "长均线窗口": int(long_window),
            "信号阈值": f"{threshold:.2%}",
            "单边交易费率": f"{fee_rate:.3%}",
            **performance,
            "说明": "模拟结果只用于测试程序结构。"
        }

        table = prepare_display_table(result_df, n=40)
        nav_fig = plot_backtest(result_df, symbol, strategy_type)
        signal_fig = plot_price_signal(result_df, symbol, strategy_type)
        csv_path = save_csv(result_df)

        return summary, table, nav_fig, signal_fig, csv_path

    except Exception as e:
        print(traceback.format_exc())
        return {"错误": str(e)}, pd.DataFrame(), None, None, None


# =========================
# 8. Gradio 页面
# =========================

with gr.Blocks(title="A股策略模型 Demo") as demo:
    gr.Markdown("# A股策略模型 Demo")
    gr.Markdown(
        """
        当前版本为 V3.1：真实 A 股行情回测、股票池扫描、信号图、结果下载和数据源状态检查。  
        页面输出仅用于策略研究与工程演示，不构成投资建议。
        """
    )

    with gr.Tab("真实 A 股单股回测"):
        with gr.Row():
            real_symbol = gr.Textbox(
                label="股票代码",
                value="600519",
                placeholder="例如：000001、600519、300750"
            )

            real_start_date = gr.Textbox(
                label="开始日期",
                value="20230101",
                placeholder="例如：20230101"
            )

            real_end_date = gr.Textbox(
                label="结束日期",
                value="20251231",
                placeholder="例如：20251231"
            )

            real_adjust = gr.Dropdown(
                label="复权方式",
                choices=["前复权", "后复权", "不复权"],
                value="前复权"
            )

        with gr.Row():
            real_strategy_type = gr.Dropdown(
                label="策略类型",
                choices=["单均线突破", "双均线趋势"],
                value="双均线趋势"
            )

            real_short_window = gr.Slider(
                label="短均线窗口",
                minimum=3,
                maximum=60,
                step=1,
                value=10
            )

            real_long_window = gr.Slider(
                label="长均线窗口",
                minimum=10,
                maximum=180,
                step=1,
                value=60
            )

        with gr.Row():
            real_threshold = gr.Slider(
                label="信号阈值",
                minimum=0.0,
                maximum=0.10,
                step=0.005,
                value=0.01
            )

            real_fee_rate = gr.Slider(
                label="单边交易费率",
                minimum=0.0,
                maximum=0.01,
                step=0.0005,
                value=0.001
            )

        real_run_button = gr.Button("运行真实行情回测")

        real_summary = gr.JSON(label="回测摘要")
        real_table = gr.Dataframe(label="最近 40 个交易日")
        real_nav_plot = gr.Plot(label="净值曲线")
        real_signal_plot = gr.Plot(label="价格与信号")
        real_file = gr.File(label="下载完整回测结果 CSV")

        real_run_button.click(
            fn=run_real_stock_backtest,
            inputs=[
                real_symbol,
                real_start_date,
                real_end_date,
                real_adjust,
                real_strategy_type,
                real_short_window,
                real_long_window,
                real_threshold,
                real_fee_rate
            ],
            outputs=[
                real_summary,
                real_table,
                real_nav_plot,
                real_signal_plot,
                real_file
            ]
        )

    with gr.Tab("股票池快速扫描"):
        gr.Markdown("输入多个股票代码，系统会逐只回测并按夏普比率和收益排序。免费 Space 建议一次不超过 10 只。")

        pool_symbols = gr.Textbox(
            label="股票池代码",
            value="000001,600519,300750,600036,000333",
            lines=4,
            placeholder="用逗号或换行分隔，例如：000001,600519,300750"
        )

        with gr.Row():
            pool_start_date = gr.Textbox(
                label="开始日期",
                value="20230101"
            )

            pool_end_date = gr.Textbox(
                label="结束日期",
                value="20251231"
            )

            pool_adjust = gr.Dropdown(
                label="复权方式",
                choices=["前复权", "后复权", "不复权"],
                value="前复权"
            )

        with gr.Row():
            pool_strategy_type = gr.Dropdown(
                label="策略类型",
                choices=["单均线突破", "双均线趋势"],
                value="双均线趋势"
            )

            pool_short_window = gr.Slider(
                label="短均线窗口",
                minimum=3,
                maximum=60,
                step=1,
                value=10
            )

            pool_long_window = gr.Slider(
                label="长均线窗口",
                minimum=10,
                maximum=180,
                step=1,
                value=60
            )

        with gr.Row():
            pool_threshold = gr.Slider(
                label="信号阈值",
                minimum=0.0,
                maximum=0.10,
                step=0.005,
                value=0.01
            )

            pool_fee_rate = gr.Slider(
                label="单边交易费率",
                minimum=0.0,
                maximum=0.01,
                step=0.0005,
                value=0.001
            )

            pool_top_n = gr.Slider(
                label="展示前 N 只",
                minimum=1,
                maximum=20,
                step=1,
                value=10
            )

        pool_run_button = gr.Button("开始扫描股票池")

        pool_output = gr.Dataframe(label="股票池扫描结果")
        pool_file = gr.File(label="下载股票池扫描结果 CSV")

        pool_run_button.click(
            fn=scan_stock_pool,
            inputs=[
                pool_symbols,
                pool_start_date,
                pool_end_date,
                pool_adjust,
                pool_strategy_type,
                pool_short_window,
                pool_long_window,
                pool_threshold,
                pool_fee_rate,
                pool_top_n
            ],
            outputs=[
                pool_output,
                pool_file
            ]
        )

    with gr.Tab("数据源状态检查"):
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

        check_button = gr.Button("检查数据源")

        check_summary = gr.JSON(label="检查结果")
        check_table = gr.Dataframe(label="最近 10 行数据")

        check_button.click(
            fn=check_akshare_status,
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

    with gr.Tab("模拟数据测试"):
        with gr.Row():
            mock_symbol = gr.Textbox(
                label="股票代码",
                value="000001"
            )

            mock_n_days = gr.Slider(
                label="模拟交易日数量",
                minimum=120,
                maximum=1000,
                step=20,
                value=500
            )

            mock_start_price = gr.Slider(
                label="初始价格",
                minimum=10,
                maximum=500,
                step=1,
                value=100
            )

        with gr.Row():
            mock_annual_drift = gr.Slider(
                label="年化漂移",
                minimum=-0.30,
                maximum=0.50,
                step=0.01,
                value=0.08
            )

            mock_annual_volatility = gr.Slider(
                label="年化波动率",
                minimum=0.05,
                maximum=0.80,
                step=0.01,
                value=0.25
            )

        with gr.Row():
            mock_strategy_type = gr.Dropdown(
                label="策略类型",
                choices=["单均线突破", "双均线趋势"],
                value="双均线趋势"
            )

            mock_short_window = gr.Slider(
                label="短均线窗口",
                minimum=3,
                maximum=60,
                step=1,
                value=10
            )

            mock_long_window = gr.Slider(
                label="长均线窗口",
                minimum=10,
                maximum=180,
                step=1,
                value=60
            )

        with gr.Row():
            mock_threshold = gr.Slider(
                label="信号阈值",
                minimum=0.0,
                maximum=0.10,
                step=0.005,
                value=0.01
            )

            mock_fee_rate = gr.Slider(
                label="单边交易费率",
                minimum=0.0,
                maximum=0.01,
                step=0.0005,
                value=0.001
            )

            mock_seed = gr.Slider(
                label="随机种子",
                minimum=1,
                maximum=9999,
                step=1,
                value=42
            )

        mock_run_button = gr.Button("运行模拟回测")

        mock_summary = gr.JSON(label="回测摘要")
        mock_table = gr.Dataframe(label="最近 40 个交易日")
        mock_nav_plot = gr.Plot(label="净值曲线")
        mock_signal_plot = gr.Plot(label="价格与信号")
        mock_file = gr.File(label="下载完整回测结果 CSV")

        mock_run_button.click(
            fn=run_mock_backtest,
            inputs=[
                mock_symbol,
                mock_n_days,
                mock_start_price,
                mock_annual_drift,
                mock_annual_volatility,
                mock_strategy_type,
                mock_short_window,
                mock_long_window,
                mock_threshold,
                mock_fee_rate,
                mock_seed
            ],
            outputs=[
                mock_summary,
                mock_table,
                mock_nav_plot,
                mock_signal_plot,
                mock_file
            ]
        )

    with gr.Tab("项目说明"):
        gr.Markdown(
            """
            ## 当前版本：V3.1

            已完成：

            1. 真实 A 股单股回测；
            2. 股票池快速扫描；
            3. AKShare 数据源状态检查；
            4. 均线策略信号；
            5. 交易成本；
            6. 净值曲线；
            7. 价格与买卖信号图；
            8. CSV 结果下载。

            ## 当前限制

            当前仍然是研究原型，不是实盘系统。

            尚未处理：

            1. 停牌；
            2. 涨跌停无法成交；
            3. ST 股票过滤；
            4. 退市股票造成的幸存者偏差；
            5. 指数成分历史变动；
            6. 行业中性；
            7. 滑点和冲击成本；
            8. 样本外滚动验证；
            9. 机器学习横截面选股。

            ## 下一阶段：V4

            下一阶段应从“单股择时”升级为“横截面选股”：

            1. 多股票批量读取；
            2. 构造动量、反转、波动率、成交量、均线偏离等因子；
            3. 构造未来 5 日或 10 日收益标签；
            4. 用 LightGBM 或 PyTorch MLP 训练股票评分模型；
            5. 输出每日 Top-K 股票组合；
            6. 做组合净值回测。
            """
        )


if __name__ == "__main__":
    demo.launch()