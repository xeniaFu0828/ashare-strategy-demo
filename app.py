import tempfile
import traceback
from functools import lru_cache
from typing import Dict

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

    支持输入：
    600519
    000001
    sh600519
    sz000001
    600519.SH
    000001.SZ
    """
    if symbol is None:
        return "600519"

    symbol = str(symbol).strip().lower()
    symbol = symbol.replace(".sh", "")
    symbol = symbol.replace(".sz", "")
    symbol = symbol.replace("sh", "")
    symbol = symbol.replace("sz", "")
    symbol = symbol.zfill(6)

    if len(symbol) != 6 or not symbol.isdigit():
        raise ValueError("股票代码格式错误，请输入 6 位 A 股代码，例如 600519、000001、300750。")

    return symbol


def to_akshare_daily_symbol(symbol: str) -> str:
    """
    stock_zh_a_daily 需要 sh600519 / sz000001 这种格式。
    """
    symbol = normalize_symbol(symbol)

    if symbol.startswith(("5", "6", "9")):
        return f"sh{symbol}"

    return f"sz{symbol}"


def normalize_date(date_text: str) -> str:
    """
    日期统一为 YYYYMMDD。
    支持：
    20240101
    2024-01-01
    2024/01/01
    """
    if date_text is None or str(date_text).strip() == "":
        raise ValueError("日期不能为空。")

    text = str(date_text).strip()
    text = text.replace("-", "")
    text = text.replace("/", "")

    if len(text) != 8 or not text.isdigit():
        raise ValueError("日期格式错误，请使用 YYYYMMDD 或 YYYY-MM-DD，例如 20240101。")

    return text


def validate_date_range(start_date: str, end_date: str):
    start = pd.to_datetime(normalize_date(start_date), format="%Y%m%d")
    end = pd.to_datetime(normalize_date(end_date), format="%Y%m%d")

    if start >= end:
        raise ValueError("开始日期必须早于结束日期。")

    if (end - start).days < 120:
        raise ValueError("日期区间太短，建议至少覆盖 120 个自然日。")


def calculate_max_drawdown(nav: pd.Series) -> float:
    running_max = nav.cummax()
    drawdown = nav / running_max - 1
    return float(drawdown.min())


def save_csv(df: pd.DataFrame) -> str:
    tmp = tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".csv"
    )
    tmp.close()

    df.to_csv(
        tmp.name,
        index=False,
        encoding="utf-8-sig"
    )

    return tmp.name


def map_adjust_label(adjust_label: str) -> str:
    """
    AKShare 复权参数。
    """
    if adjust_label == "前复权":
        return "qfq"

    if adjust_label == "后复权":
        return "hfq"

    return ""


# =========================
# 2. 环境诊断
# =========================

def environment_diagnosis():
    import sys
    import time
    import platform

    result = {
        "python_version": sys.version,
        "platform": platform.platform(),
    }

    try:
        import pandas as pd
        result["pandas_version"] = pd.__version__
    except Exception as e:
        result["pandas_error"] = str(e)

    try:
        import numpy as np
        result["numpy_version"] = np.__version__
    except Exception as e:
        result["numpy_error"] = str(e)

    try:
        import gradio as gr
        result["gradio_version"] = gr.__version__
    except Exception as e:
        result["gradio_error"] = str(e)

    try:
        import akshare as ak
        result["akshare_version"] = ak.__version__
    except Exception as e:
        result["akshare_error"] = str(e)

    try:
        import requests
        result["requests_version"] = requests.__version__
    except Exception as e:
        result["requests_error"] = str(e)
        return result

    def test_url(name: str, url: str):
        try:
            import requests

            start_time = time.time()

            response = requests.get(
                url,
                timeout=15,
                headers={
                    "User-Agent": (
                        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                        "AppleWebKit/537.36 (KHTML, like Gecko) "
                        "Chrome/124.0 Safari/537.36"
                    )
                }
            )

            elapsed = time.time() - start_time

            result[name] = {
                "ok": True,
                "status_code": response.status_code,
                "elapsed_seconds": round(elapsed, 3),
                "content_preview": response.text[:200]
            }

        except Exception as e:
            result[name] = {
                "ok": False,
                "error_type": type(e).__name__,
                "error": str(e)
            }

    test_url(
        name="test_huggingface_network",
        url="https://huggingface.co"
    )

    test_url(
        name="test_eastmoney_base",
        url="https://push2his.eastmoney.com"
    )

    test_url(
        name="test_sina_base",
        url="https://finance.sina.com.cn"
    )

    return result


# =========================
# 3. AKShare 数据读取：使用 stock_zh_a_daily
# =========================

def standardize_daily_dataframe(
    df: pd.DataFrame,
    symbol: str
) -> pd.DataFrame:
    """
    统一 AKShare stock_zh_a_daily 返回字段。
    """
    symbol = normalize_symbol(symbol)

    if df is None or df.empty:
        raise ValueError(f"{symbol} 返回空数据。")

    df = df.copy()

    rename_map = {
        "date": "date",
        "open": "open",
        "high": "high",
        "low": "low",
        "close": "close",
        "volume": "volume",
        "amount": "amount",
        "outstanding_share": "outstanding_share",
        "turnover": "turnover",
    }

    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    required_cols = ["date", "open", "high", "low", "close"]
    missing_cols = [col for col in required_cols if col not in df.columns]

    if missing_cols:
        raise ValueError(
            f"AKShare stock_zh_a_daily 字段缺失：{missing_cols}。当前字段为：{list(df.columns)}"
        )

    if "volume" not in df.columns:
        df["volume"] = np.nan

    if "amount" not in df.columns:
        df["amount"] = np.nan

    if "turnover" not in df.columns:
        df["turnover"] = np.nan

    df["symbol"] = symbol
    df["date"] = pd.to_datetime(df["date"])

    numeric_cols = [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "amount",
        "outstanding_share",
        "turnover",
    ]

    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.sort_values("date").reset_index(drop=True)
    df = df.dropna(subset=["open", "high", "low", "close"])

    if len(df) < 60:
        raise ValueError(f"{symbol} 可用数据过少，仅 {len(df)} 行。")

    return df


@lru_cache(maxsize=64)
def fetch_akshare_daily_cached(
    symbol: str,
    start_date: str,
    end_date: str,
    adjust: str
) -> pd.DataFrame:
    """
    只使用 ak.stock_zh_a_daily。

    你的旧日志显示 stock_zh_a_hist 在 Hugging Face Space 中被远端断开。
    所以这里完全绕开 stock_zh_a_hist。
    """
    import time
    import akshare as ak

    symbol = normalize_symbol(symbol)
    ak_symbol = to_akshare_daily_symbol(symbol)

    start_date = normalize_date(start_date)
    end_date = normalize_date(end_date)

    last_error = None

    for attempt in range(1, 4):
        try:
            time.sleep(2 * attempt)

            df = ak.stock_zh_a_daily(
                symbol=ak_symbol,
                start_date=start_date,
                end_date=end_date,
                adjust=adjust
            )

            df = standardize_daily_dataframe(
                df=df,
                symbol=symbol
            )

            df.attrs["source"] = "ak.stock_zh_a_daily"
            df.attrs["ak_symbol"] = ak_symbol
            df.attrs["attempt"] = attempt

            return df

        except Exception as e:
            last_error = e
            time.sleep(5 * attempt)

    raise ValueError(
        "AKShare stock_zh_a_daily 读取失败。\n"
        f"股票代码：{symbol}\n"
        f"AKShare代码：{ak_symbol}\n"
        f"日期区间：{start_date} - {end_date}\n"
        f"复权参数：{adjust}\n"
        f"最后错误：{type(last_error).__name__}: {str(last_error)}\n\n"
        "判断：如果 stock_zh_a_daily 也失败，说明当前 Hugging Face Space 环境访问 AKShare 上游行情源不稳定。"
    )


def fetch_ashare_daily(
    symbol: str,
    start_date: str,
    end_date: str,
    adjust_label: str
) -> pd.DataFrame:
    validate_date_range(start_date, end_date)

    symbol = normalize_symbol(symbol)
    start_date = normalize_date(start_date)
    end_date = normalize_date(end_date)
    adjust = map_adjust_label(adjust_label)

    df = fetch_akshare_daily_cached(
        symbol=symbol,
        start_date=start_date,
        end_date=end_date,
        adjust=adjust
    ).copy()

    return df


def check_akshare_data(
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
            "AKShare代码": to_akshare_daily_symbol(symbol),
            "数据源": df.attrs.get("source", "ak.stock_zh_a_daily"),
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
        print(traceback.format_exc())

        return {
            "状态": "失败",
            "错误": str(e),
            "结论": (
                "当前版本已经绕开 stock_zh_a_hist，改用 stock_zh_a_daily。"
                "如果这里仍失败，问题基本在 Hugging Face Space 到 AKShare 上游行情源的网络连接。"
            )
        }, pd.DataFrame()


# =========================
# 4. 策略逻辑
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

    df["daily_return"] = df["close"].pct_change().fillna(0.0)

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

    # 避免未来函数：今天收盘后产生信号，下一交易日执行。
    df["position"] = df["signal"].shift(1).fillna(0)

    # 简化交易成本：仓位变化时收取单边费率。
    df["trade"] = df["position"].diff().abs().fillna(df["position"].abs())
    df["fee"] = df["trade"] * fee_rate

    df["strategy_return_before_fee"] = df["position"] * df["daily_return"]
    df["strategy_return"] = df["strategy_return_before_fee"] - df["fee"]

    df["benchmark_nav"] = (1 + df["daily_return"]).cumprod()
    df["strategy_nav"] = (1 + df["strategy_return"]).cumprod()

    df["drawdown"] = df["strategy_nav"] / df["strategy_nav"].cummax() - 1

    return df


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

    trade_count = int((df["trade"] > 0).sum())
    buy_count = int(((df["trade"] > 0) & (df["position"] == 1)).sum())
    sell_count = int(((df["trade"] > 0) & (df["position"] == 0)).sum())

    last_signal = int(df["signal"].iloc[-1])
    last_position = int(df["position"].iloc[-1])

    return {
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
        "总换手": f"{total_turnover:.2f}",
        "交易次数": str(trade_count),
        "买入次数": str(buy_count),
        "卖出次数": str(sell_count),
        "最后信号": "看多" if last_signal == 1 else "空仓",
        "最后仓位": "持仓" if last_position == 1 else "空仓"
    }


# =========================
# 5. 图表和表格
# =========================

def plot_nav(df: pd.DataFrame, symbol: str, strategy_type: str):
    fig, ax = plt.subplots(figsize=(11, 5))

    ax.plot(df["date"], df["benchmark_nav"], label="Benchmark NAV")
    ax.plot(df["date"], df["strategy_nav"], label="Strategy NAV")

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

    ax.set_title(f"{symbol} - {strategy_type} NAV")
    ax.set_xlabel("Date")
    ax.set_ylabel("Net Asset Value")
    ax.grid(True)
    ax.legend()

    fig.tight_layout()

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

    ax.set_title(f"{symbol} - {strategy_type} Price Signal")
    ax.set_xlabel("Date")
    ax.set_ylabel("Price")
    ax.grid(True)
    ax.legend()

    fig.tight_layout()

    return fig


def prepare_display_table(df: pd.DataFrame, n: int = 40) -> pd.DataFrame:
    table = df.tail(n).copy()

    table["date"] = table["date"].dt.strftime("%Y-%m-%d")

    columns = [
        "date",
        "symbol",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "amount",
        "turnover",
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

    columns = [c for c in columns if c in table.columns]
    table = table[columns]

    numeric_cols = [c for c in table.columns if c not in ["date", "symbol"]]

    for col in numeric_cols:
        table[col] = pd.to_numeric(table[col], errors="coerce").round(4)

    return table


# =========================
# 6. 单股回测入口
# =========================

def run_single_stock_backtest(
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
            "版本": "V3.3 AKShare stock_zh_a_daily 版",
            "股票代码": symbol,
            "AKShare代码": to_akshare_daily_symbol(symbol),
            "数据来源": raw_df.attrs.get("source", "ak.stock_zh_a_daily"),
            "开始日期": str(result_df["date"].min().date()),
            "结束日期": str(result_df["date"].max().date()),
            "交易日数量": int(len(result_df)),
            "复权方式": adjust_label,
            "策略类型": strategy_type,
            "短均线窗口": int(short_window),
            "长均线窗口": int(long_window),
            "信号阈值": f"{float(threshold):.2%}",
            "单边交易费率": f"{float(fee_rate):.3%}",
            **performance,
            "说明": "结果仅用于技术研究，不构成投资建议。"
        }

        table = prepare_display_table(result_df, n=40)
        nav_fig = plot_nav(result_df, symbol, strategy_type)
        signal_fig = plot_price_signal(result_df, symbol, strategy_type)
        csv_path = save_csv(result_df)

        return summary, table, nav_fig, signal_fig, csv_path

    except Exception as e:
        print(traceback.format_exc())

        return {
            "状态": "失败",
            "错误": str(e),
            "建议": "先去“数据源检查”和“环境诊断”确认 AKShare 当前接口是否能返回数据。"
        }, pd.DataFrame(), None, None, None


# =========================
# 7. Gradio 页面
# =========================

with gr.Blocks(title="A股策略模型 Demo - AKShare Daily") as demo:
    gr.Markdown("# A股策略模型 Demo")
    gr.Markdown(
        """
        当前版本使用 AKShare 的 `stock_zh_a_daily` 接口，绕开此前在 Hugging Face Space 中频繁失败的 `stock_zh_a_hist` 接口。  
        页面输出仅用于策略研究与工程演示，不构成投资建议。
        """
    )

    with gr.Tab("环境诊断"):
        gr.Markdown(
            """
            先运行这个页面，确认 Python 版本、AKShare 版本和基础网络状态。  
            如果 Python 仍显示 3.13，说明 README.md 顶部的 `python_version: 3.10` 没有生效。
            """
        )

        diagnose_button = gr.Button("运行环境诊断")
        diagnose_output = gr.JSON(label="环境诊断结果")

        diagnose_button.click(
            fn=environment_diagnosis,
            inputs=[],
            outputs=diagnose_output
        )

    with gr.Tab("数据源检查"):
        gr.Markdown(
            """
            这个页面只检查 AKShare 是否能返回单只股票日线数据。  
            推荐先测试 600519、000001、300750。
            """
        )

        with gr.Row():
            check_symbol = gr.Textbox(
                label="股票代码",
                value="600519",
                placeholder="例如：600519、000001、300750"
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
        check_table = gr.Dataframe(label="最近 20 行数据")

        check_button.click(
            fn=check_akshare_data,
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

    with gr.Tab("真实 A 股单股回测"):
        gr.Markdown("使用 AKShare `stock_zh_a_daily` 获取数据，然后运行均线策略回测。")

        with gr.Row():
            symbol = gr.Textbox(
                label="股票代码",
                value="600519",
                placeholder="例如：000001、600519、300750"
            )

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
            strategy_type = gr.Dropdown(
                label="策略类型",
                choices=["单均线突破", "双均线趋势"],
                value="双均线趋势"
            )

            short_window = gr.Slider(
                label="短均线窗口",
                minimum=3,
                maximum=60,
                step=1,
                value=10
            )

            long_window = gr.Slider(
                label="长均线窗口",
                minimum=10,
                maximum=180,
                step=1,
                value=60
            )

        with gr.Row():
            threshold = gr.Slider(
                label="信号阈值",
                minimum=0.0,
                maximum=0.10,
                step=0.005,
                value=0.01
            )

            fee_rate = gr.Slider(
                label="单边交易费率",
                minimum=0.0,
                maximum=0.01,
                step=0.0005,
                value=0.001
            )

        run_button = gr.Button("运行单股回测")

        summary_output = gr.JSON(label="回测摘要")
        table_output = gr.Dataframe(label="最近 40 个交易日")
        nav_plot_output = gr.Plot(label="净值曲线")
        signal_plot_output = gr.Plot(label="价格与信号")
        file_output = gr.File(label="下载完整回测结果 CSV")

        run_button.click(
            fn=run_single_stock_backtest,
            inputs=[
                symbol,
                start_date,
                end_date,
                adjust_label,
                strategy_type,
                short_window,
                long_window,
                threshold,
                fee_rate
            ],
            outputs=[
                summary_output,
                table_output,
                nav_plot_output,
                signal_plot_output,
                file_output
            ]
        )

    with gr.Tab("项目说明"):
        gr.Markdown(
            """
            ## 当前版本

            当前版本为 V3.3，核心变化是：

            1. 不再使用 `ak.stock_zh_a_hist`；
            2. 改用 `ak.stock_zh_a_daily`；
            3. 固定 Python 3.10；
            4. 固定 AKShare 和依赖版本；
            5. 增加环境诊断；
            6. 保留真实 A 股单股回测。

            ## 为什么这样改

            之前日志显示错误发生在 `ak.stock_zh_a_hist` 内部请求阶段，远端服务器直接断开连接。  
            这说明不是 Gradio 或策略代码错误，而是该接口在 Hugging Face Space 环境下访问上游行情源不稳定。

            ## 如果这个版本仍然失败

            如果 `stock_zh_a_daily` 也失败，说明 Hugging Face Space 当前环境访问 AKShare 上游行情源整体不稳定。  
            在“不上传 CSV、不使用 token”的约束下，下一步只能换成非 AKShare 的公开无 token 数据源，例如 Yahoo Finance。
            """
        )


if __name__ == "__main__":
    demo.launch()