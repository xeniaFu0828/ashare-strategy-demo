import tempfile
from typing import Tuple, Dict

import gradio as gr
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


TRADING_DAYS_PER_YEAR = 252


def generate_mock_price_data(
    symbol: str,
    n_days: int,
    start_price: float,
    annual_drift: float,
    annual_volatility: float,
    seed: int
) -> pd.DataFrame:
    """
    生成模拟股票价格数据。

    当前阶段不接真实行情，目的是先把策略研究框架跑通。
    后续可以把这个函数替换为 AKShare、Tushare 或你自己的数据库读取函数。
    """
    rng = np.random.default_rng(seed)

    dates = pd.date_range(
        start="2023-01-01",
        periods=n_days,
        freq="B"
    )

    daily_drift = annual_drift / TRADING_DAYS_PER_YEAR
    daily_vol = annual_volatility / np.sqrt(TRADING_DAYS_PER_YEAR)

    daily_returns = rng.normal(
        loc=daily_drift,
        scale=daily_vol,
        size=n_days
    )

    close = start_price * np.cumprod(1 + daily_returns)

    df = pd.DataFrame({
        "date": dates,
        "symbol": symbol,
        "close": close
    })

    return df


def calculate_max_drawdown(nav: pd.Series) -> float:
    running_max = nav.cummax()
    drawdown = nav / running_max - 1
    return float(drawdown.min())


def calculate_strategy(
    df: pd.DataFrame,
    strategy_type: str,
    short_window: int,
    long_window: int,
    threshold: float,
    fee_rate: float
) -> pd.DataFrame:
    """
    策略逻辑。

    支持两种策略：
    1. 单均线突破：close > long_ma * (1 + threshold) 时持有
    2. 双均线趋势：short_ma > long_ma * (1 + threshold) 时持有

    注意：
    signal 是当天收盘后产生的信号；
    position 是下一交易日执行后的仓位；
    这样可以避免未来函数。
    """
    df = df.copy()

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
        raise ValueError(f"Unknown strategy_type: {strategy_type}")

    df["signal"] = df["signal"].fillna(0)

    # 当天信号，下一天执行
    df["position"] = df["signal"].shift(1).fillna(0)

    # 换仓成本
    df["trade"] = df["position"].diff().abs().fillna(df["position"].abs())
    df["fee"] = df["trade"] * fee_rate

    df["strategy_return_before_fee"] = df["position"] * df["daily_return"]
    df["strategy_return"] = df["strategy_return_before_fee"] - df["fee"]

    df["benchmark_nav"] = (1 + df["daily_return"]).cumprod()
    df["strategy_nav"] = (1 + df["strategy_return"]).cumprod()

    df["drawdown"] = df["strategy_nav"] / df["strategy_nav"].cummax() - 1

    return df


def calculate_performance(df: pd.DataFrame) -> Dict[str, str]:
    strategy_returns = df["strategy_return"].dropna()
    benchmark_returns = df["daily_return"].dropna()

    strategy_nav = df["strategy_nav"]
    benchmark_nav = df["benchmark_nav"]

    total_return = strategy_nav.iloc[-1] - 1
    benchmark_total_return = benchmark_nav.iloc[-1] - 1

    annual_return = strategy_nav.iloc[-1] ** (TRADING_DAYS_PER_YEAR / len(df)) - 1
    annual_volatility = strategy_returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR)

    if annual_volatility > 1e-12:
        sharpe = annual_return / annual_volatility
    else:
        sharpe = np.nan

    max_drawdown = calculate_max_drawdown(strategy_nav)

    win_rate = (strategy_returns > 0).mean()
    average_position = df["position"].mean()
    total_turnover = df["trade"].sum()

    excess_return = total_return - benchmark_total_return

    result = {
        "策略累计收益": f"{total_return:.2%}",
        "基准累计收益": f"{benchmark_total_return:.2%}",
        "超额收益": f"{excess_return:.2%}",
        "策略年化收益": f"{annual_return:.2%}",
        "策略年化波动率": f"{annual_volatility:.2%}",
        "夏普比率": f"{sharpe:.3f}" if not np.isnan(sharpe) else "NaN",
        "最大回撤": f"{max_drawdown:.2%}",
        "日胜率": f"{win_rate:.2%}",
        "平均仓位": f"{average_position:.2%}",
        "总换手次数": f"{total_turnover:.2f}"
    }

    return result


def plot_nav_and_drawdown(df: pd.DataFrame, symbol: str, strategy_type: str):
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

    ax.set_title(f"{symbol} - {strategy_type}")
    ax.set_xlabel("Date")
    ax.set_ylabel("Net Asset Value")
    ax.grid(True)
    ax.legend()

    return fig


def prepare_display_table(df: pd.DataFrame, n: int = 30) -> pd.DataFrame:
    display_df = df.tail(n).copy()

    display_df["date"] = display_df["date"].dt.strftime("%Y-%m-%d")

    columns = [
        "date",
        "symbol",
        "close",
        "short_ma",
        "long_ma",
        "signal",
        "position",
        "daily_return",
        "strategy_return",
        "benchmark_nav",
        "strategy_nav",
        "drawdown"
    ]

    display_df = display_df[columns]

    numeric_cols = [
        "close",
        "short_ma",
        "long_ma",
        "daily_return",
        "strategy_return",
        "benchmark_nav",
        "strategy_nav",
        "drawdown"
    ]

    for col in numeric_cols:
        display_df[col] = display_df[col].round(4)

    return display_df


def save_backtest_csv(df: pd.DataFrame) -> str:
    tmp = tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".csv",
        mode="w",
        encoding="utf-8-sig"
    )

    df.to_csv(tmp.name, index=False)
    return tmp.name


def run_single_backtest(
    symbol: str,
    strategy_type: str,
    n_days: int,
    start_price: float,
    annual_drift: float,
    annual_volatility: float,
    short_window: int,
    long_window: int,
    threshold: float,
    fee_rate: float,
    seed: int
):
    if symbol is None or symbol.strip() == "":
        symbol = "000001"

    symbol = symbol.strip()

    if short_window >= long_window:
        return (
            {
                "错误": "短均线窗口必须小于长均线窗口。"
            },
            pd.DataFrame(),
            None,
            None
        )

    df = generate_mock_price_data(
        symbol=symbol,
        n_days=n_days,
        start_price=start_price,
        annual_drift=annual_drift,
        annual_volatility=annual_volatility,
        seed=seed
    )

    df = calculate_strategy(
        df=df,
        strategy_type=strategy_type,
        short_window=short_window,
        long_window=long_window,
        threshold=threshold,
        fee_rate=fee_rate
    )

    performance = calculate_performance(df)

    summary = {
        "股票代码": symbol,
        "数据类型": "模拟数据",
        "策略类型": strategy_type,
        "样本交易日数量": int(n_days),
        "短均线窗口": int(short_window),
        "长均线窗口": int(long_window),
        "阈值": f"{threshold:.2%}",
        "单边交易费率": f"{fee_rate:.3%}",
        **performance,
        "说明": "当前版本用于策略框架验证，不构成投资建议。"
    }

    display_table = prepare_display_table(df, n=30)
    fig = plot_nav_and_drawdown(df, symbol, strategy_type)
    csv_path = save_backtest_csv(df)

    return summary, display_table, fig, csv_path


def parameter_sweep(
    symbol: str,
    strategy_type: str,
    n_days: int,
    start_price: float,
    annual_drift: float,
    annual_volatility: float,
    threshold: float,
    fee_rate: float,
    seed: int,
    top_n: int
):
    """
    简单参数扫描。

    当前只扫描一组固定窗口。
    后续可以升级为更完整的 walk-forward validation。
    """
    if symbol is None or symbol.strip() == "":
        symbol = "000001"

    symbol = symbol.strip()

    short_windows = [5, 10, 15, 20]
    long_windows = [30, 45, 60, 90]

    rows = []

    base_df = generate_mock_price_data(
        symbol=symbol,
        n_days=n_days,
        start_price=start_price,
        annual_drift=annual_drift,
        annual_volatility=annual_volatility,
        seed=seed
    )

    for short_window in short_windows:
        for long_window in long_windows:
            if short_window >= long_window:
                continue

            df = calculate_strategy(
                df=base_df,
                strategy_type=strategy_type,
                short_window=short_window,
                long_window=long_window,
                threshold=threshold,
                fee_rate=fee_rate
            )

            strategy_returns = df["strategy_return"].dropna()
            strategy_nav = df["strategy_nav"]

            total_return = strategy_nav.iloc[-1] - 1
            annual_return = strategy_nav.iloc[-1] ** (TRADING_DAYS_PER_YEAR / len(df)) - 1
            annual_volatility_value = strategy_returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR)

            if annual_volatility_value > 1e-12:
                sharpe = annual_return / annual_volatility_value
            else:
                sharpe = np.nan

            max_dd = calculate_max_drawdown(strategy_nav)

            rows.append({
                "short_window": short_window,
                "long_window": long_window,
                "total_return": total_return,
                "annual_return": annual_return,
                "annual_volatility": annual_volatility_value,
                "sharpe": sharpe,
                "max_drawdown": max_dd,
                "average_position": df["position"].mean(),
                "total_turnover": df["trade"].sum()
            })

    result = pd.DataFrame(rows)

    if result.empty:
        return pd.DataFrame()

    result = result.sort_values(
        by=["sharpe", "total_return"],
        ascending=False
    ).head(top_n)

    percent_cols = [
        "total_return",
        "annual_return",
        "annual_volatility",
        "max_drawdown",
        "average_position"
    ]

    for col in percent_cols:
        result[col] = (result[col] * 100).round(2)

    result["sharpe"] = result["sharpe"].round(3)
    result["total_turnover"] = result["total_turnover"].round(2)

    result = result.rename(columns={
        "short_window": "短均线窗口",
        "long_window": "长均线窗口",
        "total_return": "累计收益率%",
        "annual_return": "年化收益率%",
        "annual_volatility": "年化波动率%",
        "sharpe": "夏普比率",
        "max_drawdown": "最大回撤%",
        "average_position": "平均仓位%",
        "total_turnover": "总换手次数"
    })

    return result


with gr.Blocks(title="A股策略模型 Demo") as demo:
    gr.Markdown("# A股策略模型 Demo")
    gr.Markdown(
        """
        当前版本是第二阶段研究原型：使用模拟价格数据，验证策略信号、回测指标、参数扫描和结果下载流程。  
        后续可以逐步接入真实 A 股行情、机器学习模型、行业中性化、滚动训练和更严格的回测框架。
        """
    )

    with gr.Tab("单次策略回测"):
        with gr.Row():
            symbol_input = gr.Textbox(
                label="股票代码",
                value="000001",
                placeholder="例如：000001、600519"
            )

            strategy_type_input = gr.Dropdown(
                label="策略类型",
                choices=["单均线突破", "双均线趋势"],
                value="双均线趋势"
            )

        with gr.Row():
            n_days_input = gr.Slider(
                label="模拟交易日数量",
                minimum=120,
                maximum=1000,
                step=20,
                value=500
            )

            start_price_input = gr.Slider(
                label="初始价格",
                minimum=10,
                maximum=500,
                step=1,
                value=100
            )

        with gr.Row():
            annual_drift_input = gr.Slider(
                label="年化漂移",
                minimum=-0.30,
                maximum=0.50,
                step=0.01,
                value=0.08
            )

            annual_volatility_input = gr.Slider(
                label="年化波动率",
                minimum=0.05,
                maximum=0.80,
                step=0.01,
                value=0.25
            )

        with gr.Row():
            short_window_input = gr.Slider(
                label="短均线窗口",
                minimum=3,
                maximum=60,
                step=1,
                value=10
            )

            long_window_input = gr.Slider(
                label="长均线窗口",
                minimum=10,
                maximum=180,
                step=1,
                value=60
            )

        with gr.Row():
            threshold_input = gr.Slider(
                label="信号阈值",
                minimum=0.0,
                maximum=0.10,
                step=0.005,
                value=0.01
            )

            fee_rate_input = gr.Slider(
                label="单边交易费率",
                minimum=0.0,
                maximum=0.01,
                step=0.0005,
                value=0.001
            )

            seed_input = gr.Slider(
                label="随机种子",
                minimum=1,
                maximum=9999,
                step=1,
                value=42
            )

        run_button = gr.Button("运行回测")

        summary_output = gr.JSON(label="策略摘要")
        table_output = gr.Dataframe(label="最近 30 个交易日")
        plot_output = gr.Plot(label="净值曲线")
        file_output = gr.File(label="下载完整回测结果 CSV")

        run_button.click(
            fn=run_single_backtest,
            inputs=[
                symbol_input,
                strategy_type_input,
                n_days_input,
                start_price_input,
                annual_drift_input,
                annual_volatility_input,
                short_window_input,
                long_window_input,
                threshold_input,
                fee_rate_input,
                seed_input
            ],
            outputs=[
                summary_output,
                table_output,
                plot_output,
                file_output
            ]
        )

    with gr.Tab("参数扫描"):
        gr.Markdown(
            """
            参数扫描用于观察不同均线窗口下的策略表现。  
            当前是简单网格扫描，后续应升级为滚动训练、样本外验证和防过拟合检验。
            """
        )

        with gr.Row():
            sweep_symbol_input = gr.Textbox(
                label="股票代码",
                value="000001"
            )

            sweep_strategy_type_input = gr.Dropdown(
                label="策略类型",
                choices=["单均线突破", "双均线趋势"],
                value="双均线趋势"
            )

            top_n_input = gr.Slider(
                label="展示前 N 组参数",
                minimum=3,
                maximum=16,
                step=1,
                value=8
            )

        with gr.Row():
            sweep_n_days_input = gr.Slider(
                label="模拟交易日数量",
                minimum=120,
                maximum=1000,
                step=20,
                value=500
            )

            sweep_start_price_input = gr.Slider(
                label="初始价格",
                minimum=10,
                maximum=500,
                step=1,
                value=100
            )

        with gr.Row():
            sweep_annual_drift_input = gr.Slider(
                label="年化漂移",
                minimum=-0.30,
                maximum=0.50,
                step=0.01,
                value=0.08
            )

            sweep_annual_volatility_input = gr.Slider(
                label="年化波动率",
                minimum=0.05,
                maximum=0.80,
                step=0.01,
                value=0.25
            )

        with gr.Row():
            sweep_threshold_input = gr.Slider(
                label="信号阈值",
                minimum=0.0,
                maximum=0.10,
                step=0.005,
                value=0.01
            )

            sweep_fee_rate_input = gr.Slider(
                label="单边交易费率",
                minimum=0.0,
                maximum=0.01,
                step=0.0005,
                value=0.001
            )

            sweep_seed_input = gr.Slider(
                label="随机种子",
                minimum=1,
                maximum=9999,
                step=1,
                value=42
            )

        sweep_button = gr.Button("开始参数扫描")

        sweep_output = gr.Dataframe(label="参数扫描结果")

        sweep_button.click(
            fn=parameter_sweep,
            inputs=[
                sweep_symbol_input,
                sweep_strategy_type_input,
                sweep_n_days_input,
                sweep_start_price_input,
                sweep_annual_drift_input,
                sweep_annual_volatility_input,
                sweep_threshold_input,
                sweep_fee_rate_input,
                sweep_seed_input,
                top_n_input
            ],
            outputs=sweep_output
        )

    with gr.Tab("项目说明"):
        gr.Markdown(
            """
            ## 当前版本定位

            这是一个 A 股策略研究原型，不是实盘交易系统。

            当前使用模拟数据，目的是先验证以下模块：

            1. Hugging Face Space 部署；
            2. Gradio 交互界面；
            3. 策略信号生成；
            4. 回测指标计算；
            5. 参数扫描；
            6. CSV 结果下载。

            ## 下一阶段计划

            下一阶段可以接入真实 A 股行情数据。建议顺序是：

            1. 接入 AKShare，读取日线行情；
            2. 加入真实交易成本、停牌、涨跌停限制；
            3. 加入沪深 300 / 中证 500 / 中证 1000 股票池；
            4. 构造横截面因子；
            5. 用 LightGBM 或 PyTorch 训练选股模型；
            6. 把训练好的模型上传到 Hugging Face Model repo；
            7. Space 从 Model repo 加载模型并做在线推理。

            ## 风险提示

            页面输出只用于技术研究和教学，不构成投资建议。
            """
        )


if __name__ == "__main__":
    demo.launch()