import gradio as gr
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def generate_mock_price_data(
    symbol: str,
    start_price: float = 100.0,
    n_days: int = 180,
    seed: int = 42
) -> pd.DataFrame:
    """
    生成模拟价格数据。
    第一阶段只用于测试 Hugging Face Space 是否能正常运行。
    后续会替换成 AKShare、Tushare 或你自己的数据库。
    """
    np.random.seed(seed)

    dates = pd.date_range(
        start="2024-01-01",
        periods=n_days,
        freq="B"
    )

    daily_returns = np.random.normal(
        loc=0.0005,
        scale=0.015,
        size=n_days
    )

    close_prices = start_price * np.cumprod(1 + daily_returns)

    df = pd.DataFrame({
        "date": dates,
        "symbol": symbol,
        "close": close_prices
    })

    return df


def calculate_strategy(
    df: pd.DataFrame,
    ma_window: int,
    threshold: float
) -> pd.DataFrame:
    """
    一个最简单的均线策略：
    当收盘价高于均线一定比例时，持有；
    否则空仓。
    """
    df = df.copy()

    df["ma"] = df["close"].rolling(ma_window).mean()

    df["signal"] = np.where(
        df["close"] > df["ma"] * (1 + threshold),
        1,
        0
    )

    df["daily_return"] = df["close"].pct_change().fillna(0)

    # 为了避免未来函数，今天的信号在下一天执行
    df["position"] = df["signal"].shift(1).fillna(0)

    df["strategy_return"] = df["position"] * df["daily_return"]

    df["benchmark_nav"] = (1 + df["daily_return"]).cumprod()
    df["strategy_nav"] = (1 + df["strategy_return"]).cumprod()

    return df


def max_drawdown(nav: pd.Series) -> float:
    running_max = nav.cummax()
    drawdown = nav / running_max - 1
    return float(drawdown.min())


def run_demo_strategy(
    symbol: str,
    ma_window: int,
    threshold: float,
    seed: int
):
    """
    Gradio 按钮点击后执行的主函数。
    """
    if symbol is None or symbol.strip() == "":
        symbol = "000001"

    symbol = symbol.strip()

    df = generate_mock_price_data(
        symbol=symbol,
        start_price=100.0,
        n_days=180,
        seed=seed
    )

    df = calculate_strategy(
        df=df,
        ma_window=ma_window,
        threshold=threshold
    )

    strategy_total_return = df["strategy_nav"].iloc[-1] - 1
    benchmark_total_return = df["benchmark_nav"].iloc[-1] - 1
    strategy_max_drawdown = max_drawdown(df["strategy_nav"])

    summary = {
        "股票代码": symbol,
        "数据类型": "模拟数据",
        "均线窗口": int(ma_window),
        "买入阈值": f"{threshold:.2%}",
        "策略累计收益": f"{strategy_total_return:.2%}",
        "基准累计收益": f"{benchmark_total_return:.2%}",
        "策略最大回撤": f"{strategy_max_drawdown:.2%}",
        "说明": "当前版本只用于验证 Space 部署流程，不构成投资建议。"
    }

    fig, ax = plt.subplots(figsize=(10, 5))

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

    ax.set_title(f"A-share Strategy Demo: {symbol}")
    ax.set_xlabel("Date")
    ax.set_ylabel("Net Asset Value")
    ax.legend()
    ax.grid(True)

    display_df = df.tail(30).copy()
    display_df["date"] = display_df["date"].dt.strftime("%Y-%m-%d")

    display_df = display_df[
        [
            "date",
            "symbol",
            "close",
            "ma",
            "signal",
            "position",
            "daily_return",
            "strategy_return",
            "benchmark_nav",
            "strategy_nav"
        ]
    ]

    numeric_cols = [
        "close",
        "ma",
        "daily_return",
        "strategy_return",
        "benchmark_nav",
        "strategy_nav"
    ]

    for col in numeric_cols:
        display_df[col] = display_df[col].round(4)

    return summary, display_df, fig


with gr.Blocks(title="A股策略模型 Demo") as demo:
    gr.Markdown("# A股策略模型 Demo")
    gr.Markdown(
        """
        当前版本是第一阶段测试版：  
        1. 使用模拟价格数据；  
        2. 使用简单均线策略；  
        3. 验证 Hugging Face Space、Gradio、图表和表格是否能正常运行。  

        后续可以逐步升级为：真实 A 股行情数据、机器学习选股模型、回测系统、风险指标和模型仓库加载。
        """
    )

    with gr.Row():
        symbol_input = gr.Textbox(
            label="股票代码",
            value="000001",
            placeholder="例如：000001、600519"
        )

        ma_window_input = gr.Slider(
            label="均线窗口",
            minimum=5,
            maximum=60,
            step=1,
            value=20
        )

    with gr.Row():
        threshold_input = gr.Slider(
            label="买入阈值",
            minimum=0.0,
            maximum=0.10,
            step=0.005,
            value=0.01
        )

        seed_input = gr.Slider(
            label="随机种子",
            minimum=1,
            maximum=999,
            step=1,
            value=42
        )

    run_button = gr.Button("运行策略")

    summary_output = gr.JSON(label="策略摘要")
    table_output = gr.Dataframe(label="最近 30 个交易日数据")
    plot_output = gr.Plot(label="净值曲线")

    run_button.click(
        fn=run_demo_strategy,
        inputs=[
            symbol_input,
            ma_window_input,
            threshold_input,
            seed_input
        ],
        outputs=[
            summary_output,
            table_output,
            plot_output
        ]
    )


if __name__ == "__main__":
    demo.launch()