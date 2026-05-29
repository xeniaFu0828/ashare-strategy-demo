import tempfile
import traceback
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Tuple, Optional

import gradio as gr
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


TRADING_DAYS_PER_YEAR = 252


# ============================================================
# 0. 项目说明
# ============================================================
#
# V4-Agent 版本
#
# 当前版本目标：
# 1. 保持 Python 3.13 兼容；
# 2. 保持 AKShare 数据源；
# 3. 保持 Hugging Face Space 轻量部署；
# 4. 增加 Agent 化模块设计；
# 5. 增加因子打分策略；
# 6. 增加自行训练的轻量 Ridge 回归模型；
# 7. 不依赖 scikit-learn / lightgbm / xgboost，降低构建失败概率。
#
# 参考设计思想：
# - myhhub/stock 的系统分层、数据抓取、指标计算、策略回测思路；
# - 但本脚本是轻量化 Gradio Space 版本。


# ============================================================
# 1. 基础工具
# ============================================================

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
    AKShare stock_zh_a_daily 使用 sh600519 / sz000001 这种格式。
    """
    symbol = normalize_symbol(symbol)

    if symbol.startswith(("5", "6", "9")):
        return f"sh{symbol}"

    return f"sz{symbol}"


def normalize_date(date_text: str) -> str:
    """
    日期统一为 YYYYMMDD。
    """
    if date_text is None or str(date_text).strip() == "":
        raise ValueError("日期不能为空。")

    text = str(date_text).strip()
    text = text.replace("-", "")
    text = text.replace("/", "")

    if len(text) != 8 or not text.isdigit():
        raise ValueError("日期格式错误，请使用 YYYYMMDD 或 YYYY-MM-DD，例如 20240101。")

    return text


def validate_date_range(start_date: str, end_date: str, min_days: int = 180):
    start = pd.to_datetime(normalize_date(start_date), format="%Y%m%d")
    end = pd.to_datetime(normalize_date(end_date), format="%Y%m%d")

    if start >= end:
        raise ValueError("开始日期必须早于结束日期。")

    if (end - start).days < min_days:
        raise ValueError(f"日期区间太短，建议至少覆盖 {min_days} 个自然日。")


def map_adjust_label(adjust_label: str) -> str:
    """
    AKShare 复权参数。
    """
    if adjust_label == "前复权":
        return "qfq"

    if adjust_label == "后复权":
        return "hfq"

    return ""


def calculate_max_drawdown(nav: pd.Series) -> float:
    running_max = nav.cummax()
    drawdown = nav / running_max - 1
    return float(drawdown.min())


def save_csv(df: pd.DataFrame) -> str:
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
    tmp.close()

    df.to_csv(tmp.name, index=False, encoding="utf-8-sig")

    return tmp.name


def safe_corr(a: pd.Series, b: pd.Series) -> float:
    data = pd.concat([a, b], axis=1).dropna()

    if len(data) < 3:
        return np.nan

    if data.iloc[:, 0].std() < 1e-12 or data.iloc[:, 1].std() < 1e-12:
        return np.nan

    return float(data.iloc[:, 0].corr(data.iloc[:, 1]))


def zscore_series(s: pd.Series, window: int = 120) -> pd.Series:
    mean = s.rolling(window).mean()
    std = s.rolling(window).std()
    return (s - mean) / (std + 1e-12)


# ============================================================
# 2. 环境诊断 Agent
# ============================================================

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

    test_url("test_huggingface_network", "https://huggingface.co")
    test_url("test_eastmoney_base", "https://push2his.eastmoney.com")
    test_url("test_sina_base", "https://finance.sina.com.cn")

    return result


# ============================================================
# 3. DataAgent：AKShare 数据读取
# ============================================================

@dataclass
class DataAgentConfig:
    retry_times: int = 3
    min_rows: int = 80


class DataAgent:
    """
    数据 Agent。

    当前职责：
    1. 使用 AKShare stock_zh_a_daily 读取单股日线；
    2. 标准化字段；
    3. 清洗数据；
    4. 提供数据源检查。
    """

    def __init__(self, config: Optional[DataAgentConfig] = None):
        self.config = config or DataAgentConfig()

    @staticmethod
    def standardize_daily_dataframe(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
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

        return df

    def fetch_daily(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        adjust_label: str
    ) -> pd.DataFrame:
        import time
        import akshare as ak

        validate_date_range(start_date, end_date, min_days=180)

        symbol = normalize_symbol(symbol)
        ak_symbol = to_akshare_daily_symbol(symbol)

        start_date = normalize_date(start_date)
        end_date = normalize_date(end_date)
        adjust = map_adjust_label(adjust_label)

        last_error = None

        for attempt in range(1, self.config.retry_times + 1):
            try:
                time.sleep(1.5 * attempt)

                df = ak.stock_zh_a_daily(
                    symbol=ak_symbol,
                    start_date=start_date,
                    end_date=end_date,
                    adjust=adjust
                )

                df = self.standardize_daily_dataframe(df=df, symbol=symbol)

                if len(df) < self.config.min_rows:
                    raise ValueError(f"{symbol} 可用数据过少，仅 {len(df)} 行。")

                df.attrs["source"] = "ak.stock_zh_a_daily"
                df.attrs["ak_symbol"] = ak_symbol
                df.attrs["attempt"] = attempt

                return df

            except Exception as e:
                last_error = e
                time.sleep(3 * attempt)

        raise ValueError(
            "AKShare stock_zh_a_daily 读取失败。\n"
            f"股票代码：{symbol}\n"
            f"AKShare代码：{ak_symbol}\n"
            f"日期区间：{start_date} - {end_date}\n"
            f"复权参数：{adjust}\n"
            f"最后错误：{type(last_error).__name__}: {str(last_error)}"
        )


DATA_AGENT = DataAgent()


@lru_cache(maxsize=64)
def fetch_akshare_daily_cached(
    symbol: str,
    start_date: str,
    end_date: str,
    adjust_label: str
) -> pd.DataFrame:
    df = DATA_AGENT.fetch_daily(
        symbol=symbol,
        start_date=start_date,
        end_date=end_date,
        adjust_label=adjust_label
    )

    return df


def fetch_ashare_daily(
    symbol: str,
    start_date: str,
    end_date: str,
    adjust_label: str
) -> pd.DataFrame:
    return fetch_akshare_daily_cached(
        normalize_symbol(symbol),
        normalize_date(start_date),
        normalize_date(end_date),
        adjust_label
    ).copy()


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
            "结论": "数据源检查失败。请先确认 AKShare 当前接口是否稳定。"
        }, pd.DataFrame()


# ============================================================
# 4. FeatureAgent：技术因子构造
# ============================================================

class FeatureAgent:
    """
    特征 Agent。

    当前构造：
    1. 收益率因子；
    2. 波动率因子；
    3. 均线偏离；
    4. 成交量相对强度；
    5. RSI；
    6. 价格区间位置；
    7. 未来收益标签。
    """

    FEATURE_COLUMNS = [
        "ret_1",
        "ret_5",
        "ret_10",
        "ret_20",
        "volatility_10",
        "volatility_20",
        "ma_gap_5",
        "ma_gap_10",
        "ma_gap_20",
        "volume_ratio_20",
        "rsi_14",
        "price_position_20",
        "turnover_20",
    ]

    def add_features(self, df: pd.DataFrame, horizon: int = 5) -> pd.DataFrame:
        out = df.sort_values("date").copy()

        out["daily_return"] = out["close"].pct_change().fillna(0.0)

        out["ret_1"] = out["close"].pct_change(1)
        out["ret_5"] = out["close"].pct_change(5)
        out["ret_10"] = out["close"].pct_change(10)
        out["ret_20"] = out["close"].pct_change(20)

        out["volatility_10"] = out["daily_return"].rolling(10).std()
        out["volatility_20"] = out["daily_return"].rolling(20).std()

        for window in [5, 10, 20]:
            ma = out["close"].rolling(window).mean()
            out[f"ma_gap_{window}"] = out["close"] / ma - 1.0

        out["volume_ratio_20"] = out["volume"] / (out["volume"].rolling(20).mean() + 1e-12) - 1.0

        if "turnover" in out.columns:
            out["turnover_20"] = out["turnover"].rolling(20).mean()
        else:
            out["turnover_20"] = np.nan

        delta = out["close"].diff()
        up = delta.clip(lower=0)
        down = -delta.clip(upper=0)

        roll_up = up.rolling(14).mean()
        roll_down = down.rolling(14).mean()

        rs = roll_up / (roll_down + 1e-12)
        out["rsi_14"] = 100 - 100 / (1 + rs)

        high_20 = out["high"].rolling(20).max()
        low_20 = out["low"].rolling(20).min()
        out["price_position_20"] = (out["close"] - low_20) / (high_20 - low_20 + 1e-12)

        out["future_return"] = out["close"].shift(-horizon) / out["close"] - 1.0

        out = out.replace([np.inf, -np.inf], np.nan)

        return out

    def factor_score(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        单股时间序列因子打分，不做横截面比较。
        """
        out = df.copy()

        score_components = {}

        score_components["momentum_20"] = zscore_series(out["ret_20"], 120)
        score_components["short_reversal_5"] = -zscore_series(out["ret_5"], 120)
        score_components["trend_ma_20"] = zscore_series(out["ma_gap_20"], 120)
        score_components["low_volatility"] = -zscore_series(out["volatility_20"], 120)
        score_components["volume_strength"] = zscore_series(out["volume_ratio_20"], 120)
        score_components["rsi_centered"] = -((out["rsi_14"] - 50).abs() / 50)

        out["factor_score"] = (
            0.25 * score_components["momentum_20"].fillna(0.0)
            + 0.15 * score_components["short_reversal_5"].fillna(0.0)
            + 0.20 * score_components["trend_ma_20"].fillna(0.0)
            + 0.15 * score_components["low_volatility"].fillna(0.0)
            + 0.15 * score_components["volume_strength"].fillna(0.0)
            + 0.10 * score_components["rsi_centered"].fillna(0.0)
        )

        for name, value in score_components.items():
            out[f"score_{name}"] = value

        return out


FEATURE_AGENT = FeatureAgent()


# ============================================================
# 5. ModelAgent：轻量 Ridge 模型
# ============================================================

@dataclass
class RidgeModelResult:
    coef: np.ndarray
    intercept: float
    feature_mean: np.ndarray
    feature_std: np.ndarray
    feature_columns: List[str]
    train_rows: int
    test_rows: int
    train_corr: float
    test_corr: float
    train_mse: float
    test_mse: float


class ModelAgent:
    """
    模型 Agent。

    不依赖 scikit-learn。
    使用 numpy 实现 Ridge regression：

        y = X beta + b

    用途：
    - 用过去的技术因子预测未来 horizon 日收益；
    - 输出预测分数 ml_score；
    - 再由 StrategyAgent 转换为仓位信号。
    """

    def fit_ridge(
        self,
        df: pd.DataFrame,
        feature_cols: List[str],
        target_col: str,
        train_ratio: float,
        alpha: float
    ) -> Tuple[pd.DataFrame, RidgeModelResult, pd.DataFrame]:
        data = df.dropna(subset=feature_cols + [target_col]).copy()

        if len(data) < 120:
            raise ValueError(f"可训练样本不足，仅 {len(data)} 行，建议扩大日期区间。")

        train_ratio = float(train_ratio)

        if not 0.3 <= train_ratio <= 0.9:
            raise ValueError("训练集比例建议在 0.3 到 0.9 之间。")

        split_idx = int(len(data) * train_ratio)

        train = data.iloc[:split_idx].copy()
        test = data.iloc[split_idx:].copy()

        X_train = train[feature_cols].astype(float).values
        y_train = train[target_col].astype(float).values

        X_test = test[feature_cols].astype(float).values
        y_test = test[target_col].astype(float).values

        feature_mean = np.nanmean(X_train, axis=0)
        feature_std = np.nanstd(X_train, axis=0)

        feature_std = np.where(feature_std < 1e-12, 1.0, feature_std)

        X_train_std = (X_train - feature_mean) / feature_std
        X_test_std = (X_test - feature_mean) / feature_std

        X_train_aug = np.column_stack([np.ones(len(X_train_std)), X_train_std])

        regularizer = np.eye(X_train_aug.shape[1]) * float(alpha)
        regularizer[0, 0] = 0.0

        beta = np.linalg.pinv(X_train_aug.T @ X_train_aug + regularizer) @ X_train_aug.T @ y_train

        intercept = float(beta[0])
        coef = beta[1:]

        train_pred = X_train_aug @ beta

        X_test_aug = np.column_stack([np.ones(len(X_test_std)), X_test_std])
        test_pred = X_test_aug @ beta

        full = df.copy()
        X_full = full[feature_cols].astype(float).values
        X_full_std = (X_full - feature_mean) / feature_std
        X_full_std = np.nan_to_num(X_full_std, nan=0.0, posinf=0.0, neginf=0.0)
        X_full_aug = np.column_stack([np.ones(len(X_full_std)), X_full_std])
        full["ml_score"] = X_full_aug @ beta

        train_corr = safe_corr(pd.Series(y_train), pd.Series(train_pred))
        test_corr = safe_corr(pd.Series(y_test), pd.Series(test_pred))

        train_mse = float(np.mean((y_train - train_pred) ** 2))
        test_mse = float(np.mean((y_test - test_pred) ** 2))

        model_result = RidgeModelResult(
            coef=coef,
            intercept=intercept,
            feature_mean=feature_mean,
            feature_std=feature_std,
            feature_columns=feature_cols,
            train_rows=len(train),
            test_rows=len(test),
            train_corr=train_corr,
            test_corr=test_corr,
            train_mse=train_mse,
            test_mse=test_mse
        )

        importance = pd.DataFrame({
            "feature": feature_cols,
            "coefficient": coef,
            "abs_coefficient": np.abs(coef)
        }).sort_values("abs_coefficient", ascending=False)

        importance["coefficient"] = importance["coefficient"].round(6)
        importance["abs_coefficient"] = importance["abs_coefficient"].round(6)

        return full, model_result, importance


MODEL_AGENT = ModelAgent()


# ============================================================
# 6. StrategyAgent：信号与回测
# ============================================================

class StrategyAgent:
    """
    策略 Agent。

    支持：
    1. 均线策略；
    2. 因子打分策略；
    3. 机器学习评分策略。
    """

    def add_strategy_signal(
        self,
        df: pd.DataFrame,
        strategy_type: str,
        short_window: int,
        long_window: int,
        threshold: float,
        factor_threshold: float,
        ml_threshold: float
    ) -> pd.DataFrame:
        out = df.copy()

        short_window = int(short_window)
        long_window = int(long_window)

        if short_window >= long_window:
            raise ValueError("短均线窗口必须小于长均线窗口。")

        if len(out) <= long_window + 5:
            raise ValueError(
                f"数据长度不足。当前只有 {len(out)} 行，长均线窗口为 {long_window}。"
            )

        out["short_ma"] = out["close"].rolling(short_window).mean()
        out["long_ma"] = out["close"].rolling(long_window).mean()

        if strategy_type == "均线策略":
            out["signal"] = np.where(
                out["short_ma"] > out["long_ma"] * (1 + threshold),
                1,
                0
            )
            out["score_used"] = out["short_ma"] / (out["long_ma"] + 1e-12) - 1.0

        elif strategy_type == "因子打分策略":
            if "factor_score" not in out.columns:
                raise ValueError("缺少 factor_score，请先运行 FeatureAgent。")

            out["signal"] = np.where(out["factor_score"] > factor_threshold, 1, 0)
            out["score_used"] = out["factor_score"]

        elif strategy_type == "机器学习评分策略":
            if "ml_score" not in out.columns:
                raise ValueError("缺少 ml_score，请先训练模型。")

            out["signal"] = np.where(out["ml_score"] > ml_threshold, 1, 0)
            out["score_used"] = out["ml_score"]

        else:
            raise ValueError(f"未知策略类型：{strategy_type}")

        out["signal"] = out["signal"].fillna(0)

        return out

    def backtest(
        self,
        df: pd.DataFrame,
        fee_rate: float
    ) -> pd.DataFrame:
        out = df.copy()

        if "daily_return" not in out.columns:
            out["daily_return"] = out["close"].pct_change().fillna(0.0)

        # 避免未来函数：当天收盘后产生信号，下一交易日执行。
        out["position"] = out["signal"].shift(1).fillna(0)

        out["trade"] = out["position"].diff().abs().fillna(out["position"].abs())
        out["fee"] = out["trade"] * float(fee_rate)

        out["strategy_return_before_fee"] = out["position"] * out["daily_return"]
        out["strategy_return"] = out["strategy_return_before_fee"] - out["fee"]

        out["benchmark_nav"] = (1 + out["daily_return"]).cumprod()
        out["strategy_nav"] = (1 + out["strategy_return"]).cumprod()

        out["drawdown"] = out["strategy_nav"] / out["strategy_nav"].cummax() - 1

        return out


STRATEGY_AGENT = StrategyAgent()


# ============================================================
# 7. RiskAgent：绩效指标
# ============================================================

class RiskAgent:
    def calculate_performance(self, df: pd.DataFrame) -> Dict[str, str]:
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


RISK_AGENT = RiskAgent()


# ============================================================
# 8. ReportAgent：图表和输出表
# ============================================================

class ReportAgent:
    def plot_nav(self, df: pd.DataFrame, symbol: str, strategy_type: str):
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

    def plot_price_signal(self, df: pd.DataFrame, symbol: str, strategy_type: str):
        fig, ax = plt.subplots(figsize=(11, 5))

        ax.plot(df["date"], df["close"], label="Close")

        if "short_ma" in df.columns:
            ax.plot(df["date"], df["short_ma"], label="Short MA")

        if "long_ma" in df.columns:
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

    def plot_score(self, df: pd.DataFrame, strategy_type: str):
        fig, ax = plt.subplots(figsize=(11, 4))

        if strategy_type == "机器学习评分策略" and "ml_score" in df.columns:
            ax.plot(df["date"], df["ml_score"], label="ML Score")
            ax.axhline(0.0, linestyle="--", label="Zero")
            ax.set_title("Machine Learning Score")

        elif strategy_type == "因子打分策略" and "factor_score" in df.columns:
            ax.plot(df["date"], df["factor_score"], label="Factor Score")
            ax.axhline(0.0, linestyle="--", label="Zero")
            ax.set_title("Factor Score")

        else:
            ax.plot(df["date"], df["score_used"], label="Score Used")
            ax.axhline(0.0, linestyle="--", label="Zero")
            ax.set_title("Strategy Score")

        ax.set_xlabel("Date")
        ax.set_ylabel("Score")
        ax.grid(True)
        ax.legend()

        fig.tight_layout()

        return fig

    def prepare_display_table(self, df: pd.DataFrame, n: int = 50) -> pd.DataFrame:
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
            "ret_5",
            "ret_20",
            "volatility_20",
            "ma_gap_20",
            "rsi_14",
            "factor_score",
            "ml_score",
            "score_used",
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
            table[col] = pd.to_numeric(table[col], errors="coerce").round(5)

        return table


REPORT_AGENT = ReportAgent()


# ============================================================
# 9. 主流程：Agent Orchestrator
# ============================================================

def run_agent_backtest(
    symbol: str,
    start_date: str,
    end_date: str,
    adjust_label: str,
    strategy_type: str,
    short_window: int,
    long_window: int,
    ma_threshold: float,
    factor_threshold: float,
    ml_threshold: float,
    fee_rate: float,
    horizon: int,
    train_ratio: float,
    ridge_alpha: float
):
    try:
        symbol = normalize_symbol(symbol)

        raw_df = fetch_ashare_daily(
            symbol=symbol,
            start_date=start_date,
            end_date=end_date,
            adjust_label=adjust_label
        )

        feature_df = FEATURE_AGENT.add_features(
            df=raw_df,
            horizon=int(horizon)
        )

        feature_df = FEATURE_AGENT.factor_score(feature_df)

        model_summary = {}
        importance_table = pd.DataFrame()

        if strategy_type == "机器学习评分策略":
            feature_df, model_result, importance_table = MODEL_AGENT.fit_ridge(
                df=feature_df,
                feature_cols=FeatureAgent.FEATURE_COLUMNS,
                target_col="future_return",
                train_ratio=float(train_ratio),
                alpha=float(ridge_alpha)
            )

            model_summary = {
                "模型类型": "Numpy Ridge Regression",
                "预测目标": f"未来 {int(horizon)} 日收益",
                "训练样本数": model_result.train_rows,
                "测试样本数": model_result.test_rows,
                "训练相关系数": f"{model_result.train_corr:.4f}" if not np.isnan(model_result.train_corr) else "NaN",
                "测试相关系数": f"{model_result.test_corr:.4f}" if not np.isnan(model_result.test_corr) else "NaN",
                "训练MSE": f"{model_result.train_mse:.8f}",
                "测试MSE": f"{model_result.test_mse:.8f}",
                "Ridge alpha": float(ridge_alpha)
            }

        signal_df = STRATEGY_AGENT.add_strategy_signal(
            df=feature_df,
            strategy_type=strategy_type,
            short_window=int(short_window),
            long_window=int(long_window),
            threshold=float(ma_threshold),
            factor_threshold=float(factor_threshold),
            ml_threshold=float(ml_threshold)
        )

        result_df = STRATEGY_AGENT.backtest(
            df=signal_df,
            fee_rate=float(fee_rate)
        )

        performance = RISK_AGENT.calculate_performance(result_df)

        summary = {
            "版本": "V4-Agent AKShare + Factor + Ridge ML",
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
            "均线阈值": f"{float(ma_threshold):.2%}",
            "因子阈值": float(factor_threshold),
            "ML阈值": f"{float(ml_threshold):.2%}",
            "预测周期": f"{int(horizon)} 日",
            "训练集比例": f"{float(train_ratio):.2%}",
            "单边交易费率": f"{float(fee_rate):.3%}",
            **model_summary,
            **performance,
            "说明": "结果仅用于技术研究，不构成投资建议。"
        }

        table = REPORT_AGENT.prepare_display_table(result_df, n=60)
        nav_fig = REPORT_AGENT.plot_nav(result_df, symbol, strategy_type)
        price_fig = REPORT_AGENT.plot_price_signal(result_df, symbol, strategy_type)
        score_fig = REPORT_AGENT.plot_score(result_df, strategy_type)

        result_csv = save_csv(result_df)

        if importance_table.empty:
            importance_table = pd.DataFrame([
                {
                    "feature": "N/A",
                    "coefficient": np.nan,
                    "abs_coefficient": np.nan,
                    "说明": "非机器学习策略不产生模型系数。"
                }
            ])

        return summary, table, importance_table, nav_fig, price_fig, score_fig, result_csv

    except Exception as e:
        print(traceback.format_exc())

        return (
            {
                "状态": "失败",
                "错误": str(e),
                "建议": "先检查数据源，再调低模型复杂度或扩大日期区间。"
            },
            pd.DataFrame(),
            pd.DataFrame(),
            None,
            None,
            None,
            None
        )


# ============================================================
# 10. Gradio 页面
# ============================================================

with gr.Blocks(title="A股策略模型 Demo - V4 Agent") as demo:
    gr.Markdown("# A股策略模型 Demo - Agent + 因子 + 机器学习")
    gr.Markdown(
        """
        当前版本为 V4-Agent：在 AKShare `stock_zh_a_daily` 可运行版本基础上，加入轻量 Agent 架构、因子打分策略和自行训练的 Ridge 回归模型。  
        Python 版本保持 3.13。页面输出仅用于策略研究和工程演示，不构成投资建议。
        """
    )

    with gr.Tab("环境诊断"):
        gr.Markdown("检查 Python、Gradio、AKShare、网络状态。")

        diagnose_button = gr.Button("运行环境诊断")
        diagnose_output = gr.JSON(label="环境诊断结果")

        diagnose_button.click(
            fn=environment_diagnosis,
            inputs=[],
            outputs=diagnose_output
        )

    with gr.Tab("数据源检查"):
        gr.Markdown("先测试 AKShare 是否能返回单只股票日线数据。推荐先测试 600519、000001、300750。")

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

    with gr.Tab("Agent 策略回测"):
        gr.Markdown(
            """
            支持三类策略：

            1. 均线策略：使用短均线与长均线生成交易信号；
            2. 因子打分策略：使用动量、反转、波动率、成交量和 RSI 生成综合分数；
            3. 机器学习评分策略：训练 Ridge 回归模型预测未来收益，再用预测分数生成信号。
            """
        )

        with gr.Row():
            symbol = gr.Textbox(
                label="股票代码",
                value="600519"
            )

            start_date = gr.Textbox(
                label="开始日期",
                value="20210101"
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
                choices=["均线策略", "因子打分策略", "机器学习评分策略"],
                value="机器学习评分策略"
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
                minimum=20,
                maximum=250,
                step=1,
                value=60
            )

        with gr.Row():
            ma_threshold = gr.Slider(
                label="均线策略阈值",
                minimum=-0.05,
                maximum=0.10,
                step=0.005,
                value=0.005
            )

            factor_threshold = gr.Slider(
                label="因子打分阈值",
                minimum=-2.0,
                maximum=2.0,
                step=0.1,
                value=0.2
            )

            ml_threshold = gr.Slider(
                label="ML预测收益阈值",
                minimum=-0.05,
                maximum=0.10,
                step=0.0025,
                value=0.0025
            )

        with gr.Row():
            fee_rate = gr.Slider(
                label="单边交易费率",
                minimum=0.0,
                maximum=0.01,
                step=0.0005,
                value=0.001
            )

            horizon = gr.Slider(
                label="预测未来 N 日收益",
                minimum=1,
                maximum=20,
                step=1,
                value=5
            )

            train_ratio = gr.Slider(
                label="训练集比例",
                minimum=0.4,
                maximum=0.9,
                step=0.05,
                value=0.7
            )

            ridge_alpha = gr.Slider(
                label="Ridge 正则强度",
                minimum=0.0,
                maximum=100.0,
                step=1.0,
                value=10.0
            )

        run_button = gr.Button("运行 Agent 回测")

        summary_output = gr.JSON(label="回测摘要")
        table_output = gr.Dataframe(label="最近 60 个交易日")
        importance_output = gr.Dataframe(label="模型特征重要性 / 系数")
        nav_plot_output = gr.Plot(label="净值曲线")
        price_plot_output = gr.Plot(label="价格与信号")
        score_plot_output = gr.Plot(label="策略分数")
        file_output = gr.File(label="下载完整回测结果 CSV")

        run_button.click(
            fn=run_agent_backtest,
            inputs=[
                symbol,
                start_date,
                end_date,
                adjust_label,
                strategy_type,
                short_window,
                long_window,
                ma_threshold,
                factor_threshold,
                ml_threshold,
                fee_rate,
                horizon,
                train_ratio,
                ridge_alpha
            ],
            outputs=[
                summary_output,
                table_output,
                importance_output,
                nav_plot_output,
                price_plot_output,
                score_plot_output,
                file_output
            ]
        )

    with gr.Tab("项目说明"):
        gr.Markdown(
            """
            ## 当前版本：V4-Agent

            当前版本在原 AKShare 单股回测基础上增加了 Agent 化设计：

            1. `DataAgent`：读取和清洗 AKShare 日线数据；
            2. `FeatureAgent`：构造技术因子；
            3. `ModelAgent`：训练 Ridge 回归模型；
            4. `StrategyAgent`：生成信号并回测；
            5. `RiskAgent`：计算收益、波动、夏普、回撤、胜率和换手；
            6. `ReportAgent`：生成图表、表格和 CSV。

            ## 当前算法

            当前支持三类策略：

            1. 均线策略；
            2. 因子打分策略；
            3. 机器学习评分策略。

            机器学习部分采用自实现 Ridge 回归，不依赖 scikit-learn，适合 Python 3.13 和 Hugging Face Space 轻量部署。

            ## 风险和限制

            当前仍然是研究原型，不是实盘系统。

            尚未处理：

            1. 停牌；
            2. 涨跌停无法成交；
            3. ST 股票过滤；
            4. 滑点和冲击成本；
            5. 多股票横截面组合；
            6. 行业中性化；
            7. 滚动训练；
            8. 严格样本外验证。

            ## 下一阶段

            下一阶段建议做 V5：

            1. 多股票池读取；
            2. 横截面因子排名；
            3. Top-K 组合；
            4. 滚动训练；
            5. 模型仓库保存和加载。
            """
        )


if __name__ == "__main__":
    demo.launch()