import tempfile
import traceback
import os
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import html
import urllib.parse
import xml.etree.ElementTree as ET

import gradio as gr
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


TRADING_DAYS_PER_YEAR = 252


def env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except Exception:
        return default


def env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except Exception:
        return default


MAX_ANALYSIS_WORKERS = max(1, env_int("ASHARE_MAX_WORKERS", 4))
CACHE_TTL_SECONDS = max(0, env_int("ASHARE_CACHE_TTL_SECONDS", 6 * 60 * 60))
CACHE_DIR = Path(os.getenv("ASHARE_CACHE_DIR", "/tmp/ashare_strategy_cache"))
NEWS_TIMEOUT_SECONDS = max(2.0, env_float("ASHARE_NEWS_TIMEOUT_SECONDS", 6.0))
NEWS_LOOKBACK_DAYS = max(1, env_int("ASHARE_NEWS_LOOKBACK_DAYS", 14))
NEWS_MAX_ITEMS = max(3, env_int("ASHARE_NEWS_MAX_ITEMS", 8))
DEFAULT_LOOKBACK_DAYS = max(1, env_int("ASHARE_DEFAULT_LOOKBACK_DAYS", 100))
INDICATOR_WARMUP_DAYS = max(180, env_int("ASHARE_INDICATOR_WARMUP_DAYS", 320))
NEWS_LLM_API_KEY = os.getenv("ASHARE_NEWS_LLM_API_KEY", "").strip()
NEWS_LLM_URL = os.getenv("ASHARE_NEWS_LLM_URL", "https://api.openai.com/v1/chat/completions")
NEWS_LLM_MODEL = os.getenv("ASHARE_NEWS_LLM_MODEL", "gpt-4o-mini")
NEWS_LLM_TIMEOUT_SECONDS = max(10.0, env_float("ASHARE_NEWS_LLM_TIMEOUT_SECONDS", 35.0))
NEWS_LLM_BATCH_SIZE = max(3, env_int("ASHARE_NEWS_LLM_MAX_ITEMS", 8))
NEWS_LLM_MAX_ITEMS = NEWS_LLM_BATCH_SIZE  # 兼容旧环境变量名
TOP_STOCKS_API_URL = os.getenv(
    "ASHARE_TOP_STOCKS_API_URL",
    "https://hujka-a-share-top-stocks-api.hf.space/api/top_stocks",
)
TOP_STOCKS_API_TIMEOUT_SECONDS = max(3.0, env_float("ASHARE_TOP_STOCKS_API_TIMEOUT_SECONDS", 10.0))
FREE_CHAT_MODEL = os.getenv(
    "ASHARE_FREE_CHAT_MODEL",
    "meta-llama/Llama-3.1-8B-Instruct:groq",
)
NEWS_HF_MODEL = os.getenv(
    "ASHARE_NEWS_HF_MODEL",
    "meta-llama/Llama-3.1-8B-Instruct:groq",
)
FREE_CHAT_MODEL_FALLBACKS = [
    m.strip()
    for m in os.getenv(
        "ASHARE_FREE_CHAT_MODEL_FALLBACKS",
        "meta-llama/Llama-3.1-8B-Instruct:groq,Qwen/Qwen2.5-7B-Instruct:together,microsoft/Phi-3-mini-4k-instruct:featherless-ai,openai/gpt-oss-20b:fastest",
    ).split(",")
    if m.strip()
]
NEWS_HF_MODEL_FALLBACKS = [
    m.strip()
    for m in os.getenv(
        "ASHARE_NEWS_HF_MODEL_FALLBACKS",
        "meta-llama/Llama-3.1-8B-Instruct:groq,Qwen/Qwen2.5-7B-Instruct:together,Qwen/Qwen2.5-1.5B-Instruct:together,microsoft/Phi-3-mini-4k-instruct:featherless-ai",
    ).split(",")
    if m.strip()
]
_HF_LLM_LAST_ERROR = ""
def is_hf_space_runtime() -> bool:
    return bool(
        os.getenv("SPACE_ID")
        or os.getenv("SPACE_REPO_NAME")
        or os.getenv("SYSTEM") == "spaces"
    )


def _read_hf_token_from_cache_files() -> str:
    candidates = [
        Path.home() / ".cache" / "huggingface" / "token",
        Path.home() / ".huggingface" / "token",
    ]
    for path in candidates:
        try:
            if path.exists():
                token = path.read_text(encoding="utf-8").strip()
                if token:
                    return token
        except Exception:
            continue
    return ""


def get_hf_token() -> str:
    for env_name in (
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "HUGGINGFACEHUB_API_TOKEN",
        "HF_API_TOKEN",
        "HUB_TOKEN",
    ):
        token = os.getenv(env_name, "").strip()
        if token:
            return token

    token = _read_hf_token_from_cache_files()
    if token:
        return token

    try:
        from huggingface_hub import get_token

        token = get_token()
        if token:
            return str(token).strip()
    except Exception:
        pass
    return ""


HF_TOKEN = get_hf_token()
HF_ROUTER_CHAT_URL = os.getenv(
    "ASHARE_HF_ROUTER_URL",
    "https://router.huggingface.co/v1/chat/completions",
)
HF_LEGACY_INFERENCE_URL = os.getenv(
    "ASHARE_HF_LEGACY_INFERENCE_URL",
    "https://api-inference.huggingface.co/models/{model}",
)
_ENABLE_HF_FREE_CHAT_RAW = os.getenv("ASHARE_ENABLE_HF_FREE_CHAT", "auto").strip().lower()
HF_CHAT_TIMEOUT_SECONDS = max(5.0, env_float("ASHARE_HF_CHAT_TIMEOUT_SECONDS", 25.0))
HF_CHAT_MAX_TOKENS = max(120, env_int("ASHARE_HF_CHAT_MAX_TOKENS", 420))


def hf_free_chat_enabled() -> bool:
    if _ENABLE_HF_FREE_CHAT_RAW in {"0", "false", "no", "off"}:
        return False
    if _ENABLE_HF_FREE_CHAT_RAW in {"1", "true", "yes", "on"}:
        return True
    # Space 运行时即使用户未配 HF_TOKEN，也尝试 InferenceClient 内置鉴权
    return bool(get_hf_token()) or is_hf_space_runtime()


def set_hf_llm_last_error(message: str) -> None:
    global _HF_LLM_LAST_ERROR
    _HF_LLM_LAST_ERROR = str(message or "").strip()[:320]


def get_hf_llm_last_error() -> str:
    return _HF_LLM_LAST_ERROR


def normalize_hf_chat_model(model_name: str) -> str:
    """保留 Router 的 provider 后缀（如 :groq）；仅用于去空白。"""
    return str(model_name or "").strip()


def legacy_hf_model_id(model_name: str) -> str:
    """旧版 api-inference 仅接受 repo id，不含 :provider。"""
    base = normalize_hf_chat_model(model_name)
    if ":" in base:
        return base.split(":", 1)[0].strip()
    return base


def fetch_hf_router_model_ids(token: str, limit: int = 20) -> List[str]:
    if not token:
        return []
    import requests

    try:
        response = requests.get(
            "https://router.huggingface.co/v1/models",
            headers={"Authorization": f"Bearer {token}"},
            timeout=15,
        )
        if response.status_code >= 400:
            return []
        payload = response.json()
        models = []
        for item in payload.get("data", []):
            model_id = str(item.get("id", "")).strip()
            if model_id:
                models.append(model_id)
        return models[:limit]
    except Exception:
        return []


def hf_chat_model_candidates(news: bool = False) -> List[str]:
    base = (
        [NEWS_HF_MODEL] + NEWS_HF_MODEL_FALLBACKS
        if news
        else [FREE_CHAT_MODEL] + FREE_CHAT_MODEL_FALLBACKS
    )
    token = get_hf_token()
    discovered = fetch_hf_router_model_ids(token, limit=12) if token else []
    merged = list(dict.fromkeys(discovered + base))
    return [m for m in merged if m]


def _format_hf_call_error(exc: Exception) -> str:
    try:
        from huggingface_hub.errors import HfHubHTTPError

        if isinstance(exc, HfHubHTTPError):
            status = getattr(getattr(exc, "response", None), "status_code", None)
            body = str(exc)
            if status:
                return f"HTTP {status}: {body[:180]}"
    except Exception:
        pass
    return f"{type(exc).__name__}: {str(exc)[:180]}"


def extract_chat_completion_text(data: object) -> Optional[str]:
    if not isinstance(data, dict):
        return None

    choices = data.get("choices")
    if isinstance(choices, list) and choices:
        message = choices[0].get("message", {})
        if isinstance(message, dict):
            content = str(message.get("content", "")).strip()
            if content:
                return content

    generated = str(data.get("generated_text", "")).strip()
    return generated or None


def call_hf_legacy_messages(
    messages: List[Dict[str, str]],
    model_name: str,
    max_tokens: int = 700,
    timeout_seconds: Optional[float] = None,
) -> Optional[str]:
    token = get_hf_token()
    if not token:
        return None

    import requests

    timeout_seconds = timeout_seconds or max(NEWS_LLM_TIMEOUT_SECONDS, HF_CHAT_TIMEOUT_SECONDS)
    prompt_parts = []
    for item in messages:
        role = str(item.get("role", "user")).strip()
        content = str(item.get("content", "")).strip()
        if content:
            prompt_parts.append(f"[{role}]\n{content}")
    prompt = "\n\n".join(prompt_parts)
    url = HF_LEGACY_INFERENCE_URL.format(model=urllib.parse.quote(legacy_hf_model_id(model_name), safe=""))

    try:
        response = requests.post(
            url,
            headers={"Authorization": f"Bearer {token}"},
            json={
                "inputs": prompt,
                "parameters": {
                    "max_new_tokens": max_tokens,
                    "temperature": 0,
                    "return_full_text": False,
                },
            },
            timeout=timeout_seconds,
        )
        if response.status_code in {503, 429, 402}:
            set_hf_llm_last_error(f"legacy HTTP {response.status_code}: {response.text[:120]}")
            return None
        response.raise_for_status()
        data = response.json()
        if isinstance(data, list) and data:
            text = str(data[0].get("generated_text", "")).strip()
            return text or None
        return extract_chat_completion_text(data)
    except Exception as exc:
        set_hf_llm_last_error(f"legacy {_format_hf_call_error(exc)}")
        return None


def call_hf_router_messages(
    messages: List[Dict[str, str]],
    model_name: str,
    max_tokens: int = 700,
    timeout_seconds: Optional[float] = None,
) -> Optional[str]:
    import requests

    timeout_seconds = timeout_seconds or max(NEWS_LLM_TIMEOUT_SECONDS, HF_CHAT_TIMEOUT_SECONDS)
    explicit_token = get_hf_token()
    routed_model = normalize_hf_chat_model(model_name)
    if not routed_model:
        set_hf_llm_last_error("模型名为空")
        return None

    errors: List[str] = []
    payload = {
        "model": routed_model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
    }

    client_attempts: List[Dict[str, object]] = []
    if explicit_token:
        client_attempts.append({"api_key": explicit_token})
        client_attempts.append({
            "api_key": explicit_token,
            "base_url": "https://router.huggingface.co/v1",
        })
    if is_hf_space_runtime():
        client_attempts.append({})

    for client_kwargs in client_attempts:
        try:
            from huggingface_hub import InferenceClient

            client = InferenceClient(
                timeout=timeout_seconds,
                **client_kwargs,
            )
            completion = client.chat.completions.create(**payload)
            choices = getattr(completion, "choices", None) or []
            if choices:
                message = getattr(choices[0], "message", None)
                content = getattr(message, "content", None) if message is not None else None
                if content:
                    set_hf_llm_last_error("")
                    return str(content).strip()
        except Exception as exc:
            label = "router-client" if client_kwargs.get("base_url") else "inference-client"
            errors.append(f"{routed_model} {label}: {_format_hf_call_error(exc)}")

    if explicit_token:
        try:
            response = requests.post(
                HF_ROUTER_CHAT_URL,
                headers={
                    "Authorization": f"Bearer {explicit_token}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=timeout_seconds,
            )
            if response.status_code >= 400:
                errors.append(
                    f"{routed_model} router HTTP {response.status_code}: {response.text[:160]}"
                )
            else:
                content = extract_chat_completion_text(response.json())
                if content:
                    set_hf_llm_last_error("")
                    return content
        except Exception as exc:
            errors.append(f"{routed_model} router: {_format_hf_call_error(exc)}")

    legacy_content = call_hf_legacy_messages(
        messages=messages,
        model_name=legacy_hf_model_id(routed_model),
        max_tokens=max_tokens,
        timeout_seconds=timeout_seconds,
    )
    if legacy_content:
        set_hf_llm_last_error("")
        return legacy_content

    if errors:
        set_hf_llm_last_error("；".join(errors[:3]))
    return None


def probe_hf_llm_chat() -> Dict[str, object]:
    if not get_hf_token() and not is_hf_space_runtime():
        return {"ok": False, "error": "未检测到 HF_TOKEN"}

    models_tried = []
    errors = []
    for test_model in hf_chat_model_candidates(news=True)[:6]:
        models_tried.append(test_model)
        content = call_hf_router_messages(
            messages=[{"role": "user", "content": "只回复一个词：OK"}],
            model_name=test_model,
            max_tokens=32,
            timeout_seconds=25.0,
        )
        if content:
            return {
                "ok": True,
                "model_tried": test_model,
                "models_tried": models_tried,
                "preview": content[:120],
                "last_error": "",
            }
        err = get_hf_llm_last_error()
        if err:
            errors.append(f"{test_model}: {err}")

    return {
        "ok": False,
        "model_tried": models_tried[-1] if models_tried else "",
        "models_tried": models_tried,
        "preview": "",
        "last_error": " | ".join(errors[:3]) or get_hf_llm_last_error(),
    }

REPO_ROOT = Path(__file__).resolve().parent
QUANTLAB_SCORES_PATH = REPO_ROOT / "artifacts" / "scores" / "latest_scores.csv"
QUANTLAB_MANIFEST_PATH = REPO_ROOT / "artifacts" / "production_manifest.json"
_QUANTLAB_SCORES_CACHE: Dict[str, Dict] = {}
_QUANTLAB_SCORES_MTIME: float = 0.0
_QUANTLAB_MANIFEST_CACHE: Dict[str, object] = {}


def china_now() -> datetime:
    try:
        from zoneinfo import ZoneInfo

        return datetime.now(ZoneInfo("Asia/Shanghai"))
    except Exception:
        return datetime.now()


def default_end_date_text() -> str:
    return china_now().strftime("%Y%m%d")


def default_start_date_text() -> str:
    return (china_now() - timedelta(days=DEFAULT_LOOKBACK_DAYS)).strftime("%Y%m%d")


def news_analysis_date_range(end_date: Optional[str] = None) -> Tuple[str, str]:
    """新闻只分析近 N 天（默认 14 天），与行情回看区间分离。"""
    end_text = clamp_future_end_date(end_date or default_end_date_text())
    end = pd.to_datetime(normalize_date(end_text), format="%Y%m%d")
    start = end - pd.Timedelta(days=NEWS_LOOKBACK_DAYS)
    return start.strftime("%Y%m%d"), end_text


# ============================================================
# 0. 产品定位
# ============================================================
#
# V6 家庭版 A股 / ETF 智能辅助决策系统
#
# 面向用户：
# - 长期炒股，但不想看复杂代码和模型参数的人；
# - 输入几个股票/ETF代码；
# - 输入当前持仓；
# - 系统结合技术面、持仓风险、新闻要点，输出：
#   买入、持有、观察、减仓、卖出，以及仓位调整建议。
#
# 设计原则：
# 1. Python 3.13 兼容；
# 2. 保持 AKShare 数据源；
# 3. 支持 A 股和 ETF；
# 4. 左栏为候选推荐，右栏为主分析区；
# 5. 新闻只作为辅助调整，不直接替代技术面和风险判断；
# 6. 所有输出均为辅助决策，不构成投资建议。


# ============================================================
# 1. 基础工具
# ============================================================

def normalize_symbol(symbol: str) -> str:
    if symbol is None:
        return ""

    symbol = str(symbol).strip().lower()
    symbol = symbol.replace(".sh", "")
    symbol = symbol.replace(".sz", "")
    symbol = symbol.replace("sh", "")
    symbol = symbol.replace("sz", "")
    symbol = symbol.zfill(6)

    if len(symbol) != 6 or not symbol.isdigit():
        raise ValueError(f"股票/ETF代码格式错误：{symbol}。请输入 6 位代码，例如 600519、000001、510300、159915。")

    return symbol


def normalize_date(date_text: str) -> str:
    if date_text is None or str(date_text).strip() == "":
        raise ValueError("日期不能为空。")

    text = str(date_text).strip()
    text = text.replace("-", "")
    text = text.replace("/", "")

    if len(text) != 8 or not text.isdigit():
        raise ValueError("日期格式错误，请使用 YYYYMMDD 或 YYYY-MM-DD，例如 20240101。")

    return text


def clamp_future_end_date(end_date: str) -> str:
    end = pd.to_datetime(normalize_date(end_date), format="%Y%m%d")
    today = pd.to_datetime(default_end_date_text(), format="%Y%m%d")

    if end > today:
        return today.strftime("%Y%m%d")

    return end.strftime("%Y%m%d")


def validate_date_range(start_date: str, end_date: str, min_days: int = 0):
    start = pd.to_datetime(normalize_date(start_date), format="%Y%m%d")
    end = pd.to_datetime(normalize_date(end_date), format="%Y%m%d")

    if start > end:
        raise ValueError("开始日期不能晚于结束日期。")

    if min_days > 0 and (end - start).days < min_days:
        raise ValueError(f"日期区间太短，建议至少覆盖 {min_days} 个自然日。")


def normalize_requested_date_range(start_date: str, end_date: str) -> Tuple[str, str]:
    start_date = normalize_date(start_date)
    end_date = clamp_future_end_date(end_date)
    validate_date_range(start_date, end_date, min_days=0)
    return start_date, end_date


def warmup_start_date(start_date: str) -> str:
    start = pd.to_datetime(normalize_date(start_date), format="%Y%m%d")
    return (start - pd.Timedelta(days=INDICATOR_WARMUP_DAYS)).strftime("%Y%m%d")


def date_for_news_query(date_text: str) -> str:
    return pd.to_datetime(normalize_date(date_text), format="%Y%m%d").strftime("%Y-%m-%d")


def next_date_for_news_query(date_text: str) -> str:
    date_value = pd.to_datetime(normalize_date(date_text), format="%Y%m%d")
    return (date_value + pd.Timedelta(days=1)).strftime("%Y-%m-%d")


def display_signal_window(df: pd.DataFrame, start_date: str, end_date: str) -> pd.DataFrame:
    if df is None or df.empty or "date" not in df.columns:
        return df

    start = pd.to_datetime(normalize_date(start_date), format="%Y%m%d")
    end = pd.to_datetime(normalize_date(end_date), format="%Y%m%d")

    window = df[(df["date"] >= start) & (df["date"] <= end)].copy()

    if not window.empty:
        return window

    before_end = df[df["date"] <= end].copy()
    if not before_end.empty:
        return before_end.tail(30)

    return df.tail(30).copy()


def to_akshare_stock_symbol(symbol: str) -> str:
    symbol = normalize_symbol(symbol)

    if symbol.startswith(("5", "6", "9")):
        return f"sh{symbol}"

    return f"sz{symbol}"


def to_sina_stock_symbol(symbol: str) -> str:
    return to_akshare_stock_symbol(symbol)


def is_probable_etf(symbol: str) -> bool:
    symbol = normalize_symbol(symbol)

    if symbol.startswith((
        "510", "511", "512", "513", "515", "516", "517", "518",
        "560", "561", "562", "563", "588"
    )):
        return True

    if symbol.startswith(("159", "150", "161", "162")):
        return True

    return False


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


def map_adjust_label_for_stock(adjust_label: str) -> str:
    if adjust_label == "前复权":
        return "qfq"

    if adjust_label == "后复权":
        return "hfq"

    return ""


def map_adjust_label_for_etf(adjust_label: str) -> str:
    if adjust_label == "前复权":
        return "qfq"

    if adjust_label == "后复权":
        return "hfq"

    return ""


def adjust_cache_token(adjust_label: str) -> str:
    return map_adjust_label_for_stock(adjust_label) or "none"


def calculate_max_drawdown(nav: pd.Series) -> float:
    running_max = nav.cummax()
    drawdown = nav / running_max - 1
    return float(drawdown.min())


def save_csv(df: pd.DataFrame) -> str:
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
    tmp.close()
    df.to_csv(tmp.name, index=False, encoding="utf-8-sig")
    return tmp.name


def safe_pct(x) -> str:
    try:
        if pd.isna(x):
            return "NaN"
        return f"{float(x):.2%}"
    except Exception:
        return "NaN"


def safe_float(x, default=np.nan):
    try:
        return float(x)
    except Exception:
        return default


def parse_symbol_text(symbol_text: str) -> List[str]:
    if symbol_text is None or str(symbol_text).strip() == "":
        return []

    text = str(symbol_text)
    text = text.replace("，", ",")
    text = text.replace("\n", ",")

    symbols = []

    for item in text.split(","):
        item = item.strip()
        if item:
            symbols.append(normalize_symbol(item))

    return list(dict.fromkeys(symbols))


def parse_holdings_text(holdings_text: str) -> Dict[str, float]:
    """
    支持格式：

    600519,20
    300750,15
    510300,30

    或：

    600519:20
    300750:15
    510300:30

    数字代表当前仓位百分比。
    """
    holdings = {}

    if holdings_text is None or str(holdings_text).strip() == "":
        return holdings

    lines = str(holdings_text).replace("，", ",").splitlines()

    for line in lines:
        line = line.strip()

        if not line:
            continue

        if ":" in line:
            parts = line.split(":")
        else:
            parts = line.split(",")

        if len(parts) < 2:
            continue

        symbol = normalize_symbol(parts[0])
        weight = safe_float(parts[1], 0.0)

        if weight > 1:
            weight = weight / 100.0

        weight = max(0.0, min(float(weight), 1.0))

        holdings[symbol] = weight

    return holdings


def risk_preference_params(risk_preference: str) -> Dict[str, float]:
    """
    控制仓位建议和风险阈值。
    """
    if risk_preference == "稳健":
        return {
            "max_single_stock_weight": 0.15,
            "max_single_etf_weight": 0.30,
            "base_buy_weight": 0.08,
            "base_hold_weight": 0.10,
            "risk_penalty": 1.25,
            "score_buy": 72,
            "score_watch": 58,
            "score_reduce": 42,
            "score_sell": 30,
        }

    if risk_preference == "激进":
        return {
            "max_single_stock_weight": 0.30,
            "max_single_etf_weight": 0.45,
            "base_buy_weight": 0.18,
            "base_hold_weight": 0.20,
            "risk_penalty": 0.85,
            "score_buy": 65,
            "score_watch": 52,
            "score_reduce": 35,
            "score_sell": 25,
        }

    return {
        "max_single_stock_weight": 0.22,
        "max_single_etf_weight": 0.38,
        "base_buy_weight": 0.12,
        "base_hold_weight": 0.15,
        "risk_penalty": 1.0,
        "score_buy": 68,
        "score_watch": 55,
        "score_reduce": 38,
        "score_sell": 28,
    }


# ============================================================
# 2. 环境诊断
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
            import time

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

    result["recommendation_chat"] = {
        "enabled": hf_free_chat_enabled(),
        "has_hf_token": bool(get_hf_token()),
        "is_hf_space": is_hf_space_runtime(),
        "primary_model": FREE_CHAT_MODEL,
        "fallback_models": FREE_CHAT_MODEL_FALLBACKS,
        "router_url": HF_ROUTER_CHAT_URL,
    }
    result["news_llm"] = {
        "available": NEWS_AGENT.news_llm_available(),
        "hf_free_chat": hf_free_chat_enabled(),
        "has_hf_token": bool(get_hf_token()),
        "is_hf_space": is_hf_space_runtime(),
        "has_external_api_key": NEWS_AGENT.news_llm_api_available(),
        "hf_models": hf_chat_model_candidates(news=True)[:8],
        "batch_size_per_call": NEWS_LLM_BATCH_SIZE,
        "scores_all_fetched_news": True,
        "last_error": get_hf_llm_last_error(),
        "setup_hint": (
            "Space → Settings → Repository secrets → 新建 HF_TOKEN（需勾选 Inference）。"
            if is_hf_space_runtime() and not get_hf_token()
            else ""
        ),
    }
    if get_hf_token() or is_hf_space_runtime():
        result["news_llm_probe"] = probe_hf_llm_chat()

    try:
        from quantlab.online_scoring import online_scoring_enabled
        from quantlab.space_bundle import validate_inference_bundle

        missing, present = validate_inference_bundle()
        result["quantlab_inference"] = {
            "online_scoring_enabled": online_scoring_enabled(),
            "bundle_ok": not missing,
            "missing_required_files": missing,
            "present_files": sorted(present),
            "note": "QuantLab 量化模型与新闻/推荐 LLM 是两条独立链路；任一链路失败时另一条仍可工作。",
        }
    except Exception as e:
        result["quantlab_inference"] = {
            "bundle_ok": False,
            "error_type": type(e).__name__,
            "error": str(e),
        }

    test_url("test_huggingface_network", "https://huggingface.co")
    test_url("test_hf_router", "https://router.huggingface.co")
    test_url("test_eastmoney_base", "https://push2his.eastmoney.com")
    test_url("test_sina_base", "https://finance.sina.com.cn")
    test_url("test_sina_finance", "https://finance.sina.com.cn")

    return result


# ============================================================
# 3. DataAgent：A股 / ETF 数据读取
# ============================================================

@dataclass
class DataAgentConfig:
    retry_times: int = 2
    min_rows: int = 1
    retry_backoff_seconds: float = 0.8
    cache_ttl_seconds: int = CACHE_TTL_SECONDS
    cache_dir: str = str(CACHE_DIR)


class DataAgent:
    def __init__(self, config: Optional[DataAgentConfig] = None):
        self.config = config or DataAgentConfig()
        self.cache_dir = Path(self.config.cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def cache_path(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        adjust_label: str
    ) -> Path:
        symbol = normalize_symbol(symbol)
        start_date = normalize_date(start_date)
        end_date = normalize_date(end_date)
        adjust = adjust_cache_token(adjust_label)
        return self.cache_dir / f"daily_{symbol}_{start_date}_{end_date}_{adjust}.pkl"

    def read_disk_cache(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        adjust_label: str
    ) -> Optional[pd.DataFrame]:
        if self.config.cache_ttl_seconds <= 0:
            return None

        path = self.cache_path(symbol, start_date, end_date, adjust_label)

        if not path.exists():
            return None

        try:
            if time.time() - path.stat().st_mtime > self.config.cache_ttl_seconds:
                return None

            df = pd.read_pickle(path)

            if isinstance(df, pd.DataFrame) and not df.empty:
                df.attrs["cache_hit"] = "disk"
                return df

        except Exception:
            return None

        return None

    def write_disk_cache(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        adjust_label: str,
        df: pd.DataFrame
    ):
        if self.config.cache_ttl_seconds <= 0 or df is None or df.empty:
            return

        try:
            path = self.cache_path(symbol, start_date, end_date, adjust_label)
            tmp_path = path.with_name(
                f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
            )
            df.to_pickle(tmp_path)
            os.replace(tmp_path, path)
        except Exception:
            pass

    @staticmethod
    def standardize_dataframe(df: pd.DataFrame, symbol: str, asset_type: str) -> pd.DataFrame:
        symbol = normalize_symbol(symbol)

        if df is None or df.empty:
            raise ValueError(f"{symbol} 返回空数据。")

        df = df.copy()

        rename_map = {
            "日期": "date",
            "开盘": "open",
            "收盘": "close",
            "最高": "high",
            "最低": "low",
            "成交量": "volume",
            "成交额": "amount",
            "振幅": "amplitude",
            "涨跌幅": "pct_chg",
            "涨跌额": "change",
            "换手率": "turnover",
            "date": "date",
            "open": "open",
            "close": "close",
            "high": "high",
            "low": "low",
            "volume": "volume",
            "amount": "amount",
            "turnover": "turnover",
        }

        df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

        required_cols = ["date", "open", "high", "low", "close"]
        missing_cols = [col for col in required_cols if col not in df.columns]

        if missing_cols:
            raise ValueError(
                f"{symbol} 字段缺失：{missing_cols}。当前字段：{list(df.columns)}"
            )

        for col in ["volume", "amount", "turnover", "amplitude", "pct_chg", "change"]:
            if col not in df.columns:
                df[col] = np.nan

        df["symbol"] = symbol
        df["asset_type"] = asset_type
        df["date"] = pd.to_datetime(df["date"])

        numeric_cols = [
            "open",
            "high",
            "low",
            "close",
            "volume",
            "amount",
            "turnover",
            "amplitude",
            "pct_chg",
            "change",
        ]

        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        df = df.sort_values("date").reset_index(drop=True)
        df = df.dropna(subset=["open", "high", "low", "close"])

        return df

    def fetch_stock_daily(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        adjust_label: str
    ) -> pd.DataFrame:
        import akshare as ak

        symbol = normalize_symbol(symbol)
        ak_symbol = to_akshare_stock_symbol(symbol)
        start_date = normalize_date(start_date)
        end_date = normalize_date(end_date)
        adjust = map_adjust_label_for_stock(adjust_label)

        stock_sources = [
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
        ]

        last_error = None
        errors: List[str] = []

        for source_name, fetcher in stock_sources:
            for attempt in range(1, self.config.retry_times + 1):
                try:
                    df = fetcher()
                    if df is None or df.empty:
                        raise ValueError(f"{symbol} 返回空数据")

                    df = self.standardize_dataframe(df, symbol, asset_type="股票")

                    if len(df) < self.config.min_rows:
                        raise ValueError(f"{symbol} 可用数据过少，仅 {len(df)} 行。")

                    df.attrs["source"] = source_name
                    df.attrs["asset_type"] = "股票"
                    df.attrs["ak_symbol"] = ak_symbol
                    return df

                except Exception as e:
                    last_error = e
                    if attempt >= self.config.retry_times:
                        errors.append(f"{source_name}: {type(e).__name__}: {e}")
                    if attempt < self.config.retry_times:
                        time.sleep(self.config.retry_backoff_seconds * attempt)

        detail = "\n".join(errors[-4:]) if errors else f"{type(last_error).__name__}: {last_error}"
        raise ValueError(
            "股票日线读取失败。\n"
            f"股票代码：{symbol}\n"
            f"AKShare代码：{ak_symbol}\n"
            f"已尝试：{', '.join(name for name, _ in stock_sources)}\n"
            f"错误摘要：\n{detail}"
        )

    def fetch_etf_daily(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        adjust_label: str
    ) -> pd.DataFrame:
        import akshare as ak

        symbol = normalize_symbol(symbol)
        ak_symbol = to_akshare_stock_symbol(symbol)
        start_date = normalize_date(start_date)
        end_date = normalize_date(end_date)
        adjust = map_adjust_label_for_etf(adjust_label)

        sources = [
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
        ]

        last_error = None
        errors: List[str] = []

        for source_name, fetcher in sources:
            for attempt in range(1, self.config.retry_times + 1):
                try:
                    df = fetcher()
                    if df is None or df.empty:
                        raise ValueError(f"{symbol} 返回空数据")

                    df = self.standardize_dataframe(df, symbol, asset_type="ETF")

                    if len(df) < self.config.min_rows:
                        raise ValueError(f"{symbol} ETF 可用数据过少，仅 {len(df)} 行。")

                    df.attrs["source"] = source_name
                    df.attrs["asset_type"] = "ETF"
                    df.attrs["ak_symbol"] = ak_symbol
                    return df

                except Exception as e:
                    last_error = e
                    if attempt >= self.config.retry_times:
                        errors.append(f"{source_name}: {type(e).__name__}: {e}")
                    if attempt < self.config.retry_times:
                        time.sleep(self.config.retry_backoff_seconds * attempt)

        detail = "\n".join(errors[-4:]) if errors else f"{type(last_error).__name__}: {last_error}"
        raise ValueError(
            "ETF日线读取失败。\n"
            f"ETF代码：{symbol}\n"
            f"AKShare代码：{ak_symbol}\n"
            f"已尝试：{', '.join(name for name, _ in sources)}\n"
            f"错误摘要：\n{detail}"
        )

    def fetch_daily(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        adjust_label: str
    ) -> pd.DataFrame:
        validate_date_range(start_date, end_date, min_days=0)

        symbol = normalize_symbol(symbol)
        start_date = normalize_date(start_date)
        end_date = normalize_date(end_date)

        cached_df = self.read_disk_cache(symbol, start_date, end_date, adjust_label)
        if cached_df is not None:
            return cached_df

        if is_probable_etf(symbol):
            df = self.fetch_etf_daily(symbol, start_date, end_date, adjust_label)
        else:
            df = self.fetch_stock_daily(symbol, start_date, end_date, adjust_label)

        self.write_disk_cache(symbol, start_date, end_date, adjust_label, df)
        return df


DATA_AGENT = DataAgent()


@lru_cache(maxsize=128)
def fetch_daily_cached(
    symbol: str,
    start_date: str,
    end_date: str,
    adjust_label: str
) -> pd.DataFrame:
    return DATA_AGENT.fetch_daily(
        symbol=symbol,
        start_date=start_date,
        end_date=end_date,
        adjust_label=adjust_label
    )


def fetch_asset_daily(symbol: str, start_date: str, end_date: str, adjust_label: str) -> pd.DataFrame:
    return fetch_daily_cached(
        normalize_symbol(symbol),
        normalize_date(start_date),
        normalize_date(end_date),
        adjust_label
    ).copy()


def check_data_source(symbol: str, start_date: str, end_date: str, adjust_label: str):
    try:
        df = fetch_asset_daily(symbol, start_date, end_date, adjust_label)

        summary = {
            "状态": "成功",
            "代码": normalize_symbol(symbol),
            "资产类型": df.attrs.get("asset_type", df["asset_type"].iloc[-1] if "asset_type" in df.columns else ""),
            "数据源": df.attrs.get("source", ""),
            "数据行数": int(len(df)),
            "开始日期": str(df["date"].min().date()),
            "结束日期": str(df["date"].max().date()),
            "字段": list(df.columns)
        }

        table = df.tail(20).copy()
        table["date"] = table["date"].dt.strftime("%Y-%m-%d")

        numeric_cols = [c for c in table.columns if c not in ["date", "symbol", "asset_type"]]

        for col in numeric_cols:
            table[col] = pd.to_numeric(table[col], errors="coerce").round(4)

        return summary, table

    except Exception as e:
        print(traceback.format_exc())
        return {
            "状态": "失败",
            "错误": str(e),
            "结论": "数据源检查失败。请先确认该股票/ETF代码和 AKShare 当前接口是否可用。"
        }, pd.DataFrame()


# ============================================================
# 4. SignalAgent：技术信号
# ============================================================

class SignalAgent:
    def add_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.sort_values("date").copy()

        out["daily_return"] = out["close"].pct_change().fillna(0.0)

        out["ret_5"] = out["close"].pct_change(5)
        out["ret_20"] = out["close"].pct_change(20)
        out["ret_60"] = out["close"].pct_change(60)

        out["volatility_20"] = out["daily_return"].rolling(20).std()
        out["volatility_60"] = out["daily_return"].rolling(60).std()

        for window in [5, 10, 20, 60, 120]:
            out[f"ma_{window}"] = out["close"].rolling(window).mean()
            out[f"ma_gap_{window}"] = out["close"] / (out[f"ma_{window}"] + 1e-12) - 1

        out["volume_ratio_20"] = out["volume"] / (out["volume"].rolling(20).mean() + 1e-12) - 1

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

        rolling_max_120 = out["close"].rolling(120).max()
        out["drawdown_from_120_high"] = out["close"] / (rolling_max_120 + 1e-12) - 1

        out = out.replace([np.inf, -np.inf], np.nan)

        return out

    def latest_metrics(self, df: pd.DataFrame) -> Dict[str, float]:
        latest = df.dropna(subset=["close"]).iloc[-1]

        metrics = {
            "close": safe_float(latest.get("close")),
            "ret_5": safe_float(latest.get("ret_5")),
            "ret_20": safe_float(latest.get("ret_20")),
            "ret_60": safe_float(latest.get("ret_60")),
            "volatility_20": safe_float(latest.get("volatility_20")),
            "ma_gap_20": safe_float(latest.get("ma_gap_20")),
            "ma_gap_60": safe_float(latest.get("ma_gap_60")),
            "ma_gap_120": safe_float(latest.get("ma_gap_120")),
            "volume_ratio_20": safe_float(latest.get("volume_ratio_20")),
            "rsi_14": safe_float(latest.get("rsi_14")),
            "price_position_20": safe_float(latest.get("price_position_20")),
            "drawdown_from_120_high": safe_float(latest.get("drawdown_from_120_high")),
        }

        return metrics


SIGNAL_AGENT = SignalAgent()


# ============================================================
# 4.5 SymbolProfileAgent：代码 → 名称 / 板块
# ============================================================

class SymbolProfileAgent:
    ETF_NAMES = {
        "510300": "沪深300 ETF",
        "510500": "中证500 ETF",
        "159915": "创业板 ETF",
        "588000": "科创50 ETF",
        "510880": "红利 ETF",
        "512890": "红利低波 ETF",
        "515180": "中证红利 ETF",
        "512100": "中证1000 ETF",
    }

    NAME_FALLBACK = {
        "600519": "贵州茅台",
        "300750": "宁德时代",
        "000001": "平安银行",
        "600036": "招商银行",
        "601318": "中国平安",
        "000333": "美的集团",
        "002415": "海康威视",
        "002594": "比亚迪",
        "600276": "恒瑞医药",
        "688981": "中芯国际",
        "000651": "格力电器",
        "300760": "迈瑞医疗",
        "300274": "阳光电源",
    }

    SECTOR_FALLBACK = {
        "600519": "白酒",
        "300750": "电池",
        "000001": "银行",
        "600036": "银行",
        "601318": "保险",
        "000333": "家电行业",
        "002415": "计算机设备",
        "002594": "汽车整车",
        "600276": "化学制药",
        "688981": "半导体",
        "000651": "家电行业",
        "300760": "医疗器械",
        "300274": "光伏设备",
    }

    _EM_STOCK_INFO_FIELDS = (
        "f120,f121,f122,f174,f175,f59,f163,f43,f57,f58,f169,f170,f46,f44,f51,f168,f47,"
        "f164,f116,f60,f45,f52,f50,f48,f167,f117,f71,f161,f49,f530,f135,f136,f137,f138,"
        "f139,f141,f142,f144,f145,f147,f148,f140,f143,f146,f149,f55,f62,f162,f92,f173,f104,"
        "f105,f84,f85,f183,f184,f185,f186,f187,f188,f189,f190,f191,f192,f107,f111,f86,f177,f78,"
        "f110,f262,f263,f264,f267,f268,f255,f256,f257,f258,f127,f199,f128,f198,f259,f260,f261,"
        "f171,f277,f278,f279,f288,f152,f250,f251,f252,f253,f254,f269,f270,f271,f272,f273,f274,"
        "f275,f276,f265,f266,f289,f290,f286,f285,f292,f293,f294,f295,f43"
    )

    def __init__(self):
        self._code_name_map: Optional[Dict[str, str]] = None
        self._sector_cache: Dict[str, str] = {}

    @staticmethod
    def _eastmoney_market_code(symbol: str) -> int:
        return 1 if symbol.startswith("6") else 0

    @staticmethod
    def _clean_profile_text(value: object) -> str:
        text = str(value or "").strip()
        if not text or text in {"--", "-", "nan", "None"}:
            return ""
        return text

    def _profile_from_em_direct(self, symbol: str) -> Dict[str, str]:
        """直接解析东财 push2 接口，避免 akshare 偶发列数不匹配。"""
        try:
            import requests

            market_code = self._eastmoney_market_code(symbol)
            response = requests.get(
                "https://push2.eastmoney.com/api/qt/stock/get",
                params={
                    "fltt": "2",
                    "invt": "2",
                    "fields": self._EM_STOCK_INFO_FIELDS,
                    "secid": f"{market_code}.{symbol}",
                },
                timeout=12,
            )
            response.raise_for_status()
            data = (response.json() or {}).get("data") or {}
            return {
                "name": self._clean_profile_text(data.get("f58")),
                "sector": self._clean_profile_text(data.get("f127")),
            }
        except Exception:
            return {}

    def _ensure_code_name_map(self) -> Dict[str, str]:
        if self._code_name_map is not None:
            return self._code_name_map

        mapping = dict(self.NAME_FALLBACK)

        try:
            import akshare as ak

            loaders = [
                (getattr(ak, "stock_info_sh_name_code", None), ("证券代码", "证券简称")),
                (getattr(ak, "stock_info_sz_name_code", None), ("A股代码", "A股简称")),
            ]

            for loader, (code_col, name_col) in loaders:
                if loader is None:
                    continue
                try:
                    df = loader()
                    if df is None or df.empty:
                        continue
                    for _, row in df.iterrows():
                        try:
                            code = normalize_symbol(str(row[code_col]))
                            name = str(row[name_col]).strip()
                        except Exception:
                            continue
                        if code and name:
                            mapping[code] = name
                except Exception:
                    continue
        except Exception:
            pass

        self._code_name_map = mapping
        return mapping

    def _profile_from_em_akshare(self, symbol: str) -> Dict[str, str]:
        try:
            import akshare as ak

            info = ak.stock_individual_info_em(symbol=symbol)
            if info is None or info.empty:
                return {}

            frame = info.copy()
            if frame.shape[1] >= 2:
                frame = frame.iloc[:, :2]
            frame.columns = ["item", "value"]
            mapping = dict(zip(frame["item"].astype(str), frame["value"].astype(str)))

            name = ""
            for key in ("股票简称", "证券简称", "简称", "股票名称"):
                value = self._clean_profile_text(mapping.get(key, ""))
                if value:
                    name = value
                    break

            sector = ""
            for key in ("行业", "所属行业", "板块", "概念板块"):
                value = self._clean_profile_text(mapping.get(key, ""))
                if value:
                    sector = value
                    break

            return {"name": name, "sector": sector}
        except Exception:
            return {}

    def _profile_from_em(self, symbol: str) -> Dict[str, str]:
        profile = self._profile_from_em_direct(symbol)
        if profile.get("name") or profile.get("sector"):
            return profile
        return self._profile_from_em_akshare(symbol)

    def get_name(self, symbol: str) -> str:
        symbol = normalize_symbol(symbol)

        if symbol in self.ETF_NAMES:
            return self.ETF_NAMES[symbol]

        code_map = self._ensure_code_name_map()
        if symbol in code_map:
            return code_map[symbol]

        em_profile = self._profile_from_em(symbol)
        if em_profile.get("name"):
            return em_profile["name"]

        return symbol

    def get_sector(self, symbol: str) -> str:
        symbol = normalize_symbol(symbol)

        if symbol in self._sector_cache:
            return self._sector_cache[symbol]

        if is_probable_etf(symbol):
            if symbol.startswith(("510", "511", "512", "513", "515", "516", "517", "518", "560", "561", "562", "563", "588")):
                sector = "宽基/策略 ETF"
            elif symbol.startswith(("159", "150", "161", "162")):
                sector = "行业/主题 ETF"
            else:
                sector = "ETF"
            self._sector_cache[symbol] = sector
            return sector

        if symbol in self.SECTOR_FALLBACK:
            sector = self.SECTOR_FALLBACK[symbol]
            self._sector_cache[symbol] = sector
            return sector

        em_profile = self._profile_from_em(symbol)
        sector = em_profile.get("sector", "") or self.SECTOR_FALLBACK.get(symbol, "")
        self._sector_cache[symbol] = sector
        return sector

    def fill_sector_column(self, df: pd.DataFrame) -> pd.DataFrame:
        if df is None or df.empty or "所属板块" not in df.columns or "代码" not in df.columns:
            return df

        for idx, row in df.iterrows():
            if str(row.get("所属板块", "")).strip():
                continue
            symbol = normalize_symbol(str(row.get("代码", "")))
            if not symbol:
                continue
            df.at[idx, "所属板块"] = self.get_sector(symbol)
        return df

    def get_profile(self, symbol: str) -> Dict[str, str]:
        symbol = normalize_symbol(symbol)
        return {
            "代码": symbol,
            "名称": self.get_name(symbol),
            "所属板块": self.get_sector(symbol),
        }


SYMBOL_PROFILE = SymbolProfileAgent()


# ============================================================
# 5. NewsAgent：相关新闻与事件影响
# ============================================================

class NewsAgent:
    """
    新闻 Agent。

    逻辑：
    1. 东方财富个股新闻（AKShare）+ 新浪财经个股页（HTML，最多 2 页）；
    2. 只保留近两周新闻（默认 14 天）；
    3. 抓取到的每条新闻均分批送入 LLM 评分（OpenAI 兼容 API 或 Hugging Face Router），不使用关键词规则；
    4. 新闻最多调整综合分 ±10，避免新闻标题噪声过度影响决策。
    """

    POSITIVE_KEYWORDS = [
        "预增", "增长", "大增", "扭亏", "回购", "增持", "中标", "订单",
        "获批", "突破", "创新高", "分红", "派息", "净流入", "买入评级",
        "上调评级", "机构看好", "扩产", "合作", "战略合作", "并购", "重组",
        "业绩超预期", "超预期", "盈利改善", "龙头", "景气", "复苏", "提振",
        "利好", "强势", "放量上涨"
    ]

    NEGATIVE_KEYWORDS = [
        "预亏", "亏损", "下滑", "大跌", "暴跌", "跌停", "减持", "清仓",
        "处罚", "监管", "问询", "立案", "被查", "诉讼", "退市", "停牌",
        "爆雷", "债务", "违约", "商誉减值", "裁员", "高管离职", "下调评级",
        "风险提示", "不及预期", "产能过剩", "价格战", "毛利率下降", "利空",
        "放量下跌", "资金流出"
    ]

    MACRO_RISK_KEYWORDS = [
        "美联储", "加息", "降息", "通胀", "汇率", "人民币", "关税",
        "地缘", "冲突", "制裁", "出口限制", "流动性", "房地产风险",
        "信用风险", "系统性风险"
    ]

    SINA_NEWS_MAX_PAGES = 2

    GLOBAL_NEWS_SOURCES = [
        ("stock_info_global_cls", "财联社", "财联社电报"),
        ("stock_info_global_ths", "同花顺", "同花顺资讯"),
        ("stock_info_global_em", "东方财富", "东方财富资讯流"),
        ("stock_info_global_sina", "新浪财经", "新浪财经资讯流"),
    ]

    def get_query_name(self, symbol: str) -> str:
        return SYMBOL_PROFILE.get_name(symbol)

    @staticmethod
    def _normalize_news_link(link: str) -> str:
        link = str(link or "").strip()
        if not link:
            return ""
        if link.startswith("//"):
            return "https:" + link
        if link.startswith("/"):
            return "https://finance.sina.com.cn" + link
        return link

    @staticmethod
    def _title_match_keywords(title: str, symbol: str, query_name: str) -> bool:
        title = str(title or "")
        keywords = [symbol]

        if query_name and query_name != symbol and len(query_name) >= 2:
            keywords.append(query_name)

        short_name = query_name.replace(" ", "")
        if len(short_name) >= 2 and short_name not in keywords:
            keywords.append(short_name)

        return any(keyword and keyword in title for keyword in keywords)

    def _rows_from_akshare_df(
        self,
        df: pd.DataFrame,
        symbol: str,
        source: str,
        news_source: str,
    ) -> List[Dict]:
        if df is None or df.empty:
            return []

        rename_map = {
            "新闻标题": "title",
            "标题": "title",
            "title": "title",
            "发布时间": "published",
            "时间": "published",
            "发布日期": "published",
            "published": "published",
            "文章来源": "source",
            "来源": "source",
            "source": "source",
            "新闻链接": "link",
            "链接": "link",
            "link": "link",
            "url": "link",
            "新闻内容": "content",
            "内容": "content",
            "content": "content",
        }

        out = df.copy().rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

        if "title" not in out.columns:
            first_col = out.columns[0]
            out["title"] = out[first_col].astype(str)

        for col in ("source", "published", "link", "content"):
            if col not in out.columns:
                out[col] = ""

        rows = []
        for _, row in out.iterrows():
            title = str(row.get("title", "")).strip()
            if not title:
                continue
            rows.append({
                "title": title,
                "source": str(row.get("source", source) or source).strip() or source,
                "published": str(row.get("published", "")).strip(),
                "link": self._normalize_news_link(row.get("link", "")),
                "query": symbol,
                "news_source": news_source,
                "content": str(row.get("content", "")).strip(),
            })

        return rows

    def fetch_filtered_global_news(
        self,
        ak_func_name: str,
        source_label: str,
        news_source_label: str,
        symbol: str,
        query_name: str,
        max_items: int = 6,
    ) -> pd.DataFrame:
        try:
            import akshare as ak
            import inspect

            func = getattr(ak, ak_func_name, None)
            if func is None:
                return pd.DataFrame()

            params = inspect.signature(func).parameters
            if "symbol" in params:
                raw = func(symbol=symbol)
            else:
                raw = func()

            rows = []
            for item in self._rows_from_akshare_df(raw, symbol, source_label, news_source_label):
                if self._title_match_keywords(item["title"], symbol, query_name):
                    rows.append(item)
                if len(rows) >= max_items:
                    break

            return pd.DataFrame(rows)
        except Exception:
            return pd.DataFrame()

    def fetch_cjzc_news(
        self,
        symbol: str,
        query_name: str,
        max_items: int = 4,
    ) -> pd.DataFrame:
        try:
            import akshare as ak

            if not hasattr(ak, "stock_info_cjzc_em"):
                return pd.DataFrame()

            raw = ak.stock_info_cjzc_em()
            rows = []
            for item in self._rows_from_akshare_df(raw, symbol, "东方财富", "东方财富财经早餐"):
                if self._title_match_keywords(item["title"], symbol, query_name):
                    rows.append(item)
                if len(rows) >= max_items:
                    break

            return pd.DataFrame(rows)
        except Exception:
            return pd.DataFrame()

    def filter_news_by_date(
        self,
        news: pd.DataFrame,
        start_date: Optional[str],
        end_date: Optional[str]
    ) -> pd.DataFrame:
        if news is None or news.empty or not start_date or not end_date:
            return news

        out = news.copy()

        if "published" not in out.columns:
            return out.iloc[0:0].copy()

        start = pd.Timestamp(
            pd.to_datetime(normalize_date(start_date), format="%Y%m%d"),
            tz="Asia/Shanghai"
        ).tz_convert("UTC")
        end = (
            pd.Timestamp(
                pd.to_datetime(normalize_date(end_date), format="%Y%m%d"),
                tz="Asia/Shanghai"
            ) + pd.Timedelta(days=1)
        ).tz_convert("UTC")
        published = out["published"].apply(self.parse_news_timestamp)

        out = out[published.notna() & (published >= start) & (published < end)].copy()
        return out.reset_index(drop=True)

    def parse_news_timestamp(self, value) -> pd.Timestamp:
        text = str(value or "").strip()

        if not text:
            return pd.NaT

        try:
            from email.utils import parsedate_to_datetime

            dt = parsedate_to_datetime(text)
            if dt is not None:
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                return pd.Timestamp(dt.astimezone(timezone.utc))
        except Exception:
            pass

        parsed = pd.to_datetime(text, errors="coerce")

        if pd.isna(parsed):
            return pd.NaT

        timestamp = pd.Timestamp(parsed)

        if timestamp.tzinfo is None:
            timestamp = timestamp.tz_localize("Asia/Shanghai")

        return timestamp.tz_convert("UTC")

    def fetch_sina_news(
        self,
        symbol: str,
        max_items: int = 8,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None
    ) -> pd.DataFrame:
        import requests

        symbol = normalize_symbol(symbol)
        sina_symbol = to_sina_stock_symbol(symbol)
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0 Safari/537.36"
            )
        }

        rows = []
        seen_links = set()

        for page in range(1, self.SINA_NEWS_MAX_PAGES + 1):
            if page == 1:
                url = (
                    "https://vip.stock.finance.sina.com.cn/corp/go.php/"
                    f"vCB_AllNewsStock/symbol/{sina_symbol}.phtml"
                )
            else:
                url = (
                    "https://vip.stock.finance.sina.com.cn/corp/view/"
                    f"vCB_AllNewsStock.php?symbol={sina_symbol}&Page={page}"
                )

            try:
                response = requests.get(url, headers=headers, timeout=NEWS_TIMEOUT_SECONDS)
                response.raise_for_status()
                response.encoding = response.apparent_encoding or "gb2312"
                text = response.text
            except Exception:
                continue

            pattern = (
                r"(\d{4}-\d{2}-\d{2})\s*(?:&nbsp;|\s)+"
                r"(\d{2}:\d{2})\s*(?:&nbsp;|\s)+"
                r"<a[^>]+href=['\"]([^'\"]+)['\"][^>]*>(.*?)</a>"
            )

            for match in re.finditer(pattern, text, flags=re.I | re.S):
                published = f"{match.group(1)} {match.group(2)}"
                link = html.unescape(match.group(3).strip())
                title = re.sub(r"<.*?>", "", match.group(4), flags=re.S)
                title = html.unescape(title).strip()

                if not title or not link or link in seen_links:
                    continue

                link = self._normalize_news_link(link)
                seen_links.add(link)
                rows.append({
                    "title": title,
                    "source": "新浪财经",
                    "published": published,
                    "link": link,
                    "query": sina_symbol,
                    "news_source": "新浪财经个股资讯",
                    "content": ""
                })

            if len(rows) >= max_items:
                break

        news = pd.DataFrame(rows)
        news = self.filter_news_by_date(news, start_date, end_date)
        return news.head(max_items).reset_index(drop=True)

    def fetch_akshare_news(
        self,
        symbol: str,
        max_items: int = 8,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None
    ) -> pd.DataFrame:
        try:
            import akshare as ak

            if not hasattr(ak, "stock_news_em"):
                return pd.DataFrame()

            df = ak.stock_news_em(symbol=normalize_symbol(symbol))
            rows = self._rows_from_akshare_df(
                df,
                normalize_symbol(symbol),
                source="东方财富",
                news_source="东方财富个股新闻",
            )
            news = pd.DataFrame(rows)
            news = self.filter_news_by_date(news, start_date, end_date)
            return news.head(max_items)

        except Exception:
            return pd.DataFrame()

    def fetch_news(
        self,
        symbol: str,
        max_items: int = NEWS_MAX_ITEMS,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        use_llm: bool = True,
    ) -> pd.DataFrame:
        symbol = normalize_symbol(symbol)
        query_name = self.get_query_name(symbol)

        news_start, news_end = news_analysis_date_range(end_date)
        per_source_limit = max(4, max_items)

        frames = []

        em_news = self.fetch_akshare_news(
            symbol,
            max_items=per_source_limit,
            start_date=news_start,
            end_date=news_end,
        )
        if not em_news.empty:
            frames.append(em_news)

        try:
            sina_news = self.fetch_sina_news(
                symbol,
                max_items=per_source_limit,
                start_date=news_start,
                end_date=news_end,
            )
            if not sina_news.empty:
                frames.append(sina_news)
        except Exception:
            pass

        if not frames:
            return pd.DataFrame(columns=[
                "title", "sentiment", "impact_score", "event_tags",
                "source", "published", "news_source", "link"
            ])

        news = pd.concat(frames, axis=0, ignore_index=True)
        news["title"] = news["title"].astype(str)
        news["link"] = news["link"].astype(str)
        news["title_key"] = news["title"].str.replace(r"\s+", "", regex=True).str.slice(0, 80)
        news = news.drop_duplicates(subset=["title_key"], keep="first")
        news = news.drop(columns=["title_key"])
        news = self.filter_news_by_date(news, news_start, news_end)
        news = news.head(max_items).reset_index(drop=True)

        return self.score_news(
            news,
            symbol=symbol,
            query_name=query_name,
            start_date=news_start,
            end_date=news_end,
            use_llm=use_llm,
        )

    def score_one_title(self, text: str) -> Tuple[str, float, str]:
        text = str(text)

        positive_hits = [kw for kw in self.POSITIVE_KEYWORDS if kw in text]
        negative_hits = [kw for kw in self.NEGATIVE_KEYWORDS if kw in text]
        macro_hits = [kw for kw in self.MACRO_RISK_KEYWORDS if kw in text]

        score = 0.0

        score += 0.25 * len(positive_hits)
        score -= 0.30 * len(negative_hits)
        score -= 0.12 * len(macro_hits)

        score = float(np.clip(score, -1.0, 1.0))

        if score > 0.12:
            sentiment = "偏利好"
        elif score < -0.12:
            sentiment = "偏利空"
        else:
            sentiment = "中性"

        tags = positive_hits + negative_hits + macro_hits

        if not tags:
            tags = ["无明显关键词"]

        return sentiment, score, "、".join(tags[:6])

    def fallback_score_news(self, news: pd.DataFrame) -> pd.DataFrame:
        out = news.copy()

        sentiments = []
        scores = []
        tags = []
        reasons = []
        relevance_scores = []

        for title in out["title"].astype(str).tolist():
            sentiment, score, event_tags = self.score_one_title(title)
            sentiments.append(sentiment)
            scores.append(score)
            tags.append(event_tags)
            reasons.append("关键词规则回退")
            relevance_scores.append(0.75 if event_tags != "无明显关键词" else 0.5)

        out["sentiment"] = sentiments
        out["impact_score"] = scores
        out["event_tags"] = tags
        out["reason"] = reasons
        out["relevance_score"] = relevance_scores

        return out

    def news_llm_api_available(self) -> bool:
        return bool(NEWS_LLM_API_KEY and NEWS_LLM_URL and NEWS_LLM_MODEL)

    def news_llm_available(self) -> bool:
        return self.news_llm_api_available() or hf_free_chat_enabled()

    def news_hf_models(self) -> List[str]:
        return hf_chat_model_candidates(news=True)

    def _llm_max_tokens_for_batch(self, batch_len: int) -> int:
        return int(min(2400, max(700, 180 * batch_len + 320)))

    def _build_news_llm_prompt(
        self,
        news: pd.DataFrame,
        symbol: str,
        query_name: str,
        start_date: Optional[str],
        end_date: Optional[str],
    ) -> Tuple[str, str]:
        items = []
        for idx, row in news.reset_index(drop=True).iterrows():
            items.append({
                "index": int(idx),
                "title": str(row.get("title", ""))[:180],
                "source": str(row.get("source", ""))[:60],
                "published": str(row.get("published", ""))[:40],
                "link": str(row.get("link", ""))[:220],
            })

        system_prompt = (
            "你是谨慎的A股新闻分析员。只根据输入的新闻标题、来源、时间和链接判断，"
            "不要补充外部事实，不要给投资建议。你需要同时判断新闻与该股票/ETF的相关度，"
            "以及它对该标的短中期价格情绪的方向。"
        )
        user_prompt = {
            "任务": "批量评估A股/ETF相关新闻",
            "股票代码": symbol,
            "股票名称或查询名": query_name,
            "时间范围": {
                "start": date_for_news_query(start_date) if start_date else "",
                "end": date_for_news_query(end_date) if end_date else "",
            },
            "判定规则": [
                "相关度relevance_score取0到1；只泛泛提到行业或其他公司时应降低相关度。",
                "sentiment只能是偏利好、偏利空、中性。",
                "impact_score取-1到1；不相关或影响不明确时接近0。",
                "event_tags用2到5个中文短标签概括原因。",
                "reason用一句中文解释，必须简短。",
            ],
            "输出格式": (
                "只输出JSON数组。每项包含index、relevance_score、sentiment、"
                "impact_score、event_tags、reason。不要输出Markdown。"
            ),
            "新闻": items,
        }
        return system_prompt, json.dumps(user_prompt, ensure_ascii=False)

    def _apply_llm_news_scores(self, news: pd.DataFrame, parsed: object) -> Optional[pd.DataFrame]:
        if not isinstance(parsed, list):
            return None

        out = news.reset_index(drop=True).copy()
        result_by_index = {}

        for item in parsed:
            if not isinstance(item, dict) or "index" not in item:
                continue
            try:
                result_by_index[int(item["index"])] = item
            except Exception:
                continue

        if not result_by_index:
            return None

        sentiments = []
        scores = []
        tags = []
        reasons = []
        relevance_scores = []

        for idx, row in out.iterrows():
            item = result_by_index.get(int(idx), {})
            sentiment = str(item.get("sentiment", "中性")).strip()
            if sentiment not in {"偏利好", "偏利空", "中性"}:
                sentiment = "中性"

            relevance = float(np.clip(safe_float(item.get("relevance_score"), 0.0), 0.0, 1.0))
            score = float(np.clip(safe_float(item.get("impact_score"), 0.0), -1.0, 1.0))

            if relevance < 0.25:
                sentiment = "中性"
                score = 0.0

            event_tags = item.get("event_tags", "")
            if isinstance(event_tags, list):
                event_tags = "、".join(str(tag) for tag in event_tags[:5])
            else:
                event_tags = str(event_tags)

            reason = str(item.get("reason", "")).strip()

            sentiments.append(sentiment)
            scores.append(score)
            tags.append(event_tags[:80] or "LLM判断")
            reasons.append(reason[:120] or "LLM批量判断")
            relevance_scores.append(relevance)

        out["sentiment"] = sentiments
        out["impact_score"] = scores
        out["event_tags"] = tags
        out["reason"] = reasons
        out["relevance_score"] = relevance_scores
        return out

    def _prepare_news_for_scoring(self, news: pd.DataFrame) -> pd.DataFrame:
        full = news.reset_index(drop=True).copy()
        for col in ("sentiment", "impact_score", "relevance_score", "event_tags", "reason"):
            if col not in full.columns:
                full[col] = ""
        return full

    def _write_batch_scores(
        self,
        full: pd.DataFrame,
        scored_batch: pd.DataFrame,
        offset: int,
    ) -> None:
        score_cols = ["sentiment", "impact_score", "relevance_score", "event_tags", "reason"]
        for local_i in range(len(scored_batch)):
            global_i = offset + local_i
            if global_i >= len(full):
                break
            for col in score_cols:
                if col in scored_batch.columns:
                    full.at[global_i, col] = scored_batch.iloc[local_i][col]

    def _row_has_llm_score(self, row: pd.Series) -> bool:
        tags = str(row.get("event_tags", "")).strip()
        reason = str(row.get("reason", "")).strip()
        if tags in {"", "未送入LLM", "待LLM评分"}:
            return False
        if "仅前几条" in reason or "LLM 新闻评分暂不可用" in reason:
            return False
        return True

    def _mark_unscored_news_rows(self, full: pd.DataFrame, detail: str) -> pd.DataFrame:
        for idx in range(len(full)):
            if self._row_has_llm_score(full.iloc[idx]):
                continue
            full.at[idx, "sentiment"] = "中性"
            full.at[idx, "impact_score"] = 0.0
            full.at[idx, "relevance_score"] = 0.0
            full.at[idx, "event_tags"] = "待LLM评分"
            full.at[idx, "reason"] = detail
        return full

    def _score_one_news_batch_openai(
        self,
        batch: pd.DataFrame,
        symbol: str,
        query_name: str,
        start_date: Optional[str],
        end_date: Optional[str],
    ) -> Optional[pd.DataFrame]:
        if not self.news_llm_api_available() or batch is None or batch.empty:
            return None

        import requests

        system_prompt, user_content = self._build_news_llm_prompt(
            batch, symbol, query_name, start_date, end_date
        )
        max_tokens = self._llm_max_tokens_for_batch(len(batch))

        try:
            response = requests.post(
                NEWS_LLM_URL,
                headers={
                    "Authorization": f"Bearer {NEWS_LLM_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": NEWS_LLM_MODEL,
                    "temperature": 0,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_content},
                    ],
                    "max_tokens": max_tokens,
                },
                timeout=NEWS_LLM_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            content = response.json()["choices"][0]["message"]["content"]
            return self._apply_llm_news_scores(batch.reset_index(drop=True), self.parse_llm_json(content))
        except Exception:
            return None

    def _score_one_news_batch_hf(
        self,
        batch: pd.DataFrame,
        symbol: str,
        query_name: str,
        start_date: Optional[str],
        end_date: Optional[str],
    ) -> Optional[pd.DataFrame]:
        if not hf_free_chat_enabled() or batch is None or batch.empty:
            return None

        prompt_news = batch.reset_index(drop=True).copy()
        system_prompt, user_content = self._build_news_llm_prompt(
            prompt_news, symbol, query_name, start_date, end_date
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]
        max_tokens = self._llm_max_tokens_for_batch(len(prompt_news))

        for model_name in self.news_hf_models():
            content = call_hf_router_messages(
                messages=messages,
                model_name=model_name,
                max_tokens=max_tokens,
            )
            if not content:
                continue

            scored = self._apply_llm_news_scores(prompt_news, self.parse_llm_json(content))
            if scored is not None:
                return scored

            set_hf_llm_last_error(
                f"{model_name}: 模型有回复但 JSON 解析失败，预览：{content[:100]}"
            )

            content_retry = call_hf_router_messages(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": user_content
                        + "\n\n上次输出无法解析。请只返回合法 JSON 数组，不要 Markdown，不要解释。",
                    },
                ],
                model_name=model_name,
                max_tokens=max_tokens,
            )
            if content_retry:
                scored = self._apply_llm_news_scores(prompt_news, self.parse_llm_json(content_retry))
                if scored is not None:
                    return scored

        return None

    def _score_all_news_with_llm(
        self,
        news: pd.DataFrame,
        symbol: str,
        query_name: str,
        start_date: Optional[str],
        end_date: Optional[str],
        *,
        prefer_hf: bool,
    ) -> Optional[pd.DataFrame]:
        if news is None or news.empty:
            return None

        full = self._prepare_news_for_scoring(news)
        batch_size = NEWS_LLM_BATCH_SIZE
        scored_any = False

        for offset in range(0, len(full), batch_size):
            batch = full.iloc[offset: offset + batch_size]
            scored_batch = None

            if prefer_hf and hf_free_chat_enabled():
                scored_batch = self._score_one_news_batch_hf(
                    batch, symbol, query_name, start_date, end_date
                )
            if scored_batch is None and self.news_llm_api_available():
                scored_batch = self._score_one_news_batch_openai(
                    batch, symbol, query_name, start_date, end_date
                )
            if scored_batch is None and (not prefer_hf) and hf_free_chat_enabled():
                scored_batch = self._score_one_news_batch_hf(
                    batch, symbol, query_name, start_date, end_date
                )

            if scored_batch is not None:
                self._write_batch_scores(full, scored_batch, offset)
                scored_any = True

        unscored_indices = [
            idx for idx in range(len(full)) if not self._row_has_llm_score(full.iloc[idx])
        ]
        if unscored_indices:
            for offset in range(0, len(unscored_indices), batch_size):
                idx_slice = unscored_indices[offset: offset + batch_size]
                batch = full.iloc[idx_slice].copy()
                scored_batch = None
                if self.news_llm_api_available():
                    scored_batch = self._score_one_news_batch_openai(
                        batch, symbol, query_name, start_date, end_date
                    )
                if scored_batch is None and hf_free_chat_enabled():
                    scored_batch = self._score_one_news_batch_hf(
                        batch, symbol, query_name, start_date, end_date
                    )
                if scored_batch is not None:
                    for local_i, global_i in enumerate(idx_slice):
                        self._write_batch_scores(
                            full,
                            scored_batch.iloc[local_i: local_i + 1],
                            global_i,
                        )
                    scored_any = True

        if not scored_any:
            return None

        if not all(self._row_has_llm_score(full.iloc[idx]) for idx in range(len(full))):
            full = self._mark_unscored_news_rows(
                full,
                "部分新闻批次 LLM 评分未成功，请稍后重试或检查环境诊断。",
            )
        return full

    def score_news_with_llm(
        self,
        news: pd.DataFrame,
        symbol: str,
        query_name: str,
        start_date: Optional[str],
        end_date: Optional[str]
    ) -> Optional[pd.DataFrame]:
        if not self.news_llm_api_available() or news is None or news.empty:
            return None

        return self._score_all_news_with_llm(
            news, symbol, query_name, start_date, end_date, prefer_hf=False
        )

    def score_news_with_hf_router(
        self,
        news: pd.DataFrame,
        symbol: str,
        query_name: str,
        start_date: Optional[str],
        end_date: Optional[str],
    ) -> Optional[pd.DataFrame]:
        if not hf_free_chat_enabled() or news is None or news.empty:
            return None

        return self._score_all_news_with_llm(
            news, symbol, query_name, start_date, end_date, prefer_hf=True
        )

    def news_pending_llm_placeholder(self, news: pd.DataFrame) -> pd.DataFrame:
        out = news.copy()
        token_ok = bool(get_hf_token())
        api_ok = self.news_llm_api_available()
        on_space = is_hf_space_runtime()
        if on_space and not token_ok and not api_ok:
            setup = (
                "请在 Space「Settings → Repository secrets」添加 HF_TOKEN"
                "（hf.co/settings/tokens 创建，勾选 Inference 权限），"
                "保存后重启 Space；或添加 ASHARE_NEWS_LLM_API_KEY 走外部 API。"
            )
        elif token_ok or api_ok:
            last_err = get_hf_llm_last_error()
            if last_err:
                setup = (
                    f"Token 已配置，但推理失败：{last_err}。"
                    "常见：免费额度用尽(402/429)、模型忙(503)、或返回非JSON。"
                    "请打开「环境诊断」查看 news_llm_probe，"
                    "或到 hf.co/settings/billing 查看额度；"
                    "也可添加 ASHARE_NEWS_LLM_API_KEY 走外部 API。"
                )
            else:
                setup = (
                    "推理无有效返回。请运行「环境诊断」查看 news_llm_probe；"
                    "或稍后再试 / 换 ASHARE_NEWS_LLM_API_KEY。"
                )
        else:
            setup = "可配置 HF_TOKEN 或 ASHARE_NEWS_LLM_API_KEY。"
        reason = (
            "LLM 新闻评分暂不可用。"
            f" HF_TOKEN={'有' if token_ok else '无'}，"
            f" ASHARE_NEWS_LLM_API_KEY={'有' if api_ok else '无'}，"
            f" Space运行={'是' if on_space else '否'}。"
            f" {setup}"
        )
        out["sentiment"] = "中性"
        out["impact_score"] = 0.0
        out["relevance_score"] = 0.0
        out["event_tags"] = "待LLM评分"
        out["reason"] = reason
        return out

    def parse_llm_json(self, content: str):
        text = str(content or "").strip()

        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?", "", text, flags=re.I).strip()
            text = re.sub(r"```$", "", text).strip()

        try:
            return json.loads(text)
        except Exception:
            pass

        for pattern in (r"\[[\s\S]*\]", r"\{[\s\S]*\}"):
            match = re.search(pattern, text)
            if not match:
                continue
            try:
                parsed = json.loads(match.group(0))
                if isinstance(parsed, list):
                    return parsed
                if isinstance(parsed, dict):
                    for key in ("news", "items", "results", "data"):
                        value = parsed.get(key)
                        if isinstance(value, list):
                            return value
            except Exception:
                continue

        return None

    def score_news(
        self,
        news: pd.DataFrame,
        symbol: Optional[str] = None,
        query_name: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        use_llm: bool = True,
    ) -> pd.DataFrame:
        symbol_text = normalize_symbol(symbol) if symbol else ""
        query = query_name or self.get_query_name(symbol_text) if symbol_text else ""

        out = None
        if use_llm and self.news_llm_available():
            if hf_free_chat_enabled():
                out = self.score_news_with_hf_router(
                    news=news,
                    symbol=symbol_text,
                    query_name=query,
                    start_date=start_date,
                    end_date=end_date,
                )
            if out is None and self.news_llm_api_available():
                out = self.score_news_with_llm(
                    news=news,
                    symbol=symbol_text,
                    query_name=query,
                    start_date=start_date,
                    end_date=end_date,
                )

        if out is None:
            out = self.news_pending_llm_placeholder(news)

        display_cols = [
            "title", "sentiment", "impact_score", "relevance_score",
            "event_tags", "reason", "source", "published", "news_source", "link"
        ]

        for col in display_cols:
            if col not in out.columns:
                out[col] = ""

        out = out[display_cols].copy()
        out["impact_score"] = pd.to_numeric(out["impact_score"], errors="coerce").round(3)
        out["relevance_score"] = pd.to_numeric(out["relevance_score"], errors="coerce").round(3)

        return out

    def aggregate_news_signal(self, news: pd.DataFrame) -> Dict[str, object]:
        if news is None or news.empty:
            return {
                "news_score": 0.0,
                "news_label": "暂无相关新闻",
                "news_summary": "没有抓取到足够相关新闻，因此本次决策主要依赖技术面和持仓风险。",
                "positive_count": 0,
                "negative_count": 0,
                "neutral_count": 0,
            }

        impact = pd.to_numeric(news["impact_score"], errors="coerce").fillna(0.0)
        if "relevance_score" in news.columns:
            relevance = pd.to_numeric(news["relevance_score"], errors="coerce").fillna(1.0)
        else:
            relevance = pd.Series(1.0, index=news.index)
        relevance = relevance.clip(0.0, 1.0)

        if float(relevance.sum()) > 0:
            score = float((impact * relevance).sum() / relevance.sum())
        else:
            score = float(impact.mean())

        score = float(np.clip(score, -1.0, 1.0))

        relevant_mask = relevance >= 0.25
        positive_count = int(((news["sentiment"] == "偏利好") & relevant_mask).sum())
        negative_count = int(((news["sentiment"] == "偏利空") & relevant_mask).sum())
        neutral_count = int(((news["sentiment"] == "中性") | ~relevant_mask).sum())

        if score > 0.12:
            label = "新闻面偏利好"
        elif score < -0.12:
            label = "新闻面偏利空"
        else:
            label = "新闻面中性"

        important = news.copy()
        if "relevance_score" in important.columns:
            important_relevance = pd.to_numeric(
                important["relevance_score"],
                errors="coerce"
            ).fillna(1.0)
        else:
            important_relevance = pd.Series(1.0, index=important.index)
        important["abs_score"] = (
            pd.to_numeric(important["impact_score"], errors="coerce").abs()
            * important_relevance
        )
        important = important.sort_values("abs_score", ascending=False).head(3)

        points = []

        for _, row in important.iterrows():
            link = str(row.get("link", "") or "").strip()
            reason = str(row.get("reason", "") or "").strip()
            suffix = f"；理由：{reason}" if reason else ""
            if link:
                points.append(f"{row['sentiment']}：{row['title']}{suffix}（链接：{link}）")
            else:
                points.append(f"{row['sentiment']}：{row['title']}{suffix}")

        summary = "；".join(points) if points else "相关新闻没有明显方向性。"

        return {
            "news_score": score,
            "news_label": label,
            "news_summary": summary,
            "positive_count": positive_count,
            "negative_count": negative_count,
            "neutral_count": neutral_count,
        }


NEWS_AGENT = NewsAgent()


def escape_markdown_link_text(text: str) -> str:
    text = str(text or "").strip()
    return text.replace("[", "（").replace("]", "）")


def format_news_markdown(news: pd.DataFrame) -> str:
    if news is None or news.empty:
        return "暂无相关新闻。可勾选「结合相关新闻要点」后重新分析。"

    lines = [
        f"### 相关新闻（近 {NEWS_LOOKBACK_DAYS} 天 · 东方财富 + 新浪财经 · LLM 评分）",
        "点击标题即可打开原文。",
        "",
    ]

    for idx, row in news.reset_index(drop=True).iterrows():
        title = str(row.get("title", "")).strip()
        link = str(row.get("link", "")).strip()
        sentiment = str(row.get("sentiment", ""))
        impact = row.get("impact_score", "")
        relevance = row.get("relevance_score", "")
        tags = str(row.get("event_tags", ""))
        reason = str(row.get("reason", ""))
        source = str(row.get("source", ""))
        published = str(row.get("published", ""))
        news_source = str(row.get("news_source", ""))

        if link.startswith("http"):
            title_md = f"[{escape_markdown_link_text(title)}]({link})"
        else:
            title_md = escape_markdown_link_text(title)

        lines.append(f"{idx + 1}. {title_md}")
        meta_parts = [
            f"情绪：{sentiment}" if sentiment else "",
            f"影响：{impact}" if str(impact) not in {"", "nan"} else "",
            f"相关度：{relevance}" if str(relevance) not in {"", "nan"} else "",
            f"来源：{source}" if source else "",
            f"渠道：{news_source}" if news_source else "",
            f"时间：{published}" if published else "",
        ]
        meta_parts = [part for part in meta_parts if part]
        if meta_parts:
            lines.append("   - " + " | ".join(meta_parts))
        if tags:
            lines.append(f"   - 标签：{tags}")
        if reason:
            lines.append(f"   - 理由：{reason}")
        lines.append("")

    return "\n".join(lines)


def format_news_display(news: pd.DataFrame) -> pd.DataFrame:
    if news is None or news.empty:
        return pd.DataFrame(columns=[
            "标题", "情绪", "影响分", "相关度", "事件标签", "判断理由",
            "来源", "发布时间", "数据源",
        ])

    rename_map = {
        "title": "标题",
        "sentiment": "情绪",
        "impact_score": "影响分",
        "relevance_score": "相关度",
        "event_tags": "事件标签",
        "reason": "判断理由",
        "source": "来源",
        "published": "发布时间",
        "news_source": "数据源",
        "link": "链接",
    }

    out = news.copy().rename(columns=rename_map)
    cols = [
        "标题", "情绪", "影响分", "相关度", "事件标签", "判断理由",
        "来源", "发布时间", "数据源",
    ]

    for col in cols:
        if col not in out.columns:
            out[col] = ""

    if "链接" in out.columns:
        out["标题"] = out.apply(
            lambda row: (
                f"[{row['标题']}]({row['链接']})"
                if str(row.get("链接", "")).startswith("http")
                else row["标题"]
            ),
            axis=1,
        )

    return out[cols].copy()


# ============================================================
# 6. DecisionAgent：合并技术面、新闻面和持仓
# ============================================================

class DecisionAgent:
    def score_asset(self, metrics: Dict[str, float], asset_type: str, risk_preference: str) -> Tuple[float, Dict[str, float]]:
        params = risk_preference_params(risk_preference)

        ret_20 = metrics.get("ret_20", np.nan)
        ret_60 = metrics.get("ret_60", np.nan)
        vol_20 = metrics.get("volatility_20", np.nan)
        ma_gap_20 = metrics.get("ma_gap_20", np.nan)
        ma_gap_60 = metrics.get("ma_gap_60", np.nan)
        volume_ratio = metrics.get("volume_ratio_20", np.nan)
        rsi = metrics.get("rsi_14", np.nan)
        price_pos = metrics.get("price_position_20", np.nan)
        dd_120 = metrics.get("drawdown_from_120_high", np.nan)

        trend_score = 50.0
        if ma_gap_20 > 0:
            trend_score += 15
        else:
            trend_score -= 10

        if ma_gap_60 > 0:
            trend_score += 15
        else:
            trend_score -= 15

        momentum_score = 50.0
        momentum_score += np.clip(ret_20 * 200, -25, 25)
        momentum_score += np.clip(ret_60 * 100, -20, 20)

        risk_score = 70.0
        if not pd.isna(vol_20):
            risk_score -= np.clip(vol_20 * 800 * params["risk_penalty"], 0, 45)

        if not pd.isna(dd_120):
            risk_score += np.clip(dd_120 * 100, -35, 5)

        volume_score = 50.0
        if not pd.isna(volume_ratio):
            volume_score += np.clip(volume_ratio * 20, -20, 20)

        location_score = 50.0
        if not pd.isna(price_pos):
            if 0.35 <= price_pos <= 0.75:
                location_score += 18
            elif price_pos > 0.9:
                location_score -= 12
            elif price_pos < 0.2:
                location_score -= 8

        rsi_score = 50.0
        if not pd.isna(rsi):
            if 45 <= rsi <= 65:
                rsi_score += 18
            elif 65 < rsi <= 75:
                rsi_score += 5
            elif rsi > 78:
                rsi_score -= 18
            elif rsi < 30:
                rsi_score -= 10

        raw_score = (
            0.28 * trend_score
            + 0.22 * momentum_score
            + 0.22 * risk_score
            + 0.12 * volume_score
            + 0.10 * location_score
            + 0.06 * rsi_score
        )

        if asset_type == "ETF":
            raw_score += 3

        final_score = float(np.clip(raw_score, 0, 100))

        parts = {
            "trend_score": round(trend_score, 2),
            "momentum_score": round(momentum_score, 2),
            "risk_score": round(risk_score, 2),
            "volume_score": round(volume_score, 2),
            "location_score": round(location_score, 2),
            "rsi_score": round(rsi_score, 2),
        }

        return final_score, parts

    def action_from_score(
        self,
        score: float,
        metrics: Dict[str, float],
        current_weight: float,
        asset_type: str,
        risk_preference: str
    ) -> str:
        params = risk_preference_params(risk_preference)

        rsi = metrics.get("rsi_14", np.nan)

        if score >= params["score_buy"]:
            if not pd.isna(rsi) and rsi > 78:
                return "持有，不追高" if current_weight > 0 else "观察，不追高"
            return "谨慎买入" if current_weight <= 0 else "继续持有"

        if score >= params["score_watch"]:
            return "观察" if current_weight <= 0 else "继续持有"

        if score >= params["score_reduce"]:
            if current_weight > 0:
                return "减仓观察"
            return "暂不买入"

        if score >= params["score_sell"]:
            if current_weight > 0:
                return "减仓或等待反弹"
            return "暂不买入"

        if current_weight > 0:
            return "风险卖出"

        return "回避"

    def suggested_weight(self, score: float, action: str, asset_type: str, risk_preference: str) -> float:
        params = risk_preference_params(risk_preference)

        if asset_type == "ETF":
            max_weight = params["max_single_etf_weight"]
        else:
            max_weight = params["max_single_stock_weight"]

        if "风险卖出" in action or "回避" in action:
            return 0.0

        if "减仓" in action:
            return min(max_weight, params["base_hold_weight"] * 0.5)

        if "观察" in action or "暂不买入" in action:
            return 0.0

        if "持有，不追高" in action:
            return min(max_weight, params["base_hold_weight"])

        if "继续持有" in action:
            return min(max_weight, params["base_hold_weight"] + (score - 55) / 1000)

        if "谨慎买入" in action:
            return min(max_weight, params["base_buy_weight"] + (score - 65) / 1000)

        return 0.0

    def explain(self, metrics: Dict[str, float], action: str) -> Tuple[str, str]:
        reasons = []
        risks = []

        ma_gap_20 = metrics.get("ma_gap_20", np.nan)
        ma_gap_60 = metrics.get("ma_gap_60", np.nan)
        ret_20 = metrics.get("ret_20", np.nan)
        vol_20 = metrics.get("volatility_20", np.nan)
        rsi = metrics.get("rsi_14", np.nan)
        volume_ratio = metrics.get("volume_ratio_20", np.nan)
        dd_120 = metrics.get("drawdown_from_120_high", np.nan)

        if ma_gap_20 > 0 and ma_gap_60 > 0:
            reasons.append("价格在20日和60日均线上方，趋势相对较好。")
        elif ma_gap_20 > 0:
            reasons.append("短期价格站上20日均线，但中期趋势还需要确认。")
        else:
            risks.append("价格仍在20日均线下方，短期趋势偏弱。")

        if ret_20 > 0.05:
            reasons.append("近20日表现较强。")
        elif ret_20 < -0.05:
            risks.append("近20日跌幅较明显。")

        if volume_ratio > 0.3:
            reasons.append("成交量较20日均量放大，关注度提升。")
        elif volume_ratio < -0.3:
            risks.append("成交量偏弱，资金参与度不足。")

        if rsi > 78:
            risks.append("RSI偏高，存在追高风险。")
        elif 45 <= rsi <= 65:
            reasons.append("RSI处于相对中性区域，未明显过热。")
        elif rsi < 30:
            risks.append("RSI偏低，可能处于弱势或超跌状态。")

        if vol_20 > 0.035:
            risks.append("近20日波动率偏高，仓位不宜过重。")

        if dd_120 < -0.20:
            risks.append("距离120日高点回撤较大，趋势修复仍需时间。")

        if not reasons:
            reasons.append("当前信号不够明确。")

        if not risks:
            risks.append("暂未发现特别突出的短期风险，但仍需控制仓位。")

        return "；".join(reasons), "；".join(risks)


DECISION_AGENT = DecisionAgent()


# ============================================================
# 7. ReportAgent：图表
# ============================================================

class ReportAgent:
    PLOTLY_LAYOUT = dict(
        template="plotly_white",
        hovermode="x unified",
        dragmode="zoom",
        height=560,
        margin=dict(l=48, r=24, t=56, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )

    @staticmethod
    def _prepare_chart_df(df: pd.DataFrame) -> pd.DataFrame:
        if df is None or df.empty:
            return pd.DataFrame()

        out = df.copy()
        out["date"] = pd.to_datetime(out["date"], errors="coerce")
        for col in ("open", "high", "low", "close", "volume"):
            if col in out.columns:
                out[col] = pd.to_numeric(out[col], errors="coerce")

        out = out.dropna(subset=["date", "close"]).sort_values("date")
        for col in ("open", "high", "low"):
            if col not in out.columns:
                out[col] = out["close"]
            else:
                out[col] = out[col].fillna(out["close"])
        return out

    def _plotly_empty(self, message: str):
        import plotly.graph_objects as go

        fig = go.Figure()
        fig.add_annotation(
            text=message,
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=16),
        )
        fig.update_layout(**self.PLOTLY_LAYOUT)
        return fig

    def plot_price(self, df: pd.DataFrame, symbol: str):
        chart_df = self._prepare_chart_df(df)
        if chart_df.empty:
            try:
                return self._plotly_empty("暂无行情数据")
            except Exception:
                return self._plot_price_matplotlib(df, symbol)

        try:
            return self._plot_price_plotly(chart_df, symbol)
        except Exception:
            return self._plot_price_matplotlib(chart_df, symbol)

    def _plot_price_plotly(self, df: pd.DataFrame, symbol: str):
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots

        profile = SYMBOL_PROFILE.get_profile(symbol)
        title = f"{profile.get('名称', symbol)} ({symbol}) K线图"

        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.04,
            row_heights=[0.72, 0.28],
            subplot_titles=(title, "成交量"),
        )

        fig.add_trace(
            go.Candlestick(
                x=df["date"],
                open=df["open"],
                high=df["high"],
                low=df["low"],
                close=df["close"],
                name="K线",
                increasing_line_color="#ef5350",
                increasing_fillcolor="#ef5350",
                decreasing_line_color="#26a69a",
                decreasing_fillcolor="#26a69a",
            ),
            row=1,
            col=1,
        )

        for window, color in ((20, "#ff9800"), (60, "#5c6bc0")):
            col_name = f"ma_{window}"
            if col_name in df.columns:
                fig.add_trace(
                    go.Scatter(
                        x=df["date"],
                        y=df[col_name],
                        mode="lines",
                        name=f"MA{window}",
                        line=dict(width=1.2, color=color),
                    ),
                    row=1,
                    col=1,
                )

        if "volume" in df.columns and df["volume"].notna().any():
            vol_colors = np.where(
                df["close"].values >= df["open"].values,
                "rgba(239,83,80,0.65)",
                "rgba(38,166,154,0.65)",
            )
            fig.add_trace(
                go.Bar(
                    x=df["date"],
                    y=df["volume"],
                    name="成交量",
                    marker_color=vol_colors,
                    showlegend=False,
                ),
                row=2,
                col=1,
            )

        fig.update_layout(**self.PLOTLY_LAYOUT)
        fig.update_layout(xaxis_rangeslider_visible=False)
        fig.update_xaxes(
            rangeslider_visible=False,
            showspikes=True,
            spikemode="across",
            spikesnap="cursor",
            row=1,
            col=1,
        )
        fig.update_xaxes(rangeslider_visible=False, row=2, col=1)
        fig.update_yaxes(title_text="价格", row=1, col=1)
        fig.update_yaxes(title_text="成交量", row=2, col=1)
        fig.update_layout(
            modebar_add=[
                "zoomIn2d",
                "zoomOut2d",
                "autoScale2d",
                "resetScale2d",
                "pan2d",
            ],
        )
        return fig

    def _plot_price_matplotlib(self, df: pd.DataFrame, symbol: str):
        fig, ax = plt.subplots(figsize=(10, 4))
        if df is None or df.empty:
            ax.text(0.5, 0.5, "暂无行情数据", ha="center", va="center")
            return fig

        ax.plot(df["date"], df["close"], label="收盘")
        if "ma_20" in df.columns:
            ax.plot(df["date"], df["ma_20"], label="MA20")
        if "ma_60" in df.columns:
            ax.plot(df["date"], df["ma_60"], label="MA60")
        ax.set_title(f"{symbol} 走势")
        ax.grid(True)
        ax.legend()
        fig.tight_layout()
        return fig

    def plot_score_bar(self, decision_df: pd.DataFrame):
        if decision_df is None or decision_df.empty or "综合评分" not in decision_df.columns:
            try:
                return self._plotly_empty("暂无评分数据")
            except Exception:
                fig, ax = plt.subplots(figsize=(8, 4))
                ax.text(0.5, 0.5, "暂无数据", ha="center", va="center")
                return fig

        data = decision_df.copy()
        data["综合评分"] = pd.to_numeric(data["综合评分"], errors="coerce")
        data = data.dropna(subset=["综合评分"]).sort_values("综合评分", ascending=True)

        if data.empty:
            return self._plotly_empty("暂无评分数据")

        try:
            return self._plot_score_bar_plotly(data)
        except Exception:
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.barh(data["代码"], data["综合评分"])
            ax.set_title("综合评分")
            ax.grid(True, axis="x")
            fig.tight_layout()
            return fig

    def _plot_score_bar_plotly(self, data: pd.DataFrame):
        import plotly.graph_objects as go

        labels = data["名称"].fillna(data["代码"]).astype(str) if "名称" in data.columns else data["代码"].astype(str)
        y_labels = [
            f"{code} {name}".strip()
            for code, name in zip(data["代码"].astype(str), labels)
        ]

        fig = go.Figure(
            go.Bar(
                x=data["综合评分"],
                y=y_labels,
                orientation="h",
                marker_color=data["综合评分"],
                marker_colorscale="RdYlGn",
                text=data["综合评分"].round(1),
                textposition="outside",
                hovertemplate="%{y}<br>评分: %{x:.1f}<extra></extra>",
            )
        )
        fig.update_layout(
            title="候选综合评分（可拖拽缩放）",
            template="plotly_white",
            height=max(320, 44 * len(data) + 80),
            margin=dict(l=140, r=40, t=48, b=32),
            dragmode="zoom",
            xaxis_title="综合评分",
        )
        return fig


REPORT_AGENT = ReportAgent()


# ============================================================
# 8. 单资产分析：技术面 + 新闻面 + 持仓
# ============================================================

def load_quantlab_manifest() -> Dict[str, object]:
    """读取 production_manifest.json（融合版本、训练时间等）。"""
    global _QUANTLAB_MANIFEST_CACHE
    if not QUANTLAB_MANIFEST_PATH.exists():
        try:
            from quantlab.manifest_utils import bootstrap_manifest_from_artifacts

            bootstrap_manifest_from_artifacts()
        except Exception:
            return {}
    if not QUANTLAB_MANIFEST_PATH.exists():
        return {}
    try:
        payload = json.loads(QUANTLAB_MANIFEST_PATH.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            _QUANTLAB_MANIFEST_CACHE = payload
            return payload
    except Exception:
        pass
    return {}


PORTFOLIO_YAML_PATH = REPO_ROOT / "experiments" / "my_portfolio.yaml"


def prefill_inputs_from_portfolio_yaml() -> Tuple[str, str, str]:
    """从 experiments/my_portfolio.yaml 填入关注代码与持仓框。"""
    if not PORTFOLIO_YAML_PATH.is_file():
        return (
            gr.update(),
            gr.update(),
            "未找到 experiments/my_portfolio.yaml",
        )
    try:
        import yaml

        raw = yaml.safe_load(PORTFOLIO_YAML_PATH.read_text(encoding="utf-8")) or {}
        holdings = [normalize_symbol(s) for s in raw.get("holdings", [])]
        watchlist = [normalize_symbol(s) for s in raw.get("watchlist", [])]
        ordered: List[str] = []
        for sym in watchlist + holdings:
            if sym not in ordered:
                ordered.append(sym)
        symbols_text = ",".join(ordered)
        holdings_lines = "\n".join(f"{sym},0" for sym in holdings)
        msg = f"已从 yaml 填入：关注 {len(ordered)} 只，持仓 {len(holdings)} 只（仓位请自行修改百分比）。"
        return symbols_text, holdings_lines, msg
    except Exception as exc:
        return gr.update(), gr.update(), f"读取 yaml 失败：{exc}"


def render_quantlab_status_footer() -> str:
    try:
        from quantlab.manifest_utils import format_quantlab_status_markdown

        return format_quantlab_status_markdown(load_quantlab_manifest())
    except Exception as exc:
        return f"**QuantLab 模型评分版本**：加载失败（{exc}）"


def load_quantlab_scores() -> Dict[str, Dict]:
    """读取 Quant Lab 产出的 latest_scores.csv；无文件时返回空 dict。"""
    global _QUANTLAB_SCORES_CACHE, _QUANTLAB_SCORES_MTIME

    if not QUANTLAB_SCORES_PATH.exists():
        return {}

    mtime = QUANTLAB_SCORES_PATH.stat().st_mtime
    if mtime == _QUANTLAB_SCORES_MTIME and _QUANTLAB_SCORES_CACHE:
        return _QUANTLAB_SCORES_CACHE

    df = pd.read_csv(QUANTLAB_SCORES_PATH)
    if df.empty or "symbol" not in df.columns:
        return {}

    out: Dict[str, Dict] = {}
    for _, row in df.iterrows():
        try:
            key = normalize_symbol(row["symbol"])
        except Exception:
            continue
        out[key] = row.to_dict()

    _QUANTLAB_SCORES_CACHE = out
    _QUANTLAB_SCORES_MTIME = mtime
    return out


def holding_fit_score(current_weight: float) -> float:
    """仓位适配分：仓位越低，越允许关注/加仓。"""
    weight = max(0.0, float(current_weight))
    if weight <= 0:
        return 55.0
    if weight < 10:
        return 60.0
    if weight < 25:
        return 50.0
    if weight < 40:
        return 42.0
    return 35.0


def blend_decision_score(
    technical_score: float,
    score_parts: Dict[str, float],
    news_adjust: float,
    model_row: Optional[Dict],
    current_weight: float,
) -> Tuple[float, Dict[str, float]]:
    """
    有 Quant Lab 评分时：
      40% 模型 + 25% 技术 + 15% 风险 + 10% 新闻 + 10% 持仓适配
    否则保持原逻辑：技术分 + 新闻调整。
    """
    meta = {
        "used_model": False,
        "model_score": np.nan,
        "model_action": "",
        "model_rank": "",
        "model_universe_size": "",
        "model_source": "",
        "direction_prob": np.nan,
    }

    if not model_row:
        return float(np.clip(technical_score + news_adjust, 0, 100)), meta

    model_score = safe_float(model_row.get("model_score"))
    if pd.isna(model_score):
        return float(np.clip(technical_score + news_adjust, 0, 100)), meta

    risk_score = safe_float(score_parts.get("risk_score"), 50.0)
    news_component = float(np.clip(50.0 + news_adjust * 5.0, 0, 100))
    holding_score = holding_fit_score(current_weight)

    final_score = (
        0.40 * model_score
        + 0.25 * technical_score
        + 0.15 * risk_score
        + 0.10 * news_component
        + 0.10 * holding_score
    )

    meta["used_model"] = True
    meta["model_score"] = round(model_score, 2)
    meta["model_action"] = str(model_row.get("model_action", ""))
    rank_value = model_row.get("model_rank", model_row.get("rank", ""))
    universe_value = model_row.get("universe_size", "")
    if str(rank_value).strip():
        try:
            rank_value = int(float(rank_value))
        except Exception:
            pass
    if str(universe_value).strip():
        try:
            universe_value = int(float(universe_value))
        except Exception:
            pass
    meta["model_rank"] = rank_value
    meta["model_universe_size"] = universe_value
    meta["model_source"] = str(model_row.get("model_source", model_row.get("score_method", "")))
    meta["direction_prob"] = safe_float(model_row.get("direction_prob"))
    meta["tabular_score"] = safe_float(model_row.get("tabular_score"))
    meta["patchtst_score"] = safe_float(model_row.get("patchtst_score"))
    meta["portfolio_tag"] = str(model_row.get("portfolio_tag", ""))

    return float(np.clip(final_score, 0, 100)), meta


def analyze_one_asset(
    symbol: str,
    start_date: str,
    end_date: str,
    adjust_label: str,
    risk_preference: str,
    current_weight: float = 0.0,
    use_news: bool = True
) -> Tuple[Dict, pd.DataFrame, pd.DataFrame]:
    symbol = normalize_symbol(symbol)
    requested_start_date, requested_end_date = normalize_requested_date_range(start_date, end_date)
    fetch_start_date = warmup_start_date(requested_start_date)

    raw_df = fetch_asset_daily(symbol, fetch_start_date, requested_end_date, adjust_label)
    signal_df = SIGNAL_AGENT.add_signals(raw_df)
    metric_df = signal_df[
        signal_df["date"] <= pd.to_datetime(requested_end_date, format="%Y%m%d")
    ].copy()

    if metric_df.empty:
        raise ValueError(f"{symbol} 在所选结束日期前没有可用行情数据。")

    display_df = display_signal_window(signal_df, requested_start_date, requested_end_date)

    asset_type = (
        metric_df["asset_type"].iloc[-1]
        if "asset_type" in metric_df.columns
        else ("ETF" if is_probable_etf(symbol) else "股票")
    )

    metrics = SIGNAL_AGENT.latest_metrics(metric_df)
    data_date = metric_df["date"].max().strftime("%Y-%m-%d")

    technical_score, score_parts = DECISION_AGENT.score_asset(
        metrics=metrics,
        asset_type=asset_type,
        risk_preference=risk_preference
    )

    news_df = pd.DataFrame()
    news_signal = {
        "news_score": 0.0,
        "news_label": "未启用新闻分析",
        "news_summary": "本次没有使用新闻分析。",
        "positive_count": 0,
        "negative_count": 0,
        "neutral_count": 0,
    }

    if use_news:
        news_start, news_end = news_analysis_date_range(requested_end_date)
        news_df = NEWS_AGENT.fetch_news(
            symbol,
            max_items=NEWS_MAX_ITEMS,
            start_date=news_start,
            end_date=news_end,
            use_llm=True,
        )
        news_signal = NEWS_AGENT.aggregate_news_signal(news_df)
        llm_tag = "LLM" if NEWS_AGENT.news_llm_available() else "LLM未就绪"
        news_signal["news_summary"] = (
            f"近{NEWS_LOOKBACK_DAYS}天东财+新浪（{news_start}~{news_end}）共 {len(news_df)} 条，{llm_tag}评分。"
            + str(news_signal.get("news_summary", ""))
        )

    news_adjust = float(news_signal["news_score"]) * 10.0
    try:
        from quantlab.online_scoring import get_quantlab_score_row

        quantlab_row = get_quantlab_score_row(
            symbol,
            cached_scores=load_quantlab_scores(),
            end_date=end_date,
        )
    except Exception as exc:
        import traceback

        traceback.print_exc()
        print(f"[quantlab] 模型分获取失败 {symbol}: {exc}", flush=True)
        quantlab_row = load_quantlab_scores().get(symbol)
    final_score, model_meta = blend_decision_score(
        technical_score=technical_score,
        score_parts=score_parts,
        news_adjust=news_adjust,
        model_row=quantlab_row,
        current_weight=current_weight,
    )

    action = DECISION_AGENT.action_from_score(
        score=final_score,
        metrics=metrics,
        current_weight=current_weight,
        asset_type=asset_type,
        risk_preference=risk_preference
    )

    suggested_weight = DECISION_AGENT.suggested_weight(
        score=final_score,
        action=action,
        asset_type=asset_type,
        risk_preference=risk_preference
    )

    reason, risk = DECISION_AGENT.explain(metrics, action)

    latest_close = metrics.get("close", np.nan)

    stop_loss = latest_close * 0.92 if not pd.isna(latest_close) else np.nan
    observe_price = latest_close * 1.03 if not pd.isna(latest_close) else np.nan

    profile = SYMBOL_PROFILE.get_profile(symbol)
    model_rank = model_meta.get("model_rank", "")
    model_universe = model_meta.get("model_universe_size", "")
    model_rank_label = ""
    if str(model_rank).strip():
        model_rank_label = f"{model_rank}/{model_universe}" if str(model_universe).strip() else str(model_rank)

    row = {
        "代码": symbol,
        "名称": profile["名称"],
        "所属板块": profile["所属板块"],
        "类型": asset_type,
        "数据日期": data_date,
        "当前价格": round(metrics.get("close", np.nan), 3),
        "技术评分": round(technical_score, 2),
        "模型评分": model_meta.get("model_score", np.nan),
        "模型排名": model_rank_label,
        "模型方向概率": safe_pct(model_meta.get("direction_prob")),
        "模型来源": model_meta.get("model_source", ""),
        "模型建议": model_meta.get("model_action", ""),
        "Tabular分": model_meta.get("tabular_score", np.nan),
        "PatchTST分": model_meta.get("patchtst_score", np.nan),
        "组合标签": model_meta.get("portfolio_tag", ""),
        "使用模型分": "是" if model_meta.get("used_model") else "否",
        "新闻调整": round(news_adjust, 2),
        "综合评分": round(final_score, 2),
        "新闻结论": news_signal["news_label"],
        "建议动作": action,
        "当前仓位": safe_pct(current_weight),
        "建议仓位": safe_pct(suggested_weight),
        "仓位调整": safe_pct(suggested_weight - current_weight),
        "近20日涨跌": safe_pct(metrics.get("ret_20")),
        "近60日涨跌": safe_pct(metrics.get("ret_60")),
        "20日波动率": safe_pct(metrics.get("volatility_20")),
        "RSI": round(metrics.get("rsi_14", np.nan), 2),
        "距60日均线": safe_pct(metrics.get("ma_gap_60")),
        "距120日高点回撤": safe_pct(metrics.get("drawdown_from_120_high")),
        "参考止损位": round(stop_loss, 3) if not pd.isna(stop_loss) else np.nan,
        "突破观察价": round(observe_price, 3) if not pd.isna(observe_price) else np.nan,
        "技术理由": reason,
        "技术风险": risk,
        "新闻要点": news_signal["news_summary"],
        "利好新闻数": news_signal["positive_count"],
        "利空新闻数": news_signal["negative_count"],
        "中性新闻数": news_signal["neutral_count"],
        "趋势分": score_parts["trend_score"],
        "动量分": score_parts["momentum_score"],
        "风险分": score_parts["risk_score"],
        "量能分": score_parts["volume_score"],
    }

    return row, display_df, news_df


def model_coverage_summary(df: pd.DataFrame) -> str:
    if df is None or df.empty or "使用模型分" not in df.columns:
        return "模型覆盖：0/0。"
    used = int((df["使用模型分"].astype(str) == "是").sum())
    total = int(len(df))
    source_text = ""
    if "模型来源" in df.columns:
        sources = sorted({str(v).strip() for v in df["模型来源"].dropna().tolist() if str(v).strip()})
        if sources:
            source_text = f" 来源：{', '.join(sources[:3])}。"
    return f"模型覆盖：{used}/{total} 个标的已纳入模型评分。{source_text}"


def analyze_assets_concurrently(
    symbols: List[str],
    start_date: str,
    end_date: str,
    adjust_label: str,
    risk_preference: str,
    holdings: Optional[Dict[str, float]] = None,
    use_news: bool = False
) -> Tuple[List[Dict], Dict[str, pd.DataFrame], Dict[str, pd.DataFrame], List[Dict]]:
    rows = []
    detail_data = {}
    news_data = {}
    errors = []
    holdings = holdings or {}

    if not symbols:
        return rows, detail_data, news_data, errors

    worker_count = min(MAX_ANALYSIS_WORKERS, len(symbols))

    def task(symbol: str):
        current_weight = holdings.get(symbol, 0.0)
        row, df, news_df = analyze_one_asset(
            symbol=symbol,
            start_date=start_date,
            end_date=end_date,
            adjust_label=adjust_label,
            risk_preference=risk_preference,
            current_weight=current_weight,
            use_news=use_news
        )
        return symbol, row, df, news_df

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        future_to_symbol = {
            executor.submit(task, symbol): symbol
            for symbol in symbols
        }

        for future in as_completed(future_to_symbol):
            symbol = future_to_symbol[future]
            try:
                result_symbol, row, df, news_df = future.result()
                rows.append(row)
                detail_data[result_symbol] = df
                news_data[result_symbol] = news_df
            except Exception as e:
                errors.append({
                    "代码": symbol,
                    "错误": str(e)
                })

    return rows, detail_data, news_data, errors


# ============================================================
# 9. 推荐池
# ============================================================

RECOMMEND_POOLS = {
    "稳健蓝筹": [
        "600519", "600036", "601318", "000333", "000651", "600276",
        "601398", "601166", "600900", "600309", "600887", "601668"
    ],
    "成长股": [
        "300750", "002415", "002594", "300760", "300274", "688981",
        "300124", "002230", "688111", "300014", "688012", "002371"
    ],
    "宽基ETF": [
        "510300", "510500", "159915", "588000", "512100",
        "510050", "159919", "159922", "560010", "563300", "510180", "512000"
    ],
    "红利/低波ETF": [
        "510880", "515180", "512890", "560020", "159905",
        "515080", "515300", "563020", "561580", "159999", "159967"
    ],
    "实时强势股/RPS": [],
    "实时强势板块混合": [],
    "本地+实时混合": [
        "600519", "600036", "000333", "300750", "002415",
        "510300", "510500", "159915", "588000", "510880"
    ],
    "混合候选": [
        "600519", "600036", "000333", "300750", "002415",
        "002594", "600276", "688981", "510300", "510500",
        "159915", "588000", "512100", "510880", "515180"
    ],
}


def fetch_realtime_top_stock_candidates(
    top_n: int,
    lookback_days: int = 20
) -> Tuple[List[str], Dict[str, Dict[str, object]], str]:
    import requests

    target_count = max(int(top_n), 10)
    top_sector_count = min(10, max(5, (target_count + 2) // 3))
    top_stock_count = min(8, max(5, target_count // max(top_sector_count, 1) + 2))

    response = requests.get(
        TOP_STOCKS_API_URL,
        params={
            "lookback_days": lookback_days,
            "top_sector_count": top_sector_count,
            "top_stock_count": top_stock_count,
        },
        timeout=TOP_STOCKS_API_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    payload = response.json()

    symbols = []
    metadata = {}

    for sector in payload.get("sectors", []):
        sector_name = sector.get("sector_name", "")
        sector_rank = sector.get("rank", "")
        sector_return = sector.get("sector_20d_return", "")

        for stock in sector.get("stocks", []):
            try:
                symbol = normalize_symbol(stock.get("stock_code", ""))
            except Exception:
                continue

            if symbol in metadata:
                continue

            symbols.append(symbol)
            metadata[symbol] = {
                "推荐来源": "实时强势股/RPS",
                "所属板块": sector_name,
                "板块排名": sector_rank,
                "板块20日涨幅": sector_return,
                "接口20日涨幅": stock.get("stock_20d_return", ""),
                "接口排名": stock.get("rank", ""),
            }

    return symbols[: max(target_count * 2, target_count)], metadata, payload.get("generated_at", "")


def resolve_recommendation_symbols(
    pool_name: str,
    top_n: int
) -> Tuple[List[str], Dict[str, Dict[str, object]], str]:
    metadata = {}
    notes = []
    local_symbols = RECOMMEND_POOLS.get(pool_name, RECOMMEND_POOLS["混合候选"])

    if pool_name in {"实时强势股/RPS", "实时强势板块混合", "本地+实时混合"}:
        try:
            realtime_symbols, realtime_metadata, generated_at = fetch_realtime_top_stock_candidates(top_n)
            metadata.update(realtime_metadata)

            if generated_at:
                notes.append(f"实时强势股接口时间：{generated_at}")

            if pool_name == "实时强势股/RPS":
                return realtime_symbols, metadata, "；".join(notes)

            if pool_name == "实时强势板块混合":
                return realtime_symbols[: max(int(top_n) * 2, 12)], metadata, "；".join(notes)

            local_symbols = list(local_symbols) + realtime_symbols

        except Exception as e:
            notes.append(f"实时强势股接口暂不可用，已使用本地候选：{type(e).__name__}: {str(e)[:80]}")

    symbols = []

    for symbol in local_symbols:
        try:
            normalized = normalize_symbol(symbol)
        except Exception:
            continue

        if normalized not in symbols:
            symbols.append(normalized)

        metadata.setdefault(normalized, {
            "推荐来源": "本地候选池",
            "所属板块": "",
            "板块排名": "",
            "板块20日涨幅": "",
            "接口20日涨幅": "",
            "接口排名": "",
        })

    return symbols, metadata, "；".join(notes)


def run_recommendation_pool(
    pool_name: str,
    risk_preference: str,
    start_date: str,
    end_date: str,
    adjust_label: str,
    top_n: int,
    use_mom_strategy: bool = False,
):
    symbols, recommend_metadata, source_note = resolve_recommendation_symbols(pool_name, int(top_n))
    rows, detail_data, _, errors = analyze_assets_concurrently(
        symbols=symbols,
        start_date=start_date,
        end_date=end_date,
        adjust_label=adjust_label,
        risk_preference=risk_preference,
        holdings={},
        use_news=False,
    )

    if not rows:
        error_df = pd.DataFrame(errors)
        return (
            error_df,
            "推荐池读取失败。可能是 AKShare 数据源暂时不稳定，或候选池中部分代码接口不可用。",
            None,
            error_df,
        )

    rows = _apply_mom_strategy_if_enabled(rows, detail_data, use_mom_strategy)

    df = pd.DataFrame(rows)

    for key, default in [
        ("名称", ""),
        ("所属板块", ""),
        ("推荐来源", "本地候选池"),
        ("板块排名", ""),
        ("板块20日涨幅", ""),
        ("接口20日涨幅", ""),
        ("接口排名", ""),
    ]:
        if key not in df.columns:
            df[key] = default

    for idx, row in df.iterrows():
        symbol = row.get("代码")
        meta = recommend_metadata.get(symbol, {})

        for key, value in meta.items():
            df.at[idx, key] = value

        profile = SYMBOL_PROFILE.get_profile(normalize_symbol(str(symbol)))
        if not str(df.at[idx, "名称"]).strip() or df.at[idx, "名称"] == symbol:
            df.at[idx, "名称"] = profile["名称"]
        if not str(df.at[idx, "所属板块"]).strip():
            df.at[idx, "所属板块"] = profile["所属板块"] or meta.get("所属板块", "")

    df = SYMBOL_PROFILE.fill_sector_column(df)

    df["综合评分"] = pd.to_numeric(df["综合评分"], errors="coerce")
    sort_col = "排序分" if use_mom_strategy and "排序分" in df.columns else "综合评分"
    df = df.sort_values(sort_col, ascending=False).head(int(top_n))

    left_cols = [
        "代码",
        "名称",
        "所属板块",
        "类型",
        "数据日期",
        "当前价格",
        "综合评分",
        "模型评分",
        "模型排名",
        "模型方向概率",
        "模型建议",
        "模型来源",
        "使用模型分",
        "个人策略分",
        "信号层级",
        "排序分",
        "建议动作",
        "建议仓位",
        "推荐来源",
        "接口20日涨幅",
        "近20日涨跌",
        "RSI",
        "策略理由",
        "技术理由",
        "技术风险",
    ]

    df_display = df[[col for col in left_cols if col in df.columns]].copy()

    summary = (
        f"推荐池：{pool_name}。风险偏好：{risk_preference}。"
        f"候选池共 {len(symbols)} 个，本次成功分析 {len(rows)} 个，展示前 {len(df_display)} 个。"
        f"行情会自动采用所选结束日前可获取的最近交易日。"
        f"{model_coverage_summary(df)}"
    )
    if use_mom_strategy:
        summary += " **已启用个人选股经验（低迷横盘→放量唤醒）优先排序；排序分 = 60% 个人策略分 + 40% 已融合模型的综合评分。**"

    if source_note:
        summary += f" {source_note}。"

    if len(df_display) < int(top_n):
        summary += f" 可用成功结果少于 {int(top_n)} 个，因此只展示 {len(df_display)} 个。"

    fig = REPORT_AGENT.plot_score_bar(df)

    return df_display, summary, fig, df_display


def recommendation_context_text(recommend_df) -> str:
    if recommend_df is None:
        return "当前还没有推荐结果。"

    if isinstance(recommend_df, list):
        recommend_df = pd.DataFrame(recommend_df)

    if not isinstance(recommend_df, pd.DataFrame) or recommend_df.empty:
        return "当前还没有推荐结果。"

    cols = [
        "代码", "名称", "所属板块", "类型", "综合评分", "建议动作", "推荐来源",
        "接口20日涨幅", "近20日涨跌", "RSI", "技术理由", "技术风险"
    ]
    existing_cols = [col for col in cols if col in recommend_df.columns]

    lines = []
    for _, row in recommend_df[existing_cols].head(10).iterrows():
        parts = []
        for col in existing_cols:
            value = str(row.get(col, "")).strip()
            if value and value != "nan":
                parts.append(f"{col}={value}")
        lines.append("；".join(parts))

    return "\n".join(lines) if lines else "当前推荐结果缺少可读字段。"


def _recommendation_df(recommend_df) -> pd.DataFrame:
    if isinstance(recommend_df, list):
        return pd.DataFrame(recommend_df)
    if isinstance(recommend_df, pd.DataFrame):
        return recommend_df.copy()
    return pd.DataFrame()


def _pick_row_label(row: pd.Series) -> str:
    code = str(row.get("代码", "")).strip()
    name = str(row.get("名称", "")).strip()
    if name and name != code and name != "nan":
        return f"{name}（{code}）"
    return code or "未知标的"


def _summarize_recommendation_row(row: pd.Series, rank: int) -> str:
    label = _pick_row_label(row)
    score = row.get("综合评分", "")
    action = row.get("建议动作", "")
    sector = row.get("所属板块", "")
    reason = str(row.get("技术理由", "")).strip()
    risk = str(row.get("技术风险", "")).strip()

    parts = [f"{rank}. {label}"]
    if str(score) not in {"", "nan"}:
        parts.append(f"评分 {score}")
    if str(action) not in {"", "nan"}:
        parts.append(f"建议「{action}」")
    if str(sector) not in {"", "nan"}:
        parts.append(f"板块 {sector}")
    if reason:
        parts.append(f"理由：{reason}")
    if risk:
        parts.append(f"风险：{risk}")
    return "；".join(parts)


def recommendation_chat_system_prompt() -> str:
    return (
        "你是「推荐解读助手」，帮助用户理解当前候选推荐表。\n"
        "硬性规则：\n"
        "1. 只能使用用户提供的推荐表字段，禁止编造价格、新闻、资金数据。\n"
        "2. 直接回答问题，禁止重复「我可以帮你」「请刷新推荐」等套话。\n"
        "3. 必须点名具体股票/ETF（名称+代码）、评分、建议动作、板块、技术理由/风险。\n"
        "4. 用通俗中文，分 2-4 点，每点 1-2 句，总长 120-280 字。\n"
        "5. 结尾一句风险提示：仅供参考，不构成投资建议。\n"
        "6. 若信息不足，说明缺什么字段，不要泛泛而谈。"
    )


def build_recommendation_chat_messages(
    message: str,
    recommend_df,
    history: Optional[List[Dict]] = None,
) -> List[Dict[str, str]]:
    context = recommendation_context_text(recommend_df)
    messages = [{"role": "system", "content": recommendation_chat_system_prompt()}]

    if not context.startswith("当前还没有"):
        messages.append({
            "role": "user",
            "content": f"【当前推荐表】\n{context}\n\n请先阅读以上数据，后续问题都基于它回答。",
        })
        messages.append({
            "role": "assistant",
            "content": "好的，我会只根据推荐表里的名称、评分、建议动作、板块和技术理由来解读。",
        })

    for item in (history or [])[-6:]:
        role = str(item.get("role", "")).strip()
        content = str(item.get("content", "")).strip()
        if role in {"user", "assistant"} and content:
            messages.append({"role": role, "content": content})

    messages.append({"role": "user", "content": message})
    return messages


def _extract_chat_completion_text(data: object) -> Optional[str]:
    return extract_chat_completion_text(data)


def call_hf_router_chat_model(
    message: str,
    recommend_df,
    history: Optional[List[Dict]] = None,
    model_name: Optional[str] = None,
) -> Optional[str]:
    model_name = model_name or FREE_CHAT_MODEL
    messages = build_recommendation_chat_messages(message, recommend_df, history)
    return call_hf_router_messages(
        messages=messages,
        model_name=model_name,
        max_tokens=HF_CHAT_MAX_TOKENS,
        timeout_seconds=HF_CHAT_TIMEOUT_SECONDS,
    )


def call_hf_legacy_text_model(
    message: str,
    recommend_df,
    model_name: str,
) -> Optional[str]:
    token = get_hf_token()
    if not token:
        return None

    import requests

    context = recommendation_context_text(recommend_df)
    prompt = (
        f"{recommendation_chat_system_prompt()}\n\n"
        f"推荐表：\n{context}\n\n"
        f"用户问题：{message}\n\n"
        "请用中文直接回答："
    )
    url = HF_LEGACY_INFERENCE_URL.format(model=urllib.parse.quote(legacy_hf_model_id(model_name), safe=""))

    try:
        response = requests.post(
            url,
            headers={"Authorization": f"Bearer {token}"},
            json={
                "inputs": prompt,
                "parameters": {
                    "max_new_tokens": min(HF_CHAT_MAX_TOKENS, 320),
                    "temperature": 0.35,
                    "return_full_text": False,
                },
            },
            timeout=HF_CHAT_TIMEOUT_SECONDS,
        )
        if response.status_code == 503:
            return None
        response.raise_for_status()
        data = response.json()
        if isinstance(data, list) and data:
            text = str(data[0].get("generated_text", "")).strip()
            return text or None
        return extract_chat_completion_text(data)
    except Exception:
        return None


def call_free_hf_chat_model(
    message: str,
    recommend_df,
    history: Optional[List[Dict]] = None,
) -> Optional[str]:
    if not hf_free_chat_enabled():
        return None

    models = hf_chat_model_candidates(news=False)

    for model_name in models:
        answer = call_hf_router_chat_model(
            message=message,
            recommend_df=recommend_df,
            history=history,
            model_name=model_name,
        )
        if answer and len(answer) >= 12:
            return answer

        answer = call_hf_legacy_text_model(message, recommend_df, model_name)
        if answer and len(answer) >= 12:
            return answer

    return None


def rule_based_recommendation_chat(message: str, recommend_df) -> str:
    context = recommendation_context_text(recommend_df)

    if context.startswith("当前还没有"):
        return "请先点击「刷新推荐」。刷新后我可以根据表里的名称、评分和操作建议，帮你解释为什么排在前面、哪些需要谨慎。"

    df = _recommendation_df(recommend_df)
    if df.empty:
        return "推荐表还是空的。请先刷新推荐，再问我「为什么排第一」或「哪些风险大」。"

    text = str(message or "")
    if "综合评分" in df.columns:
        df["综合评分"] = pd.to_numeric(df["综合评分"], errors="coerce")
    else:
        df["综合评分"] = np.nan

    ranked = df.sort_values("综合评分", ascending=False).reset_index(drop=True)
    top_rows = [ranked.iloc[i] for i in range(min(3, len(ranked)))]
    top_lines = [_summarize_recommendation_row(row, i + 1) for i, row in enumerate(top_rows)]

    if any(keyword in text for keyword in ["风险", "回撤", "危险", "避开", "谨慎"]):
        if "建议动作" in df.columns:
            risky = df[
                df["建议动作"].astype(str).str.contains("减仓|卖出|观察|不追高|回避", regex=True, na=False)
            ]
        else:
            risky = pd.DataFrame()

        if risky.empty:
            risky = ranked.tail(min(3, len(ranked)))

        lines = []
        for i, (_, row) in enumerate(risky.head(5).iterrows()):
            lines.append(_summarize_recommendation_row(row, i + 1))

        return (
            "【规则解读】结合当前表，更需要先盯风险的是：\n"
            + "\n".join(lines)
            + "\n\n操作上建议：高分也不追涨，先看 RSI 是否过热、近 20 日涨幅是否过大。仅供参考，不构成投资建议。"
        )

    if any(keyword in text for keyword in ["为什么", "原因", "解释", "逻辑", "第一"]):
        if not top_rows:
            return "表里还没有可排序的评分。请先刷新推荐。"

        leader = top_rows[0]
        leader_label = _pick_row_label(leader)
        leader_reason = str(leader.get("技术理由", "")).strip() or "技术理由字段为空"
        leader_risk = str(leader.get("技术风险", "")).strip()

        return (
            f"【规则解读】{leader_label} 排在最前，主要是因为综合评分更高，且建议动作相对更积极。\n"
            f"- 技术理由：{leader_reason}\n"
            f"- 需要留意：{leader_risk or '暂无明显风险提示'}\n"
            f"- 其他候选：\n" + "\n".join(top_lines[1:])
            + "\n\n这只是基于历史走势的规则排序，不是买入指令。仅供参考，不构成投资建议。"
        )

    if any(keyword in text for keyword in ["etf", "ETF", "搭配", "组合", "分散"]):
        etf_rows = df[df.get("类型", pd.Series(dtype=str)).astype(str).str.contains("ETF", na=False)]
        stock_rows = df[~df.index.isin(etf_rows.index)] if not etf_rows.empty else df

        lines = ["【规则解读】搭配思路（基于当前表，不是固定配方）："]
        if not etf_rows.empty:
            lines.append("ETF 候选：" + "；".join(_pick_row_label(etf_rows.iloc[i]) for i in range(min(2, len(etf_rows)))))
        if not stock_rows.empty:
            lines.append("个股候选：" + "；".join(_pick_row_label(stock_rows.iloc[i]) for i in range(min(2, len(stock_rows)))))
        lines.append("通常可用 ETF 做底仓平滑波动，再用 1-2 只评分靠前的个股做增强，但别超过自己的风险承受能力。")
        lines.append("仅供参考，不构成投资建议。")
        return "\n".join(lines)

    if any(keyword in text for keyword in ["哪个", "推荐", "买", "关注", "前几", "最好"]):
        return (
            "【规则解读】如果只想先看 2-3 个，我会从当前表这样理解：\n"
            + "\n".join(top_lines)
            + "\n\n更稳妥的做法是分批观察，不要一次性重仓。仅供参考，不构成投资建议。"
        )

    return (
        "【规则解读】我理解你的问题是想快速看懂这张推荐表。当前靠前的候选是：\n"
        + "\n".join(top_lines)
        + "\n\n你可以继续问：\n"
        "1. 为什么排第一？\n"
        "2. 哪些风险最大？\n"
        "3. ETF 和股票怎么搭配？\n"
        "（若 Space 已配置 HF Token，会自动切换为更强的免费 AI 解读。）"
    )


def recommendation_chat(message: str, history, recommend_df):
    message = str(message or "").strip()
    history = history or []

    if not message:
        return history, ""

    answer = call_free_hf_chat_model(message, recommend_df, history=history)
    used_ai = bool(answer)

    if not answer:
        answer = rule_based_recommendation_chat(message, recommend_df)
    elif answer.startswith("【规则解读】"):
        used_ai = False

    if used_ai and "不构成投资建议" not in answer and "仅供参考" not in answer:
        answer = answer.rstrip() + "\n\n仅供参考，不构成投资建议。"

    history = list(history)
    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": answer})

    return history, ""


# ============================================================
# 10. 主分析区：多股票/ETF + 持仓 + 新闻
# ============================================================

def _apply_mom_strategy_if_enabled(
    rows: List[Dict],
    detail_data: Dict[str, pd.DataFrame],
    enabled: bool,
) -> List[Dict]:
    if not enabled:
        return rows
    try:
        from mom_strategy import apply_mom_strategy_to_rows

        return apply_mom_strategy_to_rows(rows, detail_data, True)
    except Exception as exc:
        print(f"个人选股策略应用失败: {exc}")
        return rows


def run_portfolio_assistant(
    symbols_text: str,
    holdings_text: str,
    focus_symbol: str,
    risk_preference: str,
    start_date: str,
    end_date: str,
    adjust_label: str,
    use_news: bool,
    use_mom_strategy: bool = False,
):
    try:
        symbols = parse_symbol_text(symbols_text)
        holdings = parse_holdings_text(holdings_text)

        for h_symbol in holdings.keys():
            if h_symbol not in symbols:
                symbols.append(h_symbol)

        if not symbols:
            raise ValueError("请至少输入一个股票或ETF代码。")

        rows, detail_data, news_data, errors = analyze_assets_concurrently(
            symbols=symbols,
            start_date=start_date,
            end_date=end_date,
            adjust_label=adjust_label,
            risk_preference=risk_preference,
            holdings=holdings,
            use_news=use_news
        )

        if not rows:
            raise ValueError(f"所有代码都分析失败：{errors}")

        rows = _apply_mom_strategy_if_enabled(rows, detail_data, use_mom_strategy)

        decision_df = pd.DataFrame(rows)
        decision_df["综合评分"] = pd.to_numeric(decision_df["综合评分"], errors="coerce")
        sort_col = "排序分" if use_mom_strategy and "排序分" in decision_df.columns else "综合评分"
        decision_df = decision_df.sort_values(sort_col, ascending=False)
        decision_df = SYMBOL_PROFILE.fill_sector_column(decision_df)

        total_current_weight = sum(holdings.values())

        suggested_weights = []
        for value in decision_df["建议仓位"].tolist():
            if isinstance(value, str) and value.endswith("%"):
                suggested_weights.append(float(value.replace("%", "")) / 100.0)
            else:
                suggested_weights.append(0.0)

        total_suggested_weight = sum(suggested_weights)

        positive_list = decision_df[decision_df["建议动作"].str.contains("买入|继续持有|持有", regex=True, na=False)]["代码"].tolist()
        reduce_list = decision_df[decision_df["建议动作"].str.contains("减仓|卖出|回避", regex=True, na=False)]["代码"].tolist()
        watch_list = decision_df[decision_df["建议动作"].str.contains("观察|暂不", regex=True, na=False)]["代码"].tolist()

        overall_lines = []
        overall_lines.append("## 总体结论")
        if use_mom_strategy:
            overall_lines.append(
                "本次已启用**个人选股经验**：优先筛选「长期低换手横盘沉睡 → 近期放量换手放大」的标的；"
                "排序分 = 60% 个人策略分 + 40% 已融合模型、技术、新闻、风险与仓位的综合评分。"
            )
        overall_lines.append(model_coverage_summary(decision_df))

        asof_pairs = []
        if "数据日期" in decision_df.columns:
            for _, item in decision_df[["代码", "数据日期"]].dropna().iterrows():
                asof_pairs.append(f"{item['代码']}：{item['数据日期']}")

        if asof_pairs:
            overall_lines.append(f"本次按所选结束日前可获取的最近交易日分析：{', '.join(asof_pairs)}。")

        if total_suggested_weight > total_current_weight + 0.05:
            overall_lines.append("当前系统建议的目标仓位高于现有仓位，可以考虑分批增加，但不建议一次性满仓。")
        elif total_suggested_weight < total_current_weight - 0.05:
            overall_lines.append("当前系统建议的目标仓位低于现有仓位，说明部分标的风险或趋势不够理想，可以考虑降低仓位。")
        else:
            overall_lines.append("当前系统建议仓位与现有仓位接近，整体以持有和观察为主。")

        if positive_list:
            overall_lines.append(f"偏正面标的：{', '.join(positive_list)}。")

        if reduce_list:
            overall_lines.append(f"需要控制风险的标的：{', '.join(reduce_list)}。")

        if watch_list:
            overall_lines.append(f"建议继续观察的标的：{', '.join(watch_list)}。")

        if use_news:
            news_positive = int(pd.to_numeric(decision_df["利好新闻数"], errors="coerce").fillna(0).sum())
            news_negative = int(pd.to_numeric(decision_df["利空新闻数"], errors="coerce").fillna(0).sum())
            overall_lines.append("")
            overall_lines.append("## 新闻面提示")
            overall_lines.append(f"本次合计识别到偏利好新闻 {news_positive} 条，偏利空新闻 {news_negative} 条。新闻只作为辅助调整，不直接决定买卖。")

        overall_lines.append("")
        overall_lines.append("## 操作原则")
        overall_lines.append("1. 单只股票不要一次性重仓；")
        overall_lines.append("2. ETF 可以作为底仓，但也需要看趋势和回撤；")
        overall_lines.append("3. 分批买入优先于一次性买入；")
        overall_lines.append("4. 跌破参考止损位后，应重新评估，不要机械补仓；")
        overall_lines.append("5. 页面输出是辅助决策，不是投资建议。")

        if errors:
            overall_lines.append("")
            overall_lines.append("## 未成功分析的代码")
            for item in errors:
                overall_lines.append(f"- {item['代码']}: {item['错误']}")

        summary_md = "\n".join(overall_lines)

        portfolio_cols = [
            "代码",
            "名称",
            "所属板块",
            "类型",
            "数据日期",
            "技术评分",
            "模型评分",
            "模型排名",
            "模型方向概率",
            "模型建议",
            "模型来源",
            "使用模型分",
            "新闻调整",
            "综合评分",
            "个人策略分",
            "信号层级",
            "排序分",
            "策略理由",
            "策略风险",
            "当日换手",
            "20日量比",
            "新闻结论",
            "建议动作",
            "当前仓位",
            "建议仓位",
            "仓位调整",
            "当前价格",
            "近20日涨跌",
            "近60日涨跌",
            "RSI",
            "距60日均线",
            "距120日高点回撤",
            "参考止损位",
            "突破观察价",
            "技术理由",
            "技术风险",
            "新闻要点",
        ]

        decision_display = decision_df[
            [col for col in portfolio_cols if col in decision_df.columns]
        ].copy()

        if focus_symbol is None or str(focus_symbol).strip() == "":
            focus_symbol = decision_df.iloc[0]["代码"]

        focus_symbol = normalize_symbol(focus_symbol)

        if focus_symbol not in detail_data:
            focus_symbol = decision_df.iloc[0]["代码"]

        focus_df = detail_data[focus_symbol]
        focus_news = news_data.get(focus_symbol, pd.DataFrame())
        focus_news_display = format_news_markdown(focus_news)

        price_fig = REPORT_AGENT.plot_price(focus_df, focus_symbol)
        score_fig = REPORT_AGENT.plot_score_bar(decision_df)

        csv_path = save_csv(decision_df)

        return summary_md, decision_display, focus_news_display, price_fig, score_fig, csv_path

    except Exception as e:
        print(traceback.format_exc())

        return (
            f"分析失败：{str(e)}",
            pd.DataFrame(),
            "分析失败，暂无新闻。",
            None,
            None,
            None
        )


# ============================================================
# 11. Gradio 页面
# ============================================================

with gr.Blocks(title="A股/ETF 智能持仓助手") as demo:
    gr.Markdown("# A股 / ETF 智能持仓助手")
    gr.Markdown(
        """
        面向个人投资者的 A 股与 ETF 辅助决策工具。  
        在关注列表与持仓基础上，结合历史走势、技术信号、仓位风险与新闻要点，输出操作建议与仓位参考。  
        结论仅供研究参考，不构成投资建议。
        """
    )

    with gr.Tab("智能选股与持仓助手"):
        use_mom_strategy = gr.Checkbox(
            label="启用个人选股经验（低迷横盘 → 低换手沉睡 → 放量唤醒，勾选后优先排序）",
            value=False,
            info="默认：模型 + 技术 + 新闻 + 风险 + 仓位综合评分；勾选后按个人经验加权（60% 个人策略分 + 40% 已融合模型的综合评分）。",
        )

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("## 候选推荐")

                pool_name = gr.Dropdown(
                    label="推荐池",
                    choices=list(RECOMMEND_POOLS.keys()),
                    value="混合候选"
                )

                pool_risk = gr.Dropdown(
                    label="风险偏好",
                    choices=["稳健", "平衡", "激进"],
                    value="平衡"
                )

                pool_start_date = gr.Textbox(
                    label="开始日期",
                    value=default_start_date_text()
                )

                pool_end_date = gr.Textbox(
                    label="结束日期",
                    value=default_end_date_text()
                )

                pool_adjust = gr.Dropdown(
                    label="复权方式",
                    choices=["前复权", "后复权", "不复权"],
                    value="前复权"
                )

                pool_top_n = gr.Slider(
                    label="显示前 N 个",
                    minimum=3,
                    maximum=10,
                    step=1,
                    value=5
                )

                refresh_button = gr.Button("刷新推荐", variant="secondary")

                recommend_summary = gr.Markdown(label="推荐说明")
                recommend_table = gr.Dataframe(label="候选推荐")
                recommend_plot = gr.Plot(label="推荐评分（可拖拽、滚轮缩放）")
                recommend_state = gr.State(pd.DataFrame())

                refresh_button.click(
                    fn=run_recommendation_pool,
                    inputs=[
                        pool_name,
                        pool_risk,
                        pool_start_date,
                        pool_end_date,
                        pool_adjust,
                        pool_top_n,
                        use_mom_strategy,
                    ],
                    outputs=[
                        recommend_table,
                        recommend_summary,
                        recommend_plot,
                        recommend_state
                    ]
                )

            with gr.Column(scale=3):
                gr.Markdown("## 自选标的与持仓分析")

                symbols_text = gr.Textbox(
                    label="输入你关注的股票/ETF代码",
                    value="600519,300750,510300,159915",
                    lines=3,
                    placeholder="例如：600519,300750,510300,159915"
                )

                portfolio_prefill_msg = gr.Markdown("")
                portfolio_prefill_btn = gr.Button(
                    "从 experiments/my_portfolio.yaml 填入持仓与关注",
                    variant="secondary",
                    size="sm",
                )

                holdings_text = gr.Textbox(
                    label="当前持仓，可选。格式：代码,仓位百分比",
                    value="600519,20\n510300,30",
                    lines=5,
                    placeholder="例如：\n600519,20\n300750,10\n510300,30"
                )

                with gr.Row():
                    focus_symbol = gr.Textbox(
                        label="重点查看代码，可选",
                        value="600519"
                    )

                    main_risk = gr.Dropdown(
                        label="风险偏好",
                        choices=["稳健", "平衡", "激进"],
                        value="平衡"
                    )

                with gr.Row():
                    main_start_date = gr.Textbox(
                        label="开始日期",
                        value=default_start_date_text()
                    )

                    main_end_date = gr.Textbox(
                        label="结束日期",
                        value=default_end_date_text()
                    )

                    main_adjust = gr.Dropdown(
                        label="复权方式",
                        choices=["前复权", "后复权", "不复权"],
                        value="前复权"
                    )

                use_news = gr.Checkbox(
                    label="结合相关新闻要点",
                    value=True
                )

                analyze_button = gr.Button("一键分析", variant="primary")

                overall_summary = gr.Markdown(label="总体结论")
                decision_table = gr.Dataframe(label="每只股票/ETF决策表")
                news_table = gr.Markdown(
                    label="重点标的相关新闻要点",
                    value="分析完成后，这里会显示可点击标题跳转的新闻列表。",
                )
                focus_price_plot = gr.Plot(
                    label="重点标的 K 线图（蜡烛图，可拖拽缩放）",
                )
                portfolio_score_plot = gr.Plot(label="组合评分图（可交互）")
                decision_file = gr.File(label="下载分析结果 CSV")

                analyze_button.click(
                    fn=run_portfolio_assistant,
                    inputs=[
                        symbols_text,
                        holdings_text,
                        focus_symbol,
                        main_risk,
                        main_start_date,
                        main_end_date,
                        main_adjust,
                        use_news,
                        use_mom_strategy,
                    ],
                    outputs=[
                        overall_summary,
                        decision_table,
                        news_table,
                        focus_price_plot,
                        portfolio_score_plot,
                        decision_file
                    ]
                )

        gr.Markdown("## 推荐解读")
        gr.Markdown(
            f"""
            可结合上方候选推荐结果提问，支持**多轮对话**（会记住上文）。  
            - **AI 模式**：Space 上检测到 Hugging Face Token 时自动启用，默认模型 `{FREE_CHAT_MODEL}`（免费推理）。  
            - **规则模式**：AI 繁忙或未配置 Token 时回退，回答会带「【规则解读】」前缀。  
            对话框可拖拽右下角调整高度。
            """
        )
        recommend_chatbot = gr.Chatbot(
            label="智能解读助手",
            height=480,
            min_height=360,
            max_height=900,
            resizable=True,
        )
        with gr.Row():
            recommend_chat_input = gr.Textbox(
                label="问问当前推荐结果",
                lines=2,
                scale=5,
                placeholder="例如：为什么排第一？哪些风险最大？ETF和股票怎么搭配？",
            )
            recommend_chat_button = gr.Button("发送", scale=1, min_width=120)

        recommend_chat_button.click(
            fn=recommendation_chat,
            inputs=[
                recommend_chat_input,
                recommend_chatbot,
                recommend_state,
            ],
            outputs=[
                recommend_chatbot,
                recommend_chat_input,
            ],
        )

        recommend_chat_input.submit(
            fn=recommendation_chat,
            inputs=[
                recommend_chat_input,
                recommend_chatbot,
                recommend_state,
            ],
            outputs=[
                recommend_chatbot,
                recommend_chat_input,
            ],
        )

    with gr.Tab("数据源检查"):
        gr.Markdown("用于检查股票或 ETF 是否能通过 AKShare 获取数据。")

        with gr.Row():
            check_symbol = gr.Textbox(
                label="股票/ETF代码",
                value="600519"
            )

            check_start_date = gr.Textbox(
                label="开始日期",
                value=default_start_date_text()
            )

            check_end_date = gr.Textbox(
                label="结束日期",
                value=default_end_date_text()
            )

            check_adjust = gr.Dropdown(
                label="复权方式",
                choices=["前复权", "后复权", "不复权"],
                value="前复权"
            )

        check_button = gr.Button("检查数据源")
        check_summary = gr.JSON(label="检查结果")
        check_table = gr.Dataframe(label="最近20行数据")

        check_button.click(
            fn=check_data_source,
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

    with gr.Tab("环境诊断"):
        diagnose_button = gr.Button("运行环境诊断")
        diagnose_output = gr.JSON(label="环境诊断结果")

        diagnose_button.click(
            fn=environment_diagnosis,
            inputs=[],
            outputs=diagnose_output
        )

    with gr.Tab("使用说明"):
        gr.Markdown(
            """
            ## 如何使用

            1. 在「候选推荐」区选择推荐池与风险偏好，点击「刷新推荐」查看当前候选标的。
            2. 页面下方「推荐解读」可结合候选结果提问，对话框支持拖拽调整高度。
            3. 在「自选标的与持仓分析」区输入关注的股票/ETF 代码；持仓为选填，填写后可获得仓位调整建议。
            4. 可选勾选「启用个人选股经验」，按横盘沉睡→放量唤醒规则优先排序。
            5. 勾选「结合相关新闻要点」后，系统抓取近期新闻标题，新闻面仅作辅助调整。
            6. 点击「一键分析」，查看总体结论、逐标的操作建议与相关新闻要点。

            ## 建议动作含义

            - 谨慎买入：技术面和风险较合适，但仍建议分批。
            - 继续持有：已有仓位可以继续观察。
            - 持有，不追高：趋势好但短期偏热，不建议继续追。
            - 观察：信号一般，暂时不急着操作。
            - 减仓观察：风险或趋势已经变弱。
            - 风险卖出：趋势较差且风险较高。

            ## 新闻分析说明

            新闻模块不会直接决定买卖。  
            新闻来源为**东方财富 + 新浪财经**，时间范围为**近两周**（默认 14 天）。  
            新闻情绪**由 LLM 对抓取到的每条新闻逐批完整打分**（可用 OpenAI 兼容 API 或 Space 的 HF_TOKEN），不使用关键词规则。  
            新闻标题可直接点击跳转原文。  
            它只对技术评分做有限调整（约 ±10 分）。  
            新闻调整范围约为 -10 到 +10 分，避免单条新闻标题造成过度决策。

            ## 风险提示

            本系统不是自动交易系统，也不是投资顾问。  
            它只能根据历史行情、趋势、波动率、成交量、RSI、回撤和新闻标题要点提供辅助判断。  
            任何买卖决策仍需要结合基本面、市场环境、个人风险承受能力和资金安排。
            """
        )

    with gr.Accordion("QuantLab 模型评分版本", open=False):
        quantlab_status_footer = gr.Markdown(value=render_quantlab_status_footer())

    portfolio_prefill_btn.click(
        fn=prefill_inputs_from_portfolio_yaml,
        inputs=[],
        outputs=[symbols_text, holdings_text, portfolio_prefill_msg],
    )

    demo.load(
        fn=render_quantlab_status_footer,
        inputs=[],
        outputs=quantlab_status_footer,
    )


if __name__ == "__main__":
    import os

    # Gradio 6 在 HF Space 默认 SSR 会检测 localhost 并抛 ValueError；关闭 SSR 即可稳定部署
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", "7860")),
        ssr_mode=False,
    )
