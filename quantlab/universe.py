from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml

from quantlab.config import LARGE_POOL_MAX_SYMBOLS, LARGE_POOL_NAMES
from quantlab.utils import normalize_symbol

LAB_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PRESETS_PATH = LAB_ROOT / "experiments" / "universe_presets.yaml"
LARGE_POOL_PATH = LAB_ROOT / "experiments" / "universe_large_pool.yaml"

# 动态大池：合并 API 强势板块 + 静态大池
DYNAMIC_LARGE_POOL_NAME = "大池动态"


def load_universe_presets(path: Optional[Path] = None) -> Dict[str, List[str]]:
    path = path or DEFAULT_PRESETS_PATH
    presets: Dict[str, List[str]] = {}

    if path.exists():
        with path.open("r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle) or {}
        for name, symbols in raw.items():
            if not isinstance(symbols, list):
                continue
            cleaned = []
            for item in symbols:
                try:
                    cleaned.append(normalize_symbol(str(item)))
                except ValueError:
                    continue
            if cleaned:
                presets[str(name)] = list(dict.fromkeys(cleaned))

    if LARGE_POOL_PATH.exists():
        with LARGE_POOL_PATH.open("r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle) or {}
        for name, symbols in raw.items():
            if not isinstance(symbols, list):
                continue
            cleaned = []
            for item in symbols:
                try:
                    cleaned.append(normalize_symbol(str(item)))
                except ValueError:
                    continue
            if cleaned:
                presets[str(name)] = list(dict.fromkeys(cleaned))

    return presets


def list_preset_names(path: Optional[Path] = None) -> List[str]:
    names = sorted(load_universe_presets(path).keys())
    if DYNAMIC_LARGE_POOL_NAME not in names:
        names.append(DYNAMIC_LARGE_POOL_NAME)
    return sorted(names)


def _effective_max_symbols(pool_name: Optional[str], max_symbols: int) -> int:
    if pool_name and pool_name.strip() in LARGE_POOL_NAMES | {DYNAMIC_LARGE_POOL_NAME}:
        return max(max_symbols, LARGE_POOL_MAX_SYMBOLS)
    return max_symbols


def resolve_dynamic_large_pool(max_symbols: int = LARGE_POOL_MAX_SYMBOLS) -> Tuple[List[str], Dict[str, object]]:
    """大池动态：hujka Top Stocks API + 静态大池 合并。"""
    from quantlab.top_stocks_client import fetch_top_stocks_universe

    presets = load_universe_presets()
    static = presets.get("大池", [])
    meta: Dict[str, object] = {"static_count": len(static)}

    try:
        api_symbols, api_meta, generated_at = fetch_top_stocks_universe(
            max_symbols=max_symbols,
            top_sector_count=20,
            top_stock_count=10,
        )
        meta["api_count"] = len(api_symbols)
        meta["api_generated_at"] = generated_at
        meta["api_sectors"] = sorted({str(v.get("sector", "")) for v in api_meta.values() if v.get("sector")})
    except Exception as exc:
        api_symbols = []
        api_meta = {}
        meta["api_error"] = str(exc)

    merged: List[str] = []
    for sym in api_symbols + static:
        if sym not in merged:
            merged.append(sym)

    cap = _effective_max_symbols("大池", max_symbols)
    if len(merged) > cap:
        merged = merged[:cap]

    meta["merged_count"] = len(merged)
    return merged, meta


def resolve_universe(
    *,
    symbols: Optional[str] = None,
    pool: Optional[str] = None,
    watchlist_file: Optional[str] = None,
    presets_path: Optional[Path] = None,
    max_symbols: int = 80,
) -> List[str]:
    """合并 --symbols / --pool / 自选文件，去重并限制数量。"""
    from quantlab.config import DEFAULT_UNIVERSE

    pool_name = pool.strip() if pool else ""
    cap = _effective_max_symbols(pool_name or None, max_symbols)

    if pool_name == DYNAMIC_LARGE_POOL_NAME:
        universe, _ = resolve_dynamic_large_pool(max_symbols=cap)
        # 仍可叠加 --symbols / watchlist
        extra: List[str] = list(universe)
        if symbols:
            for item in symbols.split(","):
                item = item.strip()
                if item:
                    extra.append(normalize_symbol(item))
        if watchlist_file:
            path = Path(watchlist_file).expanduser()
            if path.exists():
                for line in path.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    token = line.split("#", 1)[0].strip()
                    if "," in token:
                        token = token.split(",", 1)[0].strip()
                    extra.append(normalize_symbol(token))
        universe = list(dict.fromkeys(extra))[:cap]
        return universe

    presets = load_universe_presets(presets_path)
    resolved: List[str] = []

    if pool_name:
        if pool_name not in presets:
            available = "、".join(list_preset_names(presets_path)) or "（无预设文件）"
            raise ValueError(f"未知方向「{pool_name}」。可选：{available}")
        resolved.extend(presets[pool_name])

    if symbols:
        for item in symbols.split(","):
            item = item.strip()
            if not item:
                continue
            resolved.append(normalize_symbol(item))

    if watchlist_file:
        path = Path(watchlist_file).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"自选文件不存在：{path}")
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            token = line.split("#", 1)[0].strip()
            if "," in token:
                token = token.split(",", 1)[0].strip()
            if ":" in token and token.split(":", 1)[0].strip().isdigit():
                token = token.split(":", 1)[0].strip()
            resolved.append(normalize_symbol(token))

    if not resolved:
        from quantlab.config import DEFAULT_UNIVERSE as DU

        resolved = list(DU)

    universe = list(dict.fromkeys(resolved))
    if len(universe) > cap:
        raise ValueError(
            f"股票池 {len(universe)} 只，超过上限 {cap}。"
            "请缩小 --pool / --symbols，或调高 --max-symbols。"
        )
    return universe


def format_universe_summary(universe: List[str], pool: Optional[str] = None) -> str:
    prefix = f"方向={pool}，" if pool else ""
    preview = "、".join(universe[:8])
    suffix = "..." if len(universe) > 8 else ""
    return f"{prefix}共 {len(universe)} 只：{preview}{suffix}"
