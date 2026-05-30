from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import yaml

from quantlab.config import DEFAULT_UNIVERSE
from quantlab.utils import normalize_symbol

LAB_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PRESETS_PATH = LAB_ROOT / "experiments" / "universe_presets.yaml"


def load_universe_presets(path: Optional[Path] = None) -> Dict[str, List[str]]:
    path = path or DEFAULT_PRESETS_PATH
    if not path.exists():
        return {}

    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}

    presets: Dict[str, List[str]] = {}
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
    return sorted(load_universe_presets(path).keys())


def resolve_universe(
    *,
    symbols: Optional[str] = None,
    pool: Optional[str] = None,
    watchlist_file: Optional[str] = None,
    presets_path: Optional[Path] = None,
    max_symbols: int = 30,
) -> List[str]:
    """合并 --symbols / --pool / 自选文件，去重并限制数量。"""
    presets = load_universe_presets(presets_path)
    resolved: List[str] = []

    if pool:
        pool_name = pool.strip()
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
        resolved = list(DEFAULT_UNIVERSE)

    universe = list(dict.fromkeys(resolved))
    if len(universe) > max_symbols:
        raise ValueError(
            f"股票池 {len(universe)} 只，超过上限 {max_symbols}。"
            "请缩小 --pool / --symbols，或调高 --max-symbols。"
        )
    return universe


def format_universe_summary(universe: List[str], pool: Optional[str] = None) -> str:
    prefix = f"方向={pool}，" if pool else ""
    preview = "、".join(universe[:8])
    suffix = "..." if len(universe) > 8 else ""
    return f"{prefix}共 {len(universe)} 只：{preview}{suffix}"
