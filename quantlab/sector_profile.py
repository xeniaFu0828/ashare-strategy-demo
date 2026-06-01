"""股票 → 行业/赛道标签（东财 + 本地 sector_map + Top Stocks API 元数据）。"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import pandas as pd
import requests
import yaml

from quantlab.utils import is_probable_etf, normalize_symbol

LAB_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SECTOR_MAP_PATH = LAB_ROOT / "experiments" / "sector_map.yaml"

_EM_FIELDS = (
    "f120,f121,f122,f174,f175,f59,f163,f43,f57,f58,f169,f170,f46,f44,f51,f168,f47,"
    "f164,f116,f60,f45,f52,f50,f48,f167,f117,f71,f161,f49,f530,f135,f136,f137,f138,"
    "f139,f141,f142,f144,f145,f147,f148,f140,f143,f146,f149,f55,f62,f162,f92,f173,f104,"
    "f105,f84,f85,f183,f184,f185,f186,f187,f188,f189,f190,f191,f192,f107,f111,f86,f177,f78,"
    "f110,f262,f263,f264,f267,f268,f255,f256,f257,f258,f127,f199,f128,f198,f259,f260,f261,"
    "f171,f277,f278,f279,f288,f152,f250,f251,f252,f253,f254,f269,f270,f271,f272,f273,f274,"
    "f275,f276,f265,f266,f289,f290,f286,f285,f292,f293,f294,f295,f43"
)


def load_sector_map(path: Optional[Path] = None) -> Dict[str, str]:
    path = path or DEFAULT_SECTOR_MAP_PATH
    if not path.exists():
        return {}

    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}

    mapping = raw.get("sectors") if isinstance(raw, dict) else raw
    if not isinstance(mapping, dict):
        return {}

    out: Dict[str, str] = {}
    for code, sector in mapping.items():
        try:
            out[normalize_symbol(str(code))] = str(sector).strip()
        except Exception:
            continue
    return out


def _sector_from_eastmoney(symbol: str) -> str:
    try:
        market_code = 1 if symbol.startswith("6") else 0
        response = requests.get(
            "https://push2.eastmoney.com/api/qt/stock/get",
            params={
                "fltt": "2",
                "invt": "2",
                "fields": _EM_FIELDS,
                "secid": f"{market_code}.{symbol}",
            },
            timeout=12,
        )
        response.raise_for_status()
        data = (response.json() or {}).get("data") or {}
        sector = str(data.get("f127", "")).strip()
        if sector and sector not in {"--", "-"}:
            return sector
    except Exception:
        pass
    return ""


def _etf_bucket(symbol: str) -> str:
    if symbol.startswith(("510", "511", "512", "513", "515", "516", "517", "518", "560", "561", "562", "563", "588")):
        return "宽基策略ETF"
    if symbol.startswith(("159", "150", "161", "162")):
        return "行业主题ETF"
    return "ETF"


class SectorProfileAgent:
    def __init__(
        self,
        static_map: Optional[Dict[str, str]] = None,
        api_metadata: Optional[Dict[str, Dict[str, object]]] = None,
    ):
        self.static_map = static_map if static_map is not None else load_sector_map()
        self.api_metadata = api_metadata or {}
        self._cache: Dict[str, str] = {}

    def get_sector(self, symbol: str) -> str:
        symbol = normalize_symbol(symbol)
        if symbol in self._cache:
            return self._cache[symbol]

        if symbol in self.api_metadata:
            api_sector = str(self.api_metadata[symbol].get("sector", "")).strip()
            if api_sector:
                self._cache[symbol] = api_sector
                return api_sector

        if symbol in self.static_map:
            self._cache[symbol] = self.static_map[symbol]
            return self.static_map[symbol]

        if is_probable_etf(symbol):
            sector = _etf_bucket(symbol)
            self._cache[symbol] = sector
            return sector

        em_sector = _sector_from_eastmoney(symbol)
        sector = em_sector or "未分类"
        self._cache[symbol] = sector
        return sector

    def build_symbol_sector_map(self, universe: list[str]) -> Dict[str, str]:
        return {normalize_symbol(s): self.get_sector(s) for s in universe}

    def attach_sector_column(self, panel: pd.DataFrame) -> pd.DataFrame:
        out = panel.copy()
        sym_map = self.build_symbol_sector_map(out["symbol"].astype(str).unique().tolist())
        out["sector"] = out["symbol"].astype(str).map(sym_map).fillna("未分类")
        return out
