"""
Tabular + PatchTST + 可选唤醒规则分 融合，并按池内排名生成 model_action。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Union

import numpy as np
import pandas as pd
import yaml

from quantlab.deep_patchtst import PatchTSTResearchAgent
from quantlab.model_agent import TrainedModel
from quantlab.utils import is_probable_etf, normalize_symbol, score_to_action


@dataclass
class FusionConfig:
    tabular_weight: float = 0.55
    patchtst_weight: float = 0.35
    awakening_weight: float = 0.10
    use_rank_actions: bool = True
    strong_top_pct: float = 0.05
    hold_top_pct: float = 0.15
    trim_bottom_pct: float = 0.15
    risk_bottom_pct: float = 0.05
    final_model_weight: float = 0.40
    final_technical_weight: float = 0.25
    final_risk_weight: float = 0.15
    final_neutral_weight: float = 0.20


def load_portfolio_symbols(
    path: Optional[Union[str, Path]] = None,
    holdings: Optional[Sequence[str]] = None,
    watchlist: Optional[Sequence[str]] = None,
) -> Dict[str, List[str]]:
    """从 YAML 或参数读取持仓 / 关注列表。"""
    out = {"holdings": [], "watchlist": []}
    if path:
        p = Path(path)
        if p.exists():
            raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
            out["holdings"] = [normalize_symbol(s) for s in raw.get("holdings", [])]
            out["watchlist"] = [normalize_symbol(s) for s in raw.get("watchlist", [])]
    if holdings:
        out["holdings"] = [normalize_symbol(s) for s in holdings]
    if watchlist:
        out["watchlist"] = [normalize_symbol(s) for s in watchlist]
    return out


def _normalize_symbol_list(symbols: Optional[Sequence[str]]) -> List[str]:
    if not symbols:
        return []
    seen: Set[str] = set()
    out: List[str] = []
    for s in symbols:
        try:
            sym = normalize_symbol(s)
        except ValueError:
            continue
        if sym not in seen:
            seen.add(sym)
            out.append(sym)
    return out


def cross_section_rank_score(values: pd.Series) -> pd.Series:
    """横截面百分位 → 0–100，避免绝对分阈值导致全员减仓或全员强势持有。"""
    s = pd.to_numeric(values, errors="coerce")
    if s.notna().sum() < 2:
        return pd.Series(50.0, index=s.index)
    ranks = s.rank(method="average", pct=True)
    return (ranks * 100.0).clip(0, 100)


def rank_to_action(rank: int, universe_size: int, cfg: FusionConfig) -> str:
    if universe_size <= 0 or not np.isfinite(rank):
        return "观察"
    pct = float(rank) / float(universe_size)
    if pct <= cfg.strong_top_pct:
        return "强势持有"
    if pct <= cfg.strong_top_pct + cfg.hold_top_pct:
        return "继续持有"
    if pct <= 0.5:
        return "观察"
    if pct <= 1.0 - cfg.risk_bottom_pct:
        return "减仓观察"
    return "风险回避"


def assign_actions_from_rank(
    df: pd.DataFrame,
    score_col: str = "model_score",
    rank_col: str = "model_rank",
    cfg: Optional[FusionConfig] = None,
) -> pd.Series:
    cfg = cfg or FusionConfig()
    n = int(len(df))
    if not cfg.use_rank_actions:
        return df[score_col].apply(score_to_action)

    ranks = pd.to_numeric(df[rank_col], errors="coerce")
    return ranks.apply(lambda r: rank_to_action(int(r), n, cfg))


def _latest_panel(panel: pd.DataFrame) -> pd.DataFrame:
    latest = (
        panel.sort_values("date")
        .groupby("symbol", as_index=False)
        .tail(1)
        .reset_index(drop=True)
    )
    latest = latest.copy()
    latest["symbol"] = latest["symbol"].astype(str).map(normalize_symbol)
    return latest


def _tabular_scores(latest: pd.DataFrame, model: TrainedModel) -> pd.Series:
    raw = pd.Series(model.predict(latest), index=latest.index, dtype=float)
    return cross_section_rank_score(raw)


def _patchtst_scores(
    panel: pd.DataFrame,
    feature_columns: List[str],
    patch_agent: PatchTSTResearchAgent,
) -> pd.DataFrame:
    patch_table = patch_agent.build_latest_scores(panel, feature_columns, model_source="PatchTST")
    patch_table["symbol"] = patch_table["symbol"].astype(str).map(normalize_symbol)
    return patch_table.set_index("symbol")


def _risk_scores(latest: pd.DataFrame) -> pd.Series:
    if "volatility_20" not in latest.columns:
        return pd.Series(70.0, index=latest.index)
    vol = pd.to_numeric(latest["volatility_20"], errors="coerce").fillna(0)
    return (70 - vol * 800).clip(25, 90)


def build_fused_scores_table(
    panel: pd.DataFrame,
    feature_columns: List[str],
    tabular_model: TrainedModel,
    patch_agent: Optional[PatchTSTResearchAgent] = None,
    *,
    holdings: Optional[Sequence[str]] = None,
    watchlist: Optional[Sequence[str]] = None,
    portfolio_path: Optional[Union[str, Path]] = None,
    awakening_blend: Optional[Dict[str, float]] = None,
    cfg: Optional[FusionConfig] = None,
) -> pd.DataFrame:
    cfg = cfg or FusionConfig()
    portfolio = load_portfolio_symbols(portfolio_path, holdings, watchlist)
    hold_set = set(portfolio["holdings"])
    watch_set = set(portfolio["watchlist"])

    latest = _latest_panel(panel)
    n = len(latest)

    latest["tabular_score"] = _tabular_scores(latest, tabular_model).values
    latest["patchtst_score"] = np.nan
    latest["model_pred_return"] = np.nan
    latest["direction_prob"] = np.nan

    patch_weight = cfg.patchtst_weight
    if patch_agent is not None and patch_agent.model is not None:
        patch_df = _patchtst_scores(panel, feature_columns, patch_agent)
        latest["patchtst_score"] = latest["symbol"].map(patch_df["model_score"])
        latest["model_pred_return"] = latest["symbol"].map(patch_df.get("model_pred_return", pd.Series(dtype=float)))
        latest["direction_prob"] = latest["symbol"].map(patch_df.get("direction_prob", pd.Series(dtype=float)))
    else:
        patch_weight = 0.0

    aw_weight = cfg.awakening_weight if "aw_rule_score" in latest.columns else 0.0
    tab_weight = cfg.tabular_weight
    total = tab_weight + patch_weight + aw_weight
    if total <= 0:
        tab_weight, patch_weight, aw_weight = 1.0, 0.0, 0.0
        total = 1.0
    tab_w = tab_weight / total
    patch_w = patch_weight / total
    aw_w = aw_weight / total

    fused = tab_w * latest["tabular_score"].fillna(50)
    if patch_w > 0:
        fused = fused + patch_w * latest["patchtst_score"].fillna(50)
    if aw_w > 0:
        aw = cross_section_rank_score(pd.to_numeric(latest["aw_rule_score"], errors="coerce"))
        latest["awakening_score"] = aw
        fused = fused + aw_w * aw.fillna(50)

    latest["model_score"] = fused.clip(0, 100)
    latest["ml_score_raw"] = latest["tabular_score"]

    latest["technical_score"] = 50.0
    if "aw_rule_score" in latest.columns:
        latest["technical_score"] = pd.to_numeric(latest["aw_rule_score"], errors="coerce").clip(0, 100).fillna(50)

    latest["risk_score"] = _risk_scores(latest)

    latest["final_score"] = (
        cfg.final_model_weight * latest["model_score"]
        + cfg.final_technical_weight * latest["technical_score"]
        + cfg.final_risk_weight * latest["risk_score"]
        + cfg.final_neutral_weight * 50.0
    ).clip(0, 100)

    latest["model_rank"] = (
        latest["model_score"].rank(ascending=False, method="first").astype(int)
    )
    latest["universe_size"] = n
    latest["model_action"] = assign_actions_from_rank(latest, "final_score", "model_rank", cfg)
    latest["model_source"] = "fusion_tabular_patchtst"
    if patch_w > 0 and aw_w > 0:
        latest["score_method"] = "fusion_tabular_patchtst_awakening"
    elif patch_w > 0:
        latest["score_method"] = "fusion_tabular_patchtst"
    else:
        latest["score_method"] = "fusion_tabular_only"

    def _portfolio_tag(sym: str) -> str:
        tags = []
        if sym in hold_set:
            tags.append("持仓")
        if sym in watch_set:
            tags.append("关注")
        if not tags:
            return "大池"
        return "+".join(tags)

    latest["portfolio_tag"] = latest["symbol"].map(_portfolio_tag)
    latest["in_portfolio"] = latest["portfolio_tag"] != "大池"

    if "asset_type" not in latest.columns:
        latest["asset_type"] = latest["symbol"].map(
            lambda s: "ETF" if is_probable_etf(s) else "股票"
        )

    cols = [
        "symbol", "asset_type", "date", "portfolio_tag", "in_portfolio",
        "model_score", "tabular_score", "patchtst_score",
        "technical_score", "risk_score", "final_score", "model_action",
        "model_rank", "universe_size", "model_source", "score_method",
        "model_pred_return", "direction_prob",
    ]
    if "awakening_score" in latest.columns:
        cols.insert(cols.index("technical_score"), "awakening_score")
    if "ml_score_raw" in latest.columns:
        cols.insert(cols.index("technical_score"), "ml_score_raw")

    out = latest[[c for c in cols if c in latest.columns]].rename(columns={"date": "score_date"})
    return out.sort_values("model_rank").reset_index(drop=True)


def filter_portfolio_view(
    scores: pd.DataFrame,
    holdings: Optional[Sequence[str]] = None,
    watchlist: Optional[Sequence[str]] = None,
    portfolio_path: Optional[Union[str, Path]] = None,
    include_pool: bool = False,
) -> pd.DataFrame:
    """只展示持仓 + 关注（默认）；include_pool=True 时返回全池。"""
    if include_pool:
        return scores
    portfolio = load_portfolio_symbols(portfolio_path, holdings, watchlist)
    wanted = set(portfolio["holdings"]) | set(portfolio["watchlist"])
    if not wanted:
        return scores[scores.get("in_portfolio", False)].copy()
    sym = scores["symbol"].astype(str).map(normalize_symbol)
    return scores[sym.isin(wanted)].copy()
