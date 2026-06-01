"""
Space / app 在线推理：对任意标的用已训练 tabular + PatchTST 计算融合分（不依赖 latest_scores.csv 预计算行）。
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from quantlab.config import ARTIFACTS_DIR, MODELS_DIR, ExperimentConfig
from quantlab.experiment_agent import ExperimentAgent
from quantlab.fusion_scoring import FusionConfig, _risk_scores, rank_to_action
from quantlab.manifest_utils import MANIFEST_PATH
from quantlab.model_agent import TrainedModel
from quantlab.notebook_workflow import fusion_config_from_notebook_yaml, load_notebook_config
from quantlab.publish_bundle import PATCHTST_BUNDLE_PATH, patchtst_bundle_exists
from quantlab.registry import Registry
from quantlab.utils import china_today_yyyymmdd, model_pred_to_score, normalize_symbol, score_to_action

LAB_ROOT = Path(__file__).resolve().parent.parent
SCORES_PATH = ARTIFACTS_DIR / "scores" / "latest_scores.csv"
FEATURE_COLUMNS_PATH = MODELS_DIR / "feature_columns.json"
_ONLINE_SCORE_CACHE: Dict[str, Dict[str, Any]] = {}


def online_scoring_enabled() -> bool:
    if os.getenv("QUANTLAB_ONLINE_SCORING", "1").strip().lower() in {"0", "false", "no"}:
        return False
    return (MODELS_DIR / "current_model.pkl").is_file()


@lru_cache(maxsize=1)
def _load_fusion_config() -> FusionConfig:
    if MANIFEST_PATH.is_file():
        try:
            manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
            weights = manifest.get("fusion_weights")
            if weights:
                fields = FusionConfig.__dataclass_fields__
                return FusionConfig(**{k: v for k, v in weights.items() if k in fields})
        except Exception:
            pass
    try:
        return fusion_config_from_notebook_yaml(load_notebook_config())
    except Exception:
        return FusionConfig()


@lru_cache(maxsize=1)
def _load_feature_columns() -> List[str]:
    if FEATURE_COLUMNS_PATH.is_file():
        return json.loads(FEATURE_COLUMNS_PATH.read_text(encoding="utf-8"))
    agent = ExperimentAgent()
    return agent._feature_columns()


@lru_cache(maxsize=1)
def _load_tabular_model() -> TrainedModel:
    return Registry().load_model("current_model")


@lru_cache(maxsize=1)
def _load_patch_agent():
    if not patchtst_bundle_exists():
        return None
    from quantlab.deep_patchtst import PatchTSTResearchAgent

    return PatchTSTResearchAgent.load_checkpoint(PATCHTST_BUNDLE_PATH)


def _rank_against_production_pool(model_score: float) -> tuple:
    """相对已发布大池的百分位排名（单票在线推理时用）。"""
    if not SCORES_PATH.is_file() or not np.isfinite(model_score):
        return "", ""
    try:
        pool = pd.read_csv(SCORES_PATH, usecols=["model_score"])
        pool_scores = pd.to_numeric(pool["model_score"], errors="coerce").dropna()
        if pool_scores.empty:
            return "", ""
        rank = int((pool_scores > model_score).sum() + 1)
        return rank, int(len(pool_scores))
    except Exception:
        return "", ""


def _build_symbol_dataset(symbol: str, end_date: Optional[str] = None) -> pd.DataFrame:
    cfg_dict = load_notebook_config()
    exp_cfg = ExperimentConfig(
        universe=[symbol],
        start_date=str(cfg_dict.get("start_date") or "20230531"),
        end_date=end_date or str(cfg_dict.get("end_date") or "") or china_today_yyyymmdd(),
        label=str(cfg_dict.get("label") or "target_rank_10"),
        models=list(cfg_dict.get("models") or ["ridge"]),
        use_sector_features=bool(cfg_dict.get("use_sector_features", True)),
        use_dynamics_features=bool(cfg_dict.get("use_dynamics_features", True)),
        use_dormant_awakening_features=bool(cfg_dict.get("use_dormant_awakening_features", True)),
        hierarchical_training=bool(cfg_dict.get("hierarchical_training", True)),
    )
    agent = ExperimentAgent(exp_cfg)
    dataset = agent.build_dataset(use_panel_cache=False, force_rebuild=True)
    sym = normalize_symbol(symbol)
    if dataset.empty:
        return dataset
    mask = dataset["symbol"].astype(str).map(normalize_symbol) == sym
    return dataset.loc[mask].copy()


def score_symbol_online(
    symbol: str,
    *,
    end_date: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    对单只股票/ETF 在线打分。返回与 latest_scores.csv 行兼容的 dict；失败返回 None。
    """
    if not online_scoring_enabled():
        return None

    try:
        sym = normalize_symbol(symbol)
    except ValueError:
        return None

    cache_key = f"{sym}:{end_date or ''}"
    if cache_key in _ONLINE_SCORE_CACHE:
        return _ONLINE_SCORE_CACHE[cache_key]

    try:
        dataset = _build_symbol_dataset(sym, end_date=end_date)
    except Exception as exc:
        print(f"[quantlab] 在线特征构建失败 {sym}: {exc}", flush=True)
        return None

    if dataset.empty or len(dataset) < 80:
        print(f"[quantlab] 数据不足，无法在线打分: {sym}", flush=True)
        return None

    feature_cols = _load_feature_columns()
    tabular = _load_tabular_model()
    patch_agent = _load_patch_agent()
    fusion_cfg = _load_fusion_config()

    latest = (
        dataset.sort_values("date")
        .groupby("symbol", as_index=False)
        .tail(1)
        .reset_index(drop=True)
    )
    latest = latest.copy()
    latest["symbol"] = sym

    raw_tab = float(tabular.predict(latest)[0])
    tab_score = float(model_pred_to_score(np.array([raw_tab]))[0])

    patch_score = np.nan
    pred_return = np.nan
    direction_prob = np.nan
    if patch_agent is not None and patch_agent.model is not None:
        try:
            patch_row = patch_agent.build_latest_scores(
                dataset,
                feature_cols,
                model_source="PatchTST",
            )
            patch_row = patch_row[patch_row["symbol"].astype(str).map(normalize_symbol) == sym]
            if not patch_row.empty:
                patch_score = float(patch_row["model_score"].iloc[0])
                pred_return = float(patch_row["model_pred_return"].iloc[0])
                direction_prob = float(patch_row["direction_prob"].iloc[0])
        except Exception as exc:
            print(f"[quantlab] PatchTST 在线推理跳过 {sym}: {exc}", flush=True)

    patch_w = fusion_cfg.patchtst_weight if np.isfinite(patch_score) else 0.0
    aw_w = fusion_cfg.awakening_weight if "aw_rule_score" in latest.columns else 0.0
    tab_w = fusion_cfg.tabular_weight
    total = tab_w + patch_w + aw_w
    if total <= 0:
        tab_w, patch_w, aw_w = 1.0, 0.0, 0.0
        total = 1.0
    tab_w /= total
    patch_w /= total
    aw_w /= total

    aw_score = np.nan
    fused = tab_w * tab_score
    if patch_w > 0:
        fused += patch_w * float(patch_score)
    if aw_w > 0:
        aw_raw = float(pd.to_numeric(latest["aw_rule_score"], errors="coerce").iloc[0])
        aw_score = float(model_pred_to_score(np.array([aw_raw]))[0]) if np.isfinite(aw_raw) else 50.0
        fused += aw_w * aw_score

    model_score = float(np.clip(fused, 0, 100))
    risk_score = float(_risk_scores(latest).iloc[0])
    technical_score = 50.0
    if "aw_rule_score" in latest.columns:
        technical_score = float(
            pd.to_numeric(latest["aw_rule_score"], errors="coerce").clip(0, 100).fillna(50).iloc[0]
        )

    final_score = float(
        np.clip(
            fusion_cfg.final_model_weight * model_score
            + fusion_cfg.final_technical_weight * technical_score
            + fusion_cfg.final_risk_weight * risk_score
            + fusion_cfg.final_neutral_weight * 50.0,
            0,
            100,
        )
    )

    rank, universe = _rank_against_production_pool(model_score)
    if rank and universe:
        model_action = rank_to_action(int(rank), int(universe), fusion_cfg)
    else:
        model_action = score_to_action(final_score)

    score_date = pd.Timestamp(latest["date"].iloc[0]).strftime("%Y-%m-%d")
    row: Dict[str, Any] = {
        "symbol": sym,
        "asset_type": latest.get("asset_type", pd.Series(["股票"])).iloc[0],
        "score_date": score_date,
        "portfolio_tag": "在线",
        "in_portfolio": False,
        "model_score": model_score,
        "tabular_score": tab_score,
        "patchtst_score": patch_score,
        "technical_score": technical_score,
        "risk_score": risk_score,
        "final_score": final_score,
        "model_action": model_action,
        "model_rank": rank,
        "universe_size": universe,
        "model_source": "fusion_tabular_patchtst",
        "score_method": "online_inference",
        "model_pred_return": pred_return,
        "direction_prob": direction_prob,
    }
    if np.isfinite(aw_score):
        row["awakening_score"] = aw_score
    _ONLINE_SCORE_CACHE[cache_key] = row
    return row


def _read_scores_csv() -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    if not SCORES_PATH.is_file():
        return out
    try:
        df = pd.read_csv(SCORES_PATH)
        if df.empty or "symbol" not in df.columns:
            return out
        for _, row in df.iterrows():
            try:
                out[normalize_symbol(row["symbol"])] = row.to_dict()
            except Exception:
                continue
    except Exception:
        pass
    return out


def get_quantlab_score_row(
    symbol: str,
    *,
    cached_scores: Optional[Dict[str, Dict[str, Any]]] = None,
    end_date: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """先查 CSV 缓存，缺失则在线推理。"""
    try:
        sym = normalize_symbol(symbol)
    except ValueError:
        return None

    cache = cached_scores if cached_scores is not None else _read_scores_csv()
    hit = cache.get(sym)
    if hit and pd.notna(pd.to_numeric(hit.get("model_score"), errors="coerce")):
        return hit

    return score_symbol_online(sym, end_date=end_date)
