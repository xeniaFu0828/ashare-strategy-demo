"""
本地训练 → 融合评分 → 写入 artifacts → 推送到 Hugging Face Space 的统一入口。

Space（app.py）只读产物，不训练：
  - artifacts/scores/latest_scores.csv   （必选，含 model_action）
  - artifacts/production_manifest.json   （版本与融合说明）
  - artifacts/models/current_model.pkl     （tabular，供本地刷新分）
  - artifacts/models/patchtst_bundle.pt    （可选，供本地融合刷新）
"""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from quantlab.backtest_agent import BacktestAgent
from quantlab.config import (
    ARTIFACTS_DIR,
    FEATURE_CACHE_DIR,
    MODELS_DIR,
    ExperimentConfig,
)
from quantlab.deep_patchtst import PatchTSTConfig, PatchTSTResearchAgent
from quantlab.experiment_agent import ExperimentAgent
from quantlab.fusion_scoring import FusionConfig, build_fused_scores_table
from quantlab.model_agent import TrainedModel
from quantlab.registry import Registry
from quantlab.dormant_awakening_features import load_awakening_config
from quantlab.manifest_utils import bootstrap_manifest_from_artifacts

PATCHTST_BUNDLE_PATH = MODELS_DIR / "patchtst_bundle.pt"
PRODUCTION_MANIFEST_PATH = ARTIFACTS_DIR / "production_manifest.json"


def save_production_manifest(payload: Dict[str, Any]) -> Path:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        **payload,
    }
    PRODUCTION_MANIFEST_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return PRODUCTION_MANIFEST_PATH


def patchtst_bundle_exists() -> bool:
    return PATCHTST_BUNDLE_PATH.is_file()


def publish_production_bundle(
    config: ExperimentConfig,
    *,
    train_patchtst: bool = False,
    patchtst_cfg: Optional[PatchTSTConfig] = None,
    fusion_cfg: Optional[FusionConfig] = None,
    portfolio_path: Optional[Path] = None,
    skip_walk_forward: bool = False,
) -> Dict[str, Any]:
    """
    完整发布流程：数据集 → walk-forward → tabular 最终模型 →（可选）PatchTST → 融合分 → manifest。
    """
    fusion_cfg = fusion_cfg or FusionConfig()
    if portfolio_path is None:
        portfolio_path = Path(__file__).resolve().parent.parent / "experiments" / "my_portfolio.yaml"
    portfolio_path = Path(portfolio_path)

    agent = ExperimentAgent(config)
    registry = agent.registry
    dataset = agent.build_dataset()
    feature_cols = agent._feature_columns()
    label_col = config.label

    wf_report = pd.DataFrame()
    wf_summary: Dict[str, Any] = {}
    if not skip_walk_forward:
        wf_report, wf_summary = agent.backtest_agent.run_walk_forward(
            dataset=dataset,
            label_column=label_col,
            model_names=config.models,
            feature_columns=feature_cols,
        )
        registry.save_backtest(wf_report)

    final_model = agent.backtest_agent.fit_final_model(
        dataset=dataset,
        label_column=label_col,
        model_names=config.models,
        feature_columns=feature_cols,
    )
    if feature_cols != final_model.feature_columns:
        final_model = agent.backtest_agent.model_agent.fit(
            dataset.dropna(subset=[label_col]).sort_values("date"),
            label_col,
            final_model.name,
            feature_columns=feature_cols,
        )

    sector_models: Dict[str, TrainedModel] = {}
    if config.hierarchical_training:
        sector_models = agent._train_sector_models(dataset, final_model)
    registry.save_model(final_model, name="current_model")
    registry.save_feature_columns(final_model.feature_columns)
    if sector_models:
        registry.save_sector_models(sector_models)

    patch_agent: Optional[PatchTSTResearchAgent] = None
    patch_metrics: Dict[str, Any] = {}
    if train_patchtst or not patchtst_bundle_exists():
        patch_agent = PatchTSTResearchAgent(patchtst_cfg or PatchTSTConfig(epochs=20, patience=6))
        patch_metrics = patch_agent.fit(dataset, feature_cols, label_col)
        patch_agent.save_checkpoint(PATCHTST_BUNDLE_PATH, feature_cols, label_col)
    else:
        patch_agent = PatchTSTResearchAgent.load_checkpoint(PATCHTST_BUNDLE_PATH)

    scores = build_fused_scores_table(
        dataset,
        feature_cols,
        tabular_model=final_model,
        patch_agent=patch_agent,
        portfolio_path=portfolio_path,
        cfg=fusion_cfg,
    )
    scores_path = registry.save_latest_scores(scores)

    experiment_report = {
        "label": label_col,
        "universe_size": len(config.universe),
        "rows": int(len(dataset)),
        "selected_model": final_model.name,
        "export_mode": "fusion_tabular_patchtst",
        "walk_forward": wf_summary,
        "gate_passed": wf_summary.get("passed", False),
        "patchtst_trained": bool(train_patchtst or patch_metrics),
        "patchtst_metrics": {
            "valid": patch_metrics.get("valid_metrics") if patch_metrics else None,
            "test": patch_metrics.get("test_metrics") if patch_metrics else None,
        },
        "fusion_weights": asdict(fusion_cfg),
        "action_distribution": scores["model_action"].value_counts().to_dict()
        if "model_action" in scores.columns
        else {},
    }
    registry.save_experiment_report(experiment_report)

    aw_cfg = load_awakening_config()
    registry.save_decision_rules({
        "blend": aw_cfg.get("blend_with_default") or {},
        "model_blend": aw_cfg.get("blend_with_model") or {},
        "fusion": asdict(fusion_cfg),
        "space_contract": "artifacts/scores/latest_scores.csv",
    })

    manifest_path = save_production_manifest({
        "space_repo": "xeniafu/ashare-strategy-demo",
        "export_mode": "fusion",
        "score_file": "artifacts/scores/latest_scores.csv",
        "tabular_model": final_model.name,
        "patchtst_included": patch_agent is not None and patch_agent.model is not None,
        "fusion_weights": asdict(fusion_cfg),
        "universe_size": int(scores["universe_size"].iloc[0]) if len(scores) else 0,
        "score_date": str(scores["score_date"].iloc[0]) if len(scores) else "",
        "gate_passed": wf_summary.get("passed", False),
        "portfolio_config": str(portfolio_path),
    })

    return {
        "experiment_report": experiment_report,
        "walk_forward_report": wf_report,
        "latest_scores": scores,
        "scores_path": scores_path,
        "manifest_path": manifest_path,
        "sector_models": list(sector_models.keys()),
    }


def refresh_scores_from_cache(
    *,
    portfolio_path: Optional[Path] = None,
    fusion_cfg: Optional[FusionConfig] = None,
) -> Path:
    """用已保存的 tabular + PatchTST 权重刷新融合分（不重新 walk-forward）。"""
    cache_path = FEATURE_CACHE_DIR / "panel_features_labels.parquet"
    if not cache_path.is_file():
        raise FileNotFoundError(
            f"缺少特征缓存 {cache_path}，请先完整训练：python scripts/publish_to_space.py"
        )

    fusion_cfg = fusion_cfg or FusionConfig()
    if portfolio_path is None:
        portfolio_path = Path(__file__).resolve().parent.parent / "experiments" / "my_portfolio.yaml"

    dataset = pd.read_parquet(cache_path)
    registry = Registry()
    model = registry.load_model("current_model")
    feature_cols = json.loads(
        (MODELS_DIR / "feature_columns.json").read_text(encoding="utf-8")
    )

    patch_agent = None
    if patchtst_bundle_exists():
        patch_agent = PatchTSTResearchAgent.load_checkpoint(PATCHTST_BUNDLE_PATH)

    scores = build_fused_scores_table(
        dataset,
        feature_cols,
        tabular_model=model,
        patch_agent=patch_agent,
        portfolio_path=portfolio_path,
        cfg=fusion_cfg,
    )
    path = registry.save_latest_scores(scores)
    bootstrap_manifest_from_artifacts()
    return path
