"""
Hugging Face Space 推理包：本地训练完成后，用同一清单上传「模型 + 参数配置 + 元数据」。

Space（app.py）不训练，只读取本包内的文件，对任意标的调用 quantlab.online_scoring 现场预测。
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

from quantlab.config import ARTIFACTS_DIR, MODELS_DIR

LAB_ROOT = Path(__file__).resolve().parent.parent

# 经 git push 的小文件（勿含 .pkl / .pt）
GIT_PUSH_PATHS: List[str] = [
    "artifacts/scores/latest_scores.csv",
    "artifacts/production_manifest.json",
    "artifacts/reports/latest_model_report.json",
    "artifacts/backtests/walk_forward_result.csv",
    "artifacts/models/feature_columns.json",
    "artifacts/models/decision_rules.json",
    "experiments/notebook_workflow.yaml",
    "experiments/my_portfolio.yaml",
    "experiments/sector_map.yaml",
    "experiments/mom_dormant_awakening.yaml",
]

# 须走 Hugging Face Hub API 上传（git push 会被拒）
HUB_UPLOAD_PATHS: List[str] = [
    "artifacts/models/current_model.pkl",
    "artifacts/models/patchtst_bundle.pt",
]

# Hub API 与 git 共用的小文件清单
HUB_METADATA_PATHS: List[str] = [
    p for p in GIT_PUSH_PATHS if p not in HUB_UPLOAD_PATHS
]


def inference_bundle_spec() -> Dict[str, str]:
    """Space 在线推理依赖的文件路径（写入 production_manifest.json）。"""
    return {
        "tabular_model": "artifacts/models/current_model.pkl",
        "patchtst_bundle": "artifacts/models/patchtst_bundle.pt",
        "feature_columns": "artifacts/models/feature_columns.json",
        "workflow_config": "experiments/notebook_workflow.yaml",
        "sector_map": "experiments/sector_map.yaml",
        "awakening_rules": "experiments/mom_dormant_awakening.yaml",
        "scores_cache": "artifacts/scores/latest_scores.csv",
        "manifest": "artifacts/production_manifest.json",
    }


def validate_inference_bundle(*, require_patchtst: bool = False) -> Tuple[List[str], List[str]]:
    """
    检查推理包是否齐全。返回 (missing_required, present)。
    require_patchtst=False 时缺少 patchtst_bundle.pt 仅警告，不视为缺失。
    """
    spec = inference_bundle_spec()
    required = [
        spec["tabular_model"],
        spec["feature_columns"],
        spec["workflow_config"],
        spec["manifest"],
    ]
    if require_patchtst:
        required.append(spec["patchtst_bundle"])

    missing: List[str] = []
    present: List[str] = []
    for rel in set(required + list(spec.values())):
        path = LAB_ROOT / rel
        if not path.is_file():
            if rel in required:
                missing.append(rel)
            continue
        present.append(rel)
    return missing, present


def enrich_production_manifest(
    manifest: Dict[str, Any],
    *,
    fusion_cfg: Any = None,
    workflow_cfg: Dict[str, Any] | None = None,
    patchtst_included: bool | None = None,
) -> Dict[str, Any]:
    """把训练参数快照写入 manifest，供 Space 与 online_scoring 读取。"""
    from quantlab.notebook_workflow import load_notebook_config

    workflow_cfg = workflow_cfg or load_notebook_config()
    manifest = dict(manifest)
    manifest["inference_mode"] = "online_scoring"
    manifest["inference_bundle"] = inference_bundle_spec()
    manifest["workflow_snapshot"] = {
        k: workflow_cfg.get(k)
        for k in (
            "label",
            "start_date",
            "end_date",
            "models",
            "use_sector_features",
            "use_dynamics_features",
            "use_dormant_awakening_features",
            "hierarchical_training",
            "run_patchtst",
            "fusion",
            "pool",
            "max_symbols",
        )
        if k in workflow_cfg
    }
    if fusion_cfg is not None:
        manifest["fusion_weights"] = asdict(fusion_cfg)
    spec = inference_bundle_spec()
    if patchtst_included is not None:
        manifest["patchtst_included"] = patchtst_included
    else:
        manifest["patchtst_included"] = (LAB_ROOT / spec["patchtst_bundle"]).is_file()
    manifest["tabular_model_path"] = spec["tabular_model"]
    manifest["online_scoring_enabled"] = (LAB_ROOT / spec["tabular_model"]).is_file()
    return manifest
