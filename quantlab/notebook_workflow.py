"""
Notebook 是唯一完整工作流入口：配置写入 YAML，发布/CLI 均读取同一文件。

典型顺序（均在 01_quantlab_research_cockpit.ipynb）：
  §1 配置 → §2 数据 → §4 walk-forward → §6 PatchTST → §6b 对比 → §7 融合导出 → §8 推送 Space
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import yaml

from quantlab.config import ARTIFACTS_DIR, MODELS_DIR, REPORTS_DIR, ExperimentConfig
from quantlab.deep_patchtst import PatchTSTResearchAgent
from quantlab.fusion_scoring import FusionConfig
from quantlab.manifest_utils import bootstrap_manifest_from_artifacts
from quantlab.model_agent import TrainedModel
from quantlab.registry import Registry

LAB_ROOT = Path(__file__).resolve().parent.parent
WORKFLOW_CONFIG_PATH = LAB_ROOT / "experiments" / "notebook_workflow.yaml"


def persist_notebook_config(payload: Dict[str, Any]) -> Path:
    """Notebook §1 调参后调用，供 publish_to_space.py / CI 读取。"""
    WORKFLOW_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "source": "notebooks/01_quantlab_research_cockpit.ipynb",
        **payload,
    }
    WORKFLOW_CONFIG_PATH.write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return WORKFLOW_CONFIG_PATH


def load_notebook_config() -> Dict[str, Any]:
    if not WORKFLOW_CONFIG_PATH.is_file():
        raise FileNotFoundError(
            f"缺少 {WORKFLOW_CONFIG_PATH}。请先在 notebook §1 运行 persist_notebook_config，"
            "或完整跑完配置单元格。"
        )
    return yaml.safe_load(WORKFLOW_CONFIG_PATH.read_text(encoding="utf-8")) or {}


def experiment_config_from_notebook_yaml(cfg: Optional[Dict[str, Any]] = None) -> ExperimentConfig:
    cfg = cfg or load_notebook_config()
    from quantlab.universe import resolve_universe

    universe = resolve_universe(
        pool=cfg.get("pool") or None,
        symbols=cfg.get("symbols") or None,
        watchlist_file=cfg.get("watchlist_file") or None,
        max_symbols=int(cfg.get("max_symbols", 200)),
    )
    return ExperimentConfig(
        universe=universe,
        start_date=str(cfg.get("start_date", "20230531")),
        end_date=str(cfg.get("end_date", "")),
        label=str(cfg.get("label", "target_rank_10")),
        models=list(cfg.get("models") or ["ridge", "random_forest", "hist_gradient_boosting"]),
        use_sector_features=bool(cfg.get("use_sector_features", True)),
        use_dynamics_features=bool(cfg.get("use_dynamics_features", True)),
        use_dormant_awakening_features=bool(cfg.get("use_dormant_awakening_features", True)),
        hierarchical_training=bool(cfg.get("hierarchical_training", True)),
    )


def fusion_config_from_notebook_yaml(cfg: Optional[Dict[str, Any]] = None) -> FusionConfig:
    cfg = cfg or load_notebook_config()
    fusion = cfg.get("fusion") or {}
    return FusionConfig(**{k: v for k, v in fusion.items() if k in FusionConfig.__dataclass_fields__})


def finalize_publish_from_notebook(
    *,
    dataset: pd.DataFrame,
    label: str,
    feature_cols: List[str],
    final_model: TrainedModel,
    wf_report: pd.DataFrame,
    wf_summary: Dict[str, Any],
    scores: pd.DataFrame,
    patch_agent: Optional[PatchTSTResearchAgent] = None,
    patch_result: Optional[Dict[str, Any]] = None,
    fusion_cfg: Optional[FusionConfig] = None,
    portfolio_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Notebook §7 生成 scores 后调用：保存模型、回测、报告、manifest（不重复训练）。
    """
    registry = Registry()
    registry.save_model(final_model, name="current_model")
    registry.save_feature_columns(final_model.feature_columns)
    if not wf_report.empty:
        registry.save_backtest(wf_report)

    if patch_agent is not None and patch_agent.model is not None:
        from quantlab.publish_bundle import PATCHTST_BUNDLE_PATH

        patch_agent.save_checkpoint(PATCHTST_BUNDLE_PATH, feature_cols, label)

    scores_path = registry.save_latest_scores(scores)
    fusion_cfg = fusion_cfg or FusionConfig()

    experiment_report = {
        "label": label,
        "universe_size": int(scores["universe_size"].iloc[0]) if len(scores) else 0,
        "rows": int(len(dataset)),
        "selected_model": final_model.name,
        "export_mode": "notebook_workflow",
        "walk_forward": wf_summary,
        "gate_passed": wf_summary.get("passed", False),
        "patchtst_metrics": {
            "valid": (patch_result or {}).get("valid_metrics"),
            "test": (patch_result or {}).get("test_metrics"),
        } if patch_result else {},
        "fusion_weights": asdict(fusion_cfg),
        "action_distribution": scores["model_action"].value_counts().to_dict()
        if "model_action" in scores.columns
        else {},
    }
    registry.save_experiment_report(experiment_report)

    manifest_path = bootstrap_manifest_from_artifacts()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["export_mode"] = "notebook_workflow"
    from quantlab.space_bundle import enrich_production_manifest

    patch_ok = patch_agent is not None and patch_agent.model is not None
    manifest = enrich_production_manifest(
        manifest,
        fusion_cfg=fusion_cfg,
        workflow_cfg=load_notebook_config(),
        patchtst_included=patch_ok,
    )
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "scores_path": scores_path,
        "manifest_path": manifest_path,
        "experiment_report": experiment_report,
    }


def _git_addable_paths(paths: List[str]) -> List[str]:
    """排除 .gitignore 中的路径（如 *.pkl），避免 git add 整体失败。"""
    addable: List[str] = []
    for rel in paths:
        full = LAB_ROOT / rel
        if not full.is_file():
            print(f"  跳过（不存在）: {rel}")
            continue
        ignored = subprocess.run(
            ["git", "check-ignore", "-q", rel],
            cwd=LAB_ROOT,
        ).returncode == 0
        if ignored:
            print(f"  跳过（.gitignore，Space 不需要）: {rel}")
            continue
        addable.append(rel)
    return addable


from quantlab.space_bundle import GIT_PUSH_PATHS, validate_inference_bundle  # noqa: E402


def push_artifacts_to_space(*, git_push: bool = False, hub_upload: bool = False) -> None:
    """
    Notebook §8：发布推理包到 Hugging Face Space。

    - git_push：代码 + CSV/JSON/YAML 配置（不含 .pkl/.pt）
    - hub_upload：模型权重 + 与 git 相同的小文件（推荐 §8 两个都 True）
    """
    import sys

    missing, present = validate_inference_bundle()
    if missing:
        raise FileNotFoundError(
            "推理包不完整，请先完成 notebook §7：\n  "
            + "\n  ".join(missing)
        )
    print("推理包检查通过：", len(present), "个文件就绪")
    for rel in present:
        print(f"  ✓ {rel}")

    if git_push:
        print("git add …")
        to_add = _git_addable_paths(GIT_PUSH_PATHS)
        if not to_add:
            raise FileNotFoundError("没有可提交的文件，请先完成 §7 融合导出。")
        subprocess.run(["git", "add", *to_add], cwd=LAB_ROOT, check=True)
        commit = subprocess.run(
            ["git", "commit", "-m", f"Notebook workflow publish ({datetime.now():%Y%m%d})"],
            cwd=LAB_ROOT,
            capture_output=True,
            text=True,
        )
        if commit.returncode != 0 and "nothing to commit" not in (commit.stdout or "") + (commit.stderr or ""):
            print(commit.stdout or commit.stderr)
            commit.check_returncode()
        elif commit.returncode != 0:
            print("没有新的变更需要 commit（可能已提交过），继续尝试 push …")
        subprocess.run(["git", "push", "origin", "main"], cwd=LAB_ROOT, check=True)
        print("已 git push → origin（HF Space）约 2–5 分钟重建")

    if hub_upload:
        subprocess.run(
            [sys.executable, str(LAB_ROOT / "scripts" / "push_artifacts_to_hub.py")],
            cwd=LAB_ROOT,
            check=True,
        )
