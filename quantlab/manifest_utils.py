"""production_manifest.json 生成与 Space 展示文案。"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from quantlab.config import ARTIFACTS_DIR, REPORTS_DIR, SCORES_DIR

MANIFEST_PATH = ARTIFACTS_DIR / "production_manifest.json"
SCORES_PATH = SCORES_DIR / "latest_scores.csv"
REPORT_PATH = REPORTS_DIR / "latest_model_report.json"


def bootstrap_manifest_from_artifacts(
    *,
    space_repo: str = "xeniafu/ashare-strategy-demo",
) -> Path:
    """从已有 latest_scores.csv / report 生成 manifest（无需重新训练）。"""
    payload: Dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "space_repo": space_repo,
        "export_mode": "bootstrap_from_artifacts",
        "score_file": "artifacts/scores/latest_scores.csv",
    }

    if SCORES_PATH.is_file():
        df = pd.read_csv(SCORES_PATH)
        payload["universe_size"] = int(len(df))
        if "score_date" in df.columns and len(df):
            payload["score_date"] = str(df["score_date"].iloc[0])
        if "model_source" in df.columns and len(df):
            payload["model_source"] = str(df["model_source"].iloc[0])
        if "score_method" in df.columns and len(df):
            payload["score_method"] = str(df["score_method"].iloc[0])
        payload["patchtst_included"] = bool(
            "patchtst_score" in df.columns and df["patchtst_score"].notna().any()
        )
        if "model_action" in df.columns:
            payload["action_distribution"] = (
                df["model_action"].value_counts().to_dict()
            )

    if REPORT_PATH.is_file():
        try:
            report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
            payload["tabular_model"] = report.get("selected_model")
            payload["gate_passed"] = report.get("gate_passed", report.get("walk_forward", {}).get("passed"))
            wf = report.get("walk_forward") or {}
            payload["walk_forward_mean_rank_ic"] = wf.get("mean_rank_ic")
            patch_m = report.get("patchtst_metrics") or {}
            if patch_m:
                payload["patchtst_valid_rank_ic"] = (patch_m.get("valid") or {}).get("daily_rank_ic")
                payload["patchtst_test_rank_ic"] = (patch_m.get("test") or {}).get("daily_rank_ic")
            fusion = report.get("fusion_weights")
            if fusion:
                payload["fusion_weights"] = fusion
        except Exception:
            pass

    try:
        from quantlab.space_bundle import enrich_production_manifest

        payload = enrich_production_manifest(
            payload,
            patchtst_included=payload.get("patchtst_included"),
        )
    except Exception:
        pass

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return MANIFEST_PATH


def format_quantlab_status_markdown(manifest: Optional[Dict[str, Any]] = None) -> str:
    """Space 页脚：评分版本摘要。"""
    if manifest is None:
        if not MANIFEST_PATH.is_file():
            bootstrap_manifest_from_artifacts()
        if MANIFEST_PATH.is_file():
            try:
                manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
            except Exception:
                manifest = {}
        else:
            manifest = {}

    if not manifest:
        return (
            "**QuantLab 模型分**：未找到 `artifacts/production_manifest.json`。"
            " 请先运行 notebook §7，或 `python scripts/publish_to_space.py` 后推送到 Space。"
        )

    def _fmt(v: object) -> str:
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return "—"
        return str(v)

    fusion = manifest.get("fusion_weights") or {}

    rows = [
        "| 项 | 值 |",
        "|---|---|",
        f"| 评分日期 | {_fmt(manifest.get('score_date'))} |",
        f"| 生成时间 (UTC) | {_fmt(manifest.get('generated_at', '')[:19])} |",
        f"| 导出模式 | {_fmt(manifest.get('export_mode'))} |",
        f"| 模型来源 | {_fmt(manifest.get('model_source'))} |",
        f"| 股票池数量 | {_fmt(manifest.get('universe_size'))} |",
        f"| Tabular 模型 | {_fmt(manifest.get('tabular_model'))} |",
        f"| 含 PatchTST | {'是' if manifest.get('patchtst_included') else '否'} |",
        f"| 在线推理（任意标的） | {'是' if manifest.get('online_scoring_enabled') else '否'} |",
        f"| walk-forward 通过 | {'是' if manifest.get('gate_passed') else '否'} |",
    ]
    if isinstance(fusion, dict) and fusion:
        rows.append(
            f"| 融合权重 | tabular {fusion.get('tabular_weight', '—')} / "
            f"patchtst {fusion.get('patchtst_weight', '—')} / "
            f"awakening {fusion.get('awakening_weight', '—')} |"
        )

    ic = manifest.get("walk_forward_mean_rank_ic")
    if ic is not None:
        rows.append(f"| Tabular mean RankIC | {_fmt(ic)} |")

    return "**QuantLab 模型评分版本**\n\n" + "\n".join(rows)
