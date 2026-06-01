from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import pandas as pd

from quantlab.config import (
    ARTIFACTS_DIR,
    BACKTESTS_DIR,
    FEATURE_COLUMNS,
    MODELS_DIR,
    REPORTS_DIR,
    SCORES_DIR,
)
from quantlab.model_agent import TrainedModel
from quantlab.utils import score_to_action


class Registry:
    def __init__(self, root: Path | None = None):
        self.root = root or ARTIFACTS_DIR
        for path in (MODELS_DIR, REPORTS_DIR, SCORES_DIR, BACKTESTS_DIR):
            path.mkdir(parents=True, exist_ok=True)

    def save_model(self, model: TrainedModel, name: str = "current_model") -> Path:
        path = MODELS_DIR / f"{name}.pkl"
        joblib.dump(model, path)
        return path

    def load_model(self, name: str = "current_model") -> TrainedModel:
        return joblib.load(MODELS_DIR / f"{name}.pkl")

    def save_feature_columns(self, columns: List[str] | None = None) -> Path:
        cols = columns or FEATURE_COLUMNS
        path = MODELS_DIR / "feature_columns.json"
        path.write_text(json.dumps(cols, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    def save_experiment_report(self, report: Dict[str, Any], name: str = "latest_model_report") -> Path:
        path = REPORTS_DIR / f"{name}.json"
        payload = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            **report,
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    def save_backtest(self, df: pd.DataFrame, name: str = "walk_forward_result") -> Path:
        path = BACKTESTS_DIR / f"{name}.csv"
        df.to_csv(path, index=False, encoding="utf-8-sig")
        return path

    def save_latest_scores(self, df: pd.DataFrame) -> Path:
        path = SCORES_DIR / "latest_scores.csv"
        df.to_csv(path, index=False, encoding="utf-8-sig")
        return path

    def save_decision_rules(self, rules: Dict[str, Any]) -> Path:
        path = MODELS_DIR / "decision_rules.json"
        path.write_text(json.dumps(rules, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    def save_sector_models(self, sector_models: Dict[str, TrainedModel]) -> Path:
        manifest: Dict[str, str] = {}
        for sector_name, sector_model in sector_models.items():
            import re

            slug = re.sub(r"[^\w\u4e00-\u9fff]+", "_", str(sector_name).strip())[:40] or "unknown"
            model_name = f"sector_{slug}"
            self.save_model(sector_model, name=model_name)
            manifest[str(sector_name)] = model_name
        path = MODELS_DIR / "sector_models_manifest.json"
        path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    def load_sector_models_manifest(self) -> Dict[str, str]:
        path = MODELS_DIR / "sector_models_manifest.json"
        if not path.exists():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def build_scores_table(
        panel: pd.DataFrame,
        model: TrainedModel,
        technical_scores: Dict[str, float] | None = None,
        sector_models: Optional[Dict[str, TrainedModel]] = None,
        awakening_blend: Optional[Dict[str, float]] = None,
    ) -> pd.DataFrame:
        latest = (
            panel.sort_values("date")
            .groupby("symbol", as_index=False)
            .tail(1)
            .reset_index(drop=True)
        )
        latest = latest.copy()

        if sector_models and "sector" in latest.columns:
            preds = []
            for _, row in latest.iterrows():
                sector = str(row.get("sector", ""))
                sector_model = sector_models.get(sector)
                frame = pd.DataFrame([row])
                if sector_model is not None:
                    preds.append(float(sector_model.predict_score(frame)[0]))
                else:
                    preds.append(float(model.predict_score(frame)[0]))
            latest["model_score"] = preds
        else:
            latest["model_score"] = model.predict_score(latest)

        if "aw_rule_score" in latest.columns:
            latest["awakening_score"] = pd.to_numeric(latest["aw_rule_score"], errors="coerce")
            if awakening_blend:
                aw_w = float(awakening_blend.get("awakening_weight", 0.35))
                m_w = float(awakening_blend.get("model_weight", 0.65))
                ml_score = pd.to_numeric(latest["model_score"], errors="coerce")
                latest["ml_score_raw"] = ml_score
                latest["model_score"] = (aw_w * latest["awakening_score"] + m_w * ml_score).clip(0, 100)

        latest["model_rank"] = (
            pd.to_numeric(latest["model_score"], errors="coerce")
            .rank(ascending=False, method="first")
            .astype(int)
        )
        latest["universe_size"] = int(len(latest))
        latest["model_source"] = model.name
        latest["score_method"] = "quantlab_model_score"

        if technical_scores:
            latest["technical_score"] = latest["symbol"].map(technical_scores)
        else:
            latest["technical_score"] = 50.0

        latest["risk_score"] = 70.0
        if "volatility_20" in latest.columns:
            latest["risk_score"] = 70 - latest["volatility_20"].fillna(0) * 800
            latest["risk_score"] = latest["risk_score"].clip(25, 90)

        latest["final_score"] = (
            0.40 * latest["model_score"]
            + 0.25 * latest["technical_score"]
            + 0.15 * latest["risk_score"]
            + 0.20 * 50.0
        ).clip(0, 100)

        latest["model_action"] = latest["final_score"].apply(score_to_action)

        cols = [
            "symbol", "asset_type", "date",
            "model_score", "technical_score", "risk_score", "final_score", "model_action",
            "model_rank", "universe_size", "model_source", "score_method",
        ]
        if "awakening_score" in latest.columns:
            cols.insert(4, "awakening_score")
        if "ml_score_raw" in latest.columns:
            cols.insert(5, "ml_score_raw")
        return latest[[c for c in cols if c in latest.columns]].rename(columns={"date": "score_date"})
