from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from quantlab.backtest_agent import BacktestAgent
from quantlab.config import (
    DEFAULT_LABEL,
    DEFAULT_LABEL_SECTOR,
    ExperimentConfig,
    FEATURE_CACHE_DIR,
    LABEL_CACHE_DIR,
    MIN_SYMBOLS_PER_SECTOR,
    SECTOR_FEATURE_COLUMNS,
)
from quantlab.dynamics_features import DYNAMICS_FEATURE_COLUMNS
from quantlab.data_agent import DataAgent
from quantlab.feature_agent import FeatureAgent
from quantlab.label_agent import LabelAgent
from quantlab.model_agent import ModelAgent
from quantlab.registry import Registry
from quantlab.dormant_awakening_features import (
    DormantAwakeningFeatureAgent,
    load_awakening_config,
)
from quantlab.sector_profile import SectorProfileAgent, load_sector_map
from quantlab.utils import china_today_yyyymmdd, normalize_date


def _slug_sector(name: str) -> str:
    slug = re.sub(r"[^\w\u4e00-\u9fff]+", "_", str(name).strip())
    return slug[:40] or "unknown"


class ExperimentAgent:
    """构建 dataset；完整发布请走 notebook §1–§8 或 publish_bundle。"""
    def __init__(self, config: Optional[ExperimentConfig] = None):
        self.config = config or ExperimentConfig()
        self.data_agent = DataAgent(self.config.data)
        self.feature_agent = FeatureAgent()
        self.label_agent = LabelAgent()
        self.backtest_agent = BacktestAgent()
        self.registry = Registry()
        self.sector_agent = SectorProfileAgent(static_map=load_sector_map())
        aw_path = self.config.awakening_config_path or None
        self.awakening_agent = DormantAwakeningFeatureAgent(
            load_awakening_config(Path(aw_path)) if aw_path else None
        )

        FEATURE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        LABEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    def _feature_columns(self) -> List[str]:
        from quantlab.config import FEATURE_COLUMNS
        from quantlab.dormant_awakening_features import DORMANT_FEATURE_COLUMNS

        cols = list(FEATURE_COLUMNS)
        if self.config.use_sector_features:
            cols.extend(SECTOR_FEATURE_COLUMNS)
        if self.config.use_dynamics_features:
            cols.extend(DYNAMICS_FEATURE_COLUMNS)
        if self.config.use_dormant_awakening_features:
            cols.extend(DORMANT_FEATURE_COLUMNS)
        return cols

    def build_dataset(
        self,
        *,
        use_panel_cache: bool = True,
        force_rebuild: bool = False,
    ) -> pd.DataFrame:
        end_date = self.config.end_date or china_today_yyyymmdd()
        start_date = normalize_date(self.config.start_date)
        cache_path = FEATURE_CACHE_DIR / "panel_features_labels.parquet"

        if use_panel_cache and not force_rebuild and cache_path.is_file():
            dataset = pd.read_parquet(cache_path)
            wanted = {str(s).zfill(6) for s in self.config.universe}
            sym = dataset["symbol"].astype(str).str.zfill(6)
            subset = dataset[sym.isin(wanted)].copy()
            if len(subset) >= 500:
                print(
                    f"从特征缓存加载 dataset（跳过 §2 下载）：{cache_path}\n"
                    f"  行数 {len(subset)}，标的 {subset['symbol'].nunique()} 只"
                    f"（池内 {len(wanted)} 只）",
                    flush=True,
                )
                return subset

        panel = self.data_agent.build_panel(
            universe=self.config.universe,
            start_date=start_date,
            end_date=end_date,
            adjust_label=self.config.data.adjust_label,
        )
        panel = self.sector_agent.attach_sector_column(panel)
        featured = self.feature_agent.add_features(
            panel,
            with_sector=self.config.use_sector_features,
            with_dynamics=self.config.use_dynamics_features,
        )
        if self.config.use_dormant_awakening_features:
            featured = self.awakening_agent.add_panel_features(featured)
        dataset = self.label_agent.add_labels(featured)

        cache_path = FEATURE_CACHE_DIR / "panel_features_labels.parquet"
        dataset.to_parquet(cache_path, index=False)
        return dataset

    def _train_sector_models(
        self,
        dataset: pd.DataFrame,
        global_model,
    ) -> Dict[str, object]:
        """按行业/赛道分层训练子模型（样本足够的 sector 才训）。"""
        sector_models: Dict[str, object] = {}
        feature_cols = self._feature_columns()
        label_col = self.config.sector_label

        if "sector" not in dataset.columns:
            return sector_models

        for sector_name, group in dataset.groupby("sector"):
            symbols = group["symbol"].nunique()
            if symbols < MIN_SYMBOLS_PER_SECTOR:
                continue

            train_df = group.dropna(subset=[label_col]).sort_values("date")
            if len(train_df) < 400:
                continue

            try:
                model = self.backtest_agent.model_agent.fit(
                    train_df,
                    label_col,
                    global_model.name,
                    feature_columns=feature_cols,
                )
                sector_models[str(sector_name)] = model
            except Exception:
                continue

        return sector_models

    def run(self) -> Dict:
        dataset = self.build_dataset()
        label_column = self.config.label
        feature_cols = self._feature_columns()

        wf_report, wf_summary = self.backtest_agent.run_walk_forward(
            dataset=dataset,
            label_column=label_column,
            model_names=self.config.models,
            feature_columns=feature_cols,
        )

        final_model = self.backtest_agent.fit_final_model(
            dataset=dataset,
            label_column=label_column,
            model_names=self.config.models,
            feature_columns=feature_cols,
        )
        # 确保最终模型使用含行业特征列
        if feature_cols != final_model.feature_columns:
            final_model = self.backtest_agent.model_agent.fit(
                dataset.dropna(subset=[label_column]).sort_values("date"),
                label_column,
                final_model.name,
                feature_columns=feature_cols,
            )

        sector_models: Dict[str, object] = {}
        if self.config.hierarchical_training:
            sector_models = self._train_sector_models(dataset, final_model)

        self.registry.save_model(final_model, name="current_model")
        self.registry.save_feature_columns(final_model.feature_columns)
        self.registry.save_backtest(wf_report)
        if sector_models:
            self.registry.save_sector_models(sector_models)

        aw_cfg = load_awakening_config()
        awakening_blend = (aw_cfg.get("blend_with_model") or {}) if self.config.use_dormant_awakening_features else None

        scores = self.registry.build_scores_table(
            dataset,
            final_model,
            sector_models=sector_models if sector_models else None,
            awakening_blend=awakening_blend,
        )
        self.registry.save_latest_scores(scores)

        sector_counts = (
            dataset.groupby("sector")["symbol"].nunique().to_dict()
            if "sector" in dataset.columns
            else {}
        )

        experiment_report = {
            "label": label_column,
            "sector_label": self.config.sector_label,
            "use_sector_features": self.config.use_sector_features,
            "use_dynamics_features": self.config.use_dynamics_features,
            "use_dormant_awakening_features": self.config.use_dormant_awakening_features,
            "awakening_strategy": "dormant_awakening_v0.1",
            "hierarchical_training": self.config.hierarchical_training,
            "sector_model_count": len(sector_models),
            "sector_symbol_counts": sector_counts,
            "universe_size": len(self.config.universe),
            "rows": int(len(dataset)),
            "selected_model": final_model.name,
            "walk_forward": wf_summary,
            "gate_passed": wf_summary.get("passed", False),
        }
        self.registry.save_experiment_report(experiment_report)
        self.registry.save_decision_rules({
            "blend": {
                "model": 0.40,
                "technical": 0.25,
                "risk": 0.15,
                "news": 0.10,
                "holding": 0.10,
            },
            "actions": {
                "80-100": "强势持有 / 小仓分批买入",
                "65-80": "继续持有 / 谨慎关注",
                "50-65": "观察，不急操作",
                "35-50": "减仓观察",
                "0-35": "风险卖出 / 回避",
            },
        })

        return {
            "experiment_report": experiment_report,
            "walk_forward_report": wf_report,
            "latest_scores": scores,
            "sector_models": list(sector_models.keys()),
        }
