from __future__ import annotations

from typing import Dict, Optional

import pandas as pd

from quantlab.backtest_agent import BacktestAgent
from quantlab.config import ExperimentConfig, FEATURE_CACHE_DIR, LABEL_CACHE_DIR
from quantlab.data_agent import DataAgent
from quantlab.feature_agent import FeatureAgent
from quantlab.label_agent import LabelAgent
from quantlab.registry import Registry
from quantlab.utils import china_today_yyyymmdd, normalize_date


class ExperimentAgent:
    def __init__(self, config: Optional[ExperimentConfig] = None):
        self.config = config or ExperimentConfig()
        self.data_agent = DataAgent(self.config.data)
        self.feature_agent = FeatureAgent()
        self.label_agent = LabelAgent()
        self.backtest_agent = BacktestAgent()
        self.registry = Registry()

        FEATURE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        LABEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    def build_dataset(self) -> pd.DataFrame:
        end_date = self.config.end_date or china_today_yyyymmdd()
        start_date = normalize_date(self.config.start_date)

        panel = self.data_agent.build_panel(
            universe=self.config.universe,
            start_date=start_date,
            end_date=end_date,
            adjust_label=self.config.data.adjust_label,
        )
        featured = self.feature_agent.add_features(panel)
        dataset = self.label_agent.add_labels(featured)

        cache_path = FEATURE_CACHE_DIR / "panel_features_labels.parquet"
        dataset.to_parquet(cache_path, index=False)
        return dataset

    def run(self) -> Dict:
        dataset = self.build_dataset()
        label_column = self.config.label

        wf_report, wf_summary = self.backtest_agent.run_walk_forward(
            dataset=dataset,
            label_column=label_column,
            model_names=self.config.models,
        )

        final_model = self.backtest_agent.fit_final_model(
            dataset=dataset,
            label_column=label_column,
            model_names=self.config.models,
        )

        self.registry.save_model(final_model)
        self.registry.save_feature_columns(final_model.feature_columns)
        self.registry.save_backtest(wf_report)

        scores = self.registry.build_scores_table(dataset, final_model)
        self.registry.save_latest_scores(scores)

        experiment_report = {
            "label": label_column,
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
        }
