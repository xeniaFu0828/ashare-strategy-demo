#!/usr/bin/env python3
"""用已训练模型刷新 latest_scores.csv（不重新 walk-forward）。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quantlab.config import DEFAULT_UNIVERSE, ExperimentConfig
from quantlab.data_agent import DataAgent
from quantlab.feature_agent import FeatureAgent
from quantlab.label_agent import LabelAgent
from quantlab.registry import Registry
from quantlab.utils import china_today_yyyymmdd, normalize_date


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="20180101")
    parser.add_argument("--end", default="")
    parser.add_argument("--symbols", default=",".join(DEFAULT_UNIVERSE))
    args = parser.parse_args()

    universe = [s.strip() for s in args.symbols.split(",") if s.strip()]
    end_date = args.end or china_today_yyyymmdd()

    data_agent = DataAgent()
    panel = data_agent.build_panel(universe, normalize_date(args.start), end_date, "前复权")
    dataset = LabelAgent().add_labels(FeatureAgent().add_features(panel))

    registry = Registry()
    model = registry.load_model("current_model")
    scores = registry.build_scores_table(dataset, model)
    registry.save_latest_scores(scores)
    print(f"已更新 {len(scores)} 条评分 → artifacts/scores/latest_scores.csv")


if __name__ == "__main__":
    main()
