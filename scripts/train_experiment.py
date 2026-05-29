#!/usr/bin/env python3
"""本地训练入口：下载数据 → 因子/标签 → walk-forward → 保存 artifact。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quantlab.config import DEFAULT_UNIVERSE, ExperimentConfig
from quantlab.experiment_agent import ExperimentAgent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Quant Lab v0.1 训练实验")
    parser.add_argument("--start", default="20180101", help="开始日期 YYYYMMDD")
    parser.add_argument("--end", default="", help="结束日期 YYYYMMDD，默认今天")
    parser.add_argument(
        "--symbols",
        default=",".join(DEFAULT_UNIVERSE),
        help="逗号分隔股票池",
    )
    parser.add_argument(
        "--models",
        default="ridge,random_forest,hist_gradient_boosting",
        help="逗号分隔模型列表",
    )
    parser.add_argument("--label", default="target_rank_10", help="训练标签列名")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    universe = [s.strip() for s in args.symbols.split(",") if s.strip()]
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    config = ExperimentConfig(
        universe=universe,
        start_date=args.start,
        end_date=args.end,
        label=args.label,
        models=models,
    )

    agent = ExperimentAgent(config)
    result = agent.run()

    report = result["experiment_report"]
    print("=== Quant Lab 训练完成 ===")
    print(f"模型：{report['selected_model']}")
    print(f"样本行数：{report['rows']}")
    print(f"walk-forward 通过：{report['gate_passed']}")
    print(f"walk-forward 摘要：{report['walk_forward']}")
    print(f"最新评分已写入：artifacts/scores/latest_scores.csv")


if __name__ == "__main__":
    main()
