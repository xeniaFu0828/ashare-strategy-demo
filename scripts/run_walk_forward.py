#!/usr/bin/env python3
"""仅运行 walk-forward 回测，不保存最终模型。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quantlab.config import DEFAULT_UNIVERSE, ExperimentConfig
from quantlab.experiment_agent import ExperimentAgent
from quantlab.registry import Registry


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="20180101")
    parser.add_argument("--end", default="")
    parser.add_argument("--symbols", default=",".join(DEFAULT_UNIVERSE))
    parser.add_argument("--label", default="target_rank_10")
    args = parser.parse_args()

    config = ExperimentConfig(
        universe=[s.strip() for s in args.symbols.split(",") if s.strip()],
        start_date=args.start,
        end_date=args.end,
    )
    agent = ExperimentAgent(config)
    dataset = agent.build_dataset()

    report, summary = agent.backtest_agent.run_walk_forward(
        dataset=dataset,
        label_column=args.label,
        model_names=config.models,
    )

    Registry().save_backtest(report, name="walk_forward_only")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
