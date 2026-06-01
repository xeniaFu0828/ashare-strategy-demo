#!/usr/bin/env python3
"""
CLI 辅助：读取 notebook §1 生成的 experiments/notebook_workflow.yaml。

★ 主工作流：notebooks/01_quantlab_research_cockpit.ipynb（§1→§8）
本脚本用于：CI / 无 Jupyter 时按 yaml 复现训练、刷新、推送。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quantlab.experiment_agent import ExperimentAgent  # noqa: E402
from quantlab.notebook_workflow import (  # noqa: E402
    experiment_config_from_notebook_yaml,
    fusion_config_from_notebook_yaml,
    load_notebook_config,
    push_artifacts_to_space,
)
from quantlab.publish_bundle import publish_production_bundle, refresh_scores_from_cache  # noqa: E402
from quantlab.universe import list_preset_names, resolve_universe  # noqa: E402
from quantlab.utils import china_today_yyyymmdd  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="QuantLab CLI（主流程在 notebook）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--refresh-only", action="store_true", help="仅刷新融合分（需已有模型）")
    p.add_argument("--download-only", action="store_true", help="仅下载/构建 dataset 缓存")
    p.add_argument("--train-patchtst", action="store_true", help="训练 PatchTST（覆盖 yaml）")
    p.add_argument("--push", action="store_true", help="git push 配置/CSV/代码到 Space")
    p.add_argument(
        "--hub-upload",
        action="store_true",
        help="Hub API 上传模型 pkl/pt + 配置（任意股票在线预测必需，不能只用 git push）",
    )
    p.add_argument("--list-pools", action="store_true")
    p.add_argument("--ignore-yaml", action="store_true", help="不用 yaml，用下方 CLI 参数")
    p.add_argument("--pool", default="大池")
    p.add_argument("--symbols", default="")
    p.add_argument("--max-symbols", type=int, default=187)
    p.add_argument("--start", default="20230531")
    p.add_argument("--end", default="")
    p.add_argument("--portfolio", default="experiments/my_portfolio.yaml")
    return p.parse_args()


def _config_from_args(args: argparse.Namespace, cfg: dict):
    if args.ignore_yaml or not cfg:
        from quantlab.config import ExperimentConfig

        return ExperimentConfig(
            universe=resolve_universe(
                pool=args.pool,
                symbols=args.symbols or None,
                max_symbols=args.max_symbols,
            ),
            start_date=args.start,
            end_date=args.end or china_today_yyyymmdd(),
            label=str(cfg.get("label", "target_rank_10")),
            models=list(cfg.get("models") or ["ridge", "random_forest", "hist_gradient_boosting"]),
        )
    config = experiment_config_from_notebook_yaml(cfg)
    if not config.end_date:
        config.end_date = china_today_yyyymmdd()
    return config


def main() -> None:
    args = parse_args()
    if args.list_pools:
        for name in list_preset_names():
            print(name)
        return

    cfg: dict = {}
    if not args.ignore_yaml:
        try:
            cfg = load_notebook_config()
            print(f"配置: experiments/notebook_workflow.yaml  ({cfg.get('updated_at', '?')})")
        except FileNotFoundError as exc:
            print(exc, file=sys.stderr)
            print("请先运行 notebook §1，或使用 --ignore-yaml。", file=sys.stderr)
            sys.exit(1)

    portfolio = ROOT / (args.portfolio if args.ignore_yaml else str(cfg.get("portfolio", args.portfolio)))
    config = _config_from_args(args, cfg)

    if args.download_only:
        print(f"下载/构建 dataset：{len(config.universe)} 只 …")
        ds = ExperimentAgent(config).build_dataset()
        print(f"完成：{len(ds)} 行 → data_cache/features/panel_features_labels.parquet")
        return

    if args.refresh_only:
        path = refresh_scores_from_cache(
            portfolio_path=portfolio,
            fusion_cfg=fusion_config_from_notebook_yaml(cfg) if cfg else None,
        )
        print(f"已刷新 → {path}")
    else:
        train_patchtst = args.train_patchtst or bool(cfg.get("run_patchtst", False))
        result = publish_production_bundle(
            config,
            train_patchtst=train_patchtst,
            portfolio_path=portfolio,
            fusion_cfg=fusion_config_from_notebook_yaml(cfg) if cfg else None,
        )
        report = result["experiment_report"]
        print(f"模型: {report['selected_model']}  gate={report['gate_passed']}")
        print(f"评分: {result['scores_path']}")

    if args.push or bool(cfg.get("run_git_push")):
        push_artifacts_to_space(git_push=True)
    if args.hub_upload or bool(cfg.get("run_hub_upload")):
        push_artifacts_to_space(hub_upload=True)


if __name__ == "__main__":
    main()
