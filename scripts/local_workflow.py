#!/usr/bin/env python3
"""
本地端到端流程：选股/方向 → 下载行情 → 训练 → 推送 Space → 提示一键分析

示例：
  # 交互式（会列出方向让你选）
  python scripts/local_workflow.py

  # 指定方向预设
  python scripts/local_workflow.py --pool 宽基ETF

  # 直接指定代码（可与 --pool 叠加合并）
  python scripts/local_workflow.py --symbols 600519,510300,159915 --push

  # 自选文件（每行一个代码，支持 600519,20 或 600519:20）
  python scripts/local_workflow.py --watchlist experiments/my_watchlist.txt --push

  # 只下载数据、不训练
  python scripts/local_workflow.py --pool 混合候选 --download-only

  # 已有缓存，只训练并推送
  python scripts/local_workflow.py --symbols 600519,300750 --skip-download --push
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quantlab.config import (  # noqa: E402
    ARTIFACTS_DIR,
    DATA_CACHE_DIR,
    ExperimentConfig,
)
from quantlab.data_agent import DataAgent  # noqa: E402
from quantlab.experiment_agent import ExperimentAgent  # noqa: E402
from quantlab.universe import (  # noqa: E402
    format_universe_summary,
    list_preset_names,
    load_universe_presets,
    resolve_universe,
)
from quantlab.utils import china_today_yyyymmdd, normalize_date  # noqa: E402

DEFAULT_SPACE_URL = "https://huggingface.co/spaces/xeniafu/ashare-strategy-demo"
ARTIFACT_PATHS = [
    "artifacts/scores/latest_scores.csv",
    "artifacts/reports/latest_model_report.json",
    "artifacts/backtests/walk_forward_result.csv",
    "artifacts/models/feature_columns.json",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="本地 Quant Lab 工作流：下载 → 训练 → 推送 Space",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--pool",
        default="",
        help="方向预设名，见 experiments/universe_presets.yaml",
    )
    parser.add_argument(
        "--symbols",
        default="",
        help="逗号分隔 6 位代码，可与 --pool 合并",
    )
    parser.add_argument(
        "--watchlist",
        default="",
        help="自选列表文件路径",
    )
    parser.add_argument("--list-pools", action="store_true", help="列出所有方向预设后退出")
    parser.add_argument("--start", default="20180101", help="行情开始日期 YYYYMMDD")
    parser.add_argument("--end", default="", help="结束日期，默认今天")
    parser.add_argument(
        "--models",
        default="ridge,random_forest,hist_gradient_boosting",
        help="训练模型列表，逗号分隔",
    )
    parser.add_argument("--label", default="target_rank_10", help="训练标签列")
    parser.add_argument("--max-symbols", type=int, default=30, help="股票池上限")
    parser.add_argument("--interactive", action="store_true", help="未指定 pool/symbols 时交互选股")
    parser.add_argument("--download-only", action="store_true", help="只下载缓存行情")
    parser.add_argument("--skip-download", action="store_true", help="跳过下载（用已有 data_cache）")
    parser.add_argument("--skip-train", action="store_true", help="跳过训练（只推送已有 artifact）")
    parser.add_argument("--push", action="store_true", help="git 提交并 push 到 origin main")
    parser.add_argument(
        "--commit-message",
        default="",
        help="推送时的 commit 说明，默认自动生成",
    )
    parser.add_argument("--dry-run", action="store_true", help="推送步骤只打印命令不执行")
    parser.add_argument("--space-url", default=DEFAULT_SPACE_URL, help="前台 Space 地址")
    return parser.parse_args()


def interactive_pick_pool() -> tuple[str, str]:
    presets = load_universe_presets()
    names = sorted(presets.keys())

    print("\n=== 可选方向（--pool）===")
    for idx, name in enumerate(names, start=1):
        print(f"  {idx}. {name}（{len(presets[name])} 只）")
    print("  0. 跳过预设，手动输入代码")
    print()

    choice = input("请输入序号（或直接输入代码，逗号分隔）: ").strip()
    if not choice:
        return "", ""

    if choice.isdigit():
        num = int(choice)
        if num == 0:
            manual = input("请输入看好的代码（逗号分隔）: ").strip()
            return "", manual
        if 1 <= num <= len(names):
            return names[num - 1], ""
        raise ValueError(f"无效序号：{choice}")

    if any(name == choice for name in names):
        return choice, ""

    return "", choice


def step_download(universe: List[str], start_date: str, end_date: str) -> dict:
    from quantlab.config import DataConfig

    print("\n[1/4] 下载行情 → data_cache/raw/")
    t0 = time.time()
    agent = DataAgent(DataConfig())
    errors = []
    ok = 0

    for symbol in universe:
        try:
            df = agent.fetch_daily(symbol, start_date, end_date, "前复权")
            ok += 1
            source = df.attrs.get("source", "?") if hasattr(df, "attrs") else "?"
            print(f"  ✓ {symbol}  {len(df)} 行  ({source})")
        except Exception as exc:
            errors.append({"symbol": symbol, "error": str(exc)})
            print(f"  ✗ {symbol}  {exc}")

    manifest = {
        "universe": universe,
        "start_date": start_date,
        "end_date": end_date,
        "ok": ok,
        "failed": errors,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    manifest_path = DATA_CACHE_DIR / "last_download_manifest.json"
    DATA_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  缓存目录：{DATA_CACHE_DIR}")
    print(f"  摘要文件：{manifest_path}")

    if ok == 0:
        raise RuntimeError("全部标的下载失败，请检查网络或代码列表。")
    if errors:
        print(f"  警告：{len(errors)} 只下载失败，训练将跳过这些标的。")

    return manifest


def step_train(
    universe: List[str],
    start_date: str,
    end_date: str,
    models: List[str],
    label: str,
) -> dict:
    print("\n[2/4] 训练模型 → artifacts/")
    config = ExperimentConfig(
        universe=universe,
        start_date=start_date,
        end_date=end_date,
        label=label,
        models=models,
    )
    result = ExperimentAgent(config).run()
    report = result["experiment_report"]
    print(f"  模型：{report['selected_model']}")
    print(f"  样本：{report['rows']} 行")
    print(f"  walk-forward 通过：{report['gate_passed']}")
    scores_path = ARTIFACTS_DIR / "scores" / "latest_scores.csv"
    if scores_path.exists():
        import pandas as pd

        scores = pd.read_csv(scores_path)
        print(f"  评分表：{len(scores)} 只 → {scores_path}")
    return report


def step_push(commit_message: str, dry_run: bool) -> None:
    print("\n[3/4] 推送到 Hugging Face Space（git push origin main）")
    missing = [rel for rel in ARTIFACT_PATHS if not (ROOT / rel).exists()]
    if missing:
        raise FileNotFoundError(f"缺少待推送文件：{', '.join(missing)}")

    if not commit_message:
        commit_message = f"Update quantlab scores ({china_today_yyyymmdd()})"

    commands = [
        ["git", "add", *ARTIFACT_PATHS],
        ["git", "commit", "-m", commit_message],
        ["git", "push", "origin", "main"],
    ]

    for cmd in commands:
        print("  $", " ".join(cmd))
        if dry_run:
            continue
        subprocess.run(cmd, cwd=ROOT, check=True)

    if dry_run:
        print("  （dry-run：未实际执行 git）")
    else:
        print("  推送完成。Space 约 2–5 分钟重建。")


def step_space_guide(space_url: str, universe: List[str]) -> None:
    print("\n[4/4] 线上：一键分析 + 推荐解读")
    symbols_text = ",".join(universe)
    print(f"  打开 Space：{space_url}")
    print("  在页面中：")
    print(f"    1. 「分析股票」填入：{symbols_text}")
    print("    2. 持仓可按行填写，例如：")
    for sym in universe[:3]:
        print(f"         {sym},10")
    print("    3. 点击「一键分析」")
    print("    4. 底部「推荐解读」可追问（需 Space 已配置 HF_TOKEN 或 ASHARE_NEWS_LLM_API_KEY）")
    print("  分析结果会合并 artifacts/scores/latest_scores.csv 中的模型分。")


def main() -> None:
    args = parse_args()

    if args.list_pools:
        for name in list_preset_names():
            print(name)
        return

    pool = args.pool.strip()
    symbols = args.symbols.strip()

    if args.interactive or (not pool and not symbols and not args.watchlist):
        picked_pool, picked_symbols = interactive_pick_pool()
        pool = pool or picked_pool
        symbols = symbols or picked_symbols

    universe = resolve_universe(
        symbols=symbols or None,
        pool=pool or None,
        watchlist_file=args.watchlist or None,
        max_symbols=args.max_symbols,
    )
    start_date = normalize_date(args.start)
    end_date = normalize_date(args.end) if args.end else china_today_yyyymmdd()

    print("=== Quant Lab 本地工作流 ===")
    print(format_universe_summary(universe, pool or None))
    print(f"区间：{start_date} ~ {end_date}")

    if not args.skip_download and not args.skip_train:
        manifest = step_download(universe, start_date, end_date)
        failed = {item["symbol"] for item in manifest.get("failed", [])}
        if failed:
            universe = [sym for sym in universe if sym not in failed]
            print(f"  训练池已剔除下载失败标的，剩余 {len(universe)} 只")
    elif args.download_only:
        step_download(universe, start_date, end_date)
        print("\n（--download-only：已跳过训练）")
        step_space_guide(args.space_url, universe)
        return
    elif args.skip_download:
        print("\n（跳过下载，使用 data_cache 已有缓存）")

    if not args.skip_train:
        models = [m.strip() for m in args.models.split(",") if m.strip()]
        step_train(universe, start_date, end_date, models, args.label)
    else:
        print("\n（跳过训练）")

    if args.push:
        step_push(args.commit_message, args.dry_run)
    else:
        print("\n[推送] 未执行 --push。训练完成后可运行：")
        print("  python scripts/local_workflow.py --skip-download --skip-train --push")

    step_space_guide(args.space_url, universe)


if __name__ == "__main__":
    main()
