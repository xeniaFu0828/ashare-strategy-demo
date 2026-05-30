# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "huggingface-hub>=0.30",
#   "akshare",
#   "pandas>=2.0",
#   "numpy",
#   "scikit-learn>=1.5",
#   "pyarrow>=17",
#   "PyYAML>=6",
#   "joblib>=1.4",
#   "requests",
#   "lxml",
#   "beautifulsoup4",
# ]
# ///
"""
在 Hugging Face Jobs 上训练 Quant Lab，并把 artifacts 推回 Space 仓库。

本机提交示例：
  hf auth login
  hf jobs uv run \\
    --flavor cpu-upgrade \\
    --timeout 2h \\
    --secrets HF_TOKEN \\
    --detach \\
    scripts/hf_job_train.py \\
    -- \\
    --repo-id xeniafu/ashare-strategy-demo \\
    --pool 混合候选

查看任务：
  hf jobs ps
  hf jobs logs <job-id>
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ARTIFACT_PATHS = [
    "artifacts/scores/latest_scores.csv",
    "artifacts/reports/latest_model_report.json",
    "artifacts/backtests/walk_forward_result.csv",
    "artifacts/models/current_model.pkl",
    "artifacts/models/feature_columns.json",
    "artifacts/models/decision_rules.json",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="HF Job: Quant Lab 训练并上传 artifact")
    parser.add_argument(
        "--repo-id",
        default="xeniafu/ashare-strategy-demo",
        help="Space 仓库 ID（默认当前项目）",
    )
    parser.add_argument("--pool", default="", help="universe_presets 方向名，如 混合候选")
    parser.add_argument("--symbols", default="", help="逗号分隔代码，可与 --pool 合并")
    parser.add_argument("--start", default="20180101", help="行情开始 YYYYMMDD")
    parser.add_argument("--end", default="", help="结束日期，默认今天")
    parser.add_argument(
        "--models",
        default="ridge,random_forest,hist_gradient_boosting",
        help="逗号分隔模型列表",
    )
    parser.add_argument("--label", default="target_rank_10", help="训练标签列名")
    parser.add_argument("--max-symbols", type=int, default=30)
    parser.add_argument("--skip-download", action="store_true", help="跳过下载（需仓库内已有 data_cache）")
    parser.add_argument("--work-dir", default="/tmp/ashare-strategy-job", help="Job 内工作目录")
    parser.add_argument(
        "--commit-message",
        default="HF Job: 更新 Quant Lab 训练产物",
        help="上传到 Space 的提交说明",
    )
    return parser.parse_args()


def run_cmd(cmd: list[str], cwd: Path) -> None:
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(cwd), check=True)


def main() -> None:
    args = parse_args()
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        print("错误：需要环境变量 HF_TOKEN（写权限），提交 Job 时加 --secrets HF_TOKEN", file=sys.stderr)
        sys.exit(1)

    if not args.pool and not args.symbols:
        print("错误：请指定 --pool 或 --symbols", file=sys.stderr)
        sys.exit(1)

    from huggingface_hub import CommitOperationAdd, HfApi, snapshot_download

    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)

    print(f"=== [1/4] 拉取 Space 代码 → {work} ===", flush=True)
    snapshot_download(
        repo_id=args.repo_id,
        repo_type="space",
        local_dir=work,
        token=token,
    )

    print("=== [2/4] 运行本地工作流（下载 + 训练）===", flush=True)
    workflow = [
        sys.executable,
        "scripts/local_workflow.py",
        "--start",
        args.start,
        "--models",
        args.models,
        "--label",
        args.label,
        "--max-symbols",
        str(args.max_symbols),
    ]
    if args.end:
        workflow.extend(["--end", args.end])
    if args.pool:
        workflow.extend(["--pool", args.pool])
    if args.symbols:
        workflow.extend(["--symbols", args.symbols])
    if args.skip_download:
        workflow.append("--skip-download")

    run_cmd(workflow, work)

    print("=== [3/4] 上传 artifacts 到 Hub ===", flush=True)
    api = HfApi(token=token)
    operations = []
    for rel in ARTIFACT_PATHS:
        path = work / rel
        if not path.is_file():
            print(f"  跳过（不存在）: {rel}")
            continue
        operations.append(CommitOperationAdd(path_in_repo=rel, path_or_fileobj=str(path)))
        print(f"  ✓ {rel}")

    if not operations:
        print("错误：没有可上传的 artifact", file=sys.stderr)
        sys.exit(1)

    api.create_commit(
        repo_id=args.repo_id,
        repo_type="space",
        operations=operations,
        commit_message=args.commit_message,
    )

    print("=== [4/4] 完成 ===", flush=True)
    print(f"已上传 {len(operations)} 个文件到 {args.repo_id}")
    print(f"Space: https://huggingface.co/spaces/{args.repo_id}")


if __name__ == "__main__":
    main()
