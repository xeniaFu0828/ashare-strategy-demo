#!/usr/bin/env bash
# 本地一键：选股 → 下载 → 训练 →（可选）推送 Space
# 用法：
#   bash scripts/run_local_flow.sh --pool 宽基ETF
#   bash scripts/run_local_flow.sh --symbols 600519,510300,159915 --push
#   bash scripts/run_local_flow.sh --interactive --push
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [[ ! -d ".venv" ]]; then
  python3 -m venv .venv
fi

source .venv/bin/activate
pip install -q -r requirements-quantlab.txt

exec python scripts/local_workflow.py "$@"
