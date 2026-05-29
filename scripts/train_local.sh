#!/usr/bin/env bash
# 本地一键训练 Quant Lab（在项目根目录执行）
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [[ ! -d ".venv" ]]; then
  python3 -m venv .venv
fi

source .venv/bin/activate
pip install -q -r requirements-quantlab.txt

echo ">>> 开始训练（首次约 3-5 分钟，会缓存到 data_cache/）"
python scripts/train_experiment.py "$@"

echo ""
echo ">>> 完成。主要产物："
echo "    artifacts/scores/latest_scores.csv   （推送到 HF Space 后前台会读）"
echo "    artifacts/reports/latest_model_report.json"
echo "    artifacts/backtests/walk_forward_result.csv"
echo ""
echo ">>> 推送到 Hugging Face（需已 hf auth login）："
echo "    git add artifacts/scores/latest_scores.csv artifacts/reports/latest_model_report.json artifacts/backtests/walk_forward_result.csv artifacts/models/feature_columns.json"
echo "    git commit -m \"Update quantlab scores\""
echo "    git push origin main"
