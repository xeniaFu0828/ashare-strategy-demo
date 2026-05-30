#!/usr/bin/env bash
# 把当前仓库推送到 GitHub 镜像（需先在 GitHub 网页创建空仓库）
#
# 用法：
#   bash scripts/setup_github_mirror.sh
#   bash scripts/setup_github_mirror.sh your-github-username other-repo-name
#
# 默认：github.com/xeniaFu0828/ashare-strategy-demo

set -euo pipefail

GITHUB_USER="${1:-xeniaFu0828}"
GITHUB_REPO="${2:-ashare-strategy-demo}"
REMOTE_NAME="${3:-github}"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if git remote get-url "$REMOTE_NAME" &>/dev/null; then
  echo "远程 $REMOTE_NAME 已存在：$(git remote get-url "$REMOTE_NAME")"
else
  git remote add "$REMOTE_NAME" "git@github.com:${GITHUB_USER}/${GITHUB_REPO}.git"
  echo "已添加远程 $REMOTE_NAME → git@github.com:${GITHUB_USER}/${GITHUB_REPO}.git"
fi

echo ""
echo "请确认已在 GitHub 创建空仓库（不要勾选 README/License）："
echo "  https://github.com/new  →  ${GITHUB_USER}/${GITHUB_REPO}"
echo ""
read -r -p "已创建？按回车开始 push，Ctrl+C 取消…"

git push -u "$REMOTE_NAME" main
echo ""
echo "完成。打开 Actions："
echo "  https://github.com/${GITHUB_USER}/${GITHUB_REPO}/actions"
