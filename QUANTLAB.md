# Quant Lab v0.1

量化实验层，与前台 `app.py` 分离；可本地训练，也可用 Hugging Face Jobs 云端训练后把产物推回 Space。

> **操作怎么点**：看 `使用教程.md`  
> **目录什么意思**：看 `项目结构.md`

## 架构

```text
app.py              → 给妈妈用的 Gradio 前台（只读 artifact）
quantlab/           → 数据、因子、训练、walk-forward、注册
scripts/            → 本地 CLI
scripts/hf_job_train.py → Hugging Face Jobs 云端训练入口
artifacts/          → 训练结果（可提交到 Space）
data_cache/         → 本地行情缓存（不上传）
```

## 本地端到端工作流（推荐）

一条命令完成：**选股/方向 → 下载 → 训练 → 推送 Space → 提示线上一键分析**。

```bash
# 首次环境
bash scripts/run_local_flow.sh --list-pools          # 查看可选方向
bash scripts/run_local_flow.sh --interactive --push  # 交互选股 + 全流程 + 推送

# 指定方向（experiments/universe_presets.yaml）
bash scripts/run_local_flow.sh --pool 宽基ETF --push

# 指定看好的代码
bash scripts/run_local_flow.sh --symbols 600519,510300,159915 --push

# 自选文件（复制 experiments/my_watchlist.example.txt 为 my_watchlist.txt）
bash scripts/run_local_flow.sh --watchlist experiments/my_watchlist.txt --push
```

推送完成后，打开 Space 按脚本末尾提示填入同样代码，点 **一键分析** 与 **推荐解读**。

| 参数 | 说明 |
|------|------|
| `--pool` | 方向预设，如 `宽基ETF`、`混合候选` |
| `--symbols` | 逗号分隔代码，可与 `--pool` 合并 |
| `--watchlist` | 每行一个代码的文本文件 |
| `--download-only` | 只拉行情到 `data_cache/` |
| `--skip-download` | 用已有缓存，直接训练 |
| `--push` | `git commit` + `push origin main` |
| `--dry-run` | 只打印 git 命令不执行 |

自定义方向：编辑 `experiments/universe_presets.yaml`。

---

## 本地训练（分步，可选）

### 1. 一次性环境准备

```bash
cd /path/to/ashare-strategy-demo
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-quantlab.txt
```

### 2. 训练（约 3–5 分钟，需联网拉 AKShare）

```bash
# 方式 A：一键脚本
bash scripts/train_local.sh

# 方式 B：直接命令
python scripts/train_experiment.py
```

可选参数示例：

```bash
python scripts/train_experiment.py --start 20200101 --symbols 600519,300750,510300
```

### 3. 把评分推到 Hugging Face Space

前台 `app.py` **只读** `artifacts/scores/latest_scores.csv`，不训练。

```bash
git add artifacts/scores/latest_scores.csv artifacts/reports/latest_model_report.json
git commit -m "Update quantlab scores"
git push origin main
```

Space 重建后，分析页「使用模型分」会显示「是」。

### 日常只刷新分数（不重新 walk-forward）

```bash
python scripts/update_latest_scores.py
git add artifacts/scores/latest_scores.csv && git commit -m "Refresh scores" && git push
```

### 仅跑回测报告

```bash
python scripts/run_walk_forward.py
```

训练完成后会生成：

- `artifacts/models/current_model.pkl`
- `artifacts/models/feature_columns.json`
- `artifacts/reports/latest_model_report.json`
- `artifacts/scores/latest_scores.csv`
- `artifacts/backtests/walk_forward_result.csv`

将 `artifacts/scores/latest_scores.csv`（及可选模型报告）提交到 Space 后，前台会自动合并模型分与规则分。

## 第一版股票池

见 `quantlab/config.py` 中 `DEFAULT_UNIVERSE`（15 只，可 `--symbols` 覆盖）。

## 因子假设

人工/LLM 候选因子写在 `experiments/factor_ideas.yaml`，须通过 walk-forward 门槛后再实现到 `feature_agent.py`。
