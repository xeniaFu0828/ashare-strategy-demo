# Quant Lab v0.1

本地量化实验层，与前台 `app.py` 分离。

## 架构

```text
app.py              → 给妈妈用的 Gradio 前台（只读 artifact）
quantlab/           → 数据、因子、训练、walk-forward、注册
scripts/            → 本地 CLI
artifacts/          → 训练结果（可提交到 Space）
data_cache/         → 本地行情缓存（不上传）
```

## 本地训练（三步）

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
