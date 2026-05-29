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

## 本地运行

```bash
pip install -r requirements-quantlab.txt
python scripts/train_experiment.py
python scripts/update_latest_scores.py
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
