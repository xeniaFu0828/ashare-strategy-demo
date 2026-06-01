# QuantLab 技术说明

QuantLab 是本项目的本地研究和训练层。它负责把 A 股时序、多因子、个人选股经验和神经网络候选模型整理成可验证的生产推理包，再交给 Hugging Face Space 使用。

> 怎么跑：见 [docs/WORKFLOW.md](docs/WORKFLOW.md)
> 架构边界：见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)

## 模块职责

| 模块 | 说明 |
| --- | --- |
| `notebook_workflow.py` | notebook §1 配置持久化、§7 固化 artifacts、§8 发布 |
| `publish_bundle.py` | CLI / CI 无 notebook 时的完整训练与融合 |
| `online_scoring.py` | Space 对大池外标的现场构建特征并加载模型推理 |
| `fusion_scoring.py` | tabular + PatchTST + 个人策略规则分融合 |
| `experiment_agent.py` | 构建 A 股 panel dataset |
| `feature_agent.py` | 基础技术因子 |
| `dynamics_features.py` | DDE/延迟反馈/状态切换类特征 |
| `dormant_awakening_features.py` | 低迷沉睡 → 放量唤醒个人策略特征 |
| `deep_patchtst.py` | PatchTST 训练、评估、checkpoint |
| `backtest_agent.py` | walk-forward 评估 |
| `registry.py` | artifacts 读写 |
| `space_bundle.py` | 推理包清单、manifest 增强、完整性检查 |

## 生产产物

| 文件 | 说明 |
| --- | --- |
| `artifacts/models/current_model.pkl` | tabular 生产模型 |
| `artifacts/models/patchtst_bundle.pt` | PatchTST 权重，可缺省降级 |
| `artifacts/models/feature_columns.json` | 在线推理特征列 |
| `artifacts/scores/latest_scores.csv` | 大池预计算分 |
| `artifacts/production_manifest.json` | 评分日期、版本、融合权重、推理模式 |
| `experiments/notebook_workflow.yaml` | 训练参数快照 |
| `experiments/mom_dormant_awakening.yaml` | 个人策略参数 |

检查：

```bash
.venv/bin/python scripts/check_space_bundle.py
```

## 模型融合原则

生产分数不是单一模型输出，而是：

```text
tabular 预测
+ PatchTST / 后续神经网络候选
+ aw_rule_score 个人策略规则分
+ 技术、风险、新闻、持仓适配
→ model_score / final_score / model_action
```

个人选股经验先进入训练特征，再在 Space 中作为可解释排序偏好使用。默认不应该硬覆盖模型。

## 质量门槛

- walk-forward 至少通过 `quantlab/config.py` 中的 gate。
- PatchTST 权重应由验证/测试 Rank IC 和 top-bottom spread 决定。
- 任何 foundation model / 新神经网络候选必须先在 notebook 中和 tabular baseline 比较。
- 发布前必须生成 manifest 并通过 `scripts/check_space_bundle.py --remote`。

## CLI

Notebook 是主入口；CLI 是复现和 CI 工具。

```bash
.venv/bin/python scripts/publish_to_space.py --help
.venv/bin/python scripts/update_latest_scores.py
.venv/bin/python scripts/check_space_bundle.py --remote
```
