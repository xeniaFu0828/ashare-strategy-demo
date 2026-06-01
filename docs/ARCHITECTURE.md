# 架构说明

本项目现在是一个双模型层系统：**本地 QuantLab 时间序列/量化模型**负责结构化预测，**线上 LLM 层**负责新闻评分、推荐解读和交互解释。两者独立运行，最后在 `app.py` 中融合；任何一层失败，都不应该让另一层消失。

## 职责边界

| 层 | 位置 | 职责 | 是否训练 |
| --- | --- | --- | --- |
| QuantLab 研究层 | `notebooks/01_quantlab_research_cockpit.ipynb` + `quantlab/` | A 股数据、特征、标签、walk-forward、tabular、PatchTST、个人策略特征、融合权重调试 | 是，本地/CI/HF Jobs |
| QuantLab 推理包 | `artifacts/` + `experiments/*.yaml` | 保存模型、特征列、manifest、预计算大池评分和策略参数 | 否，只保存产物 |
| Space 前台 | `app.py` | Gradio UI、持仓/自选分析、候选推荐、在线量化推理、新闻 LLM、推荐解读 LLM | 否 |
| 线上 LLM 层 | HF Router 或 OpenAI 兼容 API | 新闻逐条评分、推荐表问答、解释与交互 | 否，调用外部模型 |

## 双模型融合

```mermaid
flowchart LR
    NB["Notebook §1-§7<br/>训练/调参/可视化"] --> BUNDLE["推理包<br/>pkl/pt/yaml/json/csv"]
    BUNDLE --> PUSH["§8 / publish_to_space.py<br/>上传到 HF Space"]
    PUSH --> SPACE["Space app.py"]
    SPACE --> CSV["池内标的<br/>读取 latest_scores.csv"]
    SPACE --> ONLINE["池外标的<br/>online_scoring 构建特征并加载模型"]
    SPACE --> LLM["新闻 LLM / 推荐解读 LLM"]
    CSV --> FUSION["综合评分"]
    ONLINE --> FUSION
    LLM --> FUSION
    FUSION --> UI["持仓、自选、候选推荐、解释"]
```

QuantLab 输出的是结构化信号：`model_score`、`tabular_score`、`patchtst_score`、`direction_prob`、`model_action`。LLM 输出的是解释和新闻情绪信号，不直接替代量化模型。

## 推理包契约

| 文件 | 必需 | 作用 |
| --- | --- | --- |
| `artifacts/models/current_model.pkl` | 是 | tabular 生产模型 |
| `artifacts/models/patchtst_bundle.pt` | 建议 | PatchTST 权重；缺失时自动降级为 tabular/规则融合 |
| `artifacts/models/feature_columns.json` | 是 | 在线推理特征列 |
| `experiments/notebook_workflow.yaml` | 是 | notebook 训练与融合参数快照 |
| `experiments/mom_dormant_awakening.yaml` | 是 | 个人选股经验规则，训练和前台共用 |
| `experiments/sector_map.yaml` | 建议 | 行业/赛道映射 |
| `artifacts/production_manifest.json` | 是 | 评分日期、版本、融合权重、推理模式 |
| `artifacts/scores/latest_scores.csv` | 是 | 大池预计算评分，池内标的快查 |

检查命令：

```bash
.venv/bin/python scripts/check_space_bundle.py
.venv/bin/python scripts/check_space_bundle.py --remote
```

## 个人选股经验的位置

个人策略不是独立盖过模型，而是分两层进入系统：

1. 训练层：`quantlab/dormant_awakening_features.py` 把“低迷横盘 → 低换手沉睡 → 放量唤醒”转成 `aw_*` 特征和 `aw_rule_score`，供 tabular/PatchTST/后续模型学习。
2. 前台层：勾选“启用个人选股经验”时，`mom_strategy.py` 用同构规则生成排序分，作为可解释的偏好排序。

成熟使用原则：个人经验可以加权、解释和排序，但必须经过 walk-forward 和导出 manifest，才能作为生产评分的一部分。

## 降级策略

| 失败点 | 应有表现 |
| --- | --- |
| `latest_scores.csv` 没有某只股票 | Space 调用 `quantlab.online_scoring` 在线拉行情并现场推理 |
| `patchtst_bundle.pt` 缺失或加载失败 | 使用 tabular + 规则分，`patchtst_score` 留空 |
| QuantLab 推理包缺失 | 保留原技术面、新闻、持仓规则，不让页面整体失效 |
| HF Router / 外部 LLM 不可用 | 新闻使用待评分/规则回退，推荐解读使用规则模式 |
| AKShare 某数据源失败 | 数据层尝试备用源；失败标的在错误列表中显示 |

## 质量门槛

发布给 Space 前应满足：

- 没有未来函数：特征和标签必须只使用当日以前数据。
- walk-forward `gate_passed=True`，并记录在 `latest_model_report.json`。
- PatchTST 只有在 Rank IC / top-bottom spread 有增量时才提高权重。
- manifest 写入 `score_date`、`universe_size`、`fusion_weights`、`online_scoring_enabled`。
- 线上 `scripts/check_space_bundle.py --remote` 通过。

## 主要文档

- 操作流程：[WORKFLOW.md](./WORKFLOW.md)
- 预训练模型与动力学路线：[FOUNDATION_DYNAMICS_ROADMAP.md](./FOUNDATION_DYNAMICS_ROADMAP.md)
- 项目入口：[../README.md](../README.md)
