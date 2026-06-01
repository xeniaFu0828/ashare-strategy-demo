# 架构说明

## 分工

| 组件 | 职责 |
|------|------|
| `notebooks/01_quantlab_research_cockpit.ipynb` | **主工作流**：数据 → 回测 → PatchTST → 融合 → 推送 |
| `quantlab/` | 训练、特征、融合、artifact |
| `app.py` | Gradio：读 CSV、技术/新闻/持仓、展示 `model_action` |
| `artifacts/scores/latest_scores.csv` | 生产契约 |

Space **不训练**、**不加载** `patchtst_bundle.pt`；神经网络结果已写入 CSV。

## 数据流

```mermaid
flowchart LR
    NB[Notebook §1-§8] --> ART[artifacts/]
    ART --> SPACE[app.py / HF Space]
    NB --> YAML[notebook_workflow.yaml]
    YAML --> CLI[publish_to_space.py]
    CLI --> ART
```

## 生产文件

| 文件 | 必需 |
|------|------|
| `artifacts/scores/latest_scores.csv` | 是 |
| `artifacts/production_manifest.json` | 建议 |
| `experiments/notebook_workflow.yaml` | 建议（CLI 复现） |

## 模型融合

- Tabular（walk-forward 选优）+ PatchTST + 可选 `aw_rule_score`
- `model_action` 按池内**排名**分档，非绝对分数阈值

## 操作文档

见 [WORKFLOW.md](./WORKFLOW.md)。
