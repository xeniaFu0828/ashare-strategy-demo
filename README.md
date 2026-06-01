---
title: AShare Strategy Demo
emoji: 📈
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.15.2
app_file: app.py
pinned: false
python_version: 3.13
---

# AShare Strategy Demo

A 股 / ETF 智能持仓助手。项目由两层模型组成：

- **本地 QuantLab 时间序列/量化模型**：在 notebook 中训练、回测、调参和导出，用于结构化预测。
- **线上 LLM 层**：在 Hugging Face Space 中保留新闻评分、推荐解读和交互问答能力。

两层独立运行，最后在 `app.py` 中和技术面、风险、持仓一起融合。新增本地模型不应替代或削弱原有线上 LLM；LLM 不可用时会回退规则解释，QuantLab 不可用时会回退技术/新闻/持仓逻辑。

## 当前生产架构

```text
notebooks/01_quantlab_research_cockpit.ipynb
  → 训练 tabular / PatchTST / 个人策略特征
  → 导出 artifacts + experiments yaml
  → 上传 Hugging Face Space
  → app.py 在线读取模型包、CSV、新闻 LLM、推荐解读 LLM
```

## 主要入口

| 文件 | 作用 |
| --- | --- |
| `app.py` | Gradio 前台：持仓/自选分析、候选推荐、新闻 LLM、推荐解读、在线量化推理 |
| `notebooks/01_quantlab_research_cockpit.ipynb` | 主研究台：数据、训练、可视化、调权重、发布 |
| `quantlab/` | 数据、特征、标签、walk-forward、tabular、PatchTST、融合、推理包 |
| `artifacts/` | 训练后导出的生产推理包 |
| `experiments/mom_dormant_awakening.yaml` | 个人选股经验规则，训练和前台共用 |
| `scripts/publish_to_space.py` | CLI/CI 复现 notebook 配置并发布 |
| `scripts/check_space_bundle.py` | 本地/远端推理包健康检查 |

## 最短运行路径

```bash
source .venv/bin/activate
jupyter lab notebooks/01_quantlab_research_cockpit.ipynb
```

按 notebook §1→§8 执行。发布后检查：

```bash
.venv/bin/python scripts/check_space_bundle.py --remote
```

## 文档

- 工作流：[docs/WORKFLOW.md](docs/WORKFLOW.md)
- 架构：[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- QuantLab 技术说明：[QUANTLAB.md](QUANTLAB.md)
- 目录说明：[项目结构.md](项目结构.md)
- 预训练时序模型与动力学路线：[docs/FOUNDATION_DYNAMICS_ROADMAP.md](docs/FOUNDATION_DYNAMICS_ROADMAP.md)

## 重要提醒

本项目是研究与辅助决策工具，不是自动交易系统，也不构成投资建议。任何模型分、新闻分和 LLM 解读都需要结合市场环境、基本面、资金管理和个人风险承受能力判断。
