# 工作流说明：本地训练 → Space 在线预测

你的推荐日常工作流是：**用 Jupyter Notebook 训练和判断模型，用 Space 做线上分析和交互**。Notebook 保留所有中间图表、指标和调参记录；Space 只消费你确认过的推理包。

## 一句话架构

```text
本地 notebook 训练/调参/可视化
  → §7 导出推理包：模型 + 参数 + 特征列 + manifest + 大池评分
  → §8 / Hub API 上传到 Hugging Face Space
  → Space 保留原新闻 LLM / 推荐解读 LLM，并叠加 QuantLab 在线预测
```

Space 不训练模型；Space 会加载已上传的 `current_model.pkl`、可选 `patchtst_bundle.pt` 和 `notebook_workflow.yaml`。大池内标的直接读 `latest_scores.csv`，大池外标的走 `quantlab.online_scoring` 现场拉行情、构建特征、推理。

## 第一次准备

```bash
cd /Users/xf273/Documents/Codex/2026-05-29/files-mentioned-by-the-user-nbnfioulu/work/hf_space/ashare-strategy-demo
source .venv/bin/activate
hf auth login --force
.venv/bin/python scripts/check_space_bundle.py
```

`hf auth login --force` 需要 Hugging Face Write Token。若只在 GitHub Actions 上传，则把 token 放到 GitHub Secrets：

| Secret | 用途 |
| --- | --- |
| `HF_TOKEN` | 上传模型、配置、CSV 到 Hugging Face Space |
| `HF_SPACE_REPO_ID` | 可选，默认 `xeniafu/ashare-strategy-demo` |

## Notebook 主流程

打开：

```bash
jupyter lab notebooks/01_quantlab_research_cockpit.ipynb
```

按章节跑：

| 阶段 | 章节 | 检查点 |
| --- | --- | --- |
| 配置 | §1 | 股票池、日期、label、模型列表、个人策略、融合权重写入 `experiments/notebook_workflow.yaml` |
| 数据 | §2 | A 股行情下载/缓存，生成 panel dataset |
| 回测 | §3-§4 | walk-forward、Rank IC、top-k spread、回撤与成本 |
| 神经网络 | §5-§6 | PatchTST / 后续 foundation 模型可视化比较 |
| 导出 | §7 | 保存 `current_model.pkl`、`patchtst_bundle.pt`、`latest_scores.csv`、`production_manifest.json` |
| 发布 | §8 | `RUN_GIT_PUSH=True` 推小文件；`RUN_HUB_UPLOAD=True` 上传 pkl/pt |

建议每半个月或一个月更新一次：

```text
更新日期/股票池 → 重新跑 §2-§6 → 看指标 → 调权重 → §7 导出 → §8 上传 → 线上抽查
```

## 推理包清单

| 文件 | 用途 |
| --- | --- |
| `artifacts/models/current_model.pkl` | tabular 生产模型 |
| `artifacts/models/patchtst_bundle.pt` | PatchTST 权重；可选但建议上传 |
| `artifacts/models/feature_columns.json` | 在线推理特征列 |
| `experiments/notebook_workflow.yaml` | 训练/融合参数快照 |
| `experiments/mom_dormant_awakening.yaml` | 个人选股经验规则 |
| `artifacts/production_manifest.json` | 版本、日期、权重、推理模式 |
| `artifacts/scores/latest_scores.csv` | 大池预计算分数 |

检查本地：

```bash
.venv/bin/python scripts/check_space_bundle.py
```

检查 Space：

```bash
.venv/bin/python scripts/check_space_bundle.py --remote
```

## CLI 复现

Notebook 是主入口；CLI 用于无界面复现或 CI。

```bash
# 使用 notebook_workflow.yaml 复现训练并上传模型包
.venv/bin/python scripts/publish_to_space.py --hub-upload

# 忽略 yaml，用命令指定股票池
.venv/bin/python scripts/publish_to_space.py --ignore-yaml --pool 大池 --max-symbols 187 --train-patchtst --hub-upload

# 已完成 §7，只补传推理包
.venv/bin/python scripts/push_artifacts_to_hub.py
```

`--push` 会走 git push，适合你明确要把代码/小文件推到 Space 时使用。模型二进制必须走 Hub API 上传，不能只依赖普通 git push。

## GitHub Actions

GitHub Actions 的定位是“无 notebook 的定期再训练/备份发布”。成熟使用时建议：

1. GitHub → Actions → `Run Quant Lab Training`
2. 输入 `pool=大池`、`max_symbols=187`、`train_patchtst=true`
3. 确认 `push_to_hub=true`
4. 等待完成后打开 Space 日志，或运行：

```bash
.venv/bin/python scripts/check_space_bundle.py --remote
```

## Space 线上验证

发布后检查三件事：

1. 「环境诊断」里 `news_llm` 仍然可用或有规则回退。
2. 「环境诊断」里 `quantlab_inference.bundle_ok=true`。
3. 自选输入一只大池外股票，例如 `300329`，表格应显示 `使用模型分=是` 或明确说明模型分不可用原因。

## 常见问题

**Q：我感觉原来的线上 LLM 没了？**
A：QuantLab 和 LLM 是两条独立链路。检查 Space 的「环境诊断」：`news_llm` 对应新闻/推荐解读，`quantlab_inference` 对应本地量化模型。量化模型失败时，不应该影响 LLM；LLM 失败时，也不应该影响量化模型和技术面规则。

**Q：为什么某只股票仍是 NaN？**
A：先运行 `scripts/check_space_bundle.py --remote`。如果 bundle OK，再看 Space 日志中是否 AKShare 拉取失败、数据少于在线推理最小窗口，或输入日期超出可用行情。

**Q：为什么模型文件明明上传了，远端却没有？**
A：上传脚本会做远端校验。若失败，通常是 `.gitignore` 把 `current_model.pkl` / `patchtst_bundle.pt` 忽略了；当前项目已加例外。

**Q：个人选股经验会不会盖过模型？**
A：默认不会。它先作为 `aw_*` 特征进入训练；前台勾选后才按“个人策略分 60% + 已融合综合分 40%”重排，用于表达你的偏好。

## 不做的事

- Space 不做训练。
- LLM 不直接给买卖指令。
- 未通过 walk-forward/Rank IC 检查的神经网络结果不应提高生产权重。
- 不把 notebook 输出当成最终结果；最终以上传的 manifest 和推理包为准。
