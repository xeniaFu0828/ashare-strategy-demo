# 工作流说明（本地训练 → Space 在线预测）

## 你的目标（架构）

```text
本地 notebook §1–§7
  训练 tabular + PatchTST，调好 fusion / 特征开关
  写入：模型权重 + notebook_workflow.yaml + manifest
        ↓
§8 发布「推理包」到 Hugging Face Space
  ① git push   → 代码 + 配置 YAML/JSON + 大池 CSV（快查）
  ② Hub API   → current_model.pkl + patchtst_bundle.pt（不能 git push）
        ↓
Space app.py
  任意输入股票 → online_scoring 拉行情 → 用已上传模型+配置现场打分
  大池已有行 → 直接读 latest_scores.csv（更快）
```

**Space 不训练**，只加载你上传的模型与 `experiments/notebook_workflow.yaml` 里的参数。

---

## 推理包清单（§7 后应全部存在）

| 文件 | 作用 |
|------|------|
| `artifacts/models/current_model.pkl` | Tabular 模型（Hub 上传） |
| `artifacts/models/patchtst_bundle.pt` | PatchTST 权重（Hub 上传） |
| `artifacts/models/feature_columns.json` | 特征列 |
| `experiments/notebook_workflow.yaml` | §1 保存的训练/融合参数 |
| `experiments/sector_map.yaml` | 行业标签 |
| `experiments/mom_dormant_awakening.yaml` | 唤醒规则特征 |
| `artifacts/production_manifest.json` | 版本说明 + 参数快照 |
| `artifacts/scores/latest_scores.csv` | 大池预计算分（可选加速） |

检查：

```bash
python3 -c "from quantlab.space_bundle import validate_inference_bundle; print(validate_inference_bundle())"
```

---

## Notebook 步骤（推荐）

| 步骤 | 章节 | 说明 |
|------|------|------|
| 配置 | §1 | `persist_notebook_config` → 生成 `notebook_workflow.yaml` |
| 数据 | §2 | `USE_PANEL_CACHE=True` 有缓存时很快 |
| 训练 | §4–§6 | walk-forward + PatchTST |
| 导出 | §7 | `finalize_publish_from_notebook` → 保存 pkl/pt/manifest |
| 发布 | §8 | `RUN_GIT_PUSH=True` **且** `RUN_HUB_UPLOAD=True` |

§8 会调用 `push_artifacts_to_space(git_push=..., hub_upload=...)`，缺文件会直接报错。

---

## 终端发布（无 Jupyter）

```bash
# 需已存在 experiments/notebook_workflow.yaml（先跑过 notebook §1）
export HF_TOKEN=你的Write令牌

# 完整训练 + 发布（或 --refresh-only 只刷新分数）
python3 scripts/publish_to_space.py --push --hub-upload

# 仅上传推理包（§7 已跑过）
python3 scripts/push_artifacts_to_hub.py
```

`git push` 前若远程有新提交：`git stash -u` → `git pull --rebase origin main` → `git push origin main` → `git stash pop`

---

## 常见问题

**Q：随意输入股票仍是 NaN？**  
A：① `8d0ad3b` 及之后的 `quantlab/online_scoring.py` 等代码是否已 `git push`；② `push_artifacts_to_hub.py` 是否上传了 pkl/pt；③ Space 重建是否完成（看 Logs）。

**Q：为什么不能只 git push 模型？**  
A：HF Space 拒绝 git 里的二进制 `.pt`，必须用 Hub API（§8 `RUN_HUB_UPLOAD` 或 `push_artifacts_to_hub.py`）。

**Q：CSV 和大池的关系？**  
A：CSV 是训练池的批量结果；不在池里的股票走在线推理，用的仍是同一套 pkl/pt + yaml 配置。

---

## 已删除的冗余入口

`local_workflow.py`、`train_experiment.py`、`train_local.sh`、`run_walk_forward.py` — 统一用 notebook §1–§8。
