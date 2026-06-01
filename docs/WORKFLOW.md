# 工作流说明（测试前必读）

## 架构一览

```text
notebooks/01_quantlab_research_cockpit.ipynb   ← ★ 唯一完整主流程（§1→§8）
        │
        ├─ experiments/notebook_workflow.yaml   ← §1 自动保存参数
        ├─ experiments/my_portfolio.yaml        ← 持仓/关注
        │
        ▼
artifacts/scores/latest_scores.csv              ← Space 读取
artifacts/production_manifest.json
artifacts/models/current_model.pkl
artifacts/models/patchtst_bundle.pt

app.py（Hugging Face Space）                    ← 只读 artifacts + LLM 新闻
```

技术细节见 [ARCHITECTURE.md](./ARCHITECTURE.md)。

---

## 测试步骤（推荐顺序）

### 1. 环境

```bash
cd ashare-strategy-demo
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-quantlab.txt
jupyter lab notebooks/01_quantlab_research_cockpit.ipynb
```

### 2. Notebook 全流程

| 步骤 | 章节 | 检查点 |
|------|------|--------|
| 配置 | §1 | 打印 `workflow config saved` |
| 数据 | §2 | `dataset` 行数 > 0；有缓存时几秒内完成（见 `USE_PANEL_CACHE`） |
| 回测 | §4 | `wf_summary` 有输出 |
| 深度 | §6 | `RUN_PATCHTST=True` 时 `patch_result` 非空 |
| 对比 | §6b | leaderboard 表 |
| 发布 | §7 | `artifacts 已固化` |
| 推送 | §8 | 可选 `RUN_GIT_PUSH=True` |

建议：**Kernel → Restart and Run All**（首次耗时会较长）。

### 3. 本地自检

```bash
ls artifacts/scores/latest_scores.csv
ls artifacts/production_manifest.json
python -c "import pandas as pd; print(pd.read_csv('artifacts/scores/latest_scores.csv')['model_action'].value_counts())"
```

### 4. Space 验证

推送后打开 Space →「从 my_portfolio.yaml 填入」→ 一键分析 → 看「模型建议」与页脚「QuantLab 模型评分版本」。

---

## CLI（无 Jupyter 时）

需先跑过 notebook **§1**（生成 `notebook_workflow.yaml`），或：

```bash
python scripts/publish_to_space.py --ignore-yaml --pool 大池 --train-patchtst
```

| 命令 | 作用 |
|------|------|
| `publish_to_space.py` | 完整训练+融合 |
| `publish_to_space.py --refresh-only` | 只刷新分数 |
| `publish_to_space.py --download-only` | 只拉数据建缓存 |
| `publish_to_space.py --push` | git push |
| `update_latest_scores.py` | 同 `--refresh-only` |

---

## 配置文件

| 文件 | 谁写 | 用途 |
|------|------|------|
| `experiments/notebook_workflow.yaml` | notebook §1 | CLI/CI 复现参数 |
| `experiments/my_portfolio.yaml` | 你 | 持仓/关注列表 |
| `experiments/universe_large_pool.yaml` | 你 | 训练大池 |
| `experiments/mom_dormant_awakening.yaml` | 你 | 个人策略规则 |

---

## 已删除的冗余入口

不再使用：`local_workflow.py`、`train_experiment.py`、`train_local.sh`、`run_walk_forward.py`。  
避免与 notebook 双轨并行造成「改了 notebook 但 CLI 没同步」。
