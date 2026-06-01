# scripts/

这些脚本是 notebook 工作流的补充。日常调试仍以 `notebooks/01_quantlab_research_cockpit.ipynb` 为主。

| 脚本 | 用途 |
| --- | --- |
| `publish_to_space.py` | CLI/CI 复现 notebook 配置，训练/刷新/发布 |
| `push_artifacts_to_hub.py` | 用 Hugging Face Hub API 上传推理包，含 pkl/pt 和远端校验 |
| `check_space_bundle.py` | 检查本地/远端推理包完整性 |
| `update_latest_scores.py` | 用已保存模型刷新 `latest_scores.csv` |
| `run_local_flow.sh` | 本地 shell 包装入口 |
| `hf_job_train.py` | Hugging Face Jobs 云端训练入口 |
| `setup_github_mirror.sh` | 一次性配置 GitHub remote |

## 常用命令

```bash
.venv/bin/python scripts/check_space_bundle.py
.venv/bin/python scripts/check_space_bundle.py --remote
.venv/bin/python scripts/publish_to_space.py --hub-upload
.venv/bin/python scripts/push_artifacts_to_hub.py
```

已移除的旧入口：`local_workflow.py`、`train_experiment.py`、`train_local.sh`、`run_walk_forward.py`。
