#!/usr/bin/env python3
"""把 Quant Lab 训练产物上传到 Hugging Face Space（供 GitHub Actions 等 CI 使用）。"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quantlab.space_bundle import (  # noqa: E402
    HUB_METADATA_PATHS,
    HUB_UPLOAD_PATHS,
    validate_inference_bundle,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="上传 artifacts 到 Hugging Face Space")
    parser.add_argument(
        "--repo-id",
        default=os.getenv("HF_SPACE_REPO_ID", "xeniafu/ashare-strategy-demo"),
        help="Space 仓库 ID，如 xeniafu/ashare-strategy-demo",
    )
    parser.add_argument(
        "--commit-message",
        default="",
        help="Hub 提交说明，默认自动生成",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from huggingface_hub import HfApi, get_token

    token = os.environ.get("HF_TOKEN", "").strip() or (get_token() or "").strip()
    if not token:
        print("错误：请设置环境变量 HF_TOKEN，或先运行 `hf auth login`。", file=sys.stderr)
        sys.exit(1)

    missing, _ = validate_inference_bundle()
    if missing:
        print("错误：推理包不完整，请先 notebook §7 训练导出：", file=sys.stderr)
        for rel in missing:
            print(f"  - {rel}", file=sys.stderr)
        sys.exit(1)

    api = HfApi(token=token)
    msg = args.commit_message or "Publish QuantLab inference bundle (models + config)"
    uploaded = []
    for rel in HUB_METADATA_PATHS + HUB_UPLOAD_PATHS:
        path = ROOT / rel
        if not path.is_file():
            print(f"跳过（不存在）: {rel}")
            continue
        api.upload_file(
            path_or_fileobj=str(path),
            path_in_repo=rel,
            repo_id=args.repo_id,
            repo_type="space",
            commit_message=msg,
        )
        uploaded.append(rel)
        print(f"✓ {rel}")

    if not uploaded:
        print("错误：没有可上传的文件，请先完成训练。", file=sys.stderr)
        sys.exit(1)

    remote_files = set(api.list_repo_files(args.repo_id, repo_type="space"))
    missing_remote = [rel for rel in uploaded if rel not in remote_files]
    if missing_remote:
        print("错误：以下文件本地存在但上传后仍未出现在 Space 仓库：", file=sys.stderr)
        for rel in missing_remote:
            print(f"  - {rel}", file=sys.stderr)
        print(
            "请检查 .gitignore 是否把推理包文件忽略；"
            "current_model.pkl / patchtst_bundle.pt 必须有明确例外。",
            file=sys.stderr,
        )
        sys.exit(1)

    print(f"已上传 {len(uploaded)} 个文件 → https://huggingface.co/spaces/{args.repo_id}")


if __name__ == "__main__":
    main()
