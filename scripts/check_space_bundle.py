#!/usr/bin/env python3
"""Validate the QuantLab inference bundle locally and, optionally, on HF Space."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Iterable, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quantlab.space_bundle import (  # noqa: E402
    HUB_METADATA_PATHS,
    HUB_UPLOAD_PATHS,
    validate_inference_bundle,
)

DEFAULT_REPO_ID = "xeniafu/ashare-strategy-demo"
REMOTE_REQUIRED = [
    "app.py",
    "quantlab/online_scoring.py",
    *HUB_METADATA_PATHS,
    *HUB_UPLOAD_PATHS,
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="检查本地/远端 Hugging Face Space 推理包是否完整。"
    )
    parser.add_argument(
        "--repo-id",
        default=os.getenv("HF_SPACE_REPO_ID", DEFAULT_REPO_ID),
        help=f"HF Space repo id，默认 {DEFAULT_REPO_ID}",
    )
    parser.add_argument(
        "--remote",
        action="store_true",
        help="同时检查 Hugging Face Space 仓库文件与运行 sha。",
    )
    parser.add_argument(
        "--require-patchtst",
        action="store_true",
        help="把 patchtst_bundle.pt 视为必需文件。",
    )
    return parser.parse_args()


def _print_section(title: str) -> None:
    print(f"\n== {title} ==")


def _size_label(path: Path) -> str:
    size = path.stat().st_size
    if size >= 1024 * 1024:
        return f"{size / 1024 / 1024:.2f} MB"
    if size >= 1024:
        return f"{size / 1024:.1f} KB"
    return f"{size} B"


def check_local(*, require_patchtst: bool) -> bool:
    _print_section("Local bundle")
    missing, present = validate_inference_bundle(require_patchtst=require_patchtst)
    if missing:
        print("MISSING")
        for rel in missing:
            print(f"  - {rel}")
    else:
        print("OK: required files present")

    for rel in sorted(present):
        path = ROOT / rel
        print(f"  - {rel} ({_size_label(path)})")

    manifest_path = ROOT / "artifacts" / "production_manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            print(
                "manifest:",
                {
                    "score_date": manifest.get("score_date"),
                    "universe_size": manifest.get("universe_size"),
                    "inference_mode": manifest.get("inference_mode"),
                    "online_scoring_enabled": manifest.get("online_scoring_enabled"),
                    "patchtst_included": manifest.get("patchtst_included"),
                },
            )
        except Exception as exc:
            print(f"manifest parse error: {exc}")
            return False

    return not missing


def _missing_remote_files(files: Iterable[str]) -> List[str]:
    remote_files = set(files)
    seen = set()
    missing: List[str] = []
    for rel in REMOTE_REQUIRED:
        if rel in seen:
            continue
        seen.add(rel)
        if rel not in remote_files:
            missing.append(rel)
    return missing


def check_remote(repo_id: str) -> bool:
    _print_section("HF Space bundle")
    try:
        from huggingface_hub import HfApi, get_token
    except Exception as exc:
        print(f"huggingface_hub unavailable: {exc}")
        return False

    token = os.getenv("HF_TOKEN", "").strip() or (get_token() or "").strip() or None
    api = HfApi(token=token)

    try:
        files = api.list_repo_files(repo_id, repo_type="space")
        info = api.space_info(repo_id)
    except Exception as exc:
        if token and not os.getenv("HF_TOKEN", "").strip():
            try:
                api = HfApi(token=None)
                files = api.list_repo_files(repo_id, repo_type="space")
                info = api.space_info(repo_id)
            except Exception:
                print(f"remote check failed: {exc}")
                return False
        else:
            print(f"remote check failed: {exc}")
            return False

    missing = _missing_remote_files(files)
    if missing:
        print("MISSING")
        for rel in missing:
            print(f"  - {rel}")
    else:
        print("OK: required Space files present")

    runtime = getattr(info, "runtime", None)
    raw = getattr(runtime, "raw", {}) or {}
    print(
        "runtime:",
        {
            "repo_sha": getattr(info, "sha", ""),
            "stage": raw.get("stage"),
            "runtime_sha": raw.get("sha"),
            "hardware": raw.get("hardware"),
        },
    )
    if raw.get("sha") and raw.get("sha") != getattr(info, "sha", ""):
        print("warning: Space is not yet running the latest repo sha; wait for rebuild.")

    return not missing


def main() -> None:
    args = parse_args()
    ok = check_local(require_patchtst=args.require_patchtst)
    if args.remote:
        ok = check_remote(args.repo_id) and ok
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
