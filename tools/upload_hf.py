#!/usr/bin/env python3
"""Upload a local Muse-Glimmer-1.5 release directory to Hugging Face Hub."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from huggingface_hub import HfApi
from huggingface_hub.errors import LocalTokenNotFoundError


def resolve_hf_token() -> str | None:
    """Resolve HF token from env, huggingface_hub cache, or standard git credential helper."""
    for var in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        if val := os.environ.get(var):
            return val
    try:
        proc = subprocess.run(
            ["git", "credential", "fill"],
            input="protocol=https\nhost=huggingface.co\n\n",
            text=True,
            capture_output=True,
            check=False,
            timeout=5,
        )
        if proc.returncode == 0:
            for line in proc.stdout.splitlines():
                if line.startswith("password=") and len(line) > 9:
                    return line[len("password="):]
    except Exception:
        pass
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", required=True, help="Target HF repo ID, e.g. satellitedown/Muse-Glimmer-1.5-30B-Abliterated-GGUF")
    ap.add_argument("--folder", type=Path, required=True, help="Local directory to upload")
    ap.add_argument("--message", default="Upload Muse-Glimmer-1.5-30B-Abliterated release", help="Commit message")
    ap.add_argument("--private", action="store_true")
    args = ap.parse_args()

    token = None
    api = HfApi()
    try:
        who = api.whoami()
    except LocalTokenNotFoundError:
        token = resolve_hf_token()
        if not token:
            print("ERROR: Not logged into Hugging Face. Run `uvx --from huggingface_hub hf auth login` or set HF_TOKEN.", file=sys.stderr)
            sys.exit(2)
        api = HfApi(token=token)
        who = api.whoami()

    print(f"Authenticated as: {who['name']}", flush=True)
    api.create_repo(repo_id=args.repo, repo_type="model", private=args.private, exist_ok=True)
    print(f"Uploading {args.folder} -> https://huggingface.co/{args.repo}", flush=True)
    url = api.upload_folder(
        folder_path=str(args.folder),
        repo_id=args.repo,
        repo_type="model",
        commit_message=args.message,
        ignore_patterns=[".cache/*", ".cache", "*.tmp", "*.part"],
    )
    print(f"Upload complete: {url}", flush=True)


if __name__ == "__main__":
    main()
