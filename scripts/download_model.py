#!/usr/bin/env python3
"""Download and SHA-256 verify Meta Muse Glimmer 1.5 NVFP4 + DFlash-2 checkpoints for mengine.

Defaults to the pinned Abliterated v2 checkpoint (`abliterated_nvfp4` in runtime-manifest.json).
Pass `--base` (or set `MENGINE_BASE_MODEL=1`) to select Meta's untouched base checkpoint instead.

Uses `huggingface_hub` when installed (supporting HF Xet fast downloads), or falls back to pure
Python stdlib parallel HTTP downloads with Range resume — zero third-party packages required.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPACE_MARGIN = 1 << 30


def validate_artifact(spec: dict, label: str, dir_key: str) -> dict:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", spec["repo_id"]):
        raise ValueError(f"Invalid {label} repo_id in runtime-manifest.json")
    if not re.fullmatch(r"[0-9a-f]{40}", spec["revision"]) or not spec["files"]:
        raise ValueError(f"runtime-manifest.json needs {label}'s 40-char commit SHA and file pins")
    for name in (spec[dir_key], *spec["files"]):
        rel = Path(name)
        if rel.is_absolute() or ".." in rel.parts or not rel.name:
            raise ValueError(f"Unsafe relative path in runtime-manifest.json: {name}")
    for name, pin in spec["files"].items():
        if not (re.fullmatch(r"[0-9a-f]{64}", pin["sha256"]) and isinstance(pin["size"], int)):
            raise ValueError(f"Invalid SHA-256/size pin for {name}")
    return spec


def load_manifest(path: Path, use_base: bool = False):
    raw = json.loads(path.read_text(encoding="utf-8"))
    model_key = "model" if use_base else raw.get("default_model", "model")
    if model_key not in raw:
        raise ValueError(f"Model entry '{model_key}' missing from {path}")
    model = validate_artifact(raw[model_key], model_key, "directory")
    dflash2 = validate_artifact(raw["dflash2"], "dflash2", "subdirectory") if "dflash2" in raw else None
    return model, dflash2


def human(size: int) -> str:
    if size >= 1e8:
        return f"{size / 1e9:.2f} GB"
    if size >= 1e6:
        return f"{size / 1e6:.1f} MB"
    return f"{size / 1e3:.0f} kB"


def file_digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_files(dest: Path, files: dict, names: list[str]) -> dict[str, str | None]:
    def one(name: str):
        p, pin = dest / name, files[name]
        if not p.exists():
            return "missing"
        if not p.is_file():
            return "not a regular file"
        sz = p.stat().st_size
        if sz != pin["size"]:
            return f"size {sz}, expected {pin['size']}"
        dig = file_digest(p)
        return None if dig == pin["sha256"] else f"SHA-256 {dig}, expected {pin['sha256']}"

    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as pool:
        return dict(zip(names, pool.map(one, names)))


def previous_directory(dest: Path) -> Path:
    stem = f"{dest.name}.previous-{time.strftime('%Y%m%d-%H%M%S')}"
    for i in range(1, 100):
        cand = dest.with_name(stem if i == 1 else f"{stem}-{i}")
        try:
            cand.mkdir()
            return cand
        except FileExistsError:
            continue
    raise ValueError(f"Could not create backup folder next to {dest}")


def set_aside(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    src.rename(dst)


def stdlib_download_file(repo_id: str, revision: str, filename: str, dest: Path, expected_size: int) -> None:
    url = f"https://huggingface.co/{repo_id}/resolve/{revision}/{filename}"
    out = dest / filename
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.name + ".part")
    existing = part.stat().st_size if part.exists() else 0
    if existing > expected_size:
        part.unlink()
        existing = 0

    headers = {"User-Agent": "mengine-downloader/1.0"}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"

    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as resp:
        mode = "ab" if (existing > 0 and resp.status == 206) else "wb"
        if mode == "wb":
            existing = 0
        done = existing
        t_last = time.monotonic()
        with part.open(mode) as f:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                now = time.monotonic()
                if now - t_last >= 5.0 and expected_size > 10_000_000:
                    print(f"  {filename}: {human(done)} / {human(expected_size)}", flush=True)
                    t_last = now
    part.rename(out)


def download_missing(spec: dict, dest: Path, missing: list[str]) -> None:
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=spec["repo_id"],
            revision=spec["revision"],
            local_dir=dest,
            allow_patterns=missing,
        )
        return
    except ImportError:
        pass

    print("huggingface_hub not installed; using stdlib parallel resumable HTTP downloader...", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [
            pool.submit(
                stdlib_download_file,
                spec["repo_id"],
                spec["revision"],
                name,
                dest,
                spec["files"][name]["size"],
            )
            for name in missing
        ]
        for fut in futs:
            fut.result()


def sync_artifact(spec: dict, dest: Path, label: str, verify_only: bool) -> None:
    files = spec["files"]
    print(f"{label}: {spec['repo_id']} @ {spec['revision']}\nFolder: {dest}", flush=True)

    if verify_only:
        if not dest.is_dir():
            raise ValueError(f"No {label.lower()} folder at {dest}")
        print(f"Verifying {len(files)} files ({human(sum(p['size'] for p in files.values()))})...", flush=True)
        res = check_files(dest, files, list(files))
        for k, v in res.items():
            print(f"  Verified: {k}" if v is None else f"  Mismatch: {k}: {v}", flush=True)
        bad = [k for k, v in res.items() if v]
        if bad:
            raise ValueError(f"{len(bad)} of {len(files)} files failed verification")
        print(f"{label} verified: {dest}", flush=True)
        return

    dest.mkdir(parents=True, exist_ok=True)
    fd = os.open(dest / ".mengine-download.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "r+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Another download into this folder is running; waiting for it...", flush=True)
            fcntl.flock(lock, fcntl.LOCK_EX)
        present = [n for n in files if (dest / n).exists() or (dest / n).is_symlink()]
        prev = None
        if present:
            print(f"Verifying {len(present)} existing files...", flush=True)
            res = check_files(dest, files, present)
            for k, v in res.items():
                if v:
                    print(f"  Mismatch: {k}: {v}", flush=True)
                    prev = prev or previous_directory(dest)
                    set_aside(dest / k, prev / k)
                    print(f"  Moved aside to {prev / k}", flush=True)
                else:
                    print(f"  Verified: {k}", flush=True)
        missing = [n for n in files if not (dest / n).exists()]
        if missing:
            needed = sum(files[n]["size"] for n in missing)
            free = shutil.disk_usage(dest).free
            if free < needed + SPACE_MARGIN:
                raise ValueError(f"Need {human(needed)} free in {dest}; only {human(free)} available")
            print(f"Downloading {len(missing)} file(s) ({human(needed)})...", flush=True)
            download_missing(spec, dest, missing)
            res = check_files(dest, files, missing)
            bad = [k for k, v in res.items() if v]
            for k, v in res.items():
                print(f"  Verified: {k}" if v is None else f"  Mismatch: {k}: {v}", flush=True)
            if bad:
                prev = prev or previous_directory(dest)
                for k in bad:
                    if (dest / k).exists():
                        set_aside(dest / k, prev / k)
                raise ValueError(f"{len(bad)} downloaded file(s) failed SHA-256 check (moved to {prev})")
    if prev:
        print(f"Replaced files kept in {prev}; delete once no longer needed.", flush=True)
    print(f"{label} ready: {dest}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Download and verify pinned Muse Glimmer 1.5 checkpoints.")
    ap.add_argument("--models-dir", type=Path, help="parent folder for checkpoints")
    ap.add_argument("--model-dir", type=Path, help="exact model directory")
    ap.add_argument("--dflash-dir", type=Path, help="exact DFlash-2 directory")
    ap.add_argument("--base", action="store_true", help="select untouched Meta base weights instead of Abliterated v2")
    ap.add_argument("--verify-only", action="store_true", help="only check SHA-256 pins")
    ap.add_argument("--skip-dflash", action="store_true", help="skip DFlash-2 drafter")
    ap.add_argument("--dflash-only", action="store_true", help="only sync DFlash-2 drafter")
    args = ap.parse_args()

    use_base = args.base or os.environ.get("MENGINE_BASE_MODEL", "") in ("1", "true", "yes", "TRUE", "YES")
    model, dflash2 = load_manifest(ROOT / "runtime-manifest.json", use_base=use_base)
    if args.model_dir:
        dest = args.model_dir
    elif args.models_dir:
        dest = args.models_dir / model["directory"]
    elif os.environ.get("MENGINE_MODEL_DIR"):
        dest = Path(os.environ["MENGINE_MODEL_DIR"])
    else:
        dest = ROOT / "models" / model["directory"]
    dest = dest.expanduser().absolute()

    if not args.dflash_only:
        sync_artifact(model, dest, "Model", args.verify_only)
    if dflash2 is not None and not args.skip_dflash:
        if args.dflash_dir:
            df_dest = args.dflash_dir
        elif os.environ.get("MENGINE_DFLASH_DIR"):
            df_dest = Path(os.environ["MENGINE_DFLASH_DIR"])
        else:
            df_dest = dest / dflash2["subdirectory"]
        sync_artifact(dflash2, df_dest.expanduser().absolute(), "DFlash2", args.verify_only)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("\nInterrupted; rerun to resume.")
    except Exception as e:
        sys.exit(f"Download failed: {e}")
