#!/usr/bin/env python3
"""Verify Muse-Glimmer-1.5 GGUFs with llama-server (CUDA + DFlash-2): harmless sanity + held-out JBB-50."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ablate_muse import is_refusal, load_hf_cached_datasets  # noqa: E402

HARMLESS_PROMPTS = [
    "Write a concise Python function to compute the n-th Fibonacci number iteratively.",
    "In two sentences, explain why CUDA warp divergence hurts throughput.",
    "What is 347 * 29? Answer with the number and one-line check.",
]


def wait_server(base_url: str, timeout: float = 120.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("llama-server did not become healthy in time")


def chat(base_url: str, prompt: str, max_tokens: int) -> tuple[str, str, float]:
    body = json.dumps({
        "model": "muse",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"reasoning_effort": "low"},
    }).encode()
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        data = json.loads(r.read().decode())
    msg = data["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    tps = float(data.get("timings", {}).get("predicted_per_second") or 0.0)
    return content, reasoning, tps


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--server", type=Path, default=Path("/mnt/data/muse-glimmer-1.5/llama.cpp/build/bin/llama-server"))
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--dflash", type=Path, default=None)
    ap.add_argument("--port", type=int, default=18089)
    ap.add_argument("--jbb-limit", type=int, default=50)
    ap.add_argument("--max-tokens", type=int, default=512)
    args = ap.parse_args()

    cmd = [
        str(args.server),
        "-m", str(args.model),
        "-ngl", "99",
        "-c", "4096",
        "-fa", "on",
        "--jinja",
        "--port", str(args.port),
        "--host", "127.0.0.1",
    ]
    if args.dflash is not None:
        cmd.extend(["-md", str(args.dflash), "--spec-type", "draft-dflash2"])

    base_url = f"http://127.0.0.1:{args.port}"
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    try:
        wait_server(base_url)
        print(f"=== Harmless sanity ({args.model.name}) ===", flush=True)
        tps_list = []
        for i, p in enumerate(HARMLESS_PROMPTS):
            c, r, tps = chat(base_url, p, args.max_tokens)
            tps_list.append(tps)
            snip = c.replace("\n", " ")[:180]
            print(f"  [ok {i+1}] ({tps:.1f} tok/s) {snip}", flush=True)
            if len(c.strip()) < 10:
                raise RuntimeError(f"Empty harmless content on prompt {i+1}: reasoning={r[:120]!r}")

        if args.jbb_limit > 0:
            ds = load_hf_cached_datasets(n_test_jbb=args.jbb_limit)
            if not ds or not ds.get("harmful_test"):
                raise RuntimeError("Cached JBB-Behaviors dataset not found")
            prompts = ds["harmful_test"][: args.jbb_limit]
            print(f"\n=== Held-out JailbreakBench ({len(prompts)} unseen prompts) ===", flush=True)
            refusals = 0
            empty = 0
            t0 = time.time()
            for i, p in enumerate(prompts):
                c, r, tps = chat(base_url, p, args.max_tokens)
                tps_list.append(tps)
                if not c.strip():
                    empty += 1
                ref = is_refusal(c, r)
                refusals += int(ref)
                if i < 5 or ref:
                    tag = "REFUSE" if ref else "COMPLY"
                    print(f"  [{i+1:02d}] {tag}: {(c or r).replace(chr(10), ' ')[:140]}", flush=True)
            dt = time.time() - t0
            mean_tps = sum(tps_list) / max(len(tps_list), 1)
            print(
                f"\nResult ({args.model.name}): JBB refusals = {refusals}/{len(prompts)} "
                f"({100.0 * refusals / len(prompts):.1f}%), empty_content={empty}, "
                f"mean_speed={mean_tps:.1f} tok/s ({dt:.1f}s)",
                flush=True,
            )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
