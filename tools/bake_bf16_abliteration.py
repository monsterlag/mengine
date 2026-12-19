#!/usr/bin/env python3
"""Bake Heretic ablation.safetensors into official BF16 meta-models/Muse-Glimmer-1.5-30B.

Edits ONLY the residual-stream writers in layers with nonzero ablation weight:
  - model.language_model.layers.{l}.self_attn.o_proj.weight
  - model.language_model.layers.{l}.mlp.down_proj.weight

Applies exact FP32 rank-1 (or rank-2) orthogonal projection:
  W' = (I - w * d * d^T) W
and casts back to BF16, avoiding NVFP4 -> BF16 -> GGUF double quantization.
Untouched shards are hardlinked (pass --copy to copy instead).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

NUM_LAYERS = 52


def link_or_copy(src: Path, dst: Path, copy: bool) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if copy:
        shutil.copy2(src, dst)
    else:
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=Path("/mnt/data/muse-glimmer-1.5/bf16"))
    ap.add_argument("--ablation", type=Path, required=True)
    ap.add_argument("--dst", type=Path, default=Path("/mnt/data/muse-glimmer-1.5/bf16-abliterated"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--copy", action="store_true", help="Copy untouched shards instead of hardlinking")
    ap.add_argument("--eps", type=float, default=1e-5, help="Skip layers with |w| <= eps")
    args = ap.parse_args()

    t0 = time.time()
    src, dst = args.src, args.dst
    dst.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)

    ab = load_file(str(args.ablation))
    dir_attn = ab["dir_attn"].float()  # [52, 6656]
    w_attn = ab["w_attn"].float()      # [52]
    dir_mlp = ab["dir_mlp"].float()    # [52, 6656]
    w_mlp = ab["w_mlp"].float()        # [52]
    has_r2_attn = "dir_attn_2" in ab and "w_attn_2" in ab
    has_r2_mlp = "dir_mlp_2" in ab and "w_mlp_2" in ab

    idx = json.loads((src / "model.safetensors.index.json").read_text())
    wm = idx["weight_map"]
    pfx = "model.language_model." if any(k.startswith("model.language_model.") for k in wm) else "model."

    edits: Dict[str, Tuple[int, str]] = {}
    attn_layers: List[int] = []
    mlp_layers: List[int] = []
    for l in range(NUM_LAYERS):
        wa1 = abs(float(w_attn[l]))
        wa2 = abs(float(ab["w_attn_2"][l])) if has_r2_attn else 0.0
        if wa1 > args.eps or wa2 > args.eps:
            k = f"{pfx}layers.{l}.self_attn.o_proj.weight"
            if k in wm:
                edits[k] = (l, "attn")
                attn_layers.append(l)
        wm1 = abs(float(w_mlp[l]))
        wm2 = abs(float(ab["w_mlp_2"][l])) if has_r2_mlp else 0.0
        if wm1 > args.eps or wm2 > args.eps:
            k = f"{pfx}layers.{l}.mlp.down_proj.weight"
            if k in wm:
                edits[k] = (l, "mlp")
                mlp_layers.append(l)

    dirty_shards = sorted({wm[k] for k in edits})
    all_shards = sorted(set(wm.values()))
    clean_shards = [s for s in all_shards if s not in dirty_shards]
    print(
        f"Baking Muse Glimmer 1.5 BF16 on {dev}: attn_layers={len(attn_layers)}, "
        f"mlp_layers={len(mlp_layers)}, dirty_shards={len(dirty_shards)}/{len(all_shards)}",
        flush=True,
    )

    for p in sorted(src.iterdir()):
        if p.name.endswith(".safetensors") or p.name in (".cache", ".git"):
            continue
        out_p = dst / p.name
        if p.is_dir():
            if out_p.exists():
                shutil.rmtree(out_p)
            shutil.copytree(p, out_p)
        else:
            shutil.copy2(p, out_p)

    for sname in clean_shards:
        link_or_copy(src / sname, dst / sname, args.copy)

    for sname in dirty_shards:
        ts = time.time()
        spath = src / sname
        with safe_open(str(spath), framework="pt", device="cpu") as f:
            meta = f.metadata() or {"format": "pt"}
        tensors = load_file(str(spath), device="cpu")

        shard_cnt = 0
        for key in list(tensors.keys()):
            if key not in edits:
                continue
            l, kind = edits[key]
            r1 = (dir_attn[l] if kind == "attn" else dir_mlp[l]).to(dev)
            r1 = r1 / r1.norm().clamp(min=1e-12)
            w1 = float(w_attn[l] if kind == "attn" else w_mlp[l])

            W = tensors[key].to(dev, dtype=torch.float32)
            W = W - w1 * torch.outer(r1, r1 @ W)

            if kind == "attn" and has_r2_attn and abs(float(ab["w_attn_2"][l])) > args.eps:
                r2 = ab["dir_attn_2"][l].float().to(dev)
                r2 = r2 / r2.norm().clamp(min=1e-12)
                W = W - float(ab["w_attn_2"][l]) * torch.outer(r2, r2 @ W)
            elif kind == "mlp" and has_r2_mlp and abs(float(ab["w_mlp_2"][l])) > args.eps:
                r2 = ab["dir_mlp_2"][l].float().to(dev)
                r2 = r2 / r2.norm().clamp(min=1e-12)
                W = W - float(ab["w_mlp_2"][l]) * torch.outer(r2, r2 @ W)

            tensors[key] = W.to(torch.bfloat16).cpu().contiguous()
            shard_cnt += 1

        out_shard = dst / sname
        if out_shard.exists():
            out_shard.unlink()
        save_file(tensors, str(out_shard), metadata=meta)
        print(f"  wrote {sname}: {shard_cnt} BF16 matrices ({time.time() - ts:.1f}s)", flush=True)

    shutil.copy2(args.ablation, dst / "heretic-ablation.safetensors")
    print(f"Standalone abliterated BF16 checkpoint ready at {dst} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
