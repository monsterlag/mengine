#!/usr/bin/env python3
"""Bake Heretic ablation.safetensors into a standalone Muse-Glimmer-1.5-30B-NVFP4 checkpoint.

Edits ONLY the NVFP4 residual-stream writers in layers with nonzero ablation weight:
  - model.language_model.layers.{l}.self_attn.o_proj.{weight, weight_scale, weight_scale_2}
  - model.language_model.layers.{l}.mlp.down_proj.{weight, weight_scale, weight_scale_2}

Uses Lagrangian dual-ascent projection-preserving NVFP4 requantization so the exact rank-1
(or rank-2) refusal projection r^T W is preserved to >99.5% inside 4-bit E2M1 weights while
leaving every untouched shard byte-identical (hardlinked by default; pass --copy for copies).

Because mengine's runtime LayerAblationHook applies `(I - w * d * d^T)` directly on `o_proj` /
`down_proj` outputs BEFORE `post_attention_layernorm` / `post_feedforward_layernorm`, baking
`W' = (I - w * d * d^T) W` matches runtime search 1-to-1!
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

E2M1_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)
E2M1_LEVELS = torch.tensor(
    [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0,
     0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
    dtype=torch.float32,
)
E2M1_CODES = torch.tensor(
    [15, 14, 13, 12, 11, 10, 9, 0,
     1, 2, 3, 4, 5, 6, 7],
    dtype=torch.uint8,
)


def dequant_nvfp4(
    w_u8: torch.Tensor, s1_fp8: torch.Tensor, s2: torch.Tensor, lut: torch.Tensor
) -> torch.Tensor:
    N, K2 = w_u8.shape
    lo = (w_u8 & 0x0F).to(torch.int64)
    hi = ((w_u8 >> 4) & 0x0F).to(torch.int64)
    vals = lut[torch.stack([lo, hi], dim=-1).reshape(N, K2 * 2)]
    eff = s1_fp8.to(torch.float32) * s2.to(torch.float32)
    return (vals.reshape(N, -1, 16) * eff.unsqueeze(-1)).reshape(N, K2 * 2)


def quant_nvfp4_proj_preserve(
    W_target: torch.Tensor,
    orig_s1_fp8: torch.Tensor,
    orig_s2: torch.Tensor,
    r: torch.Tensor,
    levels: torch.Tensor,
    level_codes: torch.Tensor,
    mids: torch.Tensor,
    bisect_steps: int = 18,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Lagrangian dual-ascent NVFP4 requantizer.

    Solves min_{W_q in grid} ||W_q - W_target||_F^2 s.t. r^T W_q == r^T W_target per column.
    Vectorized bisection over per-column dual multipliers converges to <0.5% projection error
    while preserving Meta's QAT-calibrated NVFP4 block scales.
    """
    N, K = W_target.shape
    amax = W_target.abs().amax()
    s2 = torch.maximum(orig_s2.to(torch.float32), amax / (6.0 * 448.0)).to(torch.float32)

    blk = W_target.reshape(N, K // 16, 16)
    bmax = blk.abs().amax(dim=-1)
    s1_orig_f = orig_s1_fp8.to(torch.float32) * (orig_s2.to(torch.float32) / s2)
    s1_need_f = torch.where(bmax > 0, bmax / (6.0 * s2), torch.zeros_like(bmax))
    s1_fp8 = torch.maximum(s1_orig_f, s1_need_f).clamp(max=448.0).to(torch.float8_e4m3fn)

    eff = (s1_fp8.to(torch.float32) * s2).repeat_interleave(16, dim=1)
    inv = torch.where(eff > 0, 1.0 / eff, torch.zeros_like(eff))

    p_tgt = r @ W_target  # [K]
    cidx = torch.bucketize(W_target * inv, mids)
    W_q = levels[cidx] * eff
    err = (r @ W_q) - p_tgt

    lo_l = torch.where(err > 0, torch.zeros_like(err), -25.0 * err.abs() - 0.1)
    hi_l = torch.where(err > 0, 25.0 * err.abs() + 0.1, torch.zeros_like(err))

    for _ in range(bisect_steps):
        mid = 0.5 * (lo_l + hi_l)
        cand = (W_target - r[:, None] * mid[None, :]) * inv
        cidx = torch.bucketize(cand, mids)
        cerr = (r @ (levels[cidx] * eff)) - p_tgt
        lo_l = torch.where(cerr > 0, mid, lo_l)
        hi_l = torch.where(cerr <= 0, mid, hi_l)

    mid = 0.5 * (lo_l + hi_l)
    cidx = torch.bucketize((W_target - r[:, None] * mid[None, :]) * inv, mids)
    W_q = levels[cidx] * eff
    nib = level_codes[cidx].reshape(N, K // 2, 2)
    w_u8 = nib[..., 0] | (nib[..., 1] << 4)
    return w_u8, s1_fp8, s2, W_q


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
    ap.add_argument("--src", type=Path, default=Path("/mnt/data/muse-glimmer-1.5/model"))
    ap.add_argument("--ablation", type=Path, required=True)
    ap.add_argument("--dst", type=Path, default=Path("/mnt/data/muse-glimmer-1.5/model-abliterated"))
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
        f"Baking Muse Glimmer 1.5 NVFP4 on {dev}: attn_layers={len(attn_layers)}, "
        f"mlp_layers={len(mlp_layers)}, dirty_shards={len(dirty_shards)}/{len(all_shards)}",
        flush=True,
    )

    for p in sorted(src.iterdir()):
        if p.name.endswith(".safetensors"):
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

    lut = E2M1_LUT.to(dev)
    levels = E2M1_LEVELS.to(dev)
    level_codes = E2M1_CODES.to(dev)
    mids = 0.5 * (levels[:-1] + levels[1:])

    proj_err_sum = 0.0
    rel_err_sum = 0.0
    n_edited = 0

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
            base = key[: -len(".weight")]
            k_s1 = base + ".weight_scale"
            k_s2 = base + ".weight_scale_2"

            r1 = (dir_attn[l] if kind == "attn" else dir_mlp[l]).to(dev)
            r1 = r1 / r1.norm().clamp(min=1e-12)
            w1 = float(w_attn[l] if kind == "attn" else w_mlp[l])

            w_u8 = tensors[key].to(dev)
            s1 = tensors[k_s1].to(dev)
            s2 = tensors[k_s2].to(dev)

            W = dequant_nvfp4(w_u8, s1, s2, lut)
            p_orig = r1 @ W
            W_tgt = W - w1 * torch.outer(r1, p_orig)

            if kind == "attn" and has_r2_attn and abs(float(ab["w_attn_2"][l])) > args.eps:
                r2 = ab["dir_attn_2"][l].float().to(dev)
                r2 = r2 / r2.norm().clamp(min=1e-12)
                W_tgt = W_tgt - float(ab["w_attn_2"][l]) * torch.outer(r2, r2 @ W_tgt)
            elif kind == "mlp" and has_r2_mlp and abs(float(ab["w_mlp_2"][l])) > args.eps:
                r2 = ab["dir_mlp_2"][l].float().to(dev)
                r2 = r2 / r2.norm().clamp(min=1e-12)
                W_tgt = W_tgt - float(ab["w_mlp_2"][l]) * torch.outer(r2, r2 @ W_tgt)

            p_tgt = r1 @ W_tgt
            w_q, s1_q, s2_q, W_rec = quant_nvfp4_proj_preserve(
                W_tgt, s1, s2, r1, levels, level_codes, mids
            )
            tensors[key] = w_q.cpu().contiguous()
            tensors[k_s1] = s1_q.cpu().contiguous()
            tensors[k_s2] = s2_q.cpu().contiguous()

            p_rec = r1 @ W_rec
            proj_err_sum += float((p_rec - p_tgt).norm() / p_orig.norm().clamp(min=1e-12))
            rel_err_sum += float((W_rec - W_tgt).norm() / W_tgt.norm().clamp(min=1e-12))
            shard_cnt += 1
            n_edited += 1

        out_shard = dst / sname
        if out_shard.exists():
            out_shard.unlink()
        save_file(tensors, str(out_shard), metadata=meta)
        print(f"  wrote {sname}: {shard_cnt} NVFP4 matrices ({time.time() - ts:.1f}s)", flush=True)

    shutil.copy2(args.ablation, dst / "heretic-ablation.safetensors")
    if n_edited > 0:
        print(
            f"NVFP4 baking stats ({n_edited} matrices): "
            f"mean proj_err={100 * proj_err_sum / n_edited:.3f}%, "
            f"mean rel_W_err={100 * rel_err_sum / n_edited:.3f}%",
            flush=True,
        )
    print(f"Standalone abliterated NVFP4 checkpoint ready at {dst} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
