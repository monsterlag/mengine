#!/usr/bin/env python3
"""Bake oblique low-rank edits (L{l}_{attn|mlp}_{U|V}) into BF16 or NVFP4 Muse-Glimmer-1.5.

Applies exact weight update:
  W' = W - U @ V^T
on ONLY the edited residual-stream writers (`self_attn.o_proj` and/or `mlp.down_proj`),
hardlinking every untouched shard byte-identically.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bake_nvfp4_abliteration import (  # noqa: E402
    E2M1_CODES,
    E2M1_LEVELS,
    E2M1_LUT,
    dequant_nvfp4,
    quant_nvfp4_proj_preserve,
)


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


def quant_nvfp4_rtn(
    W_target: torch.Tensor,
    orig_s1_fp8: torch.Tensor,
    orig_s2: torch.Tensor,
    levels: torch.Tensor,
    level_codes: torch.Tensor,
    mids: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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
    cidx = torch.bucketize(W_target * inv, mids)
    W_q = levels[cidx] * eff
    nib = level_codes[cidx].reshape(N, K // 2, 2)
    w_u8 = nib[..., 0] | (nib[..., 1] << 4)
    return w_u8, s1_fp8, s2, W_q


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["bf16", "nvfp4"], required=True)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--edits", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--copy", action="store_true")
    ap.add_argument("--rtn", action="store_true", help="Use plain RTN instead of Lagrangian dual ascent for NVFP4")
    args = ap.parse_args()

    t0 = time.time()
    src, dst = args.src, args.dst
    dst.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)

    ed_tensors = load_file(str(args.edits))
    pairs = sorted({(int(k.split("_")[0][1:]), "_".join(k.split("_")[1:-1])) for k in ed_tensors})

    idx = json.loads((src / "model.safetensors.index.json").read_text())
    wm = idx["weight_map"]
    pfx = "model.language_model." if any(k.startswith("model.language_model.") for k in wm) else "model."

    tensor_edits: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    for l, kind in pairs:
        U = ed_tensors[f"L{l}_{kind}_U"].float()  # [6656, R]
        V = ed_tensors[f"L{l}_{kind}_V"].float()  # [K, R]
        if kind == "attn":
            key = f"{pfx}layers.{l}.self_attn.o_proj.weight"
        elif kind == "mlp":
            key = f"{pfx}layers.{l}.mlp.down_proj.weight"
        else:
            raise ValueError(f"Unsupported oblique target kind: {kind}")
        if key not in wm:
            raise KeyError(f"Missing weight key in checkpoint: {key}")
        tensor_edits[key] = (U, V)

    dirty_shards = sorted({wm[k] for k in tensor_edits})
    all_shards = sorted(set(wm.values()))
    clean_shards = [s for s in all_shards if s not in dirty_shards]
    print(
        f"Baking {args.mode.upper()} oblique ({len(tensor_edits)} matrices, "
        f"dirty_shards={len(dirty_shards)}/{len(all_shards)}) on {dev}",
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

    lut = E2M1_LUT.to(dev)
    levels = E2M1_LEVELS.to(dev)
    level_codes = E2M1_CODES.to(dev)
    mids = 0.5 * (levels[:-1] + levels[1:])

    rel_dw_sum = 0.0
    rel_q_sum = 0.0
    n_done = 0

    for sname in dirty_shards:
        ts = time.time()
        spath = src / sname
        with safe_open(str(spath), framework="pt", device="cpu") as f:
            meta = f.metadata() or {"format": "pt"}
        tensors = load_file(str(spath), device="cpu")

        cnt = 0
        for key in list(tensors.keys()):
            if key not in tensor_edits:
                continue
            U, V = tensor_edits[key]
            U_d = U.to(dev)
            V_d = V.to(dev)
            delta = U_d @ V_d.T  # [6656, K]

            if args.mode == "bf16":
                W = tensors[key].to(dev, dtype=torch.float32)
                W_tgt = W - delta
                rel_dw = float(delta.norm().item() / W.norm().clamp(min=1e-12).item())
                tensors[key] = W_tgt.to(torch.bfloat16).cpu().contiguous()
            else:
                base = key[: -len(".weight")]
                k_s1 = base + ".weight_scale"
                k_s2 = base + ".weight_scale_2"
                w_u8 = tensors[key].to(dev)
                s1 = tensors[k_s1].to(dev)
                s2 = tensors[k_s2].to(dev)
                W = dequant_nvfp4(w_u8, s1, s2, lut)
                W_tgt = W - delta
                rel_dw = float(delta.norm().item() / W.norm().clamp(min=1e-12).item())
                if args.rtn:
                    w_q, s1_q, s2_q, W_rec = quant_nvfp4_rtn(W_tgt, s1, s2, levels, level_codes, mids)
                else:
                    # Preserve dominant left singular vector u0 of U @ V^T via Lagrangian dual ascent
                    u0 = U_d[:, 0]
                    r = u0 / u0.norm().clamp(min=1e-12)
                    w_q, s1_q, s2_q, W_rec = quant_nvfp4_proj_preserve(
                        W_tgt, s1, s2, r, levels, level_codes, mids
                    )
                rel_q = float((W_rec - W_tgt).norm().item() / W_tgt.norm().clamp(min=1e-12).item())
                rel_q_sum += rel_q
                tensors[key] = w_q.cpu().contiguous()
                tensors[k_s1] = s1_q.cpu().contiguous()
                tensors[k_s2] = s2_q.cpu().contiguous()

            rel_dw_sum += rel_dw
            cnt += 1
            n_done += 1

        out_shard = dst / sname
        if out_shard.exists():
            out_shard.unlink()
        save_file(tensors, str(out_shard), metadata=meta)
        print(f"  wrote {sname}: {cnt} matrices ({time.time() - ts:.1f}s)", flush=True)

    shutil.copy2(args.edits, dst / "oblique-ablation.safetensors")
    extra = f", mean nvfp4_err={100*rel_q_sum/n_done:.3f}%" if args.mode == "nvfp4" and n_done else ""
    print(
        f"Done ({n_done} matrices, mean rel_dW={100*rel_dw_sum/max(n_done,1):.3f}%{extra}) "
        f"-> {dst} in {time.time() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
