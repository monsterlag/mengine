#!/usr/bin/env python3
"""Exact FP32-dequantized PyTorch reference verifier for mengine (Target 52L + DFlash-2 5L).

Streams Meta's official NVFP4 safetensors checkpoints layer-by-layer on CUDA (or CPU),
dequantizes every NVFP4 tensor to FP32/BF16 using exact E2M1 + E4M3 + FP32 scale_2 math,
and compares target logits, DFlash-2 taps, unary top-K candidates, and CandidateSelector
drafts against `mengine-profile --dump-tokens`.

Usage:
  uv run --python 3.12 --with torch --with safetensors \
      python tools/verify_pytorch_ref.py \
      --model-dir /mnt/data/muse-glimmer-1.5/model \
      --dflash-dir /mnt/data/muse-glimmer-1.5/dflash2 \
      --mengine-profile ./build/apps/mengine-profile
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from safetensors import safe_open

# E2M1 FP4 lookup table (nibble 0..15)
FP4_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


class SafetensorsStore:
    def __init__(self, model_dir: Path, device: torch.device):
        self.model_dir = model_dir
        self.device = device
        idx_path = model_dir / "model.safetensors.index.json"
        if idx_path.exists():
            self.weight_map: Dict[str, str] = json.loads(idx_path.read_text())["weight_map"]
        else:
            single = model_dir / "model.safetensors"
            with safe_open(str(single), framework="pt", device="cpu") as f:
                self.weight_map = {k: "model.safetensors" for k in f.keys()}
        self._handles: Dict[str, object] = {}

    def _open(self, fname: str):
        h = self._handles.get(fname)
        if h is None:
            h = safe_open(str(self.model_dir / fname), framework="pt", device="cpu")
            self._handles[fname] = h
        return h

    def has(self, key: str) -> bool:
        return key in self.weight_map

    def get(self, key: str, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        fname = self.weight_map[key]
        t = self._open(fname).get_tensor(key)
        if dtype is not None:
            t = t.to(dtype)
        return t.to(self.device)

    def dequant_nvfp4(self, prefix: str, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Dequantizes NVFP4 weight `prefix` to [N, K] on `self.device`."""
        w_key = f"{prefix}.weight"
        s_key = f"{prefix}.weight_scale"
        s2_key = f"{prefix}.weight_scale_2"
        if not self.has(s_key):
            return self.get(w_key, dtype=out_dtype)

        packed = self.get(w_key)  # [N, K//2] uint8
        scale = self.get(s_key).to(torch.float32)  # [N, K//16] float8_e4m3fn -> fp32
        scale2 = self.get(s2_key).to(torch.float32)  # scalar fp32
        lut = FP4_LUT.to(self.device)

        lo = lut[(packed & 0x0F).to(torch.int64)]
        hi = lut[((packed >> 4) & 0x0F).to(torch.int64)]
        n, half_k = packed.shape
        vals = torch.stack([lo, hi], dim=-1).reshape(n, half_k * 2)  # [N, K]
        vals = vals.view(n, half_k * 2 // 16, 16) * (scale * scale2).unsqueeze(-1)
        return vals.reshape(n, half_k * 2).to(out_dtype)


def rmsnorm(x: torch.Tensor, weight: Optional[torch.Tensor], eps: float, centered: bool = False) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = xf * inv
    if weight is not None:
        w = weight.float()
        if centered:
            w = w + 1.0
        y = y * w
    return y.to(x.dtype)


def apply_rope_neox(x: torch.Tensor, positions: torch.Tensor, theta: float = 500000.0) -> torch.Tensor:
    """x: [T, H, D] -> Neox half-split RoPE."""
    D = x.shape[-1]
    half = D // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, D, 2, device=x.device, dtype=torch.float32) / D))
    angles = positions.float()[:, None] * inv_freq[None, :]  # [T, D/2]
    cos = torch.cos(angles)[:, None, :]
    sin = torch.sin(angles)[:, None, :]
    xf = x.float()
    x1, x2 = xf[..., :half], xf[..., half:]
    out = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
    return out.to(x.dtype)


def run_target_reference(
    model_dir: Path, tokens: List[int], device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
    cfg = json.loads((model_dir / "config.json").read_text())["text_config"]
    store = SafetensorsStore(model_dir, device)

    T = len(tokens)
    tok_t = torch.tensor(tokens, dtype=torch.long, device=device)
    pos = torch.arange(T, dtype=torch.long, device=device)
    n_layers = int(cfg["num_hidden_layers"])
    n_q = int(cfg["num_attention_heads"])
    n_kv = int(cfg["num_key_value_heads"])
    head_dim = int(cfg["head_dim"])
    gqa = n_q // n_kv
    rms_eps = float(cfg["rms_norm_eps"])
    post_eps = float(cfg["post_norm_eps"])
    qk_scale = float(cfg["qk_scale_factor"])
    rope_theta = float(cfg["rope_parameters"]["rope_theta"])
    out_mult = float(cfg["output_multiplier"])
    softcap = float(cfg["final_logit_softcapping"])
    layer_types = cfg["layer_types"]
    swa_win = int(cfg["sliding_window"])
    tap_layers = {1, 13, 25, 37, 49}

    # 1. Embed + weightless embed_norm
    emb_w = store.dequant_nvfp4("model.language_model.embed_tokens", torch.bfloat16)
    h = emb_w[tok_t]
    del emb_w
    h = rmsnorm(h, None, rms_eps, centered=False)

    taps: List[torch.Tensor] = []
    for l in range(n_layers):
        if l in tap_layers:
            taps.append(h.clone())
        pfx = f"model.language_model.layers.{l}"

        in_w = store.get(f"{pfx}.input_layernorm.weight")
        xn = rmsnorm(h, in_w, rms_eps, centered=True)

        wq = store.dequant_nvfp4(f"{pfx}.self_attn.q_proj", torch.bfloat16)
        wk = store.dequant_nvfp4(f"{pfx}.self_attn.k_proj", torch.bfloat16)
        wv = store.dequant_nvfp4(f"{pfx}.self_attn.v_proj", torch.bfloat16)
        wg = store.dequant_nvfp4(f"{pfx}.self_attn.gate_proj", torch.bfloat16)

        q = F.linear(xn, wq).view(T, n_q, head_dim)
        k = F.linear(xn, wk).view(T, n_kv, head_dim)
        v = F.linear(xn, wv).view(T, n_kv, head_dim)
        gate = F.linear(xn, wg)
        del wq, wk, wv, wg

        q = (rmsnorm(q, None, rms_eps, centered=False).float() * qk_scale).to(torch.bfloat16)
        k = rmsnorm(k, None, rms_eps, centered=False)

        is_local = layer_types[l] == "sliding_attention"
        if is_local:
            q = apply_rope_neox(q, pos, rope_theta)
            k = apply_rope_neox(k, pos, rope_theta)

        # Attention [n_q, T, head_dim]
        qh = q.transpose(0, 1).float()  # [32, T, 128]
        kh = k.transpose(0, 1).repeat_interleave(gqa, dim=0).float()
        vh = v.transpose(0, 1).repeat_interleave(gqa, dim=0).float()
        scores = torch.matmul(qh, kh.transpose(-1, -2)) * (head_dim**-0.5)

        i_idx = torch.arange(T, device=device)[:, None]
        j_idx = torch.arange(T, device=device)[None, :]
        mask = j_idx > i_idx
        if is_local:
            mask = mask | ((i_idx - j_idx) >= swa_win)
        scores = scores.masked_fill(mask[None, :, :], float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        attn_out = torch.matmul(probs, vh).transpose(0, 1).reshape(T, n_q * head_dim)
        attn_out = (attn_out * torch.sigmoid(gate.float())).to(torch.bfloat16)

        wo = store.dequant_nvfp4(f"{pfx}.self_attn.o_proj", torch.bfloat16)
        sub = F.linear(attn_out, wo)
        del wo
        post_aw = store.get(f"{pfx}.post_attention_layernorm.weight")
        h = (h.float() + rmsnorm(sub, post_aw, post_eps, centered=True).float()).to(torch.bfloat16)

        pre_fw = store.get(f"{pfx}.pre_feedforward_layernorm.weight")
        xn = rmsnorm(h, pre_fw, rms_eps, centered=True)
        wgate = store.dequant_nvfp4(f"{pfx}.mlp.gate_proj", torch.bfloat16)
        wup = store.dequant_nvfp4(f"{pfx}.mlp.up_proj", torch.bfloat16)
        mid = (F.silu(F.linear(xn, wgate).float()) * F.linear(xn, wup).float()).to(torch.bfloat16)
        del wgate, wup
        wdown = store.dequant_nvfp4(f"{pfx}.mlp.down_proj", torch.bfloat16)
        sub = F.linear(mid, wdown)
        del wdown
        post_fw = store.get(f"{pfx}.post_feedforward_layernorm.weight")
        h = (h.float() + rmsnorm(sub, post_fw, post_eps, centered=True).float()).to(torch.bfloat16)

    last_res = h[-1].clone()
    final_w = store.get("model.language_model.norm.weight")
    hn = rmsnorm(h[-1:], final_w, rms_eps, centered=False)
    w_lm = store.dequant_nvfp4("lm_head", torch.bfloat16)
    logits = F.linear(hn, w_lm).float().squeeze(0)
    del w_lm
    logits = softcap * torch.tanh((logits * out_mult) / softcap)
    return logits, last_res, taps


def dflash_grouped_conv(x: torch.Tensor, delta: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
    """x: [B, H], delta: [B, 2, 416], base: [2, H] -> [B, H]."""
    B, H = x.shape
    blocks = x.float().view(B, 416, 16)
    coeff = base.float().view(1, 2, 416, 16) + delta.float().unsqueeze(-1)
    out = coeff[:, 0] * blocks
    shifted = torch.zeros_like(blocks)
    shifted[1:] = blocks[:-1]
    out = out + coeff[:, 1] * shifted
    return out.reshape(B, H).to(x.dtype)


def run_dflash_reference(
    model_dir: Path,
    dflash_dir: Path,
    taps: List[torch.Tensor],
    anchor_id: int,
    device: torch.device,
) -> Dict:
    tcfg = json.loads((model_dir / "config.json").read_text())["text_config"]
    dcfg = json.loads((dflash_dir / "config.json").read_text())
    tstore = SafetensorsStore(model_dir, device)
    dstore = SafetensorsStore(dflash_dir, device)

    T_ctx = taps[0].shape[0]
    B = int(dcfg["dflash_config"]["block_size"])  # 16
    S = B - 1  # 15
    mask_id = int(dcfg["dflash_config"]["mask_token_id"])
    eps = float(dcfg["rms_norm_eps"])
    rope_theta = float(dcfg["rope_parameters"]["rope_theta"])
    n_q = int(dcfg["num_attention_heads"])
    n_kv = int(dcfg["num_key_value_heads"])
    head_dim = int(dcfg["head_dim"])
    gqa = n_q // n_kv
    out_mult = float(tcfg["output_multiplier"])
    softcap = float(tcfg["final_logit_softcapping"])

    # 1. Context projection: cat(taps) -> fc -> plain hidden_norm
    cat_taps = torch.cat(taps, dim=-1)  # [T_ctx, 33280]
    w_fc = dstore.dequant_nvfp4("fc", torch.bfloat16)
    ctx_h = F.linear(cat_taps, w_fc)
    del w_fc
    ctx_h = rmsnorm(ctx_h, dstore.get("hidden_norm.weight"), eps, centered=False)

    # 2. Raw target embeddings WITHOUT embed_norm for [anchor, mask x 15]
    emb_w = tstore.dequant_nvfp4("model.language_model.embed_tokens", torch.bfloat16)
    block_ids = torch.tensor([anchor_id] + [mask_id] * S, dtype=torch.long, device=device)
    x = emb_w[block_ids]
    del emb_w

    ctx_pos = torch.arange(T_ctx, dtype=torch.long, device=device)
    blk_pos = torch.arange(T_ctx, T_ctx + B, dtype=torch.long, device=device)

    for l in range(int(dcfg["num_hidden_layers"])):
        pfx = f"layers.{l}"
        xn = rmsnorm(x, dstore.get(f"{pfx}.input_layernorm.weight"), eps, centered=False)

        # Attention dynamic conv prepare
        akp = dstore.get(f"{pfx}.attention_conv.kernel_projection.weight", torch.bfloat16)
        abase = dstore.get(f"{pfx}.attention_conv.base_kernel", torch.bfloat16)
        acoeff = F.linear(xn, akp).view(B, 2, 2, 416)
        xn_conv = dflash_grouped_conv(xn, acoeff[:, 0], abase[0])

        wq = dstore.dequant_nvfp4(f"{pfx}.self_attn.q_proj", torch.bfloat16)
        wk = dstore.dequant_nvfp4(f"{pfx}.self_attn.k_proj", torch.bfloat16)
        wv = dstore.dequant_nvfp4(f"{pfx}.self_attn.v_proj", torch.bfloat16)
        q_norm_w = dstore.get(f"{pfx}.self_attn.q_norm.weight")
        k_norm_w = dstore.get(f"{pfx}.self_attn.k_norm.weight")

        # Context KV + Block QKV
        k_ctx = apply_rope_neox(
            rmsnorm(F.linear(ctx_h, wk).view(T_ctx, n_kv, head_dim), k_norm_w, eps, False),
            ctx_pos,
            rope_theta,
        )
        v_ctx = F.linear(ctx_h, wv).view(T_ctx, n_kv, head_dim)

        q_blk = apply_rope_neox(
            rmsnorm(F.linear(xn_conv, wq).view(B, n_q, head_dim), q_norm_w, eps, False),
            blk_pos,
            rope_theta,
        )
        k_blk = apply_rope_neox(
            rmsnorm(F.linear(xn_conv, wk).view(B, n_kv, head_dim), k_norm_w, eps, False),
            blk_pos,
            rope_theta,
        )
        v_blk = F.linear(xn_conv, wv).view(B, n_kv, head_dim)
        del wq, wk, wv

        k_all = torch.cat([k_ctx, k_blk], dim=0)  # [T_ctx + B, 8, 128]
        v_all = torch.cat([v_ctx, v_blk], dim=0)

        qh = q_blk.transpose(0, 1).float()
        kh = k_all.transpose(0, 1).repeat_interleave(gqa, dim=0).float()
        vh = v_all.transpose(0, 1).repeat_interleave(gqa, dim=0).float()
        scores = torch.matmul(qh, kh.transpose(-1, -2)) * (head_dim**-0.5)
        # Bidirectional within block + attends all context in sliding window (T_ctx + B <= 2048 here)
        probs = torch.softmax(scores, dim=-1)
        attn_out = torch.matmul(probs, vh).transpose(0, 1).reshape(B, n_q * head_dim).to(torch.bfloat16)

        wo = dstore.dequant_nvfp4(f"{pfx}.self_attn.o_proj", torch.bfloat16)
        sub = F.linear(attn_out, wo)
        del wo
        sub = dflash_grouped_conv(sub, acoeff[:, 1], abase[1])
        x = (x.float() + sub.float()).to(torch.bfloat16)

        # MLP
        xn = rmsnorm(x, dstore.get(f"{pfx}.post_attention_layernorm.weight"), eps, centered=False)
        mkp = dstore.get(f"{pfx}.mlp_conv.kernel_projection.weight", torch.bfloat16)
        mbase = dstore.get(f"{pfx}.mlp_conv.base_kernel", torch.bfloat16)
        mcoeff = F.linear(xn, mkp).view(B, 2, 2, 416)
        xn_conv = dflash_grouped_conv(xn, mcoeff[:, 0], mbase[0])

        wgate = dstore.dequant_nvfp4(f"{pfx}.mlp.gate_proj", torch.bfloat16)
        wup = dstore.dequant_nvfp4(f"{pfx}.mlp.up_proj", torch.bfloat16)
        mid = (F.silu(F.linear(xn_conv, wgate).float()) * F.linear(xn_conv, wup).float()).to(torch.bfloat16)
        del wgate, wup
        wdown = dstore.dequant_nvfp4(f"{pfx}.mlp.down_proj", torch.bfloat16)
        sub = F.linear(mid, wdown)
        del wdown
        sub = dflash_grouped_conv(sub, mcoeff[:, 1], mbase[1])
        x = (x.float() + sub.float()).to(torch.bfloat16)

    # Final norm on slots 1..15
    h_slots = rmsnorm(x[1:], dstore.get("norm.weight"), eps, centered=False)
    w_lm = tstore.dequant_nvfp4("lm_head", torch.bfloat16)
    logits = F.linear(h_slots, w_lm).float()
    del w_lm
    logits = softcap * torch.tanh((logits * out_mult) / softcap)

    # CandidateSelector top-16 + greedy sequential walk
    topk_vals, topk_ids = torch.topk(logits, k=16, dim=-1)
    h_proj = F.linear(
        h_slots, dstore.get("candidate_selector.hidden_projection.weight", torch.bfloat16)
    ).float()  # [15, 256]
    pred_cb = dstore.get("candidate_selector.predecessor_codebook", torch.float32)
    succ_cb = dstore.get("candidate_selector.successor_codebook", torch.float32)

    selected = []
    prev = anchor_id
    for s in range(S):
        cids = topk_ids[s]
        uvals = topk_vals[s]
        a = pred_cb[prev] * h_proj[s]  # [256]
        dots = torch.matmul(succ_cb[cids], a)  # [16]
        total = uvals + dots
        best = int(torch.argmax(total).item())
        prev = int(cids[best].item())
        selected.append(prev)

    return {
        "tap_rms": [float(t[-1].float().pow(2).mean().sqrt().item()) for t in taps],
        "ctx_hidden_last_rms": float(ctx_h[-1].float().pow(2).mean().sqrt().item()),
        "slot_norm_rms": [float(h_slots[s].float().pow(2).mean().sqrt().item()) for s in range(S)],
        "topk_ids": topk_ids.cpu().tolist(),
        "topk_vals": topk_vals.cpu().tolist(),
        "selected_drafts": selected,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--dflash-dir", type=Path, required=True)
    ap.add_argument("--mengine-profile", type=Path, required=True)
    ap.add_argument(
        "--tokens",
        default="200000,200022,1556,200023,3668,373,290,7963,323,11698,43,200008,200022,140680",
        help="Comma-separated token IDs (default: '<|start|>user<|message|>What is the capital of France?<|eot|><|start|>assistant')",
    )
    args = ap.parse_args()
    tokens = [int(x) for x in args.tokens.split(",") if x.strip()]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[verify] Running exact PyTorch reference on {device} for {len(tokens)} tokens...")
    with torch.no_grad():
        ref_logits, ref_res, ref_taps = run_target_reference(args.model_dir, tokens, device)
        ref_top20_vals, ref_top20_ids = torch.topk(ref_logits, k=20)
        ref_anchor = int(ref_top20_ids[0].item())
        ref_df = run_dflash_reference(args.model_dir, args.dflash_dir, ref_taps, ref_anchor, device)

    ref_res_rms = float(ref_res.float().pow(2).mean().sqrt().item())
    ref_logit_rms = float(ref_logits.pow(2).mean().sqrt().item())
    ref_top20_vals = ref_top20_vals.cpu()
    ref_top20_ids = ref_top20_ids.cpu()
    del ref_logits, ref_res, ref_taps
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    print(f"[ref] target res_rms={ref_res_rms:.5f}, logit_rms={ref_logit_rms:.5f}")
    print(
        "[ref] target top5:",
        [(int(i), round(float(v), 4)) for i, v in zip(ref_top20_ids[:5], ref_top20_vals[:5])],
    )
    print("[ref] dflash tap_rms:", [round(x, 4) for x in ref_df["tap_rms"]])
    print(f"[ref] dflash ctx_rms: {ref_df['ctx_hidden_last_rms']:.4f}")
    print("[ref] dflash selected_drafts:", ref_df["selected_drafts"])

    configs = [
        ("bf16_kv + w4a16_mlp", ["--kv", "bf16", "--no-w4a4-mlp"]),
        ("nvfp4_kv + w4a4_mlp (default)", ["--kv", "nvfp4"]),
    ]

    all_ok = True
    for label, extra in configs:
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
            out_path = Path(tf.name)
        cmd = [
            str(args.mengine_profile),
            "--model-dir",
            str(args.model_dir),
            "--dflash-dir",
            str(args.dflash_dir),
            "--ctx",
            "4096",
            "--dump-tokens",
            args.tokens,
            "--dump-out",
            str(out_path),
            *extra,
        ]
        subprocess.run(cmd, check=True)
        me = json.loads(out_path.read_text())
        out_path.unlink(missing_ok=True)

        me_top5 = [(x["id"], round(x["logit"], 4)) for x in me["target"]["top20"][:5]]
        t1_top5 = [(x["id"], round(x["logit"], 4)) for x in me["target_t1_incremental"]["top20"][:5]]
        top1_match = me["target"]["top20"][0]["id"] == ref_anchor
        t1_match = me["target_t1_incremental"]["top20"][0]["id"] == ref_anchor

        # Compare top-20 logit diff on shared ref top-20 ids
        me_map = {x["id"]: x["logit"] for x in me["target"]["top20"]}
        diffs = [
            abs(float(v) - me_map[int(i)])
            for i, v in zip(ref_top20_ids[:10], ref_top20_vals[:10])
            if int(i) in me_map
        ]
        max_top10_diff = max(diffs) if diffs else float("inf")

        me_df = me["dflash"]
        draft_matches = sum(
            int(a == b) for a, b in zip(me_df["selected_drafts"], ref_df["selected_drafts"])
        )
        unary_top1_matches = sum(
            int(me_df["slots"][s]["top5_unary"][0]["id"] == ref_df["topk_ids"][s][0])
            for s in range(15)
        )
        max_slot_rms_diff = max(
            abs(me_df["slots"][s]["norm_rms"] - ref_df["slot_norm_rms"][s]) for s in range(15)
        )
        max_tap_diff = max(abs(a - b) for a, b in zip(me_df["tap_rms"], ref_df["tap_rms"]))

        print(f"\n=== Comparing mengine ({label}) vs PyTorch Reference ===")
        print(f"  target prefill top5 : {me_top5}  (top1_match={top1_match}, max_top10_diff={max_top10_diff:.4f})")
        print(f"  target T=1 inc top5 : {t1_top5}  (top1_match={t1_match})")
        print(f"  target res_rms diff : {abs(me['target']['last_residual_rms'] - ref_res_rms):.5f}")
        print(f"  dflash tap_rms diff : {max_tap_diff:.5f}")
        print(f"  dflash ctx_rms diff : {abs(me_df['ctx_hidden_last_rms'] - ref_df['ctx_hidden_last_rms']):.5f}")
        print(f"  dflash slot rms diff: {max_slot_rms_diff:.5f}")
        print(f"  dflash unary top1   : {unary_top1_matches}/15 exact matches")
        print(f"  dflash drafts match : {draft_matches}/15 exact matches")
        print(f"  mengine drafts      : {me_df['selected_drafts']}")
        print(f"  ref     drafts      : {ref_df['selected_drafts']}")

        tap_tol = 0.02 if "bf16_kv" in label else 0.08
        if not (top1_match and t1_match and max_tap_diff < tap_tol and max_slot_rms_diff < 0.05):
            all_ok = False

    print("\nVERDICT:", "PASS" if all_ok else "CHECK DIFFERENCES")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
