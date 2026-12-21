#!/usr/bin/env python3
"""Exact FP32-dequantized PyTorch reference verifier for Muse Glimmer 1.5 VisionEncoder.

Runs the canonical HuggingFace Muse Glimmer 1.5 vision pipeline (including PR #52262
`use_ij_pos_encoding=True`, PIL LANCZOS resize, exact MXFP8 + NVFP4 FP32 dequantization,
32x32 window_attention + full_attention layers, 1-indexed flipped 2D axial RoPE,
pixel_shuffle with permute(0, 2, 1), vision_adapter, vision_projection, perception_emb_norm)
and compares both preprocessed patches and final [M, 6656] embeddings against `test_vision --dump-image`.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import struct
import subprocess
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open

FP4_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def smart_resize_ref(height: int, width: int, patch_size: int = 28, max_tokens: int = 4096):
    ideal_h = height / patch_size
    ideal_w = width / patch_size
    ratio = ideal_w / ideal_h
    if ideal_h * ideal_w > max_tokens:
        ideal_h = math.sqrt(max_tokens / ratio)
        ideal_w = ideal_h * ratio
    candidates = [
        (h, w)
        for h, w in itertools.product(
            [math.floor(ideal_h), math.ceil(ideal_h)],
            [math.floor(ideal_w), math.ceil(ideal_w)],
        )
        if h >= 1 and w >= 1 and h * w <= max_tokens
    ]
    if not candidates:
        candidates = [(max(1, round(ideal_h)), max(1, round(ideal_w)))]
    orig_ratio = height / width
    best_h, best_w = min(candidates, key=lambda hw: abs(hw[0] / hw[1] - orig_ratio))
    return best_h * patch_size, best_w * patch_size


def preprocess_image_ref(image_path: Path):
    im = Image.open(image_path).convert("RGB")
    w, h = im.size
    rh, rw = smart_resize_ref(h, w, 28, 4096)
    im = im.resize((rw, rh), resample=Image.Resampling.LANCZOS)
    arr = torch.frombuffer(bytearray(im.tobytes()), dtype=torch.uint8).reshape(rh, rw, 3)
    x = (arr.float() / 255.0 - 0.5) / 0.5  # [rh, rw, 3]
    x = x.permute(2, 0, 1).unsqueeze(0).repeat(2, 1, 1, 1)  # [T=2, C=3, rh, rw]
    gh, gw = rh // 14, rw // 14
    # [2, 3, gh, 14, gw, 14] -> [gh, gw, 2, 3, 14, 14] -> [gh*gw, 1176]
    patches = x.reshape(2, 3, gh, 14, gw, 14).permute(2, 4, 0, 1, 3, 5).reshape(gh * gw, 1176)
    return patches, gh, gw


class VisionStore:
    def __init__(self, model_dir: Path, device: torch.device):
        self.model_dir = model_dir
        self.device = device
        idx = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
        self.weight_map = idx
        self._handles = {}

    def _open(self, fname: str):
        if fname not in self._handles:
            self._handles[fname] = safe_open(str(self.model_dir / fname), framework="pt", device="cpu")
        return self._handles[fname]

    def get(self, key: str, dtype=torch.float32) -> torch.Tensor:
        t = self._open(self.weight_map[key]).get_tensor(key)
        return t.to(dtype=dtype, device=self.device)

    def dequant_mxfp8(self, prefix: str) -> torch.Tensor:
        w = self._open(self.weight_map[f"{prefix}.weight"]).get_tensor(f"{prefix}.weight")
        s = self._open(self.weight_map[f"{prefix}.weight_scale_inv"]).get_tensor(f"{prefix}.weight_scale_inv")
        wf = w.to(torch.float32).to(self.device)
        sf = torch.ldexp(torch.ones(s.shape, dtype=torch.float32, device=self.device), s.to(torch.int32).to(self.device) - 127)
        return wf * sf.repeat_interleave(32, dim=1)

    def dequant_nvfp4(self, prefix: str) -> torch.Tensor:
        packed = self._open(self.weight_map[f"{prefix}.weight"]).get_tensor(f"{prefix}.weight").to(self.device)
        scale = self._open(self.weight_map[f"{prefix}.weight_scale"]).get_tensor(f"{prefix}.weight_scale").to(torch.float32).to(self.device)
        s2 = self._open(self.weight_map[f"{prefix}.weight_scale_2"]).get_tensor(f"{prefix}.weight_scale_2").to(torch.float32).to(self.device)
        lut = FP4_LUT.to(self.device)
        lo = lut[(packed & 0x0F).long()]
        hi = lut[((packed >> 4) & 0x0F).long()]
        n, hk = packed.shape
        vals = torch.stack([lo, hi], dim=-1).reshape(n, hk * 2)
        return (vals.view(n, hk * 2 // 16, 16) * (scale * s2).unsqueeze(-1)).reshape(n, hk * 2)


def run_vision_ref(
    model_dir: Path,
    patches_f32: torch.Tensor,
    gh: int,
    gw: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
):
    cfg = json.loads((model_dir / "config.json").read_text())
    vcfg = cfg["vision_config"]
    use_ij = bool(vcfg.get("use_ij_pos_encoding", True))
    layer_types = vcfg["layer_types"]
    st = VisionStore(model_dir, device)

    x = patches_f32.to(device=device, dtype=dtype)
    # 1. Patch embedding
    pw = st.get("model.vision_tower.patch_embedder.patch_embedding.weight", dtype)
    x = F.linear(x, pw)  # [N, 1536]

    # 2. Pos embed bilinear interpolation (align_corners=False, padding="zeros")
    pos_table = st.get("model.vision_tower.patch_embedder.position_embedding_table.weight", dtype)
    side = 32
    h_axis, w_axis = (gh, gw) if use_ij else (gw, gh)
    within = torch.arange(gh * gw, device=device)
    rows = within // w_axis
    cols = within % w_axis

    def axis_tw(idx, size):
        src = (idx.float() + 0.5) * side / size - 0.5
        fl = torch.floor(src)
        offs = torch.arange(0, 2, device=device)
        raw = fl.long()[:, None] + offs
        taps = raw.clamp(0, side - 1)
        dist = (src[:, None] - fl[:, None] - offs).abs()
        w = (1.0 - dist).clamp(min=0.0) * ((raw >= 0) & (raw <= side - 1))
        return taps, w

    ht, hw = axis_tw(rows, h_axis)
    wt, ww = axis_tw(cols, w_axis)
    ind = (ht[:, :, None] * side + wt[:, None, :]).reshape(-1, 4)
    wts = (hw[:, :, None] * ww[:, None, :]).reshape(-1, 4)
    pos_emb = (pos_table[ind].float() * wts[:, :, None]).sum(1).to(dtype)
    x = x + pos_emb

    # 3. ln_pre
    x = F.layer_norm(
        x,
        (1536,),
        st.get("model.vision_tower.ln_pre.weight", dtype),
        st.get("model.vision_tower.ln_pre.bias", dtype),
        1e-5,
    )

    # 4. Window index + cu_window_seqlens (32x32 windows)
    win = 32
    nwh = (gh + win - 1) // win
    nww = (gw + win - 1) // win
    win_idx = []
    cu_win = [0]
    for wh in range(nwh):
        for ww_i in range(nww):
            cnt = 0
            for r in range(wh * win, min(gh, (wh + 1) * win)):
                for c in range(ww_i * win, min(gw, (ww_i + 1) * win)):
                    win_idx.append(r * gw + c)
                    cnt += 1
            cu_win.append(cu_win[-1] + cnt)
    win_idx_t = torch.tensor(win_idx, dtype=torch.long, device=device)
    x = x[win_idx_t]

    # 5. 2D axial RoPE (position_ids.flip(-1) + 1)
    hpos, wpos = torch.meshgrid(torch.arange(gh, device=device), torch.arange(gw, device=device), indexing="ij")
    pos_ids = torch.stack([wpos.flatten() + 1, hpos.flatten() + 1], dim=-1)[win_idx_t]  # [N, 2]
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 48, 2, device=device, dtype=torch.float32) / 48.0))
    freqs = (pos_ids[..., None].float() * inv_freq).flatten(1)  # [N, 48]
    cos = torch.cat([freqs.cos(), freqs.cos()], dim=-1)[:, None, :]  # [N, 1, 96]
    sin = torch.cat([freqs.sin(), freqs.sin()], dim=-1)[:, None, :]

    def rotate_half(t):
        return torch.cat([-t[..., 48:], t[..., :48]], dim=-1)

    cu_full = [0, gh * gw]

    # 6. 50 transformer encoder layers
    for l in range(50):
        lp = f"model.vision_tower.layers.{l}"
        h = F.layer_norm(x, (1536,), st.get(f"{lp}.norm1.weight", dtype), st.get(f"{lp}.norm1.bias", dtype), 1e-5)
        q = F.linear(h, st.dequant_mxfp8(f"{lp}.attn.q_proj").to(dtype), st.get(f"{lp}.attn.q_proj.bias", dtype)).view(-1, 16, 96)
        k = F.linear(h, st.dequant_mxfp8(f"{lp}.attn.k_proj").to(dtype), st.get(f"{lp}.attn.k_proj.bias", dtype)).view(-1, 16, 96)
        v = F.linear(h, st.dequant_mxfp8(f"{lp}.attn.v_proj").to(dtype), st.get(f"{lp}.attn.v_proj.bias", dtype)).view(-1, 16, 96)
        q = (q.float() * cos + rotate_half(q.float()) * sin).to(dtype)
        k = (k.float() * cos + rotate_half(k.float()) * sin).to(dtype)

        cu = cu_full if layer_types[l] == "full_attention" else cu_win
        outs = []
        for s0, s1 in zip(cu[:-1], cu[1:]):
            qh = q[s0:s1].transpose(0, 1).unsqueeze(0)  # [1, 16, L, 96]
            kh = k[s0:s1].transpose(0, 1).unsqueeze(0)
            vh = v[s0:s1].transpose(0, 1).unsqueeze(0)
            ao = F.scaled_dot_product_attention(qh, kh, vh, is_causal=False)
            outs.append(ao[0].transpose(0, 1).reshape(s1 - s0, 1536))
        attn_out = torch.cat(outs, dim=0)
        x = x + F.linear(attn_out, st.dequant_mxfp8(f"{lp}.attn.proj").to(dtype), st.get(f"{lp}.attn.proj.bias", dtype))

        h2 = F.layer_norm(x, (1536,), st.get(f"{lp}.norm2.weight", dtype), st.get(f"{lp}.norm2.bias", dtype), 1e-5)
        mlp = F.linear(h2, st.dequant_nvfp4(f"{lp}.mlp.fc1").to(dtype), st.get(f"{lp}.mlp.fc1.bias", dtype))
        mlp = F.gelu(mlp, approximate="none")
        mlp = F.linear(mlp, st.dequant_mxfp8(f"{lp}.mlp.fc2").to(dtype), st.get(f"{lp}.mlp.fc2.bias", dtype))
        x = x + mlp

    # 7. Unpermute + ln_post + pixel_shuffle
    rev = torch.argsort(win_idx_t)
    x = x[rev]
    x = F.layer_norm(x, (1536,), st.get("model.vision_tower.ln_post.weight", dtype), st.get("model.vision_tower.ln_post.bias", dtype), 1e-5)

    perm = torch.arange(gh * gw, device=device).view(gh // 2, 2, gw // 2, 2).permute(0, 2, 1, 3).reshape(-1)
    x = x[perm].view(-1, 4, 1536).permute(0, 2, 1).reshape(-1, 6144)

    # 8. vision_adapter + vision_projection + perception_emb_norm
    x = F.gelu(F.linear(x, st.get("model.vision_adapter.fc1.weight", dtype)), approximate="none")
    x = F.gelu(F.linear(x, st.get("model.vision_adapter.fc2.weight", dtype)), approximate="none")
    x = F.linear(x, st.get("model.vision_projection.weight", dtype))
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
    return xf.to(dtype).float()


def verify_one(model_dir: Path, test_vision_bin: Path, image_path: Path, device: torch.device):
    with tempfile.NamedTemporaryFile(suffix=".bin") as tmp:
        cmd = [
            str(test_vision_bin),
            "--model-dir", str(model_dir),
            "--dump-image", str(image_path),
            "--out-bin", tmp.name,
        ]
        res = subprocess.run(cmd, check=True, capture_output=True, text=True)
        print(res.stdout.strip())
        raw = Path(tmp.name).read_bytes()

    gh, gw, n_tok, hidden = struct.unpack_from("<4i", raw, 0)
    off = 16
    p_elems = gh * gw * 1176
    e_elems = n_tok * hidden
    cpp_patches = torch.frombuffer(bytearray(raw[off : off + p_elems * 2]), dtype=torch.bfloat16).float().reshape(gh * gw, 1176)
    off += p_elems * 2
    cpp_embeds = torch.frombuffer(bytearray(raw[off : off + e_elems * 2]), dtype=torch.bfloat16).float().reshape(n_tok, hidden)

    ref_patches, ref_gh, ref_gw = preprocess_image_ref(image_path)
    assert (gh, gw) == (ref_gh, ref_gw), f"grid mismatch: cpp={(gh, gw)} ref={(ref_gh, ref_gw)}"
    p_max_err = (cpp_patches - ref_patches).abs().max().item()
    p_rms_err = (cpp_patches - ref_patches).pow(2).mean().sqrt().item()
    print(f"  patches ({gh}x{gw}): max_abs_diff={p_max_err:.5f}, rms_diff={p_rms_err:.6f}")
    assert p_rms_err < 0.005, f"patch preprocessing drift too high: {p_rms_err}"

    with torch.no_grad():
        ref_fp32 = run_vision_ref(model_dir, cpp_patches, gh, gw, device, torch.float32).cpu()
        ref_bf16 = run_vision_ref(model_dir, cpp_patches, gh, gw, device, torch.bfloat16).cpu()
        ref_e2e_bf16 = run_vision_ref(model_dir, ref_patches, gh, gw, device, torch.bfloat16).cpu()

    cos_cuda_bf16 = F.cosine_similarity(cpp_embeds, ref_bf16, dim=-1).mean().item()
    cos_cuda_fp32 = F.cosine_similarity(cpp_embeds, ref_fp32, dim=-1).mean().item()
    cos_pt_bf16_fp32 = F.cosine_similarity(ref_bf16, ref_fp32, dim=-1).mean().item()
    cos_e2e = F.cosine_similarity(cpp_embeds, ref_e2e_bf16, dim=-1).mean().item()

    print(f"  CUDA BF16 vs PyTorch BF16 (same patches): cos_mean={cos_cuda_bf16:.6f}, p50={F.cosine_similarity(cpp_embeds, ref_bf16, dim=-1).median().item():.6f}")
    print(f"  CUDA BF16 vs PyTorch FP32 (same patches): cos_mean={cos_cuda_fp32:.6f}, p50={F.cosine_similarity(cpp_embeds, ref_fp32, dim=-1).median().item():.6f}")
    print(f"  PyTorch BF16 vs PyTorch FP32 (baseline):  cos_mean={cos_pt_bf16_fp32:.6f}, p50={F.cosine_similarity(ref_bf16, ref_fp32, dim=-1).median().item():.6f}")
    print(f"  Full E2E (C++ Lanczos+CUDA vs PIL+BF16):  cos_mean={cos_e2e:.6f}")

    # Across a 50-layer ViT-G in BF16, CUDA BF16 must match PyTorch BF16 at least as tightly as
    # PyTorch BF16 matches PyTorch FP32 (within tiny noise margin), and exceed 0.985 mean cos.
    assert cos_cuda_bf16 > 0.985, f"CUDA BF16 vs PyTorch BF16 too low: {cos_cuda_bf16}"
    assert cos_cuda_fp32 >= cos_pt_bf16_fp32 - 0.005, (
        f"CUDA BF16 drifted further from FP32 ({cos_cuda_fp32}) than PyTorch BF16 ({cos_pt_bf16_fp32})"
    )
    assert cos_e2e > 0.980, f"Full E2E cosine too low: {cos_e2e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--test-vision", type=Path, required=True)
    ap.add_argument("--image", type=Path, action="append", default=[])
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    images = list(args.image)
    tmp_dir = None
    if not images:
        tmp_dir = tempfile.TemporaryDirectory()
        # Generate two non-square structured images that exercise multi-window (grid > 32) + full attention!
        for name, (w, h) in [("nonsq_640x480.png", (640, 480)), ("wide_1200x700.png", (1200, 700))]:
            im = Image.new("RGB", (w, h))
            px = im.load()
            for y in range(h):
                for x in range(w):
                    r = (x * 255 // w) ^ ((y // 32) * 37 & 255)
                    g = (y * 255 // h)
                    b = ((x // 48 + y // 48) * 53) & 255
                    px[x, y] = (r, g, b)
            p = Path(tmp_dir.name) / name
            im.save(p)
            images.append(p)

    for img in images:
        print(f"\n=== Verifying {img.name} ===")
        verify_one(args.model_dir, args.test_vision, img, device)
    print("\nALL VISION NUMERICAL PARITY CHECKS PASSED!")
    if tmp_dir is not None:
        tmp_dir.cleanup()


if __name__ == "__main__":
    main()
