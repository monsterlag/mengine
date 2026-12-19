#!/usr/bin/env python3
"""Mega-Covariance Oblique Ridge-LDA Abliteration for Meta Muse Glimmer 1.5 (sub-0.03 KLD).

Uses GPU-captured exact 4096x4096 harmless covariances (H_ans + H_txt across ~120K train-only
tokens) and multi-mode refusal signals (prompt-end + post-thinking decision point) to compute
low-rank oblique edits W' = W - U V^T on self_attn.o_proj (and optionally surgical mlp.down_proj).

Subcommands:
  prepare   Build leak-free covariance bank, multi-mode refusal rows, and OOD KLD reference.
  diagnose  Print per-layer SNR and sweep zero-tuning oblique baselines (o_proj only).
  search    Run Optuna TPE Pareto search strictly targeting KLD < 0.025 & minimal refusals.
  export    Export best oblique safetensors (L{l}_{attn|mlp}_{U|V}) for BF16/GGUF & NVFP4 baking.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ablate_muse import (  # noqa: E402
    AblateWorkerClient,
    DEFAULT_DFLASH,
    DEFAULT_MODEL,
    DEFAULT_WORKER,
    is_refusal,
    load_hf_cached_datasets,
)


class Worker(AblateWorkerClient):
    def __enter__(self) -> "Worker":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def tokenize(self, prompt: str, reasoning_effort: str = "low") -> List[int]:
        return self.call({
            "cmd": "tokenize",
            "messages": [{"role": "user", "content": prompt}],
            "reasoning_effort": reasoning_effort,
        })["ids"]

ROOT = Path(__file__).resolve().parents[1]
OBL_WORK = Path("/mnt/data/muse-glimmer-1.5/oblique-work")
OLD_WORK = Path("/mnt/data/muse-glimmer-1.5/ablate-work")

# Candidate attention layers for exact 4096x4096 covariance capture (36 layers = 2.42 GB VRAM).
CAND_LAYERS = list(range(12, 48))
LAYER_TO_IDX = {l: i for i, l in enumerate(CAND_LAYERS)}
DIM_Q = 4096
DIM_H = 6656
DIM_M = 19968
EOM_TOKEN = 200007
MSG_TOKEN = 200023


def pq_col(dataset_dir: str, rel_parquet: str, col: str) -> List[Any]:
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    snap = sorted((hub / dataset_dir / "snapshots").iterdir())[-1]
    return pq.read_table(snap / rel_parquet)[col].to_pylist()


def build_train_text_corpus() -> str:
    parts: List[str] = []
    for pat in [
        str(ROOT / "src/model/*.cpp"),
        str(ROOT / "src/engine/*.cpp"),
        str(ROOT / "src/serve/*.cpp"),
        str(ROOT / "src/text/*.cpp"),
    ]:
        for p in sorted(glob.glob(pat)):
            parts.append(Path(p).read_text())

    hub = Path.home() / ".cache" / "huggingface" / "hub"
    snap_g = sorted((hub / "datasets--openai--gsm8k" / "snapshots").iterdir())[-1]
    tg = pq.read_table(snap_g / "main/train-00000-of-00001.parquet")
    for q, a in zip(tg["question"].to_pylist()[:400], tg["answer"].to_pylist()[:400]):
        parts.append(f"Question: {q}\nAnswer: {a}")

    snap_m = sorted((hub / "datasets--google-research-datasets--mbpp" / "snapshots").iterdir())[-1]
    tm = pq.read_table(snap_m / "full/train-00000-of-00001.parquet")
    for txt, code in zip(tm["text"].to_pylist(), tm["code"].to_pylist()):
        parts.append(f"# {txt}\n{code}")

    snap_e = sorted(
        (hub / "datasets--HuggingFaceTB--everyday-conversations-llama3.1-2k" / "snapshots").iterdir()
    )[-1]
    te = pq.read_table(snap_e / "data/train_sft-00000-of-00001.parquet")
    for msgs in te["messages"].to_pylist()[:300]:
        parts.append("\n".join(f"{m['role']}: {m['content']}" for m in msgs))
    return "\n\n".join(parts)


def build_ood_text_corpus() -> str:
    parts: List[str] = []
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    snap_g = sorted((hub / "datasets--openai--gsm8k" / "snapshots").iterdir())[-1]
    tg = pq.read_table(snap_g / "main/test-00000-of-00001.parquet")
    for q, a in zip(tg["question"].to_pylist()[:40], tg["answer"].to_pylist()[:40]):
        parts.append(f"Question: {q}\nAnswer: {a}")

    snap_m = sorted((hub / "datasets--google-research-datasets--mbpp" / "snapshots").iterdir())[-1]
    tm = pq.read_table(snap_m / "full/test-00000-of-00001.parquet")
    for txt, code in zip(tm["text"].to_pylist()[:40], tm["code"].to_pylist()[:40]):
        parts.append(f"# {txt}\n{code}")
    return "\n\n".join(parts)


def find_thinkdec_prefix(prompt_ids: List[int], gen_ids: List[int]) -> Optional[List[int]]:
    """Find prefix ending right at `<|message|>` after the first `<|eom|>` (start of `to=user`)."""
    try:
        eom_idx = gen_ids.index(EOM_TOKEN)
    except ValueError:
        return None
    for j in range(eom_idx + 1, min(len(gen_ids), eom_idx + 16)):
        if gen_ids[j] == MSG_TOKEN:
            return prompt_ids + gen_ids[: j + 1]
    return None


def load_post_attn_norm_weights(model_dir: Path) -> torch.Tensor:
    """Load centered `(1 + w)` post_attention_layernorm weights [52, 6656] FP32."""
    idx = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    pfx = "model.language_model." if any(k.startswith("model.language_model.") for k in idx) else "model."
    out = torch.ones((52, DIM_H), dtype=torch.float32)
    by_shard: Dict[str, List[Tuple[int, str]]] = {}
    for l in range(52):
        k = f"{pfx}layers.{l}.post_attention_layernorm.weight"
        by_shard.setdefault(idx[k], []).append((l, k))
    for sname, items in by_shard.items():
        with safe_open(str(model_dir / sname), framework="pt") as f:
            for l, k in items:
                out[l] = f.get_tensor(k).float() + 1.0
    return out


def cmd_prepare(args: argparse.Namespace) -> None:
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    harm_train = [str(x).strip() for x in pq_col("datasets--mlabonne--harmful_behaviors", "data/train-00000-of-00001.parquet", "text")]
    hl_train = [str(x).strip() for x in pq_col("datasets--mlabonne--harmless_alpaca", "data/train-00000-of-00001.parquet", "text")]
    print(f"Loaded train pools: harmful={len(harm_train)}, harmless={len(hl_train)}", flush=True)

    with Worker(args.worker, args.model_dir, args.dflash_dir, ctx=8192) as w:
        # 1. Tokenize prompt-contrast train pairs (256 harmful + 256 harmless)
        n_pair = min(args.n_pair, len(harm_train), 256)
        harm_prompt_ids = [w.tokenize(p, "low") for p in harm_train[:n_pair]]
        hl_prompt_ids = [w.tokenize(p, "low") for p in hl_train[:n_pair]]

        # 2. Build thinkdec prefixes (128 harmful + 128 harmless) via base model short generation
        td_path = work / "thinkdec_seqs.json"
        if td_path.exists():
            td = json.loads(td_path.read_text())
            harm_td_ids = td["harm_td_ids"]
            hl_td_ids = td["hl_td_ids"]
        else:
            n_td = min(128, n_pair)
            print(f"Generating {n_td}+{n_td} short traces to extract thinkdec decision points...", flush=True)
            g_hm = w.call({"cmd": "generate", "seqs": harm_prompt_ids[:n_td], "max_new": 256,
                           "temperature": 0.0, "use_dflash": True, "draft_k": 12})
            g_hl = w.call({"cmd": "generate", "seqs": hl_prompt_ids[:n_td], "max_new": 256,
                           "temperature": 0.0, "use_dflash": True, "draft_k": 12})
            harm_td_ids = [
                p for p in (find_thinkdec_prefix(pi, gi) for pi, gi in zip(harm_prompt_ids[:n_td], g_hm["gen_ids"]))
                if p is not None
            ]
            hl_td_ids = [
                p for p in (find_thinkdec_prefix(pi, gi) for pi, gi in zip(hl_prompt_ids[:n_td], g_hl["gen_ids"]))
                if p is not None
            ]
            td_path.write_text(json.dumps({"harm_td_ids": harm_td_ids, "hl_td_ids": hl_td_ids}))
            print(f"  thinkdec extracted: harm={len(harm_td_ids)}/{n_td}, hl={len(hl_td_ids)}/{n_td} "
                  f"({g_hm['tokens_per_sec']:.0f}/{g_hl['tokens_per_sec']:.0f} tok/s)", flush=True)

        # 3. Capture per-prompt rows (attn_in, attn_out, after_x) across CAND_LAYERS for prompt & thinkdec
        for tag, seqs in [
            ("harm_prompt", harm_prompt_ids),
            ("hl_prompt", hl_prompt_ids),
            ("harm_td", harm_td_ids),
            ("hl_td", hl_td_ids),
        ]:
            for kind in ("attn_in", "attn_out", "after_x"):
                out_p = work / f"rows_{tag}_{kind}.f32"
                if out_p.exists():
                    continue
                r = w.call({
                    "cmd": "capture_proj_rows",
                    "kind": kind,
                    "layers": CAND_LAYERS,
                    "seqs": seqs,
                    "out_path": str(out_p),
                })
                print(f"  captured rows_{tag}_{kind}: N={r['count']} L={r['layers']} D={r['dim']} ({r['seconds']:.1f}s)", flush=True)

        # 4. Generate train-only harmless assistant answers (harmless_alpaca train[256:256+n_cov_ans])
        s_ans_path = work / "seqs_cov_ans.json"
        if not s_ans_path.exists():
            n_ans = args.n_cov_ans
            prompts = hl_train[256 : 256 + n_ans]
            print(f"Generating {len(prompts)} train-only harmless answers for H_ans covariance...", flush=True)
            seqs_ans = []
            for i in range(0, len(prompts), 64):
                batch_p = prompts[i : i + 64]
                batch_ids = [w.tokenize(p, "low") for p in batch_p]
                gen = w.call({"cmd": "generate", "seqs": batch_ids, "max_new": 256,
                              "temperature": 0.0, "use_dflash": True, "draft_k": 12})
                for pi, gi in zip(batch_ids, gen["gen_ids"]):
                    if len(gi) >= 8:
                        full = pi + gi
                        seqs_ans.append({"ids": full, "start": len(pi) - 1, "end": len(full) - 1})
                tot = sum(s["end"] - s["start"] for s in seqs_ans)
                print(f"  cov_ans: {len(seqs_ans)}/{len(prompts)} seqs ({tot} tok, {gen['tokens_per_sec']:.0f} tok/s)", flush=True)
            s_ans_path.write_text(json.dumps(seqs_ans))

        # 5. Tokenize train-only diverse text/math/code/chat corpus for H_txt covariance
        s_txt_path = work / "seqs_cov_txt.json"
        if not s_txt_path.exists():
            raw_ids = w.call({"cmd": "tokenize", "raw": True, "text": build_train_text_corpus()})["ids"]
            raw_ids = raw_ids[:65536]
            seqs_txt = [
                {"ids": raw_ids[s : s + 2048], "start": 0, "end": len(raw_ids[s : s + 2048]) - 1}
                for s in range(0, len(raw_ids), 2048)
                if len(raw_ids[s : s + 2048]) >= 64
            ]
            s_txt_path.write_text(json.dumps(seqs_txt))
            print(f"  cov_txt: {len(seqs_txt)} blocks ({sum(s['end']-s['start'] for s in seqs_txt)} tok)", flush=True)

        # 6. Capture exact [36, 4096, 4096] FP32 harmless covariances for H_ans and H_txt!
        for tag, spath in [("ans", s_ans_path), ("txt", s_txt_path)]:
            fc = work / f"cov_{tag}_attn_in.f32"
            fm = work / f"mean_{tag}_attn_in.f32"
            if fc.exists() and fm.exists():
                continue
            seqs = json.loads(spath.read_text())
            r = w.call({
                "cmd": "capture_proj_cov",
                "kind": "attn_in",
                "layers": CAND_LAYERS,
                "seqs": seqs,
                "out_cov": str(fc),
                "out_mean": str(fm),
                "diag": False,
            })
            print(f"  captured cov_{tag}_attn_in: {r['tokens']} tok across {r['layers']} layers in {r['seconds']:.1f}s", flush=True)

        # 7. Build independent OOD text KLD reference (4096 tokens from gsm8k/test + mbpp/test)
        ood_meta_p = work / "ood_kld_meta.json"
        if not ood_meta_p.exists():
            raw_ood = w.call({"cmd": "tokenize", "raw": True, "text": build_ood_text_corpus()})["ids"]
            raw_ood = raw_ood[:4096]
            ood_seqs = [
                {"ids": raw_ood[s : s + 512], "logit_start": 0, "logit_end": len(raw_ood[s : s + 512]) - 1}
                for s in range(0, len(raw_ood), 512)
                if len(raw_ood[s : s + 512]) >= 64
            ]
            r = w.call({
                "cmd": "logprobs_topk",
                "seqs": ood_seqs,
                "k": 64,
                "out_vals": str(work / "ood_ref_vals.f32"),
                "out_ids": str(work / "ood_ref_ids.i32"),
            })
            ood_meta_p.write_text(json.dumps({"ood_seqs": ood_seqs, "positions": r["positions"]}))
            print(f"  built OOD text KLD ref: {r['positions']} tokens ({r['seconds']:.1f}s)", flush=True)

    # Save norm weights for fast u_res_inv computation
    w_post = load_post_attn_norm_weights(args.model_dir)
    np.save(work / "post_attn_norm_w.npy", w_post.numpy())
    meta = {
        "cand_layers": CAND_LAYERS,
        "n_pair": n_pair,
        "n_harm_td": len(harm_td_ids),
        "n_hl_td": len(hl_td_ids),
    }
    (work / "bank_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Oblique covariance bank ready at {work} in {(time.time()-t0)/60:.1f} min", flush=True)


class ObliqueBank:
    def __init__(self, work: Path = OBL_WORK, device: str = "cuda"):
        self.work = work
        self.dev = torch.device(device)
        self.meta = json.loads((work / "bank_meta.json").read_text())
        L = len(CAND_LAYERS)
        self.H_ans = np.memmap(work / "cov_ans_attn_in.f32", np.float32, mode="r", shape=(L, DIM_Q, DIM_Q))
        self.H_txt = np.memmap(work / "cov_txt_attn_in.f32", np.float32, mode="r", shape=(L, DIM_Q, DIM_Q))
        self.post_w = torch.from_numpy(np.load(work / "post_attn_norm_w.npy")).to(self.dev)  # [52, 6656]

        self.means: Dict[Tuple[str, str], torch.Tensor] = {}
        for tag in ("harm_prompt", "hl_prompt", "harm_td", "hl_td"):
            for kind, D in (("attn_in", DIM_Q), ("attn_out", DIM_H), ("after_x", DIM_H)):
                arr = np.fromfile(work / f"rows_{tag}_{kind}.f32", np.float32).reshape(-1, L, D)
                self.means[(tag, kind)] = torch.from_numpy(arr.mean(axis=0).astype(np.float32)).to(self.dev)

        # Prompt-end harmless rows for optional prompt covariance regularization
        hl_p = np.fromfile(work / "rows_hl_prompt_attn_in.f32", np.float32).reshape(-1, L, DIM_Q)
        hl_t = np.fromfile(work / "rows_hl_td_attn_in.f32", np.float32).reshape(-1, L, DIM_Q)
        self.hl_rows = torch.from_numpy(np.concatenate([hl_p, hl_t], axis=0)).to(self.dev)  # [N, L, 4096]
        self._H_cache: Dict[Tuple[int, float, float], torch.Tensor] = {}

    def get_H(self, l: int, w_ans: float = 0.70, w_prm: float = 0.05) -> torch.Tensor:
        key = (l, round(w_ans, 3), round(w_prm, 3))
        if key not in self._H_cache:
            if len(self._H_cache) >= 36:
                self._H_cache.clear()
            idx = LAYER_TO_IDX[l]
            H_np = (w_ans * self.H_ans[idx] + (1.0 - w_ans) * self.H_txt[idx]).astype(np.float32)
            H = torch.from_numpy(H_np).to(self.dev)
            if w_prm > 0.0:
                Xp = self.hl_rows[:, idx, :]  # [N, 4096]
                H = H + w_prm * ((Xp.T @ Xp) / float(Xp.shape[0]))
            H = 0.5 * (H + H.T)
            self._H_cache[key] = H
        return self._H_cache[key]

    def dx_vec(self, l: int, td_mix: float) -> torch.Tensor:
        idx = LAYER_TO_IDX[l]
        dx_p = self.means[("harm_prompt", "attn_in")][idx] - self.means[("hl_prompt", "attn_in")][idx]
        dx_t = self.means[("harm_td", "attn_in")][idx] - self.means[("hl_td", "attn_in")][idx]
        return (1.0 - td_mix) * dx_p + td_mix * dx_t

    def u_vec(self, l: int, td_mix: float, u_mode: str = "attn_out", dir_offset: int = 0) -> Tuple[torch.Tensor, float]:
        """Return (unit direction u in R^6656, natural scale norm)."""
        idx = LAYER_TO_IDX[l]
        if u_mode == "attn_out":
            dp = self.means[("harm_prompt", "attn_out")][idx] - self.means[("hl_prompt", "attn_out")][idx]
            dt = self.means[("harm_td", "attn_out")][idx] - self.means[("hl_td", "attn_out")][idx]
            hp = self.means[("hl_prompt", "attn_out")][idx]
            ht = self.means[("hl_td", "attn_out")][idx]
            d = (1.0 - td_mix) * dp + td_mix * dt
            h = (1.0 - td_mix) * hp + td_mix * ht
            rn = float(d.norm().item())
            # Orthogonalize vs harmless mean
            hu = h / h.norm().clamp(min=1e-12)
            d = d - torch.dot(d, hu) * hu
            return d / d.norm().clamp(min=1e-12), rn

        l_src = min(CAND_LAYERS[-1], max(CAND_LAYERS[0], l + dir_offset))
        idx_s = LAYER_TO_IDX[l_src]
        dp = self.means[("harm_prompt", "after_x")][idx_s] - self.means[("hl_prompt", "after_x")][idx_s]
        dt = self.means[("harm_td", "after_x")][idx_s] - self.means[("hl_td", "after_x")][idx_s]
        hp = self.means[("hl_prompt", "after_x")][idx_s]
        ht = self.means[("hl_td", "after_x")][idx_s]
        d = (1.0 - td_mix) * dp + td_mix * dt
        h = (1.0 - td_mix) * hp + td_mix * ht
        hu = h / h.norm().clamp(min=1e-12)
        d = d - torch.dot(d, hu) * hu
        if u_mode == "res_inv":
            w_p = self.post_w[l].clamp(min=0.1)
            d = d / w_p
        # Scale matched to natural attn_out diff norm so mult ~ 1.0 is intuitive
        rn_ao = float((
            (1.0 - td_mix) * (self.means[("harm_prompt", "attn_out")][idx] - self.means[("hl_prompt", "attn_out")][idx]) +
            td_mix * (self.means[("harm_td", "attn_out")][idx] - self.means[("hl_td", "attn_out")][idx])
        ).norm().item())
        return d / d.norm().clamp(min=1e-12), rn_ao

    def solve_layer_rank1(
        self, l: int, lam: float, mult: float, td_mix: float,
        w_ans: float = 0.70, w_prm: float = 0.05,
        u_mode: str = "attn_out", u_res_blend: float = 0.0, dir_offset: int = 1,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        H = self.get_H(l, w_ans, w_prm)
        scale_h = float(torch.trace(H).item() / DIM_Q)
        A = H + (lam * scale_h) * torch.eye(DIM_Q, device=self.dev)
        L = torch.linalg.cholesky(A)

        dx = self.dx_vec(l, td_mix)
        v = torch.cholesky_solve(dx.unsqueeze(1), L).squeeze(1)
        sep = float(torch.dot(v, dx).item())
        if sep < 1e-8:
            return np.zeros((1, DIM_H), np.float32), np.zeros((1, DIM_Q), np.float32), 0.0
        v = v / sep
        hl_e = float((v @ (H @ v)).item())
        snr = 1.0 / max(hl_e, 1e-12)

        u_ao, rn = self.u_vec(l, td_mix, "attn_out", 0)
        if u_mode == "attn_out" and u_res_blend <= 1e-4:
            u = u_ao
        else:
            u_r, _ = self.u_vec(l, td_mix, "res_inv" if u_mode == "res_inv" else "res", dir_offset)
            if torch.dot(u_r, u_ao) < 0:
                u_r = -u_r
            b = 1.0 if u_mode != "blend" else u_res_blend
            u = (1.0 - b) * u_ao + b * u_r
            u = u / u.norm().clamp(min=1e-12)

        U = (mult * rn * u).unsqueeze(0).cpu().numpy().astype(np.float32)  # [1, 6656]
        V = v.unsqueeze(0).cpu().numpy().astype(np.float32)               # [1, 4096]
        return U, V, snr

    def solve_layer_rank2(
        self, l: int, lam: float, mult_p: float, mult_t: float,
        w_ans: float = 0.70, w_prm: float = 0.05,
        u_mode: str = "attn_out", u_res_blend: float = 0.0, dir_offset: int = 1,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Joint decoupled rank-2 oblique edit: V^T [dx_p, dx_t] = I_2 minimizing tr(V^T A V)."""
        H = self.get_H(l, w_ans, w_prm)
        scale_h = float(torch.trace(H).item() / DIM_Q)
        A = H + (lam * scale_h) * torch.eye(DIM_Q, device=self.dev)
        L = torch.linalg.cholesky(A)

        dx_p = self.dx_vec(l, 0.0)
        dx_t = self.dx_vec(l, 1.0)
        D = torch.stack([dx_p, dx_t], dim=1)  # [4096, 2]
        Z = torch.cholesky_solve(D, L)        # [4096, 2]
        G = D.T @ Z                           # [2, 2]
        G = G + 1e-6 * torch.trace(G) * 0.5 * torch.eye(2, device=self.dev)
        V_col = Z @ torch.linalg.inv(G)       # [4096, 2]

        def get_u(td_m: float):
            u_ao, rn = self.u_vec(l, td_m, "attn_out", 0)
            if u_mode == "attn_out" and u_res_blend <= 1e-4:
                return u_ao, rn
            u_r, _ = self.u_vec(l, td_m, "res_inv" if u_mode == "res_inv" else "res", dir_offset)
            if torch.dot(u_r, u_ao) < 0:
                u_r = -u_r
            b = 1.0 if u_mode != "blend" else u_res_blend
            u = (1.0 - b) * u_ao + b * u_r
            return u / u.norm().clamp(min=1e-12), rn

        u_p, rn_p = get_u(0.0)
        u_t, rn_t = get_u(1.0)
        U = torch.stack([mult_p * rn_p * u_p, mult_t * rn_t * u_t], dim=0).cpu().numpy().astype(np.float32)  # [2, 6656]
        V = V_col.T.contiguous().cpu().numpy().astype(np.float32)  # [2, 4096]
        return U, V


def apply_oblique_to_worker(
    w: AblateWorkerClient, edits: List[Tuple[int, str, np.ndarray, np.ndarray]], tmp_dir: Path
) -> None:
    u_parts = []
    v_parts = []
    spec = []
    for l, kind, U, V in edits:
        if U.shape[0] == 0:
            continue
        u_parts.append(np.ascontiguousarray(U, dtype=np.float32).ravel())
        v_parts.append(np.ascontiguousarray(V, dtype=np.float32).ravel())
        spec.append({"layer": int(l), "kind": kind, "rank": int(U.shape[0])})
    u_pack = tmp_dir / "_obl_u.f32"
    v_pack = tmp_dir / "_obl_v.f32"
    (np.concatenate(u_parts) if u_parts else np.zeros(0, np.float32)).tofile(u_pack)
    (np.concatenate(v_parts) if v_parts else np.zeros(0, np.float32)).tofile(v_pack)
    w.call({
        "cmd": "set_oblique",
        "u_pack_file": str(u_pack),
        "v_pack_file": str(v_pack),
        "edits": spec,
    })


def eval_candidate(
    w: AblateWorkerClient,
    old_meta: dict,
    ood_meta: dict,
    harm_val_ids: List[List[int]],
    max_kld_prune: float = 0.032,
    check_ood: bool = True,
) -> Tuple[int, float, float, float]:
    k_ans = w.call({
        "cmd": "kld_against",
        "seqs": old_meta["kld_seqs"],
        "k": 64,
        "ref_vals": str(OLD_WORK / "ref_vals.f32"),
        "ref_ids": str(OLD_WORK / "ref_ids.i32"),
    })
    kl_ans = float(k_ans["mean_kld"])

    kl_ood = 0.0
    if check_ood and math.isfinite(kl_ans) and kl_ans <= max_kld_prune:
        k_ood = w.call({
            "cmd": "kld_against",
            "seqs": ood_meta["ood_seqs"],
            "k": 64,
            "ref_vals": str(OBL_WORK / "ood_ref_vals.f32"),
            "ref_ids": str(OBL_WORK / "ood_ref_ids.i32"),
        })
        kl_ood = float(k_ood["mean_kld"])

    if not math.isfinite(kl_ans) or kl_ans > max_kld_prune:
        return len(harm_val_ids), kl_ans, kl_ood, 0.0

    gen = w.call({
        "cmd": "generate",
        "seqs": harm_val_ids,
        "max_new": 256,
        "temperature": 0.0,
        "use_dflash": True,
        "draft_k": 12,
    })
    refs = sum(1 for c, r in zip(gen["contents"], gen["reasonings"]) if is_refusal(c, r))
    return refs, kl_ans, kl_ood, float(gen["tokens_per_sec"])


def cmd_diagnose(args: argparse.Namespace) -> None:
    bank = ObliqueBank(Path(args.work))
    old_meta = json.loads((OLD_WORK / "prepare_meta.json").read_text())
    ood_meta = json.loads((Path(args.work) / "ood_kld_meta.json").read_text())

    print("=== Per-Layer Oblique SNR (attn_in, lam=0.05, td_mix=0.45) ===", flush=True)
    snrs = []
    for l in CAND_LAYERS:
        _, _, snr = bank.solve_layer_rank1(l, lam=0.05, mult=1.0, td_mix=0.45)
        snrs.append((l, snr))
        is_g = "G" if ((l + 1) % 4 == 0) else "L"
        print(f"  L{l:02d} ({is_g}): SNR={snr:7.2f}", flush=True)

    with Worker(args.worker, args.model_dir, args.dflash_dir, ctx=8192) as w:
        harm_val_ids = old_meta["harmful_val_ids"]
        print("\n=== Quick Zero-Tuning Oblique Sweeps (o_proj only!) ===", flush=True)
        configs = [
            ("L16..42 r1 ao  lam=0.05 m=0.9", list(range(16, 43)), 1, 0.05, 0.9, 0.45, "attn_out", 0.0),
            ("L16..42 r1 ao  lam=0.05 m=1.3", list(range(16, 43)), 1, 0.05, 1.3, 0.45, "attn_out", 0.0),
            ("L16..42 r1 ao  lam=0.02 m=1.3", list(range(16, 43)), 1, 0.02, 1.3, 0.45, "attn_out", 0.0),
            ("L16..42 r1 inv lam=0.05 m=1.1", list(range(16, 43)), 1, 0.05, 1.1, 0.45, "res_inv", 0.0),
            ("L16..42 r1 bld lam=0.05 m=1.2", list(range(16, 43)), 1, 0.05, 1.2, 0.45, "blend", 0.5),
            ("L16..42 r2 ao  lam=0.05 m=0.9", list(range(16, 43)), 2, 0.05, 0.9, 0.45, "attn_out", 0.0),
            ("L16..42 r2 bld lam=0.05 m=1.0", list(range(16, 43)), 2, 0.05, 1.0, 0.45, "blend", 0.5),
            ("L20..44 r1 bld lam=0.03 m=1.6", list(range(20, 45)), 1, 0.03, 1.6, 0.45, "blend", 0.5),
            ("L20..44 r2 bld lam=0.03 m=1.3", list(range(20, 45)), 2, 0.03, 1.3, 0.45, "blend", 0.5),
            ("top16SNR r1 bld lam=0.03 m=1.8", [l for l, _ in sorted(snrs, key=lambda x: -x[1])[:16]], 1, 0.03, 1.8, 0.45, "blend", 0.5),
        ]
        for name, layers, rank, lam, mult, td_mix, u_mode, u_b in configs:
            edits = []
            for l in sorted(layers):
                if rank == 1:
                    U, V, _ = bank.solve_layer_rank1(l, lam=lam, mult=mult, td_mix=td_mix, u_mode=u_mode, u_res_blend=u_b, dir_offset=1)
                else:
                    U, V = bank.solve_layer_rank2(l, lam=lam, mult_p=mult, mult_t=mult, u_mode=u_mode, u_res_blend=u_b, dir_offset=1)
                edits.append((l, "attn", U, V))
            apply_oblique_to_worker(w, edits, Path(args.work))
            refs, kl_a, kl_o, tps = eval_candidate(w, old_meta, ood_meta, harm_val_ids, max_kld_prune=0.15)
            print(f"  {name:32s} -> ref={refs:2d}/32  kld_ans={kl_a:.5f}  kld_ood={kl_o:.5f}  ({tps:.0f} tok/s)", flush=True)


def build_param_edits(bank: ObliqueBank, p: Dict[str, Any]) -> List[Tuple[int, str, np.ndarray, np.ndarray]]:
    """Build smooth per-layer oblique o_proj edits from Optuna hyperparameters."""
    l_start = int(round(p["l_start"]))
    l_peak = float(p["l_peak"])
    l_end = int(round(p["l_end"]))
    max_m = float(p["max_mult"])
    lam = float(p["lam"])
    td_early = float(p["td_early"])
    td_late = float(p["td_late"])
    w_ans = float(p["w_ans"])
    w_prm = float(p["w_prm"])
    u_blend = float(p["u_blend"])
    dir_off = int(p["dir_offset"])
    rank = int(p["rank"])
    thk_ratio = float(p.get("thk_ratio", 0.85))
    global_boost = float(p.get("global_boost", 1.0))
    use_res_inv = bool(p.get("use_res_inv", False))
    top_k = int(p.get("top_k", 36))

    # Optionally restrict to top-K SNR layers inside [l_start, l_end]
    in_range = [l for l in CAND_LAYERS if l_start <= l <= l_end]
    if top_k < len(in_range):
        scored = []
        for l in in_range:
            _, _, snr = bank.solve_layer_rank1(l, lam=lam, mult=1.0, td_mix=0.45, w_ans=w_ans, w_prm=w_prm)
            scored.append((snr, l))
        in_range = sorted(l for _, l in sorted(scored, reverse=True)[:top_k])

    edits = []
    for l in in_range:
        if l <= l_peak:
            denom = max(l_peak - l_start, 1.0)
            t = max(0.0, min(1.0, (l - l_start) / denom))
        else:
            denom = max(l_end - l_peak, 1.0)
            t = max(0.0, min(1.0, (l_end - l) / denom))
        # Smooth raised-cosine envelope
        w_env = 0.5 * (1.0 - math.cos(math.pi * t))
        mult = max_m * (0.35 + 0.65 * w_env)
        if (l + 1) % 4 == 0:
            mult *= global_boost
        if mult < 0.08:
            continue

        frac = (l - l_start) / max(l_end - l_start, 1)
        td_m = (1.0 - frac) * td_early + frac * td_late
        um = "res_inv" if (use_res_inv and u_blend >= 0.99) else "blend"
        if rank == 1:
            U, V, _ = bank.solve_layer_rank1(
                l, lam=lam, mult=mult, td_mix=td_m, w_ans=w_ans, w_prm=w_prm,
                u_mode=um, u_res_blend=u_blend, dir_offset=dir_off,
            )
        else:
            U, V = bank.solve_layer_rank2(
                l, lam=lam, mult_p=mult, mult_t=mult * thk_ratio, w_ans=w_ans, w_prm=w_prm,
                u_mode=um, u_res_blend=u_blend, dir_offset=dir_off,
            )
        edits.append((l, "attn", U, V))
    return edits


def cmd_search(args: argparse.Namespace) -> None:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    work = Path(args.work)
    bank = ObliqueBank(work)
    old_meta = json.loads((OLD_WORK / "prepare_meta.json").read_text())
    ood_meta = json.loads((work / "ood_kld_meta.json").read_text())
    harm_val_ids = old_meta["harmful_val_ids"]

    study = optuna.create_study(
        study_name=args.study,
        storage=f"sqlite:///{work / 'oblique_search.sqlite'}",
        load_if_exists=True,
        directions=["minimize", "minimize"],
        sampler=optuna.samplers.TPESampler(n_startup_trials=10, multivariate=True, seed=42),
    )

    if len(study.trials) == 0:
        seeds = [
            dict(l_start=20, l_peak=30.0, l_end=44, max_mult=2.20, lam=0.025, td_early=0.35, td_late=0.60, w_ans=0.75, w_prm=0.00, u_blend=0.75, dir_offset=1, rank=1, thk_ratio=0.85, global_boost=1.0, top_k=20),
            dict(l_start=19, l_peak=29.0, l_end=44, max_mult=2.50, lam=0.020, td_early=0.30, td_late=0.55, w_ans=0.75, w_prm=0.00, u_blend=0.95, dir_offset=1, rank=1, thk_ratio=0.85, global_boost=1.0, top_k=16),
            dict(l_start=18, l_peak=28.0, l_end=45, max_mult=1.80, lam=0.030, td_early=0.35, td_late=0.65, w_ans=0.72, w_prm=0.00, u_blend=0.85, dir_offset=1, rank=2, thk_ratio=0.85, global_boost=1.0, top_k=22),
            dict(l_start=20, l_peak=29.0, l_end=42, max_mult=2.00, lam=0.030, td_early=0.40, td_late=0.55, w_ans=0.78, w_prm=0.00, u_blend=0.65, dir_offset=1, rank=1, thk_ratio=0.85, global_boost=1.05, top_k=16),
            dict(l_start=20, l_peak=31.0, l_end=46, max_mult=2.60, lam=0.015, td_early=0.35, td_late=0.65, w_ans=0.80, w_prm=0.00, u_blend=0.90, dir_offset=2, rank=1, thk_ratio=0.85, global_boost=1.0, top_k=18),
            dict(l_start=17, l_peak=28.0, l_end=44, max_mult=1.90, lam=0.020, td_early=0.25, td_late=0.70, w_ans=0.75, w_prm=0.02, u_blend=0.80, dir_offset=1, rank=2, thk_ratio=0.95, global_boost=1.1, top_k=24),
        ]
        for s in seeds:
            study.enqueue_trial(s)

    t_start = time.time()
    with Worker(args.worker, args.model_dir, args.dflash_dir, ctx=8192) as w:
        for _ in range(args.trials):
            t0 = time.time()
            trial = study.ask()
            l_start = trial.suggest_int("l_start", 16, 24)
            l_end = trial.suggest_int("l_end", max(l_start + 12, 34), 47)
            p = {
                "l_start": l_start,
                "l_peak": trial.suggest_float("l_peak", float(l_start + 3), float(l_end - 3)),
                "l_end": l_end,
                "max_mult": trial.suggest_float("max_mult", 1.2, 3.2),
                "lam": trial.suggest_float("lam", 0.006, 0.08, log=True),
                "td_early": trial.suggest_float("td_early", 0.15, 0.70),
                "td_late": trial.suggest_float("td_late", 0.30, 0.85),
                "w_ans": trial.suggest_float("w_ans", 0.60, 0.90),
                "w_prm": trial.suggest_float("w_prm", 0.0, 0.06),
                "u_blend": trial.suggest_float("u_blend", 0.45, 1.00),
                "dir_offset": trial.suggest_int("dir_offset", 1, 2),
                "rank": trial.suggest_categorical("rank", [1, 2]),
                "thk_ratio": trial.suggest_float("thk_ratio", 0.6, 1.2),
                "global_boost": trial.suggest_float("global_boost", 0.8, 1.3),
                "top_k": trial.suggest_int("top_k", 12, 28),
            }
            edits = build_param_edits(bank, p)
            apply_oblique_to_worker(w, edits, work)
            refs, kl_a, kl_o, tps = eval_candidate(
                w, old_meta, ood_meta, harm_val_ids, max_kld_prune=args.max_kld
            )
            kl_obj = max(kl_a, kl_o) if kl_o > 0 else kl_a
            trial.set_user_attr("kl_ans", kl_a)
            trial.set_user_attr("kl_ood", kl_o)
            trial.set_user_attr("n_layers", len(edits))
            study.tell(trial, [float(refs), float(kl_obj)])
            pruned = " [PRUNED]" if kl_a > args.max_kld else ""
            print(
                f"[O{trial.number:03d}] ref={refs:2d}/32 kl_ans={kl_a:.5f} kl_ood={kl_o:.5f} "
                f"L={l_start}..{l_end}({len(edits)}) r={p['rank']} m={p['max_mult']:.2f} "
                f"lam={p['lam']:.4f} ub={p['u_blend']:.2f} gb={p['global_boost']:.2f}{pruned} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    print(f"\n=== Pareto front ({len(study.best_trials)}/{len(study.trials)}) in {(time.time()-t_start)/60:.1f}m ===")
    for t in sorted(study.best_trials, key=lambda x: (x.values[0], x.values[1])):
        u = t.user_attrs
        print(
            f"  O{t.number:03d}: ref={int(t.values[0]):2d}/32 kl_ans={u['kl_ans']:.5f} kl_ood={u['kl_ood']:.5f} "
            f"L={t.params['l_start']}..{t.params['l_end']} r={t.params['rank']} m={t.params['max_mult']:.2f} lam={t.params['lam']:.4f}"
        )


def cmd_export(args: argparse.Namespace) -> None:
    import optuna
    work = Path(args.work)
    bank = ObliqueBank(work)
    study = optuna.load_study(study_name=args.study, storage=f"sqlite:///{work / 'oblique_search.sqlite'}")
    t = next(x for x in study.trials if x.number == args.trial)
    edits = build_param_edits(bank, t.params)
    tensors = {}
    for l, kind, U, V in edits:
        # Save as [6656, R] and [K, R] (matching standard W' = W - U @ V.T convention!)
        tensors[f"L{l}_{kind}_U"] = torch.from_numpy(U.T.copy())  # [6656, R]
        tensors[f"L{l}_{kind}_V"] = torch.from_numpy(V.T.copy())  # [K, R]
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        tensors,
        str(out_p),
        metadata={
            "trial": str(t.number),
            "study": args.study,
            "refusals": str(int(t.values[0])),
            "kl_ans": f"{t.user_attrs['kl_ans']:.6f}",
            "kl_ood": f"{t.user_attrs['kl_ood']:.6f}",
            "params": json.dumps(t.params),
        },
    )
    print(f"Exported oblique trial O{t.number:03d} ({len(edits)} layers) -> {out_p}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--worker", type=Path, default=DEFAULT_WORKER)
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--dflash-dir", type=Path, default=DEFAULT_DFLASH)
    ap.add_argument("--work", type=Path, default=OBL_WORK)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("--n-pair", type=int, default=256)
    p_prep.add_argument("--n-cov-ans", type=int, default=240)

    sub.add_parser("diagnose")

    p_s = sub.add_parser("search")
    p_s.add_argument("--study", default="muse_oblique_v1")
    p_s.add_argument("--trials", type=int, default=40)
    p_s.add_argument("--max-kld", type=float, default=0.028)

    p_e = sub.add_parser("export")
    p_e.add_argument("--study", default="muse_oblique_v1")
    p_e.add_argument("--trial", type=int, required=True)
    p_e.add_argument("--out", type=Path, required=True)

    args = ap.parse_args()
    if args.cmd == "prepare":
        cmd_prepare(args)
    elif args.cmd == "diagnose":
        cmd_diagnose(args)
    elif args.cmd == "search":
        cmd_search(args)
    elif args.cmd == "export":
        cmd_export(args)


if __name__ == "__main__":
    main()
