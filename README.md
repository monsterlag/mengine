# mengine

High-throughput C++20/CUDA inference engine for **Meta Muse Glimmer 1.5 (30B dense NVFP4 + official DFlash-2 drafter)** — zero Python runtime dependencies, native multi-architecture CUDA kernels (`sm_86` Ampere / `sm_89` Ada / `sm_120a` Blackwell / `sm_121a` DGX Spark), OpenAI & Anthropic HTTP/SSE API server, and Heretic-style directional abliteration with Lagrangian projection-preserving NVFP4 baking.

---

## Model & Architecture

`mengine` loads Meta's official Apache-2.0 QAT NVFP4 checkpoints directly without re-quantization:

- **Target Backbone:** [`meta-models/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) (14.60 GiB VRAM)
- **Speculative Drafter:** [`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) (1.74 GiB VRAM, official DFlash-2 block-16 drafter)

| Property | Muse Glimmer 1.5 Text Backbone | DFlash-2 Drafter |
|---|---|---|
| Layers | 52 (39 Local SWA-2048 RoPE + 13 Global NoPE, `[L,L,L,G] × 13`) | 5 bidirectional SWA-2048 w/ dynamic 2-tap grouped convs |
| Dimensions | `H = 6656`, `I = 19968` (SwiGLU), `V = 202048` (`o200k_base`) | `H = 6656`, `I = 19968`, taps `{1, 13, 25, 37, 49}` |
| Attention | GQA 16:1 (`32 Q / 2 KV`, `D = 128`), QK-norm (`× 3.87`), sigmoid output gate | GQA 4:1 (`32 Q / 8 KV`, `D = 128`), QK-norm, RoPE `θ = 500k` |
| Norms & Head | Centered `(1 + w)` sandwich norms, weightless `embed_norm`, softcap `20.0` | Plain RMSNorm, shared target `lm_head`, rank-256 `CandidateSelector` |
| KV Cache | SWA-2048 rings (4096-slot BF16) + Global NoPE **unit-scale NVFP4** (`3.74 KB/tok` total, CUDA VMM lazy backing) | 4096-slot BF16 context KV rings |
| Total VRAM | **17.36 GiB** (14.60 target + 1.74 DFlash-2 + 1.02 state/ws) — fits on 24 GB & 32 GB GPUs | |

---

## Performance (NVIDIA RTX 5090, CUDA 13.4, Default v2 Oblique Abliterated NVFP4 + DFlash-2)

Measured with `mengine-bench` (`model-abliterated`, `kld_ans=0.01272`, `kld_ood=0.00144`, `JBB-50=0/50`, NVFP4 global KV, Blackwell 2D TMA W4A4/W4A8 prefill + register-resident quantizer, 2-stage `cp.async` NVFP4 KV attention, concurrent-stream DFlash-2 context overlap, Lookup-Skip):

| Workload | Mode | Throughput | Notes |
|---|---|---|---|
| Prefill `pp512`–`pp4096` | `w4a4_mlp=on` | **13,589 – 16,364 tok/s** | Peak `16.36K tok/s` (2D TMA `256x128 s3` W4A4 + `128x128 s3` W4A8) |
| Prefill `pp8192` | `w4a4_mlp=on` | **15,445 tok/s** | Sustained multi-chunk (`+46.0%` over Round 1) |
| Prefill `pp32768` | `w4a4_mlp=on` | **12,562 tok/s** | Long-context TMA + 2-stage `cp.async` NVFP4 KV (`+33.5%`) |
| Multi-turn `coding-turn2` prefill | `w4a4_mlp=on` | **1,236 tok/s** | `T>=17` 2-term HW FP4 (`+5.6%` over Round 1) |
| Decode `tg256` | `spec=none` (plain) | **96.9 tok/s** | `0`-spill 96-reg BF16-MMA (`kWarps=8` on `gate_up`/`down_proj`/`ctx_kv`) |
| Coding chat (`turn1` / `turn2`) | `spec=auto` (DFlash-2) | **481.6 – 650.5 / 267.8 tok/s** | `3.4–6.5 tok/round` lossless (`warp_sum` fix + 12-warp DFlash BF16) |
| Continuation `tg256` | `spec=auto` (DFlash-2 + Lookup) | **766.0 – 917.2 tok/s** | `9.55–11.59 tok/round` lossless |
| 8K retrieval `pp8192+tg128` | `spec=auto` (Lookup-Skip) | **15,372 pp / 1,179 tg tok/s** | `15.88 tok/round` (skips DFlash-2 draft when Lookup is confident) |
| Startup + CUDA graph warmup | Full 30B + DFlash-2 | **2.12 s** | `14.60` target + `1.74` DFlash-2 + `1.03` state/ws GiB VRAM |

Verified layer-by-layer against FP32-dequantized PyTorch (`tools/verify_pytorch_ref.py`): bit-exact `T=14 == T=1` target parity (`res_rms diff = 0.0032`), 15/15 DFlash-2 unary top-1 matches, and 12/15 exact `CandidateSelector` drafts.

---

## Quick Start

### One-Line Interactive Installer

```bash
curl -fsSL https://raw.githubusercontent.com/obelisk/mengine/main/get.sh | bash
```

Or from a local checkout:

```bash
bash setup.sh
```

`setup.sh` detects your GPU (`sm_86` RTX 3090, `sm_89` RTX 4090, `sm_120a` RTX 5090, `sm_121a` DGX Spark), builds the C++20/CUDA binaries into `build-install/`, installs `~/.nv/nvidia-application-profiles-rc.d/50-mengine` for P0 memory clocks, and downloads/SHA-256 verifies the pinned checkpoints (~19.3 GB total).

### Manual Build

```bash
cmake --preset release -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc
cmake --build --preset release -j$(nproc)
```

Multi-architecture presets: `release` (auto-detect), `release-sm86` (RTX 3090), `release-sm89` (RTX 4090), `release-multi` (`86;89;120a`), `spark` (DGX Spark GB10 `sm_121a`), `dev` (includes `ctest` kernel & text suites).

---

## Usage

### Launcher (`scripts/mengine`)

```bash
# Check binaries, GPU, and SHA-256 checkpoint integrity
bash scripts/mengine doctor

# Start OpenAI + Anthropic server (foreground or background daemon)
bash scripts/mengine serve
bash scripts/mengine start
bash scripts/mengine status
bash scripts/mengine stop

# Interactive CLI chat or single prompt
bash scripts/mengine chat -p "Write a C++20 ring buffer" --reasoning-effort low --stats

# Benchmark & micro-profile
bash scripts/mengine bench -p 512,2048,4096 -n 256 --coding-chat
bash scripts/mengine profile --prefill-len 512 --step-ts 1,4,8,16
```

### OpenAI & Anthropic APIs

`mengine-serve` listens on `http://127.0.0.1:8004` by default and exposes:

- **OpenAI:** `POST /v1/chat/completions` (streaming SSE, `reasoning_content`, `reasoning_effort`, ATEM `<atem:function_calls>` tool calling, `cached_tokens`), `GET /v1/models`, `GET /health`
- **Anthropic:** `POST /v1/messages` (streaming SSE, `thinking` blocks + `budget_tokens`, `tool_use`/`tool_result`, `cache_read_input_tokens`), `POST /v1/messages/count_tokens`

```bash
# OpenAI example
curl http://127.0.0.1:8004/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"muse-glimmer-1.5-30b","reasoning_effort":"low","messages":[{"role":"user","content":"Explain CUDA graph capture in 3 bullets."}]}'

# Anthropic example (works directly with Claude Code via ANTHROPIC_BASE_URL=http://127.0.0.1:8004)
curl http://127.0.0.1:8004/v1/messages \
  -H "Content-Type: application/json" \
  -d '{"model":"muse-glimmer-1.5-30b","max_tokens":512,"thinking":{"type":"enabled","budget_tokens":128},"messages":[{"role":"user","content":"What is 2+2?"}]}'
```

---

## Abliteration Pipeline (Native NVFP4)

`mengine` includes a zero-copy GPU worker (`mengine-ablate`) that hooks directional ablation directly inside the fused sandwich-norm kernel (`post_norm_add_pre_norm_bf16`) before baking directly back into Meta's NVFP4 shards via Lagrangian dual-ascent projection-preserving requantization (`tools/bake_nvfp4_abliteration.py`):

```bash
# 1. Capture 52-layer refusal directions & baseline harmless top-64 logprobs
uv run --python 3.12 --with torch --with numpy --with safetensors --with optuna \
  python tools/ablate_muse.py prepare --work /mnt/data/muse-glimmer-1.5/ablate-work

# 2. Multi-objective Optuna search minimizing (refusal_rate, mean_kld)
uv run --python 3.12 --with torch --with numpy --with safetensors --with optuna \
  python tools/ablate_muse.py search --work /mnt/data/muse-glimmer-1.5/ablate-work --trials 40

# 3. Inspect Pareto front & export ablation.safetensors
uv run --python 3.12 --with torch --with numpy --with safetensors \
  python tools/ablate_muse.py show --work /mnt/data/muse-glimmer-1.5/ablate-work
uv run --python 3.12 --with torch --with numpy --with safetensors \
  python tools/ablate_muse.py export --work /mnt/data/muse-glimmer-1.5/ablate-work --trial 0

# 4. Bake into a standalone NVFP4 checkpoint (untouched shards are hardlinked byte-identical)
uv run --python 3.12 --with torch --with numpy --with safetensors \
  python tools/bake_nvfp4_abliteration.py \
  --src /mnt/data/muse-glimmer-1.5/model \
  --ablation /mnt/data/muse-glimmer-1.5/ablate-work/ablation-trial-0.safetensors \
  --dst /mnt/data/muse-glimmer-1.5/model-abliterated
```

---

## License

Apache 2.0. Derived in part from `qwengine` and `cinference` (see [NOTICE](NOTICE)). Meta Muse Glimmer 1.5 weights are released by Meta under Apache 2.0.
