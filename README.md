<div align="center">

# mengine

**High-throughput C++20 / CUDA inference engine for Meta Muse Glimmer 1.5 (30B NVFP4) on NVIDIA Blackwell, Ada, Ampere, and DGX Spark GPUs.**

[![Version](https://img.shields.io/badge/Version-1.1-00C853.svg?style=flat-square)](https://github.com/satellitedown/mengine/releases/tag/v1.1)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg?style=flat-square)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-13.4+-76B900.svg?style=flat-square&logo=nvidia&logoColor=white)](#supported-gpus)
[![Architecture](https://img.shields.io/badge/Arch-sm__86_|_sm__89_|_sm__120a_|_sm__121a-111111.svg?style=flat-square)](#supported-gpus)
[![NVFP4 Model](https://img.shields.io/badge/%F0%9F%A4%97-NVFP4_v2_Model-FFD21E.svg?style=flat-square)](https://huggingface.co/satellitedown/Muse-Glimmer-1.5-30B-NVFP4-Abliterated)
[![GGUF Models](https://img.shields.io/badge/%F0%9F%A4%97-Abliterated_GGUFs-FFD21E.svg?style=flat-square)](https://huggingface.co/satellitedown/Muse-Glimmer-1.5-30B-Abliterated-GGUF)

[Quick Start](#quick-start) · [Benchmarks](#benchmarks) · [Model Quality](#model-quality-abliterated-v2) · [Features](#features) · [Supported GPUs](#supported-gpus) · [Developer Guide](#developer-guide)

</div>

---

## Quick Start

One command detects your GPU, prepares CUDA 13.4 / CMake / Ninja, builds the C++ engine, and downloads the pinned Abliterated v2 NVFP4 checkpoint + **DFlash-2** drafter (~19.3 GB total, auto-enabled):

```bash
curl -fsSL https://raw.githubusercontent.com/satellitedown/mengine/main/get.sh | bash
```

Pick **1** to install + download, then **5** to add the `mengine` CLI:

```bash
mengine start    # OpenAI + Anthropic API on http://127.0.0.1:8004/v1
mengine status   # check /health, /v1/models, and GPU memory
mengine logs -f  # stream server logs
mengine stop     # stop server and free VRAM
mengine update   # pull updates, rebuild, and delta-download changed shards only
```

---

## Benchmarks

### RTX 5090 (`sm_120a`, 32 GB, `--kv nvfp4 --spec auto --prefill-chunk 4096`)

| Workload | No Spec | DFlash-2 + Lookup (`auto`) | Notes |
| :--- | :---: | :---: | :--- |
| `coding-turn1` (greedy) | — | **482 – 651 tok/s** | `3.4 – 6.5 tok/round` |
| `coding-turn2` (greedy) | — | **268 tok/s** | `1,236 tok/s` multi-turn prefill |
| `tg256` (continuation) | **97 tok/s** | **766 – 917 tok/s** | `9.6 – 11.6 tok/round` |
| `pp8192 + tg128` (retrieval) | — | **1,179 tok/s** | `15.88 tok/round` (Lookup-Skip) |

| Prefill Scaling (`w4a4_mlp=on`, 2D TMA) | `pp512` | `pp2048` | `pp4096` | `pp8192` | `pp32768` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **RTX 5090** | 13,589 tok/s | **16,364 tok/s** | **16,358 tok/s** | 15,445 tok/s | 12,562 tok/s |

> All default modes are **100% lossless** (exact speculative verification). Fits in **`17.36 GiB` VRAM** text-only (`--no-vision`) or **`18.97 GiB` VRAM** with native vision enabled (`14.60` target + `1.74` DFlash-2 + `1.61` 50L vision tower + `1.02` state/workspace).

---

## Model Quality (Abliterated v2)

`mengine` ships with [`satellitedown/Muse-Glimmer-1.5-30B-NVFP4-Abliterated`](https://huggingface.co/satellitedown/Muse-Glimmer-1.5-30B-NVFP4-Abliterated) (**v2 Oblique Ridge-LDA**), applying 18 rank-1 `o_proj` edits and zero MLP edits while keeping 4 of 5 safetensors shards byte-identical to Meta's official [`meta-models/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4).

| Metric | Untouched Base | **Abliterated v2 (Default)** |
| :--- | :---: | :---: |
| **Refusals (`JBB-50`)** | — | **`0/50` (`0.0%`)** |
| **KL Divergence vs Base (`ans`)** | `0.00000` | **`0.01272`** |
| **KL Divergence vs Base (`OOD`)** | `0.00000` | **`0.00144`** |
| **Weight Edits** | — | **`18` rank-1 `o_proj` · `0` MLP · `4/5` shards untouched** |

> Prefer untouched Meta weights? Set `MENGINE_BASE_MODEL=1` (or pass `--base` to `mengine download` / `--model-dir` to `meta-models/Muse-Glimmer-1.5-30B-NVFP4`).
> Using `llama.cpp`, Ollama, or LM Studio? Companion GGUFs are at [`satellitedown/Muse-Glimmer-1.5-30B-Abliterated-GGUF`](https://huggingface.co/satellitedown/Muse-Glimmer-1.5-30B-Abliterated-GGUF).

---

## Features

| Capability | Details |
| :--- | :--- |
| **Fast Speculative Decode** | Auto-enabled official **DFlash-2** (block-16) + suffix Lookup & Lookup-Skip (`482 – 1,179 tok/s` lossless on RTX 5090). |
| **Blackwell 2D TMA & NVFP4** | Native warp-specialized 2D TMA W4A4 / 2-term W4A8 prefill (`16.4K tok/s`), register-resident activation quantization, and zero-spill BF16-MMA decode. |
| **Demand-Paged 128K Context** | 39 SWA-2048 BF16 rings + 13 Global NoPE **unit-scale NVFP4 KV** layers (`3.74 KB/tok`) with CUDA VMM lazy backing (`--ctx auto`). |
| **Prefix & Disk KV Cache** | Multi-branch linear prefix snapshots + opt-in persistent disk KV cache across restarts (`--kv-cache-dir`). |
| **Native CUDA Vision** | Auto-loaded 50-layer MXFP8/NVFP4 ViT (`1.61 GiB` VRAM, ~38 ms for `640x480` on RTX 5090), Lanczos-3 preprocessing, vision-safe prefix caching, OpenAI `image_url`, Anthropic `image`, and CLI `--image` (`--no-vision` to disable). |
| **OpenAI & Anthropic APIs** | Streaming SSE `/v1/chat/completions` and `/v1/messages` (Claude Code compatible), `reasoning_effort` (`xhigh`/`high`/`medium`/`low`/`off`), and ATEM tool calling. |
| **Zero-Copy Native Abliteration** | Built-in GPU worker (`mengine-ablate`) + Oblique Ridge-LDA & Lagrangian NVFP4 baking (`tools/oblique_muse.py`, `tools/bake_oblique.py`). |

---

## Supported GPUs

Requires Linux (`x86_64` or `aarch64`), >= 24 GB VRAM, NVIDIA driver >= 580 (CUDA 13.4), and >= 32 GB RAM. The installer (`bash setup.sh`) auto-detects your GPU or accepts `MENGINE_CUDA_ARCH=auto|86|89|120a|121a`.

| GPU Family | Arch | Default Profile | Notes |
| :--- | :---: | :---: | :--- |
| **RTX 5090 / RTX PRO 6000** | `sm_120a` | `128K` ctx · chunk `4096` · `nvfp4` | Native 2D TMA W4A4/W4A8 + FP4 kernels (`17.4 GiB` VRAM) |
| **RTX 4090 / L40S** | `sm_89` | `64K` ctx · chunk `2048` · `nvfp4` | Ada FP8 + PRMT NVFP4 kernels |
| **RTX 3090 / 3090 Ti / A6000** | `sm_86` | `64K` ctx · chunk `2048` · `nvfp4` | Ampere MMA + PRMT NVFP4 kernels |
| **NVIDIA DGX Spark (GB10)** | `sm_121a` | `128K` ctx · chunk `4096` · `nvfp4` | Native Linux `aarch64`, 128 GB unified memory (`--preset spark`) |

---

## Developer Guide

<details>
<summary><strong>Manual Build &amp; Tests</strong></summary>

```bash
# Blackwell sm_120a (auto-detects installed GPU)
cmake --preset release -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc
cmake --build --preset release -j

# Ampere sm_86 (RTX 3090) | Ada sm_89 (RTX 4090) | Multi-GPU | DGX Spark sm_121a
cmake --preset release-sm86 -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc && cmake --build --preset release-sm86 -j
cmake --preset release-sm89 -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc && cmake --build --preset release-sm89 -j
cmake --preset release-multi -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc && cmake --build --preset release-multi -j
cmake --preset spark && cmake --build --preset spark -j

# Build & run unit tests
cmake --preset dev -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc
cmake --build --preset dev -j && ctest --preset dev --output-on-failure
```

</details>

<details>
<summary><strong>Native Windows Build (MSVC + CUDA, no WSL/Docker)</strong></summary>

Requires Windows 11 (x86_64), Python 3.10+, and Visual Studio 2022 Build Tools with the "Desktop development with C++" workload. The setup script installs a private CUDA 13.4 toolkit (the pinned versions from `runtime-manifest.json`), CMake and Ninja into `.toolchain\` — nothing system-wide. WebP input images are unsupported on Windows (the vision loader's `libwebp.so` dlopen degrades gracefully); PNG/JPEG/BMP/GIF/TGA work as on Linux.

```bat
rem Once: private toolchain in .toolchain\ + cuBLAS import libraries
powershell -ExecutionPolicy Bypass -File scripts\windows\setup-toolchain.ps1

rem Build (auto-detects the GPU via nvidia-smi; pass 86, 89 or 120a to override)
scripts\windows\build.bat
```

Output: `build\apps\mengine-serve.exe`, `mengine.exe`, `mengine-bench.exe`, `mengine-profile.exe`, `mengine-ablate.exe`, with the CUDA runtime DLLs copied next to them.

```bat
build\apps\mengine-serve.exe --model-dir C:\path\to\Muse-Glimmer-1.5-30B-NVFP4-Abliterated --dflash-dir C:\path\to\Muse-Glimmer-1.5-30B-NVFP4-Abliterated\dflash2 --host 127.0.0.1 --port 8004 --ctx auto
```

</details>

<details>
<summary><strong>Direct Server, CLI &amp; Benchmark Commands</strong></summary>

```bash
# OpenAI (/v1/chat/completions) & Anthropic (/v1/messages) server
./build/apps/mengine-serve \
  --model-dir /path/to/Muse-Glimmer-1.5-30B-NVFP4-Abliterated \
  --dflash-dir /path/to/Muse-Glimmer-1.5-30B-NVFP4-Abliterated/dflash2 \
  --host 127.0.0.1 --port 8004 --ctx auto

# Interactive CLI / single prompt / vision
mengine chat -p "Write a C++20 lock-free ring buffer" --reasoning-effort low --stats
mengine chat --image screenshot.png -p "Describe this image" --stats

# Prefill, decode, and DFlash-2 coding-chat benchmarks
mengine bench -p 512,2048,4096 -n 256 --coding-chat

# Diagnostics & SHA-256 checkpoint verification
mengine doctor
```

</details>

<details>
<summary><strong>Abliteration &amp; NVFP4 Baking Pipeline</strong></summary>

```bash
# 1. Capture 52-layer refusal directions & baseline harmless logprobs
uv run --python 3.12 --with torch --with numpy --with safetensors --with optuna \
  python tools/ablate_muse.py prepare --work /tmp/mengine-ablate

# 2. Multi-objective search minimizing (refusal_rate, mean_kld)
uv run --python 3.12 --with torch --with numpy --with safetensors --with optuna \
  python tools/ablate_muse.py search --work /tmp/mengine-ablate --trials 40

# 3. Export & bake directly into NVFP4 shards (untouched shards hardlinked byte-identical)
uv run --python 3.12 --with torch --with numpy --with safetensors \
  python tools/bake_nvfp4_abliteration.py \
  --src /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --ablation /tmp/mengine-ablate/ablation-trial-0.safetensors \
  --dst /path/to/Muse-Glimmer-1.5-30B-NVFP4-Abliterated
```

</details>

---

## Credits & License

- **Base Model & DFlash-2 Drafter:** [Meta](https://huggingface.co/meta-models) (`meta-models/Muse-Glimmer-1.5-30B-NVFP4`, `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`)
- **Engine Lineage:** Derived in part from [qwengine](https://github.com/satellitedown/qwengine) and [cinference](https://github.com/satellitedown/cinference)

Released under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for third-party attributions.
