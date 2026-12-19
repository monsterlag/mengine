#!/usr/bin/env bash
# Detect GPU architecture (sm_80/86/89/90a/100a/120a/121a), prepare build tools + CUDA 13.4,
# compile release mengine binaries into build-install/, write profile.env, and sync checkpoints.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"

fail() { printf 'Error: %s\n' "$*" >&2; exit 1; }

if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  cat <<'HELP'
Usage: bash scripts/install.sh [--download-only | --update-from COMMIT | --detect-gpu]

  (default)          detect GPU, prepare CMake/Ninja/CUDA, build release mengine into
                     build-install/, install NVIDIA P0 profile, and sync official NVFP4 weights.
  --download-only    only download/verify the pinned model + DFlash-2 checkpoints.
  --update-from REV  rebuild incremental changes and check checkpoint pins.
  --detect-gpu       print detected GPU architecture & serving profile and exit.

Environment variables:
  MENGINE_CUDA_ARCH        auto (default), 80, 86, 89, 90a, 100a, 120a, 121a, or "86;89;120a"
  MENGINE_VRAM_TIER        auto | 24g | 32g
  MENGINE_MODEL_DIR        existing model directory to reuse
  MENGINE_DFLASH_DIR       existing DFlash-2 directory to reuse (or "none")
  MENGINE_GPU_PROFILE      1 (default) installs ~/.nv/nvidia-application-profiles-rc.d/50-mengine
  MENGINE_USE_SYSTEM_CUDA  1 prefers system nvcc (/opt/cuda/bin/nvcc or PATH) over private wheel
HELP
  exit 0
fi

MODE=full
UPDATE_FROM=""
if [[ $# == 1 && "$1" == --download-only ]]; then
  MODE=download
elif [[ $# == 1 && "$1" == --detect-gpu ]]; then
  MODE=detect
elif [[ $# == 2 && "$1" == --update-from ]]; then
  MODE=update
  UPDATE_FROM="$2"
elif [[ $# != 0 ]]; then
  fail "Unexpected arguments; use --help."
fi

TOOLS="$ROOT/.tools/venv"
CUDA_HOME="$ROOT/.cuda-toolkit/nvidia/cu13"
BUILD="$ROOT/build-install"
PROFILE="$BUILD/profile.env"
CONFIG="$HOME/.config/mengine/env"
MIN_DRIVER=580
MIN_GPU_MIB=22528
HIGH_VRAM_MIB=30720

[[ "$(uname -s)" == Linux && ( "$(uname -m)" == x86_64 || "$(uname -m)" == aarch64 ) ]] \
  || fail "mengine requires Linux x86_64 or aarch64 with an NVIDIA GPU (>= 24 GB VRAM)."

map_cc_to_arch() {
  case "$1" in
    12.1) printf '121a' ;;
    12.0) printf '120a' ;;
    10.0) printf '100a' ;;
    9.0)  printf '90a' ;;
    8.9)  printf '89' ;;
    8.6)  printf '86' ;;
    8.0)  printf '80' ;;
    *)    printf '' ;;
  esac
}

arch_label() {
  case "$1" in
    121a|121)     printf 'Blackwell sm_%s (DGX Spark GB10)' "$1" ;;
    120a|120)     printf 'Blackwell sm_%s (RTX 5090 / RTX PRO 6000)' "$1" ;;
    100a|100)     printf 'Blackwell sm_%s (B200 / GB200)' "$1" ;;
    90a|90)       printf 'Hopper sm_%s (H100 / H200)' "$1" ;;
    89)           printf 'Ada sm_89 (RTX 4090 / L40S)' ;;
    86)           printf 'Ampere sm_86 (RTX 3090 / 3090 Ti / A6000)' ;;
    80)           printf 'Ampere sm_80 (A100)' ;;
    "86;89;120a") printf 'Multi-GPU fatbin (sm_86 + sm_89 + sm_120a)' ;;
    *)            printf 'CUDA arch %s' "$1" ;;
  esac
}

DETECTED_GPU_NAME=""
DETECTED_GPU_CC=""
DETECTED_GPU_MIB=0
DETECTED_ARCH=""
CUDA_ARCH=""
VRAM_TIER="32g"

if [[ "$MODE" != download ]]; then
  command -v nvidia-smi >/dev/null || fail "nvidia-smi not found. Install the NVIDIA driver first."
  gpus="$(nvidia-smi --query-gpu=index,name,compute_cap,memory.total,driver_version --format=csv,noheader,nounits)" \
    || fail "nvidia-smi failed."
  printf 'Detected GPU(s):\n%s\n' "$gpus"
  driver="$(head -n 1 <<< "$gpus" | awk -F', ' '{print $5}')"
  driver_major="${driver%%.*}"
  if [[ "$driver_major" =~ ^[0-9]+$ ]] && (( driver_major < MIN_DRIVER )); then
    fail "NVIDIA driver $driver is too old for CUDA 13 (need >= $MIN_DRIVER)."
  fi

  sys_mem_mib="$(awk '/^MemTotal:/ {printf "%d", $2 / 1024}' /proc/meminfo 2>/dev/null || echo 0)"
  best_score=-1
  best_vram=-1
  while IFS=',' read -r idx name cc mem drv; do
    name="${name#"${name%%[![:space:]]*}"}"; name="${name%"${name##*[![:space:]]}"}"
    cc="${cc#"${cc%%[![:space:]]*}"}"; cc="${cc%"${cc##*[![:space:]]}"}"
    mem="${mem#"${mem%%[![:space:]]*}"}"; mem="${mem%"${mem##*[![:space:]]}"}"
    mem_int="${mem%%.*}"
    [[ "$mem_int" =~ ^[0-9]+$ ]] || mem_int="$sys_mem_mib"
    mapped="$(map_cc_to_arch "$cc")"
    score=0
    if [[ -n "$mapped" ]]; then
      score=$(( 1000 + ${cc//./} ))
      (( mem_int >= MIN_GPU_MIB )) && score=$(( score + 10000 ))
    fi
    if (( score > best_score || (score == best_score && mem_int > best_vram) )); then
      best_score=$score
      best_vram=$mem_int
      DETECTED_GPU_NAME="$name"
      DETECTED_GPU_CC="$cc"
      DETECTED_GPU_MIB="$mem_int"
      DETECTED_ARCH="$mapped"
    fi
  done <<< "$gpus"

  if [[ -n "${MENGINE_CUDA_ARCH:-}" && "${MENGINE_CUDA_ARCH}" != auto ]]; then
    CUDA_ARCH="$MENGINE_CUDA_ARCH"
  elif [[ -n "$DETECTED_ARCH" ]]; then
    CUDA_ARCH="$DETECTED_ARCH"
  else
    CUDA_ARCH="120a"
  fi

  if [[ "${MENGINE_VRAM_TIER:-auto}" == 24g ]]; then
    VRAM_TIER="24g"
  elif [[ "${MENGINE_VRAM_TIER:-auto}" == 32g ]]; then
    VRAM_TIER="32g"
  elif (( DETECTED_GPU_MIB < HIGH_VRAM_MIB )); then
    VRAM_TIER="24g"
  else
    VRAM_TIER="32g"
  fi

  if [[ "$VRAM_TIER" == 24g ]]; then
    PROFILE_CTX=65536
    PROFILE_CHUNK=2048
  else
    PROFILE_CTX=131072
    PROFILE_CHUNK=4096
  fi

  printf 'Selected target: %s (%s, %d MiB VRAM -> tier %s, ctx=%d, chunk=%d)\n' \
    "$(arch_label "$CUDA_ARCH")" "$DETECTED_GPU_NAME" "$DETECTED_GPU_MIB" "$VRAM_TIER" "$PROFILE_CTX" "$PROFILE_CHUNK"
  [[ "$MODE" == detect ]] && exit 0
fi

# ---- Download-only shortcut ----
if [[ "$MODE" == download ]]; then
  python3 "$ROOT/scripts/download_model.py"
  exit 0
fi

# ---- Find nvcc (prefer system CUDA >= 13 if available, else install private CUDA 13.4 via uv) ----
NVCC_BIN=""
if [[ -x /opt/cuda/bin/nvcc ]]; then
  NVCC_BIN=/opt/cuda/bin/nvcc
elif command -v nvcc >/dev/null 2>&1; then
  NVCC_BIN="$(command -v nvcc)"
fi

if [[ -n "$NVCC_BIN" ]]; then
  nvcc_ver="$("$NVCC_BIN" --version | sed -n 's/.*release \([0-9]*\)\.\([0-9]*\).*/\1.\2/p' | head -n 1)"
  nvcc_maj="${nvcc_ver%%.*}"
  if [[ "$nvcc_maj" =~ ^[0-9]+$ ]] && (( nvcc_maj >= 13 )); then
    printf 'Using system CUDA compiler: %s (release %s)\n' "$NVCC_BIN" "$nvcc_ver"
  else
    NVCC_BIN=""
  fi
fi

if [[ -z "$NVCC_BIN" ]]; then
  printf 'Installing private CUDA 13.4 toolkit + build tools via uv...\n'
  if ! command -v uv >/dev/null 2>&1; then
    mkdir -p "$ROOT/.tools/bin"
    curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$ROOT/.tools/bin" UV_NO_MODIFY_PATH=1 sh
    export PATH="$ROOT/.tools/bin:$PATH"
  fi
  uv venv --quiet "$TOOLS" --python 3.12 2>/dev/null || uv venv --quiet "$TOOLS"
  mapfile -t build_pkgs < <(python3 -c 'import json; d=json.load(open("'"$ROOT/runtime-manifest.json"'")); print("\n".join(d["runtime"]["build_tools"] + ["huggingface_hub"]))')
  mapfile -t cuda_pkgs < <(python3 -c 'import json; d=json.load(open("'"$ROOT/runtime-manifest.json"'")); print("\n".join(d["runtime"]["cuda_packages"]))')
  uv pip install --quiet --python "$TOOLS/bin/python" "${build_pkgs[@]}"
  mkdir -p "$ROOT/.cuda-toolkit"
  uv pip install --quiet --python "$TOOLS/bin/python" --target "$ROOT/.cuda-toolkit" "${cuda_pkgs[@]}"
  export PATH="$TOOLS/bin:$CUDA_HOME/bin:$PATH"
  NVCC_BIN="$CUDA_HOME/bin/nvcc"
fi

CMAKE_BIN="$(command -v cmake || echo "$TOOLS/bin/cmake")"
NINJA_BIN="$(command -v ninja || echo "$TOOLS/bin/ninja")"
[[ -x "$CMAKE_BIN" ]] || fail "cmake not found."
[[ -x "$NINJA_BIN" ]] || fail "ninja not found."

# ---- Configure & Build Release ----
printf '\nBuilding mengine (Release, CMAKE_CUDA_ARCHITECTURES=%s)...\n' "$CUDA_ARCH"
"$CMAKE_BIN" -S "$ROOT" -B "$BUILD" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER="$NVCC_BIN" \
  -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
  -DMENGINE_BUILD_TESTS=OFF \
  -DMENGINE_BUILD_BENCH=ON
"$CMAKE_BIN" --build "$BUILD" -j"$(nproc)"

# ---- Write serving profile ----
cat >"$PROFILE" <<EOF
profile_host='127.0.0.1'
profile_port='8004'
profile_ctx='$PROFILE_CTX'
profile_prefill_chunk='$PROFILE_CHUNK'
profile_kv='nvfp4'
profile_spec='auto'
profile_model_id='muse-glimmer-1.5-30b-abliterated'
profile_directory='Muse-Glimmer-1.5-30B-NVFP4-Abliterated'
profile_cuda_arch='$CUDA_ARCH'
profile_vram_tier='$VRAM_TIER'
EOF

# ---- Optional NVIDIA P0 clock profile (driver >= 595) ----
if [[ "${MENGINE_GPU_PROFILE:-1}" != 0 && -f "$ROOT/tools/50-mengine" ]]; then
  mkdir -p "$HOME/.nv/nvidia-application-profiles-rc.d"
  cp "$ROOT/tools/50-mengine" "$HOME/.nv/nvidia-application-profiles-rc.d/50-mengine"
fi

# ---- Save explicit model dir into ~/.config/mengine/env if provided ----
if [[ -n "${MENGINE_MODEL_DIR:-}" ]]; then
  mkdir -p "$(dirname "$CONFIG")"
  {
    printf 'MENGINE_MODEL_DIR=%q\n' "$MENGINE_MODEL_DIR"
    [[ -n "${MENGINE_DFLASH_DIR:-}" ]] && printf 'MENGINE_DFLASH_DIR=%q\n' "$MENGINE_DFLASH_DIR"
  } >"$CONFIG"
fi

# ---- Sync / Verify pinned checkpoints ----
if [[ -z "${MENGINE_MODEL_DIR:-}" && -f "/mnt/data/muse-glimmer-1.5/model-abliterated/config.json" ]]; then
  printf '\nUsing local v2 Oblique abliterated checkpoint: /mnt/data/muse-glimmer-1.5/model-abliterated\n'
else
  printf '\nSyncing pinned Meta Muse Glimmer 1.5 NVFP4 + DFlash-2 checkpoints...\n'
  python3 "$ROOT/scripts/download_model.py"
fi

printf '\nDone! Built executables in %s/apps/:\n' "$BUILD"
ls -1 "$BUILD/apps/" | sed 's/^/  /'
printf '\nStart serving with:\n  bash %s/scripts/mengine serve\n' "$ROOT"
