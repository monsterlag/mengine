#!/usr/bin/env bash
# Detect GPU architecture (sm_80/86/89/90a/100a/120a/121a), prepare build tools + CUDA 13.4,
# compile release mengine binaries into build-install/, write profile.env, and sync checkpoints.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"

fail() { printf 'Error: %s\n' "$*" >&2; exit 1; }

if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  cat <<'HELP'
Usage: bash scripts/install.sh [--download-only | --update-from COMMIT | --detect-gpu]

  (default)          detect GPU, prepare CMake/Ninja/CUDA 13.4, build release mengine into
                     build-install/, install NVIDIA P0 profile, and sync Abliterated v2 NVFP4 + DFlash-2.
  --download-only    only download/verify the pinned model + DFlash-2 checkpoints.
  --update-from REV  rebuild incremental changes and verify/delta-download updated shards.
  --detect-gpu       print detected GPU architecture & serving profile and exit.

Environment variables:
  MENGINE_CUDA_ARCH        auto (default), 80, 86, 89, 90a, 100a, 120a, 121a, or "86;89;120a"
  MENGINE_VRAM_TIER        auto | 24g | 32g
  MENGINE_MODEL_DIR        existing model directory to reuse
  MENGINE_DFLASH_DIR       existing DFlash-2 directory to reuse (or "none")
  MENGINE_BASE_MODEL       1 selects untouched Meta base weights instead of Abliterated v2
  MENGINE_GPU_PROFILE      1 (default) installs ~/.nv/nvidia-application-profiles-rc.d/50-mengine
  MENGINE_USE_SYSTEM_CUDA  auto (default) | 1 (system nvcc >= 13) | 0 (private CUDA 13.4 wheel)
  CUDAHOSTCXX              override GCC host compiler passed to nvcc (must be GCC <= 16)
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
PRIVATE_CUDA_HOME="$ROOT/.cuda-toolkit/nvidia/cu13"
BUILD="$ROOT/build-install"
SERVER="$BUILD/apps/mengine-serve"
PROFILE="$BUILD/profile.env"
CONFIG="$HOME/.config/mengine/env"
MIN_DRIVER=580
MIN_GPU_MIB=22528
HIGH_VRAM_MIB=30720
USE_BASE="${MENGINE_BASE_MODEL:-0}"
USE_SYSTEM_CUDA="${MENGINE_USE_SYSTEM_CUDA:-auto}"

[[ "$(uname -s)" == Linux && ( "$(uname -m)" == x86_64 || "$(uname -m)" == aarch64 ) ]] \
  || fail "mengine requires Linux x86_64 or aarch64 with an NVIDIA GPU (>= 24 GB VRAM)."

if [[ "$MODE" != detect ]]; then
  [[ -r "$ROOT/runtime-manifest.json" ]] \
    || fail "Missing $ROOT/runtime-manifest.json; incomplete mengine checkout."
fi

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

validate_cuda_arch_list() {
  local list="$1" entry
  local IFS=';'
  read -r -a _entries <<< "$list"
  (( ${#_entries[@]} > 0 )) || return 1
  for entry in "${_entries[@]}"; do
    [[ "$entry" =~ ^(80|86|89|90|90a|100|100a|120|120a|121|121a)(-(real|virtual))?$ ]] || return 1
  done
  return 0
}

ensure_uv_venv() {
  if [[ -x "$ROOT/.tools/bin/uv" ]]; then
    UV="$ROOT/.tools/bin/uv"
  elif command -v uv >/dev/null 2>&1; then
    UV="$(command -v uv)"
  else
    printf 'Installing uv into .tools/bin (no shell profile changes)...\n'
    mkdir -p "$ROOT/.tools/bin"
    curl --fail --show-error --location --proto '=https' --tlsv1.2 https://astral.sh/uv/install.sh \
      | env UV_UNMANAGED_INSTALL="$ROOT/.tools/bin" sh
    UV="$ROOT/.tools/bin/uv"
    export PATH="$ROOT/.tools/bin:$PATH"
  fi
  if [[ ! -x "$TOOLS/bin/python" ]]; then
    "$UV" venv --quiet --python 3.12 "$TOOLS" 2>/dev/null || "$UV" venv --quiet "$TOOLS"
  fi
  TOOLS_PYTHON="$TOOLS/bin/python"
}

find_system_nvcc() {
  local cand ver maj
  for cand in "${CUDA_HOME_OVERRIDE:-}/bin/nvcc" /opt/cuda/bin/nvcc /usr/local/cuda/bin/nvcc "$(command -v nvcc 2>/dev/null || true)"; do
    [[ -n "$cand" && -x "$cand" ]] || continue
    ver="$("$cand" --version 2>/dev/null | sed -n 's/.*release \([0-9]*\)\.\([0-9]*\).*/\1.\2/p' | head -n 1)"
    maj="${ver%%.*}"
    if [[ "$maj" =~ ^[0-9]+$ ]] && (( maj >= 13 )); then
      printf '%s\n' "$cand"
      return 0
    fi
  done
  return 1
}

cmake_ge_328() {
  local bin="$1" ver maj min
  [[ -x "$bin" ]] || return 1
  ver="$("$bin" --version 2>/dev/null | sed -n '1s/.*version \([0-9]*\)\.\([0-9]*\).*/\1.\2/p')"
  maj="${ver%%.*}"
  min="${ver#*.}"
  [[ "$maj" =~ ^[0-9]+$ && "$min" =~ ^[0-9]+$ ]] || return 1
  (( maj > 3 || (maj == 3 && min >= 28) ))
}

DETECTED_GPU_NAME=""
DETECTED_GPU_CC=""
DETECTED_GPU_MIB=0
DETECTED_ARCH=""
CUDA_ARCH=""
VRAM_TIER="32g"
driver_major=0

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
  preferred_idx=""
  [[ "${CUDA_VISIBLE_DEVICES:-}" =~ ^[0-9]+$ ]] && preferred_idx="$CUDA_VISIBLE_DEVICES"
  best_score=-1
  best_vram=-1
  while IFS=',' read -r idx name cc mem drv; do
    idx="${idx#"${idx%%[![:space:]]*}"}"; idx="${idx%"${idx##*[![:space:]]}"}"
    name="${name#"${name%%[![:space:]]*}"}"; name="${name%"${name##*[![:space:]]}"}"
    cc="${cc#"${cc%%[![:space:]]*}"}"; cc="${cc%"${cc##*[![:space:]]}"}"
    mem="${mem#"${mem%%[![:space:]]*}"}"; mem="${mem%"${mem##*[![:space:]]}"}"
    [[ -n "$preferred_idx" && "$idx" != "$preferred_idx" ]] && continue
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

  detected_tier="24g"
  (( DETECTED_GPU_MIB >= HIGH_VRAM_MIB )) && detected_tier="32g"

  saved_arch=""
  saved_tier=""
  if [[ "$MODE" == update && -r "$PROFILE" ]]; then
    saved_arch="$(set +eu; source "$PROFILE" >/dev/null 2>&1; printf '%s' "${profile_cuda_arch:-}")" || saved_arch=""
    saved_tier="$(set +eu; source "$PROFILE" >/dev/null 2>&1; printf '%s' "${profile_vram_tier:-}")" || saved_tier=""
  fi

  if [[ -n "${MENGINE_CUDA_ARCH:-}" && "${MENGINE_CUDA_ARCH}" != auto ]]; then
    validate_cuda_arch_list "$MENGINE_CUDA_ARCH" \
      || fail "Invalid MENGINE_CUDA_ARCH='$MENGINE_CUDA_ARCH'."
    CUDA_ARCH="$MENGINE_CUDA_ARCH"
    VRAM_TIER="$detected_tier"
  elif [[ "$MODE" == update && -n "$saved_arch" ]] && validate_cuda_arch_list "$saved_arch"; then
    CUDA_ARCH="$saved_arch"
    VRAM_TIER="${saved_tier:-$detected_tier}"
  elif [[ -n "$DETECTED_ARCH" ]]; then
    CUDA_ARCH="$DETECTED_ARCH"
    VRAM_TIER="$detected_tier"
  else
    CUDA_ARCH="120a"
    VRAM_TIER="32g"
  fi

  if [[ "${MENGINE_VRAM_TIER:-auto}" == 24g ]]; then
    VRAM_TIER="24g"
  elif [[ "${MENGINE_VRAM_TIER:-auto}" == 32g ]]; then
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
  if [[ "$MODE" == detect ]]; then
    printf 'CUDA_ARCH=%s\nVRAM_TIER=%s\nPROFILE_CTX=%s\nPROFILE_PREFILL_CHUNK=%s\n' \
      "$CUDA_ARCH" "$VRAM_TIER" "$PROFILE_CTX" "$PROFILE_CHUNK"
    exit 0
  fi
fi

# ---- Download-only shortcut ----
if [[ "$MODE" == download ]]; then
  DL_PY="$(command -v python3)"
  if [[ -x "$TOOLS/bin/python" ]] && "$TOOLS/bin/python" -c 'import huggingface_hub' 2>/dev/null; then
    DL_PY="$TOOLS/bin/python"
  elif command -v uv >/dev/null 2>&1 || [[ -x "$ROOT/.tools/bin/uv" ]]; then
    ensure_uv_venv
    "$UV" pip install --quiet --python "$TOOLS_PYTHON" 'huggingface_hub[hf_xet]' || true
    "$TOOLS_PYTHON" -c 'import huggingface_hub' 2>/dev/null && DL_PY="$TOOLS_PYTHON"
  fi
  dl_args=()
  [[ "$USE_BASE" == 1 ]] && dl_args+=(--base)
  [[ "${MENGINE_DFLASH_DIR:-}" == none || "${MENGINE_DFLASH_DIR:-}" == off ]] && dl_args+=(--skip-dflash)
  "$DL_PY" "$ROOT/scripts/download_model.py" "${dl_args[@]}"
  exit 0
fi

# ---- Resolve CUDA toolkit (system CUDA >= 13 or private CUDA 13.4 wheel) ----
NVCC_BIN=""
CUDA_ROOT=""
USING_PRIVATE_CUDA=0

if [[ "$USE_SYSTEM_CUDA" != 0 ]]; then
  if NVCC_BIN="$(find_system_nvcc)"; then
    CUDA_ROOT="$(cd -- "$(dirname -- "$NVCC_BIN")/.." && pwd -P)"
    nvcc_ver="$("$NVCC_BIN" --version | sed -n 's/.*release \([0-9]*\)\.\([0-9]*\).*/\1.\2/p' | head -n 1)"
    printf 'Using system CUDA compiler: %s (release %s)\n' "$NVCC_BIN" "$nvcc_ver"
  elif [[ "$USE_SYSTEM_CUDA" == 1 ]]; then
    fail "MENGINE_USE_SYSTEM_CUDA=1 set, but no system nvcc >= 13 was found."
  fi
fi

TOOLS_PYTHON=""
UV=""
if [[ -z "$NVCC_BIN" ]]; then
  USING_PRIVATE_CUDA=1
  ensure_uv_venv
  printf 'Installing private CUDA 13.4 toolkit + build tools via uv...\n'
  mapfile -t build_pkgs < <("$TOOLS_PYTHON" -c 'import json,sys; d=json.load(open(sys.argv[1])); print("\n".join(d["runtime"]["build_tools"] + ["huggingface_hub[hf_xet]"]))' "$ROOT/runtime-manifest.json")
  mapfile -t cuda_pkgs < <("$TOOLS_PYTHON" -c 'import json,sys; d=json.load(open(sys.argv[1])); print("\n".join(d["runtime"]["cuda_packages"]))' "$ROOT/runtime-manifest.json")
  "$UV" pip install --quiet --python "$TOOLS_PYTHON" "${build_pkgs[@]}"
  mkdir -p "$ROOT/.cuda-toolkit"
  "$UV" pip install --quiet --python "$TOOLS_PYTHON" --target "$ROOT/.cuda-toolkit" --no-deps "${cuda_pkgs[@]}"

  ensure_link() {
    local target="$1" link="$2"
    if [[ -e "$link" || -L "$link" ]]; then
      [[ "$link" -ef "$(dirname -- "$link")/$target" ]] || fail "Unexpected CUDA layout at $link."
    else
      ln -s "$target" "$link"
    fi
  }
  ensure_link lib "$PRIVATE_CUDA_HOME/lib64"
  ensure_link libcudart.so.13 "$PRIVATE_CUDA_HOME/lib/libcudart.so"
  ensure_link libcublas.so.13 "$PRIVATE_CUDA_HOME/lib/libcublas.so"
  ensure_link libcublasLt.so.13 "$PRIVATE_CUDA_HOME/lib/libcublasLt.so"

  CUDA_ROOT="$PRIVATE_CUDA_HOME"
  NVCC_BIN="$PRIVATE_CUDA_HOME/bin/nvcc"
  [[ -x "$NVCC_BIN" ]] || fail "Incomplete private CUDA toolkit: $NVCC_BIN missing."
  export PATH="$TOOLS/bin:$PRIVATE_CUDA_HOME/bin:$PATH"
fi

# ---- Ensure CMake >= 3.28 and Ninja are available ----
CMAKE_BIN="$(command -v cmake || true)"
NINJA_BIN="$(command -v ninja || true)"
if ! cmake_ge_328 "${CMAKE_BIN:-}" || [[ ! -x "${NINJA_BIN:-}" ]]; then
  ensure_uv_venv
  mapfile -t build_pkgs < <("$TOOLS_PYTHON" -c 'import json,sys; d=json.load(open(sys.argv[1])); print("\n".join(d["runtime"]["build_tools"] + ["huggingface_hub[hf_xet]"]))' "$ROOT/runtime-manifest.json")
  "$UV" pip install --quiet --python "$TOOLS_PYTHON" "${build_pkgs[@]}"
  CMAKE_BIN="$TOOLS/bin/cmake"
  NINJA_BIN="$TOOLS/bin/ninja"
fi
[[ -x "$CMAKE_BIN" ]] || fail "cmake >= 3.28 not found."
[[ -x "$NINJA_BIN" ]] || fail "ninja not found."

# ---- Probe CUDA host compiler (GCC <= 16) ----
probe_arch="${CUDA_ARCH##*;}"
probe_arch="${probe_arch%-real}"
probe_arch="${probe_arch%-virtual}"
probe="$(mktemp -d)"
printf '#include <concepts>\n#include <span>\n__global__ void k() {}\nint main() { k<<<1, 1>>>(); return 0; }\n' > "$probe/probe.cu"
if [[ -n "${CUDAHOSTCXX:-}" ]]; then
  host_candidates=("$CUDAHOSTCXX")
elif [[ -n "${CXX:-}" ]]; then
  host_candidates=("$CXX")
else
  host_candidates=(c++ g++ g++-16 g++-15 g++-14 g++-13 g++-12)
fi
NVCC_HOST=""
for cand in "${host_candidates[@]}"; do
  cpath="$(command -v "$cand" 2>/dev/null || true)"
  [[ -n "$cpath" ]] || continue
  if "$NVCC_BIN" -ccbin "$cpath" -std=c++20 "-gencode=arch=compute_${probe_arch},code=sm_${probe_arch}" \
    -c "$probe/probe.cu" -o "$probe/probe.o" >/dev/null 2>&1; then
    NVCC_HOST="$cpath"
    break
  fi
done
rm -rf -- "$probe"
[[ -n "$NVCC_HOST" ]] || fail "No C++20 host compiler accepted by nvcc (GCC <= 16). Install g++-14/15 or set CUDAHOSTCXX."
printf 'CUDA host compiler: %s\n' "$NVCC_HOST"

# ---- Configure & Build Release ----
available_kib="$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo 2>/dev/null || echo 33554432)"
jobs=$(( available_kib / (2 * 1048576) ))
(( jobs <= $(nproc) )) || jobs="$(nproc)"
(( jobs >= 1 )) || jobs=1

printf '\nBuilding mengine (Release, CMAKE_CUDA_ARCHITECTURES=%s, %d jobs)...\n' "$CUDA_ARCH" "$jobs"
cmake_args=(
  --preset install
  -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH"
  -DCMAKE_MAKE_PROGRAM="$NINJA_BIN"
  -DCMAKE_CUDA_HOST_COMPILER="$NVCC_HOST"
)
if [[ "$USING_PRIVATE_CUDA" == 0 ]]; then
  cmake_args+=(
    -DCMAKE_CUDA_COMPILER="$NVCC_BIN"
    -DCUDAToolkit_ROOT="$CUDA_ROOT"
    -DCMAKE_BUILD_WITH_INSTALL_RPATH=OFF
  )
fi
(cd "$ROOT" && "$CMAKE_BIN" "${cmake_args[@]}")
(cd "$ROOT" && "$CMAKE_BIN" --build --preset install --parallel "$jobs")
"$SERVER" --help >/dev/null || fail "Built server binary failed to execute ($SERVER)."

# ---- Write serving profile from runtime-manifest.json ----
python3 - "$ROOT/runtime-manifest.json" "$CUDA_ARCH" "$VRAM_TIER" "$PROFILE_CTX" "$PROFILE_CHUNK" "$USE_BASE" >"$PROFILE.tmp" <<'PY'
import json
import shlex
import sys

manifest_path, cuda_arch, vram_tier, ctx, chunk, use_base = sys.argv[1:7]
with open(manifest_path, encoding="utf-8") as f:
    m = json.load(f)
serving = m["serving"]
model_key = "model" if use_base in ("1", "true", "yes", "TRUE", "YES") else m.get("default_model", "model")
model = m[model_key]
model_id = "muse-glimmer-1.5-30b" if model_key == "model" else serving["model_id"]

print("# Written by scripts/install.sh from runtime-manifest.json; sourced by scripts/mengine.")
for k, v in (
    ("host", serving["host"]),
    ("port", serving["port"]),
    ("ctx", ctx),
    ("prefill_chunk", chunk),
    ("kv", serving["kv"]),
    ("spec", serving["spec"]),
    ("model_id", model_id),
    ("directory", model["directory"]),
    ("cuda_arch", cuda_arch),
    ("vram_tier", vram_tier),
):
    print(f"profile_{k}={shlex.quote(str(v))}")
PY
mv -f -- "$PROFILE.tmp" "$PROFILE"

# ---- Optional NVIDIA P0 clock profile (driver >= 595) ----
NV_PROFILE="$HOME/.nv/nvidia-application-profiles-rc.d/50-mengine"
if [[ "${MENGINE_GPU_PROFILE:-1}" == 0 ]]; then
  rm -f -- "$NV_PROFILE"
elif [[ -f "$ROOT/tools/50-mengine" ]] && (( driver_major >= 595 )); then
  mkdir -p "$(dirname "$NV_PROFILE")"
  cp -f "$ROOT/tools/50-mengine" "$NV_PROFILE"
fi

# ---- Save explicit model dir into ~/.config/mengine/env if provided ----
if [[ -n "${MENGINE_MODEL_DIR:-}" ]]; then
  mkdir -p "$(dirname "$CONFIG")"
  {
    printf 'MENGINE_MODEL_DIR=%q\n' "$MENGINE_MODEL_DIR"
    [[ -n "${MENGINE_DFLASH_DIR:-}" ]] && printf 'MENGINE_DFLASH_DIR=%q\n' "$MENGINE_DFLASH_DIR"
    [[ "$USE_BASE" == 1 ]] && printf 'MENGINE_BASE_MODEL=1\n'
  } >"$CONFIG"
fi

# ---- Sync / Verify pinned checkpoints ----
if [[ -z "${MENGINE_MODEL_DIR:-}" && "$USE_BASE" != 1 && -f "/mnt/data/muse-glimmer-1.5/model-abliterated/config.json" ]]; then
  printf '\nUsing local v2 Oblique abliterated checkpoint: /mnt/data/muse-glimmer-1.5/model-abliterated\n'
else
  printf '\nSyncing pinned Muse Glimmer 1.5 NVFP4 + DFlash-2 checkpoints...\n'
  DL_PY="$(command -v python3)"
  [[ -n "$TOOLS_PYTHON" && -x "$TOOLS_PYTHON" ]] && DL_PY="$TOOLS_PYTHON"
  dl_args=()
  [[ "$USE_BASE" == 1 ]] && dl_args+=(--base)
  [[ "${MENGINE_DFLASH_DIR:-}" == none || "${MENGINE_DFLASH_DIR:-}" == off ]] && dl_args+=(--skip-dflash)
  "$DL_PY" "$ROOT/scripts/download_model.py" "${dl_args[@]}"
fi

printf '\nDone! Built executables in %s/apps/:\n' "$BUILD"
ls -1 "$BUILD/apps/" | sed 's/^/  /'
printf '\nStart serving with:\n  bash %s/scripts/mengine serve\n' "$ROOT"
