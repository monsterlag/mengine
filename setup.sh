#!/usr/bin/env bash
# Interactive setup menu for mengine (Meta Muse Glimmer 1.5 30B NVFP4 Abliterated v2 + DFlash-2).
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
export PATH="$ROOT/.tools/bin:$PATH"

if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  cat <<'HELP'
Usage: bash setup.sh [--update]

  1) Install everything (system build checks, CMake/Ninja/CUDA 13.4, release C++ build,
     and pinned Abliterated v2 NVFP4 + DFlash-2 checkpoints, ~19.3 GB).
  2) Download, resume, or verify the pinned model + DFlash-2 checkpoints.
  3) Start the OpenAI + Anthropic server in the foreground.
  4) Update this checkout, rebuild what changed, and sync any updated shards.
  5) Install the `mengine` launcher command into ~/.local/bin/mengine.

Environment overrides:
  MENGINE_MODEL_DIR    reuse an existing Muse-Glimmer-1.5-30B-NVFP4 checkout
  MENGINE_DFLASH_DIR   reuse an existing DFlash-2 checkout (or "none" to skip)
  MENGINE_BASE_MODEL   1 selects untouched Meta base weights instead of Abliterated v2
  MENGINE_CUDA_ARCH    auto | 80 | 86 | 89 | 90a | 100a | 120a | 121a | "86;89;120a"
HELP
  exit 0
fi

update=""
show_menu=1
case "$*" in
  "") ;;
  --update) update=pull; show_menu=0 ;;
  --update-continue) update="continue"; show_menu=0 ;;
  "--update-continue --menu") update="continue" ;;
  *)
    echo "Unexpected arguments; use bash setup.sh --help for usage." >&2
    exit 2
    ;;
esac

if [[ ! -t 0 ]]; then
  echo "Run bash setup.sh in an interactive terminal (or use bash scripts/install.sh directly)." >&2
  exit 2
fi

active_step=""
interrupt_setup() {
  trap '' INT
  if [[ -n "$active_step" ]]; then
    kill -TERM -- "-$active_step" 2>/dev/null || true
    wait "$active_step" 2>/dev/null || true
  fi
  if [[ -n "$update" ]]; then
    printf '\nInterrupted. Run the update again to continue it.\n'
  else
    printf '\nInterrupted. Choose 1 to continue installation or 2 to resume the download.\n'
  fi
  exit 130
}
trap interrupt_setup INT

run_step() {
  setsid "$@" <&0 &
  active_step=$!
  local status=0
  wait "$active_step" || status=$?
  active_step=""
  return "$status"
}

has_cuda_host_compiler() {
  local candidate major
  if [[ -n "${CUDAHOSTCXX:-}" ]] && command -v "$CUDAHOSTCXX" >/dev/null; then
    return 0
  fi
  for candidate in c++ g++ g++-16 g++-15 g++-14 g++-13 g++-12; do
    command -v "$candidate" >/dev/null || continue
    [[ "$("$candidate" --version 2>/dev/null | head -n 1)" != *clang* ]] || continue
    major="$("$candidate" -dumpversion 2>/dev/null | cut -d. -f1)"
    if [[ "$major" =~ ^[0-9]+$ ]] && (( major <= 16 )); then
      return 0
    fi
  done
  return 1
}

check_system_tools() {
  local cmd missing=0
  for cmd in curl git cc c++ setsid; do
    if ! command -v "$cmd" >/dev/null; then
      printf 'Missing system tool: %s\n' "$cmd" >&2
      missing=1
    fi
  done
  if command -v c++ >/dev/null && ! has_cuda_host_compiler; then
    echo "Missing a host compiler for CUDA 13.4 (GCC <= 16)." >&2
    missing=1
  fi
  return "$missing"
}

ensure_system_tools() {
  check_system_tools && return 0
  local answer
  local pkg_cmd=() priv=()
  if command -v apt-get >/dev/null; then
    pkg_cmd=(apt-get install -y build-essential git curl util-linux)
  elif command -v dnf >/dev/null; then
    pkg_cmd=(dnf install -y gcc gcc-c++ make git curl util-linux)
  elif command -v pacman >/dev/null; then
    pkg_cmd=(pacman -S --needed base-devel git curl util-linux)
    if command -v c++ >/dev/null && ! has_cuda_host_compiler; then
      pkg_cmd+=(gcc15)
    fi
  else
    echo "Install curl, git, and GCC <= 16, then retry." >&2
    return 1
  fi
  if [[ $EUID -ne 0 ]]; then
    if ! command -v sudo >/dev/null; then
      echo "Ask your administrator to install the missing tools, then choose 1 again." >&2
      return 1
    fi
    priv=(sudo)
  fi
  printf '\nSystem package command: %s\n' "${priv[*]} ${pkg_cmd[*]}"
  read -r -p "Install these system tools? [y/N] " answer || return 1
  case "$answer" in y|Y|yes|YES) ;; *) echo "No system packages changed."; return 1 ;; esac
  [[ "${pkg_cmd[0]}" == apt-get ]] && { "${priv[@]}" apt-get update || return 1; }
  "${priv[@]}" "${pkg_cmd[@]}" || return 1
  if ! check_system_tools; then
    echo "If only the CUDA host compiler is missing, install GCC 12-16 (e.g. g++-14) or set CUDAHOSTCXX." >&2
    return 1
  fi
}

install_command() {
  local bin="$HOME/.local/bin" link="$HOME/.local/bin/mengine" target="$ROOT/scripts/mengine"
  mkdir -p -- "$bin" || return 1
  if [[ -L "$link" && "$(readlink -- "$link")" == "$target" ]]; then
    echo "mengine command already installed: $link -> $target"
  elif [[ -e "$link" || -L "$link" ]]; then
    echo "$link already exists and is not this repo's launcher. Move it aside and retry." >&2
    return 1
  else
    ln -s -- "$target" "$link" || return 1
    echo "Installed mengine command: $link -> $target"
  fi
  case ":$PATH:" in
    *":$bin:"*) ;;
    *)
      echo "Warning: $bin is not on your PATH. Add this line to ~/.bashrc (or your shell profile):"
      # shellcheck disable=SC2016
      printf '  export PATH="$HOME/.local/bin:$PATH"\n'
      ;;
  esac
  printf 'Use: mengine start | stop | status | logs | serve | chat | bench | doctor | update\n'
}

update_repo() {
  local top before after branch
  if ! command -v git >/dev/null; then
    echo "Missing git. Install it, then run the update again." >&2
    return 1
  fi
  top="$(git -C "$ROOT" rev-parse --show-toplevel 2>/dev/null || true)"
  if [[ -z "$top" || ! "$top" -ef "$ROOT" ]]; then
    echo "This folder is not a git clone of mengine, so it cannot update itself." >&2
    return 1
  fi
  before="$(git -C "$ROOT" rev-parse HEAD)" || return 1
  branch="$(git -C "$ROOT" symbolic-ref --short HEAD 2>/dev/null || echo master)"
  printf '\nFetching latest mengine (%s)...\n' "$branch"
  git -C "$ROOT" fetch --quiet origin "$branch" || return 1
  if ! git -C "$ROOT" merge --quiet --ff-only FETCH_HEAD; then
    echo "Local commits or edits conflict with the update; nothing was changed." >&2
    return 1
  fi
  after="$(git -C "$ROOT" rev-parse HEAD)" || return 1
  if [[ "$after" == "$before" ]]; then
    echo "mengine is already up to date."
  else
    printf 'Updated %s -> %s:\n' "${before:0:7}" "${after:0:7}"
    git -C "$ROOT" log -n 10 --format='  %s' "$before..$after" || true
  fi
  export MENGINE_UPDATE_FROM="$before"
}

finish_update() {
  ensure_system_tools || return 1
  run_step bash "$ROOT/scripts/install.sh" --update-from "${MENGINE_UPDATE_FROM:-}" || return 1
  printf '\nUpdate complete. Restart any running server: mengine restart\n'
}

if [[ "$update" == pull ]]; then
  if ! update_repo; then
    printf '\nUpdate did not finish. Fix the error above, then run it again.\n' >&2
    exit 1
  fi
  exec bash "$ROOT/setup.sh" --update-continue
fi
if [[ "$update" == continue ]]; then
  if ! finish_update; then
    printf '\nUpdate did not finish. Fix the error above, then run it again.\n' >&2
    [[ "$show_menu" == 1 ]] || exit 1
  fi
  [[ "$show_menu" == 1 ]] || exit 0
  update=""
  unset MENGINE_UPDATE_FROM
fi

while true; do
  printf '\nMeta Muse Glimmer 1.5 (30B NVFP4 Abliterated v2 + DFlash-2) - mengine\n'
  printf 'RTX 3090 (sm_86) / RTX 4090 (sm_89) / RTX 5090 (sm_120a) / DGX Spark (sm_121a) — >= 24 GB VRAM\n\n'
  printf '  1) Install everything (software + C++ engine build + model + DFlash-2)\n'
  printf '  2) Download / resume / verify model + DFlash-2 (~19.3 GB)\n'
  printf '  3) Start OpenAI + Anthropic server (Ctrl-C to stop)\n'
  printf '  4) Update and rebuild\n'
  printf '  5) Install `mengine` command (~/.local/bin/mengine)\n'
  printf '  0) Exit\n\n'
  if ! read -r -p "Choose an option: " choice; then
    printf '\n'
    exit 0
  fi
  case "$choice" in
    1)
      if ! (ensure_system_tools && run_step bash "$ROOT/scripts/install.sh"); then
        printf '\nSetup did not finish. Fix the error above, then choose 1 again.\n' >&2
      fi
      ;;
    2)
      if ! run_step bash "$ROOT/scripts/install.sh" --download-only; then
        printf '\nDownload did not finish. Fix the error above, then retry.\n' >&2
      fi
      ;;
    3)
      if [[ ! -x "$ROOT/build-install/apps/mengine-serve" && ! -x "$ROOT/build/apps/mengine-serve" ]]; then
        echo "Choose 1 to build mengine first." >&2
      else
        exec bash "$ROOT/scripts/mengine" serve
      fi
      ;;
    4)
      update=pull
      if update_repo; then
        exec bash "$ROOT/setup.sh" --update-continue --menu
      fi
      update=""
      printf '\nUpdate did not finish. Fix the error above, then choose 4 again.\n' >&2
      ;;
    5)
      if ! install_command; then
        printf '\nThe mengine command was not installed. Fix the error above, then choose 5 again.\n' >&2
      fi
      ;;
    0|q|Q) exit 0 ;;
    *) echo "Choose 1, 2, 3, 4, 5, or 0." ;;
  esac
done
