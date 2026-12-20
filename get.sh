#!/usr/bin/env bash
# One-line install:
#   curl -fsSL https://raw.githubusercontent.com/satellitedown/mengine/master/get.sh | bash
# Clones mengine to ~/mengine (or $MENGINE_DIR) and opens its interactive setup menu:
# choose 1 to install, then 3 to start the server (or 5 to install ~/.local/bin/mengine).
# Everything happens inside main, which runs only once this whole file has been downloaded.
set -euo pipefail

main() {
  local repo="${MENGINE_REPO:-https://github.com/satellitedown/mengine.git}"
  local dir="${MENGINE_DIR:-$HOME/mengine}"

  if [[ "$(uname -s)" != Linux || ( "$(uname -m)" != x86_64 && "$(uname -m)" != aarch64 ) ]]; then
    echo "This installer needs Linux x86_64 or aarch64 with an NVIDIA GPU (>= 24 GB VRAM: RTX 3090 / 4090 / 5090 or DGX Spark GB10)." >&2
    exit 1
  fi
  if ! command -v git >/dev/null; then
    echo "git is required. Install it (sudo apt install git, sudo dnf install git, or sudo pacman -S git), then run this again." >&2
    exit 1
  fi

  if [[ -e "$dir" ]]; then
    if [[ -z "${MENGINE_REPO:-}" && "$(git -C "$dir" remote get-url origin 2>/dev/null || true)" != *mengine* ]]; then
      echo "$dir exists and is not mengine. Choose another folder: curl ... | MENGINE_DIR=/path/to/folder bash" >&2
      exit 1
    fi
    echo "Using existing checkout in $dir (menu option 4 updates it)."
  else
    echo "Cloning mengine to $dir ..."
    git clone --quiet "$repo" "$dir"
  fi

  # Piped into bash, standard input is this script, not the keyboard: give the menu the terminal.
  if ! { true </dev/tty; } 2>/dev/null; then
    printf 'No terminal for the menu. Run it yourself:\n  cd %q && bash setup.sh\n' "$dir"
    exit 0
  fi
  cd "$dir"
  exec bash setup.sh </dev/tty
}

main "$@"
