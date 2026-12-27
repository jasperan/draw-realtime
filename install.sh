#!/usr/bin/env bash
# Clone draw-realtime and install everything it needs into its own folder.
#
#   curl -fsSL https://raw.githubusercontent.com/jasperan/draw-realtime/main/install.sh | bash
#
# PROJECT_DIR chooses where it goes. The default is ./draw-realtime.
set -euo pipefail

REPO_URL="https://github.com/jasperan/draw-realtime.git"
INSTALL_DIR="${PROJECT_DIR:-$PWD/draw-realtime}"

missing=()
for tool in git npm ffmpeg uv; do
    command -v "$tool" >/dev/null 2>&1 || missing+=("$tool")
done
if ((${#missing[@]})); then
    echo "Install these first: ${missing[*]}" >&2
    [[ " ${missing[*]} " == *" uv "* ]] && echo "  uv: https://docs.astral.sh/uv/getting-started/installation/" >&2
    [[ " ${missing[*]} " == *" npm "* ]] && echo "  npm comes with Node.js 20.19 or newer: https://nodejs.org" >&2
    exit 1
fi
command -v nvidia-smi >/dev/null 2>&1 || echo "No NVIDIA driver found. The app installs, but it needs an NVIDIA GPU to render." >&2

if [[ -d "$INSTALL_DIR/.git" ]]; then
    echo "Updating $INSTALL_DIR"
    git -C "$INSTALL_DIR" pull --ff-only
elif [[ -e "$INSTALL_DIR" ]]; then
    echo "$INSTALL_DIR exists and is not a git checkout. Set PROJECT_DIR to another place." >&2
    exit 1
else
    git clone --depth 1 "$REPO_URL" "$INSTALL_DIR"
fi

cd "$INSTALL_DIR"
uv sync --no-dev
npm ci --prefix frontend
npm run build --prefix frontend

echo
echo "Installed. Start it with:"
echo "  cd $INSTALL_DIR && ./start.sh"
