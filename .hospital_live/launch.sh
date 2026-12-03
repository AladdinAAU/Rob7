#!/usr/bin/env bash
# From WSL: QWEN_BASE_URL=https://<host>/v1 QWEN_API_KEY=<key> bash .hospital_live/launch.sh
# Stop:     docker compose -p rob7 down --remove-orphans
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
: "${QWEN_BASE_URL:?}" "${QWEN_API_KEY:?}"
export YOLO_MODELS="${YOLO_MODELS:-/mnt/d/perception-cache}"
token="${MEMORY_TOKEN_FILE:-$(wslpath "$(cd /mnt/c && cmd.exe /c 'echo %LOCALAPPDATA%' 2>/dev/null | tr -d '\r')")/Rob7/memory-token}"
SEMANTIC_MEMORY_TOKEN="$(tr -d '\r\n' < "$token")"
EPOCH="$(python3 -B "$root/.hospital_live/make_config.py")"
export SEMANTIC_MEMORY_TOKEN EPOCH
echo "epoch: $EPOCH"
files=(-f "$root/docker/compose.yaml" -f "$root/.hospital_live/compose.yaml"
       -f "$root/docker/sim/docker-compose.hm3d-gui.yaml")  # WSLg display: for the window, and GPU rendering needs it too
[ -n "${HM3D_DIR:-}" ] && files+=(-f "$root/.hospital_live/compose.hm3d.yaml")
docker compose "${files[@]}" up -d --force-recreate sim memory
