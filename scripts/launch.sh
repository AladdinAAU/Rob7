#!/usr/bin/env bash
# Start the Rob7 simulator in Docker from any working directory.
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
compose=(docker compose -f "$root/docker/compose.yaml")
run=(run --rm --name rob7_sim)
export MSYS_NO_PATHCONV=1

usage() {
    cat <<'EOF'
Usage: bash scripts/launch.sh <command> [ROS launch arguments]

  build          Build the Jazzy simulator image
  rebuild        Rebuild workspace packages in the existing image
  sim            Start headless Gazebo and Nav2 without an AI service
  gui            Start Gazebo and Nav2 with a window (WSLg or Linux X11)
  qwen           Start the headless voice/text task stack with Nav2
  follow         Start the person-follow playground at http://localhost:8088
  shell          Open a shell in the running simulator

Examples:
  bash scripts/launch.sh sim nav:=none
  bash scripts/launch.sh gui world:=default_arena joystick:=true
  bash scripts/launch.sh gui ai:=qwen

Extra ROS launch arguments are accepted by sim, gui, and qwen.
EOF
}

command="${1:-help}"
if (($#)); then shift; fi
if (($#)) && [[ "$command" != sim && "$command" != gui && "$command" != qwen ]]; then
    usage >&2
    exit 2
fi

case "$command" in
    build)
        exec "${compose[@]}" build sim
        ;;
    rebuild)
        exec "${compose[@]}" "${run[@]}" -T sim sim-build
        ;;
    shell)
        exec docker exec -it rob7_sim bash
        ;;
    follow)
        exec "${compose[@]}" -f "$root/docker/sim/docker-compose.follow.yaml" \
            "${run[@]}" --service-ports sim
        ;;
    sim|gui|qwen)
        ai=none
        gui=false
        if [[ "$command" == qwen ]]; then ai=qwen; fi
        if [[ "$command" == gui ]]; then gui=true; fi

        launch=(ros2 launch rob7_bringup rob7.launch.py)
        # Use a default only when the caller did not supply that launch argument.
        for default in target:=sim "ai:=$ai" nav:=navigation localization:=sim_odom "gui:=$gui"; do
            key="${default%%:=*}"
            for argument in "$@"; do
                if [[ "$argument" == "$key:="* ]]; then
                    continue 2
                fi
            done
            launch+=("$default")
        done
        launch+=("$@")

        if [[ "$command" == gui ]]; then
            if [[ -S /mnt/wslg/.X11-unix/X0 ]]; then
                compose+=(-f "$root/docker/sim/docker-compose.hm3d-gui.yaml")
            else
                exec bash "$root/docker/sim/gui.sh" "${run[@]}" -e QWEN_API_KEY sim "${launch[@]}"
            fi
        fi
        exec "${compose[@]}" "${run[@]}" -e QWEN_API_KEY sim "${launch[@]}"
        ;;
    help|-h|--help)
        usage
        ;;
    *)
        printf 'Unknown launch command: %s\n' "$command" >&2
        usage >&2
        exit 2
        ;;
esac
