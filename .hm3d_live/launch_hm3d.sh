# Usage (from WSL): bash .hm3d_live/launch_hm3d.sh <scene 00805|00807|00894>   Fresh epoch each launch; capture is Qwen-free; Gazebo window on.
S=${1:-00805}
cd /mnt/c/Users/"LAB USER 1"/Desktop/Rob7_clean
export SIM_GUI=true SIM_LOCOMOTION=kinematic SIM_EXPLORE=${SIM_EXPLORE:-false} DISPLAY=:0 HM3D_WORLD=hm3d_$S
case $S in 00894) export HM3D_DIR="/mnt/c/Users/LAB USER 1/Downloads/hm3d_val_extracted";;
  *) export HM3D_DIR="/mnt/c/Users/LAB USER 1/Desktop/Rob7_Gr760_P7/data/benchmarks/hm3d/scene_datasets/hm3d_v0.2/minival";; esac
export YOLO_MODELS=/mnt/d/perception-cache
export SEMANTIC_MEMORY_TOKEN="$(tr -d '\r\n' < "/mnt/c/Users/LAB USER 1/AppData/Local/Rob7/memory-token")"
HM3D_SCENE=$S python3 scripts/hm3d_live_config.py .hm3d_live/base_run   # new epoch: the graph refuses an older epoch's folder when the sim clock restarts
docker compose -f docker/compose.yaml -f docker/sim/docker-compose.hm3d.yaml -f docker/sim/docker-compose.hm3d-gui.yaml up -d --force-recreate sim memory 2>&1 | tail -4
