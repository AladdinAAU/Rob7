# Live demo run: explore + capture + live Qwen enrichment of objects and rooms. From WSL:
#   QWEN_KEY=<key> bash .hm3d_live/demo_hm3d.sh 00807
# Then, when it has explored enough:  bash .hm3d_live/demo_nav.sh start ; bash .hm3d_live/demo_nav.sh go "go to the bathroom"
S=${1:-00807}; export VIEWER_PORT=${VIEWER_PORT:-8143}
cd /mnt/c/Users/"LAB USER 1"/Desktop/Rob7_clean
: "${QWEN_KEY:?set QWEN_KEY}"
export SIM_EXPLORE=frontier QWEN_BASE_URL=http://qwen-team-model:8000/v1 MEMORY_QWEN_URL=http://127.0.0.1:8010/v1 QWEN_KEY_GRAPH=$QWEN_KEY QWEN_KEY_MEMORY=$QWEN_KEY
bash .hm3d_live/launch_hm3d.sh $S
docker network connect rob7_default qwen-team-model 2>&1 | grep -v "already exists" ; echo "viewer: http://127.0.0.1:$VIEWER_PORT"
