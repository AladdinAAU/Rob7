# Navigation demo helper (from WSL, with the demo run up).  start | go "<instruction>" | stop | status
D="docker exec rob7_sim bash -c"; ENV='source /opt/ros/jazzy/setup.bash; source /ws/install/setup.bash; export ROS_DOMAIN_ID=31'
case "$1" in
start)  # explorer off, executor goals cleared, navigator on with motion + Qwen
  $D "for p in \$(pgrep -f frontier_explorer); do c=\$(tr '\0' ' ' < /proc/\$p/cmdline); case \"\$c\" in *bash*|*pgrep*) ;; *) kill \$p;; esac; done; $ENV; ros2 topic pub --once /robot/cancel std_msgs/msg/String '{data: \"\"}' >/dev/null"
  docker exec -d -e QWEN_API_KEY="${QWEN_KEY:?set QWEN_KEY}" rob7_sim bash -c "$ENV; mkdir -p /tmp/nav_out; exec env PYTHONPATH=/rob7/src/rob7_scene_graph:\$PYTHONPATH ros2 run rob7_scene_graph scene_graph_navigator --ros-args -p use_sim_time:=true -p enable_motion:=true -p use_model:=true -p qwen_base_url:=http://qwen-team-model:8000/v1 -p output_dir:=/tmp/nav_out -p memory_root:=${MEM:-/memory} -p map_topic:=/map > /tmp/navigator.log 2>&1"
  sleep 8; $D "$ENV; ros2 node list | grep -c scene_graph_navigator" ;;
go)
  $D "$ENV; (timeout 240 ros2 topic echo /scene_graph/navigation_result --field data > /tmp/navres.txt &); sleep 1; ros2 topic pub --once /scene_graph/navigate_instruction std_msgs/msg/String '{data: \"$2\"}' >/dev/null"
  echo "sent: $2  (result lines follow; Ctrl+C to stop)"; for i in $(seq 1 48); do sleep 5; docker exec rob7_sim tail -n 3 /tmp/navres.txt | cut -c1-300; done ;;
stop) $D "$ENV; ros2 topic pub --once /scene_graph/navigation_cancel std_msgs/msg/String '{data: \"\"}' >/dev/null; ros2 topic pub --once /robot/cancel std_msgs/msg/String '{data: \"\"}' >/dev/null" ;;
status) $D "$ENV; tail -3 /tmp/navres.txt | cut -c1-400; timeout 5 ros2 topic echo --once /odom --field pose.pose.position | tr '\n' ' '" ;;
esac
