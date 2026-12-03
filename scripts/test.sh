#!/bin/bash
# Run the test-suite inside the simulator image (ROS 2 Jazzy), tests live outside the packages.
#   scripts/test.sh                      all tests
#   scripts/test.sh tests/x30_sim -q     one package
# Needs: docker, image rob7-sim:jazzy (or IMAGE=...). Message packages are built into a throw-away overlay.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MSYS_NO_PATHCONV=1 docker run --rm -v "$root:/rob7:ro" -e IMAGE_TESTS=1 --entrypoint bash "${IMAGE:-rob7-sim:jazzy}" -c '
  set -e; source /etc/profile.d/x30-sim.sh
  mkdir -p /tmp/ws && cp -r /rob7/src /tmp/ws/src && cd /tmp/ws
  colcon build --packages-select rob7_msgs x30_object_memory x30_observation_client --event-handlers console_direct- >/dev/null
  source install/setup.bash
  cd /rob7 && python3 -B -m pytest -p no:cacheprovider "${@:-tests}"' _ "$@"
