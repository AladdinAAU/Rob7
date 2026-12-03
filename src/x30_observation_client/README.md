# x30_observation_client

Observation-only ROS node `observation_client`: archives camera frames with their calibration and pose, pairs them with bounded
LiDAR scans, and uploads bundles to `x30_object_memory`. It never moves the robot and never waits for a model. All code is in `node.py`.
