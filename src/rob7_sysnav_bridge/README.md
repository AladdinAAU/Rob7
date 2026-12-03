# rob7_sysnav_bridge

Optional input adapters for SysNav (`sysnav_input_bridge`, enabled with `sysnav:=true`). `core.py` is the ROS-free decoding of
Nav2 voxel states and PointCloud2 buffers plus the acquisition-time `StreamGate`; `rob7_room_segmentation` imports it too.
`configuration.py` validates the profile (`config/sim.yaml`, `config/real.yaml`, check with `sysnav_config_check`). Tests: `tests/rob7_sysnav_bridge`.
