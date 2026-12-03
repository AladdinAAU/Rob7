# Rob7 engineering implementation report

**Workspace snapshot** `Rob7_clean`, reviewed 30 November 2026.

## Executive summary

Rob7 is a ROS 2 workspace for the X30 robot. Its core brings up Gazebo and Nav2 for development in simulation and provides a separate ROS 2–to–ROS 1 path for the lab robot. The main launch selects the target and one of two AI pipelines. The Qwen task interpreter turns instructions into named-place tasks. The scene-graph pipeline turns RGB and LiDAR observations into mapped objects, rooms, and evidence-backed task decisions. HM3D exploration and the person-follow playground are additional profiles.

**Proposed research direction.** Port the scene graph to a mobile robot with a gripper and test whether remembered object locations and relationships help it find, pick up, and deliver an object. Use the same graph and task interfaces to compare model roles on the same missions. The current workspace provides the object memory, task reasoning, and an optional approach navigator. The robot port, manipulation, and delivery workflow are proposed work. [Cross-robot research proposal](#8-proposed-research-cross-robot-object-delivery)

The handoff has three different levels of evidence. Simulator startup and sensor output were observed in the existing Jazzy image. Nav2 reached its active state and served its navigation action. The shared test suite reported **493 passed, 6 failed, 2 skipped**, with failures in object memory and ROS capture. A clean image build, full runs with live model services, and operation on the physical X30 still require acceptance checks. [Verification and open items](#7-handoff-status)

| Reader | Start here |
| --- | --- |
| Supervisor reviewing the delivery | [Cross-robot research proposal](#8-proposed-research-cross-robot-object-delivery), [package ownership](#2-where-the-code-lives), and [verification and acceptance](#7-handoff-status) |
| Engineer setting up a workstation | [Simulator quick start](#1-build-and-run-the-simulator) and [profile configuration](#5-run-the-profile-you-need) |
| Engineer changing a subsystem | [Runtime interfaces](#3-runtime-interfaces), [implementation by subsystem](#4-implementation-by-subsystem), and [change verification](#6-make-and-verify-a-change) |

## 1. Build and run the simulator

Use Docker with Linux containers and Compose. Run the launcher from Docker-enabled WSL on Windows or from Linux. The simulator image uses ROS 2 Jazzy and Gazebo. Compose mounts the workspace at `/rob7` and the source tree at `/ws/src`. Colcon build, install, and log directories use Docker volumes. [Launcher](../../scripts/launch.sh) · [Base Compose file](../../docker/compose.yaml) · [Simulator Dockerfile](../../docker/sim/Dockerfile)

From the workspace root:

```bash
bash scripts/launch.sh build
bash scripts/launch.sh sim nav:=none
```

In another terminal, enter the running container and check that the simulator publishes odometry and LiDAR data:

```bash
bash scripts/launch.sh shell
ros2 topic echo /odom nav_msgs/msg/Odometry --once --field header
ros2 topic echo /lidar_points sensor_msgs/msg/PointCloud2 --qos-reliability best_effort --once --field header
```

Allow time for Gazebo to spawn the robot. Stop the foreground launch with Ctrl+C. Run `bash scripts/launch.sh sim` for headless Nav2 on the bundled arena map, or `bash scripts/launch.sh gui` for the same profile with a Gazebo window. The GUI uses WSLg or a Linux X11 session with `xauth`. Use `ros2 action info /navigate_to_pose` to check for an action server and `ros2 lifecycle get /bt_navigator` to check that it becomes active. Rebuild workspace packages with `bash scripts/launch.sh rebuild` after code changes. [Top-level launch](../../src/rob7_bringup/launch/rob7.launch.py) · [Navigation launch](../../src/x30_navigation/launch/navigation.launch.py)

## 2. Where the code lives

| Area | Ownership and first file to read |
| --- | --- |
| Bringup | `rob7_bringup` selects simulation or the lab robot and wires the chosen navigation and AI paths. [rob7.launch.py](../../src/rob7_bringup/launch/rob7.launch.py) |
| Simulation | `x30_sim` spawns the robot, drives the kinematic or legged backend, and publishes sensors and odometry. `x30_worlds` holds world assets. [Simulator launch](../../src/x30_sim/launch/sim.launch.py) · [Robot sensor and motion configuration](../../configs/sim/robot_sim.yaml) |
| Mapping and navigation | `x30_navigation` starts Nav2 and its map and localization providers. `x30_fastlio` connects vendor `fast_lio` to the ROS stack. [Navigation launch](../../src/x30_navigation/launch/navigation.launch.py) · [Nav2 tuning](../../src/x30_navigation/config/nav2_params.yaml) · [FAST-LIO launch](../../src/x30_fastlio/launch/fastlio.launch.py) |
| Voice and text tasks | `qwen_voice_manager` produces task JSON and `robot_task_handler` turns it into robot messages. `x30_task_executor` executes in simulation. `reach_module` and `teach_module` handle the lab robot path. [AI node](../../src/qwen_voice_manager/qwen_voice_manager/node.py) · [Handler](../../src/robot_task_handler/robot_task_handler/node.py) · [Simulator executor](../../src/x30_task_executor/x30_task_executor/node.py) |
| Capture and memory | `x30_observation_client` synchronizes RGB, camera info, LiDAR, and TF. `x30_object_memory` hosts the receiving service, object detection, projection, and snapshot store. [Observation package](../../src/x30_observation_client/README.md) · [Memory package](../../src/x30_object_memory/README.md) |
| Rooms, graph, and viewer | `rob7_room_segmentation` derives rooms, `rob7_scene_graph` integrates room and object evidence and answers tasks, and `rob7_scene_graph_viewer` serves the browser UI. `rob7_sysnav_bridge` adapts optional exploration inputs. [Room segmentation](../../src/rob7_room_segmentation/README.md) · [Scene graph](../../src/rob7_scene_graph/README.md) · [Viewer](../../src/rob7_scene_graph_viewer/README.md) · [SysNav bridge](../../src/rob7_sysnav_bridge/README.md) |
| Person following | `rob7_person_follow` estimates camera-based waypoints through Qwen and publishes goals. `rob7_person_follow_sim` supplies a dedicated hospital simulation and web playground. [Follower](../../src/rob7_person_follow/rob7_person_follow/follow.py) · [Playground launch](../../src/rob7_person_follow_sim/launch/playground.launch.py) |
| Shared ROS interfaces | `rob7_msgs` defines Rob7 goal and teach messages. `move_base_msgs` and `livox_ros_driver2` provide compatibility messages used at the legacy planner and LiDAR boundaries. [Rob7 messages](../../src/rob7_msgs/msg) · [Planner messages](../../src/move_base_msgs) · [Livox messages](../../src/livox_ros_driver2) |
| Third-party planners | `fast_lio` is the vendored LiDAR–inertial estimator. `tare_planner`, `terrain_analysis`, and `terrain_analysis_ext` make up the optional exploration path under `src/third_party`. [FAST-LIO sources](../../src/fast_lio) · [Exploration sources](../../src/third_party) |

## 3. Runtime interfaces

```text
Gazebo -> LiDAR, odometry, TF -> localization and Nav2
Nav2 -> /cmd_vel -> simulated X30

/manager/text or microphone -> Qwen voice manager -> /manager/commands
    -> robot task handler -> /robot/goals -> simulator executor -> Nav2
                                          -> robot reach module -> move_base

RGB + LiDAR + TF -> observation client -> HTTP -> object-memory snapshots
    snapshots + room masks -> scene graph -> graph state and task decisions
```

| Interface | What to inspect |
| --- | --- |
| `/odom`, `/lidar_points`, `/camera/color/image_raw`, `/camera/color/camera_info` | Sensor presence, timestamps, and TF from `map` through `odom` to the robot and sensor frames. [Sensor configuration](../../configs/sim/robot_sim.yaml) |
| `/manager/text`, `/manager/commands` | `std_msgs/msg/String` for text input and JSON commands. If Qwen responds but nothing moves, inspect the command before debugging Nav2. [Voice manager](../../src/qwen_voice_manager/qwen_voice_manager/node.py) · [Task handler](../../src/robot_task_handler/robot_task_handler/node.py) |
| `/robot/goals`, `/robot/cancel`, `/robot/teach` | `GoalArray`, `String`, and `CustomTeach` respectively. In sim, the executor converts queued goals into `NavigateToPose` actions and publishes `/robot/status`. [Message definitions](../../src/rob7_msgs/msg) · [Executor](../../src/x30_task_executor/x30_task_executor/node.py) |
| `/robot/tasks`, `/robot/status` | The handler publishes a JSON sequence when it needs to preserve the order across different task types or include a standalone wait. The simulator executor consumes the sequence and reports progress on `/robot/status`. [Task handler](../../src/robot_task_handler/robot_task_handler/node.py) · [Executor](../../src/x30_task_executor/x30_task_executor/node.py) |
| `/move_base/goal`, `/move_base/cancel`, `/planner_status` | The real-target reach node sends legacy planner goals and cancellation messages, and advances its queue from an integer status reported by the lab planner. [Reach node](../../src/reach_module/reach_module/reach_publisher.py) · [Bridge topics](../../docker/real/bridge/config/topics.yaml) |
| `/v1/observations/<id>`, `/v1/queries` | Authenticated object-memory HTTP endpoints for uploading binary observation bundles and requesting object summaries or image-backed review. [Server](../../src/x30_object_memory/src/x30_object_memory/service.py) |
| `CURRENT.json`, `/scene_graph/state`, `/scene_graph/task_decision` | `CURRENT.json` points the graph at the current memory snapshot. The graph publishes state and decision JSON as ROS strings. [Graph node](../../src/rob7_scene_graph/rob7_scene_graph/node.py) · [Decision validation](../../src/rob7_scene_graph/rob7_scene_graph/task_reasoning.py#L703) |

## 4. Implementation by subsystem

### 4.1 Launch and deployment boundaries

The top-level `rob7.launch.py` composes nodes from package launch files. `target:=sim` starts the simulator and can include mapping or navigation. `target:=robot` leaves those simulator components out and selects the lab reach and teach adapters for the Qwen task profile. `ai:=none` is the starting point for diagnosing sensor, TF, or Nav2 issues. The scene-graph launch starts the observation client and graph stack and can add a goal executor when exploration is enabled. Person following has its own launch entry points. [Top-level launch](../../src/rob7_bringup/launch/rob7.launch.py) · [Person-follow launch](../../src/rob7_person_follow/launch/follow.launch.py)

Runtime inputs are split between ROS package configuration and workspace-level configuration. The package shares carry launch files, camera or navigation defaults, and installed entry points. The workspace `configs/` tree holds maps, places and prompts, robot and world settings, and object-memory profiles. The simulator references `ROB7_ROOT=/rob7`. The Humble Dockerfile uses `/root/rob7`. Absolute paths in launch arguments must be visible inside the container that uses them. [Simulator Dockerfile](../../docker/sim/Dockerfile) · [Humble Dockerfile](../../docker/real/Dockerfile.main) · [Configuration tree](../../configs)

### 4.2 Simulator, mapping, and navigation

1. **World and robot startup.** The simulator launch resolves the selected world, generates the robot description, starts Gazebo and the ROS bridge, and starts the chosen locomotion backend. The kinematic backend is useful for testing higher-level behavior, while the legged backend runs the simulated controller and adds stand-up and recovery dependencies. [Simulator launch](../../src/x30_sim/launch/sim.launch.py) · [Kinematic driver](../../src/x30_sim/x30_sim/kinematic_driver.py) · [Legged bridge](../../src/x30_sim/x30_sim/legged_bridge.py)
2. **Sensors and time.** Gazebo publishes the simulated clock and sensor data. LiDAR synchronization and merge combine the simulated scans into `/lidar_points`. Robot odometry and sensor frames feed TF consumers. The capture and navigation processes must agree on simulation time and frame IDs. [LiDAR merge](../../src/x30_sim/x30_sim/lidar_merge.py) · [LiDAR synchronization](../../src/x30_sim/x30_sim/lidar_sync.py) · [Sensor and frame configuration](../../configs/sim/robot_sim.yaml)
3. **Map production and localization.** In mapping mode, choose FAST-LIO with the occupancy mapper, SLAM Toolbox, or the simulator odometry baseline. In navigation mode, Nav2 uses a saved occupancy map, with FAST-LIO, AMCL, or simulator odometry providing localization. The FAST-LIO adapter converts `PointCloud2` to Livox messages, and the localizer uses FAST-LIO odometry to supply `map → odom`. The chosen profile determines which node owns that transform. [Navigation launch](../../src/x30_navigation/launch/navigation.launch.py) · [Livox adapter](../../src/x30_fastlio/x30_fastlio/livox_adapter.py) · [FAST-LIO localizer](../../src/x30_fastlio/x30_fastlio/localizer.py) · [Occupancy mapper](../../src/x30_fastlio/x30_fastlio/grid_mapper.py)
4. **Execution.** Nav2 consumes an occupancy map and localization, plans and controls motion, and sends velocity commands back to the simulator. Engineers should distinguish an action server coming up, a goal being accepted, a route being feasible, and the robot reaching the goal. These are separate observations. [Nav2 parameters](../../src/x30_navigation/config/nav2_params.yaml) · [Navigation launch](../../src/x30_navigation/launch/navigation.launch.py)

### 4.3 Voice and text tasks, queueing, and teaching

The voice manager accepts text directly or through the optional microphone and transcription path. On each request the interpreter reads the current places file and prompt, calls Qwen, validates commands against the map and action contract, and separates user-facing reply text from commands. The reply can go to text or the optional audio player. The handler validates incoming JSON and dispatches through ROS. Its routing depends on the shape of the request. [Task interpreter](../../src/qwen_voice_manager/qwen_voice_manager/agent.py) · [Voice manager](../../src/qwen_voice_manager/qwen_voice_manager/node.py) · [Speech setup](../../src/qwen_voice_manager/qwen_voice_manager/speech.py) · [Reply audio](../../src/qwen_voice_manager/qwen_voice_manager/reply_audio.py) · [Handler](../../src/robot_task_handler/robot_task_handler/node.py)

| Request from the handler | Simulator-side behavior |
| --- | --- |
| Reach-only list | Sends a single `GoalArray` on `/robot/goals`. The executor replaces its pending route and sends one `NavigateToPose` action at a time. |
| Mixed or wait-containing list | Sends the ordered JSON to `/robot/tasks`. The executor sequences Nav2 goals, one-shot waits, and synchronous teach operations. |
| Teach-only list | Sends one `CustomTeach` per operation. The executor looks up the current map pose to add a place, or updates the places file by name to remove it. |
| Cancel | Sends a name on `/robot/cancel`. The simulator executor clears the pending route and cancels the active wait or navigation goal. |

The executor waits for the active action to terminate when handling a replacement route. It also handles cancellation arriving before Nav2 accepts the goal. A failed navigation leg ordinarily clears the remaining queue. Inspect `/robot/status` for progress and errors. The queue mechanics are independent of ROS and can be tested in isolation. [Executor callbacks](../../src/x30_task_executor/x30_task_executor/node.py) · [Queue implementation](../../src/x30_task_executor/x30_task_executor/goal_queue.py)

**Coordinate contract.** A named place may use map metres or image pixels. The executor consults the places data and needs `map_yaml` for pixel waypoints. `MapGeometry` converts the centre of a pixel to metric coordinates using image height, map resolution, and the origin pose, including yaw. The inverse conversion rejects a taught position outside the selected image. Simulator teaching also rejects a missing or stale `map → base_link` transform. [Place-file utilities](../../src/robot_task_handler/robot_task_handler/places.py) · [Pixel conversion](../../src/x30_task_executor/x30_task_executor/mapgeom.py) · [Simulator teach path](../../src/x30_task_executor/x30_task_executor/node.py#L220)

**Lab robot differences.** The reach module appends `GoalArray` entries, forwards them as legacy `move_base` goals, and uses `/planner_status` to advance. The `999` reached code is a placeholder pending confirmation on the robot. Its cancellation callback handles an active or queued goal by name and has its own behavior for a wait in progress. The standard robot launch starts no consumer for the mixed `/robot/tasks` sequence. The teach adapter records the latest `/odom` X/Y, while reach goals are published in `map`. Confirm frame alignment, goal completion, cancellation, and taught-place round trips as part of a lab acceptance run. [Reach adapter](../../src/reach_module/reach_module/reach_publisher.py) · [Teach adapter](../../src/teach_module/teach_module/teach.py) · [Robot launch wiring](../../src/rob7_bringup/launch/rob7.launch.py)

### 4.4 Observation capture and object memory

1. **Capture on the robot side.** The client uses sensor timestamps, camera calibration, and acquisition-time TF. It can archive RGB and pose metadata before LiDAR grounding completes. Retention uses translation, rotation, or maximum idle time, so its target capture rate and retained frame rate can differ. Deferred grounding and uploads use separate bounded work. An archived frame awaiting detection provides acquisition evidence without an object association. [Observation client](../../src/x30_observation_client/x30_observation_client/node.py) · [Capture archive](../../src/x30_object_memory/src/x30_object_memory/frame_archive.py) · [Upload queue](../../src/x30_object_memory/src/x30_object_memory/upload.py)
2. **Transport and validation.** The observation contains a manifest, a JPEG, and LiDAR point blocks. Its binding identifies robot, map, map epoch, localization revision, clock domain, and clock epoch. The service checks binding, timestamp and expiry, scan layout, transform validity, and capture session. Replaying identical bytes for a known sequence returns a duplicate receipt. Conflicting bytes, stale sequence numbers, or a changed session are rejected. [Wire format](../../src/x30_object_memory/src/x30_object_memory/contract.py) · [Receiver](../../src/x30_object_memory/src/x30_object_memory/service.py)
3. **Perception and geometry.** The configured YOLOE backend emits segmentation masks. Text mode takes a vocabulary, while prompt-free mode uses the checkpoint's classes. The detection filter removes selected structural labels, unsuitable mask sizes, and overlapping duplicates. LiDAR returns are projected into the camera, filtered for visibility, and collected from each mask. Depth and connected-component filtering isolate the supported points. The geometry produces a map-frame position and extent, or records bearing-only evidence when support is insufficient. [YOLOE backends](../../src/x30_object_memory/src/x30_perception/backends.py) · [Detection filter](../../src/x30_object_memory/src/x30_object_memory/detection_filter.py) · [LiDAR projection](../../src/x30_object_memory/src/x30_perception/lidar_projector.py)
4. **Association and publication.** The semantic map associates detections with persistent tracks. The store writes revisions and referenced media, then updates `CURRENT.json` to publish the snapshot. This is the handoff boundary to the graph. The client archive, receiver archive, and active memory snapshot have different retention roles. Keep the media referenced by the snapshot when copying a recording for replay. [Association](../../src/x30_object_memory/src/x30_semantic_map/semantic_map.py) · [Store publication](../../src/x30_object_memory/src/x30_object_memory/store.py) · [Graph snapshot adapter](../../src/rob7_scene_graph/rob7_scene_graph/adapters.py)
5. **Optional object query.** `/v1/queries` builds a shortlist from explicit IDs and a heuristic ranker using label, attribute, and spatial evidence. The optional Qwen second look receives shortlisted candidates plus up to two images. The annotator validates evidence references and rechecks the snapshot revision before persisting claims. This path is separate from graph routing, and the heuristic can affect which candidates Qwen sees. [Ranking](../../src/x30_object_memory/src/x30_semantic_map/finder.py) · [Second-look prompt and validation](../../src/x30_object_memory/src/x30_semantic_map/annotator.py)

### 4.5 Room segmentation, graph enrichment, and task decisions

Room segmentation combines an occupancy grid with LiDAR accumulated in map coordinates. It estimates walls and an observed footprint, splits traversable regions using clearance around narrow necks, and matches IDs across updates. The room node publishes region metadata and raster labels. SysNav input decoding is shared with this package. [Room node](../../src/rob7_room_segmentation/rob7_room_segmentation/node.py) · [Segmentation and ID tracking](../../src/rob7_room_segmentation/rob7_room_segmentation/geometry.py) · [Shared input decoding](../../src/rob7_sysnav_bridge/rob7_sysnav_bridge/core.py)

The graph integrates object-memory snapshots with room metadata and labels under a single writer. It maintains object, region, and viewpoint state and exposes a browser viewer through ROS. Model workers can propose enrichment, and code integrates results against the graph revision and evidence they were based on. Role-specific rules and response schemas constrain what the model can return. [Graph engine](../../src/rob7_scene_graph/rob7_scene_graph/engine.py) · [Enrichment scheduling](../../src/rob7_scene_graph/rob7_scene_graph/pipeline.py) · [Agent wrapper](../../src/rob7_scene_graph/rob7_scene_graph/agents.py) · [Viewer](../../src/rob7_scene_graph_viewer/rob7_scene_graph_viewer/node.py)

| Model role | Input and responsibility |
| --- | --- |
| Object describer | Describe one candidate crop and report visual attributes and uncertainty. [Rules](../../src/rob7_scene_graph/rob7_scene_graph/rules/describer.txt) |
| Object connector | Propose directional functional links between supplied objects in one region when evidence supports them. [Rules](../../src/rob7_scene_graph/rob7_scene_graph/rules/connector.txt) |
| Region describer | Infer a likely room function from grouped object descriptions and links. [Rules](../../src/rob7_scene_graph/rob7_scene_graph/rules/region_describer.txt) |
| Task router | Extract the target, explicit properties and relations, possible helper objects, and likely room IDs. [Rules](../../src/rob7_scene_graph/rob7_scene_graph/rules/task_router.txt) |
| Task selector | Select one offered candidate to inspect or return `null`. [Rules](../../src/rob7_scene_graph/rob7_scene_graph/rules/task_selector.txt) |

The task reasoner retrieves candidates from the graph, structures the evidence, and validates the decision against the current snapshot. The ROS defaults disable model-backed task reasoning. When it is enabled, the router and selector can be called under a bounded budget, and a uniquely supported literal match can bypass model calls. Historical records can help identify where to inspect. Current presence depends on fresh evidence. The viewer displays decisions. The separate optional navigator computes a known-free stand-off pose, checks a Nav2 path, and can send a navigation action when motion is explicitly enabled. Arrival and visual confirmation are distinct states. [Task reasoner](../../src/rob7_scene_graph/rob7_scene_graph/task_reasoning.py) · [Optional navigator](../../src/rob7_scene_graph/rob7_scene_graph/navigator.py)

### 4.6 Exploration and person following

**Frontier exploration.** The explorer finds free map cells next to unknown space, filters by clearance and free-space connectivity, groups the cells, and selects a candidate using distance and group size. It sends one goal through the normal goal topic, then excludes nearby repeats after arrival or timeout. It reads the position directly from odometry, so the occupancy map and odometry need aligned coordinates for this path. [Frontier implementation](../../src/rob7_bringup/rob7_bringup/frontier_explorer.py)

**TARE exploration.** The optional SysNav bridge supplies registered scans and state estimation for the terrain and TARE nodes. The relay waits for `/x30/ready`, requests exploration, and forwards useful waypoint updates as Rob7 goals. It limits updates because each new goal array replaces the simulator executor's active route. The HM3D profile defaults to frontier exploration. [SysNav bridge](../../src/rob7_sysnav_bridge/README.md) · [TARE relay](../../src/rob7_bringup/rob7_bringup/explore_relay.py) · [HM3D overlay](../../docker/sim/docker-compose.hm3d.yaml)

**Person following.** The follower sends reference images, recent views, and the newest camera image to Qwen. It validates an answer containing target visibility and a normalized feet point. Code projects the point to a level floor using camera height and field of view, applies a stand-off distance, transforms into map coordinates, and publishes a waypoint. Repeated misses trigger a search toward the last seen position and then turning in place. The follower uses one model worker at a time, suppresses near-identical goal updates, and leaves the last goal active if a model call fails. The hospital playground supplies an independently movable simulated person and a browser view of model and waypoint output. [Follower](../../src/rob7_person_follow/rob7_person_follow/follow.py) · [Model response validation](../../src/rob7_person_follow/rob7_person_follow/qwen.py) · [Playground](../../src/rob7_person_follow_sim/launch/playground.launch.py)

## 5. Run the profile you need

### Qwen voice or text tasks

Set `QWEN_BASE_URL` and `QWEN_API_KEY` in your host shell. The launcher passes the key through, and Compose reads the endpoint and model settings from the host environment. Speech and TTS default to `false` for text-only development.

```bash
bash scripts/launch.sh qwen
```

Named places and prompt rules live in `configs/qwen`. For microphone or speaker work, use the audio Compose overlay and the `speech` or `tts` launch flag. [Qwen configuration](../../configs/qwen) · [Audio overlay](../../docker/sim/docker-compose.audio.yaml)

### Scene graph and object memory

Prepare a running memory service, an observation-client config that reaches it, and a memory directory visible inside the graph container. Pass the directory containing `CURRENT.json` as `memory_root`. Copy the graph YAML for the run and set `scene_graph.output_dir`, `scene_graph.binding_json`, and `room_segmentation.floor_z` in their respective ROS parameter blocks. Match the identity and clock fields in `binding_json` to the capture and memory configuration. Set the room segmentation `map_topic` to the map you publish. The template uses `/remap/map` and the base simulator mapping example below uses `/map`. [Observation config](../../configs/semantic_memory.json) · [Graph world template](../../configs/scene_graph/world.yaml) · [Windows memory helper](../../scripts/semantic_memory.ps1)

```bash
# Inside the simulator container, with these run paths mounted or created
ros2 launch rob7_bringup rob7.launch.py target:=sim ai:=scene_graph \
  nav:=mapping mapper:=sim_odom \
  memory_root:=/memory graph_params:=/rob7/run/world.yaml \
  observation_config:=/rob7/run/observation.json
```

The standard graph profile starts room segmentation, the graph node, and the viewer. The graph's task navigator is opt-in through `brain.launch.py` and motion has its own setting. To inspect saved graph and memory outputs, use `python -m rob7_scene_graph.workbench --help` from a sourced workspace. [Brain launch](../../src/rob7_scene_graph/launch/brain.launch.py) · [Recorded-run workbench](../../src/rob7_scene_graph/rob7_scene_graph/workbench.py)

### HM3D exploration

The HM3D overlay targets scene `00805`. It expects generated live configs from `python scripts/hm3d_live_config.py <recorded-run-dir>`, the HM3D assets, YOLOE weights, a memory token, the legacy service image `rob7-x30-sim:scene-graph-test`, and an external `rob7-sim_collection_deps` volume. The memory startup command clears the contents of the dedicated HM3D memory volume for each new capture session. [HM3D config generator](../../scripts/hm3d_live_config.py) · [HM3D Compose overlay](../../docker/sim/docker-compose.hm3d.yaml)

The overlay defaults to frontier exploration. `explore:=frontier` picks goals from the occupancy map. `explore:=true` selects the TARE planner and requires `sysnav:=true` plus the terrain-analysis and TARE packages. Both exploration paths feed the goal executor through `/robot/goals`. [Frontier explorer](../../src/rob7_bringup/rob7_bringup/frontier_explorer.py) · [Vendor setup script](../../scripts/fetch_exploration.sh) · [Launch wiring](../../src/rob7_bringup/launch/rob7.launch.py)

### Person-follow playground

With the sim image built and `QWEN_BASE_URL` and `QWEN_API_KEY` set, run `bash scripts/launch.sh follow` or `./scripts/follow_playground.ps1` from Windows PowerShell. Open `http://localhost:8088` after startup. If a simulator is already using `rob7_sim`, stop its foreground launch first. The playground starts a hospital world, Nav2, and the follower, and lets you move the simulated person from the browser. [PowerShell entry point](../../scripts/follow_playground.ps1) · [Shared Compose profile](../../docker/sim/docker-compose.follow.yaml) · [Playground launch](../../src/rob7_person_follow_sim/launch/playground.launch.py)

### Lab robot

The real-target path uses ROS 2 Humble and the lab's ROS 1 `move_base` bridge. `target:=robot ai:=qwen` brings up voice/task handling and the reach/teach nodes. Match the robot's DDS settings, map and place coordinates, and bridge topics before sending goals. The real Compose file uses host networking and host-specific PulseAudio paths. [Real container and mounts](../../docker/real/docker-compose.yaml) · [Bridge files](../../docker/real/bridge) · [Lab places](../../configs/qwen/map_lab.json)

## 6. Make and verify a change

| Change | First check |
| --- | --- |
| Robot sensor, motion, or world | Use `ai:=none nav:=none`, inspect the sensor topic and TF, and run `bash scripts/test.sh tests/x30_sim -q`. |
| Nav2 or task execution | Use `ai:=none nav:=navigation localization:=sim_odom` for a Nav2 smoke check. Run `bash scripts/test.sh tests/x30_task_executor tests/rob7_bringup -q` for executor and frontier logic. |
| Voice or task JSON | Start with `bash scripts/test.sh tests/qwen_voice_manager tests/robot_task_handler -q`. Use `/manager/text` to exercise the full simulator path after configuring Qwen. |
| Capture, memory, or graph | Run `bash scripts/test.sh tests/x30_object_memory tests/rob7_room_segmentation tests/rob7_scene_graph tests/rob7_scene_graph_viewer -q`. Check memory binding and TF before debugging graph decisions. |
| Person following | Run `PYTHONPATH=/rob7/src/rob7_person_follow:$PYTHONPATH python3 -B -m pytest -q -p no:cacheprovider /rob7/src/rob7_person_follow/test` inside the Jazzy container. |

Run `bash scripts/test.sh tests -q` from the workspace root for the shared suite. The script relies on the existing Jazzy image, mounts the workspace read-only, and builds a temporary overlay for message and observation dependencies. Person-follow tests live under their package and require the separate command above. Re-run `sim-build` and source the install overlay after changes to packages, launch files, dependencies, or console scripts, then check the installed launch or node. Source-based tests can pass even when a file is missing from the install. [Shared test runner](../../scripts/test.sh) · [Test import setup](../../tests/conftest.py)

## 7. Handoff status

### Checks on 30 November 2026

| Check | Result |
| --- | --- |
| Headless simulator | Rebuilt `x30_sim`, `x30_navigation`, and `rob7_bringup` against the existing Jazzy image. Confirmed the launch argument list and received messages on `/odom` and `/lidar_points`. |
| Nav2 startup | With `localization:=sim_odom`, `/bt_navigator` reached the active lifecycle state and served `/navigate_to_pose`. This check ended before sending a navigation goal. |
| Shared tests | The current source rerun reproduced **493 passed, 6 failed, 2 skipped** in the existing Jazzy image with a fresh test overlay. The prompt-free test returned zero detections. Three ROS capture cases saw one stored revision where they expected at least four. The two remaining capture cases archived one frame where they expected at least eight. Reproduce with `bash scripts/test.sh tests/x30_object_memory/test_prompt_free.py tests/x30_object_memory/test_ros_capture.py -q`. [Prompt-free test](../../tests/x30_object_memory/test_prompt_free.py) · [ROS capture test](../../tests/x30_object_memory/test_ros_capture.py) |
| Person-follow tests | The current source rerun passed all **4 tests** using the separate source-based command above. |
| Compose | The base simulator file and the base with the person-follow overlay passed Compose configuration validation. |
| Launcher | From WSL, the headless launcher published odometry and started the Nav2 action server. The GUI container connected to the WSLg display. The person-follow profile built its two packages and served its playground over HTTP with a local test endpoint configured for Qwen. |

A clean image build, live model requests, HM3D, and physical robot operation remain outside these checks.

The prompt-free fixture supplies a full-image mask, which exceeds the production filter's maximum mask fraction of 50%. The five ROS capture tests use a fixed camera pose and a 12-second loop, while the default stationary capture interval is 30 seconds. These differences explain why the current fixture assumptions need review against the intended runtime behavior. [Mask filter](../../src/x30_object_memory/src/x30_object_memory/detection_filter.py) · [Capture retention defaults](../../src/x30_observation_client/x30_observation_client/node.py#L336)

### Deployment dependencies and acceptance checks

| Area | What the recipient needs or should verify |
| --- | --- |
| Rebuild on a new machine | Build the Jazzy image from the delivered workspace, source the Colcon overlay, reproduce the base sensor and Nav2 smoke checks, and record the image ID used. |
| Qwen and audio | Supply a reachable endpoint, model name, and credentials through runtime configuration. Exercise a known-place text task first, then check microphone, wake word, and TTS if used. The simulator has separate GUI and audio overlays. [Simulator overlays](../../docker/sim) |
| Object memory and scene graph | Provide the detector checkpoint and run configuration, check memory-service connectivity and quotas, reproduce capture and publication under a fresh binding, and confirm the viewer can read the snapshot and its media. Run a grounded query with live model access if that mode will be used. |
| HM3D and person following | Provide HM3D assets and the required memory-service dependencies for the exploration profile. For person following, verify camera geometry, localization, goal updates, and behavior after target loss or model failure. |
| Lab robot | Build and smoke-test the Humble and bridge containers with the lab's networking and hardware settings. Confirm bridge message flow, planner status, cancellation, map/odometry alignment, and which task types the deployment supports before accepting physical operation. [Robot Compose](../../docker/real/docker-compose.yaml) · [Planner bridge](../../docker/real/bridge) · [Livox bridge](../../docker/real/livox_bridge) |

### Earlier work

- The 19 November package simplification pass merged seven Python modules across the simulator, object memory, graph, and room segmentation. Its recorded suite result was **487 passed, 2 skipped**. The workspace later gained HM3D exploration, capture changes, and the person-follow packages.
- The root README records an earlier simulator Nav2 run that accepted a goal and was still en route at the 60-second cutoff. [Earlier verification](../../README.md#verified-19-nov-2026-in-the-existing-jazzy-image)

## 8. Proposed research: cross-robot object delivery

**Research question.** On a second mobile robot, does a scene graph improve object retrieval and delivery over searching from the current camera view alone? Can different models handle task interpretation, scene understanding, and grasp proposals while sharing the same navigation and manipulation interfaces?

Start with one model-independent mission, such as **“Bring the blue bottle from the workbench to the marked drop-off tray.”** Assume an indoor mapped space, one mobile base with a controllable arm and gripper, a calibrated camera, and a predefined drop-off pose. Use rigid, unfilled test objects that fit the gripper. A completed mission means the requested object is verified in the tray after release.

### Reuse and integration work

| Layer | Reuse from Rob7 | Work on the new robot |
| --- | --- | --- |
| Perception and memory | Timestamped observations, object tracks, map-frame positions, room membership, and visual evidence. | Adapt sensor topics, calibration, transforms, and localization. Start a fresh memory binding for the robot and run. A platform without compatible LiDAR grounding needs a tested adapter or a revised perception path. |
| Task reasoning | The graph reasoner can interpret an object request, retrieve candidates globally, and return a decision with evidence. | Add a mission coordinator that tracks the requested object, destination, and execution state. Keep the first drop-off pose preconfigured so retrieval can be evaluated independently of destination interpretation. |
| Mobile navigation | The optional graph navigator computes and checks a stand-off approach and can ask for fresh evidence after arrival. | Connect the new base through Nav2 or an equivalent adapter. Tune footprint, clearance, map topics, and approach poses for the platform. Verify that the camera and arm can reach suitable views and working poses. |
| Picking, carrying, and placement | Object IDs and map poses give the robot a search and approach target. | Obtain a fresh object pose in the manipulation frame, estimate grasp candidates, plan collision-checked arm motion, and verify the grasp. Add a payload-aware carry state, plan placement, and verify release and delivery. |

The scene graph's map-frame object centroid is adequate as an input to an approach planner. Grasping needs a fresh local estimate of the object's pose and grasp geometry. The coordinator should associate that estimate with the requested graph object before lifting. After lift, it should track that the object is held and update the graph after placement is verified. [Observation client](../../src/x30_observation_client/x30_observation_client/node.py) · [Scene-graph reasoner](../../src/rob7_scene_graph/rob7_scene_graph/task_reasoning.py) · [Approach navigator](../../src/rob7_scene_graph/rob7_scene_graph/navigator.py)

```text
User task -> resolve object and destination -> graph shortlist and evidence
    -> navigate to approach pose -> confirm identity with fresh observations
    -> estimate local pose and grasp -> plan and execute pick -> verify held
    -> navigate to drop-off -> plan and execute placement -> verify delivery
```

The coordinator should advance only after it receives evidence of each stage's completion. If the target has moved, reacquire it or report that it could not be found. If a grasp cannot be verified, do not mark the object as carried or proceed to delivery. Record the failed stage and why the mission stopped so perception errors can be distinguished from navigation or hardware failures.

### Using and comparing different models

| Role | Candidate division of work | Output for the next stage |
| --- | --- | --- |
| Task interpretation | Compare language models that extract the requested object, properties, source constraints, and destination. | Structured task intent. |
| Object perception and matching | Use an instance segmentation model for masks and a vision-language model for ambiguous appearance or identity checks. | Object candidates with observations and confidence. |
| Grasp estimation | Compare a dedicated grasp model with a geometry-based grasp baseline for the chosen test objects. | Candidate grasp poses and scores in a calibrated frame. |
| Physical execution | Keep the same navigation and arm planners, feasibility checks, and controllers across model comparisons. | Action results, grasp confirmation, and release confirmation. |

The current scene-graph node uses one shared Qwen model setting for its enrichment and task reasoning pipelines. Independent model selection by role would require explicit configuration and adapter work. Keep the candidate list, prompts, model versions, and decision outputs in the run log. The object-memory query also ranks candidates before its optional model review, so measure whether the correct object reaches the shortlist before attributing a miss to the model. [Current model configuration](../../src/rob7_scene_graph/rob7_scene_graph/node.py#L156) · [Object-memory shortlist](../../src/x30_object_memory/src/x30_semantic_map/annotator.py)

### Demonstration and evaluation

1. **Port perception and navigation.** Confirm the new robot can publish compatible observations, build a graph, resolve a recorded target, navigate to a valid stand-off pose, and confirm the target in a fresh view. Repeat with the target moved after mapping.
2. **Validate manipulation separately.** Start with a visible object and a fixed base at a known pickup station. Demonstrate identity checks, pick and hold verification, and placement before combining them with autonomous travel.
3. **Run complete delivery trials.** Include a descriptive request, two similar objects, a moved object, and an absent object. Count a correct “object absent” outcome separately from delivery success. Compare graph-assisted search and a fixed location-search policy using only current camera observations. Keep the same layouts, starts, trial budget, and downstream planners.
4. **Change one model role at a time.** Report correct target inclusion in the shortlist, correct identity at pickup, approaches completed, verified grasps, verified deliveries, wrong-object picks, and time to completion. Report counts alongside rates and log where each trial stopped. Hold the other model roles and planner settings fixed for each comparison.

Adding several models at once would make performance changes difficult to attribute. A fixed drop-off and a single robot keep the first experiment focused on transferable object memory and retrieval. Once that works, the same mission can test language-selected destinations or a second manipulation platform.

## Related

- [Scene-graph package overview](../../src/rob7_scene_graph/README.md)
- [Scene-graph and task reasoning tests](../../tests/rob7_scene_graph)

## Update log

- 30 November 2026 — Added the implementation and developer handoff for the current `Rob7_clean` snapshot.
- 30 November 2026 — Expanded the handoff into an engineering report covering subsystem internals, simulator and lab behavior, model boundaries, and deployment acceptance.
- 30 November 2026 — Added the cross-robot navigation, picking, and delivery research proposal.
