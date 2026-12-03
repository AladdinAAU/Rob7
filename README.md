# Rob7: X30 robot simulation, navigation and two AI pipelines

One ROS 2 workspace (`src/`), one launch file. The same packages build on ROS 2 Jazzy (simulator image) and
Humble (real-robot image).

```
voice / text ──► Qwen task interpreter (qwen_voice_manager)  ── validated JSON
                      ▼
               robot_task_handler  (single dispatcher)
   reach place ─► /robot/goals ─► executor ─► Nav2
   reach target ► /scene_graph/navigate_instruction ─► navigator ─► Nav2
   teach ───────► /robot/teach ─► places file
   follow ──────► /person_follow/enable ─► rob7_person_follow
   cancel ──────► clears goals, stops navigator and follower
```

| Request | Result |
|---|---|
| "Go to the charging station" | **Reach** a taught place (places file, Nav2). |
| "Take me to the bathroom", "find the red mug" | **Reach** a scene-graph target: Qwen picks a room or object from the graph, Nav2 drives there, a fresh sighting confirms arrival. |
| "Remember this spot as the train station" | **Teach** saves the current pose under a name (places file only, not yet a graph node). |
| "Follow her" / "stop following" | **Follow** on/off. Qwen3-VL matches the camera to reference photos and sends waypoints. |
| "Stop" | **Cancel** everything. |

Follow and Cancel are standalone; a scene-graph Reach must be the only task in its list.
Details: [engineering report](<docs/specs/(nov-26)-rob7-implementation.md>).

## Layout

| Path | Contents |
|---|---|
| `src/` | the workspace, 22 packages (table below) |
| `tests/` | all tests, one folder per package |
| `configs/` | `sim/` robot and worlds (incl. `sim/hm3d/`), `maps/`, `qwen/` rules and places, `scene_graph/`, `voice/`, `real/cyclonedds.xml` |
| `docker/` | `compose.yaml`, `sim/` (Jazzy), `real/` (Humble, ROS 1 bridge, Livox bridge) |
| `docs/` | scene-graph contracts and the implementation report |
| `scripts/` | simulator launcher, test runner, setup tools |

## Packages

| Group | Package | Role |
|---|---|---|
| Entry | `rob7_bringup` | `rob7.launch.py`, the single launch file |
| Interfaces | `rob7_msgs` | `GoalArray`, `CustomGoal`, `CustomTeach` |
| | `move_base_msgs`, `livox_ros_driver2` | message-only packages for the real robot and Livox |
| Simulation | `x30_sim` | Gazebo X30, sensors, kinematic or legged driver, `/odom`, joystick |
| | `x30_worlds` | world and model assets |
| SLAM / odometry | `fast_lio` (vendored C++), `x30_fastlio` | LiDAR odometry, `map→odom`, occupancy mapper |
| Navigation | `x30_navigation` | Nav2, map server / SLAM Toolbox, saved maps |
| Qwen commands | `qwen_voice_manager` | voice or text → Qwen → validated JSON tasks |
| | `robot_task_handler` | JSON → `/robot/goals`, `/robot/cancel`, `/robot/teach`; places file |
| | `x30_task_executor` | sim backend: goal queue → Nav2 `NavigateToPose` |
| | `reach_module`, `teach_module` | real-robot backend: goals → ROS 1 `move_base`; teach from `/odom` |
| Scene graph | `x30_observation_client` | camera, LiDAR and TF → observation bundles |
| | `x30_object_memory` | off-board object memory service (YOLOE + Qwen), perception and semantic-map libraries |
| | `rob7_room_segmentation` | rooms from the map and LiDAR, with stable room identities over time |
| | `rob7_scene_graph` | rooms/objects/viewpoints graph, Qwen enrichment, task reasoning, navigator |
| | `rob7_scene_graph_viewer` | live graph viewer |
| | `rob7_sysnav_bridge` | optional SysNav input adapters (sim and real profiles) |
| Person follow | `rob7_person_follow` | Qwen3-VL picks the follow waypoint for a person shown in reference photos; switched by `/person_follow/enable` |
| | `rob7_person_follow_sim` | simulation-only test bench: a controllable person in Gazebo and a web page to steer it |

Packages talk over plain topics: `/manager/*` (voice → handler), `/robot/*` (handler → backend),
`/scene_graph/*` (graph ↔ navigator/viewer), `/odom`, `/lidar_points`, `/camera/*`.

## Quick start

Run from the workspace root in Docker-enabled WSL or Linux.

```bash
bash scripts/launch.sh build      # first-time image build
bash scripts/launch.sh sim        # headless Gazebo and Nav2
bash scripts/launch.sh gui        # Gazebo window and Nav2
bash scripts/launch.sh qwen       # Qwen tasks (needs QWEN_BASE_URL, QWEN_API_KEY)
bash scripts/launch.sh follow     # person-follow playground, http://localhost:8088
bash scripts/launch.sh --help
```

Overrides go after the command, e.g. `bash scripts/launch.sh gui nav:=none joystick:=true`. Text input for
Qwen: publish a `std_msgs/String` on `/manager/text`. Scene-graph, HM3D and real-robot profiles:
[profile setup](<docs/specs/(nov-26)-rob7-implementation.md#5-run-the-profile-you-need>).

### Worlds

The X30 in the three simulated homes (Gazebo, kinematic driver, GPU rendering).

![apt_01](docs/images/sim_apt_01.png)
**`apt_01`**: the apartment, a simple model-built world.

![HM3D 00805](docs/images/sim_hm3d_00805.png)
**HM3D `00805`**: a scanned 116 m² home.

<!-- add docs/images/sim_hm3d_00807.png, then uncomment:
![HM3D 00807](docs/images/sim_hm3d_00807.png)
**HM3D `00807`**: a scanned 256 m² flat.
-->

## Scene-graph pipeline

1. **Explore and capture**: frontier goals while the observation client uploads camera and LiDAR bundles.
2. **Build**: rooms, objects and viewpoints become `graph.json`; claims are tied to the geometry they describe.
3. **Enrich with Qwen**: objects described, functional links added, rooms named (fixtures override a contradicting label).
4. **Navigate**: `scene_graph_navigator` takes an instruction, Qwen picks a target, Nav2 drives, a fresh sighting confirms.

### Room segmentation

Pure geometry, no model. LiDAR is binned by height; walls are cells with ≥ 2 hits in ≥ 10 bins between 0.85 and
2.05 m. The free space is eroded by 0.45 m so doorways break; cores ≥ 1.5 m² seed a wall-constrained geodesic
growth, giving each free cell one room. A Hungarian IoU tracker (min 0.3, 3 updates to confirm, 10 to forget)
keeps room ids stable. Thresholds: `Settings` in `geometry.py`.

### Scene graph layers

Each layer uses the one below as evidence. Qwen output is a hypothesis, never a measurement. Rules for each
role are in `src/rob7_scene_graph/rob7_scene_graph/rules/`.

| Layer | Qwen role | Instruction in short |
|---|---|---|
| 1. Rooms | none | geometry only (above) |
| 2. Objects | none | YOLOE detections projected with LiDAR depth; the label is only a hint |
| 3. Object description | **describer** | describe only the crop; return unknown when unclear; ignore a contradicted detector label |
| 4. Functional links | **connector** | relate only supplied ids, 2–12 words, no spatial inference; empty list is a fine answer |
| 5. Room naming | **region_describer** | name the room's function; fixtures (toilet, bathtub) outvote everything |
| 6. Task routing | **task_router** | keep the requested item, restrict to a room only if named, null target if unclear |
| 7. Target selection | **task_selector** | prefer direct evidence; memories guide inspection, proximity is not proof |

Code gates around the model: room membership is exact raster membership; the fixture rule overrides a wrong
room label; a decision is rejected if anything it depended on changed meanwhile; arrival needs a fresh sighting.

### Gallery

Offline workbench plots (`python -m rob7_scene_graph.workbench`). Coloured masks are rooms (named by Qwen),
green dots objects, orange robot viewpoints, blue room anchors.

![apt_01](docs/images/scene_graph_apt_01.png)
**`apt_01` apartment**: 6 rooms (office, bedrooms, living room), 313 nodes.

![HM3D 00805](docs/images/scene_graph_hm3d_00805.png)
**HM3D `00805`**: 116 m² home, 641 nodes; the bathroom is identified from its fixtures.

![HM3D 00807](docs/images/scene_graph_hm3d_00807.png)
**HM3D `00807`**: 256 m² flat, 1,046 nodes; the yellow crosshair is an inspection point from a task answer.

HM3D scenes are licensed and not included; only derived plots are.

### Offline workbench

No ROS needed:

```bash
PYTHONPATH=<src packages> python -m rob7_scene_graph.workbench --runs <runs dir> --output <scratch dir>
```

Single run: `--graph <graph.json> --memory-root <memory>`. Add `--use-model --base-url <Qwen URL>` (and
`QWEN_API_KEY`) to enrich and answer instructions as dry runs.

### Live HM3D and apartment demos

| Script | Use |
|---|---|
| `.hm3d_live/launch_hm3d.sh <scene>` | launch an HM3D world (`00805`, `00807`) |
| `.hm3d_live/demo_hm3d.sh <scene>` | explore with live Qwen enrichment (needs `QWEN_KEY`) |
| `.hm3d_live/demo_nav.sh start \| go "<instruction>" \| stop \| status` | navigator beside a live run |
| `.hospital_live/launch.sh` | hospital or apartment world (`WORLD=apt_01`) |

Gazebo leaks about 13 GB/hour, so a live run lasts about an hour. HM3D runs at about 0.3× real time. The
memory service accepts only HTTPS or loopback Qwen URLs.

## Scripts and tests

| Script | Use |
|---|---|
| `test.sh` | run tests in the Jazzy image (`scripts/test.sh tests/x30_sim -q` for one package) |
| `semantic_memory.ps1` | manage the object-memory service on Windows |
| `hm3d_live_config.py` | config for an HM3D run |
| `fetch_exploration.sh` | optional TARE and terrain-analysis packages |
| `follow_playground.ps1` | person-follow playground from PowerShell |
| `label_map.py` | legacy waypoint editor, no caller |

Env: `ROB7_ROOT`, `QWEN_BASE_URL`, `QWEN_API_KEY`, `QWEN_MODEL`. No keys are stored in the repository.

## Known limitations

* Real-robot images (`docker/real/*`) not run on hardware since consolidation.
* Nav2 MPPI can stall on tight goals in the simulator.
* `reach_module`'s `REACHED = 999` is a placeholder to confirm on the robot.
* Live runs are bounded by Gazebo memory growth.
* HM3D scenes and recorded runs are not in the repository.
