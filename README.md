# Rob7: X30 robot simulation, navigation and two AI pipelines

One repository, one ROS 2 workspace (`src/`), one launch file. The same packages build on
ROS 2 Jazzy (simulator image) and Humble (real-robot image).

```
sim / robot ──► localisation + Nav2 ──► /robot/goals ◄── AI pipeline  (qwen | scene_graph)
```

The two AI pipelines now share one command path. A spoken or typed request goes to Qwen once, and the answer
decides which part of the robot acts:

```
voice / text ──► Qwen task interpreter (qwen_voice_manager)
                      │  validated JSON: reach · teach · wait · cancel · follow
                      ▼
               robot_task_handler  (the single dispatcher)
   ┌──────────────┬──────────────┬─────────────────┬──────────────────┐
   │ reach place  │ reach target │ teach           │ follow on / off   │
   │ (taught map) │ (scene graph)│ add/remove spot │                   │
   ▼              ▼              ▼                 ▼
/robot/goals   /scene_graph/   /robot/teach    /person_follow/enable
 → executor     navigate_       → places file   → rob7_person_follow
 → Nav2         instruction     (map_*.json)      (Qwen3-VL picks waypoints)
                → navigator → Nav2
```

| Request | What happens |
|---|---|
| "Go to the charging station" | **Reach** a taught place: its coordinates come from the places file, and the executor drives there with Nav2. |
| "Take me to the bathroom", "find the red mug" | **Reach** a target: the text is not a taught place, so it goes to the scene-graph navigator. Qwen picks a room or object from the graph, Nav2 drives to an approach point, and a fresh sighting confirms arrival. |
| "Remember this spot as the train station" | **Teach** records the robot's current position under that name and descriptor. The place is then available to Reach. Removing a spot works the same way. |
| "Follow her", "stop following" | **Follow** turns the person follower on or off. When on, Qwen3-VL compares the camera frame with reference photos and sends follow waypoints to `/robot/goals`. |
| "Stop" | **Cancel** clears the goal queue, cancels the navigator and turns following off. |

Rules that keep this predictable: Follow and Cancel are standalone commands. A target Reach must be the only
task in its list, since the navigator runs its own Nav2 goal and the queue cannot wait on it. Qwen's output is
validated twice (in the task interpreter and again in the handler) before anything is published.

Not yet merged: teach writes to the places file, not into the scene graph itself. The graph has no way to
accept user-added places, so a taught spot is reachable by name but does not appear as a graph node.

The two AI pipelines in detail:

* **Qwen task pipeline**: voice or text → Qwen → validated JSON tasks → goals.
* **Scene-graph pipeline**: the robot builds a persistent graph of rooms, objects and viewpoints while it
  explores. Qwen names rooms and objects from the evidence, and an instruction such as
  "go to the bedroom" is grounded in that graph, then driven with Nav2 and checked on arrival.

Architecture, subsystem details, simulator setup and handoff verification are in the
[engineering implementation report](<docs/specs/(nov-26)-rob7-implementation.md>).

## Layout

| Path | Contents |
|---|---|
| `src/` | the workspace, 22 packages (table below) |
| `tests/` | all tests, one folder per package |
| `configs/` | non-code inputs: `sim/` robot and worlds (including `sim/hm3d/`), `maps/`, `qwen/` rules and places, `scene_graph/`, `voice/`, `real/cyclonedds.xml` |
| `docker/` | `compose.yaml`, `sim/` (Jazzy image) and `real/` (Humble image, ROS 1 bridge, Livox bridge) |
| `docs/` | scene-graph contracts and the implementation report |
| `scripts/` | simulator launcher, test runner, and setup tools for memory, exploration and maps |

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
| AI 1: Qwen | `qwen_voice_manager` | voice or text → Qwen → validated JSON tasks |
| | `robot_task_handler` | JSON → `/robot/goals`, `/robot/cancel`, `/robot/teach`; places file |
| | `x30_task_executor` | sim backend: goal queue → Nav2 `NavigateToPose` |
| | `reach_module`, `teach_module` | real-robot backend: goals → ROS 1 `move_base`; teach from `/odom` |
| AI 2: scene graph | `x30_observation_client` | camera, LiDAR and TF → observation bundles |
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

Run from the workspace root in Docker-enabled WSL or Linux. The GUI uses WSLg on Windows or X11 on Linux.

```bash
bash scripts/launch.sh build          # first-time image build
bash scripts/launch.sh sim            # headless Gazebo and Nav2
bash scripts/launch.sh gui            # Gazebo window and Nav2
bash scripts/launch.sh shell          # ROS shell in the running simulator
bash scripts/launch.sh rebuild        # rebuild after source changes
bash scripts/launch.sh --help
```

Stop the foreground launch with Ctrl+C before starting another profile. The simulator starts with AI disabled
and uses simulator odometry for Nav2. Overrides go after the command, for example
`bash scripts/launch.sh gui nav:=none joystick:=true`. Save a map from the ROS shell with
`ros2 run x30_navigation save_map <world>`.

**Qwen tasks.** Set `QWEN_BASE_URL` and `QWEN_API_KEY` in the launch shell, then run
`bash scripts/launch.sh qwen` or `bash scripts/launch.sh gui ai:=qwen`. Publish a `std_msgs/String` on
`/manager/text` for text input.

**Person-follow playground.** `bash scripts/launch.sh follow` or `./scripts/follow_playground.ps1` from
Windows PowerShell, then open `http://localhost:8088`.

The scene-graph, HM3D and physical-robot profiles have extra setup requirements; see the
[profile setup in the engineering report](<docs/specs/(nov-26)-rob7-implementation.md#5-run-the-profile-you-need>).

## Scene-graph pipeline

1. **Explore and capture.** The frontier explorer (off by default in the HM3D scripts) sends goals while the
   observation client uploads camera and LiDAR bundles to the object-memory service.
2. **Build the graph.** Room segmentation, object detection and viewpoints become `graph.json`. Room
   membership is exact raster-cell membership, and semantic claims are tied to the geometry they describe.
3. **Enrich with Qwen.** A describer names objects, a connector adds functional links, and a room describer
   names rooms. Fixture rules (toilet, bathtub, shower) override a contradicting room label while keeping the
   raw model answer in the claim.
4. **Navigate by instruction.** The navigator (`scene_graph_navigator`) listens on
   `/scene_graph/navigate_instruction`, asks Qwen to pick a target from the graph, drives there with Nav2, and
   reports on `/scene_graph/navigation_result`. It refuses a decision if anything it depended on changed
   while it was reasoning.

Because Qwen runs on the same GPU and RAM as the simulator, you can capture first with Qwen off and enrich
later from the saved data. The offline workbench below does exactly that.

### How room segmentation works

`rob7_room_segmentation` is pure geometry. No model is involved, and a room label never implies a semantic claim.

1. **Evidence.** Each LiDAR scan is binned into a 3D grid on the occupancy map: hit counts per cell and
   height bin, plus which cells were observed and which are occupied.
2. **Footprint.** Observed cells are closed morphologically (0.15 m), small holes (≤ 1 m²) are filled, and only
   the largest component inside the closed occupied envelope is kept.
3. **Walls.** A cell is wall if it has scan support (≥ 2 hits) in at least 10 height bins between 0.85 m and
   2.05 m above the floor. Wall-height evidence ignores furniture and the floor.
4. **Free-space domain.** Footprint minus walls; components smaller than 2 m² are dropped.
5. **Split into rooms.** The domain is eroded by 0.45 m so that doorways and narrow necks break apart. Each
   remaining core of at least 1.5 m² becomes a seed, and the seeds are expanded by wall-constrained geodesic
   growth so every free cell gets exactly one room. Small disconnected pieces stay unassigned instead of
   being attached across unknown space.
6. **Stable identities.** A tracker matches each new segmentation to the previous one by Hungarian assignment
   on IoU (min 0.3). A new room must persist for 3 updates before it is confirmed, and a room that disappears
   keeps its id for 10 updates, so rooms do not renumber while the map grows.

All thresholds live in `Settings` in `geometry.py`.

### How the scene graph is built, layer by layer

Each layer takes the layer below it as evidence and writes claims that are tied to the geometry they describe
(`geometry_sha256`). If the geometry changes, the claim is stale until it is asked again. Qwen outputs are
hypotheses, never measurements. The instructions for each Qwen role live in
`src/rob7_scene_graph/rob7_scene_graph/rules/`.

| Layer | Built from | Output | Qwen role and instruction (`rules/`) |
|---|---|---|---|
| 1. Rooms | LiDAR + map (above) | regions with polygons and ids | none |
| 2. Objects | camera detections (YOLOE open vocabulary) projected with LiDAR depth | object id, position, size, detector label, room | none; the detector label is only a hint |
| 3. Object description | one image crop per object | category, one-sentence description, attributes, extent, confidence | **describer**: describe only the supplied crop, say so when the crop is partial or has several objects, never merge ids, infer relations or choose rooms. Detector names come from a huge vocabulary and are often wrong, so ignore the hint when the crop contradicts it. Return unknown or low confidence when unclear. |
| 4. Functional links | the described objects in one room | directional phrases such as "can pour water into" | **connector**: relate only supplied ids, 2–12 words per relation, state potential use rather than a past action, no spatial inference, no invented compatibility (a key does not open a door without evidence). An empty list is the preferred answer when unsupported. |
| 5. Room naming | compact object groups and links per room | category, one-sentence description, confidence | **region_describer**: name the room's likely function from the groups. Counts do not prove distinct objects. Fixtures decide function (toilet, bidet, urinal, bathtub or shower means bathroom); a stove or refrigerator means kitchen; a clear bed means bedroom; a sofa with a table means living room. Bed-like names (bed frame, yoga mat) never outvote a fixture. |
| 6. Task routing | the user's instruction plus room names and hints | target item, properties, helper categories, up to 2 candidate rooms | **task_router**: keep the requested item (a refrigerator is a search helper, not food), list only explicit properties, restrict to a room only if the user names one, use a null target for an unclear goal, never invent observed objects. |
| 7. Target selection | enriched candidates across the chosen rooms | one candidate id, or none | **task_selector**: prefer evidence of the requested item over a place that might contain it, use functional links, treat historical or ambiguous memories as guidance for inspection rather than confirmation, and never treat proximity or a shared room as proof of contents. |

Code gates around the model:

* **Raster membership is exact.** An object belongs to the room whose cells contain it. Wall-mounted objects
  within 0.3 m of a single room count as evidence for that room but not as members.
* **Fixture rule.** If the model's room answer contradicts the fixtures in the room, the code overrides it and
  keeps the raw model answer in the claim.
* **Selection is validated.** A chosen target must be uniquely grounded by the code's own query. If any object,
  room or link the decision depended on changed while the model was reasoning, the result is rejected and the
  request must be repeated.
* **Arrival is not assumed.** The robot drives to the remembered position, then needs a fresh sighting
  before the target counts as confirmed.

### Gallery: the scene graphs we built

Screenshots of the offline workbench (`python -m rob7_scene_graph.workbench`), one per world. Each one
shows the map, the rooms (coloured masks with Qwen's names), the objects (green), the robot's viewpoints
(orange) and the room anchors (blue). The table underneath lists every node, and the right panel is
"Ask the robot", which answers an instruction as a dry run. Only derived plots are included here; the HM3D
scenes themselves are licensed and are not part of this repository.

| World | What it shows |
|---|---|
| ![Apartment](docs/images/scene_graph_apt_01.png) | **`apt_01`, the apartment** (6 rooms, 313 nodes). Rooms named by Qwen: office, two bedrooms and living room, split cleanly by the room segmentation. Good for seeing how rooms, objects and viewpoints relate. |
| ![HM3D 00805](docs/images/scene_graph_hm3d_00805.png) | **HM3D `00805`**, a 116 m² home (641 nodes). The bathroom is picked out from the fixtures inside it. The right panel shows the navigator asking which room or object to look in when the target is not in the graph. |
| ![HM3D 00807](docs/images/scene_graph_hm3d_00807.png) | **HM3D `00807`**, a 256 m² flat (1,046 nodes). Several bedrooms, living rooms, a bathroom and a bedroom with ensuite bathroom. The right panel shows a task answer: "I can inspect the recorded refrigerator; it still needs verification", with an inspection point on the map. |

### Offline workbench

No ROS needed. The dropdown switches between recorded runs:

```bash
PYTHONPATH=<src packages> python -m rob7_scene_graph.workbench --runs <runs dir> --output <scratch dir>
```

For a single run use `--graph <graph.json> --memory-root <memory>`. Add `--use-model --base-url <Qwen URL>`
(and set `QWEN_API_KEY`) to enrich rooms and objects and to answer instructions as dry runs.

### Live HM3D and apartment demos

| Script | Use |
|---|---|
| `.hm3d_live/launch_hm3d.sh <scene>` | launch an HM3D world (`00805`, `00807`) with a fresh map epoch |
| `.hm3d_live/demo_hm3d.sh <scene>` | explore with live Qwen enrichment (needs `QWEN_KEY`) |
| `.hm3d_live/demo_nav.sh start \| go "<instruction>" \| stop \| status` | run the navigator beside a live run |
| `.hospital_live/launch.sh` | launch with the hospital or apartment world (`WORLD=apt_01`) |

Notes for live runs: Gazebo's memory grows by roughly 13 GB per hour, so give a run about an hour and
watch the WSL memory limit. HM3D scenes run at about 0.3× real time. The memory service only accepts an
HTTPS or loopback Qwen URL.

## Supporting scripts

| Script | When to use it |
|---|---|
| `test.sh` | run workspace tests in the Jazzy image |
| `semantic_memory.ps1` | manage or query the off-board object-memory service on Windows |
| `hm3d_live_config.py` | generate matching observation and graph configuration for an HM3D run |
| `fetch_exploration.sh` | provision the optional TARE and terrain-analysis packages |
| `follow_playground.ps1` | launch the person-follow playground from Windows PowerShell |
| `label_map.py` | legacy manual waypoint editor with no in-repo caller |

Environment variables: `ROB7_ROOT` (repo root, `/rob7` in the images), `QWEN_BASE_URL`, `QWEN_API_KEY`,
`QWEN_MODEL`.

## Tests

`scripts/test.sh` runs everything under `tests/` inside the Jazzy image and writes nothing into the repo.
`scripts/test.sh tests/x30_sim -q` runs one package. It needs the image `rob7-sim:jazzy`
(`docker compose -f docker/compose.yaml build`). Pure-Python packages also run on a host with
`pytest tests/<pkg>`; ROS packages need a sourced ROS 2 shell.

## Known limitations

* The real-robot images (`docker/real/*`: Humble, ROS 1 bridge, Livox bridge) have not been run on hardware
  since the repository was consolidated.
* Nav2 with MPPI can stall on tight goals in the simulator ("optimizer fail" warnings); the parameters are
  unchanged from the original setup.
* `reach_module`'s `REACHED = 999` is a placeholder to confirm on the robot.
* Live runs are bounded by the Gazebo memory growth described above.
* Datasets (HM3D scenes) and recorded runs are not part of the repository and must be obtained separately.

## Secrets

No keys are stored in the repository. Provide the Qwen key through `QWEN_API_KEY` (or the per-script
variables above) and keep it out of version control.
