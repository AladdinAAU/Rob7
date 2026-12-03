# x30_object_memory

Shared observation transport plus the off-board object memory service (`rob7-memory`). Four importable libraries live in `src/`:

| Library | What it does |
|---|---|
| `x30_object_memory` | wire contract (`contract.py`), spool/upload from the robot (`upload.py`), store, frame archive, HTTP service |
| `x30_perception` | camera model, YOLOE backend, LiDAR-to-mask projection into object instances |
| `x30_semantic_map` | semantic map, attribute/relation annotation with Qwen, finder |
| `x30_common` | OpenAI-compatible VLM client (`vlm_client.py`), image helpers |

Observation bundles are built by `x30_observation_client`; the graph is built by `rob7_scene_graph`. Tests: `tests/x30_object_memory`.
