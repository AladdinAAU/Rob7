# rob7_scene_graph

Builds and maintains the rooms / objects / viewpoints graph, enriches it with Qwen, and answers task instructions.

| File | What it does |
|---|---|
| `node.py` | ROS node `scene_graph`: ingests object-memory observations, runs enrichment jobs, serves `/scene_graph/*` |
| `engine.py` | `SceneGraph` state, geometry links, rasters, canonical JSON / hashing / atomic write |
| `adapters.py`, `coverage.py` | validate and convert incoming events and viewpoints |
| `agents.py` (incl. model views), `model_client.py` (incl. endpoint lookup) | one Qwen conversation per role (`rules/<role>.txt`), bounded HTTP client, endpoint lookup |
| `enrichment.py`, `functional.py`, `region_enrichment.py`, `enrich_cli.py` | describe objects, connect them (relations), describe rooms; `scene_graph_enrich` runs them offline |
| `task_reasoning.py`, `compact_retrieval.py`, `task_cli.py` | `TaskReasoner`: instruction to router, selector, grounded candidate list, decision JSON |
| `navigator.py`, `navigation.py`, `pipeline.py`, `workbench.py`, `audit.py` | goal publishing, pipeline glue, recorded-run replay (`python -m rob7_scene_graph.workbench --runs <dir>` and/or `--run NAME GRAPH MEMORY`, dropdown picks the run), `scene_graph_check` |

Rules: `rules/*.txt` are the Qwen prompts (`describer`, `connector`, `region_describer`, `task_router`, `task_selector`).
Contracts: `docs/scene_graph_pipeline.md`, `docs/scene_graph_task_reasoning.md`. Tests: `tests/rob7_scene_graph`.
