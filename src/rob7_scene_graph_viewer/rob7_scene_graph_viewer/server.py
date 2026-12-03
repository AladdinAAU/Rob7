"""Read-only graph/media HTTP server; usable without ROS for recorded inspection."""

import argparse
import json
import math
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np


def encode_grid(data, width, height, resolution, origin):
    """Occupancy or cost grid (row 0 at origin) as [value, run length] pairs for the page; origin is (x, y, yaw)."""
    cells = np.asarray(data, np.int8)
    if not 0 < width * height <= 4_000_000 or cells.size != width * height:
        raise ValueError("Invalid or oversized grid")
    starts = np.concatenate(([0], np.flatnonzero(np.diff(cells)) + 1))
    lengths = np.diff(np.concatenate((starts, [cells.size])))
    return dict(width=width, height=height, resolution=resolution, origin=list(origin),
                rle=np.stack((cells[starts], lengths), 1).tolist())


def product_answer(result):
    """Small recorded-workbench answer; positions are inspection references only."""
    if result.get("status") == "running":
        return dict(status="running", reply="Thinking…", waypoint=None)
    if result.get("status") == "rejected":
        return dict(
            status="error",
            reply="I couldn't resolve that request. Which room or nearby object should I use?",
            waypoint=None,
        )
    reply = result.get("reply") or result.get("help_question") or result.get("rationale")
    if not reply:
        return dict(reply=None, waypoint=None)
    position = None
    if result.get("outcome") == "target_selected" and result.get("candidate_id") is not None:
        position = result.get("target_position")
    elif result.get("outcome") == "search_suggested":
        search = result.get("search_recommendation") or {}
        if (
            result.get("search_candidate_id") is not None
            and search.get("candidate_id") == result["search_candidate_id"]
            and search.get("action") == "inspect_for_goal"
        ):
            position = search.get("last_known_position")
    valid = (
        isinstance(position, (list, tuple))
        and len(position) == 3
        and all(type(v) in (int, float) and math.isfinite(v) for v in position)
    )
    return dict(
        reply=reply,
        waypoint=(
            dict(
                frame_id="map",
                position=list(position),
                purpose="inspect",
                navigation_validated=False,
                dry_run=True,
            )
            if valid else None
        ),
    )


class GraphView:
    """Shared, locked view of the latest graph, evidence and task answers served by the HTTP handler."""
    def __init__(
        self,
        memory_root="",
        graph_file="",
        request_room=None,
        request_enrich=None,
        request_task=None,
    ):
        self.memory_root = Path(memory_root).expanduser() if memory_root else None
        self.graph_file = Path(graph_file).expanduser() if graph_file else None
        self.request_room = request_room
        self.request_enrich = request_enrich
        self.request_task = request_task
        self.lock = threading.Lock()
        self.raw = b"{}"
        self.result = b"{}"
        self.live = b"{}"  # map, walk zone, path and robot pose; stays empty without a live robot

    def update(self, raw):
        if len(raw) > 16 * 1024 * 1024:
            raise ValueError("Graph exceeds 16 MiB viewer limit")
        value = json.loads(raw)
        if value.get("schema_version") != 3:
            raise ValueError("Expected graph schema v3")
        with self.lock:
            self.raw = raw.encode() if isinstance(raw, str) else raw

    def graph(self):
        if self.graph_file:
            if self.graph_file.stat().st_size > 16 * 1024 * 1024:
                raise ValueError("Graph exceeds 16 MiB viewer limit")
            self.update(self.graph_file.read_bytes())
        with self.lock:
            return self.raw


def handler(view):
    """Build the HTTP request handler class bound to one GraphView."""
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send(self, status, data, content_type="application/json"):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            """Serve the page, the graph JSON and evidence images."""
            path = urlsplit(self.path).path
            try:
                if path == "/":
                    self.send(
                        200,
                        Path(__file__).with_name("index.html").read_bytes(),
                        "text/html; charset=utf-8",
                    )
                elif path == "/api/graph":
                    self.send(200, view.graph())
                elif path == "/api/live":
                    with view.lock:
                        live = view.live
                    self.send(200, live)
                elif path == "/api/objects":
                    graph = json.loads(view.graph())
                    objects = [
                        dict(
                            id=o["id"],
                            label=o.get("detector_label"),
                            description=(o.get("visual_description") or {}).get(
                                "description"
                            ),
                            position=o.get("position"),
                            region_id=o.get("region_id"),
                            relations=o.get("functional_relations", []),
                        )
                        for o in graph.get("objects", {}).values()
                    ]
                    self.send(
                        200,
                        json.dumps(
                            dict(revision=graph.get("revision"), objects=objects)
                        ).encode(),
                    )
                elif path == "/api/result":
                    with view.lock:
                        result = view.result
                    self.send(200, result)
                elif path == "/api/answer" and view.request_task is not None:
                    with view.lock:
                        result = json.loads(view.result)
                    self.send(200, json.dumps(product_answer(result)).encode())
                elif path == "/api/capabilities":
                    self.send(
                        200,
                        json.dumps(
                            dict(
                                describe_room=view.request_room is not None,
                                enrich=view.request_enrich is not None,
                            )
                            | (
                                dict(
                                    task_query=True,
                                    task_model=getattr(view, "use_model", False),
                                    task_timeout_s=getattr(
                                        view, "task_timeout_s", None
                                    ),
                                    task_reasoning_budget_s=getattr(
                                        getattr(view, "tasks", None),
                                        "reasoning_budget_s", None,
                                    ),
                                    task_strategy=getattr(
                                        getattr(view, "tasks", None), "strategy", "regional"
                                    ),
                                    task_max_model_calls=getattr(
                                        getattr(view, "tasks", None), "max_model_calls", None
                                    ),
                                    task_max_candidates=getattr(
                                        getattr(view, "tasks", None), "max_candidates", None
                                    ),
                                    task_prompt_version=getattr(
                                        view, "task_prompt_version", None
                                    ),
                                ) | (
                                    dict(task_max_region_pages=getattr(
                                        getattr(view, "tasks", None), "max_region_pages", None
                                    ))
                                    if getattr(getattr(view, "tasks", None), "strategy", "regional") != "layered"
                                    else {}
                                )
                                if view.request_task is not None
                                else {}
                            )
                        ).encode(),
                    )
                elif (
                    re.fullmatch(r"/media/(frames|crops)/[0-9a-f]{64}\.jpg", path)
                    and view.memory_root
                ):
                    file = view.memory_root / path.removeprefix("/media/")
                    if file.stat().st_size > 8 * 1024 * 1024:
                        raise ValueError("Image exceeds 8 MiB")
                    self.send(200, file.read_bytes(), "image/jpeg")
                else:
                    self.send(404, b'{"error":"Not found"}')
            except (OSError, ValueError) as exc:
                self.send(400, json.dumps(dict(error=str(exc))).encode())

        def do_POST(self):
            """Accept a task instruction at /api/task and return the decision."""
            if self.path == "/api/task" and view.request_task is not None:
                try:
                    if (
                        self.headers.get("Content-Type", "").split(";")[0]
                        != "application/json"
                    ):
                        raise ValueError("Expected application/json")
                    size = int(self.headers.get("Content-Length", "0"))
                    if not 0 < size <= 4096:
                        raise ValueError("Request must be 1..4096 bytes")
                    instruction = json.loads(self.rfile.read(size))["instruction"]
                    if (
                        not isinstance(instruction, str)
                        or not 1 <= len(instruction.strip()) <= 500
                    ):
                        raise ValueError("instruction must contain 1..500 characters")
                    view.request_task(instruction)
                    self.send(202, b'{"status":"submitted","dry_run":true}')
                except (ValueError, KeyError, TypeError, RuntimeError) as exc:
                    self.send(400, json.dumps(dict(error=str(exc))).encode())
                return
            if self.path == "/api/enrich" and view.request_enrich is not None:
                try:
                    if (
                        self.headers.get("Content-Type", "").split(";")[0]
                        != "application/json"
                    ):
                        raise ValueError("Expected application/json")
                    size = int(self.headers.get("Content-Length", "0"))
                    if not 0 < size <= 1024:
                        raise ValueError("Request must be 1..1024 bytes")
                    value = str(json.loads(self.rfile.read(size))["object_id"])
                    if value not in ("all", "retry") and (
                        not value.isdigit() or int(value) < 1
                    ):
                        raise ValueError("Invalid object ID")
                    view.request_enrich(value)
                    self.send(202, b'{"status":"submitted"}')
                except (ValueError, KeyError, TypeError) as exc:
                    self.send(400, json.dumps(dict(error=str(exc))).encode())
                return
            if self.path != "/api/describe" or view.request_room is None:
                self.send(404, b'{"error":"Room requests require live ROS mode"}')
                return
            # Browsers must issue same-origin JSON requests; no CORS is enabled.
            if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                self.send(415, b'{"error":"Expected application/json"}')
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 1024:
                    raise ValueError("Request must be 1..1024 bytes")
                room = json.loads(self.rfile.read(size))["region_id"]
                if not isinstance(room, str) or not 0 < len(room) <= 100:
                    raise ValueError("Invalid region_id")
                view.request_room(room)
                self.send(202, b'{"status":"submitted"}')
            except (ValueError, KeyError, TypeError) as exc:
                self.send(400, json.dumps(dict(error=str(exc))).encode())

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph-file", required=True)
    parser.add_argument("--memory-root", default="")
    parser.add_argument("--port", type=int, default=8133)
    args = parser.parse_args()
    view = GraphView(args.memory_root, args.graph_file)
    view.graph()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler(view))
    print(f"Graph viewer: http://127.0.0.1:{server.server_port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
