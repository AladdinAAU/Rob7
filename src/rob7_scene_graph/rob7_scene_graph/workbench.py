"""Explicit recorded Qwen probes; original graph/media remain read-only."""

import argparse
import copy
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer
from pathlib import Path

from rob7_scene_graph_viewer.server import GraphView, handler

from .engine import SceneGraph, atomic, sha
from .task_reasoning import TaskReasoner
from .pipeline import Pipeline


class Workbench(GraphView):
    """Runs the graph agents against a recorded graph; results are dry runs, never motion."""
    def __init__(
        self,
        source,
        directory,
        memory_root,
        *,
        use_model=True,
        task_timeout_s=300.0,
        reasoning_budget_s=15.0,
        **options,
    ):
        if not 1 <= task_timeout_s <= 1800:
            raise ValueError("task timeout must be 1..1800 seconds")
        options.setdefault("timeout_s", 60.0)
        source, directory = Path(source).resolve(), Path(directory).resolve()
        if directory.is_relative_to(source.parent) or source.is_relative_to(directory):
            raise ValueError("use a separate workbench output directory")
        marker = directory / "source.json"
        manifest = dict(source=str(source), sha256=sha(source.read_bytes()))
        if marker.exists():
            if json.loads(marker.read_bytes()) != manifest:
                raise ValueError("workbench belongs to another source graph")
        else:
            directory.mkdir(parents=True, exist_ok=False)
            atomic(directory / "graph.json", json.loads(source.read_bytes()))
            atomic(marker, manifest)
        self.graph_store = SceneGraph(
            directory / "graph.json",
            json.loads((directory / "graph.json").read_bytes())["mode"],
        )
        self.directory = directory
        self.use_model = use_model
        self.options = options
        self.task_timeout_s = task_timeout_s
        self.tasks = TaskReasoner(
            directory,
            memory_root,
            progress=self.task_progress,
            reasoning_budget_s=reasoning_budget_s,
            **dict(options, timeout_s=task_timeout_s),
        )
        self.task_prompt_version = self.tasks.prompt_version
        self.worker = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="recorded-workbench"
        )
        self.gate = threading.Lock()
        self.busy = False
        super().__init__(
            memory_root,
            directory / "graph.json",
            self.request_region,
            request_enrich=self.request_enrich,
            request_task=self.request_instruction,
        )
        self.region_reports = []
        self.enrichment = Pipeline(
            self.graph_store,
            directory,
            memory_root,
            lambda: None,
            self.region_reports.append,
            automatic=False,
            period_s=0.1,
            region_period_s=0,
            **options,
        )

    def report(self, result):
        with self.lock:
            self.result = json.dumps(result).encode()
        if result.get("outcome") or result.get("status") in ("rejected", "completed"):
            atomic(self.directory / "last_result.json", result)

    def task_progress(self, **progress):
        self.report(dict(status="running", operation="task", dry_run=True, **progress))

    def start(self, operation, value):
        """Run a 'task' or room-description request on a worker thread; rejected while busy."""
        with self.gate:
            if self.busy:
                raise ValueError("Workbench busy; wait for this request to finish")
            self.busy = True
        self.report(
            dict(status="running", operation=operation, request=value, dry_run=True)
        )

        def run():
            started = time.monotonic()
            try:
                result = dict(
                    task=self.reason, regions=self.describe_regions, objects=self.describe_objects
                )[operation](value)
                result["elapsed_s"] = round(time.monotonic() - started, 3)
                self.report(result)
            except Exception as exc:
                self.report(
                    dict(
                        status="rejected",
                        operation=operation,
                        error=str(exc)[:400],
                        dry_run=True,
                    )
                )
            finally:
                with self.gate:
                    self.busy = False

        self.worker.submit(run)

    def request_instruction(self, instruction):
        self.start("task", instruction)

    def request_region(self, region):
        if not self.use_model:
            raise ValueError(
                "Room interpretation requires explicit model-enabled workbench"
            )
        if region != "all" and region not in self.graph_store.state["regions"]:
            raise ValueError("Unknown region ID")
        self.start("regions", region)

    def request_enrich(self, value):
        if not self.use_model:
            raise ValueError("Object description requires explicit model-enabled workbench")
        self.start("objects", value)

    def describe_objects(self, value):
        """Qwen visual descriptions ('all' or one object ID); task reasoning only trusts described objects."""
        def described():  # the store replaces its state on every commit, so look it up each time
            return {k for k, o in self.graph_store.state["objects"].items() if o.get("visual_description")}

        before = described()
        # object by object: request("all") would also re-describe regions, which older recordings cannot do
        for key, obj in self.graph_store.state["objects"].items():
            if obj.get("crop_blobs") and value in ("all", key):
                self.enrichment.request(key)
        self.enrichment.connect_requested = False  # the connector needs regions this graph may lack
        idle = 0
        while self.enrichment.requested or "describer" in self.enrichment.pending:
            self.enrichment.tick(True)
            # a request whose job already failed is never restarted; stop instead of spinning
            idle = 0 if self.enrichment.pending else idle + 1
            if idle > 50:
                self.enrichment.requested.clear()
            self.report(dict(status="running", operation="objects", described=len(described()), dry_run=True))
            time.sleep(0.05)
        after = described()
        return dict(
            status="completed",
            operation="objects",
            newly_described=len(after - before),
            described_total=len(after),
            failed=len(self.enrichment.failed),
            dry_run=True,
            note="Shared pipeline enrichment on a derived graph; original geometry/media untouched.",
        )

    def reason(self, instruction):
        state = copy.deepcopy(self.graph_store.state)
        intent, intent_id = (
            self.tasks.interpret_instruction(state, instruction)
            if self.use_model
            else (None, None)
        )
        self.tasks.submit(
            state, instruction, use_model=self.use_model, intent_override=intent
        )
        self.tasks.pending["interpretation_request_id"] = intent_id
        result = self.tasks.finish(self.graph_store.state)
        result["interpretation"] = intent
        result["mode"] = "recorded_qwen_dry_run" if self.use_model else "offline_rules"
        return result

    def describe_regions(self, region):
        # Same jobs, cache, validation, rules and role as normal ROS enrichment.
        first = len(self.region_reports)
        ids = list(self.graph_store.state["regions"]) if region == "all" else [region]
        self.enrichment.request_regions(region, rerun=True)
        while (
            self.enrichment.regions_requested
            or "region_describer" in self.enrichment.pending
        ):
            self.enrichment.tick(True)
            self.report(
                dict(
                    status="running",
                    operation="regions",
                    completed=self.region_reports[first:],
                    dry_run=True,
                )
            )
            time.sleep(0.05)
        results = self.region_reports[first:]
        reported = {r["region_id"] for r in results}
        for rid in ids:
            if rid not in reported:
                sem = self.graph_store.state["regions"][rid].get(
                    "semantic_hypothesis", {}
                )
                results.append(
                    dict(
                        region_id=rid,
                        status=(
                            "cached"
                            if sem.get("status") == "hypothesis"
                            else "need_observation"
                        ),
                    )
                )
        return dict(
            status="completed",
            operation="regions",
            mode="fresh_model_rerun",
            fresh_requests=len(self.region_reports) - first,
            results=results,
            dry_run=True,
            note="Shared pipeline enrichment on a derived graph; original geometry/media untouched.",
        )

    def close(self):
        self.worker.shutdown(wait=True)
        self.tasks.close()
        self.enrichment.close()


class Sources:
    """Several recorded runs behind one view; the page's dropdown picks which Workbench answers."""

    def __init__(self, runs, output, make):
        self.runs, self.output, self.make = runs, Path(output), make
        self.open, self.current = {}, None
        self.select(list(runs)[-1])  # the last source is the one shown first

    def select(self, name):
        """Switch to a run; its Workbench is built on first use and kept, so switching back is instant."""
        if name not in self.runs:
            raise ValueError("unknown source")
        if name not in self.open:
            graph, memory = self.runs[name]
            self.open[name] = self.make(graph, self.output / name, memory)
        self.current = name

    def __getattr__(self, attr):
        # The HTTP handler only sees the selected workbench.
        return getattr(self.open[self.current], attr)

    def close(self):
        for view in self.open.values():
            view.close()


def switching_handler(sources):
    """The viewer handler plus GET /api/sources and POST /api/source for the dropdown."""
    base = handler(sources)

    class Handler(base):
        def do_GET(self):
            if self.path == "/api/sources":
                body = dict(names=list(sources.runs), current=sources.current)
                return self.send(200, json.dumps(body).encode())
            super().do_GET()

        def do_POST(self):
            if self.path != "/api/source":
                return super().do_POST()
            try:
                if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                    raise ValueError("Expected application/json")
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 256:
                    raise ValueError("Request must be 1..256 bytes")
                sources.select(json.loads(self.rfile.read(size))["name"])
                self.send(200, b'{"status":"ok"}')
            except (ValueError, KeyError, TypeError, OSError) as exc:
                self.send(400, json.dumps(dict(error=str(exc))).encode())

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs", type=Path, help="folder of runs, each with scene_graph/graph.json and memory/; adds a dropdown"
    )
    parser.add_argument(
        "--run",
        nargs=3,
        action="append",
        default=[],
        metavar=("NAME", "GRAPH", "MEMORY"),
        help="one more dropdown entry (repeatable); listed after --runs, the last is shown first",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--port", type=int, default=8133)
    parser.add_argument("--use-model", action="store_true")
    parser.add_argument("--base-url", default="http://127.0.0.1:8010/v1")
    parser.add_argument(
        "--timeout", type=float, default=60, help="Enrichment HTTP timeout in seconds"
    )
    parser.add_argument(
        "--task-timeout",
        type=float,
        default=300,
        help="Task reasoning HTTP timeout per model call in seconds (1..1800)",
    )
    parser.add_argument(
        "--reasoning-budget",
        type=float,
        default=15,
        help="Whole-instruction reasoning budget in seconds (1..300)",
    )
    args = parser.parse_args()
    runs = {}
    if args.runs:
        runs = {
            d.name: (d / "scene_graph" / "graph.json", d / "memory")
            for d in sorted(args.runs.iterdir())
            if (d / "scene_graph" / "graph.json").is_file()
        }
    runs.update({name: (graph, memory) for name, graph, memory in args.run})
    if not runs:
        parser.error("give --runs or --run")

    def make(graph, output, memory):
        return Workbench(
            graph,
            output,
            memory,
            use_model=args.use_model,
            task_timeout_s=args.task_timeout,
            reasoning_budget_s=args.reasoning_budget,
            base_url=args.base_url,
            endpoint_file="",
            model="qwen3-vl",
            timeout_s=args.timeout,
            max_tokens=384,
            image_size=448,
        )

    view = Sources(runs, args.output, make)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), switching_handler(view))
    print(
        f"Recorded dry-run workbench: http://127.0.0.1:{server.server_port}", flush=True
    )
    try:
        server.serve_forever()
    finally:
        server.server_close()
        view.close()


if __name__ == "__main__":
    main()
