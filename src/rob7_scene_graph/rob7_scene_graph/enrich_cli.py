"""Run the two graph agents against a derived copy of recorded graph data."""

import argparse
import json
import time
import uuid
from pathlib import Path

from .agents import Agent, model_view
from .engine import SceneGraph, atomic, sha
from .enrichment import apply_result, description_job
from .functional import candidate_jobs, apply_result as apply_functional_result
from .region_enrichment import apply_region_result, region_job


def main():
    """Run object descriptions, relations and room descriptions on a derived copy of a recorded graph."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--memory-root", required=True, type=Path)
    parser.add_argument(
        "--objects",
        help="Comma-separated candidate IDs; otherwise process the first eligible IDs",
    )
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--connect-limit", type=int, default=8)
    parser.add_argument("--region-limit", type=int, default=8)
    parser.add_argument(
        "--rerun",
        action="store_true",
        help="Re-run selected objects/regions through Qwen, bypassing cached results",
    )
    parser.add_argument("--base-url", default="")
    parser.add_argument("--endpoint-file", default="")
    parser.add_argument("--model", default="qwen3-vl")
    parser.add_argument("--timeout", type=float, default=20.0)
    parser.add_argument("--history-turns", type=int, default=3)
    parser.add_argument("--geometry-tolerance", type=float, default=0.15)
    args = parser.parse_args()
    rerun_id = uuid.uuid4().hex if args.rerun else None
    if (
        not 1 <= args.limit <= 5000
        or not 0 <= args.connect_limit <= 1000
        or not 0 <= args.region_limit <= 256
        or not 1 <= args.timeout <= 60
        or not 1 <= args.history_turns <= 10
        or not 0.01 <= args.geometry_tolerance <= 0.5
    ):
        parser.error("invalid inference limits")
    source = args.graph.resolve()
    output = args.output.resolve()
    if source == output / "graph.json":
        parser.error("output must be a separate derived graph directory")
    raw = source.read_bytes()
    state = json.loads(raw)
    manifest = dict(source_sha256=sha(raw), binding=state["binding"])
    marker = output / "source.json"
    if marker.exists():
        if json.loads(marker.read_bytes()) != manifest:
            raise ValueError("output belongs to another input snapshot")
    else:
        output.mkdir(parents=True, exist_ok=False)
        atomic(output / "graph.json", state)
        atomic(marker, manifest)
    if not (output / "graph.json").is_file():
        raise ValueError("derived graph is missing; choose a fresh output directory")
    graph = SceneGraph(output / "graph.json", state["mode"])
    agents = {
        role: Agent(role, output / "agents", history_turns=args.history_turns)
        for role in ("describer", "connector", "region_describer")
    }
    results_file = output / "agent-results.json"
    results = json.loads(results_file.read_bytes()) if results_file.exists() else []

    def execute(role, job):
        if job is None:
            return
        packet, refs, spec = job
        start = time.monotonic()
        result = dict(
            agent=role, request_id=packet["request_id"], evidence_packet=packet
        )
        try:
            value, usage = (
                agents[role]
                .submit(
                    packet,
                    refs,
                    args.memory_root,
                    spec,
                    model_packet=model_view(packet),
                    include_history=False,
                    base_url=args.base_url,
                    endpoint_file=args.endpoint_file,
                    model=args.model,
                    timeout_s=args.timeout,
                    max_tokens=768 if role == "connector" else 192,
                )
                .result()
            )
            result.update(proposed_value=value, usage=usage)
            apply = (
                apply_region_result
                if role == "region_describer"
                else (apply_functional_result if role == "connector" else apply_result)
            )
            apply(graph, packet, value, spec, usage)
            agents[role].accepted(packet, value)
            result.update(status="hypothesis_applied", value=value, usage=usage)
        except Exception as exc:
            result.update(
                status="rejected", error=str(exc)[:400], evidence_packet=packet
            )
        result["elapsed_s"] = round(time.monotonic() - start, 3)
        results.append(result)
        atomic(output / "agent-results.json", results)
        print(json.dumps(result), flush=True)

    try:
        ids = (
            [int(value) for value in args.objects.split(",")]
            if args.objects
            else sorted(
                o["id"] for o in graph.state["objects"].values() if o.get("crop_blobs")
            )
        )
        for identity in ids[: args.limit]:
            execute(
                "describer",
                description_job(
                    graph.state,
                    identity,
                    agents["describer"].rules_hash,
                    rerun_id=rerun_id,
                ),
            )
        count = 0
        for job in candidate_jobs(graph.state, agents["connector"].rules_hash):
            if count >= args.connect_limit:
                break
            if job:
                execute("connector", job)
                count += 1
        count = 0
        for region_id in sorted(graph.state["regions"]):
            if count >= args.region_limit:
                break
            job = region_job(
                graph.state,
                region_id,
                agents["region_describer"].rules_hash,
                rerun_id=rerun_id,
            )
            if job:
                execute("region_describer", job)
                count += 1
    finally:
        for agent in agents.values():
            agent.close()


if __name__ == "__main__":
    main()
