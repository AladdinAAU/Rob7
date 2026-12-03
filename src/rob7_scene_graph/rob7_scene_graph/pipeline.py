"""Nonblocking object, relationship and region enrichment with separate roles."""

import json
import time
import uuid
from pathlib import Path

from .agents import Agent, model_view
from .engine import atomic
from .enrichment import apply_result, description_job
from .functional import (
    candidate_jobs,
    apply_result as apply_functional_result,
)
from .region_enrichment import apply_region_result, region_job


class Pipeline:
    """Schedules enrichment jobs (object descriptions, relations, room descriptions) on the agents, one pending job per role."""
    def __init__(
        self,
        graph,
        directory,
        memory_root,
        publish,
        report,
        *,
        automatic=False,
        period_s=3.0,
        neighbors=2,
        max_distance_m=3.0,
        image_size=448,
        history_turns=3,
        geometry_tolerance_m=0.15,
        region_period_s=30.0,
        **model_options
    ):
        self.graph = graph
        self.directory = Path(directory).expanduser() / "agents"
        self.agents = {
            role: Agent(role, self.directory, history_turns=history_turns)
            for role in ("describer", "connector", "region_describer")
        }
        self.memory_root = str(Path(memory_root).expanduser()) if memory_root else ""
        self.publish, self.report = publish, report
        self.automatic = automatic
        self.period_s, self.neighbors, self.max_distance_m = (
            period_s,
            neighbors,
            max_distance_m,
        )
        self.image_size = image_size
        self.geometry_tolerance_m = geometry_tolerance_m
        self.model_options = model_options
        self.pending = {}
        self.requested = set()
        self.object_reruns = {}
        self.region_reruns = {}
        self.connect_requested = False
        self.regions_requested = set()
        self.region_period_s = region_period_s
        self.next_region_job = 0.0
        self.region_next_allowed = {}
        self.region_last_served = {}
        self.next_job = 0.0
        self.failures = self.directory / "failures.json"
        self.failed = (
            json.loads(self.failures.read_bytes()) if self.failures.exists() else {}
        )

    def request(self, value, *, rerun=False):
        """Queue object enrichment ('all', 'retry' or 'rerun'); a rerun is refused while jobs are pending."""
        if value == "rerun":
            value, rerun = "all", True
        if rerun and self.pending:
            raise ValueError("Enrichment busy; wait before starting a rerun")
        if value == "retry":
            self.failed = {}
            atomic(self.failures, {})
            value = "all"
        if value == "all":
            self.request_regions("all", rerun=rerun)
            self.requested.update(
                o["id"]
                for o in self.graph.state["objects"].values()
                if o.get("crop_blobs")
            )
        else:
            object_id = int(value)
            obj = self.graph.state["objects"].get(str(object_id))
            if not obj or not obj.get("crop_blobs"):
                raise ValueError("object has no retained identifying crop")
            self.requested.add(object_id)
        if rerun:
            run_id = uuid.uuid4().hex
            self.object_reruns.update({i: run_id for i in self.requested})
        self.connect_requested = True

    def request_regions(self, value, *, rerun=False):
        """Queue room descriptions for 'all' regions or one region id."""
        if rerun and "region_describer" in self.pending:
            raise ValueError("Region describer busy; wait before starting a rerun")
        if value == "all":
            self.regions_requested.update(
                r["id"]
                for r in self.graph.state["regions"].values()
                if r.get("status") != "retired"
            )
        else:
            if (
                value not in self.graph.state["regions"]
                or self.graph.state["regions"][value].get("status") == "retired"
            ):
                raise ValueError("Unknown/retired region ID")
            if "region_describer" in self.pending:
                raise ValueError("Region describer busy; request was not queued")
            self.regions_requested.add(value)
        if rerun:
            run_id = uuid.uuid4().hex
            self.region_reruns.update({i: run_id for i in self.regions_requested})
            self.region_next_allowed.update({i: 0.0 for i in self.regions_requested})
        self.next_region_job = 0.0

    def tick(self, enabled):
        """Collect finished jobs, apply their results to the graph, then start new jobs when enabled."""
        for role in list(self.pending):
            future, job, started = self.pending[role]
            if not future.done():
                continue
            del self.pending[role]
            packet, _, spec = job
            if role == "region_describer":
                self.regions_requested.discard(packet["region_id"])
                self.region_reruns.pop(packet["region_id"], None)
            elif role == "describer":
                self.requested.discard(packet["object_id"])
                self.object_reruns.pop(packet["object_id"], None)
            result = dict(
                agent=role,
                request_id=packet["request_id"],
                elapsed_s=round(time.monotonic() - started, 3),
            )
            if role == "region_describer":
                result["region_id"] = packet["region_id"]
            try:
                if not enabled:
                    raise ValueError(
                        "semantic result rejected because the graph clock/model is disabled"
                    )
                value, usage = future.result()
                result.update(proposed_value=value, usage=usage)
                apply = (
                    apply_region_result
                    if role == "region_describer"
                    else (
                        apply_functional_result if role == "connector" else apply_result
                    )
                )
                changed = apply(self.graph, packet, value, spec, usage)
                # Publish committed graph data even if conversation persistence fails.
                if changed:
                    self.publish()
                accepted_value = value
                if role == "region_describer":
                    stored = self.graph.state["regions"][packet["region_id"]]["semantic_hypothesis"]
                    accepted_value = {key: stored[key] for key in ("category", "description", "confidence")}
                    result["applied_value"] = accepted_value
                self.agents[role].accepted(packet, accepted_value)
                result.update(
                    status="hypothesis_applied" if changed else "cached", usage=usage
                )
            except Exception as exc:
                superseded = (
                    role == "region_describer"
                    and "changed during inference" in str(exc)
                )
                if superseded:
                    self.regions_requested.add(packet["region_id"])
                    self.region_next_allowed[packet["region_id"]] = (
                        time.monotonic() + max(self.period_s, 1.0)
                    )
                result.update(
                    status="superseded" if superseded else "rejected",
                    error=str(exc)[:400],
                    evidence_packet=packet,
                )
                if not superseded and len(self.failed) < 2000:
                    self.failed[packet["request_id"]] = result
                    atomic(self.failures, self.failed)
            if role == "region_describer":
                atomic(
                    self.directory
                    / role
                    / "requests"
                    / (packet["request_id"].replace(":", "-") + ".json"),
                    dict(
                        result,
                        evidence_packet=packet,
                        model_input=model_view(packet),
                        system_rules=self.agents[role].rules,
                        response_schema=spec,
                        model_settings={key: self.model_options.get(key) for key in ("model", "timeout_s")}
                        | {"max_tokens": min(128, self.model_options.get("max_tokens", 128))},
                    ),
                )
            self.report(result)
        if (
            not enabled
            or len(self.failed) >= 2000
            or not self.memory_root
            or time.monotonic() < self.next_job
        ):
            return
        self.next_job = time.monotonic() + self.period_s
        if "describer" not in self.pending:
            ids = (
                sorted(self.requested)
                + sorted(
                    o["id"]
                    for o in self.graph.state["objects"].values()
                    if o["id"] not in self.requested
                )
                if self.automatic
                else sorted(self.requested)
            )
            for object_id in ids:
                job = description_job(
                    self.graph.state,
                    object_id,
                    self.agents["describer"].rules_hash,
                    rerun_id=self.object_reruns.get(object_id),
                )
                if job is None:
                    self.requested.discard(object_id)
                    self.object_reruns.pop(object_id, None)
                    continue
                if job[0]["request_id"] not in self.failed:
                    self.start("describer", job)
                    break
        if "connector" not in self.pending and (
            self.automatic or self.connect_requested
        ):
            for job in candidate_jobs(
                self.graph.state, self.agents["connector"].rules_hash
            ):
                if job and job[0]["request_id"] not in self.failed:
                    self.start("connector", job)
                    break
            else:
                if not self.requested and "describer" not in self.pending:
                    self.connect_requested = False
        if (
            "region_describer" not in self.pending
            and not self.object_reruns
            and time.monotonic() >= self.next_region_job
        ):
            ids = (
                sorted(
                    self.regions_requested,
                    key=lambda rid: (self.region_last_served.get(rid, 0.0), rid),
                )
                + sorted(
                    (
                        i
                        for i in self.graph.state["regions"]
                        if i not in self.regions_requested
                    ),
                    key=lambda rid: (self.region_last_served.get(rid, 0.0), rid),
                )
                if self.automatic
                else sorted(
                    self.regions_requested,
                    key=lambda rid: (self.region_last_served.get(rid, 0.0), rid),
                )
            )
            for region_id in ids:
                if time.monotonic() < self.region_next_allowed.get(region_id, 0.0):
                    continue
                job = region_job(
                    self.graph.state,
                    region_id,
                    self.agents["region_describer"].rules_hash,
                    rerun_id=self.region_reruns.get(region_id),
                )
                if job is None:
                    if self.requested or "describer" in self.pending:
                        continue
                    self.regions_requested.discard(region_id)
                    self.region_reruns.pop(region_id, None)
                    continue
                if job[0]["request_id"] not in self.failed:
                    self.start("region_describer", job)
                    served = time.monotonic()
                    self.region_last_served[region_id] = served
                    self.region_next_allowed[region_id] = served + self.region_period_s
                    break
                self.regions_requested.discard(region_id)
                self.region_reruns.pop(region_id, None)

    def start(self, role, job):
        """Submit one job to its agent and record it as pending."""
        packet, refs, spec = job
        future = self.agents[role].submit(
            packet,
            refs,
            self.memory_root,
            spec,
            model_packet=model_view(packet),
            image_size=self.image_size,
            include_history=False,
            **dict(
                self.model_options,
                **(
                    {"max_tokens": 768}
                    if role == "connector"
                    else (
                        {
                            "max_tokens": min(
                                128, self.model_options.get("max_tokens", 128)
                            )
                        }
                        if role == "region_describer"
                        else {}
                    )
                )
            )
        )
        self.pending[role] = (future, job, time.monotonic())

    def close(self):
        for agent in self.agents.values():
            agent.close()
