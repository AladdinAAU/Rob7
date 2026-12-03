"""Read-only grounded task queries, separate durable state, no motion transport."""

import copy
import re
import time
import uuid
from concurrent.futures import TimeoutError as FutureTimeoutError
from pathlib import Path

from jsonschema import Draft7Validator

from .agents import Agent
from .engine import atomic, canonical, sha
from .enrichment import schema_object, text
from .compact_retrieval import retrieve, room_index

OUTCOMES = [
    "target_selected",
    "search_suggested",
    "need_observation",
    "need_clarification",
    "not_found",
]
SPEC = schema_object(
    dict(
        outcome=dict(type="string", enum=OUTCOMES),
        candidate_id=dict(type=["integer", "null"], minimum=1),
        rationale=text(400),
    )
)
SPEC["properties"]["search_candidate_id"] = dict(type=["integer", "null"], minimum=1)
BINDING = {
    "robot_id",
    "map_id",
    "map_epoch",
    "localization_revision",
    "clock_domain",
    "clock_epoch",
}
INTENT_SPEC = schema_object(
    dict(
        target_type=dict(type="string", enum=["object", "region", "unclear"]),
        target=text(80),
        predicate=dict(
            type=["string", "null"], enum=["beside", "on", "inside", "part_of", None]
        ),
        reference=dict(type=["string", "null"], maxLength=80),
        room=dict(type=["string", "null"], maxLength=80),
    )
)

# Optional retrieval hints are never assertions that an object exists in a room.
INTENT_SPEC["properties"].update(
    target_terms=dict(type="array", items=text(40), maxItems=4),
    likely_rooms=dict(type="array", items=text(80), maxItems=4),
    search_targets=dict(type="array", items=text(80), maxItems=6),
)


def matches_target(obj, intent, include_detector=True):
    if not matches(obj, intent["target"], include_detector=include_detector):
        return False
    visual = obj.get("visual_description") or {}
    content = " ".join(
        [
            visual.get("category", ""),
            visual.get("description", ""),
            *visual.get("attributes", []),
        ]
    ).lower()
    for term in intent.get("target_terms", []):
        term = term.lower()
        if term not in content:
            return False
        if re.search(
            r"(?:no |without |does not contain )" + re.escape(term) + r"\b", content
        ):
            return False
        if (
            term in ("water", "milk", "juice", "liquid")
            and re.search(r"\bempty\b", content)
            and not re.search(r"\b(?:not|partially) empty\b", content)
        ):
            return False
    return True


def phrase(value):
    return re.sub(r"^(?:the|a|an)\s+", "", value.strip().lower())


def interpret(instruction):
    """Deliberately small offline grammar; unsupported language asks clarification."""
    if not isinstance(instruction, str) or not 1 <= len(instruction.strip()) <= 500:
        raise ValueError("instruction must contain 1..500 characters")
    value = instruction.strip().lower().rstrip(".!?")
    match = re.fullmatch(r"(?:find|locate|go to|navigate to)\s+(.+)", value)
    if not match:
        return None
    room_parts = re.split(r"\s+in\s+(?:the\s+)?", match[1], maxsplit=1)
    room = phrase(room_parts[1]) if len(room_parts) == 2 else None
    parts = re.split(r"\s+(beside|on|inside|part of)\s+", room_parts[0])
    if len(parts) not in (1, 3):
        return None
    if re.search(
        r"\b(and|or|then|nearest|closest|left|right|behind|between|in front|in the)\b",
        room_parts[0],
    ):
        return None
    names = [phrase(parts[0])] + ([phrase(parts[2])] if len(parts) == 3 else [])
    if any(not re.fullmatch(r"[a-z][a-z0-9 -]{0,79}", name) for name in names):
        return None
    return dict(
        target=names[0],
        predicate=parts[1].replace(" ", "_") if len(parts) == 3 else None,
        reference=names[1] if len(names) == 2 else None,
        room=room,
        target_type="object",
    )


def room_match(region, name):
    sem = region.get("semantic_hypothesis") or {}
    return phrase(name) in {phrase(region["id"]), phrase(sem.get("category", ""))}


def room_current(region):
    sem = region.get("semantic_hypothesis") or {}
    return (
        region.get("status") != "retired"
        and sem.get("status") == "hypothesis"
        and sem.get("region_geometry_sha256") == region.get("geometry_sha256")
        and sem.get("confidence") in ("medium", "high")
    )


def matches(obj, name, *, include_detector=True):
    description = obj.get("visual_description", {})
    # Exact category/attribute phrase matching, no guessed synonyms or detector truth.
    labels = [description.get("category", "")]
    if include_detector:
        labels.append(obj.get("detector_label", ""))
    labels += [
        " ".join([a, description.get("category", "")])
        for a in description.get("attributes", [])
    ]

    def normalized(value):
        value = phrase(value)
        # A lexical alias, not an inferred object identity or containment claim.
        return re.sub(r"\bfridge\b", "refrigerator", value)

    return normalized(name) in {normalized(label) for label in labels}


def object_issues(state, obj):
    d = obj.get("visual_description", {})
    # A retained crop can survive a geometry update. Require its acquisition view
    # to reference this object's current revision rather than silently relocating it.
    frames = {
        c.get("frame_blob")
        for c in obj.get("crop_observations", [])
        if c.get("blob") == d.get("evidence_blob")
    }
    grounded = any(
        v.get("frame_blob") in frames
        and v.get("observed_object_revisions", {}).get(str(obj["id"]))
        == obj["geometry_revision"]
        and str(obj["id"]) in v.get("object_boxes", {})
        for v in state.get("viewpoints", {}).values()
    )
    checks = [
        (
            obj.get("historical")
            or obj.get("upstream_status") in ("historical", "retired"),
            "historical candidate",
        ),
        (obj.get("upstream_ambiguous"), "ambiguous identity"),
        (obj.get("moving") or obj.get("dynamic"), "moving or dynamic candidate"),
        (obj.get("position") is None, "missing measured position"),
        (d.get("status") != "hypothesis", "missing or historical visual description"),
        (d.get("confidence") not in ("medium", "high"), "weak visual description"),
        (
            d.get("evidence_blob") not in obj.get("crop_blobs", []),
            "missing retained crop",
        ),
        (not d.get("request_id"), "missing description reference"),
        (not grounded, "image does not ground the current geometry revision"),
    ]
    return [reason for failed, reason in checks if failed]


def fresh_object_observation(state, obj, since_ns):
    """A new acquisition can reuse identical image bytes; dedup is not loss of recency."""
    description = obj.get("visual_description") or {}
    for crop in obj.get("crop_observations", []):
        if (
            crop.get("blob") == description.get("evidence_blob")
            and crop.get("geometry_revision") == obj["geometry_revision"]
            and type(crop.get("stamp_ns")) is int
            and crop["stamp_ns"] >= since_ns
            and crop.get("observation_id")
            and crop.get("frame_blob")
        ):
            return True
    blobs = {
        c.get("frame_blob")
        for c in obj.get("crop_observations", [])
        if c.get("blob") == description.get("evidence_blob")
    }
    return any(
        v.get("stamp_ns", 0) >= since_ns
        and v.get("frame_blob") in blobs
        and obj["id"] in v.get("observed_candidate_ids", [])
        and v.get("observed_object_revisions", {}).get(str(obj["id"]))
        == obj["geometry_revision"]
        for v in state.get("viewpoints", {}).values()
    )


def current_object(state, obj):
    return not object_issues(state, obj)


def current_relation(state, edge):
    revisions = edge.get("object_revisions", {})
    ids = [edge.get(k, "").removeprefix("object:") for k in ("subject", "target")]
    if len(set(ids)) != 2 or any(
        not edge.get(k, "").startswith("object:") for k in ("subject", "target")
    ):
        return False
    if (
        edge.get("status") != "hypothesis"
        or edge.get("confidence") not in ("medium", "high")
        or not edge.get("evidence_ids")
        or not edge.get("evidence_blobs")
    ):
        return False
    if any(
        i not in state["objects"]
        or (
            edge.get("relation_kind") != "functional"
            and revisions.get(i) != state["objects"][i]["geometry_revision"]
        )
        or not current_object(state, state["objects"][i])
        for i in ids
    ):
        return False
    if edge.get("geometry_revision") not in (
        None,
        (state.get("geometry") or {}).get("revision"),
    ):
        return False
    expected = [state["objects"][i]["visual_description"]["request_id"] for i in ids]
    if edge.get("description_request_ids") != expected:
        return False
    if edge.get("relation_kind") == "functional":
        return all(
            ref == "description:" + req
            for ref, req in zip(edge["evidence_ids"], expected)
        ) and len(edge["evidence_ids"]) == len(expected)
    for ref in edge["evidence_ids"]:
        view = state.get("viewpoints", {}).get(ref.removeprefix("viewpoint:"))
        if (
            not ref.startswith("viewpoint:")
            or not view
            or view.get("frame_blob") not in edge["evidence_blobs"]
            or any(
                view.get("observed_object_revisions", {}).get(i) != revisions[i]
                or i not in view.get("object_boxes", {})
                for i in ids
            )
        ):
            return False
    return True


def remembered_object(obj):
    """Useful search memory does not imply present, verified identity or contents."""
    visual = obj.get("visual_description") or {}
    return (
        obj.get("position") is not None
        and not obj.get("moving")
        and not obj.get("dynamic")
        and visual.get("status") == "hypothesis"
        and visual.get("confidence") in ("medium", "high")
        and visual.get("extent") in ("whole", "partial")
        and visual.get("evidence_blob") in obj.get("crop_blobs", [])
    )


def object_dependency(obj):
    """Only state that changes the meaning/grounding of a task candidate."""
    return sha(
        canonical(
            {
                key: obj.get(key)
                for key in (
                    "id",
                    "region_id",
                    "historical",
                    "upstream_status",
                    "upstream_ambiguous",
                    "moving",
                    "dynamic",
                    "detector_label",
                    "visual_description",
                )
            }
        )
    )


def region_dependency(region):
    # A repeated publication refreshes stamp/revision/representative-image metadata
    # without changing the mask or its interpreted function.
    sem = region.get("semantic_hypothesis") or {}
    return sha(
        canonical(
            dict(
                id=region["id"],
                geometry_sha256=region.get("geometry_sha256"),
                status=region.get("status"),
                semantics={
                    key: sem.get(key)
                    for key in (
                        "category",
                        "description",
                        "confidence",
                        "status",
                        "region_geometry_sha256",
                    )
                },
            )
        )
    )


def query(
    state,
    instruction,
    *,
    max_candidates=12,
    max_images=4,
    intent_override=None,
    regional_plan=None,
):
    if state.get("schema_version") != 3 or set(state.get("binding") or {}) != BINDING:
        raise ValueError("task query requires schema v3 and exact six-field binding")
    if any(not isinstance(v, str) or not v for v in state["binding"].values()):
        raise ValueError("invalid graph binding")
    if not 1 <= max_candidates <= 32 or not 0 <= max_images <= 8:
        raise ValueError("query limits: candidates 1..32, images 0..8")
    for key, obj in state["objects"].items():
        if (
            type(obj.get("id")) is not int
            or obj["id"] < 1
            or str(obj["id"]) != key
            or type(obj.get("geometry_revision")) is not int
            or obj["geometry_revision"] < 1
        ):
            raise ValueError(
                "candidate IDs/revisions must match the schema-v3 object index"
            )
    intent = intent_override if intent_override is not None else interpret(instruction)
    if intent_override is not None:
        Draft7Validator(INTENT_SPEC).validate(intent_override)
        if intent_override["target_type"] == "unclear":
            intent = None
        elif bool(intent_override["predicate"]) != bool(intent_override["reference"]):
            raise ValueError("relationship requires both predicate and reference")
    regions = state.get("regions", {})
    # Region IDs and accepted room categories are node targets, not object labels.
    if (
        intent
        and not intent.get("room")
        and any(room_match(r, intent["target"]) for r in regions.values())
    ):
        intent = dict(intent, target_type="region")
    room_ids = {
        r["id"]
        for r in regions.values()
        if intent and intent.get("room") and room_match(r, intent["room"])
    }
    region_targets = [
        r
        for r in regions.values()
        if intent
        and intent.get("target_type") == "region"
        and room_match(r, intent["target"])
    ]
    targets = [
        o
        for o in state["objects"].values()
        if intent
        and matches_target(o, intent)
        and intent.get("target_type") != "region"
        and (not intent.get("room") or o.get("region_id") in room_ids)
    ]
    anchors = [
        o
        for o in state["objects"].values()
        if intent and intent["reference"] and matches(o, intent["reference"])
    ]
    target_ids = {o["id"] for o in targets}
    anchor_ids = {o["id"] for o in anchors}
    relations = {}
    eligible = {
        o["id"]
        for o in targets
        if current_object(state, o)
        and matches_target(o, intent, include_detector=False)
    }
    visual_anchor_ids = {
        o["id"]
        for o in anchors
        if matches(o, intent["reference"], include_detector=False)
    }
    if intent and intent["predicate"]:
        supported = set()
        for key, edge in state["edges"].items():
            if (
                edge.get("edge_type") != "object_object"
                or edge.get("predicate") != intent["predicate"]
            ):
                continue
            s, t = edge["subject"], edge["target"]
            for first, second in [(s, t)] + (
                [(t, s)] if intent["predicate"] == "beside" else []
            ):
                if first in {"object:" + str(i) for i in target_ids} and second in {
                    "object:" + str(i) for i in anchor_ids
                }:
                    relations[key] = copy.deepcopy(edge)
                    if (
                        current_relation(state, edge)
                        and int(second.split(":")[1]) in visual_anchor_ids
                    ):
                        supported.add(int(first.split(":")[1]))
        eligible &= supported
    if intent is None:
        outcome, reason = (
            "need_clarification",
            "Which object or destination do you mean? Please name it or add a distinguishing detail.",
        )
    elif intent.get("target_type") == "region":
        outcome, reason = (
            "need_observation",
            "Region target: inspect retained room evidence; navigation to a region is not implemented.",
        )
        if not region_targets:
            outcome, reason = (
                "not_found",
                "No region with this ID or interpreted room category is recorded.",
            )
        elif len(region_targets) > 1:
            outcome, reason = (
                "need_clarification",
                "Several region nodes match this room category; choose a region ID.",
            )
    elif intent.get("room") and not room_ids:
        outcome, reason = (
            "need_observation",
            "Room category is not established; interpret or observe the region nodes first.",
        )
    elif intent.get("room") and not all(
        room_current(regions[i]) or phrase(intent["room"]) == phrase(i)
        for i in room_ids
    ):
        outcome, reason = (
            "need_observation",
            "Room interpretation is stale or weak; inspect fresh region evidence.",
        )
    elif not targets:
        outcome, reason = (
            "not_found",
            "No matching candidate evidence in this graph; unseen space remains unknown.",
        )
    elif len(targets) > 1 and (not intent["predicate"] or len(eligible) > 1):
        outcome, reason = (
            "need_clarification",
            "Multiple candidates match; specify a distinguishing attribute or relationship.",
        )
    elif len(eligible) == 1:
        outcome, reason = (
            "target_selected",
            "Unique candidate supported by current graph hypotheses; physical identity is unverified.",
        )
    else:
        outcome, reason = (
            "need_observation",
            "Matching evidence is stale, ambiguous, weak, or lacks the requested current relationship; manually observe it.",
        )
    if outcome == "need_observation" and len(targets) == 1:
        obj = targets[0]
        issues = object_issues(state, obj)
        if intent and not matches_target(obj, intent, include_detector=False):
            issues.append("detector hint is not supported by the visual category")
        if issues:
            reason = (
                f"Recorded match: candidate {obj['id']}. Needs observation: "
                + "; ".join(issues)
                + "."
            )
    search_regions = [
        r["id"]
        for r in regions.values()
        if intent
        and not targets
        and room_current(r)
        and any(room_match(r, name) for name in intent.get("likely_rooms", []))
    ][:4]
    if search_regions:
        outcome, reason = (
            "need_observation",
            "No confirmed target; inspect these likely regions. Location is a search hypothesis.",
        )
    search_objects = []
    if (
        intent
        and intent.get("target_type") != "region"
        and outcome != "target_selected"
    ):
        # First retrieve directly matching remembered objects, then destinations that
        # the interpreter proposed for satisfying the goal. Never turn a destination
        # hint into a required attribute of the requested item.
        for obj in (
            targets
            if not regional_plan and (len(targets) == 1 or intent.get("search_targets"))
            else []
        ):
            if remembered_object(obj) and matches_target(
                obj, intent, include_detector=False
            ):
                search_objects.append(obj)
        for name in [] if regional_plan else intent.get("search_targets", []):
            for obj in sorted(state["objects"].values(), key=lambda o: o["id"]):
                if (
                    remembered_object(obj)
                    and matches(obj, name, include_detector=False)
                    and (not intent.get("room") or obj.get("region_id") in room_ids)
                    and obj["id"] not in {o["id"] for o in search_objects}
                ):
                    search_objects.append(obj)
        if regional_plan:
            for item in regional_plan["ranked_candidates"]:
                obj = state["objects"][str(item["candidate_id"])]
                if remembered_object(obj) and (
                    not intent.get("room") or obj.get("region_id") in room_ids
                ):
                    search_objects.append(obj)
        search_objects = search_objects[:max_candidates]
        if search_objects:
            outcome, reason = (
                "search_suggested",
                f"Inspect recorded {search_objects[0]['visual_description']['category']} (candidate {search_objects[0]['id']}) for the goal; verify its identity and relevant contents.",
            )
            if regional_plan:
                category = search_objects[0]["visual_description"]["category"]
                reason = (
                    f"I can inspect the recorded {category}; it still needs verification."
                    if matches_target(search_objects[0], intent, include_detector=False)
                    else f"I can inspect the recorded {category} for {intent['target']}; its identity and relevant contents still need verification."
                )
    if (
        regional_plan
        and regional_plan.get("help_question")
        and outcome != "target_selected"
    ):
        outcome, reason = "need_clarification", regional_plan["help_question"]
    # Keep the global shortlist ahead of auxiliary matches so low IDs cannot
    # evict the selected search destination from its own evidence packet.
    relevant = list({o["id"]: o for o in search_objects + targets + anchors}.values())
    truncated = len(relevant) > max_candidates or len(relations) > 32
    if truncated and not regional_plan:
        outcome, reason = (
            "need_clarification",
            "Relevant evidence exceeds query bounds; narrow the instruction.",
        )
    selected = next(iter(eligible)) if outcome == "target_selected" else None
    objects, refs = [], {}
    relevant_room_ids = (
        room_ids
        | set(search_regions)
        | {r["id"] for r in region_targets}
        | {o.get("region_id") for o in relevant}
    )
    # Include small room-node summaries even for broad queries, without masks or coordinates.
    room_nodes = []
    for region in [r for r in regions.values() if r["id"] in relevant_room_ids][:8]:
        room_nodes.append(
            {
                k: copy.deepcopy(region.get(k))
                for k in (
                    "id",
                    "revision",
                    "geometry_sha256",
                    "status",
                    "area_m2",
                    "semantic_hypothesis",
                    "representative_viewpoint_id",
                    "representative_frame_blob",
                )
            }
        )
        blob = region.get("representative_frame_blob")
        if (
            region["id"] in relevant_room_ids
            and blob
            and len(refs) < min(2, max_images)
        ):
            refs["room:" + region["id"]] = ("frames", blob)
    for obj in relevant[:max_candidates]:
        objects.append(
            {
                k: copy.deepcopy(obj.get(k))
                for k in (
                    "id",
                    "geometry_revision",
                    "historical",
                    "upstream_ambiguous",
                    "moving",
                    "dynamic",
                    "detector_label",
                    "region_id",
                    "visual_description",
                )
            }
        )
        blob = obj.get("visual_description", {}).get("evidence_blob")
        if blob in obj.get("crop_blobs", []) and len(refs) < max_images:
            refs["crop:" + str(obj["id"])] = ("crops", blob)
    bounded_relations = dict(list(sorted(relations.items()))[:32])
    for edge in bounded_relations.values():
        for blob in edge.get("evidence_blobs", []):
            if len(refs) < max_images and ("frames", blob) not in refs.values():
                refs["frame:" + blob] = (
                    edge.get("evidence_media_kind", "frames"),
                    blob,
                )
    allowed_nodes = {"region:" + r["id"] for r in room_nodes}
    allowed_nodes |= {"object:" + str(o["id"]) for o in objects}
    allowed_nodes |= {
        "viewpoint:" + r["representative_viewpoint_id"]
        for r in room_nodes
        if r.get("representative_viewpoint_id")
    }
    baseline = dict(
        outcome=outcome,
        candidate_id=selected,
        rationale=reason,
        search_candidate_id=(
            search_objects[0]["id"] if outcome == "search_suggested" else None
        ),
    )
    packet = dict(
        role="task_reasoner",
        instruction=instruction,
        intent=intent,
        binding=copy.deepcopy(state["binding"]),
        revision=state["revision"],
        graph_sha256=sha(canonical(state)),
        objects=objects,
        regions=room_nodes,
        region_links=dict(
            list(
                (k, copy.deepcopy(e))
                for k, e in state["edges"].items()
                if e.get("edge_type") in ("room_room", "room_object", "room_viewpoint")
                and e.get("subject") in allowed_nodes
                and e.get("target") in allowed_nodes
            )[:32]
        ),
        target_region_ids=[r["id"] for r in region_targets],
        search_region_ids=search_regions,
        regional_plan=copy.deepcopy(regional_plan),
        relationships=bounded_relations,
        match_count=len(targets),
        truncated=truncated,
        baseline=baseline,
        dependency_objects={
            str(o["id"]): object_dependency(o) for o in relevant[:max_candidates]
        },
        dependency_geometry={
            str(o["id"]): [o["geometry_revision"], copy.deepcopy(o["position"])]
            for o in relevant[:max_candidates]
        },
        dependency_regions={
            rid: region_dependency(regions[rid])
            for rid in relevant_room_ids
            if rid in regions
        },
        dependency_edges={k: sha(canonical(e)) for k, e in bounded_relations.items()},
        eligible_ids=[selected] if selected else [],
        search_candidate_ids=[o["id"] for o in search_objects],
        evidence=refs,
        observation_request="Acquire fresh target/reference views; do not infer exploration coverage.",
    )
    packet["request_id"] = "task:" + uuid.uuid4().hex
    return packet, refs


def validate(state, packet, result):
    Draft7Validator(SPEC).validate(result)
    if (
        state["binding"] != packet["binding"]
        or any(
            key not in state["objects"]
            or object_dependency(state["objects"][key]) != value
            for key, value in packet["dependency_objects"].items()
        )
        or any(
            key not in state["regions"]
            or region_dependency(state["regions"][key]) != value
            for key, value in packet["dependency_regions"].items()
        )
        or any(
            key not in state["edges"] or sha(canonical(state["edges"][key])) != value
            for key, value in packet["dependency_edges"].items()
        )
    ):
        raise ValueError(
            "graph changed; re-query before accepting or handing off target"
        )
    for oid, (revision, position) in packet["dependency_geometry"].items():
        obj = state["objects"][oid]
        if obj["geometry_revision"] < revision or (
            obj["geometry_revision"] == revision and obj["position"] != position
        ):
            raise ValueError("graph changed: inconsistent geometry revision")
    baseline = packet["baseline"]
    if result["outcome"] == "target_selected":
        now, _ = query(state, packet["instruction"], intent_override=packet["intent"])
        if now["baseline"].get("candidate_id") != baseline.get("candidate_id"):
            raise ValueError("graph changed: target is no longer unique")
    if result["outcome"] == "target_selected":
        if (
            baseline["outcome"] != "target_selected"
            or result["candidate_id"] != baseline["candidate_id"]
        ):
            raise ValueError("target is not code-validated and uniquely grounded")
    elif result["candidate_id"] is not None:
        raise ValueError("only target_selected may carry a candidate ID")
    elif result["outcome"] not in (
        baseline["outcome"],
        "need_observation",
        "need_clarification",
    ):
        raise ValueError("model cannot strengthen the code-owned outcome")
    search_id = result.get("search_candidate_id")
    if result["outcome"] == "search_suggested":
        if search_id not in packet.get("search_candidate_ids", []):
            raise ValueError(
                "search destination must be a retrieved recorded candidate"
            )
        if not remembered_object(state["objects"][str(search_id)]):
            raise ValueError("search evidence changed")
    elif search_id is not None:
        raise ValueError("only search_suggested may carry a search candidate ID")
    return dict(
        copy.deepcopy(result),
        request_id=packet["request_id"],
        binding=packet["binding"],
        revision=packet["revision"],
        validated_revision=state["revision"],
        graph_sha256=packet["graph_sha256"],
        evidence=packet["evidence"],
        target_geometry_revision=(
            state["objects"][str(result["candidate_id"])]["geometry_revision"]
            if result["candidate_id"] is not None
            else None
        ),
        relationship_ids=list(packet["relationships"]),
        target_region_ids=packet.get("target_region_ids", []),
        search_recommendation=(
            dict(
                candidate_id=search_id,
                category=state["objects"][str(search_id)]["visual_description"][
                    "category"
                ],
                last_known_position=copy.deepcopy(
                    state["objects"][str(search_id)]["position"]
                ),
                region_id=state["objects"][str(search_id)].get("region_id"),
                action="inspect_for_goal",
                verification_required=True,
                issues=object_issues(state, state["objects"][str(search_id)]),
            )
            if search_id is not None
            else None
        ),
        recorded_matches=[
            dict(
                id=o["id"],
                category=(o.get("visual_description") or {}).get("category")
                or o.get("detector_label"),
                issues=object_issues(state, state["objects"][str(o["id"])]),
            )
            for o in packet["objects"]
            if packet.get("intent")
            and matches_target(state["objects"][str(o["id"])], packet["intent"])
        ],
        search_regions=[
            dict(
                id=rid,
                centroid_map_xy=state["regions"][rid].get("centroid_map_xy"),
                basis="likely location, not measured object presence",
            )
            for rid in packet.get("search_region_ids", [])
        ],
        regional_plan=copy.deepcopy(packet.get("regional_plan")),
        help_question=(
            (packet.get("regional_plan") or {}).get("help_question")
            if result["outcome"] == "need_clarification"
            else None
        ),
        reply=result["rationale"],
        intent=copy.deepcopy(packet["intent"]),
        target_position=(
            copy.deepcopy(state["objects"][str(result["candidate_id"])]["position"])
            if result["candidate_id"] is not None
            else None
        ),
        dry_run=True,
        navigation_handoff=dict(
            status="blocked_dry_run",
            candidate_id=result["candidate_id"],
            required=[
                "fresh_target_revalidation",
                "code_owned_approach_pose",
                "stand_off_and_footprint_clearance",
                "orientation",
                "current_map_reachable_path",
                "user_motion_authorization",
                "fresh_visual_confirmation_after_arrival",
            ],
        ),
    )


class PlanningLimit(TimeoutError):
    """The reasoning budget or model-call limit was reached; ask for help instead."""


def help_question(intent, rooms):
    goal = intent.get("target", "the requested object")
    names = list(
        dict.fromkeys(
            r["name"]
            for r in rooms
            if r.get("interpretation_current")
            and r["name"] not in ("unknown", "mixed/open-plan")
        )
    )[:2]
    if len(names) == 2:
        return (
            f"Which room should I check for {goal}: the {names[0]} or the {names[1]}?"
        )
    return f"Which room or nearby object should I use to look for {goal}?"


UNCLEAR = dict(
    target_type="unclear",
    target="the requested object",
    predicate=None,
    reference=None,
    room=None,
)


def route_spec(rooms):
    return schema_object(
        dict(
            target=dict(type=["string", "null"], minLength=1, maxLength=60),
            props=dict(type="array", maxItems=3, items=text(40)),
            helpers=dict(type="array", maxItems=3, items=text(40)),
            rooms=dict(
                type="array",
                maxItems=min(2, len(rooms)),
                uniqueItems=True,
                items=dict(type="string", enum=[r["id"] for r in rooms] or ["none"]),
            ),
            within=dict(type=["string", "null"], maxLength=80),
            relation=dict(type="array", maxItems=2, items=text(60)),
        )
    )


def eligible_ids(state, rows):
    """Rows the selector may choose: current evidence, not reference/link-only."""
    return [
        r["id"]
        for r in rows
        if not {"reference_only", "linked_only", "no_waypoint"} & set(r.get("flags", []))
        and (
            "properties_unverified" not in r.get("flags", [])
            or "helper_only" in r.get("flags", [])
        )
        and (
            remembered_object(state["objects"][str(r["id"])])
            or current_object(state, state["objects"][str(r["id"])])
        )
    ]


class TaskReasoner:
    """Small isolated decisions: route goal, retrieve in code, choose one ID, validate.

    At most two model calls (router, selector), no page iteration, image resend,
    per-object score or final model call. One in-flight request; durable task
    records are written atomically under directory/tasks.
    """

    strategy = "layered"
    max_model_calls = 2
    prompt_version = "task-v7-small-layer-decisions"

    def __init__(
        self,
        directory,
        memory_root="",
        *,
        client=None,
        max_candidates=6,
        max_images=0,
        progress=None,
        reasoning_budget_s=15.0,
        **options,
    ):
        if not 1 <= reasoning_budget_s <= 300:
            raise ValueError("reasoning budget: 1..300 seconds")
        self.directory = Path(directory)
        self.memory_root = memory_root
        self.reasoning_budget_s = reasoning_budget_s
        self.max_candidates = max_candidates
        self.limits = dict(max_candidates=max_candidates, max_images=max_images)
        self.progress = progress or (lambda **kw: None)
        options.setdefault("timeout_s", 300.0)
        self.options = options
        kw = {"client": client} if client else {}
        self.router = Agent("task_router", self.directory / "agents", **kw)
        self.selector = Agent("task_selector", self.directory / "agents", **kw)
        self.deadline = self.active_request_id = self.pending = None
        self.model_calls = 0
        self.regional_plan = self.regional_plan_key = None

    @staticmethod
    def _literal(instruction):
        """Keep simple explicit object/room/property constraints outside the model."""
        literal = interpret(instruction)
        if literal is not None:
            return literal
        value = re.sub(r"^(?:can|could) you\s+", "", instruction.strip(), flags=re.I)
        value = re.sub(r"^please\s+", "", value, flags=re.I)
        match = re.fullmatch(
            r"(?:i (?:need|want)|get(?: me)?|bring(?: me)?|fetch(?: me)?|look for)\s+(.+)",
            value,
            re.I,
        )
        if match and not re.search(
            r"\b(?:from|for|to|and|or|maybe|perhaps)\b", match[1], re.I
        ):
            return interpret(
                "Find " + re.sub(r"^(?:some|any)\s+", "", match[1], flags=re.I)
            )
        return None

    def _save(self, packet, **record):
        atomic(
            self.directory / "tasks" / (packet["request_id"].split(":")[1] + ".json"),
            dict(packet=packet, **record),
        )

    def _budget_options(self):
        remaining = (
            self.reasoning_budget_s
            if self.deadline is None
            else self.deadline - time.monotonic()
        )
        if remaining <= 0.05:
            raise PlanningLimit("reasoning time budget reached")
        return dict(
            self.options,
            timeout_s=min(self.options.get("timeout_s", remaining), remaining),
        )

    def _call_layer(self, agent, stage, model_input, spec, max_tokens):
        if self.model_calls >= self.max_model_calls:
            raise PlanningLimit("model call limit reached")
        options = self._budget_options()
        # Keep room for the small selector rather than letting routing consume all 15s.
        if stage == "route_goal":
            options["timeout_s"] = min(options["timeout_s"], 8.0)
        packet = dict(
            role=agent.role,
            stage=stage,
            request_id="layer:" + uuid.uuid4().hex,
            parent_request_id=self.active_request_id,
            prompt_version=self.prompt_version,
            model_input=copy.deepcopy(model_input),
        )
        audit = dict(system_rules=agent.rules, response_schema=copy.deepcopy(spec))
        self._save(packet, status="pending", **audit)
        self.model_calls += 1
        started = time.monotonic()
        try:
            future = agent.submit(
                packet,
                {},
                self.memory_root,
                spec,
                model_packet=dict(stage=stage, **model_input),
                include_history=False,
                **dict(options, max_tokens=max_tokens),
            )
            value, usage = future.result(
                timeout=min(
                    options["timeout_s"], max(0, self.deadline - time.monotonic())
                )
            )
            if time.monotonic() >= self.deadline:
                raise PlanningLimit("reasoning time budget reached")
            Draft7Validator(spec).validate(value)
            self._save(
                packet,
                status="accepted",
                decision=copy.deepcopy(value),
                usage=usage,
                elapsed_s=round(time.monotonic() - started, 3),
                **audit,
            )
            return copy.deepcopy(value)
        except (TimeoutError, FutureTimeoutError) as exc:
            self._save(
                packet,
                status="timed_out",
                elapsed_s=round(time.monotonic() - started, 3),
                **audit,
            )
            raise PlanningLimit("reasoning layer time budget reached") from exc
        except Exception as exc:
            self._save(
                packet,
                status="rejected",
                error=type(exc).__name__,
                elapsed_s=round(time.monotonic() - started, 3),
                **audit,
            )
            raise

    @staticmethod
    def _intent(value, literal, instruction):
        relation = value["relation"]
        if len(relation) not in (0, 2) or (
            relation and relation[0] not in ("beside", "on", "inside", "part_of")
        ):
            raise ValueError("invalid explicit relationship")
        target = value["target"]
        # Unsupported negation must ask, rather than silently choosing the opposite.
        negatives = re.findall(
            r"\b(?:not|without|no)\s+[a-z][a-z-]*", instruction.lower()
        )
        properties = " ".join(value["props"]).lower()
        if any(term not in properties for term in negatives):
            raise ValueError("explicit negative constraint was not preserved")
        intent = dict(
            target_type="object" if target else "unclear",
            target=target or "the requested object",
            target_terms=copy.deepcopy(value["props"]),
            search_targets=copy.deepcopy(value["helpers"]),
            likely_rooms=[],
            room=value["within"],
            predicate=relation[0] if relation else None,
            reference=relation[1] if relation else None,
        )
        if literal:
            # A model may normalize a category, but cannot discard parsed constraints.
            intent["room"] = literal["room"]
            intent["predicate"], intent["reference"] = (
                literal["predicate"],
                literal["reference"],
            )
            if target and re.search(
                r"\b" + re.escape(target) + r"\b", literal["target"], re.I
            ):
                modifiers = re.sub(
                    r"\b" + re.escape(target) + r"\b", "", literal["target"], flags=re.I
                ).strip()
                modifiers = re.sub(r"^(?:of|with|containing)\s+", "", modifiers).strip()
                if modifiers and modifiers not in intent["target_terms"]:
                    intent["target_terms"] = list(
                        dict.fromkeys([modifiers] + intent["target_terms"])
                    )[:4]
        return intent

    @staticmethod
    def _direct(state, instruction, literal):
        """A unique, code-supported literal match needs no model: (id, rows, audit)."""
        if not literal:
            return None
        found, _ = query(
            state, instruction, intent_override=literal, max_candidates=6, max_images=0
        )
        baseline = found["baseline"]
        direct = baseline.get("candidate_id") or baseline.get("search_candidate_id")
        if (
            direct is None
            or found["match_count"] != 1
            or found["truncated"]
            or not (
                baseline.get("outcome") == "target_selected"
                or not (literal.get("predicate") or literal.get("room"))
            )
        ):
            return None
        obj = state["objects"][str(direct)]
        return (
            direct,
            [dict(id=direct, region_id=obj.get("region_id"))],
            dict(
                dependency_object_ids=[direct],
                dependency_edge_ids=list(found["relationships"]),
                selected_region_ids=[obj["region_id"]] if obj.get("region_id") else [],
                fast_path="unique_code_supported_match",
                truncated=False,
            ),
        )

    def _choose(self, state, instruction, room_ids, ctx):
        """Retrieve candidates in code, then let the selector pick one eligible ID."""
        intent = ctx["intent"]
        self.progress(stage="retrieve_candidates")
        ctx["rows"], ctx["audit"] = retrieve(
            state, intent, room_ids, max_candidates=self.max_candidates
        )
        rows = ctx["rows"]
        eligible = eligible_ids(state, rows)
        if not eligible:
            return
        self.progress(stage="choose_candidate", candidate_count=len(rows))
        selection = self._call_layer(
            self.selector,
            "choose_candidate",
            dict(
                instruction=instruction,
                target=intent["target"],
                properties=intent.get("target_terms", []),
                candidates=rows,
                connections=[
                    {k: e[k] for k in ("subject_id", "relation", "target_id", "kind")}
                    for e in ctx["audit"].get("connections", [])
                ],
            ),
            schema_object(
                dict(choice=dict(type=["integer", "null"], enum=eligible + [None]))
            ),
            24,
        )
        ctx["chosen"] = selection["choice"]

    def _set_plan(self, state, instruction, rooms, ctx, limit_reason):
        intent, rows, audit, chosen = (
            ctx["intent"],
            ctx["rows"],
            ctx["audit"],
            ctx["chosen"],
        )
        ids = {row["id"] for row in rows}
        if chosen is not None and chosen not in ids:
            raise ValueError("selector chose an object outside bounded evidence")
        selected = []
        if chosen is not None:
            obj = state["objects"][str(chosen)]
            role = (
                "requested_object"
                if matches_target(obj, intent, include_detector=False)
                else "functional_helper"
            )
            selected.append(
                dict(
                    candidate_id=chosen,
                    role=role,
                    score=100,
                    reason="Selected from bounded enriched evidence for inspection.",
                    region_id=obj.get("region_id"),
                    inspected_from_regions=audit.get("selected_region_ids", []),
                )
            )
        self.regional_plan = dict(
            region_catalog=rooms,
            region_ranking=[],
            selected_region_ids=audit.get("selected_region_ids", []),
            inspected_object_ids=audit.get("dependency_object_ids", sorted(ids)),
            inspected_edge_ids=audit.get("dependency_edge_ids", []),
            ranked_candidates=selected,
            candidate_count=len(rows),
            shortlist_truncated=audit.get("truncated", False),
            region_scan_complete=False,
            ranking_complete=chosen is not None,
            inspected_pages=[],
            total_pages=0,
            remaining_pages=0,
            unassigned_scanned=any(row.get("region_id") is None for row in rows),
            limit_reason=limit_reason,
            help_question=None if chosen is not None else help_question(intent, rooms),
            strategy=self.strategy,
            model_calls=self.model_calls,
            retrieval=copy.deepcopy(audit),
            scope="At most six retrieved candidates were compared once. Other evidence is unknown; no room was exhaustively scanned.",
        )
        self.regional_plan_key = (instruction, sha(canonical(state)), canonical(intent))

    def interpret_instruction(self, state, instruction):
        if not isinstance(instruction, str) or not 1 <= len(instruction.strip()) <= 500:
            raise ValueError("instruction must contain 1..500 characters")
        if self.pending is not None:
            raise ValueError("task reasoner busy; request not queued")
        self.deadline = time.monotonic() + self.reasoning_budget_s
        self.model_calls = 0
        self.regional_plan = self.regional_plan_key = None
        request_id = self.active_request_id = "intent:" + uuid.uuid4().hex
        literal = self._literal(instruction)
        rooms = room_index(state)[:8]
        ctx = dict(intent=literal or UNCLEAR, rows=[], audit={}, chosen=None)
        limit = None
        self.progress(stage="route_goal", instruction=instruction)
        try:
            direct = self._direct(state, instruction, literal)
            if direct:
                ctx["chosen"], ctx["rows"], ctx["audit"] = direct
            else:
                value = self._call_layer(
                    self.router,
                    "route_goal",
                    dict(instruction=instruction, rooms=rooms),
                    route_spec(rooms),
                    112,
                )
                ctx["intent"] = self._intent(value, literal, instruction)
                if ctx["intent"]["target_type"] != "unclear":
                    self._choose(state, instruction, value["rooms"], ctx)
        except PlanningLimit:
            limit = "time_budget"
        except Exception as exc:
            limit = "evidence_or_model_unavailable"
            ctx["audit"]["failure_type"] = type(exc).__name__
        self._set_plan(state, instruction, rooms, ctx, limit)
        self._save(
            dict(
                role="task_reasoner",
                stage="layered_retrieval",
                request_id=request_id,
                instruction=instruction,
                interpretation=ctx["intent"],
                prompt_version=self.prompt_version,
                retrieval=ctx["audit"],
            ),
            status="accepted" if ctx["chosen"] is not None else "help_needed",
            model_calls=self.model_calls,
            limit_reason=limit,
            selected_candidate_id=ctx["chosen"],
        )
        return ctx["intent"], request_id

    def submit(self, state, instruction, *, use_model=False, intent_override=None):
        """Queue one request. With use_model, route+retrieve+select run first."""
        if use_model and self.regional_plan is None:
            intent_override, _ = self.interpret_instruction(state, instruction)
        if self.pending is not None:
            raise ValueError("task reasoner busy; request not queued")
        key = (instruction, sha(canonical(state)), canonical(intent_override))
        if use_model and self.regional_plan is not None and self.regional_plan_key != key:
            self.regional_plan = self.regional_plan_key = None
            raise ValueError(
                "regional evidence changed; interpret and inspect the current graph again"
            )
        plan = self.regional_plan if use_model else None
        packet, _ = query(
            state,
            instruction,
            intent_override=intent_override,
            regional_plan=plan,
            **self.limits,
        )
        self.regional_plan = self.regional_plan_key = None
        self.progress(stage="final_decision", instruction=instruction)
        if plan:
            packet["dependency_objects"].update(
                {
                    str(oid): object_dependency(state["objects"][str(oid)])
                    for oid in plan["inspected_object_ids"]
                }
            )
            packet["dependency_edges"].update(
                {eid: sha(canonical(state["edges"][eid])) for eid in plan["inspected_edge_ids"]}
            )
            packet["dependency_regions"].update(
                {
                    r["id"]: region_dependency(state["regions"][r["id"]])
                    for r in plan["region_catalog"]
                }
            )
        packet["prompt_version"] = self.prompt_version
        if use_model:
            packet["interpretation_request_id"] = self.active_request_id
        self._save(packet, status="pending")
        self.pending = packet
        return packet["request_id"]

    def finish(self, state):
        if self.pending is None:
            return None
        packet, self.pending = self.pending, None
        result = packet["baseline"]
        try:
            decision = validate(state, packet, result)
            self._save(
                packet,
                status="accepted",
                decision=decision,
                mode="code_regional_decision"
                if packet.get("regional_plan")
                else "offline_rules",
            )
            return decision
        except Exception as exc:
            self._save(
                packet, status="rejected", error=str(exc)[:400], proposed_value=result
            )
            return dict(
                request_id=packet["request_id"],
                status="rejected",
                error=str(exc)[:400],
                dry_run=True,
                retry="Re-query with the current graph; no automatic retry.",
            )

    def close(self):
        if self.pending is not None:
            self._save(
                self.pending,
                status="interrupted",
                error="reasoner closed; re-query on restart",
            )
            self.pending = None
        self.router.close()
        self.selector.close()
